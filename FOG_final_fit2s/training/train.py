"""Train on the fitting prefix and select a checkpoint on corrected validation labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENGINE = ROOT/"rollout/frozen"
sys.path[:0] = [str(ENGINE), str(ROOT/"protocol")]


def kernel_folder(dynamics):
    return ENGINE if dynamics == "bistable" else ROOT/"monostable/kernel"


def build(dynamics):
    folder = kernel_folder(dynamics)
    if not (folder/"libsplit.so").is_file():
        subprocess.run(["g++","-O3","-shared","-std=c++17","-fPIC","-fopenmp",str(folder/"split_kernel.cpp"),"-o",str(folder/"libsplit.so")],check=True)


def state_digest(state):
    h = hashlib.sha256()
    for key,tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        h.update(json.dumps([key,list(array.shape),str(array.dtype)]).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def partition(raw, intervals, b1, b2, settings):
    import numpy as np
    import torch
    from cycle_transition import observed_contexts
    from history_window import history_specification, network_histories
    blocks = raw[:len(raw)//5*5].reshape(-1,5,3)
    t = blocks[:,-1,0]
    v = blocks[:,:,1:].mean(axis=1)
    mean, scale = v[:b1].mean(0), v[:b1].std(0).clip(1e-6)
    x = ((v-mean)/scale).astype("float32")
    spec = history_specification(raw[:,0], 5, history_cycles=1., cycle=1.13)
    def windows(lo, hi):
        ids = np.arange(lo+spec["input_blocks"]-1, hi-100, 2)
        times = t[ids,None]
        active = ((intervals[:,0]-1e-9 <= times) & (times <= intervals[:,1]+1e-9)).any(1)
        upcoming = ((times < intervals[:,0]) & (intervals[:,0] <= times+1.)).any(1)
        labels = np.where(active,-1.,upcoming).astype("float32")
        history = network_histories(x,raw,ids,5,mean,scale,spec)
        future = np.stack([x[i+1:i+101] for i in ids])
        context, age = observed_contexts(raw,ids,5,settings)
        return tuple(torch.tensor(a) for a in (history,future,labels,context,age))
    return windows(0,b1), windows(b1,b2), mean,scale,float(np.median(np.diff(t)))


def objective(model,batch,draws,mean,scale,settings):
    import numpy as np
    import torch
    from cycle_transition import soft_cycle_risk
    history,y,labels,contexts,ages = batch
    pred = model(history,draws,return_fine=True)
    logstd = model.observation_log_std.clamp(-3,1)
    loglike = -.5 * (((pred["joint"]-y[:,None]).square()/(2*logstd).exp()) + 2*logstd + np.log(2*np.pi)).sum((-1,-2))
    nll = -(torch.logsumexp(loglike,1)-np.log(draws)).mean()/(100*2)
    reconstruction = (pred["reconstruction"]-history[:,-1]).square().mean()
    total = nll + .5*reconstruction + .01*pred["parameter_smoothness"]
    if (labels>=0).any():
        risk, valid = soft_cycle_risk(pred["fine_joint"]*scale+mean,contexts,ages,settings,pred["fine_dt"],1.)
        keep = (labels>=0)&valid
        if keep.any():
            total = total + .2*torch.nn.functional.binary_cross_entropy(risk.clamp(1e-5,1-1e-5)[keep],labels[keep])
    return total


def train(name,out,dynamics,epochs):
    import numpy as np
    import torch
    from generalized_hopf_deeponet import ParameterHopfDeepONet
    from cycle_transition import fit_peak_settings
    from labels import prepare
    folder = out/"records"/name
    folder.mkdir(parents=True,exist_ok=False)
    rawfile = ROOT/"data/records"/(name+".npz")
    with np.load(rawfile) as f:
        raw = np.column_stack([f[k] for k in ("t","x","y")])
    b1,b2,_,events = prepare(raw)
    cal = fit_peak_settings(raw,b1*5,1.13,"paper_2020")
    src = ROOT/"records"/name
    with (src/"reference_events.csv").open() as f:
        expected = [(float(r["onset"]),float(r["offset"])) for r in csv.DictReader(f)]
    np.testing.assert_allclose(events,expected,rtol=0,atol=1e-9)
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    training,validation,mean,scale,dt = partition(raw,events,b1,b2,cal)
    backend = importlib.util.spec_from_file_location("selected_split_kernel",kernel_folder(dynamics)/"split_autograd.py")
    solver = importlib.util.module_from_spec(backend)
    backend.loader.exec_module(solver)
    class SplitNetwork(ParameterHopfDeepONet):
        forward = solver.model_forward
    model = SplitNetwork(23,100,dt,"endpoint")
    opt = torch.optim.AdamW(model.parameters(),lr=1e-3)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*training),batch_size=32,shuffle=True)
    mu,a = (torch.tensor(v,dtype=torch.float32) for v in (mean,scale))
    config = dict(json.loads((HERE/"config.json").read_text()), tag=name, epochs=epochs,
                  radial_dynamics=dynamics, data=str(rawfile), out=str(folder))
    best, best_epoch, log = float("inf"), 0, []
    for epoch in range(1,epochs+1):
        model.train()
        running = 0.
        for batch in loader:
            opt.zero_grad()
            loss = objective(model,batch,4,mu,a,cal)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
            running += loss.item()*len(batch[0])
        model.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(777)
            value = objective(model,validation,8,mu,a,cal).item()
        if not np.isfinite([value,running]).all(): raise FloatingPointError((name,epoch))
        log.append((epoch,running/len(training[0]),value,state_digest(model.state_dict())))
        if value < best:
            best, best_epoch = value,epoch
            tmp = folder/"candidate.tmp"
            torch.save(dict(state_dict=model.state_dict(),args=config,dt=dt,mean=mean,scale=scale),tmp)
            tmp.replace(folder/"model.pt")
        if epoch-best_epoch >= 20: break
    with (folder/"validation_history.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch","train_loss","validation_loss","state_sha256"])
        w.writerows(log)
    metrics = dict(record=name,dynamics=dynamics,best_epoch=best_epoch,epochs_run=epoch,validation_loss=best,
                   fit_windows=len(training[0]),validation_windows=len(validation[0]),
                   best_state_sha256=log[best_epoch-1][-1],checkpoint_sha256=hashlib.sha256((folder/"model.pt").read_bytes()).hexdigest())
    (folder/"COMPLETE.json").write_text(json.dumps(metrics,indent=2))
    print(name,best_epoch,best,flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record")
    ap.add_argument("--dynamics",choices=["bistable","monostable"],default="bistable")
    ap.add_argument("--out",type=Path,required=True,help="New/empty output directory; released weights are read-only")
    ap.add_argument("--epochs",type=int,default=80)
    ap.add_argument("--workers",type=int,default=1)
    args = ap.parse_args()
    with (ROOT/"data/manifest.csv").open() as f:
        records = [r["record"] for r in csv.DictReader(f)]
    if args.record and args.record not in records: ap.error("Unknown record")
    if args.epochs < 1 or args.epochs>80 or args.workers<1: ap.error("Invalid epoch/worker count")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()): ap.error("Use a new or empty output directory")
    os.environ.setdefault("MKL_NUM_THREADS","2")
    os.environ.setdefault("OMP_NUM_THREADS","2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    build(args.dynamics)
    jobs = [args.record] if args.record else records
    fn = partial(train,out=out,dynamics=args.dynamics,epochs=args.epochs)
    if args.workers == 1:
        for rec in jobs: fn(rec)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(fn,jobs))
