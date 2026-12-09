"""Unified inference for retrained 5-ms Hopf checkpoints. CPU, per-record and restartable."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
import cache_integrity
from numba import njit

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
FROZEN = HERE / "frozen"
sys.path.insert(0,str(FROZEN))
from peak_pairing import accepted_peaks, scan_gap
from run_continuous import test_inputs
from dynamics import coefficients
from cycle_transition import observed_contexts
from generalized_hopf_deeponet import make_model

N_PATHS = 128
VARIANTS = ("full","fixed_amplitude","deterministic_phase","fixed_amplitude_deterministic_phase",
            "monostable","zero","refined")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kernel():
    from split_autograd import split_paths
    return split_paths


def native(solver, initial, params, increments, dt):
    z = torch.from_numpy(np.ascontiguousarray(initial[None],dtype="f"))
    c = torch.from_numpy(np.ascontiguousarray(params[None],dtype="f"))
    w = torch.from_numpy(increments).transpose(0,1).unsqueeze(1)
    with torch.no_grad():
        return solver(z,c,w,dt)[0].numpy()


@njit
def mono_half(x,y, strength, h, c, s):
    r2=x*x+y*y
    def slope(q):
        return strength*q*(1-r2*q*q)
    k1=slope(1.); k2=slope(1+h*k1/2); k3=slope(1+h*k2/2); k4=slope(1+h*k3)
    scale=1+h*(k1+2*k2+2*k3+k4)/6
    return scale*(c*x-s*y),scale*(s*x+c*y)


@njit(cache=True)
def monostable(initial, params, increments):
    m,steps,_=increments.shape
    out=np.empty((m,steps//2,2),np.float32)
    for j in range(m):
        x,y=float(initial[0]),float(initial[1])
        for k in range(len(params)):
            b,f,sig=params[k]
            ang=.0025*2*np.pi*f
            c,s=np.cos(ang),np.sin(ang)
            for l in range(10):
                i=10*k+l
                x,y=mono_half(x,y,1+b,.0025,c,s)
                x,y=mono_half(x+sig*increments[j,i,0],y+sig*increments[j,i,1],1+b,.0025,c,s)
                if i%2:
                    out[j,i//2,0]=x; out[j,i//2,1]=y
    return out


def get_inputs(record,checkpoint):
    src=RUN/"records"/record
    raw_path=RUN/"data/records"/(record+".npz")
    with np.load(raw_path) as d:
        raw=np.column_stack([d[k] for k in ("t","x","y")])
    conf=json.loads((src/"peak_calibration.json").read_text())
    with (src/"reference_events.csv").open(encoding="utf-8-sig") as f:
        refs=np.array([(float(row["onset"]),float(row["offset"])) for row in csv.DictReader(f)]).reshape(-1,2)
    cp=torch.load(checkpoint,map_location="cpu",weights_only=False)
    args=SimpleNamespace(**cp["args"])
    mean, scale=np.asarray(cp["mean"]),np.asarray(cp["scale"])
    assert (args.history_cycles,args.horizon,args.observation_aggregation)==(1.,100,"endpoint")
    ids,times,inputs=test_inputs(raw,args,mean,scale)
    contexts,ages=observed_contexts(raw,ids,args.stride,conf)
    active=np.zeros(len(times),bool); pre=np.zeros(len(times),bool)
    for left,right in refs:
        active |= (times>=left-1e-9)&(times<=right+1e-9)
        pre |= (times<left-1e-9)&(times>=left-2-1e-9)
    normal=~active
    assert np.isfinite(ages).all()
    model=make_model(args,cp["dt"]).eval()
    model.load_state_dict(cp["state_dict"])
    parts,curves,currents=[],[],[]
    with torch.no_grad():
        for x in torch.tensor(inputs).split(32):
            z,p=coefficients(model,x)
            parts.append(z.numpy()); curves.append(p.numpy())
            currents.append(model.physical_parameters(model.param_head(model.encoder(x.flatten(1)))).numpy())
    C,bstd=model.decoder.weight.detach().numpy(),model.decoder.bias.detach().numpy()
    return dict(origin_time=times, normal=normal,stage=np.where(active,"abnormal",np.where(pre,"pre","normal")),
                z0=np.concatenate(parts),coefficients=np.concatenate(curves),current_params=np.concatenate(currents),
                raw=raw, references=refs, test_boundary=times[0], raw_end=raw[-1,0], contexts=contexts,ages=ages,
                history=inputs,A=scale[:,None]*C,b=mean+scale*bstd,C=C,bstd=bstd,scale=scale,mean=mean,
                raw_sha256=sha(raw_path),calibration_sha256=sha(src/"peak_calibration.json")),conf


def inspect_peaks(force,ctx,age,settings):
    lists=[accepted_peaks(path,ctx,age,settings,.01) for path in force]
    tau=np.array([scan_gap(p,age,settings["abnormal_gap"],5.)[0] for p in lists])
    peak=np.array([p[0] if len(p) else np.inf for p in lists])
    return tau,peak,lists


def process(record,seed):
    torch.set_num_threads(1)
    cp=RUN/"records"/record/"model.pt"
    parent=HERE/("records" if seed==2026 else f"seeds/{seed}")
    out=parent/record
    out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/".lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX)
    check=sha(cp); lib=kernel()
    if (out/"READY.json").exists():
        cache_integrity.validate(out,record,'primary' if seed==2026 else 'seed',seed)
        return
    data,settings=get_inputs(record,cp)
    n=len(data["origin_time"]); m=N_PATHS
    primary=seed==2026
    if primary:
        np.savez_compressed(out/"meta.npz",**data)
        zmap=np.lib.format.open_memmap(out/"z.npy",mode="w+",dtype="f",shape=(n,m,501,2))
        fmap=np.lib.format.open_memmap(out/"force.npy",mode="w+",dtype="f",shape=(n,m,500,2))
    variants=VARIANTS if primary else ("full",)
    metrics={v+s:np.full((n,m),np.nan) for v in variants for s in ("__first","__peak")}
    saved={k:[] for k in ("full","deterministic_phase")} if primary else {}
    counts={k:np.zeros((n,m),np.int16) for k in saved}
    rgen=torch.Generator().manual_seed(seed); bridge=torch.Generator().manual_seed(seed+200000)
    coef=data["coefficients"]
    def decode(z):
        return ((z @ data["C"].T+data["bstd"])*data["scale"]+data["mean"]).astype("f")
    for start in range(0,n,32):
        size=min(32,n-start)
        quarters=np.empty((size,m,500,4,2),np.float32)
        for k in range(500):
            coarse=torch.randn((size,m,2),generator=rgen)*.1
            cond=torch.randn((4,size,m,2),generator=bridge)
            q=(cond-cond.mean(0))*.05+coarse[None]/4
            quarters[:,:,k]=q.permute(1,2,0,3).numpy()
        for j in range(size):
            i=start+j
            p=coef[i]; z0=data["z0"][i]
            dw=quarters[j].reshape(m,1000,2,2).sum(axis=2)
            z=native(lib,z0,p,dw,.005)
            assert np.isfinite(z).all()
            zz={"full":z}
            if primary:
                zmap[i,:,0]=z0; zmap[i,:,1:]=z
                if data["normal"][i]:
                    r=np.linalg.norm(z,axis=-1)[...,None]
                    r0=np.linalg.norm(z0)
                    phase=np.arctan2(z[...,1],z[...,0])
                    angle=np.arctan2(z0[1],z0[0])+.01*2*np.pi*np.cumsum(np.repeat(p[:,1].astype(float),5))
                    unit=np.stack([np.cos(angle),np.sin(angle)],axis=-1).astype("f")
                    zz.update(fixed_amplitude=r0*np.stack([np.cos(phase),np.sin(phase)],axis=-1),
                              deterministic_phase=r*unit,fixed_amplitude_deterministic_phase=r0*unit[None],
                              monostable=monostable(z0,p,dw),
                              zero=native(lib,z0,p,np.zeros_like(dw[:1]),.005),
                              refined=native(lib,z0,np.repeat(p,2,axis=0),quarters[j].reshape(m,2000,2),.0025)[:,1::2])
            for v,state in zz.items():
                force=decode(state)
                if primary and v=="full": fmap[i]=force
                first,pk,peaks=inspect_peaks(force,data["contexts"][i],data["ages"][i],settings)
                metrics[v+"__first"][i]=first
                metrics[v+"__peak"][i]=pk
                if v in saved:
                    counts[v][i]=[len(a) for a in peaks]
                    saved[v].append(np.concatenate(peaks))
    if primary:
        zmap.flush(); fmap.flush()
        for k,values in saved.items():
            offsets=np.r_[0,np.cumsum(counts[k].ravel(),dtype=np.int64)]
            vals=np.concatenate(values)
            assert offsets[-1]==len(vals)
            np.savez_compressed(out/f"peaks_{k}.npz",offsets=offsets,values=vals)
    np.savez_compressed(out/"events.npz",**metrics,origin_time=data["origin_time"])
    assert sha(cp)==check
    stamp=dict(record=record,seed=seed,origins=n,reference_normal=int(data["normal"].sum()),
        checkpoint_sha256=check,code_sha256=sha(Path(__file__)),kernel_sha256=sha(FROZEN/"split_kernel.cpp"),
        step_s=.005,refined_step_s=.0025,draws=m,output_dt=.01,batch=32,test_stream="chronological_full",
        raw_sha256=str(data["raw_sha256"]),calibration_sha256=str(data["calibration_sha256"]),pilot=False,source="direct")
    cache_integrity.write(out,record,'primary' if primary else 'seed',stamp)
    print(record,seed,n,"complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record"); parser.add_argument("--seed",type=int,default=2026)
    a=parser.parse_args()
    process(a.record,a.seed)
