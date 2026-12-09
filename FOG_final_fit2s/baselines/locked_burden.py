"""Lock model-specific 2-s thresholds by validation exposure, then score the fixed test stream."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PKG=HERE.parent
sys.path.insert(0,str(PKG/'rollout'))
import replay
import torch
from history_window import history_specification,network_histories
from scipy.signal import find_peaks
import analyze_results as evaluation
from statistical import fit_survival,survival_risks
METHODS=('DeepONet–Hopf','Inter-peak survival')
OUT=HERE/'locked_burden'

def infer(record):
    torch.set_num_threads(1)
    cp_path=PKG/'records'/record/'model.pt'
    cp=torch.load(cp_path,map_location='cpu',weights_only=False)
    args=SimpleNamespace(**cp['args']);mu,sd=np.asarray(cp['mean']),np.asarray(cp['scale'])
    with np.load(PKG/'data/records'/(record+'.npz')) as f:
        blocks=len(f['t'])//5
        v_stop=int(.65*blocks);f_stop=int(.8*v_stop)
        raw=np.column_stack([f[k][:v_stop*5] for k in ('t','x','y')])
    spec=history_specification(raw[:,0],5,args.history,args.history_cycles,args.cycle)
    block=raw.reshape(-1,5,3)
    ids=np.arange(f_stop,v_stop); t=block[ids,-1,0]
    x=network_histories(((block.mean(1)[:,1:]-mu)/sd).astype('f'),raw,ids,5,mu,sd,spec)
    settings=json.loads((cp_path.parent/'peak_calibration.json').read_text())
    contexts,ages=replay.observed_contexts(raw,ids,5,settings)
    # Recreate the offline validation-only mask without the next (test) sample.
    u=np.abs(raw[:,1]-raw[:,2])/settings['peak_scale']
    peaks,_=find_peaks(u,distance=settings['distance_samples'],height=settings['height'],prominence=settings['prominence'])
    onsets=raw[peaks,0]+settings['abnormal_gap']; offsets=np.r_[raw[peaks[1:],0],raw[-1,0]]
    refs=np.column_stack([onsets,offsets])[offsets>onsets+1e-9]
    normal=~((t[:,None]>=refs[:,0]-1e-9)&(t[:,None]<=refs[:,1]+1e-9)).any(1)
    sm=fit_survival(raw,f_stop*5,settings)
    sv=np.full(len(t),np.nan)
    eligible=normal&np.isfinite(ages)
    sv[eligible]=survival_risks(ages[eligible].astype(float),sm,2,True)
    model=replay.make_model(args,cp['dt']).eval();model.load_state_dict(cp['state_dict'])
    C=model.decoder.weight.detach().numpy();b=model.decoder.bias.detach().numpy()
    seed=torch.Generator().manual_seed(2026);bridge=torch.Generator().manual_seed(202026)
    solver=replay.kernel();risk=np.full(len(t),np.nan)
    with torch.no_grad():
        for lo in range(0,len(t),32):
            xb=torch.as_tensor(x[lo:lo+32]);z,p=replay.coefficients(model,xb);size=len(xb)
            wd=np.empty((size,128,500,4,2),np.float32)
            for k in range(500):
                coarse=torch.randn((size,128,2),generator=seed)*.1
                fine=torch.randn((4,size,128,2),generator=bridge)
                wd[:,:,k]=((fine-fine.mean(0))*.05+coarse[None]/4).permute(1,2,0,3).numpy()
            for j in range(size):
                if not normal[lo+j] or not np.isfinite(ages[lo+j]):continue
                dw=wd[j].reshape(128,1000,2,2).sum(2)
                latent=replay.native(solver,z[j].numpy(),p[j].numpy(),dw,.005)
                force=((latent@C.T+b)*sd+mu).astype('f')
                first,_,_=replay.inspect_peaks(force,contexts[lo+j],ages[lo+j],settings)
                risk[lo+j]=np.mean(first<=2+1e-9)
    valid=normal&np.isfinite(risk)&np.isfinite(sv)
    assert valid.any() and np.array_equal(valid,eligible)
    dest=OUT/'validation';dest.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest/(record+'.npz'),origin_time=t[valid],main=risk[valid],survival=sv[valid],refs=refs,
                         begin=t[0],end=t[-1],model_sha256=replay.sha(cp_path))

def lock():
    parts=[]
    for f in sorted((OUT/'validation').glob('*.npz')):
        with np.load(f) as d:parts.append(tuple(d[k] for k in ('origin_time','main','survival','refs','begin','end')))
    assert len(parts)==21
    mins=sum(len(p[0]) for p in parts)*.05/60
    selections=[];scan=[]
    for idx,name in enumerate(METHODS,1):
        cand=np.unique(np.r_[0.,np.concatenate([p[idx] for p in parts]),1.])
        counts=[]
        for q in cand:
            evaluation.THRESHOLD=q
            n=sum(evaluation.warning_flags(p[0],p[idx]).sum() for p in parts)
            counts.append(n);scan.append(dict(method=name,threshold=q,validation_alarms=n,validation_rate=n/mins))
        rates=np.array(counts)/mins
        for target in (20,15,25):
            err=abs(rates-target);tie=np.flatnonzero(err<=err.min()+1e-9)
            k=min(tie,key=lambda i:(rates[i]>target,-cand[i]))
            selections.append(dict(method=name,target=target,threshold=float(cand[k]),validation_alarms=int(counts[k]),
                                   validation_minutes=mins,validation_rate=float(rates[k])))
    pd.DataFrame(scan).to_csv(OUT/'validation_grid.csv',index=False)
    (OUT/'threshold_lock.json').write_text(json.dumps(selections,indent=2))

def test():
    lock_path=OUT/'threshold_lock.json'
    specs=json.loads(lock_path.read_text());assert len(specs)==6
    surv=pd.read_csv(HERE/'origins.csv.gz',float_precision='round_trip').query("method=='Inter-peak survival'")
    table=[]
    for s in specs:
        method=s['method'];evaluation.THRESHOLD=s['threshold'];res=[]
        for p in sorted((PKG/'rollout/records').glob('*/READY.json')):
            with np.load(p.parent/'meta.npz') as m:
                t=m['origin_time'];ref=m['references'];end=float(m['raw_end']);mask=m['normal']
            if method==METHODS[0]:
                with np.load(p.parent/'events.npz') as e:prob=(e['full__first'][mask]<=2+1e-9).mean(1)
            else:
                sr=surv.loc[surv.record==p.parent.name]
                np.testing.assert_array_equal(t[mask],sr.origin_time);prob=sr.risk.to_numpy()
            res.append(evaluation.evaluate(t[mask],prob,ref,t[0],end,2))
        row=evaluation.pooled([r['stats'] for r in res],[r['leads'] for r in res],[],[])
        assert (row['reference_events'],row['scored_origins'])==(90,7888)
        table.append({**s,**row,'lock_sha256':hashlib.sha256(lock_path.read_bytes()).hexdigest()})
    pd.DataFrame(table).to_csv(OUT/'test.csv',index=False)
    print(pd.DataFrame(table)[['target','method','threshold','validation_rate','covered','alarms','alarms_per_normal_minute','median_lead_s']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['validation','lock','test']);a=p.parse_args()
    if a.action=='validation':
        with ProcessPoolExecutor(max_workers=8) as pool:list(pool.map(infer,sorted(p.name for p in (PKG/'records').glob('Pt*'))))
    elif a.action=='lock':lock()
    else:test()
