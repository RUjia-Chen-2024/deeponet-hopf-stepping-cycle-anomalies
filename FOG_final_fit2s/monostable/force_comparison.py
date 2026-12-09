"""Paired force forecast evaluation with observed five-sample means as targets."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNS = {'bistable': HERE.parent, 'monostable': HERE}
REFERENCE = HERE.parent/'records'
STAT = ['n','sum_abs','sum_sq','hits','base_abs','base_sq']


def evaluate(task):
    model, record = task
    folder = RUNS[model]/'rollout/records'/record
    if not (folder/'READY.json').exists():
        raise FileNotFoundError(folder/'READY.json')
    with np.load(folder/'meta.npz') as meta:
        mask = meta['normal']
        t = meta['origin_time'][mask]
        raw = meta['raw']
        onsets = meta['references'][:,0]
    horizon=np.arange(1,101)*.05
    draws = np.load(folder/'force.npy',mmap_mode='r')
    idx = np.flatnonzero(mask)
    assert draws.shape == (len(mask),128,500,2)
    block = raw[:len(raw)//5*5,1:].reshape(-1,5,2)
    anchor = np.searchsorted(raw[:,0],t)//5
    future = anchor[:,None]+1+np.arange(100)
    available=future<len(block)
    safe=np.minimum(future,len(block)-1)
    truth=np.where(available[:,:,None],block.mean(1)[safe],np.nan)
    absolute = np.abs(block[:,:,0]-block[:,:,1]).mean(1)
    dtruth = np.where(available,absolute[safe],np.nan)
    base_xy=block[anchor].mean(1)
    crossed = ((onsets[None,None,:] > t[:,None,None]+1e-9)&
               (onsets[None,None,:] <= t[:,None,None]+horizon[None,:,None]+1e-9)).any(axis=2)
    accum={}
    for i in range(0,len(t),8):
        sl=slice(i,i+8)
        sample=draws[idx[sl]].reshape(-1,128,100,5,2)
        for mode,pred in [('block_mean',sample.mean(axis=3))]:
            mean=pred.mean(axis=1,dtype='d')
            lo,hi=np.quantile(pred,[.05,.95],axis=1)
            arrays={key:(truth[sl,:,k],base_xy[sl,k,None],mean[:,:,k],lo[:,:,k],hi[:,:,k]) for k,key in enumerate(['x','y'])}
            if mode=='block_mean':
                diff=np.abs(sample[:,:,:,:,0]-sample[:,:,:,:,1]).mean(axis=3)
                dlo,dhi=np.quantile(diff,[.05,.95],axis=1)
                arrays['abs_difference']=(dtruth[sl],absolute[anchor[sl],None],diff.mean(axis=1,dtype='d'),dlo,dhi)
            for signal,(obs,base,forecast,low,high) in arrays.items():
                for span,choose in [('0-5s',np.ones_like(obs,bool)),('0-2s',horizon[None,:]<=2+1e-9),('crossed_onset_0-5s',crossed[sl])]:
                    valid=np.isfinite(obs)&choose
                    err=(forecast-obs)[valid]; persist=(base-obs)[valid]
                    a=accum.setdefault((mode,signal,span),np.zeros(6))
                    a += [valid.sum(),np.abs(err).sum(),err@err,((low<=obs)&(obs<=high)&valid).sum(),np.abs(persist).sum(),persist@persist]
    for mode,_,span in list(accum):
        accum[mode,'xy_pooled',span]=accum[mode,'x',span]+accum[mode,'y',span]
    return [dict(model=model,record=record,participant=int(record.split('_')[1]),observation=mode,signal=ch,horizon=h,**dict(zip(STAT,values)))
            for (mode,ch,h),values in accum.items()]


def metrics(r):
    n=r[...,0]
    return np.stack([r[...,1]/n,np.sqrt(r[...,2]/n),r[...,3]/n,r[...,4]/n,np.sqrt(r[...,5]/n)],axis=-1)


def compare():
    by=pd.concat([pd.read_csv(HERE/f'force_{m}.csv') for m in RUNS])
    keys=['observation','signal','horizon']
    point=[]; intervals=[]
    metrics_list=['MAE','RMSE','coverage90','persistence_MAE','persistence_RMSE']
    boot=np.random.default_rng(2026).integers(0,7,(5000,7))
    for k,sub in by.groupby(keys):
        sum_by=sub.groupby(['model','participant'])[STAT].sum()
        a=sum_by.loc['bistable']; b=sum_by.loc['monostable']
        assert a.index.equals(b.index) and len(a)==7
        np.testing.assert_allclose(a[['n','base_abs','base_sq']],b[['n','base_abs','base_sq']])
        av,bv=a.to_numpy(),b.to_numpy()
        for m,v in [('bistable',av),('monostable',bv)]:
            point.append(dict(zip(keys,k),model=m,targets=int(v[:,0].sum()),**dict(zip(metrics_list,metrics(v.sum(0))))))
        diff=metrics(bv.sum(0))-metrics(av.sum(0))
        samples=metrics(bv[boot].sum(axis=1))-metrics(av[boot].sum(axis=1))
        lo,hi=np.quantile(samples,[.025,.975],axis=0)
        for j,metric in enumerate(metrics_list[:3]):
            intervals.append(dict(zip(keys,k),metric=metric,mono_minus_bi=diff[j],lower95=lo[j],upper95=hi[j]))
    agg=pd.DataFrame(point)
    by[metrics_list]=metrics(by[STAT].to_numpy())
    by.to_csv(HERE/'force_record_metrics.csv',index=False)
    agg.to_csv(HERE/'force_summary.csv',index=False)
    pd.DataFrame(intervals).to_csv(HERE/'force_paired_intervals.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=list(RUNS)+['compare']);args=p.parse_args()
    if args.action=='compare':
        compare()
    else:
        names=sorted(p.name for p in REFERENCE.glob('Pt*'))
        assert len(names)==21
        with ProcessPoolExecutor(8) as pool:
            rows=[r for batch in pool.map(evaluate,[(args.action,n) for n in names]) for r in batch]
        pd.DataFrame(rows).to_csv(HERE/f'force_{args.action}.csv',index=False)
