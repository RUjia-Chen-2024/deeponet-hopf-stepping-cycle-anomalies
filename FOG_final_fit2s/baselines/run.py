"""Refit and evaluate the 2-s comparators using the same fitting-scale reference."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent; PKG=HERE.parent
sys.path.insert(0,str(PKG/'rollout/frozen'))
from cycle_transition import fit_peak_settings,observed_contexts
from analyze_results import evaluate,pooled
from ews import ews
from statistical import fit_survival,survival_risks,fit_logistic,labels
from direct_risk import fit_one


def run(record):
    out=HERE/'records'/record
    out.mkdir(parents=True,exist_ok=True)
    with np.load(PKG/'data/records'/(record+'.npz')) as d:
        raw=np.column_stack([d[k] for k in ('t','x','y')])
    base=PKG/'records'/record
    refs=pd.read_csv(base/'reference_events.csv',float_precision='round_trip')[['onset','offset']].to_numpy()
    s=json.loads((base/'peak_calibration.json').read_text())
    t=raw[4::5,0];b2=int(.65*len(t));b1=int(.8*b2)
    opt=fit_peak_settings(raw,b1*5)
    assert all(s[k]==v for k,v in opt.items())
    ids=np.arange(22,len(t))
    times=t[ids]
    _,age=observed_contexts(raw,ids,5,s);age=age.astype(float)
    normal=~((times[:,None]>=refs[:,0]-1e-9)&(times[:,None]<=refs[:,1]+1e-9)).any(1)
    prefix=(times+2<=t[b1-1]+1e-9)&normal&np.isfinite(age)&((ids-22)%2==0)
    validation=(ids>=b1+22)&(times+2<=t[b2-1]+1e-9)&normal&np.isfinite(age)
    use=(ids>=b2)&normal;assert np.isfinite(age[use]).all()
    def inputs(mask):return pd.DataFrame(dict(origin_time=times[mask],age=age[mask]))
    sm=fit_survival(raw,5*b1,s)
    lr,lr_spec=fit_logistic(inputs(prefix),inputs(validation),age[use],2,refs[:,0])
    train_y=labels(times[prefix],refs[:,0],2)
    q=(train_y.sum()+.5)/(len(train_y)+1)
    def gate(age):return (s['onset_delay']-age>1e-9)&(s['onset_delay']-age<=2+1e-9)
    eligible=gate(age[prefix]); q_gate=(train_y[eligible].sum()+.5)/(eligible.sum()+1)
    models={'Inter-peak survival':survival_risks(age[use],sm,2,True),'Pure peak clock':gate(age[use]).astype(float),
            'Peak-age logistic':lr,'Fit-prefix constant':np.full(use.sum(),q),'Constant 0.5':np.full(use.sum(),.5),
            'Clock plus constant risk':gate(age[use])*q_gate}
    e,p=ews(raw,t,b1,ids,refs);models.update({k:v[use] for k,v in e.items()})
    fit_one(record,PKG,PKG,HERE/'direct_model',2.,2026)
    ml=pd.read_csv(HERE/'direct_model/records'/record/'risk.csv',float_precision='round_trip')
    np.testing.assert_array_equal(ml.origin_time,times[use]);models['Direct risk MLP']=ml.direct_risk.to_numpy()
    recorded={'survival':sm,'logistic':lr_spec,'fit_constant':q,'fit_clock_constant':q_gate,'ews':p,
              'fitting_normal_origins_complete_2s':int(prefix.sum()),'validation_normal_origins_complete_2s':int(validation.sum())}
    (out/'fit.json').write_text(json.dumps(recorded,indent=2,default=lambda v:v.item())+'\n')
    stats={};events=[];alarms=[];origins=[]
    for method,risk in models.items():
        res=evaluate(times[use],risk,refs,t[b2],raw[-1,0],2.)
        np.testing.assert_array_equal(res['labels'],ml.future_onset_label)
        stats[method]=(res['stats'],res['leads'])
        events+= [dict(record=record,method=method,**r) for r in res['events']]
        alarms+= [dict(record=record,method=method,**r) for r in res['alarms']]
        origins.append(pd.DataFrame(dict(record=record,method=method,origin_time=times[use],risk=risk,
                                         label=res['labels'],complete=res['complete'],alarm=res['flags'])))
    return record,stats,events,alarms,pd.concat(origins)


def main():
    rec=sorted(p.stem for p in (PKG/'data/records').glob('Pt*.npz'))
    assert len(rec)==21
    with ProcessPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(run,rec))
    combined=defaultdict(list);records=[];events=[];alarms=[];origins=[]
    for r,stats,ev,al,og in results:
        events+=ev;alarms+=al;origins.append(og)
        for method,(s,leads) in stats.items():
            combined[method].append((s,leads));v=pooled([s],[leads],[],[])
            if method=='Pure peak clock':v['brier']=None
            records.append(dict(record=r,method=method,**v))
    summary=[]
    for method,parts in combined.items():
        p=pooled([s for s,l in parts],[l for s,l in parts],[],[])
        if method=='Pure peak clock':p['brier']=None
        assert (p['origins'],p['scored_origins'],p['reference_events'])==(7981,7888,90)
        summary.append(dict(method=method,**p))
    for file,rows in [('summary',summary),('record_metrics',records),('events',events),('alarms',alarms)]:
        pd.DataFrame(rows).to_csv(HERE/(file+'.csv'),index=False)
    pd.concat(origins,ignore_index=True).to_csv(HERE/'origins.csv.gz',index=False)
    print(pd.DataFrame(summary)[['method','covered','alarms','unmatched','brier','median_lead_s']].to_string(index=False))


if __name__=='__main__': main()
