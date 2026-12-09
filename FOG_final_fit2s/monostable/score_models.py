"""Paired 2-s warning results for the two independently trained radial models."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rollout/frozen'))
from analyze_results import evaluate,pooled

def main():
    banks={'bistable':HERE.parent/'rollout/records','monostable':HERE/'rollout/records'}
    groups={k:[] for k in banks}
    records=[];events=[];alarms=[];origins=[]
    for rec in sorted((HERE/'records').glob('Pt*')):
        comparison=[]
        for model,root in banks.items():
            path=root/rec.name
            assert (path/'READY.json').exists(),path
            with np.load(path/'meta.npz') as m,np.load(path/'events.npz') as ev:
                normal=m['normal'];t=m['origin_time'];refs=m['references'];end=float(m['raw_end'])
                np.testing.assert_array_equal(t,ev['origin_time'])
                first=ev['full__first'][normal]
            assert not np.isnan(first).any()
            prob=(first<=2+1e-9).mean(1)
            result=evaluate(t[normal],prob,refs,t[0],end,2)
            comparison.append((t[normal],result['labels'],result['complete'],refs))
            info=dict(model=model,record=rec.name,participant=int(rec.name.split('_')[1]))
            groups[model].append((result['stats'],result['leads']))
            records.append(dict(**info,**pooled([result['stats']],[result['leads']],[],[])))
            events.extend({**info,**v} for v in result['events'])
            alarms.extend({**info,**v} for v in result['alarms'])
            origins.append(pd.DataFrame(dict(**info,t=t[normal],p=prob,target=result['labels'],complete=result['complete'],alarm=result['flags'])))
        for a,b in zip(*comparison):np.testing.assert_array_equal(a,b)
    summary=pd.DataFrame([dict(model=k,**pooled([v[0] for v in items],[v[1] for v in items],[],[])) for k,items in groups.items()])
    assert (summary.origins==7981).all() and (summary.scored_origins==7888).all() and (summary.reference_events==90).all()
    assert tuple(summary.loc[summary.model=='bistable',['covered','alarms','unmatched']].iloc[0])==(84,189,64)
    summary.to_csv(HERE/'warning_summary.csv',index=False)
    pd.DataFrame(records).to_csv(HERE/'warning_record_metrics.csv',index=False)
    pd.DataFrame(events).to_csv(HERE/'warning_events.csv',index=False)
    pd.DataFrame(alarms).to_csv(HERE/'warning_alarms.csv',index=False)
    pd.concat(origins).to_csv(HERE/'warning_origins.csv.gz',index=False)
    print(summary.to_string(index=False),flush=True)

if __name__=='__main__':main()
