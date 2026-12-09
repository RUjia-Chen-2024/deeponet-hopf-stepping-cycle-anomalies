"""Participant-cluster intervals and event pairing for independently trained radial models."""
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
def compare():
    r=pd.read_csv(HERE/'warning_record_metrics.csv')
    e=pd.read_csv(HERE/'warning_events.csv')
    flag=e.pivot(index=['participant','record','reference_onset'],columns='model',values='covered').astype(bool)
    lead=e.pivot(index=['participant','record','reference_onset'],columns='model',values='lead_s')
    parts=sorted(r.participant.unique())
    boot=np.random.default_rng(2026).integers(0,len(parts),(5000,len(parts)))
    paired={}
    for model,records in r.groupby('model'):
        s=records.groupby('participant')[['reference_events','covered','alarms','unmatched','scored_origins','brier_sum','exposure_s']].sum().loc[parts].to_numpy()
        def transform(arr):
            n,cover,alarm,unmatched,total,err,exposure=arr.T
            return np.stack([cover/n*100,alarm/exposure*60,unmatched/exposure*60,err/total],axis=-1)
        paired[model]=(transform(s.sum(0,keepdims=True))[0],transform(s[boot].sum(1)))
    actual=paired['monostable'][0]-paired['bistable'][0]
    b=paired['monostable'][1]-paired['bistable'][1]
    ci=np.quantile(b,[.025,.975],axis=0)
    rows=[dict(metric=m,mono_minus_bi=a,ci_low=lo,ci_high=hi) for m,a,lo,hi in zip(('coverage_pp','alarms_per_normal_min','unmatched_per_normal_min','brier'),actual,*ci)]
    shared=flag.bistable&flag.monostable
    d=(lead.monostable-lead.bistable).loc[shared]
    bank=[d.loc[i].to_numpy() if i in d.index.get_level_values('participant') else np.zeros(0) for i in parts]
    sampled=np.array([np.median(np.concatenate([bank[i] for i in ix])) for ix in boot])
    lo,hi=np.quantile(sampled,[.025,.975])
    rows.append(dict(metric='paired_median_lead_difference_shared_events_s',mono_minus_bi=d.median(),ci_low=lo,ci_high=hi))
    pd.DataFrame(rows).to_csv(HERE/'warning_paired_intervals.csv',index=False)
    pd.DataFrame([dict(total=len(flag),both=shared.sum(),bistable_only=(flag.bistable&~flag.monostable).sum(),monostable_only=(~flag.bistable&flag.monostable).sum(),neither=(~flag.bistable&~flag.monostable).sum(),shared_event_median_paired_lead_difference_mono_minus_bi_s=d.median())]).to_csv(HERE/'warning_paired_events.csv',index=False)
if __name__=='__main__':compare()
