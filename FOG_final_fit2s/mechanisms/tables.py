"""Compact paper tables with group means, denominators and paired intervals."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent
DATA=HERE/'results'


def summarise():
    records=sorted(p for p in (DATA/'records').iterdir() if (p/'SOURCE.json').is_file())
    assert len(records)==21
    for r in records:
        source=json.loads((r/'SOURCE.json').read_text())['source_metadata']
        raw=HERE.parent/'data/records'/(r.name+'.npz')
        cfg=HERE.parent/'records'/r.name/'peak_calibration.json'
        for key,path in [('raw_sha256',raw),('calibration_sha256',cfg)]:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==source[key], (r.name,key)
    radial=pd.read_csv(DATA/'matched_participant_metrics.csv')
    keys=['initial_status','metric']
    means=radial.groupby(keys,as_index=False).agg(event_mean=('event_mean','mean'),non_event_mean=('control_mean','mean'),
        participants_observed=('participant','size'),records=('records','sum'),matched_origins=('matched_origins','sum'))
    reported=means.merge(pd.read_csv(DATA/'matched_participant_intervals.csv'),on=keys,validate='one_to_one')
    np.testing.assert_allclose(reported.event_mean-reported.non_event_mean,reported.estimate,atol=1e-10)
    assert np.array_equal(reported.participants_observed,reported.participants)
    reported.to_csv(DATA/'radial_paired_summary.csv',index=False)

    lm=pd.read_csv(DATA/'landmark_origin_metrics.csv')
    lm=lm.loc[(lm.exposed_n>0)&(lm.unexposed_n>0)].copy()
    lm['exposed_risk']=lm.exposed_events/lm.exposed_n
    lm['unexposed_risk']=lm.unexposed_events/lm.unexposed_n
    keys=['initial_status','landmark_s','exposure']; risk=['exposed_risk','unexposed_risk']
    record=lm.groupby(keys+['participant','record'],as_index=False)[risk].mean()
    pt=record.groupby(keys+['participant'],as_index=False)[risk].mean()
    means=pt.groupby(keys,as_index=False)[risk].mean()
    stats=lm.groupby(keys,as_index=False).agg(matched_origins=('origin_index','count'),records=('record','nunique'),
        participants_with_both_groups=('participant','nunique'),exposed_paths=('exposed_n','sum'),
        exposed_events=('exposed_events','sum'),unexposed_paths=('unexposed_n','sum'),unexposed_events=('unexposed_events','sum'))
    reported=means.merge(stats,on=keys,validate='one_to_one').merge(pd.read_csv(DATA/'landmark_matched_intervals.csv'),on=keys,validate='one_to_one')
    np.testing.assert_allclose(reported.exposed_risk-reported.unexposed_risk,reported.estimate,atol=1e-10)
    assert np.array_equal(reported.participants_with_both_groups,reported.participants)
    reported.to_csv(DATA/'landmark_paired_summary.csv',index=False)

    p=json.loads((DATA/'phase_pooled.json').read_text())
    categories=p['categories']
    assert p['first_peak_later']+p['first_peak_earlier']+p['first_peak_same_time']==p['first_peak_both']
    rows=[]
    for header, counts, denominator in [
        ('paired_2s_event',[(k,p[k]) for k in ['both_event','stochastic_only','deterministic_only','neither_event']],p['paths']),
        ('event_flip',[('flipped_among_all',p['flips'])],p['paths']),
        ('event_flip',[('flipped_among_either_event',p['flips'])],p['any_event']),
        ('attribution_among_flips',[(k,v) for k,v in categories.items() if k!='same_outcome'],p['flips']),
        ('accepted_peak_over_5s',[(k,p[k]) for k in ['first_peak_both','first_peak_sto_only','first_peak_det_only','first_peak_neither']],p['paths']),
        ('peak_shift_both_detected',[(k,p[k]) for k in ['first_peak_later','first_peak_earlier','first_peak_same_time']],p['first_peak_both'])]:
        for metric,n in counts:
            rows.append(dict(analysis=header,metric=metric,path_pairs=n,denominator=denominator,percent=100*n/denominator))
    pd.DataFrame(rows).to_csv(DATA/'phase_outcomes_and_peak_times.csv',index=False)


if __name__=='__main__':
    summarise()
