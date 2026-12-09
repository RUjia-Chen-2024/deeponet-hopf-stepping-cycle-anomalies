"""Same-origin, geometry-independent radial-decay landmark comparison."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = {'bistable': HERE.parent/'rollout/records',
        'monostable': HERE/'rollout/records'}
LANDMARKS = (25, 50, 100)  # 100-Hz grid indices, in centiseconds
MODELS = tuple(BANK)
EPS = 1e-9
KEY = ['record', 'participant', 'origin', 'landmark_s', 'definition', 'survivors']
COMPARISONS = [('absolute_0.05','per_model',1), ('relative_5pct','per_model',1),
               ('absolute_0.05','per_model',5), ('absolute_0.05','both_models',1)]


def extract(model, record):
    path = BANK[model] / record
    audit = json.loads((path/'READY.json').read_text())
    with np.load(path/'meta.npz') as m, np.load(path/'events.npz') as ev:
        normal = m['normal'].astype(bool)
        assert np.array_equal(m['origin_time'], ev['origin_time'])
        t = m['origin_time'][normal]
        tau = ev['full__first'][normal]
        labels = m['references']
        checksum = str(m['raw_sha256'])
    assert not np.isnan(tau).any() and np.all(tau > 0) and tau.shape == (len(t),128)
    states = np.load(path/'z.npy',mmap_mode='r')
    assert states.shape == (len(normal),128,501,2)
    grid = sorted({l-j for l in LANDMARKS for j in (0,10,20)})
    radii = {}
    for i in grid:
        z = states[:,:,i,:][normal].astype(float)
        radii[i]=np.hypot(z[...,0],z[...,1])
        assert np.isfinite(radii[i]).all()
    return t,tau,radii,checksum,labels,audit['checkpoint_sha256']


def exposure(radii, l, definition):
    a,b,c = (radii[l-j] for j in (20,10,0))
    threshold = .05 if definition=='absolute_0.05' else .05*a
    return (a>b) & (b>c) & (a-c >= threshold)


def summarize_origins(record):
    bt, mt=(extract(model,record) for model in MODELS)
    np.testing.assert_array_equal(bt[0],mt[0])
    np.testing.assert_array_equal(bt[4],mt[4])
    assert bt[3]==mt[3] and bt[5]!=mt[5]
    rows=[]
    for l in LANDMARKS:
        alive_both=(bt[1]>l/100+EPS) & (mt[1]>l/100+EPS)
        for model,(t,tau,radii,_,_,_) in zip(MODELS,(bt,mt)):
            alive = tau>l/100+EPS
            events = (tau<=2+EPS) & alive
            for definition,survivors in [('absolute_0.05','per_model'),('relative_5pct','per_model'),
                                           ('absolute_0.05','both_models')]:
                exposed=exposure(radii,l,definition)
                eligible=alive if survivors=='per_model' else alive_both
                e,n=eligible & exposed, eligible & ~exposed
                frame=pd.DataFrame(dict(record=record,participant=int(record.split('_')[1]),origin=t,
                                  landmark_s=l/100,definition=definition,survivors=survivors,model=model,
                                  n_decay=e.sum(1),n_other=n.sum(1),
                                  events_decay=(e&events).sum(1),events_other=(n&events).sum(1)))
                assert (frame.n_decay+frame.n_other<=128).all()
                rows.append(frame)
    return pd.concat(rows,ignore_index=True)


def interval(values):
    x=np.asarray(values,dtype=float)
    samples=np.random.default_rng(2026).integers(0,len(x),(5000,len(x)))
    return [x.mean(), *np.quantile(x[samples].mean(1),[.025,.975])]


def model_result(fr):
    per_record=fr.groupby(['participant','record'])[['p_decay','p_other','rd']].mean().reset_index()
    per_person=per_record.groupby('participant')[['p_decay','p_other','rd']].mean()
    rd,lo,hi=interval(per_person.rd)
    return dict(origins=len(fr),records=len(per_record),participants=len(per_person),decay_paths=fr.n_decay.sum(),
                other_paths=fr.n_other.sum(),decay_events=fr.events_decay.sum(),other_events=fr.events_other.sum(),
                p_decay=per_person.p_decay.mean(),p_other=per_person.p_other.mean(),
                rd=rd,ci_low=lo,ci_high=hi),per_record,per_person


def run():
    recs=sorted(p.name for p in BANK['bistable'].glob('Pt_*') if (p/'READY.json').is_file())
    assert len(recs)==21
    out=HERE/'landmarks'
    out.mkdir(exist_ok=True)
    all_rows = pd.concat([summarize_origins(rec) for rec in recs],ignore_index=True)
    assert all_rows[['record','origin']].drop_duplicates().shape[0]==7981
    all_rows['p_decay']=all_rows.events_decay/all_rows.n_decay
    all_rows['p_other']=all_rows.events_other/all_rows.n_other
    all_rows['rd']=all_rows.p_decay-all_rows.p_other
    all_rows.to_csv(out/'origin_counts.csv.gz',index=False)
    summaries=[]; contrasts=[]; person_rows=[]; record_rows=[]
    for definition,survivors,minimum in COMPARISONS:
        for l in LANDMARKS:
            strata=dict(landmark_s=l/100,definition=definition,survivors=survivors,minimum_group_paths=minimum)
            f=all_rows.loc[(all_rows.definition==definition) & (all_rows.survivors==survivors)
                           & (all_rows.landmark_s==l/100) & (all_rows.n_decay>=minimum) & (all_rows.n_other>=minimum)].copy()
            f['common']=f.groupby(KEY).model.transform('size').eq(2)
            for origins,fr in [('model_available',f),('common_to_both',f.loc[f.common])]:
                for model,mr in fr.groupby('model'):
                    meta=dict(**strata,origin_set=origins,model=model)
                    summary,records,people=model_result(mr)
                    summaries.append(dict(**meta,**summary))
                    person_rows.append(people.reset_index().assign(**meta))
                    record_rows.append(records.assign(**meta))
                if origins=='common_to_both':
                    w=fr.pivot(index=KEY,columns='model',values='rd')
                    assert w.notna().all().all()
                    per=w.groupby(['participant','record']).mean().groupby('participant').mean()
                    d=per.monostable-per.bistable
                    rd,lo,hi=interval(d)
                    contrasts.append(dict(**strata,origins=len(w),participants=len(per),
                                     records=len(w.index.get_level_values('record').unique()),bistable_rd=per.bistable.mean(),
                                     monostable_rd=per.monostable.mean(),mono_minus_bi=rd,ci_low=lo,ci_high=hi))
    pd.DataFrame(summaries).to_csv(out/'model_landmarks.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'paired_comparison.csv',index=False)
    pd.concat(person_rows).to_csv(out/'participant_landmarks.csv',index=False)
    pd.concat(record_rows).to_csv(out/'record_landmarks.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(dict(records=21,participants=7,normal_origins=7981,
      paths_per_origin=128,event_horizon_s=2.,primary_landmark_s=.5,secondary=[.25,1.],
      analysis='two successive 100-ms decreases and total drop >= 0.05 on the preceding 200 ms',
      target='first simulated new onset strictly after landmark and at or before 2 s',
      group_sizes='primary >=1 path per exposure group; sensitivity >=5',
      comparison='within origin risk in decay minus no decay; equal records within equal participants',
      contrast='monostable minus bistable, same eligible origins, identical participant resamples',
      sensitivity='relative total drop >=5% of radius at landmark minus 200 ms; shared surviving path numbers',
      unit='probability fraction for all risk and interval fields',
      bootstrap='5000 participant percentile bootstrap, seed 2026',
      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    print(pd.DataFrame(contrasts).to_string(index=False))


if __name__=='__main__':
    run()
