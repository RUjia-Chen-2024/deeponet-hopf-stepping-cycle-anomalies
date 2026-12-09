"""Analyse sections 3.1–3.3 from the final fit-calibrated, 2-s forecast archive."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROLLOUT = HERE.parent/'rollout'/'records'
OUT = HERE/'results'
from vendor import stages, radial
from vendor.peak_pairing import CATEGORIES, scan_gap, classify_flip
from vendor.warnings_protocol import evaluate

ARGS = dict(horizon=2.,dt=.01,block_s=.05,sustain_s=.2,min_drop=.05,
            kappa=1.,landmarks=[.25,.5,1.],plot=False,save_paths=False)
TARGET_CASE = 'Pt_33_FD33_4'
EPS = 1e-9


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n',encoding='utf8')


def phase(record, indices, meta, events, settings, out):
    data = {}
    m = 128
    for variant in ('full','deterministic_phase'):
        with np.load(record/f'peaks_{variant}.npz') as d:
            offsets, peaks = d['offsets'],d['values']
        assert len(offsets) == len(meta['normal'])*m+1 and offsets[-1]==len(peaks)
        data[variant] = (offsets,peaks)
    counts = dict.fromkeys(CATEGORIES.values(),0)
    paired = []
    exact = 0
    peak_delta_hist = np.zeros(1001,dtype=np.int64)
    for i in indices:
        row = {}
        for v in data:
            row[v] = events[v+'__first'][i]<=2+EPS
        s,d = row.values()
        flip = s!=d
        ps,pd_ = events['full__peak'][i],events['deterministic_phase__peak'][i]
        both = np.isfinite(ps) & np.isfinite(pd_)
        delta = ps[both] - pd_[both]
        cs=np.rint(delta*100).astype(int)
        np.testing.assert_allclose(delta,cs/100,rtol=0,atol=1e-6)
        peak_delta_hist += np.bincount(cs+500,minlength=1001)
        paired.append(dict(record=record.name,participant=record.name.split('_')[1],
                           origin_time=meta['origin_time'][i],paths=m,
                           both_event=int((s&d).sum()),stochastic_only=int((s&~d).sum()),
                           deterministic_only=int((~s&d).sum()),neither_event=int((~s&~d).sum()),
                           first_peak_both=int(both.sum()),first_peak_sto_only=int((np.isfinite(ps)&~both).sum()),
                           first_peak_det_only=int((np.isfinite(pd_)&~both).sum()),
                           first_peak_later=int((delta>EPS).sum()),first_peak_earlier=int((delta< -EPS).sum()),
                           sum_delta_peak_s=float(delta.sum()),risk_difference=float(s.mean()-d.mean())))
        age = float(meta['ages'][i])
        gap = settings['abnormal_gap']
        counts['same_outcome'] += int((~flip).sum())
        for j in np.flatnonzero(flip):
            lists, infos = [],[]
            for v,(offsets,values) in data.items():
                k=i*m+j
                peaks=values[offsets[k]:offsets[k+1]]
                info=scan_gap(peaks,age,gap,5.)
                assert np.isclose(info[0], events[v+'__first'][i,j],atol=1e-6,rtol=0)
                lists.append(peaks);infos.append(info)
            category=classify_flip(*lists,age,gap,*infos)[0]
            counts[CATEGORIES[category]]+=1
            exact+=1
    pd.DataFrame(paired).to_csv(out/'phase_origins.csv',index=False)
    pd.DataFrame({'delta_s':np.arange(-500,501)/100,'path_pairs':peak_delta_hist}).to_csv(out/'phase_peak_timing.csv',index=False)
    assert sum(counts.values())==len(indices)*m and exact==len(indices)*m-counts['same_outcome']
    save_json(out/'phase_categories.json',counts)


def per_record(name):
    rec = ROLLOUT/name
    done = rec/'READY.json'
    if not done.is_file():
        raise FileNotFoundError(done)
    config=json.loads(done.read_text())
    assert config['record']==name and config['seed']==2026 and not config.get('pilot',False)
    assert config['draws']==128 and abs(config['step_s']-.005)<1e-10 and abs(config['output_dt']-.01)<1e-10
    marker = hashlib.sha256(done.read_bytes()).hexdigest()
    final = OUT/'records'/name
    if (final/'SOURCE.json').is_file():
        assert json.loads((final/'SOURCE.json').read_text())['rollout_marker_sha256']==marker
        return
    with np.load(rec/'meta.npz') as d:
        meta={k:d[k] for k in d.files}
    with np.load(rec/'events.npz') as d:
        events={k:d[k] for k in ('full__first','full__peak','deterministic_phase__first','deterministic_phase__peak')}
    settings_path=ROOT/'records'/name/'peak_calibration.json'
    settings=json.loads(settings_path.read_text())
    assert hashlib.sha256((ROOT/'records'/name/'model.pt').read_bytes()).hexdigest()==config['checkpoint_sha256']
    z=np.load(rec/'z.npy',mmap_mode='r')
    normal=meta['normal'].astype(bool)
    idx=np.flatnonzero(normal)
    t,reference=meta['origin_time'],meta['references']
    reference_file=ROOT/'records'/name/'reference_events.csv'
    expected=pd.read_csv(reference_file,float_precision='round_trip')[['onset','offset']].to_numpy()
    np.testing.assert_allclose(reference,expected,rtol=0,atol=1e-8)
    labels=stages.phase_labels(t,reference,2.)
    assert np.array_equal(normal,labels!='abnormal')
    np.testing.assert_array_equal(meta['stage'].astype(str),labels)
    assert z.shape==(len(t),128,501,2)
    z0=meta['z0'].astype(float)
    np.testing.assert_allclose(z[:,0,0],z0,rtol=1e-6,atol=1e-7)
    beta,freq,sigma=meta['current_params'].astype(float).T
    first_beta=meta['coefficients'][:,0,0].astype(float)
    r0=np.linalg.norm(z0,axis=1)
    ru=np.sqrt(-beta)
    frame=pd.DataFrame(dict(record=name,participant=name.split('_')[1],origin_time=t,stage=labels,
                            beta0=beta,r0=r0,ru=ru,d=r0-ru,inner=r0<ru,freq=freq,sigma=sigma))
    OUT.mkdir(exist_ok=True)
    (OUT/'records').mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        path=Path(temp)
        np.savez(path/(name+'.npz'),record=name,participant=name.split('_')[1],
                 z=z[idx],beta=meta['coefficients'][idx,:,0],s=np.arange(501)*.01,
                 origin_time=t[idx],event_time=events['full__first'][idx])
        radial.describe_record(path/(name+'.npz'),path,ARGS)
        result=path/'records'/name
        frame.to_csv(result/'stages.csv',index=False)
        phase(rec,idx,meta,events,settings,result)
        inner=r0[idx]<np.sqrt(-first_beta[idx])-1e-6
        r2=np.linalg.norm(z[idx,:,200,:].astype(float),axis=-1)
        ru2=np.sqrt(-meta['coefficients'][idx,40,0].astype(float))[:,None]
        save_json(result/'endpoint.json',dict(initial_inside_paths=int(inner.sum())*128,
                    initial_inner_ending_outer=int((inner[:,None]&(r2>ru2+1e-6)).sum()),
                    near_boundary_origins=int((abs(r0[idx]-np.sqrt(-first_beta[idx]))<=1e-6).sum())))
        if name==TARGET_CASE:
            build_case(rec,z,meta,events,idx,settings,result)
        save_json(result/'SOURCE.json',dict(rollout_marker_sha256=marker,
                  source_metadata=config,normal_origins=len(idx),all_origins=len(t),
                  test_events=int((reference[:,0]>=float(meta['test_boundary'])-EPS).sum()),
                  calibration_sha256=hashlib.sha256(settings_path.read_bytes()).hexdigest(),
                  reference_sha256=hashlib.sha256(reference_file.read_bytes()).hexdigest()))
        result.rename(final)
    print('Complete',name,flush=True)


def build_case(rec,z,meta,events,idx,settings,result):
    t,refs=meta['origin_time'],meta['references']
    ev=events['full__first'][idx]
    risk=(ev<=2+EPS).mean(1)
    scored=evaluate(t[idx],risk,refs,float(meta['test_boundary']),float(meta['raw_end']),2.)
    covered=[e for e in scored['events'] if e['covered']]
    if not covered:raise ValueError(f'No matched warning for requested record {rec.name}')
    case=min(covered,key=lambda e:e['reference_onset'])
    time=case['first_alarm']
    i=int(np.argmin(abs(t-time))); assert abs(t[i]-time)<1e-6 and i in idx
    onset=case['reference_onset']
    first=events['full__first'][i]
    force=np.load(rec/'force.npy',mmap_mode='r')[i]
    with np.load(rec/'peaks_full.npz') as peaks:
        offsets=peaks['offsets'][i*128:(i+1)*128+1]
        values=peaks['values'][offsets[0]:offsets[-1]]
    raw=meta['raw']; assert raw.shape[1]==3
    samples=raw[(raw[:,0]>=time-1.13-EPS)&(raw[:,0]<=time+5+EPS)]
    s=np.arange(501)*.01
    np.savez_compressed(result/'case.npz',origin=time,onset=onset,raw=samples,s=s,z=z[i],force=force,
        event=first,peaks=values,offsets=offsets-offsets[0],ru=np.sqrt(-np.r_[np.repeat(meta['coefficients'][i,:,0],5),meta['coefficients'][i,-1,0]]),
        deadline=settings['abnormal_gap']-meta['ages'][i],peak_height=settings['height']*settings['peak_scale'],
        times=t[idx],risk=risk,alarm=scored['flags'],covered=case['covered'])
    save_json(result/'case.json',dict(record=rec.name,reference_onset_s=onset,shown_origin=time,
        covered=case['covered'],first_matched_alarm=case['first_alarm'],lead_s=case['lead_s'],
        paths_with_2s_event=int((first<=2+EPS).sum()),paths=128,risk=float((first<=2+EPS).mean())))


def aggregate():
    records=sorted(p for p in (OUT/'records').iterdir() if (p/'SOURCE.json').exists())
    sources=[json.loads((r/'SOURCE.json').read_text()) for r in records]
    assert len(records)==21 and sum(s['test_events'] for s in sources)==90
    radial.aggregate(OUT,ARGS)
    df=pd.concat([pd.read_csv(rd/'stages.csv',dtype={'participant':str}) for rd in records])
    assert len(df)==sum(s['all_origins'] for s in sources)==13580
    df.groupby(['stage']).size().rename('origins').to_csv(OUT/'stage_origin_counts.csv')
    num=['beta0','r0','ru','d','inner','freq','sigma']
    by_rec=df.groupby(['record','participant','stage'])[num].mean().reset_index()
    scope=by_rec.groupby('record').stage.nunique()
    complete=by_rec[by_rec.record.isin(scope[scope==3].index)]
    assert complete.record.nunique()>0 and complete.participant.nunique()>1
    by_rec.assign(all_three_stages=by_rec.record.isin(complete.record)).loc[:,['record','participant','stage','all_three_stages']].to_csv(OUT/'stage_support.csv',index=False)
    by_part=complete.groupby(['participant','stage'])[num].mean().reset_index()
    by_rec.to_csv(OUT/'stage_record_means.csv',index=False)
    by_part.to_csv(OUT/'stage_participant_means.csv',index=False)
    means=by_part.groupby('stage')[num].mean().reindex(stages.PHASES)
    means.to_csv(OUT/'stage_means.csv')
    d=by_part[by_part.stage=='pre'].set_index('participant')[num]-by_part[by_part.stage=='normal'].set_index('participant')[num]
    np.testing.assert_allclose(d.r0-d.ru,d.d,atol=1e-12)
    pd.DataFrame([dict(metric=c,estimate=d[c].mean(),ci_low=stages.ci(d[c])[0],ci_high=stages.ci(d[c])[1]) for c in num]).to_csv(OUT/'pre_minus_normal.csv',index=False)
    ph=pd.concat([pd.read_csv(rd/'phase_origins.csv',dtype={'participant':str}) for rd in records])
    assert len(ph)==sum(s['normal_origins'] for s in sources)==7981 and ph.paths.sum()==128*len(ph)
    by_part=ph.groupby(['participant','record']).risk_difference.mean().groupby('participant').mean()
    intervals=radial.cluster_bootstrap(pd.DataFrame({'metric':'risk_difference','difference':by_part}),['metric'],'difference').iloc[0]
    counts={k:sum(json.loads((r/'phase_categories.json').read_text())[k] for r in records) for k in CATEGORIES.values()}
    flips=int(ph.stochastic_only.sum()+ph.deterministic_only.sum()); union=int(flips+ph.both_event.sum())
    assert len(ph)*128-counts['same_outcome']==flips
    total={k:int(ph[k].sum()) for k in ('paths','both_event','stochastic_only','deterministic_only','neither_event','first_peak_both','first_peak_det_only','first_peak_sto_only')}
    hist=pd.concat([pd.read_csv(rd/'phase_peak_timing.csv') for rd in records]).groupby('delta_s').path_pairs.sum()
    hist.to_csv(OUT/'phase_peak_timing.csv')
    assert hist.sum()==total['first_peak_both']
    ranks=(int(hist.sum())-1)*np.array([.25,.5,.75]);cum=hist.cumsum().to_numpy();grid=hist.index.to_numpy()
    quartiles=grid[np.searchsorted(cum,np.floor(ranks),side='right')]*(1-(ranks%1))+grid[np.searchsorted(cum,np.ceil(ranks),side='right')]*(ranks%1)
    save_json(OUT/'phase_pooled.json',dict(**total,any_event=union,flips=flips,flips_given_all=flips/total['paths'],flips_given_any=flips/union if union else None,
                  first_peak_neither=total['paths']-total['first_peak_both']-total['first_peak_det_only']-total['first_peak_sto_only'],
                  first_peak_later=int(hist[hist.index>0].sum()),first_peak_earlier=int(hist[hist.index<0].sum()),first_peak_same_time=int(hist.loc[0.]),
                  mean_first_peak_delta_s=float((hist*hist.index).sum()/hist.sum()),first_peak_delta_quartiles_s=quartiles.tolist(),
                  first_deadline_straddles_given_flip=counts['initial_gap_later_arrival']/flips if flips else None,categories=counts,
                  participant_weighted_risk_difference=float(intervals.estimate),risk_difference_ci95=[intervals.lower_95,intervals.upper_95]))
    end=[json.loads((r/'endpoint.json').read_text()) for r in records]
    save_json(OUT/'endpoint_pooled.json',{k:sum(row[k] for row in end) for k in end[0]})
    print('Scored 21 retrained records',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record')
    opt=parser.parse_args()
    if opt.record: per_record(opt.record)
    else: aggregate()
