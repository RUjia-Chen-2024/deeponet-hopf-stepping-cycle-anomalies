"""Paired 5 and 2.5 ms radial and phase mechanism checks at 8 origins per record."""
import json
import numpy as np
import pandas as pd
import hashlib
from analysis import HERE,ROOT,ROLLOUT,OUT,EPS,radial


def evaluate():
    rows=[];phase=[];landmarks=[]
    for rd in sorted(ROLLOUT.iterdir()):
        if not (rd/'READY.json').is_file():continue
        subset=HERE.parent/'rollout/sensitivity'/rd.name
        assert (subset/'READY.json').is_file()
        report=json.loads((subset/'READY.json').read_text())
        assert report['source_readiness_sha256']==hashlib.sha256((rd/'READY.json').read_bytes()).hexdigest()
        with np.load(subset/'paired.npz') as sb,np.load(rd/'meta.npz') as md,np.load(rd/'events.npz') as ev:
            idx=sb['i'].astype(int)
            normal=np.flatnonzero(md['normal'])
            np.testing.assert_array_equal(idx,normal[np.floor((np.arange(8)+.5)*len(normal)/8).astype(int)])
            meta={k:md[k][idx] for k in ['ages','coefficients','origin_time']}
            zref=sb['z_refined'];zc=np.load(rd/'z.npy',mmap_mode='r')[idx]
            np.testing.assert_allclose(zref[:,:,0],zc[:,:,0],atol=1e-7)
            settings=json.loads((ROOT/'records'/rd.name/'peak_calibration.json').read_text())
            variants=[(5.,zc,ev['full__first'][idx],ev['deterministic_phase__first'][idx],ev['full__peak'][idx],ev['deterministic_phase__peak'][idx]),
                      (2.5,zref,sb['full_refined__first'],sb['det_refined__first'],sb['full_refined__peak'],sb['det_refined__peak'])]
            grid=np.arange(201)*.01
            for step,z,tau,tau_d,ps,pd_ in variants:
                for j,i in enumerate(idx):
                    base=dict(step_ms=step,participant=rd.name.split('_')[1],record=rd.name,origin_index=i)
                    rr=np.linalg.norm(z[j,:,:201].astype(float),axis=-1)
                    beta=meta['coefficients'][j,np.arange(201)//5,0]
                    pref=radial.RadialPrefix(rr,beta,grid)
                    status=pref.status[0]
                    event=tau[j]<=2+EPS;control=~event;det=tau_d[j]<=2+EPS;flips=det!=event
                    deadline=settings['abnormal_gap']-meta['ages'][j]
                    finite=np.isfinite(ps[j])&np.isfinite(pd_[j])
                    straddles=(finite&flips&(deadline>EPS)&(deadline<=2+EPS)&
                        ((event&(ps[j]>deadline+EPS)&(pd_[j]<=deadline+EPS)) | (det&(pd_[j]>deadline+EPS)&(ps[j]<=deadline+EPS))))
                    phase.append(dict(**base,paths=len(event),events=int(event.sum()),any_phase_event=int((event|det).sum()),flips=int(flips.sum()),straddled=int(straddles.sum()),
                         endpoint_r=rr[:,-1].mean(),initial_inside=int(status=='inside')*128,
                         inside_ending_outside=int((rr[:,-1]>np.sqrt(-beta[-1])+1e-6).sum())*int(status=='inside'),
                         sustained_before_event=int((event&(pref.first_sustain<tau[j]-1e-6)).sum())))
                    if event.any() and control.any():
                        for metric in ('net_drop','sustained'):
                            acc=0.
                            for end in np.unique(tau[j,event]):
                                case=event&(tau[j]==end);feat=pref.at(float(end))[metric]
                                acc+=case.sum()*(feat[case].mean()-feat[control].mean())
                            rows.append(dict(**base,initial_status=status,metric=metric,difference=acc/event.sum()))
                    for lm in (.25,.5,1.):
                        at_risk=tau[j]>lm+1e-6
                        exposed=pref.first_sustain < lm-1e-6
                        yes=at_risk&exposed;no=at_risk&~exposed
                        if yes.any() and no.any():
                            landmarks.append(dict(**base,initial_status=status,landmark_s=lm,difference=event[yes].mean()-event[no].mean()))
    origin=pd.DataFrame(phase)
    assert (origin.groupby('step_ms').paths.sum()==21504).all() and origin.record.nunique()==21
    pooled=origin.groupby('step_ms').agg(paths=('paths','sum'),origins=('record','size'),events=('events','sum'),mean_endpoint_r=('endpoint_r','mean'),
        initial_inside=('initial_inside','sum'),inside_ending_outside=('inside_ending_outside','sum'),sustained_before_event=('sustained_before_event','sum'),
        any_phase_event=('any_phase_event','sum'),flips=('flips','sum'),straddled=('straddled','sum')).reset_index()
    for key,num,den in [('event_sustained','sustained_before_event','events'),('inside_to_outside','inside_ending_outside','initial_inside'),
                       ('flip_conditional','flips','any_phase_event'),('straddle_conditional','straddled','flips')]:
        pooled[key]=pooled[num]/pooled[den]
    pooled.to_csv(OUT/'paired_step_mechanisms.csv',index=False)
    for name,seq,group in [('radial',rows,'metric'),('landmarks',landmarks,'landmark_s')]:
        data=pd.DataFrame(seq)
        if data.empty:continue
        keys=['record','origin_index','initial_status',group]
        same=data.groupby(keys)['step_ms'].nunique().rename('n').reset_index()
        common=data.merge(same[same.n==2][keys],on=keys,validate='many_to_one')
        result=[]
        for support,df in [('own',data),('common',common)]:
            g=['step_ms','initial_status',group]
            rec=df.groupby(g+['participant','record'],as_index=False).difference.mean()
            pt=rec.groupby(g+['participant'],as_index=False).difference.mean()
            out=radial.cluster_bootstrap(pt,g,'difference');out['support']=support
            result.append(out)
        pd.concat(result).to_csv(OUT/f'paired_step_{name}.csv',index=False)


if __name__=='__main__':
    evaluate()
