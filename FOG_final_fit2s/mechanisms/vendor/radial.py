#!/usr/bin/env python3
"""Pre-event radial diagnostics, completed from the supplied truncated script.

One NPZ per record: z (N,M,L,2), beta (N,K), event_time (N,M), s (L),
origin_time (N). Initial states MUST be included. event_time is the first NEW
SIMULATED path event, not the reference onset. Positive infinity = no event.

Dependencies: numpy, pandas; matplotlib only for --plot. No torch required.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import numpy as np
import pandas as pd

EPS = 1e-6
METRICS = ('cross', 'sustained', 'sustained_at_last', 'inside_at_last',
           'inside_s', 'longest_inside_s', 'min_r', 'max_entry_drop',
           'inward_drift', 'net_drop')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def beta_on_grid(beta,s,block_s=.05):
    """Right-continuous coefficient values, beta[k] on [k*block_s,(k+1)*block_s)."""
    beta=np.asarray(beta,dtype=float);s=np.asarray(s,dtype=float)
    if beta.ndim!=1:raise ValueError('beta for one origin must be one-dimensional')
    if len(beta)==len(s):b=beta
    elif len(beta)==len(s)-1:b=np.r_[beta,beta[-1]]
    elif len(beta)==int(np.ceil((s[-1]-EPS)/block_s)):
        k=np.floor((s+EPS)/block_s).astype(int);b=beta[np.minimum(k,len(beta)-1)]
    else:raise ValueError(f'Cannot align {len(beta)} coefficients to {len(s)} states')
    if not np.all(np.isfinite(b)&(b>-1)&(b<0)):raise ValueError('beta must be finite and in (-1,0)')
    return b


class RadialPrefix:
    """Prefix diagnostics for M paths at one origin, using sampled states."""
    def __init__(self,r,beta,s,sustain_s=.2,min_drop=.05,kappa=1.):
        self.r=np.asarray(r,dtype=float);self.s=np.asarray(s,dtype=float)
        beta=np.asarray(beta,dtype=float)
        if self.r.ndim!=2 or self.r.shape[1]!=len(self.s):raise ValueError('Radius/grid shape mismatch')
        if len(self.s)<2 or abs(self.s[0])>EPS or not np.all(np.diff(self.s)>0):raise ValueError('Grid must start at zero and increase')
        if not np.isfinite(self.r).all() or np.any(self.r<0):raise ValueError('Invalid radius')
        if beta.shape!=self.s.shape or not np.all(np.isfinite(beta)&(beta>-1)&(beta<0)):raise ValueError('Invalid beta grid')
        if sustain_s<=0 or min_drop<0 or kappa<=0:raise ValueError('Invalid analysis thresholds')
        self.ru=np.sqrt(-beta);self.m,self.l=self.r.shape
        idx=np.arange(self.l)[None,:]
        self.inside=self.r<self.ru[None,:]-EPS
        d0=self.r[:,0]-self.ru[0]
        self.status=np.where(d0>EPS,'outside',np.where(d0< -EPS,'inside','boundary'))
        crossing=self.inside&(idx>0)&(self.status[:,None]=='outside')
        self.first_cross=np.where(crossing.any(1),self.s[crossing.argmax(1)],np.inf)
        starts=np.maximum.accumulate(np.where(~self.inside,idx+1,0),axis=1)
        starts=np.minimum(starts,self.l-1)
        elapsed=np.where(self.inside,self.s[None,:]-self.s[starts],0.)
        entry_r=np.take_along_axis(self.r,starts,axis=1)
        drop=np.where(self.inside,entry_r-self.r,0.)
        self.qual=self.inside&(elapsed>=sustain_s-EPS)&(drop>=min_drop-EPS)
        self.first_sustain=np.where(self.qual.any(1),self.s[self.qual.argmax(1)],np.inf)
        self.longest=np.maximum.accumulate(elapsed,axis=1)
        self.max_drop=np.maximum.accumulate(np.maximum(drop,0.),axis=1)
        self.min_r=np.minimum.accumulate(self.r,axis=1)
        g=kappa*self.r*(1-self.r**2)*(self.r**2+beta[None,:])
        # Restrict to the inner region: exclude ordinary restoration from r>1.
        self.inward=np.where(self.inside,np.maximum(-g,0.),0.)
        dt=np.diff(self.s)[None,:]
        self.cum_inside=np.c_[np.zeros(self.m),np.cumsum(self.inside[:,:-1]*dt,axis=1)]
        self.cum_inward=np.c_[np.zeros(self.m),np.cumsum(self.inward[:,:-1]*dt,axis=1)]

    def at(self,cutoff):
        """Strictly before cutoff, never count a crossing/qualification AT event.

        Sample features use the last grid point < cutoff-EPS. Integrals use
        left rectangles up to cutoff, including a clipped last interval.
        A run cannot qualify by extrapolating residence beyond its last sample.
        """
        v=np.broadcast_to(np.asarray(cutoff,dtype=float),(self.m,))
        if not np.all(np.isfinite(v)&(v>=0)&(v<=self.s[-1]+EPS)):raise ValueError('Cutoff outside rollout')
        v=np.minimum(v,self.s[-1])
        j=np.searchsorted(self.s,v-EPS,side='left')-1
        available=j>=0;j=np.maximum(j,0);m=np.arange(self.m)
        ji=np.clip(np.searchsorted(self.s,v,side='right')-1,0,self.l-1)
        remainder=np.maximum(v-self.s[ji],0.)
        inside_s=self.cum_inside[m,ji]+self.inside[m,ji]*remainder
        inward=self.cum_inward[m,ji]+self.inward[m,ji]*remainder
        # At zero there is no strictly prior observation.
        last=np.where(available,self.r[m,j],np.nan)
        return dict(cross=self.first_cross<v-EPS,
                    first_cross_s=np.where(self.first_cross<v-EPS,self.first_cross,np.inf),
                    sustained=self.first_sustain<v-EPS,
                    first_sustain_s=np.where(self.first_sustain<v-EPS,self.first_sustain,np.inf),
                    sustained_at_last=available&self.qual[m,j],inside_at_last=available&self.inside[m,j],
                    inside_s=inside_s,longest_inside_s=np.where(available,self.longest[m,j],0.),
                    min_r=np.where(available,self.min_r[m,j],np.nan),
                    max_entry_drop=np.where(available,self.max_drop[m,j],0.),inward_drift=inward,
                    net_drop=self.r[:,0]-last,last_observed_s=np.where(available,self.s[j],np.nan))


def describe_record(path,out,args):
    """Analyze one NPZ; equal-origin matched comparisons avoid path pseudoreplication."""
    source_sha=sha(path)
    with np.load(path,allow_pickle=False) as d:
        z=d['z'];beta=d['beta'];tau=d['event_time'].astype(float)
        s=d['s'].astype(float) if 's' in d else np.arange(z.shape[2])*args['dt']
        origin=d['origin_time'].astype(float) if 'origin_time' in d else np.arange(len(z),dtype=float)
        name=str(d['record'].item()) if 'record' in d else path.stem
        hit=re.search(r'Pt[_ ](\d+)',name)
        participant=str(d['participant'].item()) if 'participant' in d else hit.group(1) if hit else name
    if z.ndim!=4 or z.shape[-1]!=2 or tau.shape!=z.shape[:2] or beta.shape[0]!=len(z):raise ValueError('Invalid NPZ dimensions')
    if len(s)!=z.shape[2] or len(origin)!=len(z) or not np.all(np.diff(origin)>0):raise ValueError('Invalid time axis')
    if not np.isfinite(z).all() or not np.isfinite(origin).all():raise ValueError('Nonfinite states/origin times')
    if not np.allclose(z[:,:,0],z[:,:1,0],rtol=0,atol=EPS):raise ValueError('This matched design requires a shared initial state within each origin')
    if abs(s[0])>EPS or not np.all(np.diff(s)>0) or args['horizon']>s[-1]+EPS:raise ValueError('Invalid rollout grid')
    if np.isneginf(tau).any() or np.any(np.isfinite(tau)&((tau<=0)|(tau>s[-1]+EPS))):raise ValueError('event_time must be a positive path onset, inf or nan')
    h=args['horizon'];record_dir=out/'records'/name;record_dir.mkdir(parents=True,exist_ok=False)
    sums=defaultdict(lambda:defaultdict(float));matched=[];landmarks=[];path_parts=[];examples={}
    for i in range(len(z)):
        r=np.linalg.norm(z[i].astype(float),axis=-1)
        bg=beta_on_grid(beta[i],s,args['block_s'])
        p=RadialPrefix(r,bg,s,args['sustain_s'],args['min_drop'],args['kappa'])
        valid=~np.isnan(tau[i]);event=valid&(tau[i]<=h+EPS);control=valid&~event
        cutoff=np.where(event,tau[i],h);features=p.at(cutoff)
        for group,mask in [('all',valid),('event',event),('no_event',control),
                           ('outside_event',event&(p.status=='outside')),('inside_event',event&(p.status=='inside')),
                           ('outside_no_event',control&(p.status=='outside')),('inside_no_event',control&(p.status=='inside'))]:
            row=sums[group];row['paths']+=int(mask.sum())
            row['origins_contributing']+=int(mask.any())
            row['initial_inside']+=int((mask&(p.status=='inside')).sum())
            row['initial_outside']+=int((mask&(p.status=='outside')).sum())
            for key in METRICS:
                vals=np.asarray(features[key],float)[mask];good=vals[np.isfinite(vals)]
                row[key+'_sum']+=float(good.sum());row[key+'_n']+=len(good)
        # For each EVENT path, compare with all no-event controls from the SAME
        # origin evaluated at THAT event's time. First average cases within origin.
        # Stratify by initial position; every current model shares z0 within origin.
        if event.any() and control.any():
            case_values={k:[] for k in METRICS};control_values={k:[] for k in METRICS}
            for end in np.unique(tau[i,event]):
                use=event&(tau[i]==end);at=p.at(float(end));count=int(use.sum())
                for k in METRICS:
                    case_values[k].extend(np.asarray(at[k],float)[use].tolist())
                    control_values[k].extend([float(np.mean(np.asarray(at[k],float)[control]))]*count)
            common=dict(record=name,participant=participant,origin_index=i,origin_time=float(origin[i]),
                        initial_status=str(p.status[0]),event_paths=int(event.sum()),control_paths=int(control.sum()),
                        mean_cutoff_s=float(tau[i,event].mean()))
            for k in METRICS:
                a=float(np.mean(case_values[k]));b=float(np.mean(control_values[k]))
                matched.append(dict(**common,metric=k,event_mean=a,control_mean=b,difference=a-b))
        # Landmark features are available strictly BEFORE landmark; exclude paths
        # with an event on/before landmark, then examine remaining time to h.
        for ell in args['landmarks']:
            if not 0<ell<h:raise ValueError('Each landmark must lie inside (0,horizon)')
            past=p.at(ell);at_risk=valid&(tau[i]>ell+EPS)
            later=(tau[i]>ell+EPS)&(tau[i]<=h+EPS)
            for status in ('all','outside','inside','boundary'):
                eligible=at_risk if status=='all' else at_risk&(p.status==status)
                if not eligible.any():continue
                for exposure in ('cross','sustained'):
                    exposed=eligible&past[exposure];unexposed=eligible&~past[exposure]
                    landmarks.append(dict(record=name,participant=participant,origin_index=i,
                         origin_time=float(origin[i]),landmark_s=ell,initial_status=status,exposure=exposure,
                         exposed_n=int(exposed.sum()),exposed_events=int((exposed&later).sum()),
                         unexposed_n=int(unexposed.sum()),unexposed_events=int((unexposed&later).sum())))
        if args['save_paths']:
            path_parts.append(pd.DataFrame(dict(record=name,participant=participant,origin_index=i,
                 origin_time=origin[i],path_index=np.arange(z.shape[1]),event_time=tau[i],event=event,
                 known=valid,initial_status=p.status,cutoff_s=cutoff,**features)))
        categories={'outside_event_sustained':event&(p.status=='outside')&features['sustained'],
                    'outside_event_transient':event&(p.status=='outside')&features['cross']&~features['sustained'],
                    'inside_event_sustained':event&(p.status=='inside')&features['sustained'],
                    'event_without_sustained':event&~features['sustained'],
                    'no_event_sustained':control&features['sustained'],'no_event_no_sustained':control&~features['sustained']}
        for category,mask in categories.items():
            if category not in examples and mask.any():
                m=int(np.flatnonzero(mask)[0]);examples[category]=dict(record=name,participant=participant,
                     origin_time=origin[i],path_index=m,s=s,r=r[m],ru=p.ru,event_time=tau[i,m],
                     first_cross=p.first_cross[m],first_sustain=p.first_sustain[m],category=category)
    rows=[]
    for group,values in sums.items():
        row=dict(record=name,participant=participant,group=group,unknown_paths=int(np.isnan(tau).sum()),**values)
        for key in METRICS:row[key+'_mean']=values[key+'_sum']/values[key+'_n'] if values[key+'_n'] else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(record_dir/'metrics.csv',index=False)
    pd.DataFrame(matched).to_csv(record_dir/'matched_origins.csv',index=False)
    pd.DataFrame(landmarks).to_csv(record_dir/'landmark_origins.csv',index=False)
    if path_parts:pd.concat(path_parts,ignore_index=True).to_csv(record_dir/'path_metrics.csv.gz',index=False,compression='gzip')
    for key,ex in examples.items():np.savez_compressed(record_dir/f'example_{key}.npz',**ex)
    if sha(path)!=source_sha:raise ValueError('Source latent data changed during analysis')
    save_json(record_dir/'COMPLETE.json',dict(record=name,participant=participant,origins=len(z),
        paths_per_origin=z.shape[1],source_sha256=source_sha,source=str(path),unknown_paths=int(np.isnan(tau).sum()),
        script_sha256=sha(__file__),settings=args))
    print(name,'radial analysis complete',flush=True)
    return name


def worker(job):
    return describe_record(*job)


def cluster_bootstrap(frame,group_keys,value,kind='mean'):
    """Equal-participant means; observations within participant stay together."""
    results=[];rng=np.random.default_rng(2026)
    for key,g in frame.groupby(group_keys,dropna=False):
        if not isinstance(key,tuple):key=(key,)
        x=g[value].dropna().to_numpy(float)
        if not len(x):continue
        samples=x[rng.integers(len(x),size=(5000,len(x)))].mean(1)
        lo,hi=np.quantile(samples,[.025,.975])
        results.append(dict(zip(group_keys,key),estimate=float(x.mean()),lower_95=float(lo),upper_95=float(hi),
                            participants=len(x),bootstrap_samples=5000,weighting='equal participants; records equal within participant'))
    return pd.DataFrame(results)


def aggregate(out,args):
    record_dirs=sorted(p for p in (out/'records').iterdir() if (p/'COMPLETE.json').is_file())
    records=pd.concat([pd.read_csv(p/'metrics.csv',dtype={'participant':str}) for p in record_dirs],ignore_index=True)
    records.to_csv(out/'record_metrics.csv',index=False)
    sums=[k for k in records.columns if k.endswith('_sum') or k.endswith('_n')]+['paths','initial_inside','initial_outside']
    pooled=records.groupby('group',as_index=False)[sums].sum()
    for k in METRICS:pooled[k+'_mean']=pooled[k+'_sum']/pooled[k+'_n'].replace(0,np.nan)
    pooled.to_csv(out/'pooled_metrics.csv',index=False)
    # Matching excludes origins with only event paths or only controls. Report
    # its actual support; this is a conditional descriptive comparison.
    matched=[]
    for p in record_dirs:
        try:matched.append(pd.read_csv(p/'matched_origins.csv',dtype={'participant':str}))
        except pd.errors.EmptyDataError:pass
    if matched:
        origins=pd.concat(matched,ignore_index=True);origins.to_csv(out/'matched_origin_metrics.csv',index=False)
        record=origins.groupby(['record','participant','initial_status','metric'],as_index=False).agg(
            matched_origins=('origin_index','size'),event_mean=('event_mean','mean'),control_mean=('control_mean','mean'),difference=('difference','mean'))
        record.to_csv(out/'matched_record_metrics.csv',index=False)
        participant=record.groupby(['participant','initial_status','metric'],as_index=False).agg(
            records=('record','size'),matched_origins=('matched_origins','sum'),event_mean=('event_mean','mean'),control_mean=('control_mean','mean'),difference=('difference','mean'))
        participant.to_csv(out/'matched_participant_metrics.csv',index=False)
        cluster_bootstrap(participant,['initial_status','metric'],'difference').to_csv(out/'matched_participant_intervals.csv',index=False)
    landmark=pd.concat([pd.read_csv(p/'landmark_origins.csv',dtype={'participant':str}) for p in record_dirs],ignore_index=True)
    landmark.to_csv(out/'landmark_origin_metrics.csv',index=False)
    keys=['landmark_s','initial_status','exposure'];counts=['exposed_n','exposed_events','unexposed_n','unexposed_events']
    lrecord=landmark.groupby(['record','participant']+keys,as_index=False)[counts].sum()
    lrecord.to_csv(out/'landmark_record_metrics.csv',index=False)
    lp=lrecord.groupby(keys,as_index=False)[counts].sum()
    for label in ('exposed','unexposed'):lp[label+'_risk']=lp[label+'_events']/lp[label+'_n'].replace(0,np.nan)
    lp['risk_difference']=lp.exposed_risk-lp.unexposed_risk
    lp.to_csv(out/'landmark_pooled.csv',index=False)
    both=landmark[(landmark.exposed_n>0)&(landmark.unexposed_n>0)].copy()
    both['risk_difference']=both.exposed_events/both.exposed_n-both.unexposed_events/both.unexposed_n
    lmr=both.groupby(['record','participant']+keys,as_index=False).agg(matched_origins=('origin_index','size'),risk_difference=('risk_difference','mean'))
    lmp=lmr.groupby(['participant']+keys,as_index=False).agg(records=('record','size'),matched_origins=('matched_origins','sum'),risk_difference=('risk_difference','mean'))
    lmr.to_csv(out/'landmark_matched_records.csv',index=False);lmp.to_csv(out/'landmark_matched_participants.csv',index=False)
    cluster_bootstrap(lmp,keys,'risk_difference').to_csv(out/'landmark_matched_intervals.csv',index=False)
    if args['plot']:plot_outputs(out,record_dirs)
    completions=[json.loads((p/'COMPLETE.json').read_text()) for p in record_dirs]
    save_json(out/'COMPLETE.json',dict(status='complete',records=len(record_dirs),participants=len(set(r['participant'] for r in completions)),
              origins=sum(r['origins'] for r in completions),paths=sum(r['origins']*r['paths_per_origin'] for r in completions),
              settings=args,script_sha256=sha(__file__),training_performed=False))


def plot_outputs(out,record_dirs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    if (out/'matched_participant_metrics.csv').exists():
        frame=pd.read_csv(out/'matched_participant_metrics.csv')
        fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
        for ax,key in zip(axs.flat,['cross','sustained','inside_s','longest_inside_s','inward_drift','net_drop']):
            for j,status in enumerate(('outside','inside')):
                g=frame[(frame.initial_status==status)&(frame.metric==key)]
                ax.scatter(np.full(len(g),j),g.difference,s=28,color='#287aa0' if j==0 else '#b16a4e',alpha=.8)
                if len(g):ax.plot([j-.15,j+.15],[g.difference.mean()]*2,color='black',lw=2)
            ax.axhline(0,color='#777777',ls='--',lw=.8);ax.set(xticks=[0,1],xticklabels=['Initially outside','Initially inside'],title=key,ylabel='Event minus matched control')
        fig.suptitle('Same origin, same cutoff | one point per participant')
        for ext in ('png','pdf'):fig.savefig(out/f'radial_matched.{ext}',dpi=190,bbox_inches='tight')
        plt.close(fig)
    chosen={}
    for p in record_dirs:
        for f in sorted(p.glob('example_*.npz')):
            if f.stem not in chosen:chosen[f.stem]=f
    for stem,path in chosen.items():
        with np.load(path,allow_pickle=False) as d:
            fig,ax=plt.subplots(figsize=(9,3.7),layout='constrained')
            ax.plot(d['s'],d['r'],label='Latent radius',color='#1d7295')
            ax.plot(d['s'],d['ru'],'--',label='Instantaneous unstable radius',color='#333333')
            for key,label,color in [('event_time','Simulated event','#c64a45'),('first_cross','First inward crossing','#2b9857'),('first_sustain','First sustained criterion','#9060a6')]:
                if np.isfinite(float(d[key])):ax.axvline(float(d[key]),label=label,color=color,ls=':')
            ax.set(xlabel='Simulated time (s)',ylabel='Radius',title=f"{d['record'].item()} | origin={float(d['origin_time']):.2f} s | {d['category'].item()}")
            ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.15)
            for ext in ('png','pdf'):fig.savefig(out/f'{stem}.{ext}',dpi=190,bbox_inches='tight')
            plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--horizon',type=float,default=2.);p.add_argument('--dt',type=float,default=.01)
    p.add_argument('--block-s',type=float,default=.05);p.add_argument('--sustain-s',type=float,default=.2)
    p.add_argument('--min-drop',type=float,default=.05);p.add_argument('--kappa',type=float,default=1.)
    p.add_argument('--landmarks',nargs='+',type=float,default=[.25,.5,1.])
    p.add_argument('--workers',type=int,default=1);p.add_argument('--plot',action='store_true');p.add_argument('--save-paths',action='store_true')
    ns=p.parse_args();files=sorted(ns.input.glob('*.npz')) if ns.input.is_dir() else [ns.input]
    if not files:raise FileNotFoundError('No NPZ inputs')
    if ns.out.resolve()==ns.input.resolve():raise ValueError('Output must differ from input')
    ns.out.mkdir(parents=True,exist_ok=False)
    args={k:v for k,v in vars(ns).items() if k not in ('input','out','workers')}
    save_json(ns.out/'RUN.json',dict(status='running',inputs=[str(f) for f in files],settings=args,script_sha256=sha(__file__)))
    jobs=[(f,ns.out,args) for f in files]
    with ProcessPoolExecutor(max_workers=ns.workers,mp_context=multiprocessing.get_context('spawn')) as pool:list(pool.map(worker,jobs))
    aggregate(ns.out,args)
    print('Completed:',ns.out,flush=True)


if __name__=='__main__':main()
