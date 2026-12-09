"""Render editable SVG and PDF manuscript figures from the new results only."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE/'results'
OUT=HERE/'figures'
BLUE,RED,GOLD,GREY='#35678b','#a75049','#b17e37','#73808a'
plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.family':'DejaVu Sans','font.size':9,
                     'axes.spines.right':False,'axes.spines.top':False,'axes.titlelocation':'left',
                     'axes.titlesize':10,'legend.frameon':False,'axes.axisbelow':True})


def save(fig,name):
    OUT.mkdir(exist_ok=True)
    for fmt in ('pdf','svg','png'):
        fig.savefig(OUT/f'{name}.{fmt}',dpi=220)
    plt.close(fig)


def stages():
    data=pd.read_csv(DATA/'stage_means.csv',index_col='stage').loc[['normal','pre','abnormal']]
    delta=pd.read_csv(DATA/'pre_minus_normal.csv',index_col='metric')
    fig,axs=plt.subplots(2,2,figsize=(8.9,6.3),constrained_layout=True)
    names=['Normal','Pre-anomaly','Anomaly']; ix=np.arange(3)
    a,b,c,d=axs.flat
    a.plot(ix,data.beta0,marker='o',color=BLUE);a.set(ylabel='Initial radial coefficient β₀')
    b.plot(ix,data.r0,marker='o',label='Initial radius',color=BLUE)
    b.plot(ix,data.ru,ls='--',marker='s',label='Reference radius',color=GOLD)
    b.legend();b.set(ylabel='Latent radius')
    bars=c.bar(ix,100*data.inner,color=[GREY,GOLD,RED],width=.6)
    c.bar_label(bars,fmt='%.1f%%',padding=3);c.set(ylim=(0,112),ylabel='Origins (%)')
    for ax,title in zip((a,b,c),('a   Radial coefficient','b   Initial and reference radii','c   Origins inside the reference radius')):
        ax.set_xticks(ix,names);ax.set_title(title);ax.grid(axis='y',alpha=.18)
    start,end=data.d.iloc[0],data.d.iloc[1]
    first=start+delta.loc['r0','estimate']
    tops=[start,first,end,end]; bottoms=[0,start,first,0]
    for j,(low,high,col) in enumerate(zip(bottoms,tops,[GREY,BLUE,GOLD,RED])):
        d.bar(j,high-low,bottom=low,color=col,width=.6)
        value=high-low
        on_top=(high>=low)
        d.annotate(f'{value:+.3f}',(j,high),xytext=(0,5 if on_top else -6),textcoords='offset points',
                   ha='center',va='bottom' if on_top else 'top',fontsize=8)
        if j<3:d.plot([j+.3,j+.7],[high,high],color=GREY,lw=.8,ls=':')
    d.set_title('d   Change in relative distance');d.set(ylabel='d = r₀ − rᵤ')
    d.axhline(0,lw=.8,color='0.65');d.set_xticks(range(4),['Normal d','Δr₀','−Δrᵤ','Pre-anomaly d'])
    values=[start,first,end,0.]
    pad=(max(values)-min(values))*.18
    d.set_ylim(min(values)-pad,max(values)+pad)
    save(fig,'stages')


def mechanism():
    mat=pd.read_csv(DATA/'matched_participant_metrics.csv').groupby(['initial_status','metric'])[['event_mean','control_mean']].mean()
    marks=pd.read_csv(DATA/'landmark_matched_intervals.csv')
    p=json.loads((DATA/'phase_pooled.json').read_text())
    fig,axs=plt.subplots(2,2,figsize=(9.0,6.5),constrained_layout=True)
    a,b,c,d=axs.flat
    for ax,metric,scale,ylabel,title in [(a,'sustained',100,'Paths (%)','a   Sustained pre-event radial decay'),(b,'net_drop',1,'Net radial decrease','b   Matched radial decrease')]:
        for side,col,delta,name in [('event_mean',RED,-.17,'Event'),('control_mean',GREY,.17,'Non-event')]:
            vals=[mat.loc[(group,metric),side]*scale if (group,metric) in mat.index else np.nan for group in ('outside','inside')]
            bars=ax.bar(np.arange(2)+delta,vals,width=.31,color=col,label=name)
            ax.bar_label(bars,fmt='%.1f' if scale==100 else '%.2f',padding=3,fontsize=8)
        ax.set_xticks([0,1],['Initially outside','Initially inside'])
        ax.margins(y=.24);ax.grid(axis='y',alpha=.18);ax.legend(ncol=2,fontsize=8)
        ax.set(ylabel=ylabel);ax.set_title(title);ax.axhline(0,color='0.5',lw=.8)
    m=marks[marks.exposure=='sustained']
    for status,k,col in [('inside',-.018,BLUE),('outside',.018,GOLD)]:
        rows=m[m.initial_status==status].sort_values('landmark_s')
        y=100*rows.estimate
        c.errorbar(rows.landmark_s+k,y,yerr=[y-100*rows.lower_95,100*rows.upper_95-y],fmt='o',capsize=3,color=col,label='Initially '+status)
    c.grid(axis='y',alpha=.18);c.set(xlabel='Landmark time from forecast origin (s)',ylabel='Risk difference (pp, 95% CI)',xticks=[.25,.5,1])
    c.set_title('c   Event risk from landmark to 2 s');c.axhline(0,color='0.5',lw=.8);c.legend(fontsize=8)
    d.set_title('d   Outcomes after phase replacement')
    vals=[p['flips_given_any'],p['first_deadline_straddles_given_flip']]
    for y,(v,txt,n,den) in enumerate(zip(vals,['Event outcome changed','First peaks on opposite sides of deadline'],[p['flips'],p['categories']['initial_gap_later_arrival']],[p['any_event'],p['flips']])):
        pos=1-y
        d.barh(pos,100,color='#e0e4e7',height=.25)
        if v is not None:d.barh(pos,100*v,color=RED if y==0 else BLUE,height=.25)
        label='Undefined' if v is None else f'{100*v:.2f}%  ({n:,} / {den:,})'
        d.text(0,pos+.20,txt,fontsize=8)
        d.text(0,pos-.24,label,va='top',fontsize=8)
    d.set(xlim=(0,100),ylim=(-.55,1.54),xlabel='Paired paths (%)',yticks=[])
    d.spines['left'].set_visible(False)
    save(fig,'amplitude_phase')


def case():
    record=DATA/'records/Pt_33_FD33_4'
    with np.load(record/'case.npz') as data:
        q={k:data[k] for k in data.files}
    o,onset=float(q['origin']),float(q['onset'])
    s=q['s'];r=np.linalg.norm(q['z'].astype(float),axis=-1);ev=q['event']
    fig=plt.figure(figsize=(12.1,7.0),constrained_layout=True)
    gs=fig.add_gridspec(2,6);a=fig.add_subplot(gs[0,:2]);b=fig.add_subplot(gs[0,2:4]);c=fig.add_subplot(gs[0,4:]);d=fig.add_subplot(gs[1,:3]);e=fig.add_subplot(gs[1,3:])
    t=q['raw'][:,0]-o; shown=(t>=-1.13-1e-8)&(t<=min(2.5,onset-o+.5))
    a.axvspan(-1.13,0,color='#e2edf4');a.axvline(0,color='0.35',ls=':')
    for i,col,label in [(1,BLUE,'X'),(2,GOLD,'Y')]:
        a.plot(t[shown],q['raw'][shown,i],color=col,label=label,lw=1.1)
    a.axvline(onset-o,ls='--',color=RED,label='Reference onset');a.legend(fontsize=7)
    a.set(xlabel='Time from origin (s)',ylabel='Observed force');a.set_title('a   Observed history and subsequent force')
    b.fill_between(s,*np.quantile(r,[.1,.9],axis=0),color='#dde6ec',label='10th–90th percentile')
    b.plot(s,q['ru'],color=GOLD,ls='--',label='Reference radius')
    for mask,col,name in [(ev<=2+1e-9,RED,'Event ≤2 s'),(ev>2+1e-9,BLUE,'No event ≤2 s')]:
        ids=np.flatnonzero(mask)
        if len(ids)==0:continue
        j=int(ids[0])
        b.plot(s,r[j],color=col,label=name,lw=1.1)
        sig=np.abs(q['force'][j,:,0]-q['force'][j,:,1]);c.plot(s[1:],sig,color=col,lw=.9,label=name)
        times=q['peaks'][q['offsets'][j]:q['offsets'][j+1]];k=np.rint(times/.01).astype(int)-1
        c.scatter(times,sig[k],color=col,s=11,zorder=3)
    b.legend(fontsize=7,loc='upper left',ncol=2);b.set_ylim(top=max(r.max(),q['ru'].max())*1.22)
    b.set(xlabel='Forecast time (s)',ylabel='Radius');b.set_title('b   Stochastic latent trajectories')
    c.axhline(float(q['peak_height']),color='0.55',ls=':',lw=.8)
    if 0<q['deadline']<=5:c.axvline(float(q['deadline']),ls='--',color='0.35',label='Initial deadline')
    c.legend(fontsize=7);c.set(xlabel='Forecast time (s)',ylabel='Decoded |X − Y|');c.set_title('c   Accepted peaks on decoded paths')
    d.hist(ev[np.isfinite(ev)],bins=np.arange(0,5.001,.1),color=BLUE)
    d.axvline(2,color=RED,ls='--');d.text(.98,.92,f'{sum(ev<=2+1e-9)}/128 within 2 s\n{sum(~np.isfinite(ev))}/128 without event by 5 s',transform=d.transAxes,va='top',ha='right')
    d.set(xlabel='First simulated onset (s)',ylabel='Paths',xlim=(0,5));d.set_title('d   First new cycle anomaly')
    time=q['times'];recent=(time>=onset-5)&(time<=onset+2)
    risk=q['risk'].copy();gaps=np.r_[False,np.diff(time)>.075];risk[gaps]=np.nan
    e.plot(time[recent],risk[recent],color=BLUE,lw=1.1,label='2-s risk')
    alarms=recent&q['alarm'];e.scatter(time[alarms],q['risk'][alarms],color=RED,s=21,label='Alarm')
    e.axvline(onset,color='0.35',ls='--',label='Reference onset');e.axhline(.8,color=GOLD,ls=':',label='Threshold')
    selected=np.flatnonzero(np.isclose(time,o,rtol=0,atol=1e-8))[0]
    e.scatter([o],[q['risk'][selected]],facecolors='none',edgecolors='black',s=85,linewidths=1.2,zorder=4,label='Selected alarm')
    e.annotate('',xy=(onset,1.075),xytext=(o,1.075),arrowprops=dict(arrowstyle='<->',color='0.25',lw=.8))
    e.text((onset+o)/2,1.10,f'{onset-o:.3f}-s lead',ha='center',va='bottom',fontsize=8)
    e.set(ylim=(-.05,1.20),xlim=(onset-5,onset+2),xlabel='Time in recording (s)',ylabel='Probability')
    e.set_title('e   Rolling risk at reference-normal origins');e.legend(fontsize=7,ncol=2,loc='lower right')
    save(fig,'participant33_trial4')


if __name__=='__main__':
    stages();mechanism();case()
