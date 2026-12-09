"""Export the observed Pt_33 trial 4 example and its actual 2-s confirmation sequence."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
import os
RUN=Path(os.environ.get("HOPF_STUDY_ROOT", HERE.parents[1] / "FOG_final_fit2s"))
sys.path.insert(0,str(RUN/'rollout/frozen'))
from analyze_results import evaluate


def main():
    rec='Pt_33_FD33_4'
    src=RUN/'rollout/records'/rec
    out=RUN/'warning/results/case_Pt_33_FD33_4';out.mkdir(exist_ok=True,parents=True)
    settings=json.loads((RUN/'records'/rec/'peak_calibration.json').read_text())
    with np.load(src/'meta.npz') as d:
        time=d['origin_time']; raw=d['raw']; normal=d['normal']; refs=d['references']; end=float(d['raw_end'])
        coeff=d['coefficients']; ages=d['ages']
    with np.load(src/'events.npz') as e:
        first=e['full__first'];np.testing.assert_array_equal(time,e['origin_time'])
    risk=(first<=2+1e-9).mean(1)
    ev=evaluate(time[normal],risk[normal],refs,time[0],end,2)
    target=next(r for r in ev['events'] if r['covered'])
    origin=float(target['first_alarm']);onset=float(target['reference_onset'])
    i=np.flatnonzero(np.isclose(time,origin,rtol=0,atol=1e-8)).item()
    assert normal[i] and normal[i-1] and abs(time[i]-time[i-1]-.05)<1e-7 and risk[i-1]>.8 and risk[i]>.8
    z=np.asarray(np.load(src/'z.npy',mmap_mode='r')[i]);force=np.asarray(np.load(src/'force.npy',mmap_mode='r')[i])
    s=np.arange(501)*.01
    with np.load(src/'peaks_full.npz') as pk:
        offsets=pk['offsets'][i*128:(i+1)*128+1]
        peaks=pk['values'][offsets[0]:offsets[-1]]
        offsets=offsets-offsets[0]
    evt=first[i]<=2+1e-9; n=int(evt.sum())
    selected=[]
    for mask in [evt,~evt]:
        paths=np.flatnonzero(mask)
        if len(paths):selected.append(int(paths[0]))
    zru=np.sqrt(-np.r_[np.repeat(coeff[i,:,0],5),coeff[i,-1,0]])
    force_delta=np.abs(force[...,0]-force[...,1])/settings['peak_scale']
    scalar=dict(record=rec,forecast_origin_s=origin,previous_origin_s=float(time[i-1]),reference_onset_s=onset,
                lead_s=onset-origin,window_s=2,previous_event_paths=int((first[i-1]<=2+1e-9).sum()),
                event_paths=n,draws=128,previous_risk=float(risk[i-1]),risk=float(risk[i]),peak_age_s=float(ages[i]),
                first_deadline_offset_s=float(settings['abnormal_gap']-ages[i]),representative_path_ids=selected,
                selection='First member of each nonempty 2-s event class in the fixed Monte Carlo order.',
                force_scale=float(settings['peak_scale']))
    (out/'case.json').write_text(json.dumps(scalar,indent=2))
    np.savez_compressed(out/'paths.npz',origin=origin,s=s,z=z,force=force,event=first[i],previous_event=first[i-1],peaks=peaks,
                        offsets=offsets,ru=zru,coefficients=coeff[i],ages=ages[i],raw=raw,origin_times=time[normal],risks=risk[normal],
                        true_reference_intervals=refs,alarm_times=time[normal][ev['flags']],peak_scale=settings['peak_scale'])
    pd.DataFrame(dict(origin_time=time[normal],risk=risk[normal],alarm=ev['flags'])).to_csv(out/'rolling_risk.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','pdf.fonttype':42,'axes.titlelocation':'left'})
    fig,axes=plt.subplots(5,1,figsize=(8.4,10.5),layout='constrained')
    red='#ad453b';blue='#267bb0';grey='#66727c'
    ax=axes[0]; rel=raw[:,0]-origin; crop=(rel>=-1.13-1e-8)&(rel<=5+1e-8)
    for k,color in [(1,blue),(2,'#b5672c')]:
        past=crop&(rel<=1e-8);ahead=crop&(rel>=-1e-8)
        ax.plot(rel[past],raw[past,k],c=color,label=('Force x' if k==1 else 'Force y'),lw=1.2)
        ax.plot(rel[ahead],raw[ahead,k],c=color,ls='--',lw=.9)
    ax.axvline(0,c='k',lw=.8);ax.axvspan(-1.13,0,color='#e9eff3',zorder=-1)
    ax.set(xlim=(-1.13,5),ylabel='Measured force',title='(a) Observed force history and held-out future')
    ax.legend(frameon=False,loc='upper right',ncol=2)
    ax=axes[1];radius=np.linalg.norm(z,axis=-1)
    ax.plot(s,radius[:24].T,c='#cdd5da',lw=.45,zorder=0)
    for j in selected:ax.plot(s,radius[j],c=red if evt[j] else blue,lw=1.4,label=f'Path {j+1} · '+('event' if evt[j] else 'no event')+' within 2 s')
    ax.plot(s,zru,'--',color=grey,lw=1,label='Unstable radius')
    ax.set(xlim=(0,5),ylim=(0,max(radius[:24].max(),zru.max())*1.36),ylabel='Latent radius',title='(b) Radial evolution across stochastic paths')
    ax.legend(frameon=False,loc='upper right',fontsize=8,ncol=2)
    ax=axes[2]
    for j in selected:
        color=red if evt[j] else blue
        ax.plot(s[1:],force_delta[j],color=color,lw=1)
        pts=peaks[offsets[j]:offsets[j+1]]
        idx=np.rint(pts/.01).astype(int)-1
        ax.scatter(pts,force_delta[j,idx],c=color,edgecolors='white',linewidths=.6,s=22,zorder=4)
    ax.axhline(settings['height'],ls='--',c=grey,lw=.8,label='Peak height cutoff')
    if 0<scalar['first_deadline_offset_s']<=5:ax.axvline(scalar['first_deadline_offset_s'],c='k',ls=':',lw=.9,label='Initial deadline')
    ax.set(xlim=(0,5),ylim=(0,max(force_delta[selected].max(),settings['height'])*1.24),ylabel='Scaled |x − y|',title='(c) Decoded force difference and accepted peaks')
    ax.legend(frameon=False,loc='upper right',fontsize=8)
    ax=axes[3];finite=first[i][np.isfinite(first[i])]
    bins=np.arange(0,5.00001,.1)
    ax.hist(finite[finite<=2+1e-9],bins=bins,color=red,label=f'By 2 s ({n}/128)')
    ax.hist(finite[finite>2+1e-9],bins=bins,color='#a6afb4',label=f'After 2 s ({((first[i]>2)&np.isfinite(first[i])).sum()}/128)')
    ax.axvline(2,c='k',ls='--',lw=.8);ax.set(xlim=(0,5),xlabel='Time relative to forecast origin (s)',ylabel='Paths',
             title='(d) First new deadline crossing on each path')
    ax.legend(frameon=False,fontsize=8)
    ax.text(.985,.74,f'No event by 5 s ({np.count_nonzero(~np.isfinite(first[i]))}/128)',transform=ax.transAxes,
            ha='right',fontsize=8,color=grey)
    for a in axes[:3]:a.set_xlabel('Time relative to forecast origin (s)')
    ax=axes[4];tn=time[normal];q=risk[normal];view=(tn>=origin-3)&(tn<=onset+2)
    tx=tn[view];qx=q[view].copy()
    qx[np.r_[False,np.diff(tx)>.075]]=np.nan
    ax.plot(tx,qx,c=blue,lw=1.3,label='2-s risk')
    ax.axhline(.8,c=grey,ls='--',lw=.9,label='0.80 threshold')
    more=ev['flags']&view&~np.isclose(tn,origin)
    ax.scatter(tn[more],q[more],marker='o',facecolors='white',edgecolors='black',s=24,zorder=4,label='Other warning')
    ax.scatter([origin],[risk[i]],marker='D',s=32,color='black',zorder=4,label='First matched warning')
    ax.axvline(onset,color=red,lw=1.2,label='Reference onset')
    ax.set(ylim=(-.04,1.07),xlim=(origin-3,onset+2),xlabel='Recording time (s)',ylabel='Probability',
           title='(e) Rolling warning and reference onset')
    ax.legend(frameon=False,fontsize=8,ncol=2,loc='best')
    for fmt in ['pdf','svg','png']:fig.savefig(out/('case.'+fmt),dpi=200)
    plt.close(fig)

if __name__=='__main__':main()
