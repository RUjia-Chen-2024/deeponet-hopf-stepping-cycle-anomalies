"""Accepted-peak timelines and explicit ordinal-gap attribution.

Uses the frozen detector's signal, find_peaks settings, history and acceptance
filter verbatim. Ordinal matching after a renewal is descriptive, not proof
that two detected peaks represent the same physical cycle.
"""
import numpy as np
from scipy.signal import find_peaks

EPS=1e-9
H=2.0
CATEGORIES={0:'same_outcome',1:'initial_gap_later_arrival',2:'initial_gap_missing_within_rollout',
            3:'renewed_gap_lengthening',4:'renewed_gap_missing_within_rollout',
            5:'deadline_shift_across_window',6:'ordinal_gap_not_aligned',7:'other'}


def accepted_peaks(force,context,age,settings,ds):
    signal=np.abs(force[:,0]-force[:,1])/settings['peak_scale']
    sequence=np.r_[context,signal]
    peaks,_=find_peaks(sequence,distance=settings['distance_samples'],
                       height=settings['height'],prominence=settings['prominence'])
    times=(peaks-len(context)+1)*ds
    use=(peaks>=len(context)) & (times>=.45*settings['cycle']-float(age)-EPS)
    return times[use]


def scan_gap(peaks,age,gap,end):
    """Update deadline after every accepted peak, including later cycles."""
    last=-float(age)
    for k,p in enumerate(np.r_[peaks,np.inf]):
        deadline=last+gap
        if deadline>end+EPS:break
        if deadline>EPS and p>deadline+EPS:return deadline,k,last,float(p)
        if not np.isfinite(p):break
        last=float(p)
    return np.inf,-1,np.nan,np.nan


def classify_flip(ps,pd,age,gap,fs,fd,horizon=H):
    """Failing/other refer to the condition with/without a <=horizon event.

    Returns event-category, failing variant (1=stochastic, -1=deterministic),
    failed gap ordinal, both deadlines/next arrivals and interval changes.
    No-peak means not observed on the finite 5-s simulated rollout.
    """
    es=fs[0]<=horizon+EPS;ed=fd[0]<=horizon+EPS
    if es==ed:return (0,0,-1,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan)
    direction=1 if es else -1
    failing,other,info=(ps,pd,fs) if es else (pd,ps,fd)
    deadline,k,previous,next_a=info
    if k>len(other):
        return (6,direction,k,deadline,np.nan,next_a,np.nan,np.nan,np.nan)
    prev_b=-float(age) if k==0 else float(other[k-1])
    next_b=float(other[k]) if k<len(other) else np.inf
    deadline_b=prev_b+gap
    late_b=next_b>deadline_b+EPS
    delta_next=next_a-next_b if np.isfinite(next_a) and np.isfinite(next_b) else np.nan
    delta_gap=delta_next-(previous-prev_b) if np.isfinite(delta_next) else np.nan
    if late_b and deadline_b>horizon+EPS:category=5
    elif not late_b:
        if k==0:category=1 if np.isfinite(next_a) else 2
        else:category=3 if np.isfinite(next_a) else 4
        if k==0 and np.isfinite(next_a):assert delta_next>EPS
        if np.isfinite(delta_gap):assert delta_gap>EPS
    else:category=7
    return (category,direction,k,deadline,deadline_b,next_a,next_b,delta_next,delta_gap)


def batch_details(force_s,force_d,contexts,ages,settings,ds):
    n,m,steps,_=force_s.shape
    keys=['first_s','first_d','peak_s','peak_d','count2_s','count2_d','count5_s','count5_d',
          'category','direction','failed_gap','deadline_failing','deadline_other',
          'next_failing','next_other','delta_next_failing_minus_other','delta_gap_failing_minus_other']
    out={k:np.full((n,m),np.nan) for k in keys}
    offsets_s=[0];offsets_d=[0];flat_s=[];flat_d=[]
    for i in range(n):
        for j in range(m):
            ps=accepted_peaks(force_s[i,j],contexts[i],ages[i],settings,ds)
            pd=accepted_peaks(force_d[i,j],contexts[i],ages[i],settings,ds)
            fs=scan_gap(ps,ages[i],settings['abnormal_gap'],steps*ds)
            fd=scan_gap(pd,ages[i],settings['abnormal_gap'],steps*ds)
            info=classify_flip(ps,pd,ages[i],settings['abnormal_gap'],fs,fd)
            values=[fs[0],fd[0],ps[0] if len(ps) else np.inf,pd[0] if len(pd) else np.inf,
                    np.sum(ps<=H+EPS),np.sum(pd<=H+EPS),len(ps),len(pd),*info]
            for k,v in zip(keys,values):out[k][i,j]=v
            flat_s.extend(ps);flat_d.extend(pd);offsets_s.append(len(flat_s));offsets_d.append(len(flat_d))
    return out,dict(offsets_s=np.asarray(offsets_s,dtype=np.int64),offsets_d=np.asarray(offsets_d,dtype=np.int64),
                    accepted_s=np.asarray(flat_s),accepted_d=np.asarray(flat_d))
