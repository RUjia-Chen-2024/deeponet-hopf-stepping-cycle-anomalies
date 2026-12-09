"""Causal peak context, fitting-prefix scale, and differentiable auxiliary event objective."""
import numpy as np
import torch
from scipy.signal import find_peaks
from torch.nn import functional as F
from cycle_label_protocol import label_specification


def fit_peak_settings(raw,stop,cycle=1.13,reference_rule='paper_2020'):
    specification=label_specification(cycle,reference_rule)
    fs=float(1/np.median(np.diff(raw[:,0])));d=np.abs(raw[:stop,1]-raw[:stop,2])
    distance=max(2,round(.45*cycle*fs))
    peaks,_=find_peaks(d,distance=distance,prominence=max(.15*np.std(d),1e-8))
    scale=float(d[peaks].mean()) if len(peaks) else max(float(np.max(d)),1e-8)
    return {'cycle':cycle,'fs':fs,'peak_scale':max(scale,1e-8),'distance_samples':distance,
            'height':.4,'prominence':.08,'onset_delay':specification['onset_delay_seconds'],'abnormal_gap':specification['abnormal_gap_seconds'],
            'reference_rule':reference_rule,'onset_convention':specification['onset_convention'],
            'calibration_stop':int(stop),'calibration_end_time':float(raw[stop-1,0]),'coarse_fit_peaks':len(peaks)}


def observed_contexts(raw,ids,stride,settings):
    d=np.abs(raw[:,1]-raw[:,2])/settings['peak_scale'];length=round(2*settings['cycle']*settings['fs'])+1
    contexts=[];ages=[]
    for index in ids:
        stop=(int(index)+1)*stride;prefix=d[:stop]
        peaks,_=find_peaks(prefix,distance=settings['distance_samples'],height=settings['height'],prominence=settings['prominence'])
        ages.append(float(raw[stop-1,0]-raw[peaks[-1],0]) if len(peaks) else np.nan)
        recent=prefix[-length:]
        contexts.append(np.pad(recent,(length-len(recent),0),mode='edge'))
    return np.array(contexts,dtype='float32'),np.array(ages,dtype='float32')


def soft_cycle_risk(force_paths,contexts,ages,settings,fine_dt,event_horizon=1.):
    """Piecewise differentiable peak-presence proxy used only for training.

    Local-maximum locations form a detached mask. Height and local prominence
    remain differentiable; the hard SciPy rule is always used at evaluation.
    """
    B,M,N,_=force_paths.shape;d=(force_paths[...,0]-force_paths[...,1]).abs()/settings['peak_scale']
    history=contexts[:,None,:].expand(-1,M,-1);seq=torch.cat((history,d),-1);flat=seq.reshape(B*M,1,-1)
    w=max(3,round(.25*settings['cycle']/fine_dt));left=-F.max_pool1d(F.pad(-flat,(w-1,0),mode='replicate'),w,stride=1)
    right=-F.max_pool1d(F.pad(-flat,(0,w-1),mode='replicate'),w,stride=1)
    prominence=flat-torch.maximum(left,right)
    local=(flat>=F.max_pool1d(flat,3,stride=1,padding=1)).detach()
    strength=torch.sigmoid((flat-settings['height'])/.05)*torch.sigmoid((prominence-settings['prominence'])/.02)*local
    strength=strength.reshape(B,M,-1)[...,-N:]
    times=torch.arange(1,N+1,device=d.device,dtype=d.dtype)*fine_dt
    onset=settings['onset_delay']-ages;deadline=settings['abnormal_gap']-ages
    valid=torch.isfinite(ages)&(onset>1e-9)&(onset<=event_horizon+1e-9)&(deadline<=N*fine_dt+1e-9)
    window=(times[None,:]<=deadline[:,None]+1e-9)&(times[None,:]>=.45*settings['cycle']-ages[:,None]-1e-9)
    probability=(1-(strength*window[:,None,:]).amax(-1)).mean(1)
    return torch.where(valid,probability,torch.zeros_like(probability)),valid
