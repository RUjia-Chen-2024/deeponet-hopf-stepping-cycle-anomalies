"""Draw the frozen-parameter illustration. Use --simulate --draw to generate and render synthetic paths locally."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from scipy.signal import find_peaks

import os
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HOPF_FIGURE_DIR", HERE.parent / "generated"))
OUT.mkdir(parents=True, exist_ok=True)

RU=np.sqrt(.3)


def simulate(original=False):
    if original:
        import torch
        torch.set_num_threads(1)
    sys.path.insert(0,str(HERE.parents[1]/'FOG_final_fit2s/rollout/frozen'))
    if original:
        from split_autograd import split_paths
    s=np.arange(501)*.01
    target=np.array([.33+.64*np.minimum(s/4.6,1),.33+.19*(1-np.exp(-s/1.4)),
                     .33*np.maximum(0,1-s/4.1)+.017*s/5])
    samples=4096
    chosen=[None]*6;quality=np.full(6,np.inf)
    rng=torch.Generator().manual_seed(2026) if original else np.random.default_rng(2026)
    for begin in range(0,samples,128):
        if original:
            cfg=torch.tensor([[[-.3,1.,.15]]]).expand(1,100,3).contiguous()
            initial=torch.tensor([[.33,0.]])
            dw=torch.randn((1000,1,128,2),generator=rng)*np.sqrt(.005)
            with torch.no_grad():
                z=split_paths(initial,cfg,dw,.005)[0].numpy()
            z=np.concatenate([np.broadcast_to(initial.numpy(),(128,1,2)),z],axis=1)
        else:
            from simulate_numpy import simulate_chunk
            z=simulate_chunk(rng,128)
        for k,path in enumerate(z):
            r=np.linalg.norm(path,axis=1);u=np.abs(.16+.77*path[:,0])
            peaks=find_peaks(u,height=.4,prominence=.08,distance=45)[0]
            peaks=peaks[s[peaks]>=.45]
            times=s[peaks]
            episodes=[]
            last=0.
            for nxt in np.r_[times,np.inf]:
                if last+1.5<5.-1e-8 and nxt>last+1.5+1e-8:
                    episodes.append((last+1.5,min(nxt,5.)))
                last=nxt
            plateau=not len(episodes)
            rules=[np.max(r)<=1 and plateau and r[-1]>.9,
                  np.max(r)<=1 and plateau and .40<r[-1]<RU,
                  np.max(r)<=.40 and not len(peaks) and r[-1]<.08 and r[20:150].min()<.28,
                  len(episodes)==1 and np.isclose(episodes[0][0],1.5) and 2.<episodes[0][1]<3.65 and r[-1]>.60,
                  plateau and len(peaks)>=4 and r[-1]>.82,
                  not len(peaks) and r[-1]<.20]
            for j,ok in enumerate(rules):
                if not ok:continue
                score=np.mean((r-target[j])**2) if j<3 else np.abs(np.diff(r)).sum()
                if score<quality[j]:
                    quality[j]=score;chosen[j]=(begin+k,r.copy(),u.copy(),peaks.copy(),episodes)
    assert all(x is not None for x in chosen),[i for i,x in enumerate(chosen) if x is None]
    values=dict(s=s,r=np.array([x[1] for x in chosen]),u=np.array([x[2] for x in chosen]),
                ids=np.array([x[0] for x in chosen]),seed=2026,integrator_dt=.005,display_dt=.01,simulated=samples)
    for j,x in enumerate(chosen):
        values[f'peaks_{j}']=x[3];values[f'episodes_{j}']=np.array(x[4]).reshape(-1,2)
    np.savez_compressed(OUT/'principle_traces.npz',**values)
    print('Selected simulation IDs',values['ids'])


def draw():
    from matplotlib.transforms import Bbox
    old=HERE
    sys.path.insert(0,str(old))
    from draw_figure import plt,panel
    from top_panels import draw_top
    from bottom_panels import draw_radii,draw_deadlines
    with np.load(OUT/'principle_traces.npz') as d:
        s,r,u=d['s'],d['r'],d['u']
        peaks=[d[f'peaks_{i}'] for i in range(6)]
        events=[d[f'episodes_{i}'].tolist() for i in range(6)]
    assert r[:3].max()<=1.
    fig=plt.figure(figsize=(12,9),dpi=120)
    panel(fig,.017,.438,.605,.992,'(a) Bistable phase space (frozen parameters)')
    panel(fig,.449,.984,.605,.992,'(b) Deterministic radial drift   g(r; β) = r(1 − r²)(r² + β)')
    panel(fig,.017,.438,.205,.592,'(c) Stochastic radial evolution (β = −0.3)')
    panel(fig,.449,.984,.205,.592,'(d) Observation, accepted peaks and peak deadline')
    draw_top(fig);draw_radii(fig,s,r,[0,1,2]);draw_deadlines(fig,s,u,peaks,events,[3,4,5])
    out=OUT
    for fmt in ['svg','pdf','png']:
        fig.savefig(out/f'principle.{fmt}',dpi=220,bbox_inches=Bbox.from_extents(.08,1.78,11.86,8.99))
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--simulate',action='store_true');p.add_argument('--draw',action='store_true');p.add_argument('--original-rng', action='store_true')
    args=p.parse_args()
    if args.simulate:simulate(args.original_rng)
    if args.draw:draw()
