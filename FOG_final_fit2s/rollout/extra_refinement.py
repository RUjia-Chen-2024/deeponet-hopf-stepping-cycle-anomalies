"""Save paired radial/phase trajectories for time-stratified normal test origins."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from replay import HERE, RUN, N_PATHS, native, kernel, inspect_peaks, sha
import cache_integrity


def run(ready):
    src=ready.parent
    dest=HERE/"sensitivity"/src.name
    dest.mkdir(exist_ok=True,parents=True)
    cache_integrity.validate(src,src.name,'primary')
    if (dest/'READY.json').exists():
        cache_integrity.validate(dest,src.name,'sensitivity')
        return src.name
    with np.load(src/"meta.npz") as data:
        normal_idx=np.flatnonzero(data["normal"])
        i=normal_idx[np.floor((np.arange(8)+.5)*len(normal_idx)/8).astype(int)]
        n=len(data["origin_time"])
        co=data["coefficients"][i]; z0=data["z0"][i]
        ctx=data["contexts"][i]; ages=data["ages"][i]
        W,d,sc,mu=[data[k] for k in ("C","bstd","scale","mean")]
    settings=json.loads((RUN/"records"/src.name/"peak_calibration.json").read_text())
    rng=torch.Generator().manual_seed(2026); br=torch.Generator().manual_seed(2026+200000)
    m=N_PATHS
    inc=np.empty((8,m,500,4,2),np.float32)
    torch.set_num_threads(1)
    for lo in range(0,n,32):
        size=min(32,n-lo)
        idx=np.flatnonzero((lo<=i)&(i<lo+size))
        if lo>i[-1]:break
        for k in range(500):
            parent=torch.randn((size,m,2),generator=rng)*.1
            e=torch.randn((4,size,m,2),generator=br)
            if len(idx):
                q=(e-e.mean(0))*.05+parent[None]/4
                inc[idx,:,k]=q[:,i[idx]-lo].permute(1,2,0,3).numpy()
    lib=kernel()
    zmap=np.load(src/"z.npy",mmap_mode="r")
    z=np.empty((8,m,501,2),dtype="f")
    result={f"{k}_refined__{s}":np.empty((8,m)) for k in ("det","full") for s in ("first","peak")}
    for j in range(8):
        same=native(lib,z0[j],co[j],inc[j].reshape(m,1000,2,2).sum(2),.005)
        np.testing.assert_array_equal(same,zmap[i[j],:,1:])
        y=native(lib,z0[j],np.repeat(co[j],2,axis=0),inc[j].reshape(m,2000,2),.0025)[:,1::2]
        z[j,:,0]=z0[j]; z[j,:,1:]=y
        a=np.arctan2(z0[j,1],z0[j,0])+.01*2*np.pi*np.cumsum(np.repeat(co[j,:,1].astype(float),5))
        unit=np.stack([np.cos(a),np.sin(a)],axis=-1).astype("f")
        for label,latent in (("full",y),("det",np.linalg.norm(y,axis=-1)[...,None]*unit)):
            force=((latent @ W.T+d)*sc+mu).astype("f")
            t,p,_=inspect_peaks(force,ctx[j],ages[j],settings)
            result[f"{label}_refined__first"][j],result[f"{label}_refined__peak"][j]=t,p
    with np.load(src/"events.npz") as old:
        for key in ("first","peak"):
            np.testing.assert_array_equal(result["full_refined__"+key],old["refined__"+key][i])
    np.savez(dest/"paired.npz",i=i,z_refined=z,**result)
    cache_integrity.write(dest,src.name,'sensitivity',dict(origins=8,paths=m,source_readiness_sha256=sha(ready),
         exact_primary_states=True,exact_refined_full_event_and_peak=True))
    return src.name


if __name__=="__main__":
    files=sorted((HERE/"records").glob("*/READY.json"))
    with ProcessPoolExecutor(max_workers=8) as pool:
        for name in pool.map(run,files):
            print(name,flush=True)
