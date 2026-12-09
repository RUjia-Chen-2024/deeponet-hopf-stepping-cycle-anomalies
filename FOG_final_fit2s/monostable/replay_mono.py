"""Replay independently fitted monostable models with the primary paired Brownian stream."""
import os
for env in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[env] = "1"
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
import time
import subprocess
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUN = HERE
PREVIOUS = HERE.parent
sys.path.insert(0,str(PREVIOUS/'rollout'))
import replay as original


def load_solver(project):
    file=(HERE/'kernel' if project==RUN else PREVIOUS/'rollout/frozen')/'split_autograd.py'
    target=file.with_name('libsplit.so')
    cpp=file.with_name('split_kernel.cpp')
    with file.with_name('.build.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not target.exists() or target.stat().st_mtime < cpp.stat().st_mtime:
            tmp=target.with_suffix('.part')
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-fopenmp',str(cpp),'-o',str(tmp)],check=True)
            tmp.replace(target)
    spec=importlib.util.spec_from_file_location(project.name+'_split',file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.split_paths


def run(record):
    torch.set_num_threads(1)
    cp=RUN/'records'/record/'model.pt'
    check=original.sha(cp)
    cfg=torch.load(cp,map_location='cpu',weights_only=False)['args']
    assert cfg['radial_dynamics']=='monostable' and cfg['integration_step_s']==.005
    assert json.loads(cp.with_name('selection.json').read_text())['model_sha256']==check
    dest=HERE/'rollout/records'/record
    dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/'.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX)
    ready=dest/'READY.json'
    script=original.sha(Path(__file__))
    lib=load_solver(RUN)
    old_lib=load_solver(PREVIOUS)
    d,settings=original.get_inputs(record,cp)
    bi=PREVIOUS/'rollout/records'/record
    bi_info=json.loads((bi/'READY.json').read_text())
    assert bi_info['seed']==2026 and bi_info['batch']==32 and bi_info['draws']==128
    assert bi_info['checkpoint_sha256']!=check
    for key in ('raw_sha256','calibration_sha256'):
        assert bi_info[key]==d[key]
    with np.load(bi/'meta.npz') as b:
        for key in ('origin_time','normal','history','contexts','ages','references','raw','mean','scale'):
            np.testing.assert_array_equal(d[key],b[key])
        old_z=b['z0']; old_c=b['coefficients']
    if ready.exists():
        stamp=json.loads(ready.read_text())
        assert stamp['checkpoint_sha256']==check and stamp['bistable_checkpoint_sha256']==bi_info['checkpoint_sha256']
        assert stamp['code_sha256'] in (script,'e3ba29160e0d5cbd7667561b9c3cf95f1a6616ef00ea7264755f017de68d089e') and stamp['kernel_sha256']==original.sha(RUN/'kernel/split_kernel.cpp')
        assert stamp['seed']==2026 and stamp['batch']==32 and stamp['step_s']==.005 and stamp['draws']==128
        for key in ('raw_sha256','calibration_sha256'):assert stamp[key]==d[key]
        with np.load(dest/'meta.npz') as cached:
            for key in ('normal','references','contexts','ages','history','origin_time','z0','coefficients','A','b'):
                np.testing.assert_array_equal(cached[key],d[key])
        if stamp['code_sha256']!=script:
            stamp['code_sha256']=script
            temp=dest/'READY.tmp';temp.write_text(json.dumps(stamp,indent=2));temp.replace(ready)
        return
    # Archived monostable paths cover every origin; reference labels change the mask only.
    if 'MONO_ARCHIVE' in os.environ:
        old=Path(os.environ['MONO_ARCHIVE'])/'rollout/records'/record
        stamp=json.loads((old/'READY.json').read_text())
        if stamp['checkpoint_sha256']==check:
            assert stamp['seed']==2026 and stamp['batch']==32 and stamp['draws']==128 and stamp['step_s']==.005
            assert stamp['paired_bistable_max_abs_discrepancy']==0
            with np.load(old/'meta.npz') as prev:
                for key in ('origin_time','z0','coefficients','contexts','ages','history','raw','A','b','C','bstd','mean','scale'):
                    np.testing.assert_array_equal(prev[key],d[key])
            np.savez_compressed(dest/'meta.npz',**d)
            for name in ('z.npy','force.npy','events.npz'):
                if not (dest/name).exists():os.link(old/name,dest/name)
            stamp.update(code_sha256=script, reference_normal=int(d['normal'].sum()), calibration_sha256=str(d['calibration_sha256']),raw_sha256=str(d['raw_sha256']),source='verified archived model and 100 Hz arrays; fit-scale labels applied',bistable_checkpoint_sha256=bi_info['checkpoint_sha256'])
            temp=dest/'READY.tmp';temp.write_text(json.dumps(stamp,indent=2));temp.replace(ready)
            return
    old_zmap=np.load(bi/'z.npy',mmap_mode='r')
    np.savez_compressed(dest/'meta.npz',**d)
    n=len(d['origin_time']); m=128
    zmap=np.lib.format.open_memmap(dest/'z.npy',mode='w+',dtype='f',shape=(n,m,501,2))
    fmap=np.lib.format.open_memmap(dest/'force.npy',mode='w+',dtype='f',shape=(n,m,500,2))
    first=np.empty((n,m)); peak=np.empty_like(first)
    rgen=torch.Generator().manual_seed(2026)
    bridge=torch.Generator().manual_seed(2026+200000)
    check_at={0,n//2,n-1}
    peer_max=0.; kernel_max=0.
    for lo in range(0,n,32):
        size=min(32,n-lo)
        quarters=np.empty((size,m,500,4,2),np.float32)
        for k in range(500):
            coarse=torch.randn((size,m,2),generator=rgen)*.1
            cond=torch.randn((4,size,m,2),generator=bridge)
            q=(cond-cond.mean(0))*.05+coarse[None]/4
            quarters[:,:,k]=q.permute(1,2,0,3).numpy()
        for j in range(size):
            i=lo+j
            dw=quarters[j].reshape(m,1000,2,2).sum(axis=2)
            z0,coefs=d['z0'][i],d['coefficients'][i]
            z=original.native(lib,z0,coefs,dw,.005)
            if i in check_at:
                # Recover stored original bistable paths with these same increments.
                peer=original.native(old_lib,old_z[i],old_c[i],dw,.005)
                previous_paths=old_zmap[i,:,1:]
                np.testing.assert_array_equal(peer,previous_paths)
                peer_max=max(peer_max,float(np.abs(peer-previous_paths).max()))
                # Independent implementation previously used for the monostable intervention.
                control=original.monostable(z0,coefs,dw)
                np.testing.assert_allclose(z,control,rtol=3e-4,atol=3e-4)
                kernel_max=max(kernel_max,float(np.abs(z-control).max()))
            force=((z@d['C'].T+d['bstd'])*d['scale']+d['mean']).astype('f')
            assert np.isfinite(z).all() and np.isfinite(force).all()
            zmap[i,:,0]=z0; zmap[i,:,1:]=z
            fmap[i]=force
            first[i],peak[i],_=original.inspect_peaks(force,d['contexts'][i],d['ages'][i],settings)
    zmap.flush(); fmap.flush()
    assert np.all((first>0)&~np.isnan(first))
    np.savez_compressed(dest/'events.npz',full__first=first,full__peak=peak,origin_time=d['origin_time'])
    assert original.sha(cp)==check
    stamp=dict(record=record,seed=2026,batch=32,draws=m,origins=n,reference_normal=int(d['normal'].sum()),
               radial_dynamics='monostable',step_s=.005,output_dt=.01,
               kernel_sha256=original.sha(RUN/'kernel/split_kernel.cpp'),code_sha256=script,
               checkpoint_sha256=check,bistable_checkpoint_sha256=bi_info['checkpoint_sha256'],
               raw_sha256=str(d['raw_sha256']),calibration_sha256=str(d['calibration_sha256']),
               stream_check_origins=sorted(check_at),paired_bistable_max_abs_discrepancy=peer_max,
               independently_implemented_monostable_max_abs_discrepancy=kernel_max)
    temp=dest/'READY.tmp';temp.write_text(json.dumps(stamp,indent=2));temp.replace(ready)
    print(record,n,'completed',flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--record',nargs='+')
    a=p.parse_args()
    names=a.record or sorted(f.parent.name for f in (RUN/'records').glob('*/selection.json'))
    if not a.record: assert len(names)==21
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run,names))
