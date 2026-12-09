"""Build the chronological cache. Archive acceleration is optional and checks model/data equality."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
import replay
import cache_integrity
from replay import HERE,RUN,FROZEN,torch


def pack_peaks(source,dest,normal):
    with np.load(source) as peaks:
        offsets=peaks['offsets'];values=peaks['values']
    edges=offsets[::128]
    assert len(edges)==len(normal)+1
    sizes=np.diff(offsets).reshape(-1,128)
    sizes[~normal]=0
    out_off=np.r_[0,np.cumsum(sizes.ravel(),dtype=np.int64)]
    out_val=np.concatenate([values[edges[i]:edges[i+1]] for i in np.flatnonzero(normal)])
    assert len(out_val)==out_off[-1]
    np.savez_compressed(dest,offsets=out_off,values=out_val)


def process_record(job):
    rec,archive,seeds=job
    torch.set_num_threads(1)
    archive=Path(archive) if archive else None
    file=RUN/'records'/rec/'model.pt'
    equal=False;source=None
    if archive:
        source=archive/'records'/rec
        oldcp=archive.parent/'training/records'/rec/'model.pt'
        old,new=[torch.load(n,map_location='cpu',weights_only=False) for n in (oldcp,file)]
        equal=old['state_dict'].keys()==new['state_dict'].keys() and all(torch.equal(x,new['state_dict'][k]) for k,x in old['state_dict'].items())
        equal=equal and all(np.array_equal(old[k],new[k]) for k in ('scale','mean','dt'))
    if equal:
        data,cfg=replay.get_inputs(rec,file)
        with np.load(source/'meta.npz') as old:
            for k in ('raw','origin_time','contexts','ages','z0','coefficients','current_params','history','A','b','C','bstd','mean','scale'):
                np.testing.assert_array_equal(data[k],old[k])
            previous=old['normal']
        norm=data['normal'];gained=norm&~previous
        oldready=json.loads((source/'READY.json').read_text())
        assert oldready['checkpoint_sha256']==replay.sha(oldcp)
        assert oldready['kernel_sha256']==replay.sha(FROZEN/'split_kernel.cpp')
        assert oldready['raw_sha256']==data['raw_sha256'] and oldready['calibration_sha256']==data['calibration_sha256']
    for seed in seeds:
        out=(HERE/'records' if seed==2026 else HERE/'seeds'/str(seed))/rec
        marker=out/'READY.json'
        if marker.exists():
            cache_integrity.validate(out,rec,'primary' if seed==2026 else 'seed',seed)
            continue
        if not equal or (seed==2026 and gained.any()):
            replay.process(rec,seed)
            continue
        olddir=source if seed==2026 else archive/'seeds'/str(seed)/rec
        stamp=json.loads((olddir/'READY.json').read_text())
        assert stamp['seed']==seed and stamp['checkpoint_sha256']==oldready['checkpoint_sha256']
        out.mkdir(parents=True,exist_ok=True)
        if seed==2026:
            np.savez_compressed(out/'meta.npz',**data)
            for name in ['force.npy','z.npy','peaks_full.npz']:
                shutil.copyfile(olddir/name,out/name)
            pack_peaks(olddir/'peaks_deterministic_phase.npz',out/'peaks_deterministic_phase.npz',norm)
            with np.load(olddir/'events.npz') as source_events:
                events={k:source_events[k] for k in source_events.files}
            for k,v in events.items():
                if '__' in k and not k.startswith('full__'):
                    v[~norm]=np.nan
                    assert not np.isnan(v[norm]).any()
            np.savez_compressed(out/'events.npz',**events)
        else:
            shutil.copyfile(olddir/'events.npz',out/'events.npz')
        stamp.update(source='verified archived trajectories',archived_checkpoint_sha256=stamp['checkpoint_sha256'],
                     checkpoint_sha256=replay.sha(file),reference_normal=int(norm.sum()),
                     labels_sha256=replay.sha(file.with_name('reference_events.csv')),
                     code_sha256=replay.sha(Path(replay.__file__)),archived_code_sha256=stamp['code_sha256'])
        cache_integrity.write(out,rec,'primary' if seed==2026 else 'seed',stamp)
        print(rec,seed,'archive equality verified',flush=True)
    return rec


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,help='Optional previous split rollout directory with sibling training/records.')
    p.add_argument('--seeds',nargs='+',type=int,default=[2026,1,2,3,4,5])
    p.add_argument('--workers',type=int,default=10)
    args=p.parse_args()
    if not (FROZEN/'libsplit.so').exists():
        subprocess.run(['g++','-O3','-shared','-std=c++17','-fPIC','-fopenmp',str(FROZEN/'split_kernel.cpp'),'-o',str(FROZEN/'libsplit.so')],check=True)
    records=sorted(p.parent.name for p in (RUN/'records').glob('*/model.pt'))
    if len(records)!=21:raise RuntimeError(f'Expected 21 final models, found {len(records)}')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(process_record,(r,args.archive,args.seeds)) for r in records]
        for f in as_completed(futures):print('Finished',f.result(),flush=True)
