"""Validate every existing completion marker against the inputs, implementation and stored data."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PKG=HERE.parent


def sha(file):
    h=hashlib.sha256()
    with file.open('rb') as fh:
        for chunk in iter(lambda:fh.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()


def dependencies(record,kind):
    src=PKG/'records'/record
    libs=['cycle_label_protocol.py','cycle_transition.py','dynamics.py','generalized_hopf_deeponet.py',
          'history_window.py','peak_pairing.py','run_continuous.py','split_autograd.py','split_kernel.cpp','libsplit.so']
    files=[PKG/'data/records'/(record+'.npz'),src/'model.pt',src/'reference_events.csv',src/'peak_calibration.json',
           HERE/'replay.py',HERE/'run_all.py',HERE/'cache_integrity.py']+[HERE/'frozen'/f for f in libs]
    if kind=='sensitivity':
        files.extend([HERE/'extra_refinement.py',HERE/'records'/record/'READY.json'])
    return {f.relative_to(PKG).as_posix():sha(f) for f in files}


def files_for(kind):
    if kind=='primary':
        return ['meta.npz','z.npy','force.npy','events.npz','peaks_full.npz','peaks_deterministic_phase.npz']
    return ['paired.npz'] if kind=='sensitivity' else ['events.npz']


def write(folder,record,kind,info):
    stamp=dict(info)
    stamp.update(manifest_version=2,record=record,cache_kind=kind,dependencies_sha256=dependencies(record,kind),
                 payload_sha256={f:sha(folder/f) for f in files_for(kind)})
    tmp=folder/'READY.tmp';tmp.write_text(json.dumps(stamp,indent=2));tmp.replace(folder/'READY.json')


def validate(folder,record,kind,seed=2026):
    stamp=json.loads((folder/'READY.json').read_text())
    def require(ok,info):
        if not ok:
            raise ValueError(f'Cache validation failed for {folder}: {info}. Use a fresh output copy or restore the matching inputs.')
    require(stamp.get('manifest_version')==2,'prior marker lacks the dependency and data manifest')
    require(stamp['record']==record and stamp['cache_kind']==kind and stamp.get('seed',seed)==seed,'record, cache type or inference seed')
    current=dependencies(record,kind)
    require(stamp['dependencies_sha256']==current,'changed dependency: '+', '.join(k for k in set(current)|set(stamp['dependencies_sha256']) if current.get(k)!=stamp['dependencies_sha256'].get(k)))
    saved=stamp.get('payload_sha256',{})
    require(set(saved)==set(files_for(kind)),'payload file inventory')
    for name,digest in saved.items():
        file=folder/name
        require(file.is_file(),f'missing {name}')
        require(sha(file)==digest,f'changed {name}')
    return stamp
