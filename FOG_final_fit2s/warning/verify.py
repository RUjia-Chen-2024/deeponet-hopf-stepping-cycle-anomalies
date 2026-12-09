"""Verify final model/label alignment, eligible path arrays, and principal score tables."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
OUT=HERE/'results'


def main(previous):
    origins=pd.read_csv(OUT/'origins.csv.gz',float_precision='round_trip')
    s=origins.query("variant=='full' and policy=='normal_only' and event_window_s==2 and seed==2026").set_index(['record','origin_time']).sort_index()
    if previous:
        p=pd.read_csv(previous/'scored_origins.csv.gz',float_precision='round_trip')
        exp=p.query("model=='archive_validation_only' and window_s==2").set_index(['record','origin_time']).sort_index()
        assert s.index.equals(exp.index)
        for k in ['risk','target','complete','alarm']:np.testing.assert_array_equal(s[k],exp[k])
    stats=[]; bank=RUN/'rollout/records'
    for ready in sorted(bank.glob('*/READY.json')):
        dr=ready.parent;r=dr.name;cfgdir=RUN/'records'/r
        note=json.loads(ready.read_text())
        assert note['checkpoint_sha256']==hashlib.sha256((cfgdir/'model.pt').read_bytes()).hexdigest()
        with np.load(dr/'meta.npz') as meta:
            t=meta['origin_time'];norm=meta['normal'];ref=meta['references'];end=float(meta['raw_end'])
            observed=meta['raw'];raw_file=RUN/'data/records'/(r+'.npz')
            with np.load(raw_file) as raw:np.testing.assert_array_equal(np.column_stack([raw[k] for k in ['t','x','y']]),observed)
        np.testing.assert_allclose(ref,pd.read_csv(cfgdir/'reference_events.csv')[['onset','offset']].to_numpy(),rtol=0,atol=1e-12)
        assert np.array_equal(norm,~((t[:,None]>=ref[:,0]-1e-9)&(t[:,None]<=ref[:,1]+1e-9)).any(1))
        with np.load(dr/'events.npz') as e:
            np.testing.assert_array_equal(e['origin_time'],t)
            n=len(t);m=128
            for k in e.files:
                if '__' not in k:continue
                a=e[k];assert a.shape==(n,m) and not np.isnan(a[norm]).any()
                if not k.startswith('full__'):assert np.isnan(a[~norm]).all()
        for name in ['full','deterministic_phase']:
            with np.load(dr/f'peaks_{name}.npz') as pk:
                idx=pk['offsets'];values=pk['values']
                assert len(idx)==n*m+1 and idx[0]==0 and idx[-1]==len(values)
                assert np.min(np.diff(idx))>=0
                if name=='deterministic_phase':assert np.all(np.diff(idx).reshape(n,m)[~norm]==0)
        with np.load(RUN/'rollout/sensitivity'/r/'paired.npz') as sens:
            ii=sens['i']
            expected=np.flatnonzero(norm)[np.floor((np.arange(8)+.5)*norm.sum()/8).astype(int)]
            np.testing.assert_array_equal(ii,expected)
            assert sens['z_refined'].shape==(8,128,501,2)
        stats.append(dict(record=r,checkpoint_sha256=note['checkpoint_sha256'],replay_source=note.get('source'),
            raw_sha256=note['raw_sha256'],normal_origins=int(norm.sum()),continuous_origins=n,
            scored_normal_2s=int((norm&(t+2<=end+1e-9)).sum()),reference_events=int(sum(ref[:,0]>=t[0]-1e-9))))
    records=pd.DataFrame(stats)
    assert len(records)==21 and records[['normal_origins','continuous_origins','scored_normal_2s','reference_events']].sum().tolist()==[7981,13580,7888,90]
    records.to_csv(OUT/'cache_audit.csv',index=False)
    total=pd.read_csv(OUT/'summary.csv',float_precision='round_trip')
    x=total.query("variant=='full' and policy=='normal_only' and event_window_s==2 and seed==2026").iloc[0]
    assert [x.covered,x.alarms,x.unmatched,x.tail_censored]==[84,189,64,2]
    assert np.isclose(x.brier,((s.query('complete==1').risk-s.query('complete==1').target)**2).mean(),rtol=0,atol=1e-14)
    (OUT/'verification.json').write_text(json.dumps(dict(records=len(records),prior_selection_reference=bool(previous),
        all_prior_eligible_origin_values_verified=bool(previous),normal_origins=len(s),brier=x.brier,
        eligible_path_pairs=int(records.normal_origins.sum())*128,coarse_refined_subsample=21*8*128,
        direct_main_records=records.loc[records.replay_source=='direct','record'].tolist(),
        observed_cutoff='future follow-up required for Brier; 5 s of model output at all origins'),indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--previous-selection',type=Path,help='Optional archived strict validation-only evaluation directory')
    main(ap.parse_args().previous_selection)
