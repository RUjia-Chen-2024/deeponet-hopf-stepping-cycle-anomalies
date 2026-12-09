"""Rebuild Figure 7 from the published 2-s, fitting-scale phase replay.

Run with Python from any directory; the study root holds
the original cache, per-record calibrations and published totals.
"""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import tarfile

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
import os
ROOT = Path(os.environ.get('HOPF_STUDY_ROOT', OUT.parents[1] / 'FOG_final_fit2s'))
EPS = 1e-9
SEED = 2026
DISPLAY_N = 350
RED, BLUE, GRAY = '#ae4947', '#3c7097', '#87929a'


def read_cache():
    directory = ROOT / 'rollout' / 'compact'
    archive = directory / 'event_cache.tar.gz'
    with archive.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == json.loads(
            (directory / 'manifest.json').read_text())['sha256']
    blocks = {}
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            parts = member.name.split('/')
            if len(parts) != 3 or parts[0] != 'records' or parts[2] not in ('events.npz', 'meta.npz'):
                continue
            block = blocks.setdefault(parts[1], {})
            with np.load(BytesIO(tar.extractfile(member).read()), allow_pickle=False) as arr:
                if parts[2]=='events.npz':
                    for key in ['full__first', 'full__peak', 'deterministic_phase__first', 'deterministic_phase__peak']:
                        block[key] = arr[key]
                    block['event_origins'] = arr['origin_time']
                else:
                    for key in ['normal', 'ages', 'origin_time']:
                        block[key] = arr[key]
    assert len(blocks)==21
    return blocks


def collect():
    peak_categories = ['both', 'stochastic_only', 'deterministic_only', 'neither']
    event_categories = ['neither_event', 'deterministic_only', 'stochastic_only', 'both_event']
    counts = np.zeros((4,4), dtype=int)
    flipped = []
    for name, b in sorted(read_cache().items()):
        settings = json.loads((ROOT / 'records' / name / 'peak_calibration.json').read_text())
        normal = b['normal']
        np.testing.assert_array_equal(b['event_origins'], b['origin_time'])
        age = b['ages'][normal].astype(float)
        assert np.isfinite(age).all()
        d0 = settings['abnormal_gap'] - age
        peak_s, peak_d = (b[k][normal] for k in ['full__peak', 'deterministic_phase__peak'])
        ts, td = (b[k][normal] for k in ['full__first', 'deterministic_phase__first'])
        for t in [ts,td,peak_s,peak_d]:
            assert not np.isnan(t).any() and (t > 0).all()
        assert ts.shape[1] == 128
        es, ed = ts <= 2+EPS, td <= 2+EPS
        ec = 2*es.astype(int)+ed
        pc = (~np.isfinite(peak_d)).astype(int)+2*(~np.isfinite(peak_s))
        counts += np.bincount((4*ec+pc).ravel(), minlength=16).reshape(4,4)
        i,j = np.where((es!=ed)&(pc==0))
        flipped.append(pd.DataFrame(dict(record=name, origin_time_s=b['origin_time'][normal][i],
            path_index_0based=j, removed=es[i,j], initial_deadline_s=d0[i],
            p1_stochastic_s=peak_s[i,j], p1_deterministic_s=peak_d[i,j],
            x_s=peak_s[i,j]-d0[i], y_s=peak_d[i,j]-d0[i])))
    tally = pd.DataFrame(counts, index=pd.Index(event_categories, name='outcome'), columns=peak_categories)
    tally['all_pairs'] = tally.sum(axis=1)
    tally.loc['all_outcomes'] = tally.sum()
    pairs = pd.concat(flipped, ignore_index=True)
    # For d0>0 the deadline expires only for p1>d0+EPS. A peak exactly at the
    # deadline is on time. For an already expired d0, inspect later deadlines.
    late_s, late_d = pairs.x_s>EPS, pairs.y_s>EPS
    cross = late_s != late_d
    attributable = cross & (pairs.initial_deadline_s>EPS) & (pairs.initial_deadline_s<=2+EPS)
    assert np.array_equal(cross, attributable)
    assert (late_s[attributable]==pairs.removed[attributable]).all()
    pairs['initial_deadline_straddle'] = attributable
    flips = int(tally.loc[['deterministic_only','stochastic_only'],'all_pairs'].sum())
    pub = pd.read_csv(ROOT/'mechanisms/results/phase_outcomes_and_peak_times.csv').set_index('metric')
    assert (pub.loc[event_categories,'path_pairs'].to_numpy()==tally.loc[event_categories,'all_pairs'].to_numpy()).all()
    for k, name in zip(peak_categories, ['both','sto_only','det_only','neither']):
        assert tally.loc['all_outcomes',k]==pub.loc[f'first_peak_{name}','path_pairs']
    assert flips==pub.loc['flipped_among_all','path_pairs']==50340
    assert attributable.sum()==pub.loc['initial_gap_later_arrival','path_pairs']==36907
    return tally, pairs


if __name__ == "__main__":
    private = Path(os.environ["HOPF_PRIVATE_PLOT_DIR"])
    private.mkdir(parents=True, exist_ok=True)
    tally, eligible = collect()
    sample = eligible.sample(n=DISPLAY_N,random_state=SEED).sort_index()
    tally.to_csv(private/"fig07_all_pairs.csv")
    sample[["x_s","y_s","removed"]].to_csv(private/"fig07_sample.csv",index=False,float_format="%.9f")
