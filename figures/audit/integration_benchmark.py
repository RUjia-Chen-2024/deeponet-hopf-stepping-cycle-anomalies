"""Run the published float32 split kernel and regenerate Figure 10 numerical data."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get('HOPF_STUDY_ROOT', HERE.parents[1] / 'FOG_final_fit2s'))
RESULTS = PROJECT / 'warning/results'

DRIVER = r"""
#include <cstdio>
#include <vector>
extern "C" void forward_split(int,int,int,float,const float*,const float*,const float*,float*,float*);
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    constexpr int blocks = 40, steps = 10*blocks;
    const float dt = .005f, initial[2] = {.9f, 0.f};
    std::vector<float> coeffs(3*blocks), increments(2*steps,0.f), path(steps);
    for (int k = 0; k < blocks; ++k) { coeffs[3*k] = -.85f; coeffs[3*k+1] = 1.f; }
    forward_split(1,1,blocks,dt,initial,coeffs.data(),increments.data(),path.data(),nullptr);
    std::FILE* f = std::fopen(argv[1], "wb");
    if (!f) return 2;
    const size_t written = std::fwrite(path.data(), sizeof(float), path.size(), f);
    return std::fclose(f) || written != path.size();
}
"""


def solver_trajectory():
    compiler = os.environ.get('CXX') or shutil.which('g++')
    if not compiler or (not shutil.which(compiler) and not Path(compiler).is_file()):
        raise RuntimeError('Set CXX to the path of an OpenMP-enabled C++ compiler.')
    kernel = PROJECT / 'rollout/frozen/split_kernel.cpp'
    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        driver = tmp / 'driver.cpp'
        driver.write_text(DRIVER, encoding='ascii')
        program = tmp / ('benchmark.exe' if os.name == 'nt' else 'benchmark')
        environment = os.environ.copy()
        environment['PATH'] = str(Path(shutil.which(compiler) or compiler).parent) + os.pathsep + environment['PATH']
        subprocess.run([compiler,'-O3','-std=c++17','-fopenmp',str(kernel),str(driver),'-o',str(program)],
                       check=True, env=environment)
        data = tmp / 'xy.f32'
        subprocess.run([str(program),str(data)],check=True,env=environment)
        xy = np.fromfile(data,dtype=np.float32).reshape(200,2)
    times = np.arange(201) * .01
    radii = np.r_[.9, np.linalg.norm(xy.astype(float),axis=1)]
    reference = solve_ivp(lambda t,r: r*(1-r*r)*(-.85+r*r),(0.,2.),[.9],
                          t_eval=times,method='DOP853',rtol=2e-13,atol=1e-15)
    assert reference.success
    r_ref = reference.y[0]
    archived = pd.read_csv(RESULTS/'deterministic_radius_example.csv')
    target = archived.loc[archived.method.str.startswith('Deployed') & (archived.step_s == .005)].iloc[0]
    np.testing.assert_allclose(radii[-1],target.r_2s,rtol=0,atol=1e-6)
    np.testing.assert_allclose(r_ref[-1],radii[-1] - target.radius_error,rtol=0,atol=1e-6)
    return pd.DataFrame(dict(time_s=times,split_5ms_radius=radii,reference_radius=r_ref,
                             signed_radius_error=radii-r_ref))


def audit():
    differences = pd.read_csv(RESULTS/'step_sensitivity.csv')
    each = differences[differences.record != 'ALL']
    total = differences[differences.record == 'ALL'].iloc[0]
    assert len(each) == 21 and each.paths.sum() == total.paths == 1021568
    for column in ['peak_pairs','changed','sum_abs_risk_diff','sum_abs_first_peak_diff_s']:
        np.testing.assert_allclose(each[column].sum(),total[column])
    differences = differences.assign(event_flip_pct=100*differences.event_flip_fraction,
                                     mean_abs_first_peak_shift_ms=1000*differences.first_peak_mae_s)
    differences.to_csv(HERE/'integration_paired_records.csv',index=False)
    warnings = pd.read_csv(RESULTS/'summary.csv').query(
        "event_window_s == 2 and seed == 2026 and policy == 'normal_only' and variant in ['full','refined']").copy()
    assert len(warnings)==2 and warnings.covered.eq(84).all() and warnings.scored_origins.eq(7888).all()
    warnings['step_ms'] = warnings.variant.map({'full':5.,'refined':2.5})
    rad = pd.read_csv(PROJECT/'mechanisms/results/paired_step_mechanisms.csv')
    assert rad.paths.eq(21504).all() and rad.origins.eq(168).all() and rad.initial_inside.eq(11904).all()
    summary = warnings[['step_ms','covered','reference_events','alarms','unmatched','tail_censored',
                        'scored_origins','brier','median_lead_s']].merge(rad,on='step_ms',validate='one_to_one')
    summary.to_csv(HERE/'integration_step_metrics.csv',index=False)


if __name__ == '__main__':
    solver_trajectory().to_csv(HERE/'integration_radius_trace.csv',index=False,float_format='%.12g')
    audit()
