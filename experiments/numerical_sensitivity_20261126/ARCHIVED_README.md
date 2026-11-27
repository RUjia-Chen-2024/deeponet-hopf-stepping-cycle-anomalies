# HOPE numerical sensitivity

Run from the frozen archive and the preceding CPU diffusion experiment.
The CPU baseline uses the original seed 2026, batch size 32, 128 paths,
1.13-second history and 5-second rollout. The experiment uses the fitted
diffusion amplitude and the original reference-normal test origins.

    python hope_numerical_sensitivity.py --archive ARCHIVE --diffusion DIFFUSION_RUN --out OUTPUT --cpu-workers 12
    python analyze_results.py --archive ARCHIVE --diffusion DIFFUSION_RUN --out OUTPUT --bootstrap 5000
    python plot_results.py --out OUTPUT

ARCHIVE is the server directory unified_seed2026_20261027. DIFFUSION_RUN
is diffusion_sensitivity_20261126. The replay reads the prior lambda=1
arrays as an exact regression reference and computes the nominal paths
again. The record manifests check the first and last batches against the
original simulator in force space. They also check all nominal path-event
times against the preceding run.

The step-size experiment compares 10, 5, and 2.5 ms with the same 128
Brownian paths. It decodes each condition onto the original 100-Hz
grid before peak detection. The ensemble experiment uses prefixes of
one 512-path set at 10 ms and also compares its four disjoint blocks of
128. The 10-ms, 128-path setting appears in both comparisons and is
computed once.

The main tables use the 2-second target. The figure's risk differences
use 2.5 ms or 512 paths as their respective finite numerical references.
The alarm rule is two successive probabilities strictly above 0.80.
Bootstrap intervals resample seven participants and retain the fitted
models and realized simulations. The timing file reports work grouped by
module and wall time for the parallel replay.
