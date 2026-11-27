# Fixed-checkpoint diffusion-amplitude sensitivity

Executed on SSH on 2026-11-26. Open REPORT_中文.html for actual results.
Original archive: /home/student2/.conda/ode_result/unified_seed2026_20261027
This run: /home/student2/.conda/ode_result/diffusion_sensitivity_20261126

The provided protocol and loop fragment are retained verbatim.
No training or original archive files are modified. The completed runner is
hope_diffusion_sweep.py; scoring, plotting and reports have separate scripts.

To reproduce in a fresh output directory:

    python hope_diffusion_sweep.py --archive ARCHIVE --out NEW_OUTPUT --cpu-workers 12
    python analyze_results.py --archive ARCHIVE --out NEW_OUTPUT --bootstrap 5000
    python plot_results.py --out NEW_OUTPUT
    python build_report.py --out NEW_OUTPUT

Seed 2026, batch 32, draws 128; common Brownian random increments across
positive multipliers; one unique path at zero. All seven multipliers were
re-run. Summaries use the original retrospectively screened normal test origins,
strict 0.80 threshold, two-anchor confirmation, and main 2-second event window.
Additional 1/2/3/5-second results are included.

Record NPZ files store first new-onset times and risks rather than decoded
force arrays. COMPLETE files identify source/checkpoint hashes, CRN checks
and batch RNG-state hashes. checkpoints_before.json and checkpoints_after.json
are identical independent audits. No source raw data or weights are duplicated.
Compare all multipliers against this run's CPU lambda=1, not the old GPU row.
Bootstrap intervals condition on fitted models, risks and thresholds.
