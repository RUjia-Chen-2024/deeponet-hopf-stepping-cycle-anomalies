# Integration-step and path-count sensitivity

This completed 26 November 2026 CPU replay retains the original 21 fitted models
and learned diffusion amplitude. It evaluates 10-, 5- and 2.5-ms integration with
the same 128 Brownian paths. Brownian-bridge refinement couples the paths across
step sizes. Each trajectory is decoded on the original 100-Hz grid before peak
detection. A second comparison uses nested prefixes of 64, 128, 256 and 512 paths
at 10 ms and the four disjoint 128-path groups of the same ensemble.

History length, coefficient updates, event rules and forecast origins match the
preceding diffusion experiment. Two-second scores use 8,171 complete-follow-up
origins from 8,264 reference-normal origins, with 91 reference events. The alarm
threshold is strictly above 0.80 at two successive updates. No model or threshold
is refitted. Paired bootstrap summaries use 5,000 participant-level resamples.

The 10-ms/128-path reference reproduces the preceding CPU diffusion experiment's
multiplier-one path-event times exactly across all 21 recordings. It gives 84/91
covered events, 173 alarms and pooled Brier score 0.23611862897843747. The finite
references for numerical-error summaries are the 2.5-ms result for integration
and the same 512-path ensemble for path count.

## Files

| Material | Path |
| --- | --- |
| Inference and paired integrator | `hope_numerical_sensitivity.py`, `paired_solver.py` |
| Analysis and plotting | `analyze_results.py`, `plot_results.py` |
| First-event arrays and provenance | `records/<record>/results.npz`, `records/<record>/COMPLETE.json` |
| Full-cohort scores | `summary_2s.csv`, `summary_all_horizons.csv`, `metrics_by_record.csv` |
| Paired comparisons | `comparisons_2s.csv`, `comparisons_all_horizons.csv`, `paired_participant_bootstrap_2s.csv` |
| Origin, alarm and event results | `origins.csv`, `alarms.csv`, `events.csv` |
| Step and path-count diagnostics | `step_path_disagreement*.csv`, `mc_group_variation.csv`, `mc_group_risk_origins_2s.csv` |
| Provenance, timing and figure | `baseline_audit.json`, `checkpoints_before.json`, `checkpoints_after.json`, `timing.json`, `*_wall.json`, `numerical_sensitivity_2s.*` |
| Pilot-only scores | `pilot_score/` |
| Import inventory | `SOURCE_MANIFEST.json` |

The pilot scores are retained for provenance. Use the tables at this directory's
root for the full 21-record comparison.

## Reproduce

Install `requirements.txt` and run the commands from the repository root.
`ARCHIVE` must have the complete frozen source and reference-input layout in
[the diffusion README](../diffusion_sensitivity_20261126/README.md).
`DIFFUSION_RUN` must contain that experiment's executed `hope_diffusion_sweep.py`
and `analyze_results.py`, its `records/<record>/first_onsets_and_risks.npz` and
`COMPLETE.json`, and its summary CSVs. The published diffusion directory contains
these materials, so it can be supplied directly as shown below.

```bash
python experiments/numerical_sensitivity_20261126/hope_numerical_sensitivity.py \
  --archive /path/to/ARCHIVE \
  --diffusion experiments/diffusion_sensitivity_20261126 \
  --out /path/to/new_numerical_run --cpu-workers 12
python experiments/numerical_sensitivity_20261126/analyze_results.py \
  --archive /path/to/ARCHIVE \
  --diffusion experiments/diffusion_sensitivity_20261126 \
  --out /path/to/new_numerical_run --bootstrap 5000
python experiments/numerical_sensitivity_20261126/plot_results.py \
  --out /path/to/new_numerical_run
```

Use an output directory outside `ARCHIVE` and `DIFFUSION_RUN`. Add
`--records Pt_31_FD31_1 --cpu-workers 1` to inference for a pilot. The analysis
accepts `--records Pt_31_FD31_1` for the corresponding pilot output. The original
complete source and reference records are required to regenerate simulations
and rescore reference-based metrics. Plotting can use a copy of the published
summary tables without those inputs.

The executed source, logs and original README are retained byte for byte;
the original README is named `ARCHIVED_README.md`. `run_remote.sh` records the
original host paths. The commands above supply reader-specific paths through
the existing CLI. `SOURCE_MANIFEST.json` identifies the omitted internal proposal,
process lock and process ID.
