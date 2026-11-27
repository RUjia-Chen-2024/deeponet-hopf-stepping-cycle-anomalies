# Diffusion-amplitude sensitivity

This directory publishes the completed 26 November 2026 CPU experiment, using the
original 21 full-model checkpoints. The diffusion amplitude is multiplied by
0, 0.25, 0.5, 0.75, 1, 1.25 or 1.5 during inference. Positive multipliers use
the same Brownian increments. At multiplier zero, one deterministic trajectory
is evaluated and its event outcome is repeated across the 128-path ensemble.

All configurations retain the 1.13-s history, 5-s rollout, 10-ms integration,
0.05-s forecast updates, 128 paths and seed 2026 with batches of 32. Coefficients,
observation maps, accepted-peak rules and reference-normal forecast origins are
fixed. The principal event window is two seconds. The saved tables also report
one-, three- and five-second windows. Every issued alarm counts toward burden;
unmatched alarms require complete follow-up. The seven-participant paired
bootstrap uses 5,000 resamples with fitted models, realized risks and thresholds
held fixed.

## Files

| Material | Path |
| --- | --- |
| Inference, scoring and checkpoint audit | `hope_diffusion_sweep.py`, `analyze_results.py`, `audit_checkpoints.py` |
| Plotting and HTML report | `plot_results.py`, `build_report.py`, `REPORT_中文.html` |
| Per-record first-event arrays and provenance | `records/<record>/first_onsets_and_risks.npz`, `records/<record>/COMPLETE.json` |
| Full-cohort metrics | `summary_2s.csv`, `summary_all_horizons.csv`, `metrics_by_record.csv` |
| Origin, alarm and event results | `origins.csv`, `alarms.csv`, `events.csv` |
| Paired event changes and uncertainty | `paired_counts_by_record.csv`, `paired_participant_bootstrap_2s.csv` |
| Configuration and checks | `experiment_protocol.json`, `inference_protocol.json`, `infer_manifest.json`, `baseline_audit.json`, `checkpoints_before.json`, `checkpoints_after.json` |
| Figure outputs | `diffusion_sensitivity_2s.*`, `diffusion_risk_mechanism_2s.*` |
| Import inventory | `SOURCE_MANIFEST.json` |

The multiplier-one CPU reference covered 84/91 events with 173 total alarms,
54 unmatched alarms, median lead 0.685 s and pooled Brier score
0.23611862897843747. Compare other multipliers with this row. The archived primary
GPU result in `results/primary_seed2026/` uses a different random stream.

## Inputs for a fresh replay

Run commands from the repository root after installing `requirements.txt`.
`ARCHIVE` below is the complete original frozen archive with this layout:

```text
ARCHIVE/
  source_hashes.json
  frozen_solver.py
  multihorizon_events.py
  source_snapshot/
    input_manifest.json
    code/*.py
    records/<record>/model.pt
    records/<record>/network_inputs.npz
    records/<record>/peak_calibration.json
    records/<record>/metrics.json
    records/<record>/reference_events.csv
  reference_snapshot/data/records/<record>.npz
```

The runner validates the archived source and input hashes. The public
`main_text/models/full/` checkpoints correspond to these weights. Full archived
inputs and raw reference records must be supplied separately. A complete archive
is needed for the execution scripts' checks of exact inputs and reference labels.

```bash
python experiments/diffusion_sensitivity_20261126/audit_checkpoints.py \
  --archive /path/to/ARCHIVE --out /path/to/checkpoints_before.json
python experiments/diffusion_sensitivity_20261126/hope_diffusion_sweep.py \
  --archive /path/to/ARCHIVE --out /path/to/new_diffusion_run --cpu-workers 12
python experiments/diffusion_sensitivity_20261126/analyze_results.py \
  --archive /path/to/ARCHIVE --out /path/to/new_diffusion_run --bootstrap 5000
python experiments/diffusion_sensitivity_20261126/plot_results.py \
  --out /path/to/new_diffusion_run
python experiments/diffusion_sensitivity_20261126/build_report.py \
  --out /path/to/new_diffusion_run
python experiments/diffusion_sensitivity_20261126/audit_checkpoints.py \
  --archive /path/to/ARCHIVE --out /path/to/checkpoints_after.json \
  --compare /path/to/checkpoints_before.json
```

The output must be outside `ARCHIVE`. For a single-record pilot, add
`--records Pt_31_FD31_1 --cpu-workers 1` to the inference command. The full-cohort
analysis expects all 21 result records. Plotting and reporting can be rerun using
a copy of this published directory, without inference or raw inputs.

The numerical experiment's `--diffusion` input expects this directory layout,
including both `hope_diffusion_sweep.py` and `analyze_results.py` together with
`records/` and the summary tables. When using a new diffusion output, copy these
two scripts from this published directory into that output directory before
passing it to the numerical commands.

`ARCHIVED_README.md`, `run_remote.sh`, logs and protocol paths retain their
execution-host context. `SOURCE_MANIFEST.json` records byte hashes of the copied
execution files and explains the omitted internal proposal text, process lock,
process ID and duplicate compressed archive.
