# Manuscript tables

From the repository root, run the following with Python 3. This entry point uses only the standard library and the published cohort-level outputs. Rebuilding the tables takes no training or trajectory simulation.

```sh
python tables/rebuild.py --out reproduced_tables
```

The submitted manuscript presents its principal numerical comparisons in Figures 8 and 9 and gives the complete numerical tables in Appendix B. Table A1 describes the computational protocol. The `reproduced/` directory contains the reference CSV exports. Table B2 retains the manuscript's nine displayed rows. The constant-0.5 comparator in its caption can be found in `FOG_final_fit2s/baselines/summary.csv`.

| Table | Public inputs below `FOG_final_fit2s/` | What the script does |
|---|---|---|
| A1. Implementation and evaluation settings | `protocol/final.json`, `training/config.json` | Formats the run settings and documents the architecture, screening, scoring and bootstrap conventions from the manuscript. The architecture and method descriptions are static. |
| B1. Fixed-checkpoint controls | `warning/results/summary.csv` | Selects the six 2-s reference-normal comparisons for inference seed 2026. |
| B2. Shared-threshold warning performance | B1 input, `monostable/warning_summary.csv`, `baselines/summary.csv` | Selects the independently fitted monostable model and the seven displayed baseline methods. |
| B3. Validation-locked thresholds and test outcomes | `baselines/locked_burden/{validation_grid.csv,threshold_lock.json,test.csv}` | Repeats selection using the saved **validation-only** count/rate grid, verifies it against the recorded lock and formats the corresponding test results. |

## Starting from prediction outputs

With the original per-origin prediction and matching exports, the following command recalculates coverage, alarms, unmatched alarms, lead and Brier for B1 and B2. It checks every result against the public aggregate at manuscript precision and exports only cohort-level numbers. Supply the `FOG_final_fit2s` layout used by the analysis.

```sh
python tables/rescore.py --project /path/to/FOG_final_fit2s --out reproduced_tables/prediction_rescore.csv
```

The additional files read by this command are listed below. They are generated locally by the upstream evaluation scripts. Prediction records and observed event times are excluded from the public release.

| Directory | Required files |
|---|---|
| `warning/results/` | `origins.csv.gz`, `alarms.csv`, `reference_events.csv` |
| `monostable/` | `warning_origins.csv.gz`, `warning_alarms.csv`, `warning_events.csv` |
| `baselines/` | `origins.csv.gz`, `alarms.csv`, `events.csv` |

The release was checked against those archived predictions. Each of the 14 distinct displayed model conditions used 7,981 reference-normal origins, 90 reference events and 7,888 complete-follow-up scoring origins. Brier is the mean squared difference between risk and the retrospective binary target. Lead is the median of the earliest qualifying lead for each covered reference onset. A missing Brier for the binary peak-clock rule is exported as `NA`. All 6, 9 and 6 rows of B1, B2 and B3 respectively agree with the manuscript at the displayed precision.

## Analysis code

Run the commands below from `FOG_final_fit2s/` in an analysis working copy. Table export alone requires none of these commands. Full reanalysis requires the processed data, per-record reference/calibration files and the relevant rollout artifacts described in the core run instructions.

| Analysis | Script |
|---|---|
| Score saved path events over multiple windows, the two origin policies and seed repeats | `python warning/score.py --root rollout` |
| Score both probability targets and reliability | `python evaluation/calibration.py` |
| Main model and baseline comparisons from archived summaries | `python evaluation/compare.py` |
| Refit statistical baselines and the direct-risk MLP, then match test alarms | `python baselines/run.py` |
| Take validation estimates, select the burden-matched thresholds, then run the locked test | `python baselines/locked_burden.py validation`, then `lock`, then `test` with the same script |
| Recompute stage, matched radial, landmark and phase summaries from saved latent/force/peak arrays | `python mechanisms/run_all.py --jobs 4` |

This public package contains source code, configuration and aggregate results. Model weights and fitted per-record parameters are omitted. Starting from predictions requires locally generated inputs. Full reanalysis requires locally trained or separately obtained checkpoints.
