# Manuscript figures

From the repository root, run:

```bash
python figures/redraw.py --out reproduced/figures
```

The default command writes ten PDFs using only code and cohort summaries. It generates synthetic benchmark trajectories locally. Some plots also have SVG and PNG exports. Select panels by figure number, e.g. `--figures 5 6 8 9`. Figures 3, 4, 7 and 10 have private-input options described below.

| Figure | Default public rendering |
|---|---|
| 1 | Frozen-parameter mathematical illustration. The default regenerates illustrative trajectories with NumPy, the 5-ms split update and the original selection criteria. Random draws differ from the paper's PyTorch stream. To regenerate that stream with the original compiled kernel, run `python figures/fig01/draw.py --simulate --original-rng --draw`. |
| 2 | Editable schematic redraw of inverse identification, stochastic decoding and pathwise early warning. The schematic omits the observed example and its fitted coefficient profiles used in the manuscript artwork. |
| 3 | Skipped by default. Full plotting and local case extraction code are provided. |
| 4 | Three stage means and the analytical boundary in (a), with all cohort summaries in (b–d). The origin-level scatter is available with a local sample. The summary-only filename is `fig04_stage_summary.pdf`. |
| 5 | Matched radial decay proportions and net displacement in event and non-event paths, with the original equal-participant weighting. |
| 6 | Two group risks at the 0.5-s landmark and matched risk differences and intervals at all three landmarks. |
| 7 | Full cohort outcome-transition counts in (a). Panel (b) is labelled as requiring local peak offsets. The summary-only filename is `fig07_outcome_counts.pdf`. |
| 8 | Retrospective Brier scores and unmatched alarms from six fixed-checkpoint conditions, plus pooled force errors for two independently fitted models and persistence. |
| 9 | Shared-threshold warning metrics for four fitted models, constant 0.5 benchmark and cohort reliability bins for the two probability targets. |
| 10 | Synthetic deterministic integration check in (a). Panel (b) shows pooled step-size disagreement and peak timing, with individual recording symbols available from local results. Panels (c–d) show nested ensemble sizes and five inference seeds. |
| 11 | Event-window sensitivity, re-detection on 2-, 3- and 5-s prefixes of fixed 5-s paths, and continuous versus reference-normal operation. |

## Full figures from authorised local outputs

The following examples use a private output directory outside the repository. `HOPF_STUDY_ROOT` points to a complete local 5-ms project, including its model and derived outputs. The public repository contains no checkpoint, record-level trajectory, individual event label, offset sample or per-origin state.

```bash
export HOPF_STUDY_ROOT=/path/to/authorised/FOG_final_fit2s
export HOPF_PRIVATE_PLOT_DIR=/path/to/private/plot_inputs
python figures/fig04/extract.py
python figures/fig07/extract.py
export HOPF_FIG04_SAMPLE="$HOPF_PRIVATE_PLOT_DIR/fig04_sample.csv"
export HOPF_FIG07_SAMPLE="$HOPF_PRIVATE_PLOT_DIR/fig07_sample.csv"
python figures/redraw.py --figures 4 7 --out /path/to/private/figures
```

The stage extractor recomputes record- and participant-weighted means from the local stage results and samples ten origins per stage per retained participant. The phase extractor rebuilds the four outcome counts from the local compact event cache and samples 350 switches with a finite first peak in both conditions. The public code writes those samples only when explicitly invoked.

For the manuscript case, the original rollout needs to contain `meta.npz`, `events.npz`, `peaks_full.npz`, `z.npy` and `force.npy` for participant 33, trial 4. If a case export already exists, skip the first command.

```bash
python figures/fig03/extract_case.py
python figures/redraw.py --study-root "$HOPF_STUDY_ROOT" --figures 3 --out /path/to/private/figures
```

For the detailed Figure 10(b), supply the recording-level CSV from the step-size analysis, which includes a pooled row identified by `record=ALL`. Point `HOPF_FIG10_TRACE` to the archived deterministic benchmark to use the original compiled trace in (a).

```bash
export HOPF_FIG10_RECORDS=/path/to/private/integration_paired_records.csv
export HOPF_FIG10_TRACE=/path/to/private/integration_radius_trace.csv
python figures/redraw.py --figures 10 --out /path/to/private/figures
```

The `audit/` directory contains the original paired Monte Carlo, integration and trajectory-truncation checks. They operate on complete authorised rollout/analysis outputs. The deterministic benchmark uses an OpenMP-enabled compiler (`CXX`), and the full prefix re-detection script uses Linux fork workers. Font availability and numerical library versions can affect rendering.
