# Stochastic Hopf early warning of stepping-cycle anomalies

Code and aggregate results for *Inverse modelling of stochastic Hopf dynamics for probabilistic early warning of stepping-cycle anomalies* (Rujia Chen, manuscript revision 25). The tag **`manuscript-5ms-code-v1.0.0`** identifies the 5 ms split-step study. The [earlier 10 ms implementation](https://github.com/RUjia-Chen-2024/tochastic-hopf-fog-early-warning-seed2026/tree/ea4ec181b89f3066111ebce8b4fe937922e36537) has a different protocol.

## Reproduce the tables from aggregate results

```bash
git clone --depth 1 --branch manuscript-5ms-code-v1.0.0 https://github.com/RUjia-Chen-2024/tochastic-hopf-fog-early-warning-seed2026.git hopf-5ms
cd hopf-5ms
python verify_release.py
python tables/rebuild.py --out reproduced/tables
```

These two Python commands use only the standard library. The output contains Tables A1 and B1–B3. [The table guide](tables/README.md) maps each table to its inputs and describes independent rescoring from local prediction and matching files. The [reference tables](tables/reproduced/) are also included as CSVs.

## Figures and simulation

[The figure guide](figures/FIGURES.md) lists the source and command for each figure and identifies the panels requiring local measurements or individual simulated paths. [The core workflow](CORE.md) covers model fitting, integration, simulated peak detection, warning confirmation and scoring. The original selected checkpoints, individual force histories and individual stochastic predictions are outside this public deposit. Recalculation from the reported weights requires a local copy. Code for new fits is included.

The original force recordings are available through the [Figshare sharing link provided by Wang et al.](https://figshare.com/s/a14be7360925639736ba). To prepare the numerical inputs, extract the directory containing the `Pt <number>/FD*.txt` files, then run:

```bash
python -m pip install -r FOG_final_fit2s/requirements.txt
python prepare_forces.py /path/to/extracted/Gdata
```

Use 64-bit Linux with Python 3.9.25 for the pinned scientific dependencies and a C++17 compiler with OpenMP for full simulation. The importer checks 63 array digests across the 21 recordings. The protocol uses chronological fitting, validation and test intervals within each recording.

## Main protocol and reference result

| Setting | Manuscript revision 25 |
|---|---|
| Integration | Symmetric split, 5 ms substeps, 100 Hz force output |
| Ensemble | 128 simulated paths over 5 s per origin |
| Outcome | First new force-peak timeout within 2 s, using a fitting-segment peak scale |
| Alarm | Two consecutive probabilities strictly greater than 0.80 |
| Main evaluation | 7,981 reference-normal origins, 7,888 with complete two-second follow-up, 90 reference events |
| Bistable model | 84/90 reference events covered, 189 alarms including 64 unmatched, median lead 0.880 s, retrospective-reference Brier score 0.217361 |

The [protocol configuration](FOG_final_fit2s/protocol/final.json) gives the seeds, integration and output steps, thresholds and evaluation windows. These outcomes concern force-defined stepping-cycle anomalies.
