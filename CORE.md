# Running the 5 ms Hopf study

The public release contains the model implementation, run configuration, record splits and aggregate results. Full replay requires locally prepared forces and locally supplied or newly trained models. The archives of observed signals, participant-specific labels, per-origin outputs, and trained weights are excluded from this release.

## Environment and data

Start in the directory containing this guide. Full replay uses a 64-bit Linux CPU, Python 3.9.25 and a C++17 compiler (`g++`) with OpenMP. The original environment used PyTorch 2.6.0, NumPy 1.26.4 and SciPy 1.13.1. Allow several tens of GB when regenerating all trajectory banks.

Download the paired force recordings from the [Figshare link provided by Wang et al.](https://figshare.com/s/a14be7360925639736ba). Extract the directory with the participant subfolders and FD text files. Run these commands to rebuild local arrays, fit the peak scale, recover the reference events and check the cohort. These checks require no trained models.

```sh
python -m pip install -r FOG_final_fit2s/requirements.txt
python prepare_forces.py /path/to/extracted/Gdata
cd FOG_final_fit2s
python protocol/prepare_labels.py
python protocol/verify.py
python protocol/check_supervision.py
python training/verify_solver.py
```

The importer validates all three 100 Hz arrays in each recording using `data/force_sha256.csv`. The historical `raw_sha256` field in `data/manifest.csv` identifies the source NPZ container. Numerical inputs are checked independently of their file packaging. The label preparation script checks both the generated interval CSV and the locally computed peak-calibration JSON against the archived digests. Use the pinned Linux NumPy/SciPy runtime because tied peak selection can differ across builds. The cohort check expects 21 records, 13,580 chronological origins, 7,981 reference-normal origins, 7,888 scorable 2-s origins and 90 test events.

| Component | Source |
| --- | --- |
| Chronological splits | `data/manifest.csv` includes the final fit, final validation and first test time for each record. The first 65% of five-sample blocks forms the combined training and validation segment, and the first 80% of that segment is used to fit the network. |
| Training, inference and warning settings | `protocol/final.json` and `training/config.json` |
| Reference intervals, fitting-prefix peak scale and peak history | `protocol/labels.py`, `rollout/frozen/cycle_transition.py` |
| Encoder, branch/trunk networks, affine observation map and coefficient evaluation | `rollout/frozen/generalized_hopf_deeponet.py`, `rollout/frozen/dynamics.py` |
| CPU split solver and gradients | `rollout/frozen/split_kernel.cpp`, `rollout/frozen/split_autograd.py` (bistable), `monostable/kernel/` (independent monostable fit) |
| Simulated accepted peaks, first new timeout and warnings | `rollout/frozen/peak_pairing.py`, `rollout/frozen/analyze_results.py` |

The network uses 1.13 s of force history. Training uses an auxiliary 1-s event target. Inference uses 5-s trajectories, a 5-ms split step, 10-ms decoded outputs, 50-ms parameter blocks and 128 paths. The primary warning confirms two consecutive 50-ms origins with new-event probability strictly above 0.80 for the 2-s window.

## Local model preparation

From `FOG_final_fit2s/`, fit each record independently and stage its best corrected-validation checkpoint. Use clean local training-output directories. The two fits use distinct radial dynamics.

```sh
python training/train.py --dynamics bistable --out ./new_bistable --workers 8
python training/train.py --dynamics monostable --out ./new_monostable --workers 8
python protocol/stage_local_models.py ./new_bistable/records --dynamics bistable
python protocol/stage_local_models.py ./new_monostable/records --dynamics monostable
```

Researchers who already have the original weights can point the staging commands at their own banks of 21 trusted `<record>/model.pt` files. Add `--require-archived-state` to verify exact learned tensor identity for each recording against `provenance/checkpoint_digests.csv`. This manifest contains irreversible digests. Training from scratch can select different weights and yield different performance. The archived aggregate outputs provide the values plotted in the paper.

## Local trajectory replay

```sh
python rollout/run_all.py --workers 8
python rollout/extra_refinement.py
python rollout/export_compact.py
python monostable/replay_mono.py --workers 8
python monostable/score_models.py
python monostable/paired_warning.py
python monostable/force_comparison.py bistable
python monostable/force_comparison.py monostable
python monostable/force_comparison.py compare
python monostable/landmark.py
```

The primary replay writes `rollout/records/<record>/` with coefficient curves, latent and decoded paths, accepted peaks and first-event times. It also generates seed-specific event caches. Use `--seeds 2026` for a main-seed-only run. Refinement and five-seed analyses require their corresponding local caches. The independently fitted monostable model uses `monostable/rollout/records/<record>/`; the `monostable` intervention in the primary bank instead replaces the radial drift of the bistable fit. Store generated files in a local working copy.
