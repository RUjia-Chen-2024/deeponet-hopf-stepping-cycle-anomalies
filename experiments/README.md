# Additional fixed-checkpoint sensitivity experiments

These completed CPU experiments reuse the 21 original full-model checkpoints. They
were executed on 26 November 2026 and added to this repository on 27 November 2026.
Their reference-normal test population contains 8,264 forecast origins, with 8,171
origins having complete two-second follow-up, and 91 reference events across seven
participants. The two-second alarm rule requires risk strictly above 0.80 at two
successive 0.05-s updates. Model fitting and the alarm threshold are fixed.

| Directory | Comparison | Published materials |
| --- | --- | --- |
| [Diffusion amplitude](diffusion_sensitivity_20261126/README.md) | Seven multipliers from 0 to 1.5, sharing Brownian increments | Executed code, 21 per-record event-time arrays, probabilities, alarms, event matches, paired diagnostics, bootstrap summaries, figures and audits |
| [Numerical settings](numerical_sensitivity_20261126/README.md) | 10/5/2.5-ms integration and 64/128/256/512 paths | Executed code, 21 per-record event-time arrays, probabilities, alarms, event matches, numerical errors, bootstrap summaries, timing and audits |

Both experiments share a CPU reference with 84/91 events covered, 173 alarms and a
pooled two-second Brier score of 0.23611862897843747. Each comparison uses this
reference from its own replay. The original primary GPU stream is retained in
`results/primary_seed2026/`, with 160 alarms. Its path stream differs from these
CPU experiments.

The numerical experiment reproduces the preceding diffusion experiment's
multiplier-one path-event times exactly. Its step-size comparison uses coupled
Brownian motion through a Brownian bridge, and its path-count comparison uses
nested prefixes of the same 512 paths. All decoded paths are evaluated on the
original 100-Hz peak-detection grid.

## Inspect and reproduce

The saved CSVs and NPZs can be inspected without running inference. Each directory
has a `SOURCE_MANIFEST.json` that lists all included archived files and their
SHA256 hashes. It also lists every omitted source file and its reason. The
original execution README is retained as `ARCHIVED_README.md`; each new README
provides paths relative to this repository.

Install dependencies from the repository root with
`python -m pip install -r requirements.txt`. NumPy reads the saved event arrays,
Matplotlib renders the figures, and PyTorch is needed to run simulations. The
recorded CPU environment used PyTorch 2.6.0+cu124 and NumPy 1.26.4. The CUDA build
of PyTorch was used with CPU tensors in these experiments.

Replaying inference or recomputing reference-based scores requires the complete
matching original archive. Its layout is documented in the two experiment
READMEs and [the main-text replay guide](../main_text/TRAINING_AND_REPLAY.md).
The archive contains the raw reference records and cached model inputs in
addition to the checkpoints already published under `main_text/models/full/`.
The new event-time NPZs contain first-onset arrays and risks. They do not contain
the raw force recordings or full decoded force trajectories.

The execution scripts, result files, logs and protocols are preserved byte for
byte. `run_remote.sh` and paths recorded within protocols describe the execution
host. Use the explicit CLI arguments in the new READMEs with your own archive and
output paths. The original proposal text, process IDs, lock files and duplicate
prebuilt archive are omitted. Full-cohort results are at each experiment root;
the numerical directory also retains its separately labelled `pilot_score/`.
