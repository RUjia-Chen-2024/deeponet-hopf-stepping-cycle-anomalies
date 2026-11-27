#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
archive="/home/student2/.conda/ode_result/unified_seed2026_20261027"
py="/home/student2/anaconda3/envs/DeepONetGPU/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
cd "$root"
exec 9>".run.lock"
flock -n 9
status() {
  printf '%s %s\n' "$(date -Iseconds)" "$*" | tee run_status.txt
}
trap 'status "FAILED (exit $?)"' ERR
[[ ! -e run_status.txt ]] || { echo "Existing run status; resume by explicit phase"; exit 1; }
status "PILOT Pt_31_FD31_1"
"$py" -u hope_diffusion_sweep.py --archive "$archive" --out "$root" --cpu-workers 1 --records Pt_31_FD31_1 --phase infer
status "FULL_REPLAY 21 records, 7 multipliers"
"$py" -u hope_diffusion_sweep.py --archive "$archive" --out "$root" --cpu-workers 12 --phase infer
status "INFERENCE_COMPLETE"
"$py" audit_checkpoints.py --archive "$archive" --out checkpoints_after.json --compare checkpoints_before.json
status "CHECKPOINTS_UNCHANGED"
