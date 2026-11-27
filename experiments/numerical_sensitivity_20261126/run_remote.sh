#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
parent="/home/student2/.conda/ode_result"
archive="$parent/unified_seed2026_20261027"
diffusion="$parent/diffusion_sensitivity_20261126"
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
common=(--archive "$archive" --diffusion "$diffusion" --out "$root")
status "AUDITING CHECKPOINTS"
"$py" "$diffusion/audit_checkpoints.py" --archive "$archive" --out checkpoints_before.json
status "PILOT Pt_31_FD31_1"
"$py" -u hope_numerical_sensitivity.py "${common[@]}" --cpu-workers 1 --records Pt_31_FD31_1
status "FULL REPLAY"
"$py" -u hope_numerical_sensitivity.py "${common[@]}" --cpu-workers 12
"$py" "$diffusion/audit_checkpoints.py" --archive "$archive" --out checkpoints_after.json --compare checkpoints_before.json
status "REPLAYS COMPLETE"
