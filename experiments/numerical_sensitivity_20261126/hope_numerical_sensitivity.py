"""Replay the original checkpoints to compare integration and sampling precision."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import torch

from paired_solver import simulate_paired


SEED = 2026
BATCH_SIZE = 32
BASE_PATHS = 128
STEPS = (0.01, 0.005, 0.0025)
PATH_KEYS = ("first_01", "first_005", "first_0025")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def should_reuse(dest, provenance):
    manifest, arrays = dest / "COMPLETE.json", dest / "results.npz"
    if not (manifest.is_file() and arrays.is_file()):
        return False
    completion = read_json(manifest)
    if completion["provenance"] != provenance or completion["result_sha256"] != sha(arrays):
        raise ValueError(f"Completed replay has different inputs or code: {dest}")
    return True


def prior_reference(diffusion, name):
    path = diffusion / "records" / name / "first_onsets_and_risks.npz"
    manifest = read_json(path.with_name("COMPLETE.json"))
    if manifest["results_sha256"] != sha(path):
        raise ValueError(f"Diffusion runner output hash mismatch: {name}")
    with np.load(path, allow_pickle=False) as old:
        which = np.flatnonzero(old["multipliers"] == 1.)
        if len(which) != 1:
            raise ValueError(f"Missing unique lambda=1 reference: {name}")
        return path, manifest, old["origin_time"], old["peak_age"], old["first_onsets"][which[0]]


def accumulate_errors(decoded, scale, mean, totals):
    reference = (decoded[-1] * scale + mean).numpy()
    for i, values in enumerate(decoded):
        if i == 2:
            totals[i]["force_values"] += reference.size
            continue
        paired = values[:, :BASE_PATHS] if i == 0 else values
        force = (paired * scale + mean).numpy()
        difference = np.subtract(force, reference, dtype=np.float64)
        totals[i]["force_values"] += difference.size
        totals[i]["squared_error_sum"] += float(np.vdot(difference.ravel(), difference.ravel()))
        totals[i]["abs_error_sum"] += float(np.abs(difference).sum())


def run_record(archive, diffusion, out, row, hashes, code_hashes):
    from frozen_solver import simulate
    from generalized_hopf_deeponet import make_model
    from multihorizon_events import first_new_onsets
    from hope_diffusion_sweep import verify_inputs

    name = row["tag"].replace(" ", "_")
    source = archive / "source_snapshot" / "records" / name
    checkpoint_path = source / "model.pt"
    raw_path = archive / "reference_snapshot" / row["record"]
    archive_paths = [source / name for name in
                     ("model.pt", "metrics.json", "reference_events.csv", "network_inputs.npz", "peak_calibration.json")]
    for path in archive_paths:
        key = str(path.relative_to(archive / "source_snapshot"))
        if sha(path) != hashes[key]:
            raise ValueError(f"Source file hash mismatch: {path}")
    if sha(raw_path) != row["record_sha256"]:
        raise ValueError(f"Raw input hash mismatch: {name}")
    old_path, old_manifest, old_t, old_age, old_first = prior_reference(diffusion, name)
    checkpoint_hash = hashes[f"records/{name}/model.pt"]
    old_provenance = old_manifest["provenance"]
    nominal = dict(checkpoint_sha256=checkpoint_hash, backend="cpu", seed=SEED,
                   batch_size=BATCH_SIZE, draws=BASE_PATHS, raw_sha256=row["record_sha256"])
    if any(old_provenance[k] != v for k, v in nominal.items()):
        raise ValueError(f"Baseline diffusion replay has different settings: {name}")
    provenance = dict(record=name, **nominal, diffusion_reference_sha256=sha(old_path),
                      torch=torch.__version__, numpy=np.__version__, code_sha256=code_hashes)
    dest = out / "records" / name
    dest.mkdir(parents=True, exist_ok=True)
    if should_reuse(dest, provenance):
        print(f"{name}: verified completed replay", flush=True)
        return

    start = time.perf_counter()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    settings = read_json(source / "peak_calibration.json")
    with np.load(raw_path, allow_pickle=False) as raw:
        data = np.column_stack([raw[key] for key in ("t", "x", "y")])
    args, dt, times, histories, contexts, ages, boundary = verify_inputs(data, checkpoint, settings, source)
    # Keep the archive's floating-point representation of the 100-Hz grid
    # at every step size so the regression can compare exact onset times.
    peak_dt = dt / max(1, int(np.ceil(dt / .01)))
    np.testing.assert_array_equal(times, old_t)
    np.testing.assert_array_equal(ages, old_age)
    model = make_model(args, dt).eval()
    model.load_state_dict(checkpoint["state_dict"])
    mean = torch.as_tensor(checkpoint["mean"], dtype=torch.float32)
    scale = torch.as_tensor(checkpoint["scale"], dtype=torch.float32)
    inputs = torch.from_numpy(histories)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    # These streams never change the original coarse generator's draw order.
    extra = torch.Generator().manual_seed(SEED + 100_000)
    bridge = torch.Generator().manual_seed(SEED + 200_000)
    totals = [dict(step_s=step, reference_step_s=STEPS[-1], force_values=0,
                   abs_error_sum=0., squared_error_sum=0.) for step in STEPS]
    parts = [[], [], []]
    timing = {"force_error_comparison": 0., "original_solver_regression": 0.}
    checked_batches = 0
    max_residual = 0.
    setup_s = time.perf_counter() - start
    for lo in range(0, len(inputs), BATCH_SIZE):
        hi = min(lo + BATCH_SIZE, len(inputs))
        batch = inputs[lo:hi]
        audit_batch = lo == 0 or hi == len(inputs)
        if audit_batch:
            t0 = time.perf_counter()
            with torch.random.fork_rng(devices=[]):
                original, _, _, _ = simulate(model, batch, BASE_PATHS, 1.)
                expected_rng = torch.get_rng_state()
            timing["original_solver_regression"] += time.perf_counter() - t0
        coarse, half, quarter, diag = simulate_paired(model, batch, extra, bridge)
        if audit_batch:
            torch.testing.assert_close(coarse[:, :BASE_PATHS], original, rtol=0, atol=0)
            if not torch.equal(torch.get_rng_state(), expected_rng):
                raise ValueError("Original 128-path RNG consumption changed")
            checked_batches += 1
            del original
        for key, value in diag["timing_s"].items():
            phase = f"solver_{key}"
            timing[phase] = timing.get(phase, 0.) + float(value)
        max_residual = max(max_residual, float(diag["max_bridge_residual"]))
        decoded = (coarse, half, quarter)
        for i, values in enumerate(decoded):
            t0 = time.perf_counter()
            shape = (hi-lo, 512 if i == 0 else 128, 500, 2)
            if values.shape != shape or not torch.isfinite(values).all():
                raise ValueError(f"{name}: invalid force trajectory array at step {STEPS[i]}")
            force = (values * scale + mean).numpy()
            part = first_new_onsets(force, contexts[lo:hi], ages[lo:hi], settings, peak_dt)
            parts[i].append(part)
            phase = f"peak_events_{PATH_KEYS[i]}"
            timing[phase] = timing.get(phase, 0.) + time.perf_counter() - t0
            del force
        t0 = time.perf_counter()
        accumulate_errors(decoded, scale, mean, totals)
        timing["force_error_comparison"] += time.perf_counter() - t0
        del decoded, coarse, half, quarter
    results = [np.concatenate(group) for group in parts]
    np.testing.assert_array_equal(results[0][:, :BASE_PATHS], old_first)
    if max_residual > 1e-6:
        raise ValueError(f"{name}: Brownian increment split residual = {max_residual}")
    if sha(checkpoint_path) != checkpoint_hash:
        raise ValueError(f"Checkpoint changed while replaying {name}")
    path = dest / "results.npz"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    t0 = time.perf_counter()
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, origin_time=times, peak_age=ages, raw_end=float(data[-1, 0]),
                            test_boundary=boundary, dt=dt, provenance=json.dumps(provenance),
                            **dict(zip(PATH_KEYS, results)))
    temporary.replace(path)
    timing["setup"] = setup_s
    timing["save_npz"] = time.perf_counter() - t0
    manifest = dict(record=name, origins=len(times), provenance=provenance, result_sha256=sha(path),
                    baseline_offsets_exact=True, original_solver_batches_exact=checked_batches,
                    peak_grid_s=.01, peak_grid_exact_dt_s=peak_dt,
                    max_bridge_residual=max_residual, force_errors=totals,
                    timing_s=timing, wall_s=time.perf_counter()-start)
    write_json(dest / "COMPLETE.json", manifest)
    print(f"{name}: {len(times)} origins, original offsets exact, {manifest['wall_s']:.1f} s", flush=True)


def run_group(archive, diffusion, out, rows, hashes, code_hashes):
    sys.path[:0] = [str(archive / "source_snapshot" / "code"), str(archive), str(diffusion)]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for row in rows:
        run_record(archive, diffusion, out, row, hashes, code_hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--diffusion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-workers", type=int, default=12)
    parser.add_argument("--records", nargs="+")
    args = parser.parse_args()
    archive, diffusion, out = (p.resolve() for p in (args.archive, args.diffusion, args.out))
    if any(out == root or root in out.parents for root in (archive, diffusion)):
        parser.error("Use a separate output directory")
    manifest = read_json(archive / "source_snapshot" / "input_manifest.json")
    hashes = read_json(archive / "source_hashes.json")
    files = [Path(__file__), Path(__file__).with_name("paired_solver.py"), diffusion / "hope_diffusion_sweep.py",
             archive / "frozen_solver.py", archive / "multihorizon_events.py"]
    files.extend(sorted((archive / "source_snapshot" / "code").glob("*.py")))
    code_hashes = {path.name: sha(path) for path in files}
    for path in files:
        if path.parent.name == "code" and code_hashes[path.name] != hashes[f"code/{path.name}"]:
            raise ValueError(f"Archived code hash changed: {path}")
    if len(manifest) != 21:
        raise ValueError("Expected 21 source records")
    if args.records:
        manifest = [r for r in manifest if r["tag"].replace(" ", "_") in args.records]
        if len(manifest) != len(args.records):
            parser.error("Unknown or repeated record names")
    workers = min(args.cpu_workers, len(manifest))
    if workers < 1:
        parser.error("Use at least 1 CPU worker")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if workers == 1:
        run_group(archive, diffusion, out, manifest, hashes, code_hashes)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(run_group, archive, diffusion, out, manifest[i::workers], hashes, code_hashes)
                    for i in range(workers)]
            for job in jobs:
                job.result()
    names = [r["tag"].replace(" ", "_") for r in manifest]
    write_json(out / ("full_replay_wall.json" if not args.records else "pilot_wall.json"),
               dict(records=names, cpu_workers=workers, wall_s=time.perf_counter()-t0,
                    cached_pilot_may_be_reused=not bool(args.records)))
    print(f"Completed requested replay for {len(manifest)} records.", flush=True)


if __name__ == "__main__":
    main()
