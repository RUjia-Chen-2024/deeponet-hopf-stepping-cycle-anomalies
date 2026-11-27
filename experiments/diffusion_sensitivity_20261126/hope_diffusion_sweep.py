"""Frozen-model diffusion sensitivity, with common Brownian increments.

Inference changes only the multiplier of the learned diffusion amplitude.
Weights, accepted-peak rules, normal test origins, and original model inputs
are read from the immutable seed-2026 archive. No training takes place.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
import torch


EPS = 1e-9
HORIZONS = np.array([1., 2., 3., 5.])
DEFAULT_MULTIPLIERS = [0., .25, .5, .75, 1., 1.25, 1.5]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def rng_state(device):
    return (torch.get_rng_state().clone(),
            torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None)


def set_rng(state, device):
    torch.set_rng_state(state[0])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state[1], device)


def equal_rng(first, second):
    return (torch.equal(first[0], second[0]) and
            (first[1] is None and second[1] is None or
             first[1] is not None and second[1] is not None and torch.equal(first[1], second[1])))


def rng_digest(state):
    digest = hashlib.sha256(state[0].numpy().tobytes())
    if state[1] is not None:
        digest.update(state[1].cpu().numpy().tobytes())
    return digest.hexdigest()


def verify_inputs(raw, checkpoint, settings, source):
    """Reconstruct all original inputs, then compare with the archived arrays."""
    from history_window import history_specification, network_histories
    from cycle_transition import observed_contexts

    args = SimpleNamespace(**checkpoint["args"])
    dt = float(checkpoint["dt"])
    if (args.stride, args.history_cycles, args.horizon, args.observation_aggregation) != (5, 1., 100, "endpoint"):
        raise ValueError("Expected the original 1T, 5-second endpoint checkpoint")
    if abs(dt - .05) > EPS or abs(args.cycle - 1.13) > EPS:
        raise ValueError("Original sampling and history convention changed")
    blocks = raw[:len(raw)//args.stride*args.stride].reshape(-1, args.stride, 3)
    block_times = blocks[:, -1, 0]
    if not np.allclose(np.diff(block_times), dt, rtol=0, atol=1e-5):
        raise ValueError("Raw samples are not at the original regular cadence")
    split = int(args.train_fraction * len(blocks))
    metrics = load_json(source / "metrics.json")
    if abs(block_times[split] - metrics["split"]["test_boundary"]) > EPS:
        raise ValueError("Test boundary differs from archive")
    ids = np.arange(split, len(blocks))
    times = block_times[ids]
    reference = [(float(r["onset"]), float(r["offset"])) for r in read_csv(source / "reference_events.csv")]
    normal = np.ones(len(times), dtype=bool)
    for start, stop in reference:
        normal &= ~((times >= start - EPS) & (times <= stop + EPS))
    ids, times = ids[normal], times[normal]
    mean, scale = np.asarray(checkpoint["mean"]), np.asarray(checkpoint["scale"])
    normalized = ((blocks.mean(1)[:, 1:] - mean) / scale).astype("float32")
    specification = history_specification(raw[:, 0], args.stride, args.history, args.history_cycles, args.cycle)
    histories = network_histories(normalized, raw, ids, args.stride, mean, scale, specification)
    with np.load(source / "network_inputs.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(times, saved["origin_time"])
        np.testing.assert_array_equal(histories, saved["inputs"])
    contexts, ages = observed_contexts(raw, ids, args.stride, settings)
    if not len(times) or not np.isfinite(histories).all() or not np.isfinite(ages).all():
        raise ValueError("Missing or nonfinite inputs/observed peak ages")
    return args, dt, times, histories, contexts, ages, metrics["split"]["test_boundary"]


def infer_group(config, names, device_name, code_hashes):
    archive, out = Path(config["archive"]), Path(config["out"])
    sys.path[:0] = [str(archive / "source_snapshot" / "code"), str(archive)]
    from frozen_solver import simulate
    from generalized_hopf_deeponet import make_model
    from cycle_transition import hard_cycle_risk
    from multihorizon_events import first_new_onsets, cumulative_risks

    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    expected = load_json(archive / "source_hashes.json")
    manifest = {r["tag"].replace(" ", "_"): r for r in load_json(archive / "source_snapshot" / "input_manifest.json")}
    complete = []
    for name in names:
        source = archive / "source_snapshot" / "records" / name
        checkpoint_path = source / "model.pt"
        raw_path = archive / "reference_snapshot" / manifest[name]["record"]
        audited_paths = [checkpoint_path, raw_path] + [source / key for key in
                         ("network_inputs.npz", "peak_calibration.json", "metrics.json", "reference_events.csv")]
        input_hashes = {str(path.relative_to(archive)): sha(path) for path in audited_paths}
        for path in audited_paths:
            if path == raw_path:
                if sha(path) != manifest[name]["record_sha256"]:
                    raise ValueError(f"Raw record differs from input manifest: {name}")
            else:
                if sha(path) != expected[str(path.relative_to(archive / "source_snapshot"))]:
                    raise ValueError(f"Source archive hash mismatch: {path}")
        checkpoint_hash = sha(checkpoint_path)
        original = load_json(archive / "results" / "records" / name / "COMPLETE.json")
        if original["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(f"Checkpoint differs from original main evaluation: {name}")
        provenance = dict(record=name, checkpoint_sha256=checkpoint_hash,
                          raw_sha256=sha(raw_path), code_sha256=code_hashes, input_sha256=input_hashes,
                          seed=config["seed"], batch_size=config["batch_size"], draws=config["draws"],
                          multipliers=config["multipliers"], horizons=HORIZONS.tolist(),
                          backend=device.type, device_type=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                          torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                          paired_brownian=True, original_normal_only=True)
        dest = out / "records" / name
        dest.mkdir(parents=True, exist_ok=True)
        result_path = dest / "first_onsets_and_risks.npz"
        completion = dest / "COMPLETE.json"
        if result_path.exists() and completion.exists():
            previous = load_json(completion)
            if previous["provenance"] != provenance or previous["results_sha256"] != sha(result_path):
                raise ValueError(f"Existing result has different provenance or bytes: {name}")
            complete.append(previous)
            print(name, "verified existing completed replay", flush=True)
            continue

        start_time = time.perf_counter()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        settings = load_json(source / "peak_calibration.json")
        with np.load(raw_path, allow_pickle=False) as data:
            raw = np.column_stack([data[key] for key in ("t", "x", "y")])
        args, dt, times, histories, contexts, ages, boundary = verify_inputs(raw, checkpoint, settings, source)
        model = make_model(args, dt).to(device).eval()
        model.load_state_dict(checkpoint["state_dict"])
        mean = torch.as_tensor(checkpoint["mean"], dtype=torch.float32, device=device)
        scale = torch.as_tensor(checkpoint["scale"], dtype=torch.float32, device=device)
        inputs = torch.as_tensor(histories, dtype=torch.float32, device=device)
        first_parts = {v: [] for v in config["multipliers"]}
        batch_states = []
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        for lo in range(0, len(times), config["batch_size"]):
            hi = min(lo + config["batch_size"], len(times))
            before = rng_state(device)
            after = None
            curve_ref = None
            for multiplier in [1.] + [m for m in config["multipliers"] if m != 1.]:
                set_rng(before, device)
                draws = 1 if multiplier == 0 else config["draws"]
                fine, _, curve, fine_dt = simulate(model, inputs[lo:hi], draws, multiplier)
                current_after = rng_state(device)
                if multiplier == 1.:
                    after, curve_ref = current_after, curve.detach().clone()
                else:
                    torch.testing.assert_close(curve, curve_ref, rtol=0, atol=0)
                    if multiplier != 0 and not equal_rng(current_after, after):
                        raise ValueError("Paired variants consumed different random increments")
                if abs(fine_dt - .01) > 1e-6 or fine.shape[2] != 500:
                    raise ValueError("Unexpected fine simulation cadence")
                force = (fine * scale + mean).detach().cpu().numpy()
                if not np.isfinite(force).all():
                    raise FloatingPointError(f"{name}: nonfinite force at lambda={multiplier}")
                first = first_new_onsets(force, contexts[lo:hi], ages[lo:hi], settings, fine_dt)
                if multiplier == 1. and lo == 0:
                    legacy, _ = hard_cycle_risk(force, contexts[lo:hi], ages[lo:hi], settings, fine_dt, 1.)
                    np.testing.assert_allclose(cumulative_risks(first)[:, 0], legacy, rtol=0, atol=0, equal_nan=True)
                if multiplier == 0:
                    first = np.repeat(first, config["draws"], axis=1)
                first_parts[multiplier].append(first)
                del fine, force, curve
            set_rng(after, device)
            batch_states.append(dict(first=lo, stop=hi, before_sha256=rng_digest(before), after_sha256=rng_digest(after)))
        first = np.stack([np.concatenate(first_parts[m]) for m in config["multipliers"]])
        risks = np.stack([cumulative_risks(item) for item in first])
        if first.shape != (len(config["multipliers"]), len(times), config["draws"]):
            raise ValueError("Unexpected stacked onset array shape")
        finite = np.isfinite(risks).all(-1)
        if np.any(np.diff(risks, axis=-1)[finite] < -1e-12):
            raise ValueError("Cumulative event risks are not nested")
        if not np.all(np.isnan(risks) == np.isnan(risks[config["multipliers"].index(1.)])):
            raise ValueError("Multipliers have different risk-evaluable origin masks")
        if 0. in config["multipliers"]:
            deterministic = risks[config["multipliers"].index(0.)]
            if not np.isin(deterministic[np.isfinite(deterministic)], [0., 1.]).all():
                raise ValueError("Zero diffusion produced a non-binary event risk")
        temporary = result_path.with_name(f".{name}.{os.getpid()}.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, origin_time=times, peak_age=ages,
                                multipliers=np.array(config["multipliers"]), horizons=HORIZONS,
                                first_onsets=first, risks=risks, raw_end=float(raw[-1, 0]),
                                test_boundary=boundary, dt=dt, provenance=json.dumps(provenance))
        temporary.replace(result_path)
        for path in audited_paths:
            if sha(path) != input_hashes[str(path.relative_to(archive))]:
                raise ValueError(f"Input or checkpoint changed during replay: {path}")
        audit = dict(provenance=provenance, record=name, origins=len(times), checkpoint_unchanged=True,
                     all_inputs_unchanged=True, archived_inputs_exact=True, paired_random_states_exact=True,
                     shared_coefficients_exact=True, one_second_matches_legacy=True,
                     zero_diffusion_binary=True, saved_rng_batch_hashes=batch_states,
                     elapsed_s=time.perf_counter()-start_time, results_sha256=sha(result_path))
        save_json(completion, audit)
        complete.append(audit)
        print(name, f"complete: {len(times)} origins, elapsed={audit['elapsed_s']:.2f}s", flush=True)
        del model, inputs, first, risks, first_parts
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase", choices=["infer"], default="infer")
    parser.add_argument("--records", nargs="+")
    parser.add_argument("--cpu-workers", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--draws", type=int, default=128)
    parser.add_argument("--multipliers", type=float, nargs="+", default=DEFAULT_MULTIPLIERS)
    args = parser.parse_args()
    archive, out = args.archive.resolve(), args.out.resolve()
    if out == archive or archive in out.parents:
        parser.error("Use a separate output directory outside the original archive")
    if args.seed != 2026 or args.batch_size != 32 or args.draws != 128:
        parser.error("This frozen protocol requires seed 2026, batch-size 32, draws 128")
    multipliers = list(args.multipliers)
    if (len(set(multipliers)) != len(multipliers) or 1. not in multipliers or 0. not in multipliers
            or not all(np.isfinite(v) and v >= 0 for v in multipliers)):
        parser.error("Multipliers must be distinct nonnegative finite values including 0 and 1")
    manifest = load_json(archive / "source_snapshot" / "input_manifest.json")
    names = [row["tag"].replace(" ", "_") for row in manifest]
    if len(names) != 21 or len(set(names)) != 21:
        parser.error("Expected the original 21-record archive")
    if args.records:
        if len(set(args.records)) != len(args.records) or not set(args.records) <= set(names):
            parser.error("Record selection contains duplicates or unknown tags")
        names = [name for name in names if name in args.records]
    expected = load_json(archive / "source_hashes.json")
    code = [Path(__file__), archive / "frozen_solver.py", archive / "multihorizon_events.py"]
    code.extend(sorted((archive / "source_snapshot" / "code").glob("*.py")))
    for path in code:
        if path.parent.name == "code" and sha(path) != expected[f"code/{path.name}"]:
            raise ValueError(f"Archived source code changed: {path}")
    code_hashes = {path.name: sha(path) for path in code}
    config = dict(archive=str(archive), out=str(out), seed=args.seed, batch_size=args.batch_size,
                  draws=args.draws, multipliers=multipliers)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "inference_protocol.json"
    protocol = dict(**config, history_seconds=1.13, simulation_s=5., fine_dt_s=.01,
                    update_dt_s=.05, horizon_s=HORIZONS.tolist(), threshold=.80, confirmation=2,
                    normal_only=True, training=False, paired_brownian=True, code_sha256=code_hashes)
    if config_path.exists() and load_json(config_path) != protocol:
        raise ValueError("Existing output protocol differs; use a new directory")
    save_json(config_path, protocol)
    workers = min(args.cpu_workers if args.device == "cpu" else 1, len(names))
    if workers < 1:
        parser.error("Need at least one CPU worker")
    tasks = [(config, names[k::workers], args.device, code_hashes) for k in range(workers)]
    results = []
    if workers == 1:
        results.extend(infer_group(*tasks[0]))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(infer_group, *task) for task in tasks]
            for future in futures:
                results.extend(future.result())
    ordered = {row["record"]: row for row in results}
    save_json(out / "infer_manifest.json", dict(records=[ordered[name] for name in names],
              complete_requested=len(ordered), requested_records=names,
              full_cohort=len(ordered) == 21, original_checkpoints_unchanged=True))
    print(f"INFERENCE COMPLETE: {len(ordered)} records", flush=True)


if __name__ == "__main__":
    main()
