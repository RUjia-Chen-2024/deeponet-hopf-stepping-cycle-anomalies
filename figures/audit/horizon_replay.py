"""Re-detect first timeouts after truncating each archived 5-ms-split force path.

Run with the original final-fit2s project as a positional argument. Writes JSON
to stdout. The fixed 5-s coefficient schedule, force path and observed context
are identical up to the truncation time for all three conditions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import scipy


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replay_record(directory, root):
    import analyze_results
    from peak_pairing import accepted_peaks, scan_gap

    record = directory.name
    stamp = json.loads((directory / "READY.json").read_text())
    assert (stamp["seed"], stamp["step_s"], stamp["output_dt"], stamp["draws"]) == (2026, .005, .01, 128)
    for filename in ("force.npy", "meta.npz", "events.npz"):
        assert sha(directory / filename) == stamp["payload_sha256"][filename], (record, filename)
    calibration = f"records/{record}/peak_calibration.json"
    for filename in (calibration, f"records/{record}/model.pt", f"records/{record}/reference_events.csv", "rollout/frozen/peak_pairing.py"):
        assert sha(root / filename) == stamp["dependencies_sha256"][filename], (record, filename)
    settings = json.loads((root / calibration).read_text())
    ds = stamp["output_dt"]
    M = stamp["draws"]
    force = np.load(directory / "force.npy", mmap_mode="r", allow_pickle=False)
    with np.load(directory / "meta.npz", allow_pickle=False) as meta:
        times = meta["origin_time"]
        use = meta["normal"]
        indexes = np.flatnonzero(use)
        contexts = meta["contexts"]
        ages = meta["ages"]
        refs = meta["references"]
        end = float(meta["raw_end"])
    with np.load(directory / "events.npz", allow_pickle=False) as ev:
        np.testing.assert_array_equal(times, ev["origin_time"])
        ref_first = ev["full__first"][use]
    assert force.shape == (len(times), M, 500, 2) and not np.isnan(ref_first).any()
    ref_events = ref_first <= 2 + 1e-9
    result = []
    for H in (2, 3, 5):
        first = np.empty_like(ref_first)
        for k, origin in enumerate(indexes):
            age = ages[origin]
            context = contexts[origin]
            for j, path in enumerate(force[origin, :, :int(H / ds)]):
                peaks = accepted_peaks(path, context, age, settings, ds)
                first[k, j] = scan_gap(peaks, age, settings["abnormal_gap"], H)[0]
        if H == 5:
            np.testing.assert_array_equal(first, ref_first, err_msg=f"Five-second replay for {record}")
        assert not np.isnan(first).any()
        events = first <= 2 + 1e-9
        risk = events.mean(axis=1)
        delta = risk - ref_events.mean(axis=1)
        score = analyze_results.evaluate(times[use], risk, refs, times[0], end, 2)
        result.append(dict(record=record, H=H, stats=score["stats"], leads=score["leads"],
                           additional_path_events=int((events & ~ref_events).sum()),
                           lost_path_events=int((~events & ref_events).sum()),
                           changed_origin_risks=int(np.count_nonzero(delta)),
                           sum_abs_risk_change=float(abs(delta).sum()),
                           max_abs_risk_change=float(abs(delta).max()), paths=events.size))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    assert (np.__version__, scipy.__version__) == ("1.26.4", "1.13.1"), "Use the final model's published environment"
    sys.path.insert(0, str(args.root / "rollout/frozen"))
    from analyze_results import pooled
    records = sorted(p.parent for p in (args.root / "rollout/records").glob("*/READY.json"))
    assert len(records) == 21
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        rows = [row for batch in pool.map(partial(replay_record, root=args.root), records) for row in batch]
    summaries = []
    for H in (2, 3, 5):
        group = [row for row in rows if row["H"] == H]
        score = pooled([row["stats"] for row in group], [row["leads"] for row in group], [], [])
        for col in ("additional_path_events", "lost_path_events", "changed_origin_risks", "sum_abs_risk_change", "paths"):
            score[col] = sum(row[col] for row in group)
        score["max_abs_risk_change"] = max(row["max_abs_risk_change"] for row in group)
        score["mean_abs_risk_change"] = score["sum_abs_risk_change"] / score["origins"]
        score["changed_paths"] = score["additional_path_events"] + score["lost_path_events"]
        score["changed_path_percent"] = 100 * score["changed_paths"] / score["paths"]
        assert (score["origins"], score["reference_events"], score["scored_origins"], score["paths"]) == (7981, 90, 7888, 1021568)
        if H == 5:
            assert (score["covered"], score["alarms"], score["unmatched"], score["changed_paths"]) == (84, 189, 64, 0)
            assert np.isclose(score["brier"], .217361372818086, atol=1e-13, rtol=0)
        summaries.append(dict(H=H, h=2, **score))
    print(json.dumps(dict(summary=summaries, records=rows), allow_nan=False, default=lambda n: n.item()))


if __name__ == "__main__":
    main()
