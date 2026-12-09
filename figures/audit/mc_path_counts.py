"""Nested ensemble-size and repeated-inference checks on the final 2-s event cache.

Run from any directory with Python and NumPy. Supply an optional --project
argument for the FOG_final_fit2s project and --out for the output directory.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import tarfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PATH_COUNTS = (16, 32, 64, 128, 256, 512)
SEEDS = (2026, 1, 2, 3, 4, 5)
EPS = 1e-9
FIELDS = ("origins", "scored_origins", "covered", "alarms", "matched", "unmatched",
          "tail_censored", "brier", "median_lead_s")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_cache(project):
    folder = project / "rollout/compact"
    archive = folder / "event_cache.tar.gz"
    expected = json.loads((folder / "manifest.json").read_text())
    with archive.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    assert archive_hash == expected["sha256"]
    banks = defaultdict(lambda: defaultdict(dict))
    with tarfile.open(archive, "r|gz") as tar:
        for entry in tar:
            parts = entry.name.split("/")
            name = parts[-1]
            if parts[0] not in ("records", "seeds") or name not in ("events.npz", "meta.npz", "source_metadata.json"):
                continue
            record, seed = parts[-2], 2026 if parts[0] == "records" else int(parts[1])
            run = banks[record][seed]
            data = tar.extractfile(entry).read()
            if name == "source_metadata.json":
                run["marker"] = json.loads(data)
                continue
            run[name] = digest(data)
            with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
                if name == "events.npz":
                    first = arrays["full__first"]
                    # The official scorer leaves an origin missing if any first
                    # event time is unknown. Verify complete path ascertainment.
                    assert ((first > 0) & ~np.isnan(first)).all(), (record, seed)
                    run["event"] = first <= 2 + EPS
                    run["t"] = arrays["origin_time"]
                else:
                    run["meta"] = {k: arrays[k] for k in ("normal", "references", "origin_time", "raw_end")}
    assert len(banks) == 21
    dep_hashes = {}
    provenance = Counter()
    for record, runs in banks.items():
        assert set(runs) == set(SEEDS)
        base = runs[2026]["marker"]
        for rel, expected_hash in base["dependencies_sha256"].items():
            # The compact Windows copy ships the C++ source, not the Linux ELF.
            if rel == "rollout/frozen/libsplit.so" and not (project / rel).exists():
                continue
            if rel not in dep_hashes:
                with (project / rel).open("rb") as stream:
                    dep_hashes[rel] = hashlib.file_digest(stream, "sha256").hexdigest()
            assert dep_hashes[rel] == expected_hash, rel
        times = runs[2026]["meta"]["origin_time"]
        for seed, run in runs.items():
            marker = run["marker"]
            assert (marker["record"], marker["seed"], marker["draws"], marker["step_s"],
                    marker["output_dt"], marker["batch"], marker["test_stream"]) == (
                        record, seed, 128, .005, .01, 32, "chronological_full")
            assert marker["dependencies_sha256"] == base["dependencies_sha256"]
            assert marker["checkpoint_sha256"] == base["dependencies_sha256"][f"records/{record}/model.pt"]
            for key in ("events.npz", "meta.npz"):
                if key in run:
                    assert run[key] == marker["payload_sha256"][key], (record, seed, key)
            np.testing.assert_array_equal(run["t"], times)
            assert run["event"].shape == (len(times), 128)
            provenance[marker["source"]] += 1
        for a, b in combinations(SEEDS, 2):
            assert not np.array_equal(runs[a]["event"], runs[b]["event"]), (record, a, b)
    return banks, archive_hash, provenance


def check_published(saved, recomputed, policy, seed):
    row, = [r for r in saved if r["variant"] == "full" and r["policy"] == policy and
            int(r["seed"]) == seed and float(r["event_window_s"]) == 2]
    for key in FIELDS:
        np.testing.assert_allclose(recomputed[key], float(row[key]), rtol=0, atol=1e-12,
                                   err_msg=f"{policy}, seed {seed}, {key}")


def main(project, out):
    sys.path.insert(0, str(project / "rollout/frozen"))
    from analyze_results import evaluate, pooled, warning_flags
    from run_continuous import policy_rows, summarize

    banks, archive_hash, provenance = read_cache(project)
    nested, discrepancies, repeats = defaultdict(list), defaultdict(list), defaultdict(list)
    nested_hits = defaultdict(set)
    for record, runs in sorted(banks.items()):
        meta = runs[2026]["meta"]
        t, normal, references = meta["origin_time"], meta["normal"], meta["references"]
        raw_end = float(meta["raw_end"])
        events = np.concatenate([runs[seed]["event"][normal] for seed in (2026, 1, 2, 3)], axis=1)
        comparison = np.concatenate([runs[seed]["event"][normal] for seed in (4, 5)], axis=1).mean(axis=1)
        for count in PATH_COUNTS:
            risk = events[:, :count].mean(axis=1)
            evaluated = evaluate(t[normal], risk, references, t[0], raw_end, 2)
            nested[count].append((evaluated["stats"], evaluated["leads"]))
            nested_hits[count].update((record, e["reference_onset"]) for e in evaluated["events"] if e["covered"])
            discrepancies[count].append(abs(risk - comparison))
        gap = references[:, 0] - t[:, None]
        label = ((gap > EPS) & (gap <= 2 + EPS)).any(axis=1)
        for seed in SEEDS[1:]:
            risk = runs[seed]["event"].mean(axis=1)
            flag = warning_flags(t, risk)
            repeats[seed].append(policy_rows(record, "continuous", t, risk, flag, np.ones_like(normal),
                                             ~normal, label, t + 2 <= raw_end + EPS, references, t[0], .05))
    with (project / "warning/results/summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        saved = list(csv.DictReader(stream))
    m_rows, seed_rows = [], []
    for count in PATH_COUNTS:
        stats, leads = zip(*nested[count])
        result = pooled(stats, leads, [], [])
        assert (result["origins"], result["scored_origins"], result["reference_events"]) == (7981, 7888, 90)
        if count == 128:
            check_published(saved, result, "normal_only", 2026)
        m_rows.append({"paths": count, "reference_events": 90, **{k: result[k] for k in FIELDS},
                       "disjoint_reference_mae": np.concatenate(discrepancies[count]).mean(),
                       "theoretical_max_se": .5 / np.sqrt(count)})
    seed_hits = []
    for seed in SEEDS[1:]:
        counts, alarms, events = zip(*repeats[seed])
        result = summarize("continuous", counts, sum(alarms, []), sum(events, []))
        seed_hits.append({(r["record"], r["reference_onset"]) for group in events for r in group if r["covered"]})
        check_published(saved, result, "continuous", seed)
        assert result["events"] == 90
        seed_rows.append({"seed": seed, "paths": 128, "reference_events": 90,
                          **{k: result[k] for k in FIELDS}})
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "mc_path_counts.csv", m_rows)
    write_rows(out / "seeds_continuous.csv", seed_rows)
    ranges = []
    for metric in ("covered", "alarms", "unmatched", "brier", "median_lead_s"):
        values = [r[metric] for r in seed_rows]
        ranges.append(dict(metric=metric, mean=float(np.mean(values)), minimum=min(values), maximum=max(values)))
    write_rows(out / "seeds_mean_range.csv", ranges)
    audit = {
        "archive_sha256": archive_hash, "record_count": len(banks), "inference_manifests_by_source": dict(provenance),
        "ensemble_block_seeds_in_order": [2026, 1, 2, 3], "separate_comparison_block_seeds": [4, 5],
        "raw_paths_per_seed": 128, "simulation_horizon_s": 5, "event_window_s": 2,
        "step_s": .005, "output_dt_s": .01, "origin_dt_s": .05,
        "mc_policy": "Retrospective reference-normal origins, strict threshold >0.80 with two consecutive confirmations.",
        "mc_proxy": "Mean absolute probability difference from a separate 256-path Monte Carlo estimate at the same 7,981 reference-normal origins. The comparison estimate has sampling uncertainty.",
        "mc_theory": "Worst-case conditional Bernoulli standard error 1/(2 sqrt(M)) for M conditionally independent paths. This bound has no event-label or checkpoint uncertainty component.",
        "seeds_policy": "Continuous chronological test stream, 128 paths per origin for each seed.",
        "score_target": "Retrospective, fitting-scale reference. Brier includes only origins with complete 2-s follow-up and finite risk. The target is a new reference onset in (t,t+2 s].",
        "continuous_seeds_event_id_intersection_n": len(set.intersection(*seed_hits)),
        "continuous_seeds_event_id_union_n": len(set.union(*seed_hits)),
        "nested_event_ids_differing_from_M128": {m: len(nested_hits[m] ^ nested_hits[128]) for m in PATH_COUNTS},
        "verified_against_saved": "All nine reported fields at M=128, seed 2026, normal-only, and the five continuous single-seed rows (1 to 5).",
        "archive_checks": "For all 126 banks verified event payload SHA256, dependency hash agreement, local file hashes (including model, calibration, labels and solver C++ source), exact origin and path counts, member seeds, and differing two-second event arrays across each pair of seeds for each record. The Linux libsplit.so hash was compared between manifests only where that binary was absent locally."
    }
    (out / "mc_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parents[1] / "FOG_final_fit2s")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    main(args.project.resolve(), args.out.resolve())
