"""Score paired fixed-checkpoint diffusion replays without changing any threshold."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


EPS = 1e-9
DT = .05
HORIZONS = (1., 2., 3., 5.)
THRESHOLD = .80
CONFIRM = 2


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def divide(x, y):
    return float(x / y) if y else None


def median(values):
    return float(np.median(values)) if len(values) else None


def mean(values):
    return float(np.mean(values)) if len(values) else None


def warning_flags(times, risk):
    streak, active, previous = 0, False, None
    flags = np.zeros(len(times), dtype=bool)
    for i, (time, probability) in enumerate(zip(times, risk)):
        if previous is not None and time - previous > 1.5 * DT:
            streak, active = 0, False
        above = bool(probability > THRESHOLD)
        streak = streak + 1 if above else 0
        if not above:
            active = False
        if streak >= CONFIRM and not active:
            flags[i], active = True, True
        previous = time
    return flags


def evaluate(times, risk, references, boundary, raw_end, horizon):
    flags = warning_flags(times, risk)
    onsets = references[:, 0]
    complete = times + horizon <= raw_end + EPS
    labels = np.any((onsets - times[:, None] > EPS) & (onsets - times[:, None] <= horizon + EPS), axis=1)
    valid = complete & np.isfinite(risk)
    positive, negative = valid & labels, valid & ~labels
    error = (risk - labels) ** 2
    alarms, events, leads = [], [], []
    for time in times[flags]:
        later = onsets[onsets > time + EPS]
        lead = float(later[0] - time) if len(later) else None
        status = "matched" if lead is not None and lead <= horizon + EPS else "unmatched" if time + horizon <= raw_end + EPS else "tail_censored"
        alarms.append(dict(warning_time=float(time), next_reference_onset=float(later[0]) if len(later) else None,
                           lead_s=lead, status=status, complete_followup=int(time + horizon <= raw_end + EPS)))
    alarm_times = times[flags]
    for k, (onset, end) in enumerate(references):
        if onset < boundary - EPS:
            continue
        previous_end = references[k - 1, 1] if k else -np.inf
        in_window = (times > previous_end + EPS) & (onset - times > EPS) & (onset - times <= horizon + EPS)
        hits = alarm_times[(alarm_times > previous_end + EPS) & (onset - alarm_times > EPS) & (onset - alarm_times <= horizon + EPS)]
        first = float(hits[0]) if len(hits) else None
        lead = float(onset - first) if first is not None else None
        if lead is not None:
            leads.append(lead)
        events.append(dict(reference_onset=float(onset), reference_end=float(end),
                           previous_reference_end=float(previous_end) if np.isfinite(previous_end) else None,
                           eligible_origins=int(in_window.sum()), covered=int(first is not None), first_alarm=first, lead_s=lead))
    stats = dict(origins=len(times), reference_events=len(events), covered=len(leads), alarms=len(alarms),
                 matched=sum(r["status"] == "matched" for r in alarms),
                 unmatched=sum(r["status"] == "unmatched" for r in alarms),
                 tail_censored=sum(r["status"] == "tail_censored" for r in alarms),
                 scored_origins=int(valid.sum()), positive_origins=int(positive.sum()), negative_origins=int(negative.sum()),
                 unknown_origins=int((~np.isfinite(risk)).sum()), brier_sum=float(error[valid].sum()),
                 positive_error_sum=float(error[positive].sum()), negative_error_sum=float(error[negative].sum()),
                 positive_risk_sum=float(risk[positive].sum()), negative_risk_sum=float(risk[negative].sum()))
    return dict(stats=stats, leads=leads, events=events, alarms=alarms, labels=labels, complete=complete, valid=valid, flags=flags)


def path_pair(first, reference, p, base, evaluated, baseline, horizon):
    valid_path = ~np.isnan(first) & ~np.isnan(reference)
    event, reference_event = first <= horizon + EPS, reference <= horizon + EPS
    created = valid_path & event & ~reference_event
    prevented = valid_path & ~event & reference_event
    valid_origin = np.isfinite(p) & np.isfinite(base)
    difference = p[valid_origin] - base[valid_origin]
    common = {r["reference_onset"]: r["lead_s"] for r in evaluated["events"] if r["covered"]}
    old = {r["reference_onset"]: r["lead_s"] for r in baseline["events"] if r["covered"]}
    paired = [common[k] - old[k] for k in common.keys() & old.keys()]
    counts = dict(valid_paths_vs_lambda_1=int(valid_path.sum()), created_vs_lambda_1=int(created.sum()),
                  prevented_vs_lambda_1=int(prevented.sum()), paired_risk_origins=int(valid_origin.sum()),
                  risk_change_sum_vs_lambda_1=float(difference.sum()), abs_risk_change_sum_vs_lambda_1=float(abs(difference).sum()),
                  paired_both_covered=len(paired), paired_lambda_only=len(common.keys() - old.keys()),
                  paired_reference_only=len(old.keys() - common.keys()),
                  paired_neither=len(evaluated["events"]) - len(common.keys() | old.keys()),
                  risk_threshold_upcross_origins=int((valid_origin & (p > THRESHOLD) & (base <= THRESHOLD)).sum()),
                  risk_threshold_downcross_origins=int((valid_origin & (p <= THRESHOLD) & (base > THRESHOLD)).sum()))
    if valid_path.any():
        assert abs(float(difference.mean()) - (counts["created_vs_lambda_1"] - counts["prevented_vs_lambda_1"]) / counts["valid_paths_vs_lambda_1"]) < 1e-12
    return counts, paired


def zero_pair(first, zero, p, pzero, horizon):
    valid = ~np.isnan(first) & ~np.isnan(zero)
    event, event_zero = first <= horizon + EPS, zero <= horizon + EPS
    valid_origins = np.isfinite(p) & np.isfinite(pzero)
    counts = dict(valid_vs_zero=int(valid.sum()), created_vs_zero=int((valid & event & ~event_zero).sum()),
                  prevented_vs_zero=int((valid & ~event & event_zero).sum()),
                  no_event_zero=int((valid & ~event_zero).sum()), event_zero=int((valid & event_zero).sum()),
                  valid_origins_vs_zero=int(valid_origins.sum()), risk_change_sum_vs_zero=float((p[valid_origins] - pzero[valid_origins]).sum()))
    if valid.any():
        assert abs(counts["risk_change_sum_vs_zero"] / counts["valid_origins_vs_zero"] - (counts["created_vs_zero"] - counts["prevented_vs_zero"]) / counts["valid_vs_zero"]) < 1e-12
    return counts


def pooled(stats, leads, pair, paired_leads):
    total = {key: sum(row[key] for row in stats) for key in stats[0]}
    result = dict(total)
    result.update(records=len(stats), exposure_s=total["origins"] * DT,
                  event_coverage=divide(total["covered"], total["reference_events"]),
                  alarms_per_normal_minute=divide(60 * total["alarms"], total["origins"] * DT),
                  unmatched_per_normal_minute=divide(60 * total["unmatched"], total["origins"] * DT),
                  matched_alarm_fraction=divide(total["matched"], total["matched"] + total["unmatched"]),
                  brier=divide(total["brier_sum"], total["scored_origins"]),
                  positive_mse=divide(total["positive_error_sum"], total["positive_origins"]),
                  negative_mse=divide(total["negative_error_sum"], total["negative_origins"]),
                  positive_brier_contribution=divide(total["positive_error_sum"], total["scored_origins"]),
                  negative_brier_contribution=divide(total["negative_error_sum"], total["scored_origins"]),
                  positive_mean_risk=divide(total["positive_risk_sum"], total["positive_origins"]),
                  negative_mean_risk=divide(total["negative_risk_sum"], total["negative_origins"]),
                  median_lead_s=median([x for a in leads for x in a]), mean_lead_s=mean([x for a in leads for x in a]))
    if pair:
        pm = {key: sum(row[key] for row in pair) for key in pair[0]}
        result.update(pm)
        result.update(mean_risk_change_vs_lambda_1=divide(pm["risk_change_sum_vs_lambda_1"], pm["paired_risk_origins"]),
                      mean_abs_risk_change_vs_lambda_1=divide(pm["abs_risk_change_sum_vs_lambda_1"], pm["paired_risk_origins"]),
                      creation_fraction_vs_lambda_1=divide(pm["created_vs_lambda_1"], pm["valid_paths_vs_lambda_1"]),
                      prevention_fraction_vs_lambda_1=divide(pm["prevented_vs_lambda_1"], pm["valid_paths_vs_lambda_1"]),
                      paired_median_lead_change_s=median([x for a in paired_leads for x in a]))
        if "valid_vs_zero" in pm:
            result.update(creation_fraction_vs_zero=divide(pm["created_vs_zero"], pm["valid_vs_zero"]),
                          prevention_fraction_vs_zero=divide(pm["prevented_vs_zero"], pm["valid_vs_zero"]),
                          creation_conditional_vs_zero=divide(pm["created_vs_zero"], pm["no_event_zero"]),
                          prevention_conditional_vs_zero=divide(pm["prevented_vs_zero"], pm["event_zero"]),
                          mean_risk_change_vs_zero=divide(pm["risk_change_sum_vs_zero"], pm["valid_origins_vs_zero"]))
            assert abs(result["mean_risk_change_vs_zero"] - result["creation_fraction_vs_zero"] + result["prevention_fraction_vs_zero"]) < 1e-12
    return result


def bootstrap(stats, baseline, paired_leads, participants, n):
    clusters = sorted(set(participants))
    if len(clusters) < 2 or n < 1:
        return []
    fields = ("covered", "reference_events", "alarms", "unmatched", "origins", "brier_sum", "scored_origins")
    def cluster_array(rows):
        return np.asarray([[sum(row[key] for row, participant in zip(rows, participants) if participant == cluster)
                            for key in fields] for cluster in clusters], float)
    a, b = cluster_array(stats), cluster_array(baseline)
    rng = np.random.default_rng(2026)
    selected = rng.integers(len(clusters), size=(n, len(clusters)))
    x, y = a[selected].sum(1), b[selected].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = dict(coverage_difference_pp=100 * (x[:, 0] / x[:, 1] - y[:, 0] / y[:, 1]),
                     alarms_difference=x[:, 2] - y[:, 2], unmatched_difference=x[:, 3] - y[:, 3],
                     alarm_rate_difference_per_minute=60 * (x[:, 2] / (x[:, 4] * DT) - y[:, 2] / (y[:, 4] * DT)),
                     unmatched_rate_difference_per_minute=60 * (x[:, 3] / (x[:, 4] * DT) - y[:, 3] / (y[:, 4] * DT)),
                     brier_difference=x[:, 5] / x[:, 6] - y[:, 5] / y[:, 6])
    lead_by_cluster = [np.array([lead for leads, participant in zip(paired_leads, participants) if participant == cluster for lead in leads])
                       for cluster in clusters]
    sampled_leads = []
    for draw in selected:
        sample = np.concatenate([lead_by_cluster[k] for k in draw])
        sampled_leads.append(float(np.median(sample)) if len(sample) else np.nan)
    delta["paired_median_lead_difference_s"] = np.array(sampled_leads)
    total_a, total_b = a.sum(0), b.sum(0)
    point = dict(coverage_difference_pp=100 * (total_a[0] / total_a[1] - total_b[0] / total_b[1]),
                 alarms_difference=total_a[2] - total_b[2], unmatched_difference=total_a[3] - total_b[3],
                 alarm_rate_difference_per_minute=60 * (total_a[2] - total_b[2]) / (total_a[4] * DT),
                 unmatched_rate_difference_per_minute=60 * (total_a[3] - total_b[3]) / (total_a[4] * DT),
                 brier_difference=total_a[5] / total_a[6] - total_b[5] / total_b[6],
                 paired_median_lead_difference_s=median([x for leads in paired_leads for x in leads]))
    result = []
    for metric, values in delta.items():
        good = values[np.isfinite(values)]
        lower, upper = map(float, np.quantile(good, [.025, .975])) if len(good) else (None, None)
        result.append(dict(metric=metric, estimate=float(point[metric]) if point[metric] is not None else None,
                           lower_95=lower, upper_95=upper, clusters=len(clusters), bootstrap_samples=n,
                           finite_bootstrap_samples=len(good), bootstrap_seed=2026,
                           difference_direction="lambda minus lambda=1", inference_scope="fixed checkpoints, sampled risks and thresholds"))
    return result


def analyze(archive, out, bootstrap_samples=5000):
    names = sorted(p.name for p in (out / "records").iterdir() if (p / "first_onsets_and_risks.npz").is_file())
    if not names:
        raise ValueError("No completed diffusion records")
    expected_names = [r["tag"].replace(" ", "_") for r in read_json(archive / "source_snapshot" / "input_manifest.json")]
    if not set(names) <= set(expected_names):
        raise ValueError("Unexpected record in results")
    order = {name: i for i, name in enumerate(expected_names)}
    names.sort(key=order.__getitem__)
    stats, leads, pair, paired_leads = (defaultdict(list) for _ in range(4))
    by_record, pairs, origins, all_events, all_alarms, audits = [], [], [], [], [], []
    participants = [name.split("_")[1] for name in names]
    expected_hashes = read_json(archive / "source_hashes.json")
    backends = set()
    multipliers_reference = None
    for name in names:
        source = archive / "source_snapshot" / "records" / name
        result_path = out / "records" / name / "first_onsets_and_risks.npz"
        completion = read_json(result_path.with_name("COMPLETE.json"))
        provenance = completion["provenance"]
        if completion["results_sha256"] != sha(result_path):
            raise ValueError(f"Saved replay differs from completion manifest: {name}")
        checkpoint_path = source / "model.pt"
        if not (provenance["checkpoint_sha256"] == sha(checkpoint_path) == expected_hashes[f"records/{name}/model.pt"]):
            raise ValueError(f"Checkpoint differs from original archive: {name}")
        if (provenance["seed"], provenance["batch_size"], provenance["draws"]) != (2026, 32, 128):
            raise ValueError(f"Unexpected replay configuration: {name}")
        for flag in ("checkpoint_unchanged", "all_inputs_unchanged", "archived_inputs_exact", "paired_random_states_exact",
                     "shared_coefficients_exact", "one_second_matches_legacy", "zero_diffusion_binary"):
            if completion[flag] is not True:
                raise ValueError(f"Failed {flag}: {name}")
        backends.add(provenance["backend"])
        with np.load(result_path, allow_pickle=False) as saved:
            if json.loads(saved["provenance"].item()) != provenance:
                raise ValueError(f"NPZ and manifest provenance differ: {name}")
            times = saved["origin_time"].copy()
            ages = saved["peak_age"].copy()
            multipliers = saved["multipliers"].tolist()
            horizons = saved["horizons"].tolist()
            first = saved["first_onsets"].copy()
            risks = saved["risks"].copy()
        if horizons != list(HORIZONS) or len(multipliers) != len(set(multipliers)) or 0. not in multipliers or 1. not in multipliers:
            raise ValueError(f"Unexpected multipliers or horizons for {name}")
        if multipliers_reference is None:
            multipliers_reference = multipliers
        if multipliers_reference != multipliers or first.shape != (len(multipliers), len(times), 128):
            raise ValueError(f"Unexpected path shape or multiplier order for {name}")
        if not np.all(np.diff(times) > 0) or np.isneginf(first).any():
            raise ValueError(f"Invalid times or event offsets for {name}")
        finite_first = first[np.isfinite(first)]
        assert np.all((finite_first > EPS) & (finite_first <= 5 + EPS))
        rebuilt = np.stack([(first <= h + EPS).mean(2) for h in HORIZONS], axis=2)
        rebuilt[np.isnan(first).any(2)] = np.nan
        np.testing.assert_array_equal(rebuilt, risks)
        assert np.all(np.diff(risks, axis=2)[np.isfinite(np.diff(risks, axis=2))] >= -1e-12)
        zero_index, base_index = multipliers.index(0.), multipliers.index(1.)
        np.testing.assert_array_equal(first[zero_index], np.repeat(first[zero_index, :, :1], 128, axis=1))
        for row in risks:
            np.testing.assert_array_equal(np.isnan(row), np.isnan(risks[base_index]))
        assert np.all(np.isin(risks[zero_index][np.isfinite(risks[zero_index])], (0., 1.)))
        with np.load(source / "network_inputs.npz", allow_pickle=False) as source_inputs:
            np.testing.assert_array_equal(times, source_inputs["origin_time"])
        references = np.array([(float(r["onset"]), float(r["offset"])) for r in csv_rows(source / "reference_events.csv")]).reshape(-1, 2)
        active = ((times[:, None] >= references[:, 0] - EPS) & (times[:, None] <= references[:, 1] + EPS)).any(1)
        assert not active.any(), f"Normal-only origin screen changed for {name}"
        boundary = float(read_json(source / "metrics.json")["split"]["test_boundary"])
        raw_path = archive / "reference_snapshot" / "data" / "records" / f"{name}.npz"
        with np.load(raw_path, allow_pickle=False) as raw:
            raw_end = float(raw["t"][-1])
        for j, horizon in enumerate(HORIZONS):
            evaluations = [evaluate(times, risks[i, :, j], references, boundary, raw_end, horizon) for i in range(len(multipliers))]
            base = evaluations[base_index]
            for i, multiplier in enumerate(multipliers):
                e = evaluations[i]
                np.testing.assert_array_equal(e["valid"], base["valid"])
                pm, ld = path_pair(first[i], first[base_index], risks[i, :, j], risks[base_index, :, j], e, base, horizon)
                pm.update(zero_pair(first[i], first[zero_index], risks[i, :, j], risks[zero_index, :, j], horizon))
                key = (multiplier, horizon)
                stats[key].append(e["stats"])
                leads[key].append(e["leads"])
                pair[key].append(pm)
                paired_leads[key].append(ld)
                prefix = dict(record=name, participant=name.split("_")[1], lambda_=multiplier, horizon_s=horizon)
                by_record.append(dict(prefix, **pooled([e["stats"]], [e["leads"]], [pm], [ld])))
                pairs.append(dict(prefix, **pm))
                all_events.extend(dict(prefix, **r) for r in e["events"])
                all_alarms.extend(dict(prefix, **r) for r in e["alarms"])
                origins.extend(dict(prefix, origin_time=float(t), peak_age=float(age), risk=float(p) if np.isfinite(p) else None,
                                    label=int(y), complete_followup=int(c), alarm=int(f),
                                    risk_lambda_1=float(b) if np.isfinite(b) else None)
                               for t, age, p, y, c, f, b in zip(times, ages, risks[i, :, j], e["labels"], e["complete"], e["flags"], risks[base_index, :, j]))
        audits.append(dict(record=name, onset_archive_sha256=sha(result_path), exact_archived_origin_times=True,
                           normal_only=True, risk_from_first_onsets_exact=True, gain_loss_identity_exact=True))
        print(f"Scored {name}: {len(times)} origins", flush=True)
    summary, intervals = [], []
    for horizon in HORIZONS:
        for multiplier in multipliers_reference:
            key = multiplier, horizon
            row = dict(lambda_=multiplier, relative_diffusion_covariance=multiplier ** 2, horizon_s=horizon,
                       participants=len(set(participants)), **pooled(stats[key], leads[key], pair[key], paired_leads[key]))
            row["lambda"] = row.pop("lambda_")
            summary.append(row)
            if horizon == 2. and multiplier != 1.:
                intervals.extend(dict(lambda_=multiplier, horizon_s=horizon, **r) for r in bootstrap(
                    stats[key], stats[(1., horizon)], paired_leads[key], participants, bootstrap_samples))
    primary = [r for r in summary if r["horizon_s"] == 2.]
    if len(backends) != 1:
        raise ValueError("Mixed inference backends")
    write_csv(out / "summary_2s.csv", primary)
    write_csv(out / "summary_all_horizons.csv", summary)
    write_csv(out / "metrics_by_record.csv", by_record)
    write_csv(out / "paired_counts_by_record.csv", pairs)
    write_csv(out / "origins.csv", origins)
    write_csv(out / "events.csv", all_events)
    write_csv(out / "alarms.csv", all_alarms)
    write_csv(out / "paired_participant_bootstrap_2s.csv", intervals)
    base = next(r for r in primary if r["lambda"] == 1.)
    zero = next(r for r in primary if r["lambda"] == 0.)
    expected = dict(origins=8264, reference_events=91, scored_origins=8171, positive_origins=3315,
                    covered=84, alarms=160, unmatched=49, median_lead_s=.680, brier=.2367541535279112)
    full = set(names) == set(expected_names)
    match = all(base[k] == expected[k] for k in ("origins", "reference_events", "scored_origins", "positive_origins"))
    if full and not match:
        raise ValueError("Full-cohort denominators differ from original manuscript")
    audit = dict(full_cohort=full, records=len(names), participants=len(set(participants)),
                 inference_backend=next(iter(backends)),
                 counts_match_manuscript=match, archive=str(archive), seed=2026, batch_size=32, draws=128,
                 simulation_s=5., history_s=1.13, update_s=DT, alarm_threshold=THRESHOLD, confirmation_count=CONFIRM,
                 thresholds_retuned=False, weights_retrained=False,
                 exact_saved_primary_metrics_not_claimed=True,
                 note="Compare all multipliers with lambda=1 from THIS replay. CPU/runtime/random stream differences may change archived endpoints.",
                 archived_primary=expected, actual_lambda_1={k: base[k] for k in expected},
                 archived_zero_noise=dict(covered=83, alarms=302, median_lead_s=1.295, brier=.2881),
                 actual_zero_noise={k: zero[k] for k in ("covered", "alarms", "median_lead_s", "brier")},
                 record_audits=audits,
                 mechanism_denominator="All normal prediction origins and paired paths, including incomplete reference-follow-up tails; Brier separately uses complete follow-up.",
                 bootstrap="5000 (or CLI selected) paired participant resamples; risks/checkpoints/thresholds held fixed; lambda minus lambda=1; lead differences conditional on events covered by both.")
    save_json(out / "baseline_audit.json", audit)
    for row in primary:
        print(f"lambda={row['lambda']:.2f} covered={row['covered']}/{row['reference_events']} alarms={row['alarms']} unmatched={row['unmatched']} median_lead={row['median_lead_s']} Brier={row['brier']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("Bootstrap count must not be negative")
    analyze(args.archive.resolve(), args.out.resolve(), args.bootstrap)


if __name__ == "__main__":
    main()
