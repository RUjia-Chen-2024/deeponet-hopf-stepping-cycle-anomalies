"""Evaluate coupled step and nested ensemble-size runs on the archived test origins."""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path

import numpy as np


CONFIGS = (
    ("step_001_m64", .01, 64, "first_01"),
    ("step_001_m128", .01, 128, "first_01"),
    ("step_001_m256", .01, 256, "first_01"),
    ("step_001_m512", .01, 512, "first_01"),
    ("step_0005_m128", .005, 128, "first_005"),
    ("step_00025_m128", .0025, 128, "first_0025"),
)
BASE = "step_001_m128"
FINE = "step_00025_m128"
LARGE = "step_001_m512"
COMPARISONS = (
    ("step", BASE, FINE),
    ("step", "step_0005_m128", FINE),
    ("step", FINE, FINE),
    ("mc", "step_001_m64", LARGE),
    ("mc", BASE, LARGE),
    ("mc", "step_001_m256", LARGE),
    ("mc", LARGE, LARGE),
)
EXPECTED_CONFIGS = {name: (step, n) for name, step, n, _ in CONFIGS}
EXPECTED_DENOMINATORS = {
    1.: (8264, 91, 8234, 1775),
    2.: (8264, 91, 8171, 3315),
    3.: (8264, 91, 8084, 4275),
    5.: (8264, 91, 7876, 5172),
}


def load_scoring_helpers(diffusion):
    spec = importlib.util.spec_from_file_location("prior_diffusion_scoring", diffusion / "analyze_results.py")
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    return helpers


def risk(first, horizon, epsilon):
    flags = (first > epsilon) & (first <= horizon + epsilon)
    result = flags.mean(axis=1)
    result[np.isnan(first).any(axis=1)] = np.nan
    return result


def validate_first(first, n, draws, epsilon):
    if first.shape != (n, draws) or np.isneginf(first).any():
        raise ValueError(f"Expected {n} origins and {draws} paths, got {first.shape}")
    observed = first[np.isfinite(first)]
    if np.any((observed <= epsilon) | (observed > 5 + epsilon)):
        raise ValueError("Invalid first-new-onset time")
    partially_unknown = np.isnan(first).any(axis=1) != np.isnan(first).all(axis=1)
    if partially_unknown.any():
        raise ValueError("Mixed known and unknown paths at one origin")


def meta(config, horizon):
    step, size = EXPECTED_CONFIGS[config]
    return dict(config=config, step_s=step, paths=size, horizon_s=horizon)


def pair_diagnostics(candidate, reference, p, q, threshold):
    eligible = np.isfinite(p) & np.isfinite(q)
    if not np.array_equal(np.isfinite(p), np.isfinite(q)):
        raise ValueError("Numerical settings changed eligible origin masks")
    diff = p[eligible] - q[eligible]
    crossed_up = eligible & (p > threshold) & (q <= threshold)
    crossed_down = eligible & (p <= threshold) & (q > threshold)
    alarms_changed = eligible & (candidate["flags"] != reference["flags"])
    hits = {r["reference_onset"]: r["lead_s"] for r in candidate["events"] if r["covered"]}
    refs = {r["reference_onset"]: r["lead_s"] for r in reference["events"] if r["covered"]}
    return dict(
        diff=diff, threshold_up=int(crossed_up.sum()), threshold_down=int(crossed_down.sum()),
        alarm_disagreement=int(alarms_changed.sum()),
        alarm_added=int((alarms_changed & candidate["flags"]).sum()),
        alarm_removed=int((alarms_changed & reference["flags"]).sum()),
        common_event_leads=[hits[k] - refs[k] for k in sorted(hits.keys() & refs.keys())],
        config_only=len(hits.keys() - refs.keys()), reference_only=len(refs.keys() - hits.keys()),
        neither=len(candidate["events"]) - len(hits.keys() | refs.keys()),
    )


def pooled_pair(entries, helpers):
    d = np.concatenate([e["diff"] for e in entries])
    a = abs(d)
    leads = [lead for e in entries for lead in e["common_event_leads"]]
    count = {k: sum(e[k] for e in entries) for k in (
        "threshold_up", "threshold_down", "alarm_disagreement", "alarm_added", "alarm_removed",
        "config_only", "reference_only", "neither")}
    return dict(
        paired_origins=len(d), risk_mean_signed_difference=helpers.mean(d), risk_mae=helpers.mean(a),
        risk_rmse=float(np.sqrt(np.mean(d * d))) if len(d) else None,
        risk_abs_difference_p95=float(np.quantile(a, .95)) if len(d) else None,
        threshold_disagreement_fraction=helpers.divide(count["threshold_up"] + count["threshold_down"], len(d)),
        alarm_disagreement_fraction=helpers.divide(count["alarm_disagreement"], len(d)),
        paired_both_covered=len(leads), paired_median_lead_difference_s=helpers.median(leads),
        **count,
    )


def group_rows(data, helpers):
    out = []
    for label, parts in data.items():
        four = np.concatenate([r["group_risk"] for r in parts])
        assert four.shape[1] == 4
        ensemble_risk = four.mean(axis=1)
        valid = np.isfinite(ensemble_risk)
        near = valid & (abs(ensemble_risk - helpers.THRESHOLD) <= .05 + helpers.EPS)
        for region, mask in (("all", valid), ("within_0.05_of_threshold", near)):
            groups = four[mask]
            standard_deviation = np.std(groups, axis=1, ddof=1)
            span = np.ptp(groups, axis=1)
            above = groups > helpers.THRESHOLD
            disagree = np.any(above, axis=1) & ~np.all(above, axis=1)
            row = dict(record=label[0], horizon_s=label[1], region=region, origins=len(groups),
                       groups=4, paths_per_group=128, threshold=helpers.THRESHOLD,
                       mean_pointwise_sample_sd=helpers.mean(standard_deviation),
                       median_pointwise_sample_sd=helpers.median(standard_deviation),
                       p95_pointwise_sample_sd=float(np.quantile(standard_deviation, .95)) if len(groups) else None,
                       mean_max_minus_min=helpers.mean(span),
                       p95_max_minus_min=float(np.quantile(span, .95)) if len(groups) else None,
                       threshold_disagreement_origins=int(disagree.sum()),
                       threshold_disagreement_fraction=helpers.divide(disagree.sum(), len(groups)))
            for i in range(4):
                row[f"mean_group_{i+1}_risk"] = helpers.mean(groups[:, i])
                if region == "all":
                    row[f"group_{i+1}_alarms"] = int(sum(x["group_alarm_counts"][i] for x in parts))
            out.append(row)
    return out


def cluster_mae(entries, participants, n, helpers):
    clusters = sorted(set(participants))
    if len(clusters) < 2 or n < 1:
        return []
    summed = np.array([
        (sum(float(np.abs(e["diff"]).sum()) for e, p in zip(entries, participants) if p == cluster),
         sum(len(e["diff"]) for e, p in zip(entries, participants) if p == cluster))
        for cluster in clusters],
        dtype=float,
    )
    resample = np.random.default_rng(2026).integers(len(clusters), size=(n, len(clusters)))
    totals = summed[resample].sum(axis=1)
    good = totals[:, 1] > 0
    values = totals[good, 0] / totals[good, 1]
    interval = np.quantile(values, [.025, .975]).tolist() if len(values) else [None, None]
    return [dict(metric="risk_mae", estimate=helpers.divide(*summed.sum(axis=0)),
                 lower_95=interval[0], upper_95=interval[1], clusters=len(clusters), bootstrap_samples=n,
                 finite_bootstrap_samples=len(values), bootstrap_seed=2026,
                 inference_scope="fixed checkpoints, sampled paths and alarm thresholds")]


def analyze(archive, diffusion, out, bootstrap_count, selected_names):
    tools = load_scoring_helpers(diffusion)
    manifest = tools.read_json(archive / "source_snapshot" / "input_manifest.json")
    expected_names = [r["tag"].replace(" ", "_") for r in manifest]
    if selected_names and (len(set(selected_names)) != len(selected_names) or not set(selected_names) <= set(expected_names)):
        raise ValueError("Unknown or duplicate record in --records")
    names = [name for name in expected_names if not selected_names or name in selected_names]
    full = names == expected_names
    participants = [name.split("_")[1] for name in names]
    source_hashes = tools.read_json(archive / "source_hashes.json")
    scores, pairs, path_pairs, force_stats, groups = (defaultdict(list) for _ in range(5))
    origin_rows, event_rows, alarm_rows, by_record, path_rows, group_origin_rows, audits = ([] for _ in range(7))
    for name in names:
        source = archive / "source_snapshot" / "records" / name
        result = out / "records" / name / "results.npz"
        complete = tools.read_json(result.with_name("COMPLETE.json"))
        provenance = complete["provenance"]
        if (tools.sha(result) != complete["result_sha256"] or
                provenance["checkpoint_sha256"] != tools.sha(source / "model.pt") or
                provenance["checkpoint_sha256"] != source_hashes[f"records/{name}/model.pt"]):
            raise ValueError(f"Replay or checkpoint hash mismatch for {name}")
        if (provenance["seed"], provenance["batch_size"], provenance["backend"]) != (2026, 32, "cpu"):
            raise ValueError(f"Unexpected random-stream provenance for {name}")
        if (complete["baseline_offsets_exact"] is not True or complete["peak_grid_s"] != .01 or
                complete["original_solver_batches_exact"] < 1 or
                not 0 <= complete["max_bridge_residual"] <= 1e-6):
            raise ValueError(f"Failed numerical replay checks for {name}")
        with np.load(result, allow_pickle=False) as saved:
            times = saved["origin_time"].copy()
            arrays = {key: saved[key].copy() for key in ("first_01", "first_005", "first_0025")}
            raw_end, boundary, dt = (float(saved[key]) for key in ("raw_end", "test_boundary", "dt"))
            if json.loads(saved["provenance"].item()) != provenance:
                raise ValueError(f"NPZ and COMPLETE provenance differ for {name}")
        if len(times) != complete["origins"] or not np.all(np.diff(times) > 0) or abs(dt - tools.DT) > tools.EPS:
            raise ValueError(f"Invalid prediction origin grid for {name}")
        for key, draws in (("first_01", 512), ("first_005", 128), ("first_0025", 128)):
            validate_first(arrays[key], len(times), draws, tools.EPS)
        with np.load(source / "network_inputs.npz", allow_pickle=False) as frozen:
            np.testing.assert_array_equal(times, frozen["origin_time"])
        prior_path = diffusion / "records" / name / "first_onsets_and_risks.npz"
        prior_complete = tools.read_json(prior_path.with_name("COMPLETE.json"))
        if (tools.sha(prior_path) != prior_complete["results_sha256"] or
                prior_complete["provenance"]["checkpoint_sha256"] != provenance["checkpoint_sha256"] or
                prior_complete["provenance"]["backend"] != "cpu"):
            raise ValueError(f"Previous diffusion replay provenance mismatch for {name}")
        with np.load(prior_path, allow_pickle=False) as previous:
            index = previous["multipliers"].tolist().index(1.)
            np.testing.assert_array_equal(times, previous["origin_time"])
            np.testing.assert_array_equal(arrays["first_01"][:, :128], previous["first_onsets"][index])
            baseline_risks = previous["risks"][index].copy()
        ref = np.array([(float(r["onset"]), float(r["offset"]))
                        for r in tools.csv_rows(source / "reference_events.csv")]).reshape(-1, 2)
        raw_path = archive / "reference_snapshot" / "data" / "records" / f"{name}.npz"
        with np.load(raw_path, allow_pickle=False) as raw:
            if raw_end != float(raw["t"][-1]):
                raise ValueError(f"Raw record cutoff changed for {name}")
        expected_boundary = tools.read_json(source / "metrics.json")["split"]["test_boundary"]
        if abs(boundary - expected_boundary) > tools.EPS or np.any(times < boundary - tools.EPS):
            raise ValueError(f"Wrong test boundary for {name}")
        if np.any((times[:, None] >= ref[:, 0] - tools.EPS) & (times[:, None] <= ref[:, 1] + tools.EPS)):
            raise ValueError(f"An active reference event entered the normal origin set for {name}")
        for force in complete["force_errors"]:
            if force["reference_step_s"] != .0025 or force["force_values"] != len(times) * 128 * 500 * 2:
                raise ValueError(f"Wrong force grid or paired sample size for {name}")
            force_stats[force["step_s"]].append(force)
        for h_index, horizon in enumerate(tools.HORIZONS):
            probabilities = {config: risk(arrays[key][:, :n], horizon, tools.EPS)
                             for config, _, n, key in CONFIGS}
            np.testing.assert_array_equal(probabilities[BASE], baseline_risks[:, h_index])
            evaluated = {config: tools.evaluate(times, p, ref, boundary, raw_end, horizon)
                         for config, p in probabilities.items()}
            for config, e in evaluated.items():
                np.testing.assert_array_equal(e["valid"], evaluated[BASE]["valid"])
                scores[config, horizon].append(e)
                prefix = dict(record=name, participant=name.split("_")[1], **meta(config, horizon))
                by_record.append(dict(prefix, **tools.pooled([e["stats"]], [e["leads"]], [], [])))
                event_rows.extend(dict(prefix, **row) for row in e["events"])
                alarm_rows.extend(dict(prefix, **row) for row in e["alarms"])
                origin_rows.extend(dict(prefix, origin_time=float(t), risk=float(p) if np.isfinite(p) else None,
                                        label=int(y), complete_followup=int(c), alarm=int(a))
                                   for t, p, y, c, a in zip(times, probabilities[config], e["labels"], e["complete"], e["flags"]))
            for experiment, config, reference in COMPARISONS:
                pair_key = experiment, config, reference, horizon
                pairs[pair_key].append(pair_diagnostics(evaluated[config], evaluated[reference],
                                                        probabilities[config], probabilities[reference], tools.THRESHOLD))
            first_fine = arrays["first_0025"]
            for step, key in ((.01, "first_01"), (.005, "first_005"), (.0025, "first_0025")):
                first = arrays[key][:, :128]
                valid = ~np.isnan(first) & ~np.isnan(first_fine)
                event, fine_event = first <= horizon + tools.EPS, first_fine <= horizon + tools.EPS
                gained = int((valid & event & ~fine_event).sum())
                lost = int((valid & ~event & fine_event).sum())
                n_paths = int(valid.sum())
                values = dict(record=name, step_s=step, reference_step_s=.0025, horizon_s=horizon,
                              paired_path_events=n_paths, changed_path_events=gained + lost,
                              path_events_added=gained, path_events_removed=lost,
                              path_event_disagreement_fraction=tools.divide(gained + lost, n_paths))
                path_pairs[step, horizon].append(values)
                path_rows.append(values)
            four = np.column_stack([risk(batch, horizon, tools.EPS)
                                    for batch in np.split(arrays["first_01"], 4, axis=1)])
            np.testing.assert_array_equal(four.mean(axis=1), probabilities[LARGE])
            grouped = dict(group_risk=four, group_alarm_counts=[int(tools.warning_flags(times, p).sum()) for p in four.T])
            groups[name, horizon].append(grouped)
            groups["pooled", horizon].append(grouped)
            if horizon == 2.:
                group_origin_rows.extend(dict(record=name, origin_time=float(t), **{f"group_{i+1}_risk": float(p) if np.isfinite(p) else None
                                         for i, p in enumerate(row)}, risk_512=float(np.mean(row)) if np.isfinite(row).all() else None,
                                         pointwise_sample_sd=float(np.std(row, ddof=1)) if np.isfinite(row).all() else None)
                                         for t, row in zip(times, four))
        audits.append(dict(record=name, checkpoint_sha256=provenance["checkpoint_sha256"],
                           result_sha256=complete["result_sha256"], prior_diffusion_result_sha256=tools.sha(prior_path),
                           archived_origins_exact=True, prior_lambda_1_path_offsets_exact=True,
                           original_solver_batches_exact=complete["original_solver_batches_exact"],
                           max_bridge_residual=complete["max_bridge_residual"], wall_s=complete["wall_s"],
                           timing_s=complete["timing_s"]))
        print(f"Scored {name}: {len(times)} origins", flush=True)

    summary, comparisons, intervals, pathways = [], [], [], []
    for horizon in tools.HORIZONS:
        for config, _, _, _ in CONFIGS:
            e = scores[config, horizon]
            row = dict(**meta(config, horizon), participants=len(set(participants)),
                       **tools.pooled([r["stats"] for r in e], [r["leads"] for r in e], [], []))
            if full and tuple(row[k] for k in ("origins", "reference_events", "scored_origins", "positive_origins")) != EXPECTED_DENOMINATORS[horizon]:
                raise ValueError(f"Archive denominator changed for {config} at {horizon} s: "
                                 f"{[(k, row[k]) for k in ('origins', 'reference_events', 'scored_origins', 'positive_origins')]}")
            summary.append(row)
        for experiment, config, reference in COMPARISONS:
            entries = pairs[experiment, config, reference, horizon]
            prefix = dict(experiment=experiment, reference_config=reference, **meta(config, horizon))
            comparisons.append(dict(prefix, **pooled_pair(entries, tools)))
            if horizon == 2. and config != reference:
                cs = [x["stats"] for x in scores[config, horizon]]
                rs = [x["stats"] for x in scores[reference, horizon]]
                common = [x["common_event_leads"] for x in entries]
                paired = tools.bootstrap(cs, rs, common, participants, bootstrap_count)
                paired.extend(cluster_mae(entries, participants, bootstrap_count, tools))
                for item in paired:
                    intervals.append(dict(prefix | item, difference_direction="config minus reference; risk_mae is unsigned"))
        for step in (.01, .005, .0025):
            items = path_pairs[step, horizon]
            if len(force_stats[step]) != len(names):
                raise ValueError(f"Missing paired force errors for step {step}")
            metrics = {key: sum(item[key] for item in items) for key in
                       ("paired_path_events", "changed_path_events", "path_events_added", "path_events_removed")}
            count = sum(item["force_values"] for item in force_stats[step])
            abs_sum = sum(item["abs_error_sum"] for item in force_stats[step])
            squared_sum = sum(item["squared_error_sum"] for item in force_stats[step])
            pathways.append(dict(step_s=step, reference_step_s=.0025, horizon_s=horizon,
                                 peak_grid_s=.01, force_comparison_s=5., force_values=count,
                                 force_mae=abs_sum / count, force_rmse=float(np.sqrt(squared_sum / count)),
                                 path_event_disagreement_fraction=tools.divide(metrics["changed_path_events"], metrics["paired_path_events"]),
                                 **metrics))

    primary = [r for r in summary if r["horizon_s"] == 2.]
    prior_summary = [r for r in tools.csv_rows(diffusion / "summary_all_horizons.csv") if float(r["lambda"]) == 1.]
    fields = ("origins", "reference_events", "covered", "alarms", "matched", "unmatched", "tail_censored",
              "median_lead_s", "brier", "scored_origins", "positive_origins")
    audit_rows = []
    for horizon in tools.HORIZONS:
        base = next(r for r in summary if r["config"] == BASE and r["horizon_s"] == horizon)
        previous = next(r for r in prior_summary if float(r["horizon_s"]) == horizon)
        expected = {key: float(previous[key]) for key in fields}
        actual = {key: base[key] for key in fields}
        equal = all(np.isclose(expected[k], actual[k], rtol=0, atol=1e-12) for k in fields)
        if full and not equal:
            raise ValueError(f"Replayed 0.01 s / 128-path metrics differ from the prior CPU baseline at {horizon} s")
        audit_rows.append(dict(horizon_s=horizon, prior_diffusion_cpu_lambda_1=expected,
                               actual_001_m128=actual, identical_to_prior_full_cohort=equal))
    tools.save_json(out / "baseline_audit.json", dict(
        full_cohort=full, records=len(names), participants=len(set(participants)), backend="cpu",
        seed=2026, batch_size=32, diffusion_multiplier=1., horizon_s=2., simulation_s=5.,
        original_peak_grid_s=.01, original_coefficient_grid_s=.05, alarm_threshold=tools.THRESHOLD,
        confirmation_count=tools.CONFIRM, model_weights_retrained=False, thresholds_retuned=False,
        reference_config=BASE, previous_diffusion_archive=str(diffusion),
        all_record_baseline_path_offsets_exact=True, all_archived_origin_times_exact=True,
        original_solver_batches_exact=sum(row["original_solver_batches_exact"] for row in audits),
        max_bridge_residual=max(row["max_bridge_residual"] for row in audits),
        metrics_by_horizon=audit_rows, record_audits=audits,
        comparison_definitions={"step": "shared Brownian motion, reference at 0.0025 s",
                                "mc": "nested paths, reference is the same 512 paths",
                                "group_sd": "sample SD (ddof=1) across four disjoint groups of 128 at each origin",
                                "near_threshold": "0.75 <= risk_512 <= 0.85",
                                "probability_disagreement": "all comparable prediction origins",
                                "brier": "common complete-follow-up origins",
                                "bootstrap": "paired 7-participant percentile intervals conditional on saved simulated paths"}))
    timing_keys = sorted({key for row in audits for key in row["timing_s"]})
    timing = dict(
        per_record={row["record"]: dict(wall_s=row["wall_s"], **row["timing_s"]) for row in audits},
        sum_record_wall_s=float(sum(row["wall_s"] for row in audits)),
        sum_module_s={key: float(sum(row["timing_s"].get(key, 0.) for row in audits)) for key in timing_keys},
        notes="Per-module sums are across workers, not elapsed time. Timings describe grouped calculations and do not estimate an isolated runtime at 64, 128, 256 or 512 paths.")
    for key, file in (("pilot_run", "pilot_wall.json"), ("full_replay", "full_replay_wall.json")):
        if (out / file).is_file():
            timing[key] = tools.read_json(out / file)
    tools.save_json(out / "timing.json", timing)
    for file, rows in (
        ("summary_2s.csv", primary),
        ("summary_all_horizons.csv", summary),
        ("comparisons_2s.csv", [r for r in comparisons if r["horizon_s"] == 2.]),
        ("comparisons_all_horizons.csv", comparisons),
        ("step_path_disagreement.csv", pathways),
        ("step_path_disagreement_by_record.csv", path_rows),
        ("mc_group_variation.csv", group_rows(groups, tools)),
        ("mc_group_risk_origins_2s.csv", group_origin_rows),
        ("paired_participant_bootstrap_2s.csv", intervals),
        ("metrics_by_record.csv", by_record),
        ("origins.csv", origin_rows),
        ("events.csv", event_rows),
        ("alarms.csv", alarm_rows),
    ):
        tools.write_csv(out / file, rows)
    for row in primary:
        print(f"{row['config']}: coverage={row['covered']}/{row['reference_events']} alarms={row['alarms']} "
              f"unmatched={row['unmatched']} Brier={row['brier']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--diffusion", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--records", nargs="+")
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("Bootstrap count must not be negative")
    analyze(args.archive.resolve(), args.diffusion.resolve(), args.out.resolve(), args.bootstrap, args.records)


if __name__ == "__main__":
    main()
