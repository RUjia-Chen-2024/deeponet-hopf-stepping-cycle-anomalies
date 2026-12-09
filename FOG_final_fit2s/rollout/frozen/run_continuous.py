"""Continuous chronological inputs and retrospective 2-s warning evaluation."""
import numpy as np

DT=.05
EPS=1e-9
HORIZON=2.0


def test_inputs(raw, args, mean, scale):
    from history_window import history_specification, network_histories

    count = len(raw) // args.stride
    blocks = raw[: count * args.stride].reshape(count, args.stride, 3)
    block_times = blocks[:, -1, 0]
    if not np.isfinite(raw).all() or not np.allclose(np.diff(block_times), DT, rtol=0, atol=1e-5):
        raise ValueError("Expected the original regularly sampled force record")
    split = int(args.train_fraction * count)
    ids = np.arange(split, count, dtype=int)
    spec = history_specification(raw[:, 0], args.stride, args.history, args.history_cycles, args.cycle)
    if not len(ids) or spec["input_blocks"] != args.history:
        raise ValueError("Unexpected test split or checkpoint history shape")
    normalized_blocks = ((blocks.mean(1)[:, 1:] - mean) / scale).astype(np.float32)
    histories = network_histories(normalized_blocks, raw, ids, args.stride, mean, scale, spec)
    return ids, block_times[ids], histories


def policy_rows(name, policy, times, risk, flags, use, active, labels, complete, events, boundary, dt):
    from normal_warning_protocol import assess_warnings

    # Preserve the paper's event-matching criterion for all controllers.
    normal = use & ~active
    _, normal_alarms, references = assess_warnings(times[normal], flags[normal], events, boundary)
    normal_alarm_times = np.array([alarm["warning_time"] for alarm in normal_alarms])
    onsets = np.array([start for start, _ in events])
    alarms = []
    for index in np.flatnonzero(use & flags):
        time = times[index]
        later = onsets[onsets > time + EPS]
        lead = float(later[0] - time) if len(later) else None
        matched = not active[index] and lead is not None and lead <= HORIZON + EPS
        match = "matched" if matched else "unmatched" if complete[index] else "tail_censored"
        alarms.append(dict(record=name, policy=policy, warning_time=float(time),
                           reference_active=int(active[index]), complete_2s=int(complete[index]),
                           next_onset=float(later[0]) if len(later) else None, lead_s=lead, match=match))
    event_rows = []
    for ref in references:
        onset = ref["reference_onset"]
        previous = ref["previous_reference_end"]
        previous = -np.inf if previous is None else previous
        leads = onset - normal_alarm_times
        hits = normal_alarm_times[(normal_alarm_times > previous + EPS) & (leads > EPS) & (leads <= HORIZON + EPS)]
        first = float(hits.min()) if len(hits) else None
        event_rows.append(dict(record=name, policy=policy, reference_onset=onset,
                               reference_end=ref["reference_end"], eligible_origins=ref["eligible_origins"],
                               covered=int(first is not None), first_alarm=first,
                               lead_s=onset - first if first is not None else None))
    scored = use & complete & np.isfinite(risk)
    normal_scored = scored & ~active
    active_scored = scored & active
    errors = np.square(risk - labels)
    counts = dict(origins=int(use.sum()), full_test_origins=len(times),
                  gap_resets=int((np.diff(times[use]) > 1.5 * dt).sum()),
                  scored_origins=int(scored.sum()), scored_normal=int(normal_scored.sum()),
                  scored_active=int(active_scored.sum()), unknown_risks=int((use & ~np.isfinite(risk)).sum()),
                  positive_targets=int(labels[scored].sum()), brier_sum=float(errors[scored].sum()),
                  brier_normal_sum=float(errors[normal_scored].sum()), brier_active_sum=float(errors[active_scored].sum()))
    return counts, alarms, event_rows


def summarize(policy, counts, alarms, events):
    totals = {key: sum(row[key] for row in counts) for key in counts[0]}
    matched = sum(row["match"] == "matched" for row in alarms)
    unmatched = sum(row["match"] == "unmatched" for row in alarms)
    tail = sum(row["match"] == "tail_censored" for row in alarms)
    leads = [row["lead_s"] for row in events if row["covered"]]
    seconds = totals["origins"] * DT
    full_seconds = totals["full_test_origins"] * DT

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    return dict(policy=policy, records=len(counts), origins=totals["origins"], exposure_s=round(seconds, 6),
                gap_resets=totals["gap_resets"], events=len(events), covered=len(leads),
                event_coverage=ratio(len(leads), len(events)), median_lead_s=float(np.median(leads)) if leads else None,
                alarms=len(alarms), matched=matched, unmatched=unmatched, tail_censored=tail,
                alarms_inside_reference_events=sum(row["reference_active"] for row in alarms),
                unmatched_inside_reference_events=sum(row["reference_active"] and row["match"] == "unmatched" for row in alarms),
                matched_fraction=ratio(matched, matched + unmatched), alarms_per_minute=ratio(60 * len(alarms), seconds),
                unmatched_per_minute=ratio(60 * unmatched, seconds),
                unmatched_per_full_test_minute=ratio(60 * unmatched, full_seconds),
                scored_origins=totals["scored_origins"], unknown_risks=totals["unknown_risks"],
                target_prevalence=ratio(totals["positive_targets"], totals["scored_origins"]),
                brier=ratio(totals["brier_sum"], totals["scored_origins"]),
                scored_normal=totals["scored_normal"], brier_normal=ratio(totals["brier_normal_sum"], totals["scored_normal"]),
                scored_active=totals["scored_active"], brier_active=ratio(totals["brier_active_sum"], totals["scored_active"]))
