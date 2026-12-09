"""Original warning confirmation, rearming and event matching."""
import numpy as np
EPS=1e-9
DT=.05
THRESHOLD=.80
CONFIRM=2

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


