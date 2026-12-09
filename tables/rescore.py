"""Recalculate Tables B1 and B2 from private saved predictions and alarm/event matches.

Output contains only cohort-level statistics. No participant, record or timestamp is exported.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rebuild import fixed_threshold_tables, write_csv


def archives(project):
    directory = project / "warning/results"
    def controls(file):
        frame = pd.read_csv(directory / file, float_precision="round_trip")
        return frame.query("variant in @CONTROL_NAMES and event_window_s == 2 and policy == 'normal_only' and seed == 2026")

    def groups(paths, key, mapping):
        origins, alarms, events = paths
        for code, label in mapping.items():
            yield (label, *(frame.loc[frame[key] == code] for frame in (origins, alarms, events)))

    yield from groups([controls(file) for file in ("origins.csv.gz","alarms.csv","reference_events.csv")],
                      "variant", CONTROL_NAMES)
    mono = [pd.read_csv(project / "monostable" / ("warning_" + file), float_precision="round_trip")
            for file in ("origins.csv.gz","alarms.csv","events.csv")]
    mono[0] = mono[0].rename(columns={"p":"risk"})
    yield from groups(mono, "model", {"monostable":"Independent monostable Hopf"})
    baseline = [pd.read_csv(project / "baselines" / file, float_precision="round_trip")
                for file in ("origins.csv.gz","alarms.csv","events.csv")]
    baseline[0] = baseline[0].rename(columns={"label":"target"})
    yield from groups(baseline, "method", BASELINE_NAMES)


CONTROL_NAMES = {"full":"Full bistable model","fixed_amplitude":"Fixed amplitude",
                 "deterministic_phase":"Deterministic phase",
                 "fixed_amplitude_deterministic_phase":"Fixed amplitude and deterministic phase",
                 "monostable":"Monostable radial replacement","zero":"Zero process diffusion"}
BASELINE_NAMES = {"Inter-peak survival":"Inter-peak survival","Pure peak clock":"Pure peak clock",
                  "Peak-age logistic":"Peak-age logistic","Fit-prefix constant":"Fitting-set constant",
                  "Variance":"Variance","AC1":"Lag-one autocorrelation","Direct risk MLP":"Direct-risk MLP"}


def rescore(project):
    rows = []
    for model, origins, alarms, events in archives(project):
        scored = origins[origins.complete.astype(bool) & origins.risk.notna() & origins.target.notna()]
        leads = events.loc[events.covered.astype(bool),"lead_s"]
        assert (len(origins),len(scored),len(events)) == (7981,7888,90)
        assert int(origins.alarm.sum()) == len(alarms)
        assert leads.notna().all() and ((scored.risk>=0) & (scored.risk<=1)).all()
        brier = np.square(scored.risk - scored.target.astype(float)).mean()
        rows.append(dict(method=model,covered=f"{len(leads)}/{len(events)}",alarms=str(len(alarms)),
                         unmatched=str((alarms.status == "unmatched").sum()),median_lead_s=f"{leads.median():.3f}",
                         brier="NA" if model=="Pure peak clock" else f"{brier:.4f}"))
    b1, b2 = fixed_threshold_tables(project)
    by_model = {r["method"]:r for r in rows}
    for row in b1 + b2:
        key = row["method"]
        if key == "Bistable DeepONet–Hopf":
            key = "Full bistable model"
        expected = dict(row,method=key)
        if by_model[key] != expected:
            raise ValueError(f"Archive and cohort summary differ: {by_model[key]}, {expected}")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = rescore(args.project)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, result)
