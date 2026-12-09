"""Verify the cohort, input samples, local peak calibration, event labels and split boundaries."""
import csv
import hashlib
from pathlib import Path

import numpy as np
from labels import at_risk, prepare
from prepare_labels import read_force

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    force = {r["record"]: r for r in rows(ROOT / "data/force_sha256.csv")}
    totals = dict(records=0, chronological=0, reference_normal=0, scored_2s=0, test_events=0)
    for row in rows(ROOT / "data/manifest.csv"):
        name = row["record"]
        raw = read_force(ROOT / "data/records" / (name+".npz"), force[name])
        b1, b2, _, intervals = prepare(raw)
        for file, key in (("reference_events.csv","reference_sha256"),("peak_calibration.json","calibration_sha256")):
            path = ROOT / "records" / name / file
            if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
                raise ValueError(f"{name}: unexpected {file}, run protocol/prepare_labels.py")
        t = raw[4::5,0][b2:]
        np.testing.assert_allclose([raw[5*b1-1,0],raw[5*b2-1,0],t[0]],
                                   [float(row[k]) for k in ("fit_last","validation_last","test_first")],
                                   rtol=0,atol=1e-9)
        normal = at_risk(t, intervals)
        totals["records"] += 1
        totals["chronological"] += len(t)
        totals["reference_normal"] += int(normal.sum())
        totals["scored_2s"] += int((normal & (t+2 <= raw[-1,0]+1e-9)).sum())
        totals["test_events"] += int((intervals[:,0]>=t[0]-1e-9).sum())
    if list(totals.values()) != [21,13580,7981,7888,90]:
        raise ValueError(f"Unexpected cohort totals {totals}")
    print(totals)


if __name__ == "__main__":
    main()
