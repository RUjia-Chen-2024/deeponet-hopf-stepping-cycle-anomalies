"""Rebuild reference intervals locally from the published cohort's force inputs."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from labels import prepare

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rollout/frozen"))
from cycle_transition import fit_peak_settings


def read_force(path, row):
    arrays = []
    with np.load(path, allow_pickle=False) as data:
        for key in ("t", "x", "y"):
            values = np.ascontiguousarray(data[key], dtype="<f8")
            if values.shape != (int(row["samples"]),):
                raise ValueError(f"{path.name} has an unexpected {key} shape")
            if hashlib.sha256(values.tobytes()).hexdigest() != row[f"{key}_sha256"]:
                raise ValueError(f"{path.name} has different {key} samples")
            arrays.append(values)
    return np.column_stack(arrays)


def main():
    with (ROOT / "data/force_sha256.csv").open(encoding="utf-8-sig") as stream:
        channels = {row["record"]: row for row in csv.DictReader(stream)}
    with (ROOT / "data/manifest.csv").open(encoding="utf-8-sig") as stream:
        manifest = list(csv.DictReader(stream))

    # Validate all 21 results before materialising any of the reference files.
    prepared = {}
    for row in manifest:
        record = row["record"]
        source = ROOT / "data/records" / (record + ".npz")
        raw = read_force(source, channels[record])
        b1, _, _, intervals = prepare(raw)
        settings = fit_peak_settings(raw, 5*b1)
        calibration = json.dumps(settings, indent=2).encode("ascii")
        if hashlib.sha256(calibration).hexdigest() != row["calibration_sha256"]:
            raise ValueError(f"{record}: calibrated peak settings differ from the archive")
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\r\n")
        writer.writerow(["onset", "offset"])
        writer.writerows(intervals.tolist())
        payload = buffer.getvalue().encode("ascii")
        if hashlib.sha256(payload).hexdigest() != row["reference_sha256"]:
            raise ValueError(f"{record}: reference intervals differ from the archived result. "
                             "Check the pinned Linux NumPy/SciPy runtime and input precision.")
        prepared[ROOT / "records" / record / "reference_events.csv"] = payload
        prepared[ROOT / "records" / record / "peak_calibration.json"] = calibration
    for path, payload in prepared.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    print(f"Rebuilt and verified reference events and peak settings for {len(manifest)} records.")


if __name__ == "__main__":
    main()
