"""Rebuild the three 100 Hz input arrays from the original FD text exports."""
import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


DATA = Path(__file__).resolve().parent / "FOG_final_fit2s" / "data"
CHANNELS = ("t", "x", "y")


def validate(arrays, record):
    for key in CHANNELS:
        values = np.ascontiguousarray(arrays[key], dtype="<f8")
        if values.shape != (int(record["samples"]),):
            raise ValueError(f"{record['record']}: unexpected {key} sample count")
        if hashlib.sha256(values.tobytes()).hexdigest() != record[f"{key}_sha256"]:
            raise ValueError(f"{record['record']}: {key} differs from the fitted input")


def convert(path):
    samples = []
    with path.open("rb") as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            try:
                samples.append((float(fields[3]), float(fields[9])))
            except (ValueError, IndexError):
                # The archived preprocessing omitted a malformed force sample in FD22_3.
                # The manifest checks each complete channel after import.
                continue
    xy = np.asarray(samples, dtype="<f8").reshape(-1, 2)
    return dict(t=np.arange(len(xy), dtype="<f8") / 100., x=xy[:, 0], y=xy[:, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted Gdata folder with FD*.txt recordings")
    parser.add_argument("--out", type=Path, default=DATA / "records")
    args = parser.parse_args()
    with (DATA / "force_sha256.csv").open(newline="", encoding="ascii") as stream:
        records = list(csv.DictReader(stream))
    inputs = sorted(args.source.rglob("FD*.txt"))
    args.out.mkdir(parents=True, exist_ok=True)
    for record in records:
        name = record["record"]
        filename = name.split("_", 2)[2] + ".txt"
        participant_dir = "Pt " + name.split("_")[1]
        candidates = [p for p in inputs if p.name == filename and p.parent.name == participant_dir]
        if len(candidates) != 1:
            raise ValueError(f"Expected one {filename} in the source tree, found {len(candidates)}")
        arrays = convert(candidates[0])
        validate(arrays, record)
        target = args.out / (name + ".npz")
        if target.exists():
            with np.load(target, allow_pickle=False) as previous:
                validate(previous, record)
            continue
        with NamedTemporaryFile(dir=args.out, suffix=".npz", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            np.savez_compressed(tmp_path, **arrays)
            tmp_path.replace(target)
        finally:
            tmp_path.unlink(missing_ok=True)
    print(f"Verified {len(records)} recordings, three input channels each.")


if __name__ == "__main__":
    main()
