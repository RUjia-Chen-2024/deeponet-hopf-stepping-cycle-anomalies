"""Validate locally supplied or retrained checkpoints and stage them for replay."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from train import state_digest
from generalized_hopf_deeponet import make_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="Folder holding <record>/model.pt for this model bank")
    ap.add_argument("--dynamics", choices=("bistable","monostable"), required=True)
    ap.add_argument("--require-archived-state", action="store_true", help="Require exact published tensor identities")
    args = ap.parse_args()
    with (ROOT / "provenance/checkpoint_digests.csv").open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["dynamics"] == args.dynamics]
    if len(rows) != 21:
        raise ValueError("Expected 21 selected records")
    verified = []
    for row in rows:
        rec = row["record"]
        src = args.source / rec / "model.pt"
        dst = ROOT / row["file"]
        cp = torch.load(src, weights_only=False, map_location="cpu")
        cfg = SimpleNamespace(**cp["args"])
        if cfg.integration_step_s != 0.005 or getattr(cfg,"radial_dynamics","bistable") != args.dynamics:
            raise ValueError(f"{rec}: incompatible integrator or dynamics")
        if cfg.tag.replace(" ","_") != rec:
            raise ValueError(f"{rec}: checkpoint recording mismatch")
        model = make_model(cfg, cp["dt"])
        model.load_state_dict(cp["state_dict"], strict=True)
        state = state_digest(cp["state_dict"])
        if args.require_archived_state and state != row["state_sha256"]:
            raise ValueError(f"{rec}: tensors differ from the archived model")
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
            raise FileExistsError(f"Different weights already exist at {dst}. Use a fresh working copy.")
        verified.append((src,dst,digest,state==row["state_sha256"]))
    for src,dst,digest,match in verified:
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            shutil.copyfile(src,dst)
        if args.dynamics == "monostable":
            marker = dst.with_name("selection.json")
            if not marker.exists():
                marker.write_text(json.dumps(dict(model_sha256=digest,archived_state_match=match),indent=2))
            elif json.loads(marker.read_text())["model_sha256"] != digest:
                raise ValueError(f"Inconsistent local selection marker at {marker}")
    print(f"Staged {len(verified)} local models ({sum(row[3] for row in verified)} archived tensor matches).")


if __name__ == "__main__":
    main()
