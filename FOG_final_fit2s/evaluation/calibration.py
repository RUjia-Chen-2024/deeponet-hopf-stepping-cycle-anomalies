"""Compare a single risk with two observed outcomes on exactly the same origins."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import shutil
import tarfile
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"rollout/frozen"))
from peak_pairing import accepted_peaks, scan_gap

EPS = 1e-9


def evaluate_record(record,base,marker):
    cache = base/record
    source = ROOT/"records"/record
    ready = json.loads((cache/marker).read_text())
    if ready["seed"] != 2026 or ready["checkpoint_sha256"] != hashlib.sha256((source/"model.pt").read_bytes()).hexdigest():
        raise ValueError(f"Wrong primary cache for {record}")
    settings = json.loads((source/"peak_calibration.json").read_text())
    rows = []
    with np.load(cache/"meta.npz") as m, np.load(cache/"events.npz") as paths:
        t, normal, refs = m["origin_time"], m["normal"], m["references"]
        raw, contexts, ages = m["raw"], m["contexts"], m["ages"]
        first = paths["full__first"]
        assert first.shape == (len(t), 128)
        for i in np.flatnonzero(normal):
            k = np.searchsorted(raw[:,0], t[i])
            assert abs(raw[k,0] - t[i]) < EPS
            future = raw[k+1:k+501, 1:]
            available = len(future) * .01
            if available < 1-EPS: continue
            peaks = accepted_peaks(future, contexts[i], ages[i], settings, .01)
            live_time = scan_gap(peaks, ages[i], settings["abnormal_gap"], available)[0]
            next_ref = np.searchsorted(refs[:,0], t[i] + EPS, side="right")
            offline_time = refs[next_ref,0] - t[i] if next_ref < len(refs) else np.inf
            if np.isnan(first[i]).any(): raise ValueError(f"Unknown path event at {record}, {t[i]}")
            for h in (1,2,3,5):
                if available < h-EPS: continue
                rows.append((record, t[i], h, float(np.mean(first[i] <= h+EPS)),
                             int(offline_time <= h+EPS), int(live_time <= h+EPS)))
    return rows


def main():
    with (ROOT/"data/manifest.csv").open() as f:
        records = [r["record"] for r in csv.DictReader(f)]
    columns = ["record","origin_s","window_s","risk","offline_reference","same_target"]
    full = ROOT/"rollout/records"
    if all((full/r/"READY.json").is_file() for r in records):
        row_list = [v for record in records for v in evaluate_record(record,full,"READY.json")]
    else:
        compact = ROOT/"rollout/compact"
        signature = json.loads((compact/"manifest.json").read_text())
        path = compact/"event_cache.tar.gz"
        h = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda:file.read(1<<20),b""): h.update(chunk)
        if h.hexdigest()!=signature["sha256"]: raise ValueError("Compact event archive digest mismatch")
        with tempfile.TemporaryDirectory() as tmp:
            destinations = {f"records/{rec}/{f}": Path(tmp)/rec/f for rec in records
                            for f in ("meta.npz","events.npz","source_metadata.json")}
            with tarfile.open(path,mode="r|gz") as tar:
                for member in tar:
                    output=destinations.get(member.name)
                    if output is not None and member.isfile():
                        output.parent.mkdir(exist_ok=True)
                        with output.open("xb") as file:
                            shutil.copyfileobj(tar.extractfile(member),file)
            row_list=[v for record in records for v in evaluate_record(record,Path(tmp),"source_metadata.json")]
    results = pd.DataFrame(row_list, columns=columns)
    out = ROOT/"evaluation/results"
    out.mkdir(parents=True,exist_ok=True)
    results.to_csv(out/"paired_origin_targets.csv.gz", index=False)
    summaries, bins = [], []
    for h, data in results.groupby("window_s"):
        bin_id = np.minimum((data.risk * 10).astype(int), 9)
        for target in columns[-2:]:
            errors = (data.risk - data[target]) ** 2
            ece = 0.
            for i in range(10):
                group = data.loc[bin_id == i]
                prediction, observed = group.risk.mean(), group[target].mean()
                if len(group): ece += len(group)*abs(prediction-observed)/len(data)
                bins.append(dict(window_s=h,target=target,lower=i/10,upper=(i+1)/10,
                                 upper_inclusive=(i==9),n=len(group),mean_probability=prediction,
                                 observed_frequency=observed))
            summaries.append(dict(window_s=h,target=target,n=len(data),positive=int(data[target].sum()),
                                  brier=errors.mean(),ece_10_bins=ece,
                                  agreement_between_targets=(data.same_target==data.offline_reference).mean()))
    summary = pd.DataFrame(summaries)
    primary = summary.query("window_s==2 and target=='offline_reference'").iloc[0]
    if primary.n != 7888 or abs(primary.brier-0.217361372818086)>1e-12:
        raise ValueError(f"Primary regression mismatch: {primary.to_dict()}")
    summary.to_csv(out/"brier_and_reliability.csv", index=False)
    pd.DataFrame(bins).to_csv(out/"reliability_bins.csv",index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
