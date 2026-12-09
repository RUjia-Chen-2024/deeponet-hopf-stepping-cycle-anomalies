"""Recompute both auxiliary label definitions, mask eligibility and boundary checks."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.signal import find_peaks
from labels import prepare

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"rollout/frozen"))
from cycle_transition import fit_peak_settings, observed_contexts


def auxiliary(raw,settings,times):
    diff = np.abs(raw[:,1]-raw[:,2])/settings["peak_scale"]
    peaks,_ = find_peaks(diff,distance=settings["distance_samples"],
                         height=settings["height"],prominence=settings["prominence"])
    p = raw[peaks,0]
    ends = np.r_[p[1:],raw[-1,0]]
    starts = p+settings["abnormal_gap"]
    keep = ends>starts+1e-9
    starts, ends = starts[keep], ends[keep]
    t = times[:,None]
    active = ((t>=starts-1e-9)&(t<=ends+1e-9)).any(1)
    return np.where(active,-1,((t<starts)&(starts<=t+1.)).any(1))


def main():
    rows=[]
    for path in sorted((ROOT/"data/records").glob("*.npz")):
        with np.load(path) as d:
            raw=np.column_stack([d[k] for k in ("t","x","y")])
        b1,b2,_,_=prepare(raw)
        fit=fit_peak_settings(raw,b1*5)
        old=fit_peak_settings(raw,len(raw))
        for part,lo,hi in (("fit",0,b1),("validation",b1,b2)):
            ids=np.arange(lo+22,hi-100,2)
            t=raw[5*ids+4,0]
            _,ages=observed_contexts(raw,ids,5,fit)
            remaining=fit["onset_delay"]-ages
            valid=np.isfinite(ages)&(remaining>1e-9)&(remaining<=1.+1e-9)&(fit["abnormal_gap"]-ages<=5.+1e-9)
            old_y=auxiliary(raw,old,t)
            new_y=auxiliary(raw,fit,t)
            prefix=auxiliary(raw[:hi*5],fit,t)
            old_mask=valid&(old_y>=0)
            new_mask=valid&(new_y>=0)
            rows.append(dict(record=path.stem,partition=part,windows=len(ids),
                original_bce_kept=int(old_mask.sum()),fit_bce_kept=int(new_mask.sum()),
                bce_eligibility_changed=int((old_mask!=new_mask).sum()),
                labels_changed_before_bce_mask=int((old_y!=new_y).sum()),
                effective_bce_label_changed=int(np.sum((old_y!=new_y)&valid)),
                effective_zero_to_one=int(np.sum((old_y==0)&(new_y==1)&valid)),
                beyond_partition_removed_raw_label_changes=int(np.sum(prefix!=new_y)),
                beyond_partition_removed_effective_label_changes=int(np.sum((prefix!=new_y)&valid))))
    with (ROOT/"provenance/supervision_totals.csv").open() as f:
        archived=list(csv.DictReader(f))
    for part in ("fit","validation"):
        total = {k:sum(r[k] for r in rows if r["partition"]==part) for k in list(rows[0])[2:]}
        expected = next(r for r in archived if r["partition"] == part)
        if any(int(expected[k]) != v for k,v in total.items()):
            raise ValueError(f"{part}: summary differs from the archived supervision audit")
        print(part,total)


if __name__=="__main__":
    main()
