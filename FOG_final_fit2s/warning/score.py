"""Use the published alarm state machine and follow-up rules at fixed thresholds."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROLLOUT=HERE.parent/'rollout'
sys.path.insert(0,str(ROLLOUT/'frozen'))
from run_continuous import policy_rows,summarize as continuous_summary
from analyze_results import evaluate,pooled,warning_flags
from generalized_hopf_deeponet import threshold_warnings


def risk(first,h):
    prob=(first<=h+1e-9).mean(axis=1)
    prob[np.isnan(first).any(axis=1)]=np.nan
    return prob


def main(out,only=None):
    origin_rows=[]; summaries=[]; rec_rows=[]; all_evt=[]; all_alarm=[]
    pooled_results=defaultdict(list); pairs=defaultdict(list)
    paths=sorted((out/"records").glob("*/READY.json"))
    if only:
        paths=[p for p in paths if p.parent.name==only]
    else:
        assert len(paths)==21
    for ready in paths:
        rec=ready.parent.name
        with np.load(ready.parent/"meta.npz") as data:
            t=data["origin_time"]; use=data["normal"]; ref=data["references"]; end=float(data["raw_end"])
        with np.load(ready.parent/"events.npz") as d:
            full=d["full__first"]
            for key in d.files:
                if not key.endswith("__first"): continue
                variant=key.split("__")[0]
                for h in ((1,2,3,5) if variant=="full" else (2,)):
                    p=risk(d[key][use],h)
                    v=evaluate(t[use],p,ref,t[0],end,h)
                    info=dict(record=rec,variant=variant,event_window_s=h,policy="normal_only",seed=2026)
                    pooled_results[variant,h,"normal_only",2026].append((v["stats"],v["leads"]))
                    rec_rows.append({**info,**pooled([v["stats"]],[v["leads"]],[],[])})
                    all_evt.extend(dict(**info,**row) for row in v["events"])
                    all_alarm.extend(dict(**info,**row) for row in v["alarms"])
                    for time,pr,lab,complete,alarm in zip(t[use],p,v["labels"],v["complete"],v["flags"]):
                        origin_rows.append(dict(**info,origin_time=time,risk=pr,target=int(lab),complete=int(complete),alarm=int(alarm)))
            a=full[use];b=d["refined__first"][use];valid=np.isfinite(a)|np.isfinite(b)|((a==np.inf)&(b==np.inf))
            p=risk(a,2);q=risk(b,2)
            pa=d["full__peak"][use];pb=d["refined__peak"][use]
            both=np.isfinite(pa)&np.isfinite(pb)
            pairs["refined"].append(dict(record=rec,origins=len(p),paths=valid.sum(),changed=((a<=2+1e-9)!=(b<=2+1e-9))[valid].sum(),
                    sum_abs_risk_diff=np.nansum(abs(p-q)),peak_pairs=both.sum(),sum_abs_first_peak_diff_s=abs(pa[both]-pb[both]).sum(),
                    full_only_peak=(np.isfinite(pa)&~np.isfinite(pb)).sum(),refined_only_peak=(~np.isfinite(pa)&np.isfinite(pb)).sum()))
        for seed in (2026,1,2,3,4,5):
            seedpath=ready.parent if seed==2026 else out/"seeds"/str(seed)/rec
            assert (seedpath/"READY.json").exists()
            with np.load(seedpath/"events.npz") as d:
                p=risk(d["full__first"],2)
                np.testing.assert_array_equal(t,d["origin_time"])
            flag=warning_flags(t,p)
            np.testing.assert_array_equal(flag,threshold_warnings(t,p,.80,2,.05))
            labels=np.any((ref[:,0]-t[:,None]>1e-9)&(ref[:,0]-t[:,None]<=2+1e-9),axis=1)
            info=dict(record=rec,variant="full",event_window_s=2,policy="continuous",seed=seed)
            counts,alarms,events=policy_rows(rec,"continuous",t,p,flag,np.ones_like(use),~use,labels,t+2<=end+1e-9,ref,t[0],.05)
            pooled_results["full",2,"continuous",seed].append((counts,alarms,events))
            rec_rows.append({**info,**continuous_summary("continuous",[counts],alarms,events)})
            all_evt.extend({**info,**row} for row in events)
            all_alarm.extend({**info,**row} for row in alarms)
            for time,pr,y,comp,alarm in zip(t,p,labels,t+2<=end+1e-9,flag):
                origin_rows.append(dict(**info,origin_time=time,risk=pr,target=int(y),complete=int(comp),alarm=int(alarm)))
    for (variant,h,policy,seed),items in pooled_results.items():
        if policy=="normal_only":
            result=pooled([x[0] for x in items],[x[1] for x in items],[],[])
        else:
            result=continuous_summary(policy,[x[0] for x in items],sum((x[1] for x in items),[]),sum((x[2] for x in items),[]))
        summaries.append({**result,"variant":variant,"event_window_s":h,"policy":policy,"seed":seed})
    tables=dict(summary=pd.DataFrame(summaries),record_metrics=pd.DataFrame(rec_rows),reference_events=pd.DataFrame(all_evt),
                alarms=pd.DataFrame(all_alarm),origins=pd.DataFrame(origin_rows))
    sensitivity=pd.DataFrame(pairs["refined"])
    totals=sensitivity.drop(columns="record").sum()
    totals["record"]="ALL";sensitivity=pd.concat([sensitivity,totals.to_frame().T],ignore_index=True)
    sensitivity["risk_mae"]=sensitivity.sum_abs_risk_diff/sensitivity.origins
    sensitivity["event_flip_fraction"]=sensitivity.changed/sensitivity.paths
    sensitivity["first_peak_mae_s"]=sensitivity.sum_abs_first_peak_diff_s/sensitivity.peak_pairs
    tables["step_sensitivity"]=sensitivity
    subset=tables["summary"].query("policy=='continuous' and seed!=2026")
    tables["inference_seed_ranges"]=subset[["covered","alarms","unmatched","brier","median_lead_s"]].agg(["mean","min","max"]).reset_index(names="statistic")
    if not only:
        for item in summaries:
            if item["policy"]=="normal_only" and item["event_window_s"]==2:
                assert (item["origins"],item["reference_events"],item["scored_origins"])==(7981,90,7888)
                if item['variant']=='full':
                    assert (item['covered'],item['alarms'],item['unmatched'])==(84,189,64)
                    np.testing.assert_allclose(item['brier'],.217361,atol=6e-7,rtol=0)
            if item["policy"]=="continuous":
                assert (item["origins"],item["events"])==(13580,90)
    dest=HERE/"results" if not only else HERE/"pilot_scores"/only
    dest.mkdir(exist_ok=True,parents=True)
    for key,frame in tables.items():
        if key=="origins":
            frame.to_csv(dest/"origins.csv.gz",index=False,compression="gzip")
        else:
            frame.to_csv(dest/(key+".csv"),index=False)
    print(tables["summary"][["policy","variant","event_window_s","seed","covered","alarms","brier","median_lead_s"]].to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROLLOUT);p.add_argument("--record")
    a=p.parse_args();main(a.root,a.record)
