"""Gated seed sensitivity on the same continuous Brownian paths used for continuous scoring."""
from score import HERE,ROLLOUT,evaluate,pooled,risk
import numpy as np
import pandas as pd

if __name__=="__main__":
    rows=[]
    for seed in (1,2,3,4,5):
        items=[]
        for d in sorted((ROLLOUT/"records").iterdir()):
            with np.load(d/"meta.npz") as m,np.load(ROLLOUT/"seeds"/str(seed)/d.name/"events.npz") as e:
                use=m["normal"]; t=m["origin_time"]
                items.append(evaluate(t[use],risk(e["full__first"][use],2),m["references"],t[0],float(m["raw_end"]),2))
        result=pooled([x["stats"] for x in items],[x["leads"] for x in items],[],[])
        rows.append(dict(seed=seed,**result))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/"results/gated_seeds.csv",index=False)
    df[["covered","alarms","unmatched","brier","median_lead_s"]].agg(["mean","min","max"]).to_csv(HERE/"results/gated_seed_ranges.csv")
