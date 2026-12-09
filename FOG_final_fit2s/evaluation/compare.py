"""Join the recorded 2-s summaries. The same test cohort is required in every row."""
from pathlib import Path
import csv
import math

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT/path).open(encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))


def main():
    methods = {
        "full":"DeepONet–Hopf (bistable)",
        "fixed_amplitude":"Fixed amplitude",
        "deterministic_phase":"Deterministic phase",
        "fixed_amplitude_deterministic_phase":"Fixed amplitude and deterministic phase",
        "monostable":"Monostable radial replacement",
        "zero":"Zero process diffusion",
    }
    replay = read("warning/results/summary.csv")
    groups = [("Primary" if r["variant"]=="full" else "Intervention",methods[r["variant"]],r)
              for r in replay if r["variant"] in methods and r["event_window_s"]=="2" and r["policy"]=="normal_only" and r["seed"]=="2026"]
    mono = read("monostable/warning_summary.csv")
    groups += [("Independent training","Independently trained monostable Hopf",r) for r in mono if r["model"]=="monostable"]
    groups += [("Baseline",r["method"],r) for r in read("baselines/summary.csv")]
    if len(groups)!=16 or len({name for _,name,_ in groups})!=16:
        raise ValueError("Missing or duplicate model summary")
    stats = ["reference_events","covered","event_coverage","alarms","matched","unmatched","tail_censored",
             "alarms_per_normal_minute","unmatched_per_normal_minute","brier","median_lead_s","origins","scored_origins","exposure_s"]
    output = ROOT/"results"
    output.mkdir(exist_ok=True)
    with (output/"model_comparison_2s.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=["experiment","model",*stats])
        writer.writeheader()
        for group,method,row in groups:
            assert tuple(int(float(row[k])) for k in ("reference_events","origins","scored_origins"))==(90,7981,7888)
            assert int(row["alarms"])==sum(int(row[k]) for k in ("matched","unmatched","tail_censored"))
            writer.writerow(dict(experiment=group,model=method,**{key:row[key] for key in stats}))
    main_model = next(row for group,_,row in groups if group=="Primary")
    assert int(main_model["covered"])==84 and int(main_model["alarms"])==189
    assert math.isclose(float(main_model["brier"]),0.217361372818086,abs_tol=1e-12)
    targets=read("evaluation/results/brier_and_reliability.csv")
    for target, expected in [("same_target",.20758386267609819),("offline_reference",.217361372818086)]:
        match,=[r for r in targets if r["window_s"]=="2" and r["target"]==target]
        assert int(match["n"])==7888 and math.isclose(float(match["brier"]),expected,abs_tol=1e-12)
    print("16 rows written to",output/"model_comparison_2s.csv")


if __name__=="__main__":
    main()
