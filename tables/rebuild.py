"""Export manuscript tables from the final 5-ms protocol and saved cohort outputs."""
import argparse
import csv
import json
import math
from pathlib import Path


DEFAULT_PROJECT = Path(__file__).resolve().parents[1] / "FOG_final_fit2s"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def settings(project):
    p = json.loads((project / "protocol/final.json").read_text())
    a = json.loads((project / "training/config.json").read_text())
    assert a["integration_step_s"] == p["solver_step_s"] == .005
    assert a["draws"] == p["inference_paths_per_origin"] == 128
    assert a["horizon"] * p["parameter_block_s"] == p["rollout_horizon_s"]
    components = {
        "Record windows": f'{a["train_fraction"]:.0%} development and {1-a["train_fraction"]:.0%} test. Validation uses the last {a["validation_within_train"]:.0%} of development. The earlier record screen required an onset at least 1.7 s before the fitting endpoint and an onset in the test interval starting 1 s after the development split. Current test evaluation begins at the first test block endpoint.',
        "History and architecture": f'114 samples per channel over {p["network_history_s"]} s, including endpoints. {a["history"]} blocks (four samples in the oldest). Encoder 128–64, tanh. Linear branch with 32 bases for each of three coefficients. Trunk 1–32–96 with tanh. Affine initial-state head followed by componentwise 1.5 tanh.',
        "Coefficient bounds": "beta in (-0.98, -0.02), frequency in (0.1, 3.0) Hz, diffusion amplitude in (0.01, 0.40).",
        "Loss weights": "Trajectory 1, reconstruction 0.5, smoothness 0.01, event 0.2.",
        "Solver and grids": f'Symmetric split at {1000*p["solver_step_s"]:g} ms. Force output at {1/p["force_output_step_s"]:g} Hz over {p["rollout_horizon_s"]} s, {a["horizon"]} coefficient blocks. Coefficients and test origins every 50 ms, fitting and validation origins every 100 ms. Compare decoded endpoints with observed five-sample means.',
        "Draws and optimisation": f'CPU. Fitting/validation/inference draws 4/8/{a["draws"]}, seeds {p["training_seed"]}/{p["validation_seed"]}/{p["inference_seed"]}. AdamW, learning rate 0.001, batch size 32, gradient norm clipped at 1, maximum {a["epochs"]} epochs and patience 20. Select by joint validation loss.',
        "Peak calibration": "Mean coarse-peak height of fitting |x-y|; minimum separation max(2, round(0.45 T fs)) samples and prominence max(0.15 sd(|x-y|), 1e-8). Fitting maximum fallback with scale floored at 1e-8.",
        "Peak detector and warning": f'Shared fitting scale. Height at least 0.40, prominence at least 0.08, separation at least 51 samples at 100 Hz. Prefix-based peak age. About two cycles of recent peak context. New timeout within {p["primary_event_window_s"]} s; {p["consecutive_origins_for_alarm"]} consecutive risks strictly above {p["primary_alarm_threshold"]:.2f}.',
        "Scoring and bootstrap": "Ten equal-width reliability bins, including p=1 in the last bin. Stage contrasts use 10,000 participant bootstrap draws. Other intervals use 5,000 draws, shared between paired methods.",
    }
    return [dict(component=k, configuration=v) for k, v in components.items()]


def paper_row(label, row):
    n = int(float(row["reference_events"]))
    assert (n, int(row["origins"]), int(row["scored_origins"])) == (90, 7981, 7888)
    assert int(row["alarms"]) == sum(int(row[x]) for x in ("matched", "unmatched", "tail_censored"))
    return dict(method=label, covered=f'{row["covered"]}/{n}', alarms=row["alarms"],
                unmatched=row["unmatched"], median_lead_s=f'{float(row["median_lead_s"]):.3f}',
                brier=f'{float(row["brier"]):.4f}' if row["brier"] else "NA")


def fixed_threshold_tables(project):
    scores = {r["variant"]: r for r in read_csv(project / "warning/results/summary.csv")
              if (r["event_window_s"], r["policy"], r["seed"]) == ("2", "normal_only", "2026")}
    controls = {"full":"Full bistable model", "fixed_amplitude":"Fixed amplitude",
                "deterministic_phase":"Deterministic phase",
                "fixed_amplitude_deterministic_phase":"Fixed amplitude and deterministic phase",
                "monostable":"Monostable radial replacement", "zero":"Zero process diffusion"}
    b1 = [paper_row(label, scores[key]) for key, label in controls.items()]
    mono, = [r for r in read_csv(project / "monostable/warning_summary.csv") if r["model"] == "monostable"]
    baselines = {r["method"]: r for r in read_csv(project / "baselines/summary.csv")}
    names = {"Inter-peak survival":"Inter-peak survival", "Pure peak clock":"Pure peak clock",
             "Peak-age logistic":"Peak-age logistic", "Fit-prefix constant":"Fitting-set constant",
             "Variance":"Variance", "AC1":"Lag-one autocorrelation", "Direct risk MLP":"Direct-risk MLP"}
    b2 = [paper_row("Bistable DeepONet–Hopf", scores["full"]),
          paper_row("Independent monostable Hopf", mono)]
    b2.extend(paper_row(label, baselines[key]) for key, label in names.items())
    return b1, b2


def locked_table(project):
    base = project / "baselines/locked_burden"
    curve = read_csv(base / "validation_grid.csv")
    test = sorted(read_csv(base / "test.csv"), key=lambda r: (int(r["target"]),r["method"]))
    locks = {(r["method"],r["target"]):r for r in json.loads((base / "threshold_lock.json").read_text())}
    result = []
    for r in test:
        target = int(r["target"])
        options = [v for v in curve if v["method"] == r["method"]]
        best = min(abs(float(v["validation_rate"]) - target) for v in options)
        ties = [v for v in options if abs(float(v["validation_rate"]) - target) <= best + 1e-9]
        selected = min(ties, key=lambda v: (float(v["validation_rate"]) > target, -float(v["threshold"])))
        assert math.isclose(float(selected["threshold"]), locks[r["method"],target]["threshold"], abs_tol=1e-12, rel_tol=0)
        assert math.isclose(float(r["threshold"]), float(selected["threshold"]), abs_tol=1e-12, rel_tol=0)
        assert int(r["reference_events"])==90 and int(r["scored_origins"])==7888
        result.append(dict(target_per_min=target,method="Bistable" if r["method"]=="DeepONet–Hopf" else "Survival",
                           threshold=f'{float(r["threshold"]):.6f}', validation_per_min=f'{float(r["validation_rate"]):.2f}',
                           test_per_min=f'{float(r["alarms_per_normal_minute"]):.2f}', covered=f'{r["covered"]}/90',
                           alarms=r["alarms"],unmatched=r["unmatched"],median_lead_s=f'{float(r["median_lead_s"]):.3f}'))
    assert len(result)==6
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    a1 = settings(args.project)
    b1, b2 = fixed_threshold_tables(args.project)
    b3 = locked_table(args.project)
    args.out.mkdir(parents=True, exist_ok=True)
    for tag, rows in zip(("A1","B1","B2","B3"), (a1,b1,b2,b3)):
        write_csv(args.out / f"Table_{tag}.csv", rows)


if __name__ == "__main__":
    main()
