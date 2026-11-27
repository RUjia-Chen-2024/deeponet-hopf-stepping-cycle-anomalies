"""Plot fixed-checkpoint diffusion sensitivity from audited result tables.

No model inference, threshold selection, or estimation is performed here.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


BLUE = "#3B6D8C"
ORANGE = "#B77742"
GREEN = "#50816D"
PURPLE = "#7F709B"
GREY = "#8D9398"
INK = "#26333B"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(row, field):
    value = row[field]
    return float(value) if value not in ("", "None", "null") else np.nan


def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 10.5,
        "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.labelcolor": INK, "axes.edgecolor": "#7E8589",
        "axes.linewidth": .65, "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "legend.fontsize": 8, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.facecolor": "white",
    })


def decorate(ax, x, letter, title, ylabel):
    ax.set_title(f"{letter}   {title}", pad=9)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r"Diffusion multiplier, $\lambda$")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in x])
    pad = .07 * (x.max() - x.min()) if len(x) > 1 else .1
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.axvline(1., color=GREY, lw=1., ls=(0, (4, 3)), zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E9ECEE", lw=.6, zorder=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def save(fig, out, stem):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def sensitivity(out, x, values, rows):
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.4))
    fig.subplots_adjust(left=.075, right=.985, bottom=.21, top=.90, wspace=.36, hspace=.54)
    fig.suptitle("Diffusion amplitude and path-event warning", x=.075, y=.985,
                 ha="left", fontsize=13, color=INK)
    panels = (
        ("a", "Event coverage", "Event coverage (%)", "event_coverage", BLUE, 100.),
        ("b", "Alarm burden", "Alarms / normal min", "alarms_per_normal_minute", BLUE, 1.),
        ("c", "Unmatched alarms", "Unmatched alarms / normal min", "unmatched_per_normal_minute", ORANGE, 1.),
        ("d", "Probability error", "Brier score", "brier", PURPLE, 1.),
        ("e", "Warning lead", "Median warning lead (s)", "median_lead_s", GREEN, 1.),
    )
    for ax, (letter, title, label, key, color, scale) in zip(axes.flat, panels):
        y = values[key] * scale
        ax.plot(x, y, color=color, marker="o", markeredgecolor="white", markeredgewidth=.65)
        decorate(ax, x, letter, title, label)
        if key == "event_coverage":
            ax.set_ylim(max(0., np.nanmin(y) - 7.5), 101.)
            for xi, yi, row in zip(x, y, rows):
                ax.annotate(f"{int(float(row['covered']))}", (xi, yi), xytext=(0, 7),
                            textcoords="offset points", fontsize=7.5, ha="center", color=INK)
        elif key in {"alarms_per_normal_minute", "unmatched_per_normal_minute", "median_lead_s"}:
            ax.set_ylim(bottom=0)
        if key == "brier":
            ax.axhline(.25, ls=":", color=GREY, lw=.9, label="Constant risk 0.5")
            ax.legend(loc="best")
    ax = axes.flat[-1]
    ax.plot(x, values["mean_risk_change_vs_lambda_1"], color=BLUE, marker="o", label="Mean signed change")
    ax.plot(x, values["mean_abs_risk_change_vs_lambda_1"], color=ORANGE, marker="s",
            label="Mean absolute change")
    ax.axhline(0., color=GREY, lw=.7)
    decorate(ax, x, "f", "Risk sensitivity", r"Risk change relative to $\lambda=1$")
    ax.legend(loc="best")
    records = int(float(rows[0]["records"]))
    reference_events = int(float(rows[0]["reference_events"]))
    fig.text(.075, .025,
             f"{records} records; {reference_events} reference events; fixed checkpoints, 128 paths and a 2-s new-onset target.\n"
             "Two consecutive risks > 0.80 issue one alarm. Dashed vertical lines mark the learned diffusion amplitude.",
             ha="left", va="bottom", fontsize=8, color="#53616A", linespacing=1.5)
    save(fig, out, "diffusion_sensitivity_2s")


def mechanism(out, x, values):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.8))
    fig.subplots_adjust(left=.10, right=.975, bottom=.22, top=.90, wspace=.31, hspace=.46)
    fig.suptitle("Path-event changes and outcome-specific probability error", x=.10,
                 y=.98, ha="left", fontsize=12.5, color=INK)
    ax = axes[0, 0]
    ax.plot(x, 100 * values["creation_fraction_vs_zero"], color=ORANGE, marker="o", label="Created events")
    ax.plot(x, 100 * values["prevention_fraction_vs_zero"], color=BLUE, marker="s", label="Prevented events")
    decorate(ax, x, "a", "Events relative to zero diffusion", "Origin–path pairs (%)")
    ax.set_ylim(bottom=0.)
    ax.legend(loc="best")

    ax = axes[0, 1]
    net = values["creation_fraction_vs_zero"] - values["prevention_fraction_vs_zero"]
    ax.plot(x, values["mean_risk_change_vs_zero"], color=GREEN, marker="o", label="Mean risk change")
    ax.plot(x, net, color=INK, marker="x", ls=":", label="Created minus prevented")
    ax.axhline(0., color=GREY, lw=.7)
    decorate(ax, x, "b", "Net probability change", r"Mean $p_{\lambda}-p_0$")
    ax.legend(loc="best")

    ax = axes[1, 0]
    ax.plot(x, values["positive_mse"], color=ORANGE, marker="o", label="Upcoming event (y = 1)")
    ax.plot(x, values["negative_mse"], color=BLUE, marker="s", label="No upcoming event (y = 0)")
    decorate(ax, x, "c", "Error by observed outcome", "Mean squared probability error")
    ax.set_ylim(bottom=0.)
    ax.legend(loc="best")

    ax = axes[1, 1]
    ax.plot(x, values["positive_brier_contribution"], color=ORANGE, marker="o", label="Positive-outcome contribution")
    ax.plot(x, values["negative_brier_contribution"], color=BLUE, marker="s", label="Negative-outcome contribution")
    ax.plot(x, values["brier"], color=PURPLE, ls="--", marker="^", label="Total Brier score")
    decorate(ax, x, "d", "Contributions to Brier score", "Contribution to Brier score")
    ax.set_ylim(bottom=0.)
    ax.legend(loc="best")
    fig.text(.10, .027,
             "Path changes use all valid origin–path pairs and the paired zero-diffusion path as reference.\n"
             "Probability errors use common prediction origins with complete 2-s follow-up.\n"
             "Positive and negative contributions include their respective observed outcome frequencies.",
             ha="left", va="bottom", fontsize=8, color="#53616A", linespacing=1.5)
    save(fig, out, "diffusion_risk_mechanism_2s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", "--results", dest="out", required=True, type=Path,
                        help="Directory containing scored CSV files; plots are written there")
    args = parser.parse_args()
    path = args.out / "summary_2s.csv"
    rows = sorted(read_rows(path), key=lambda r: float(r["lambda"]))
    x = np.array([float(row["lambda"]) for row in rows])
    if len(x) != len(set(x)) or not np.any(x == 1.) or not np.any(x == 0.):
        raise ValueError("Summary must have unique diffusion multipliers including 0 and 1")
    if any(abs(float(row["horizon_s"]) - 2.) > 1e-9 for row in rows):
        raise ValueError("Main figures require the 2-s event target")
    fields = ("event_coverage", "alarms_per_normal_minute", "unmatched_per_normal_minute", "brier",
              "median_lead_s", "mean_risk_change_vs_lambda_1", "mean_abs_risk_change_vs_lambda_1",
              "creation_fraction_vs_zero", "prevention_fraction_vs_zero", "mean_risk_change_vs_zero",
              "positive_mse", "negative_mse", "positive_brier_contribution", "negative_brier_contribution")
    values = {field: np.array([number(row, field) for row in rows]) for field in fields}
    for field, value in values.items():
        if field != "median_lead_s" and not np.isfinite(value).all():
            raise ValueError(f"Cannot draw a nonfinite {field}")
    net = values["creation_fraction_vs_zero"] - values["prevention_fraction_vs_zero"]
    np.testing.assert_allclose(net, values["mean_risk_change_vs_zero"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(values["positive_brier_contribution"] + values["negative_brier_contribution"],
                               values["brier"], rtol=0, atol=1e-12)
    paired_path = args.out / "paired_counts_by_record.csv"
    paired = read_rows(paired_path)
    for row in rows:
        matches = [r for r in paired if abs(number(r, "horizon_s") - 2.) < 1e-9
                   and abs(number(r, "lambda_") - number(row, "lambda")) < 1e-9]
        if not matches:
            raise ValueError(f"Missing record-level pairing for lambda={row['lambda']}")
        for field in ("created_vs_zero", "prevented_vs_zero", "valid_vs_zero", "event_zero", "no_event_zero"):
            if sum(int(float(r[field])) for r in matches) != int(float(row[field])):
                raise ValueError(f"Summary and record-level path counts differ: {field}")
    configure()
    sensitivity(args.out, x, values, rows)
    mechanism(args.out, x, values)
    audit = dict(source_sha256={path.name: sha(path), paired_path.name: sha(paired_path)},
                 multipliers=x.tolist(), event_horizon_s=2, no_threshold_or_multiplier_selection=True,
                 mean_risk_change_identity_verified=True, brier_decomposition_verified=True,
                 paired_counts_verified=True,
                 note="Plots display fixed-model sensitivity; lines connect evaluated diffusion multipliers.",
                 outputs=[f"{stem}.{ext}" for stem in ("diffusion_sensitivity_2s", "diffusion_risk_mechanism_2s")
                          for ext in ("pdf", "png", "svg")])
    (args.out / "plot_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("Created six plot files and plot_audit.json from audited CSV inputs", flush=True)


if __name__ == "__main__":
    main()
