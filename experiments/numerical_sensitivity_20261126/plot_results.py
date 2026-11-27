"""Render the paired 2-s numerical sensitivity results as a paper figure."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


COARSE_128 = "step_001_m128"
FINE_128 = "step_00025_m128"
COARSE_512 = "step_001_m512"

STEP = (COARSE_128, "step_0005_m128", FINE_128)
MONTE_CARLO = ("step_001_m64", COARSE_128, "step_001_m256", COARSE_512)
CONFIG_SETTINGS = {
    COARSE_128: (.01, 128),
    "step_0005_m128": (.005, 128),
    FINE_128: (.0025, 128),
    "step_001_m64": (.01, 64),
    "step_001_m256": (.01, 256),
    COARSE_512: (.01, 512),
}

BLUE = "#366F9C"
TEAL = "#2B7A76"
BRONZE = "#A96539"
INK = "#26343D"
MID = "#53646E"
AXIS = "#7F8B93"
GRID = "#E6EBEE"
PANEL_TITLES = ("Event coverage", "Alarm burden", "Probability error", "Risk discrepancy")
Y_LABELS = ("Reference events covered (%)", "Alarms / normal min", "Brier score", "Risk MAE (pp)")


def indexed_csv(path, key):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            identity = key(row)
            if identity in records:
                raise ValueError(f"Duplicate result {identity!r} in {path.name}")
            records[identity] = row
    return records


def load_results(folder):
    summary = indexed_csv(folder / "summary_2s.csv", lambda row: row["config"])
    comparisons = indexed_csv(
        folder / "comparisons_2s.csv",
        lambda row: (row["experiment"], row["config"], row["reference_config"]),
    )
    if set(summary) != set(CONFIG_SETTINGS):
        raise ValueError("The summaries must contain the six expected configurations once each")
    results = []
    for experiment, configs, reference in (("step", STEP, FINE_128), ("mc", MONTE_CARLO, COARSE_512)):
        values = []
        for config in configs:
            summary_row = summary[config]
            comparison_row = comparisons[(experiment, config, reference)]
            step_s, paths = CONFIG_SETTINGS[config]
            if (float(summary_row["step_s"]), int(summary_row["paths"])) != (step_s, paths):
                raise ValueError(f"Numerical settings disagree with configuration {config}")
            if float(summary_row["horizon_s"]) != 2:
                raise ValueError(f"Expected 2-s results for {config}")
            covered = int(summary_row["covered"])
            events = int(summary_row["reference_events"])
            fraction = float(summary_row["event_coverage"])
            if events != 91 or not 0 <= covered <= events or not np.isclose(fraction, covered / events):
                raise ValueError(f"Event counts disagree with coverage for {config}")
            alarm_rate = float(summary_row["alarms_per_normal_minute"])
            brier = float(summary_row["brier"])
            risk_mae = float(comparison_row["risk_mae"])
            if not (np.isfinite(alarm_rate) and alarm_rate >= 0 and 0 <= brier <= 1 and 0 <= risk_mae <= 1):
                raise ValueError(f"Invalid score for {config}")
            if config == reference and not np.isclose(risk_mae, 0, atol=1e-12, rtol=0):
                raise ValueError(f"Reference configuration {config} must have zero risk MAE")
            values.append((100 * fraction, alarm_rate, brier, 100 * risk_mae))
        results.append(np.asarray(values))
    return results


def shared_limits(series, metric):
    low, high = np.min(series), np.max(series)
    span = high - low
    if metric == 0:
        margin = max(2., .2 * span)
        return max(0., low - margin), min(100., high + margin)
    if metric == 1:
        return 0., max(1., high * 1.15)
    if metric == 2:
        margin = max(.005, .18 * span)
        return max(0., low - margin), min(1., high + margin)
    return 0., max(.05, high * 1.18)


def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.labelcolor": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": .65,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": .65,
        "ytick.major.width": .65,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })


def panel(ax, values, metric, label, x_labels, x_title, original, color, limits):
    x = np.arange(len(x_labels))
    ax.axvline(original, lw=1.15, ls=(0, (4, 3)), color=BLUE, alpha=.78, zorder=1)
    ax.plot(x, values, color=color, lw=1.7, zorder=2)
    ax.scatter(x, values, s=25, color=color, edgecolor="white", linewidth=.65, zorder=3)
    ax.scatter([original], [values[original]], s=42, color=BLUE,
               edgecolor="white", linewidth=.8, zorder=4)
    ax.set_title(f"{label}  {PANEL_TITLES[metric]}", loc="left", pad=8, fontsize=10, color=INK)
    ax.set_xticks(x, x_labels)
    ax.set_xlabel(x_title, labelpad=5)
    ax.set_ylabel(Y_LABELS[metric], labelpad=7)
    ax.set_xlim(-.27, len(x) - .73)
    ax.set_ylim(*limits)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=.7)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.spines[["top", "right"]].set_visible(False)


def plot(folder, datasets):
    configure()
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.8))
    fig.subplots_adjust(left=.072, right=.994, top=.790, bottom=.174, wspace=.52, hspace=.94)
    fig.text(.072, .966, "Numerical sensitivity of path-event probability estimation",
             fontsize=16, color=INK, ha="left", va="top")
    fig.text(.072, .908, "Fixed checkpoints  |  21 records  |  91 reference events",
             fontsize=9, color=MID, ha="left", va="top")
    fig.text(.072, .854, "Integration step  ·  128 paired paths", fontsize=10, color=TEAL,
             ha="left", va="top", weight="bold")
    fig.text(.072, .473, "Monte Carlo ensemble size  ·  0.01 s integration step", fontsize=10,
             color=BRONZE, ha="left", va="top", weight="bold")
    limits = [shared_limits(np.concatenate(datasets)[:, metric], metric) for metric in range(4)]
    row_style = (
        (["0.01", "0.005", "0.0025"], "Integration step (s)", 0, TEAL),
        (["64", "128", "256", "512"], "Paths in the ensemble", 1, BRONZE),
    )
    for row, (data, style) in enumerate(zip(datasets, row_style)):
        for metric in range(4):
            panel(axes[row, metric], data[:, metric], metric, "abcdefgh"[4 * row + metric],
                  *style, limits[metric])
    fig.text(.072, .068,
             "Blue markers and dashed lines identify the shared 0.01-s / 128-path configuration. "
             "All paths span 5 s with peak detection at 100 Hz.",
             fontsize=8.3, color=MID, ha="left", va="top")
    fig.text(.072, .039,
             "The event window is 2 s. Risk MAE is relative to the 0.0025-s step "
             "(top) or 512 paths (bottom). pp, percentage points.",
             fontsize=8.3, color=MID, ha="left", va="top")
    for suffix in ("pdf", "png"):
        fig.savefig(folder / f"numerical_sensitivity_2s.{suffix}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    folder = parser.parse_args().out
    plot(folder, load_results(folder))
    print("Wrote numerical_sensitivity_2s.pdf and numerical_sensitivity_2s.png")


if __name__ == "__main__":
    main()
