from pathlib import Path
import os
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HOPF_FIGURE_DIR", HERE.parent / "generated"))
OUT.mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
NORMAL_EXPOSURE_S = 399.05
TOTAL_EVENTS = 90
SCORED_ORIGINS = 7888
INK = "#232e37"
MUTED = "#52616b"
GRID = "#dce2e6"
COLORS = ("#315b76", "#586f66", "#9a582b", "#775f85")
MARKS = ("o", "s", "^", "D")
METHODS = (
    ("DeepONet–Hopf (bistable)", "Bistable DeepONet–Hopf", "Bistable Hopf", "DeepONet–Hopf"),
    ("Independently trained monostable Hopf", "Independently fitted monostable", "Monostable Hopf", None),
    ("Inter-peak survival", "Inter-peak survival", "Inter-peak survival", "Inter-peak survival"),
    ("Direct risk MLP", "Direct-risk MLP", "Direct-risk MLP", "Direct risk MLP"),
)


def mark(ax, rate, covered, color, marker):
    ax.scatter(rate, covered, s=73, marker=marker, facecolor=color, edgecolor="white", linewidth=.8, zorder=4)


def warning_panel(ax, tests):
    offsets = [(7, -9, "left"), (-8, 8, "right"), (7, -6, "left"), (7, 3, "left")]
    for row, color, shape, (dx, dy, align) in zip(tests.itertuples(), COLORS, MARKS, offsets):
        mark(ax, row.test_rate, row.covered, color, shape)
        ax.annotate(f"{row.covered}/90", (row.test_rate, row.covered), xytext=(dx, dy), textcoords="offset points",
                    ha=align, va="center", color=color, fontsize=10.6)
    ax.set(xlabel="Test alarms per reference-normal minute", ylabel="Events covered (out of 90)",
           xlim=(0, 34), ylim=(0, 98), xticks=[0, 10, 20, 30], yticks=[0, 30, 60, 90])
    ax.set_title("(a) Common 0.80 threshold", loc="left")


def brier_panel(ax, tests, benchmark):
    positions = np.arange(4)[::-1]
    ax.axvline(benchmark, color=MUTED, ls=(0, (3, 3)), lw=1.0, zorder=1)
    for row, color, shape, y in zip(tests.itertuples(), COLORS, MARKS, positions):
        mark(ax, row.brier, y, color, shape)
        ax.annotate(f"{row.brier:.4f}", (row.brier, y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=10.8, color=color)
    ax.text(benchmark, 3.36, f"{benchmark:.4f} benchmark", ha="center", va="center", fontsize=9.8, color=MUTED,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.4})
    ax.set(xlabel="Brier score", xlim=(.202, .270), ylim=(-.57, 3.56),
           xticks=[.21, .22, .23, .24, .25, .26], yticks=positions,
           yticklabels=[entry[2] for entry in METHODS])
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.set_title("(b) Retrospective probability error", loc="left")


def reliability_panel(ax, binned):
    ax.plot([0, 1], [0, 1], ls=(0, (3, 3)), lw=.85, color="#849199", zorder=1)
    for points, color, marker, label in zip(binned, (COLORS[0], COLORS[3]), ("o", "D"),
                                            ("Retrospective target", "Forecast-conditioned target")):
        ax.plot(points.mean_probability, points.observed_frequency, color=color, lw=.8, alpha=.73)
        ax.scatter(points.mean_probability, points.observed_frequency, s=points.n*.041, facecolor="none",
                   edgecolor=color, linewidth=1.08, marker=marker, label=label, zorder=4)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed event fraction",
           xlim=(-.06, 1.05), ylim=(-.04, 1.04), xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
    ax.set_title("(c) Bistable model reliability", loc="left")
    ax.legend(loc="upper left", fontsize=10.2, markerscale=.62, borderpad=.4)

def main():
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12,
                        "axes.titlesize": 15, "axes.titleweight": "bold", "axes.spines.right": False,
                        "axes.spines.top": False, "axes.axisbelow": True, "axes.linewidth": .70,
                        "axes.labelcolor": INK, "axes.edgecolor": "#77858b", "text.color": INK,
                        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
                        "savefig.facecolor": "white"})
    rows = pd.read_csv(HERE / "comparison.csv").set_index("model")
    tests = rows.loc[[name for name,*_ in METHODS]].rename(columns={"alarms_per_normal_minute":"test_rate"})
    benchmark = rows.loc["Constant 0.5","brier"]
    bins = pd.read_csv(HERE / "reliability.csv")
    binned = [bins[bins.target.eq(t)].sort_values("lower") for t in ["offline_reference","same_target"]]
    assert all(points.n.sum() == 7888 for points in binned)
    fig = plt.figure(figsize=(10.6, 4.15), facecolor="white")
    fig.text(.030, .935, "Early-warning performance and probability reliability", fontsize=21, fontweight="bold")
    fig.text(.031, .886, "2-s event window   ·   90 reference events   ·   399.05 s of reference-normal test time",
             fontsize=11.7, color=MUTED)
    symbols = [Line2D([], [], color=color, marker=shape, linestyle="none", markersize=8.2, label=entry[1])
               for entry, color, shape in zip(METHODS, COLORS, MARKS)]
    fig.legend(handles=symbols, ncol=4, loc="upper left", bbox_to_anchor=(.027, .864), fontsize=11.6,
               columnspacing=1.35, handletextpad=.27, borderpad=.35)

    a = fig.add_axes([.065, .245, .248, .472])
    b = fig.add_axes([.428, .245, .219, .472])
    c = fig.add_axes([.731, .245, .244, .472])

    warning_panel(a, tests)
    a.set(xlabel="Alarms per reference-normal minute", ylabel="Events covered (of 90)")

    brier_panel(b, tests, benchmark)
    b.set_title("(b) Retrospective Brier score", loc="left")
    b.set_yticklabels(["Bistable", "Monostable", "Survival", "Direct-risk MLP"], fontsize=11.4)

    reliability_panel(c, binned)
    c.set_title("(c) Bistable model reliability", loc="left")
    c.legend(loc="upper left", fontsize=10.5, markerscale=.62, borderpad=.38)

    for axis in (a, c):
        axis.grid(color=GRID, linewidth=.56)
    b.grid(axis="x", color=GRID, linewidth=.56)
    fig.text(.031, .103, "Dashed benchmark in (b): constant forecast of 0.5.", fontsize=10.8, color=MUTED)
    fig.text(.031, .055, "Both series in (c) use the same 7,888 forecasts. Marker area is proportional to the bin count.",
             fontsize=10.8, color=MUTED)
    fig.savefig(OUT / "fig09_warning.pdf")
    plt.close(fig)
if __name__ == "__main__":
    main()
