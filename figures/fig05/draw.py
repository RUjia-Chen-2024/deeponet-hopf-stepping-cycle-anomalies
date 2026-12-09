"""Draw the two matched radial contrasts from the manuscript, Section 3.3.1.

Run with Python, pandas, NumPy and Matplotlib. The adjacent fig5_radial.csv
also works as a stand-alone plotting input if the original project is absent.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd


from pathlib import Path
import os
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HOPF_FIGURE_DIR", HERE.parent / "generated"))
OUT.mkdir(parents=True, exist_ok=True)

PLOT_DATA = HERE / "fig5_radial.csv"
GROUPS = ["outside", "inside"]
SERIES = [
    # Column, label, horizontal offset, fill, hatch, marker, marker fill.
    ("event_mean", "Event", -.18, "#a74442", "", "o", "white"),
    ("non_event_mean", "Non-event", .18, "#dbe1e5", "//", "s", "#283541"),
]
EDGE = "#354149"


def load_matched_results():
    data = pd.read_csv(PLOT_DATA)
    return data.set_index(["metric", "initial_status"])


def draw():
    data = load_matched_results()
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 9.5, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#69717a",
        "axes.linewidth": 0.65, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 3, "ytick.major.width": 0.6,
        "text.color": "#20282e", "axes.labelcolor": "#20282e",
        "xtick.color": "#20282e", "ytick.color": "#20282e",
        "pdf.fonttype": 42, "svg.fonttype": "none", "hatch.linewidth": .65,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1))
    fig.subplots_adjust(left=.086, right=.985, top=.86, bottom=.25, wspace=.34)
    for ax, metric, title in zip(
        axes, ["sustained", "net_drop"], ["(a)  Sustained radial decay", "(b)  Net radial decrease"]
    ):
        group_data = data.loc[metric].loc[GROUPS]
        ax.set_title(title, loc="left", pad=9)
        ax.grid(axis="y", linewidth=.55, color="#dfe3e5")
        ax.axhline(0, color="#626c73", linewidth=.7)
        for column, label, offset, color, hatch, marker, marker_fill in SERIES:
            values = group_data[column].to_numpy()
            centers = np.arange(len(values)) + offset
            bars = ax.bar(centers, values, width=.32, facecolor=color, edgecolor=EDGE,
                          linewidth=.7, hatch=hatch, label=label)
            # Place the group symbol a fixed distance inside each bar tip.
            for x, value in zip(centers, values):
                inset = ScaledTranslation(0, -np.sign(value) * 5.5 / 72, fig.dpi_scale_trans)
                ax.plot(x, value, marker=marker, markersize=4.4, markerfacecolor=marker_fill,
                        markeredgecolor="white", markeredgewidth=.65, linestyle="none",
                        transform=ax.transData + inset)
            labels = [f"{value:.2f}%" if metric == "sustained" else f"{value:.3f}".replace("-", "−")
                      for value in values]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
        ax.set_xticks([0, 1], ["Initially outside", "Initially inside"])
        ax.tick_params(axis="x", pad=5)
        ax.set_xlim(-.52, 1.52)
    axes[0].set(ylabel="Paths with sustained decay (%)", ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    axes[1].set(ylabel=r"Mean $r(0)-r(c^{-})$", ylim=(-.2, .55), yticks=[-.2, 0, .2, .4])
    handles, labels = [], []
    for _, label, _, color, hatch, marker, marker_fill in SERIES:
        swatch = Patch(facecolor=color, edgecolor=EDGE, hatch=hatch, linewidth=.7)
        symbol = Line2D([], [], linestyle="none", marker=marker, markersize=4.4,
                        markerfacecolor=marker_fill, markeredgecolor="white", markeredgewidth=.65)
        handles.append((swatch, symbol))
        labels.append(label)
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=1)}, loc="lower center",
               bbox_to_anchor=(.5, .018), frameon=False, ncol=2, handlelength=1.85,
               handletextpad=.5, columnspacing=2.0)
    for extension in ["pdf", "svg", "png"]:
        fig.savefig(OUT / f"fig5_radial.{extension}", dpi=360, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
