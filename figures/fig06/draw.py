"""Draw Figure 6 from the included six rows or refresh them from the study.

python fig6_landmark.py
python fig6_landmark.py --results ../FOG_final_fit2s/mechanisms/results

In panel (a) and panel (b) only origins containing both decay groups among
event-free paths enter the contrast. Path outcomes are first averaged within
each exposure group at a common origin. Origins are averaged within a record,
records within a participant, and participants within an initial-position stratum.
The event window is (landmark, 2 s], and sustained decay is assessed strictly
before the landmark. Intervals come from the original participant bootstrap.
"""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


from pathlib import Path
import os
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HOPF_FIGURE_DIR", HERE.parent / "generated"))
OUT.mkdir(parents=True, exist_ok=True)

TABLE = HERE / "fig6_landmark_data.csv"
COLOURS = {"inside": "#315e80", "outside": "#755022"}
FILLS = {"inside": "#315e80", "outside": "#f4e5c9"}
HATCHES = {"inside": "", "outside": "///"}
MARKERS = {"inside": "o", "outside": "s"}
KEYS = ["initial_status", "landmark_s"]
RISKS = ["unexposed_risk", "exposed_risk"]


def extract(results):
    def subset(name):
        data = pd.read_csv(results / name)
        return data.loc[(data.exposure == "sustained") &
                        (data.initial_status.isin(COLOURS))].copy()

    origins = subset("landmark_origin_metrics.csv")
    origins = origins.loc[(origins.exposed_n > 0) & (origins.unexposed_n > 0)].copy()
    if origins.duplicated(KEYS + ["record", "origin_index"]).any():
        raise ValueError("Duplicate origins within a landmark and stratum")
    for group in ("exposed", "unexposed"):
        origins[group + "_risk"] = origins[group + "_events"] / origins[group + "_n"]
    record = origins.groupby(KEYS + ["participant", "record"])[RISKS].mean()
    participant = record.groupby(KEYS + ["participant"])[RISKS].mean()
    means = participant.groupby(KEYS)[RISKS].mean().reset_index()
    counts = origins.groupby(KEYS, as_index=False).agg(
        matched_origins=("origin_index", "count"),
        records=("record", "nunique"), participants=("participant", "nunique"),
        unexposed_paths=("unexposed_n", "sum"), unexposed_events=("unexposed_events", "sum"),
        exposed_paths=("exposed_n", "sum"), exposed_events=("exposed_events", "sum"),
    )
    intervals = subset("landmark_matched_intervals.csv")
    frame = (means.merge(counts, on=KEYS, validate="one_to_one")
             .merge(intervals[KEYS + ["participants", "estimate", "lower_95", "upper_95",
                                      "bootstrap_samples"]],
                    on=KEYS + ["participants"], validate="one_to_one"))
    if len(frame) != 6 or set(frame.landmark_s) != {.25, .5, 1.}:
        raise ValueError("Incomplete landmark series")
    np.testing.assert_allclose(frame.exposed_risk - frame.unexposed_risk, frame.estimate, atol=1e-12)
    original = subset("landmark_paired_summary.csv").set_index(KEYS).sort_index()
    checked = frame.set_index(KEYS).sort_index()
    np.testing.assert_allclose(checked, original[checked.columns], atol=1e-12)
    frame.to_csv(TABLE, index=False, float_format="%.15g")
    return frame


def draw(data):
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .65, "axes.edgecolor": "#606871", "axes.axisbelow": True,
        "text.color": "#222931", "axes.labelcolor": "#222931",
        "pdf.fonttype": 42, "svg.fonttype": "none", "hatch.linewidth": .65,
    })
    fig, (risk, diff) = plt.subplots(1, 2, figsize=(7.1, 3.1))
    fig.subplots_adjust(left=.085, right=.985, bottom=.285, top=.88, wspace=.32)
    risk.set_title("(a) Subsequent event probability", pad=8)
    diff.set_title("(b) Landmark risk difference", pad=8)
    for ax in (risk, diff):
        ax.grid(axis="y", color="#dce1e4", lw=.55)
        ax.tick_params(direction="out", length=3, width=.6, pad=3)
    at_half_second = data.loc[data.landmark_s == .5].set_index("initial_status")
    for status, offset in (("inside", -.165), ("outside", .165)):
        values = 100 * at_half_second.loc[status, RISKS].astype(float).to_numpy()
        bars = risk.bar(np.arange(2) + offset, values, width=.29, facecolor=FILLS[status],
                        edgecolor=COLOURS[status], hatch=HATCHES[status], lw=.85)
        risk.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=2, fontsize=9)
        rows = data.loc[data.initial_status == status].sort_values("landmark_s")
        estimate = 100 * rows.estimate
        diff.errorbar(rows.landmark_s + np.sign(offset)*.018, estimate,
                      yerr=[estimate - 100*rows.lower_95, 100*rows.upper_95 - estimate],
                      fmt=MARKERS[status], ms=6, capsize=3, elinewidth=1.2,
                      markerfacecolor=FILLS[status], markeredgewidth=1.15,
                      color=COLOURS[status], zorder=3)
    risk.set(xticks=[0, 1], xticklabels=["No early decay", "Early decay"],
             xlabel="Decay status at 0.5 s", ylabel="Event probability by 2 s (%)",
             yticks=[0, 10, 20, 30, 40, 50], ylim=(0, 56), xlim=(-.51, 1.51))
    diff.set(xlabel="Landmark time (s)", ylabel="Risk difference (percentage points)",
             xticks=[.25, .5, 1.], xticklabels=["0.25", "0.50", "1.00"],
             xlim=(.13, 1.12), yticks=[0, 10, 20, 30], ylim=(-1, 31))
    diff.axhline(0, color="#80868a", linewidth=.65)
    handles = [
        (Patch(facecolor=FILLS[s], edgecolor=c, hatch=HATCHES[s], lw=.85),
         Line2D([], [], ls="none", marker=MARKERS[s], ms=6, color=c,
                markerfacecolor=FILLS[s], markeredgewidth=1.15))
        for s,c in COLOURS.items()
    ]
    fig.legend(handles, ["Initially "+s for s in COLOURS], loc="lower center",
               bbox_to_anchor=(.5, .015), frameon=False, ncol=2, handlelength=2.75,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.35)},
               handletextpad=.5, columnspacing=2.1)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"fig6_landmark.{extension}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Re-extract the plot table from the original per-origin counts")
    args = parser.parse_args()
    draw(extract(args.results) if args.results else pd.read_csv(TABLE))
