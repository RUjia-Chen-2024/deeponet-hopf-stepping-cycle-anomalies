"""Draw Figure 11 from the final cohort summary and the verified prefix replay."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from pathlib import Path
import os
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HOPF_FIGURE_DIR", HERE.parent / "generated"))
OUT.mkdir(parents=True, exist_ok=True)

BLUE, RUST, INK = "#356486", "#A84F3E", "#202B36"
MUTED, GRID, PALE = "#536574", "#DFE5E8", "#E6EDF1"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 9.5,
                     "ytick.labelsize": 9.5, "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": .65, "svg.fonttype": "none", "pdf.fonttype": 42,
                     "hatch.linewidth": .5, "savefig.facecolor": "white"})


def fetch_data():
    import pandas as pd
    windows = pd.read_csv(HERE / "window_policy_summary.csv")
    horizons = pd.read_csv(HERE / "horizon_summary.csv")
    normal = windows[windows.policy.eq("normal_only")].sort_values("h")
    return normal.to_dict("records"), horizons.to_dict("records"), windows[windows.h.eq(2)].to_dict("records")


def heading(fig, x, y, label, subtitle):
    fig.text(x, y, label, va="top", fontsize=13, fontweight="bold")
    fig.text(x, y-.047, subtitle, va="top", color=MUTED, fontsize=10)


def graph(fig, rect, n, ylabel):
    ax = fig.add_axes(rect)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.set(xlim=(-.62, n-.38), ylabel=ylabel)
    ax.tick_params(length=3, width=.65)
    ax.grid(axis="y", color=GRID, lw=.65)
    ax.set_axisbelow(True)
    return ax


def under_axis(ax, rows):
    for i, (label, values) in enumerate(rows):
        y = -.36-i*.155
        ax.text(-.02, y, label, transform=ax.transAxes, ha="right", va="center", color=MUTED, fontsize=9)
        for x, val in enumerate(values):
            ax.text(x, y, val, transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=9.5)


def plot():
    windows, horizons, policies = fetch_data()
    fig = plt.figure(figsize=(8, 5.8))
    heading(fig, .045, .985, "(a) Event-window sensitivity", "Fixed 5-s trajectory")
    heading(fig, .548, .985, "(b) Trajectory truncation", "Fixed 5-s coefficient schedule and 2-s event window")

    a = graph(fig, [.121, .57, .328, .238], 4, "Number of alarms")
    x = np.arange(4)
    base = np.zeros(4)
    styles = (("matched","Matched",BLUE,BLUE,""), ("unmatched","Unmatched",PALE,MUTED,"///"),
              ("censored","Censored","white",INK,"xx"))
    for key, label, color, edge, hatch in styles:
        y = [r[key] for r in windows]
        a.bar(x, y, bottom=base, width=.56, color=color, edgecolor=edge, hatch=hatch, lw=.65)
        base += y
    for pos, r in enumerate(windows):
        a.annotate(str(r["alarms"]), (pos, r["alarms"]), ha="center", va="bottom",
                   xytext=(0, 2), textcoords="offset points", fontsize=10)
    a.set(ylim=(0, 276), yticks=(0,100,200), xticks=x, xticklabels=[r["h"] for r in windows],
          xlabel=r"Event window $h$ (s)")
    handles = [Patch(facecolor=c, edgecolor=e, hatch=h, label=lab, lw=.65) for _,lab,c,e,h in styles]
    a.legend(handles=handles, loc="lower center", bbox_to_anchor=(.48,1.04), ncol=3,
             frameon=False, fontsize=8.6, columnspacing=.85, handlelength=1.05, handletextpad=.35)
    under_axis(a, [("Covered", [f'{r["covered"]}/90' for r in windows]),
                   ("Median lead (s)", [f'{r["median_lead_s"]:.3f}' for r in windows])])

    b = graph(fig, [.647, .57, .313, .238], 3, "Changed path outcomes (%)")
    x = np.arange(3)
    y = [r["changed_path_percent"] for r in horizons]
    peak = max(y)
    upper = max(.1, np.ceil(peak * 1.3 * 10)/10)
    for i, r in enumerate(horizons):
        b.plot([i,i], [0,y[i]], color=BLUE, lw=1.35)
        b.plot(i, y[i], marker="o" if i != 2 else "D", ms=5,
               markerfacecolor=BLUE if i != 2 else "white", markeredgecolor=BLUE, clip_on=False)
        label = f'{y[i]:.3f}%' if y[i] else "0%"
        b.annotate(label, (i,y[i]), ha="center", va="bottom", xytext=(0,6), textcoords="offset points")
    b.set(xticks=x, xticklabels=[str(r["H"]) for r in horizons], ylim=(0,upper),
          xlabel=r"Available trajectory length $H$ (s)")
    b.text(.99, 1.065, f'Relative to 5 s across {horizons[-1]["paths"]:,} paired paths', ha="right", va="bottom",
           transform=b.transAxes, fontsize=9, color=MUTED)
    under_axis(b, [("Alarms", [str(r["alarms"]) for r in horizons]),
                   ("Brier", [f'{r["brier"]:.4f}' for r in horizons])])
    if len({(r["covered"], r["reference_events"], r["median_lead_s"]) for r in horizons}) == 1:
        r = horizons[0]
        b.text(.44, -.69, f'Each prefix covered {r["covered"]}/{r["reference_events"]} events (median lead {r["median_lead_s"]:.3f} s).',
               transform=b.transAxes, ha="center", va="center", color=MUTED, fontsize=9)

    fig.text(.045, .368, "(c) Reference-normal versus continuous operation", fontsize=13, fontweight="bold", va="top")
    fig.text(.045, .321, r"Same test records and random seed, $H=5$ s and $h=2$ s",
             color=MUTED, fontsize=10, va="top")
    c = fig.add_axes([.045,.055,.915,.22], xlim=(0,1), ylim=(0,1), frame_on=False)
    c.axis("off")
    positions = [.004,.318,.493,.665,.795,.94]
    labels = ["Evaluation policy","Forecast origins","Exposure (s)","Covered","Alarms","Unmatched"]
    for j,(pos,label) in enumerate(zip(positions,labels)):
        c.text(pos,.86,label,ha="left" if j==0 else "center",va="center",fontweight="bold",fontsize=10)
    for yline, width in ((.69,.9),(.35,.45),(.025,.9)):
        c.plot([0,1],[yline,yline],color=GRID if width<.8 else MUTED,lw=width)
    for i,r in enumerate(policies):
        values = ["Reference-normal" if r["policy"] == "normal_only" else "Continuous",
                  f'{r["origins"]:,}', f'{r["exposure_s"]:.2f}', f'{r["covered"]}/{r["references"]}',
                  str(r["alarms"]), str(r["unmatched"])]
        for j,(pos,value) in enumerate(zip(positions,values)):
            c.text(pos,.52-i*.335,value,ha="left" if j==0 else "center",va="center",fontsize=11)
    for ext in ("pdf","svg","png"):
        fig.savefig(OUT / f"fig11_warning_sensitivity.{ext}", dpi=450, transparent=False)
    plt.close(fig)


if __name__ == "__main__":
    plot()
