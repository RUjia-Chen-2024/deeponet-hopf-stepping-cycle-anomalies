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
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D
INK, MUTED, GRID = "#202933", "#52626f", "#dde3e7"
STEEL, BLUE_FILL = "#576e80", "#e9eef2"
RED, RED_FILL = "#a34b4c", "#f5e5e4"
STYLES = {
    "full": ("#7a858e","#5a636a","solid"),
    "fixed_amplitude": (BLUE_FILL,STEEL,"dots"),
    "deterministic_phase": (BLUE_FILL,STEEL,"up"),
    "fixed_amplitude_phase": (BLUE_FILL,STEEL,"cross"),
    "monostable": (BLUE_FILL,STEEL,"lines"),
    "no_diffusion": (RED_FILL,RED,"down"),
}
Y = np.array([5.60,4.58,3.56,2.54,1.52,.25])
YMIN, YMAX, BAR = -.25, 6.10, .57


def bar_texture(ax, value, y, xmax, style, color):
    """Draw vector fill marks in point units so all four panels share one pattern scale."""
    if style == "solid":
        return
    fig = ax.figure
    axes_position = ax.get_position()
    x_unit = xmax / (72*fig.get_figwidth()*axes_position.width)
    y_unit = (YMAX-YMIN) / (72*fig.get_figheight()*axes_position.height)
    w, h = value / x_unit, BAR / y_unit
    transform = Affine2D().scale(x_unit,y_unit).translate(0,y-BAR/2) + ax.transData
    if style == "dots":
        dots = [MplPath.circle((xx,yy),.65) for j,yy in enumerate((h*.28,h*.72))
                for xx in np.arange(2.2+j*2.5,w-.9,5.0)]
        geometry = MplPath.make_compound_path(*dots)
        ax.add_patch(PathPatch(geometry,transform=transform,facecolor=color,
                               edgecolor="none",zorder=2.2))
        return
    segments = []
    if style == "lines":
        segments = [((0,yy),(w,yy)) for yy in [h*.25,h*.5,h*.75]]
    else:
        for x in np.arange(-h,w,7):
            x0,x1=max(0,x),min(w,x+h)
            if x0 >= x1:
                continue
            y0,y1=x0-x,x1-x
            if style in ("up","cross"):
                segments.append(((x0,y0),(x1,y1)))
            if style in ("down","cross"):
                segments.append(((x0,h-y0),(x1,h-y1)))
    geometry = MplPath.make_compound_path(*(MplPath(pair) for pair in segments))
    ax.add_patch(PathPatch(geometry,transform=transform,facecolor="none",
                           edgecolor=color,linewidth=.55,capstyle="butt",zorder=2.2))
CONDITIONS = (
    ("DeepONet–Hopf (bistable)", "full", "Full bistable model"),
    ("Fixed amplitude", "fixed_amplitude", "Fixed amplitude"),
    ("Deterministic phase", "deterministic_phase", "Deterministic phase"),
    (
        "Fixed amplitude and deterministic phase",
        "fixed_amplitude_phase",
        "Fixed amplitude and\ndeterministic phase",
    ),
    ("Monostable radial replacement", "monostable", "Monostable radial replacement"),
    ("Zero process diffusion", "no_diffusion", "Zero process diffusion"),
)


def draw_panel(ax, rows, metric, title, xmax, ticks, precision, show_labels):
    ax.set(xlim=(0, xmax), ylim=(YMIN, YMAX), xticks=ticks, yticks=Y)
    ax.set_yticklabels([label if show_labels else "" for _, _, label in CONDITIONS])
    decimal_places = 2 if metric == "brier" else 0
    ax.set_xticklabels([f"{tick:.{decimal_places}f}" for tick in ticks])
    ax.tick_params(axis="y", length=0, pad=8, labelsize=12)
    ax.tick_params(axis="x", length=3, pad=4, labelsize=11)
    ax.set_title(title, loc="left", fontsize=14.5, fontweight="bold", pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.6)

    for (name, style, _), center in zip(CONDITIONS, Y):
        value = float(rows[name][metric])
        face, edge, pattern = STYLES[style]
        ax.barh(center, value, height=BAR, facecolor=face, edgecolor=edge, linewidth=0.8)
        bar_texture(ax, value, center, xmax, pattern, edge)
        ax.annotate(
            format(value, precision),
            (value, center),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=11.5,
            color=INK,
        )

PLUM = "#775f85"
BLUE = "#315b76"
def force_panel(axis, errors):
    methods = ["Bistable", "Monostable", "Persistence"]
    positions = np.arange(3)[::-1]
    for index, marker, color, metric in [(0, "o", BLUE, "MAE"), (1, "s", PLUM, "RMSE")]:
        values = errors[:, index]
        axis.scatter(values, positions, s=38, marker=marker, color=color, label=metric, zorder=3)
        for value, y in zip(values, positions):
            axis.annotate(f"{value:.3f}", (value, y), xytext=(5, 0), textcoords="offset points", color=color,
                          va="center", fontsize=10.9)
    axis.set(xlim=(20, 65.5), xticks=[20, 30, 40, 50, 60], ylim=(-.45, 2.80), yticks=positions, yticklabels=methods,
             xlabel="Five-second force error (native units)")
    axis.set_title("(c) Force prediction error", loc="left", fontsize=14.5, fontweight="bold", pad=9)
    axis.tick_params(axis="y", length=0, pad=7)
    axis.grid(axis="x", lw=.56, color=GRID)
    axis.legend(loc="upper right", ncols=2, fontsize=10.6, columnspacing=1.0, handletextpad=.24, borderpad=.35)

def controls():
    rows = pd.read_csv(HERE / "controls.csv").set_index("model").to_dict("index")
    force = pd.read_csv(HERE / "force.csv").set_index("model")
    errors = np.vstack([force[["MAE","RMSE"]].to_numpy(),
                        force.loc["bistable",["persistence_MAE","persistence_RMSE"]].to_numpy()])
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11.7,
                         "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
                         "axes.linewidth": .65, "axes.edgecolor": "#89949c", "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "legend.frameon": False})
    figure = plt.figure(figsize=(9.8, 5.55), facecolor="white")
    figure.text(.033, .951, "Effects of radial structure and process diffusion", fontsize=20, fontweight="bold")
    figure.text(.034, .900, "Fixed-checkpoint replays (a,b)   ·   Independently fitted model comparison (c)",
                fontsize=11.2, color=MUTED)
    a = figure.add_axes([.262, .500, .321, .323])
    b = figure.add_axes([.636, .500, .337, .323])
    c = figure.add_axes([.262, .119, .711, .254])
    draw_panel(a, rows, "brier", "(a) Retrospective Brier score", .35, [0, .10, .20, .30], ".4f", True)
    draw_panel(b, rows, "unmatched", "(b) Unmatched alarms", 205, [0, 50, 100, 150, 200], ".0f", False)
    force_panel(c, errors)
    figure.savefig(OUT / "fig08_controls.pdf", facecolor="white")
    plt.close(figure)

if __name__ == "__main__":
    controls()
