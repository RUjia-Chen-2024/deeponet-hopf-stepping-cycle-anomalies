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
import style

def plot_final_figure(layout, points, means, contrasts):
    layout.rows = means.rename(columns={"beta0": "beta", "r0": "initial_radius", "ru": "reference_radius",
                                        "d": "relative_distance", "inner": "inside_percent"}).to_dict("records")
    for row in layout.rows:
        row["inside_percent"] *= 100
    layout.contrasts = {f"delta_{key}": contrasts.loc[key].to_dict() for key in ["r0", "ru", "d"]}
    summary = means[["beta0", "r0"]].to_numpy(float)
    detail = "60 sampled origins per stage" if len(points) else "stage means only in panel (a)"
    figure = layout.canvas("Dynamical characteristics across stepping stages",
                           f"20 records from 6 participants · {detail}")

    a = layout.panel(figure, "a", "Initial amplitude and radial coefficient", (.106, .587, .373, .221))
    layout.joint_scatter(a, points, summary)
    layout.stage_key(a, (.5, -.41), size=8.2, show_mean=True)
    a.annotate("rᵤ = √(−β₀)", xy=(-.14, np.sqrt(.14)), xytext=(-.025, .82),
               ha="right", va="center", fontsize=8.7, color=layout.INK, zorder=6,
               arrowprops=dict(arrowstyle="-", color=layout.INK, lw=.6, shrinkA=2, shrinkB=1),
               bbox=dict(facecolor="white", edgecolor="none", alpha=.90, pad=.7))

    b = layout.panel(figure, "b", "Latent and reference radii", (.594, .565, .365, .243))
    layout.stage_axis(b, "Radius", (0, 1.29), [0, .25, .5, .75, 1])
    initial = means.r0.to_numpy(float)
    reference = means.ru.to_numpy(float)
    b.axhline(1, color="#7e918b", ls=(0, (2.5, 3)), lw=.8)
    b.vlines(layout.X, initial, reference, colors="#c3c9cc", lw=2.0)
    for radii, color, style, marker, name in [
        (initial, layout.BLUE, "-", "o", "Initial r₀"),
        (reference, layout.OCHRE, "--", "s", "Reference rᵤ"),
    ]:
        b.plot(layout.X, radii, color=color, ls=style, marker=marker, ms=5.1, lw=1.5, label=name)
        for x, y in zip(layout.X, radii):
            above = (radii is initial) == (x == 0)
            b.annotate(layout.label(y), (x, y), xytext=(0, 5 if above else -6), textcoords="offset points",
                       ha="center", va="bottom" if above else "top", color=color, fontsize=9.3)
    b.legend(loc="lower right", ncol=2, frameon=False, fontsize=9, columnspacing=1.1,
             handlelength=1.6, handletextpad=.45, borderaxespad=.35)

    c = layout.panel(figure, "c", "Origins inside the reference radius", (.106, .115, .342, .276))
    layout.stage_axis(c, "Origins with r₀ < rᵤ (%)", (0, 107), [0, 25, 50, 75, 100])
    percentages = 100*means.inner.to_numpy(float)
    c.bar(layout.X, percentages, color=layout.STAGE_COLORS, width=.55, zorder=2)
    for x, y in zip(layout.X, percentages):
        c.annotate(f"{y:.2f}%", (x, y), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10.3,
                   fontweight="bold")

    layout.radial_waterfall(figure)
    return figure

if __name__ == "__main__":
    sample = Path(os.environ.get("HOPF_FIG04_SAMPLE", HERE / "display_sample.csv"))
    points = pd.read_csv(sample).to_numpy() if sample.is_file() else np.empty((0, 3))
    means = pd.read_csv(HERE / "stage_means.csv").set_index("stage")
    contrasts = pd.read_csv(HERE / "pre_minus_normal.csv").set_index("metric")
    figure = plot_final_figure(style, points, means, contrasts)
    figure.savefig(OUT / ("fig04_stages.pdf" if len(points) else "fig04_stage_summary.pdf"))
