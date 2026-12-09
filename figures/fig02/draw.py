"""Render an editable schematic of the three computational stages in Figure 2."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw():
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 1, figsize=(11, 6))
    fig.subplots_adjust(top=.97, bottom=.04, left=.02, right=.98, hspace=.18)
    rows = [
        ("(a) History-conditioned inverse identification", "#245b7c", "#eaf3f8",
         ("Paired-force history", "1.13 s of observed forces"),
         ("DeepONet", "Shared encoder • state head\nBranch and future-time trunk"),
         ("Inferred dynamics", "Initial state and future\nβ, frequency and diffusion")),
        ("(b) Stochastic dynamics and decoding", "#276d61", "#e8f4ef",
         ("Initial state and coefficients", "Shared across paths"),
         ("Stochastic Hopf oscillator", "5-ms split steps • independent noise\n5-s simulation • 100-Hz output"),
         ("Decoded force paths", "Affine observation map\n128 paired-force trajectories")),
        ("(c) Pathwise probability and early warning", "#886028", "#fbf2e6",
         ("Historical peaks and forecasts", "Peak age from observed history\nAbsolute force difference / fitting scale"),
         ("Peak-deadline detector", "Count paths with a first new\ntimeout in the next 2 s"),
         ("Rolling warning", "Path fraction = event probability\nTwo consecutive risks > 0.80")),
    ]
    for ax, (title, ink, fill, *nodes) in zip(axes, rows):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.text(.01, .97, title, va="top", fontsize=14, color=ink, weight="bold")
        for i, (label, details) in enumerate(nodes):
            x = .01 + i * .342
            ax.add_patch(FancyBboxPatch((x, .15), .295, .56, boxstyle="round,pad=.004,rounding_size=.014",
                                        facecolor=fill, edgecolor=ink, linewidth=1))
            ax.text(x+.1475, .55, label, ha="center", va="center", color=ink, fontsize=10.5, weight="bold")
            ax.text(x+.1475, .34, details, ha="center", va="center", fontsize=9, linespacing=1.25)
            if i < 2:
                ax.annotate("", xy=(x+.337, .43), xytext=(x+.300, .43),
                            arrowprops={"arrowstyle": "-|>", "color": ink})
    axes[1].text(.5, .045, "Joint training uses observed forces and auxiliary event labels. "
                 "Gradients pass through the solver and decoder.",
                 ha="center", va="center", color="#655575", fontsize=8.7)
    path = Path(os.environ.get("HOPF_FIGURE_DIR", Path(__file__).resolve().parents[1] / "generated"))
    path.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg"):
        fig.savefig(path / f"fig02_framework.{extension}")
    plt.close(fig)


if __name__ == "__main__":
    draw()
