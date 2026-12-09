"""Editable vector drawings for the two frozen-parameter panels."""
import numpy as np
from matplotlib.patches import Circle


DARK = "#23262b"
GREEN = "#137040"
ORANGE = "#ba5c0b"
BLUE = "#1766a9"
RED = "#ac3530"
ARROW = "#536d80"


def box(edge, face):
    return {"boxstyle": "round,pad=0.30", "facecolor": face,
            "edgecolor": edge, "linewidth": 0.75}


def radial_phase(fig):
    ax = fig.add_axes([.022, .619, .409, .329])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2.51, 2.24)
    ax.set_ylim(-1.44, 1.39)
    ax.axis("off")
    ru = np.sqrt(.3)
    for radius, face, edge, ls in [(1, "#edf6ee", GREEN, "-"),
                                   (ru, "#fff2e7", ORANGE, (0,(5,3)))]:
        ax.add_patch(Circle((0, 0), radius, facecolor=face, edgecolor=edge,
                            lw=1.55, ls=ls, zorder=1))

    for start, end in [((-1.51,0),(1.49,0)), ((0,-1.24),(0,1.30))]:
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="-|>", lw=1.12, color=DARK,
                                    mutation_scale=12, shrinkA=0, shrinkB=0), zorder=2)
    ax.text(1.53, .07, "z₁", fontsize=14, color=DARK, fontstyle="italic")
    ax.text(.08, 1.24, "z₂", fontsize=14, color=DARK, fontstyle="italic")

    for theta in np.deg2rad([40, 138, 220, 320]):
        direction = np.array([np.cos(theta), np.sin(theta)])
        for start, end in [(.47,.18),(.63,.90),(1.25,1.035)]:
            ax.annotate("", xy=end*direction, xytext=start*direction,
                        arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.05,
                                        mutation_scale=10, shrinkA=0, shrinkB=0), zorder=3)
    for radius, color in [(1, GREEN), (ru, ORANGE)]:
        a, b = np.deg2rad([63, 82])
        ax.annotate("", xy=(radius*np.cos(b),radius*np.sin(b)),
                    xytext=(radius*np.cos(a),radius*np.sin(a)),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.15,
                                    mutation_scale=9, connectionstyle="arc3,rad=.13",
                                    shrinkA=0, shrinkB=0), zorder=3)
    ax.scatter(0, 0, color=GREEN, s=35, zorder=5)

    ax.text(-1.73, 1.04, "−1 < β < 0\n(bistable regime)", ha="center", va="center",
            fontsize=12.6, linespacing=1.0, color=DARK, bbox=box("#d4d7db", "#f0f1f3"))
    for label, point, place, edge, face in [
            ("Unstable cycle\nrᵤ = √(−β) ≈ 0.548", (.36, .415), (1.30, .98), ORANGE, "#fff7eb"),
            ("Stable origin\nr = 0", (.035, -.025), (1.52, -.48), GREEN, "#edf7ed"),
            ("Stable cycle\nr = 1", (-.684, -.730), (-1.63, -.98), GREEN, "#edf7ed")]:
        ax.annotate(label, xy=point, xytext=place, ha="center", va="center",
                    fontsize=12.3, fontweight="bold", linespacing=1.0,
                    color=edge, bbox=box(edge, face), zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color=edge, lw=.95,
                                    mutation_scale=10, shrinkA=1, shrinkB=2))


def radial_drift(fig):
    ax = fig.add_axes([.508, .681, .451, .245])
    radii = np.linspace(0, 1.105, 920)
    ax.axhline(0, color=DARK, lw=.85)
    for beta, color in [(-.3,GREEN),(-.6,BLUE),(-.9,ORANGE)]:
        drift = radii * (1-radii**2) * (radii**2+beta)
        ru = np.sqrt(-beta)
        ax.plot(radii, drift, color=color, lw=1.75,
                label=f"β = −{abs(beta):.1f}   (rᵤ = {ru:.3f})")
        ax.scatter(ru, 0, color=color, s=29, zorder=5)
        ax.annotate("rᵤ", xy=(ru, 0), xytext=(1, -6), textcoords="offset points",
                    ha="center", va="top", fontsize=12.4, fontweight="bold", color=color)
    ax.scatter([0,1], [0,0], color=DARK, s=12, zorder=4, clip_on=False)
    ax.set(xlim=(0,1.105), ylim=(-.318,.186))
    ax.set_xticks([0,.2,.4,.6,.8,1]); ax.set_yticks([-.3,-.2,-.1,0,.1])
    ax.tick_params(labelsize=11.1, width=.65, length=3, pad=2.4, colors=DARK)
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(DARK); ax.spines["left"].set_color(DARK)
    ax.text(-.013,1.035,"g(r; β)",ha="center",va="bottom",transform=ax.transAxes,
            fontstyle="italic", fontsize=13.2, color=DARK)
    ax.text(1.015,-.008,"r",transform=ax.transAxes,va="top",fontsize=13.5,
            color=DARK,fontstyle="italic")
    legend = ax.legend(loc="upper left", bbox_to_anchor=(.049,1.012), fontsize=11.7,
                       frameon=True, borderpad=.24, labelspacing=.12, handlelength=1.8,
                       handletextpad=.45, edgecolor="#bfc7ce", facecolor="white", framealpha=1.)
    legend.get_frame().set_linewidth(.65)
    ax.text(.995,.938,"β = −0.3\nrᵤ ≈ 0.548",transform=ax.transAxes,ha="right",va="center",
            fontsize=12.0,fontweight="bold",linespacing=1.0,color=BLUE,bbox=box("#6694bb","#f1f7fb"))
    ax.annotate("g(r; β) > 0\nradial increase", xy=(.827,.827*(1-.827**2)*(.827**2-.3)),
                xytext=(.620,.144), ha="center", va="center", linespacing=.98,
                fontsize=11.7, color=GREEN, bbox=box("#8db99e", "#f0f7ef"),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=.95, mutation_scale=9))
    ax.annotate("g(r; β) < 0\nradial decrease", xy=(.345,.345*(1-.345**2)*(.345**2-.9)),
                xytext=(.148,-.244), ha="center", va="center", linespacing=.98,
                fontsize=11.7, color=RED, bbox=box("#d9a09a", "#fff4f1"),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=.95, mutation_scale=9))
    fig.text(.713,.627,"Decreasing β moves rᵤ outward and lowers the local recovery rate 2(1 + β).",
             ha="center", va="center", fontsize=11.4, color=DARK,
             bbox=box("#dbd1e7","#f3eff7"))


def draw_top(fig):
    radial_phase(fig)
    radial_drift(fig)
