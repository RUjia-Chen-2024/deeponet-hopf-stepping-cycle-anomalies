"""Illustrative radial paths and illustrative peak-deadline examples."""
import numpy as np


INK = "#172027"
GREEN = "#087750"
REGULAR = "#0769a5"
RECOVER = "#725187"
TIMEOUT = "#b33326"
AMBER = "#b86405"
RULE = "#8a9094"
RU = np.sqrt(0.3)


def label_box(color, fill="white"):
    return dict(boxstyle="round,pad=0.23", facecolor=fill, edgecolor=color, linewidth=0.8)


def pointer(color):
    return dict(arrowstyle="-|>", lw=1.0, color=color, mutation_scale=10, shrinkA=3, shrinkB=2)


def radial_examples(s, radius, peaks, events):
    """Choose entire, unmodified stochastic paths for the three illustrated outcomes."""
    no_gap = np.asarray([not intervals for intervals in events])
    no_peak = np.asarray([not len(indices) for indices in peaks])
    peak_radius = radius.max(axis=1)
    within_unit_circle = peak_radius <= 1.0
    allowed = [
        within_unit_circle & no_gap & (radius[:, -1] > .9),
        within_unit_circle & no_gap & (radius[:, -1] > .40) & (radius[:, -1] < RU),
        (peak_radius <= .40) & no_peak & ~no_gap & (radius[:, -1] < .08),
    ]
    # Each target selects a representative display path. Only the original path is plotted.
    targets = [
        .33 + .64*np.minimum(s/4.6, 1),
        .33 + .19*(1-np.exp(-s/1.4)),
        .33*np.maximum(0, 1-s/4.1) + .017*s/5,
    ]
    paths = []
    for mask, target in zip(allowed,targets):
        ids = np.flatnonzero(mask)
        if not len(ids):
            raise ValueError("No simulated path meets the requested radial and peak conditions")
        paths.append(int(ids[np.argmin(np.mean((radius[ids]-target)**2,axis=1))]))
    if np.any(radius[paths] > 1.) or any(events[m] for m in paths[:2]) or not events[paths[2]]:
        raise ValueError("The selected radial trajectories do not meet their figure labels")
    return paths


def draw_radii(fig, s, radius, selected):
    ax = fig.add_axes([.066, .268, .350, .242])
    ax.set(xlim=(0,5), ylim=(-.015,1.12), xticks=range(6),
           yticks=[0,.2,.4,.6,.8,1.0], xlabel="Relative time s (cycles)")
    ax.tick_params(labelsize=11, length=3.2, pad=2.5)
    ax.xaxis.label.set_size(13)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.text(.037, .531, "r(s)", fontsize=15, fontstyle="italic", va="center")
    grey = "#454a4d"
    for m, color in zip(selected, [REGULAR, grey, TIMEOUT]):
        ax.plot(s, radius[m], color=color, lw=1.45, zorder=3)
    for level, color in ((1., GREEN), (RU, AMBER)):
        ax.axhline(level, lw=1.05, ls=(0, (5, 3)), color=color, zorder=2)
    ax.text(.08, 1.02, "Stable radius  r = 1", color=GREEN, weight="bold", fontsize=12,
            ha="left", va="bottom")
    ax.text(.08, RU+.025, "rᵤ = 0.548", color=AMBER, weight="bold", fontsize=12,
            va="bottom", bbox=dict(fc="white", ec="none", pad=.5))
    ax.scatter(0, .33, color=INK, s=24, clip_on=False, zorder=5)
    ax.annotate("r(0) ≈ 0.33", xy=(0,.33), xytext=(.50,.025), va="bottom", ha="center",
                fontsize=12, color=INK, bbox=label_box("#64788a","#f2f5f8"),
                arrowprops=pointer("#64788a"), zorder=6)
    specs = [(0, 3.40, 2.33, .837, "Recovery (no event)", REGULAR, "#edf7fd"),
             (1, 4.32, 4.96, .704, "Reference (no event)", grey, "#f5f6f5"),
             (2, 3.89, 4.92, .31, "Sustained decay (event)", TIMEOUT, "#fdf1ed")]
    for row, point, tx, ty, name, color, fill in specs:
        idx = np.argmin(abs(s-point))
        ax.annotate(name, xy=(s[idx],radius[selected[row],idx]), xytext=(tx,ty),
                    fontsize=12, weight="bold", ha="right", va="center", color=color,
                    arrowprops=pointer(color), bbox=label_box(color,fill), zorder=5)


def draw_deadlines(fig, s, u, peaks, events, selected):
    fig.text(.704, .533, "u(s) = |c + B r(s) cos(φ(s) − φₐ)| / S", fontsize=14,
             ha="center", va="center", bbox=label_box("#a4a9b1","#fbfbfc"))
    left, width = .488, .358
    top = max(1., float(np.max(u[selected]))*1.05)
    row_y = [.403, .336, .269]
    axes = []
    row_specs = [
        (RECOVER, "#f3eff7", "Normal → anomaly\n→ recovery"),
        (REGULAR, "#eef5fa", "Normal\n(no event)"),
        (TIMEOUT, "#fcf0ed", "Normal → anomaly"),
    ]

    for j, (m, y, (color, fill, text)) in enumerate(zip(selected, row_y, row_specs)):
        ax = fig.add_axes([left, y, width, .055])
        axes.append(ax)
        ax.set(xlim=(0,5), ylim=(-.03, top), xticks=range(6), yticks=[])
        ax.spines["right"].set_visible(False); ax.spines["top"].set_visible(False)
        if j<2:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(bottom=False,labelbottom=False)
        else:
            ax.set_xlabel("Relative time s (cycles)", fontsize=13, labelpad=1.5)
            ax.tick_params(axis="x", labelsize=11, length=3, pad=2)
        ax.axhline(.40, color=RULE, lw=.8, ls=(0,(4,3)), zorder=1)
        for start, stop in events[m]:
            ax.axvspan(start, stop, color="#f8e2d9", lw=0, zorder=0)
            ax.axvline(start, color=TIMEOUT, ls="--", lw=1.15, zorder=3)
        ax.plot(s, u[m], color=color, lw=1.55, zorder=2)
        idx = np.r_[0,peaks[m]]
        ax.scatter(s[idx], u[m,idx], facecolor="white", edgecolor=color, s=21, lw=1.2,
                   clip_on=False, zorder=4)
        fig.text(.916, y+.025, text, ha="center", va="center", fontsize=12, color=color,
                 weight="bold", linespacing=1.02, bbox=label_box(color,fill))
    fig.text(.459, .440, "u(s)", fontsize=13, fontstyle="italic", va="center")

    # All four leaders terminate on the same path and the original event detector's times.
    first_path = selected[0]
    event, recovery = events[first_path][0]
    recovery_index = int(peaks[first_path][0])
    labels = [
        ("Previous peak\npⱼ", 0, u[first_path,0], .496, INK, None),
        ("Anomaly onset\npⱼ + D", event, .52, .601, TIMEOUT, "#fff3ec"),
        ("Recovery\npⱼ₊₁", recovery, u[first_path,recovery_index], .703, RECOVER, "#f5f0f9"),
        ("Height threshold\n0.40", 4.80, .4, .824, INK, None)
    ]
    for name, x, value, tx, color, fill in labels:
        axes[0].annotate(name, xy=(x, value), xytext=(tx,.487), textcoords=fig.transFigure,
                         annotation_clip=False, fontsize=11.7, color=color, weight="bold",
                         ha="center", va="center", linespacing=.97, zorder=7,
                         bbox=label_box(color,fill) if fill else None, arrowprops=pointer(color))


def draw_bottom(fig, s, r, u, peaks, events, selected):
    draw_radii(fig, s, r, radial_examples(s, r, peaks, events))
    draw_deadlines(fig, s, u, peaks, events, selected)
