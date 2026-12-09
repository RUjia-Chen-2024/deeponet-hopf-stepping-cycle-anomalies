import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
STAGES = ["Normal","Pre-anomaly","Anomaly"]
X = np.arange(len(STAGES))
STAGE_COLORS = ["#77818b", "#c28d36", "#b95354"]
BLUE, OCHRE, RED = "#326da5", "#aa681a", "#af4549"
INK, MUTED, GRID = "#1e2631", "#4a5762", "#dce1e5"
plt.rcParams.update({
    "font.family":"Times New Roman", "font.size":10, "text.color":INK,
    "axes.labelcolor":INK, "axes.edgecolor":"#57616a", "axes.linewidth":.7,
    "axes.spines.right":False, "axes.spines.top":False, "xtick.color":MUTED,
    "ytick.color":MUTED, "xtick.labelsize":9, "ytick.labelsize":9,
    "svg.fonttype":"none", "pdf.fonttype":42, "svg.hashsalt":"stage-comparison-20261202",
})


def values(field):
    return np.array([float(row[field]) for row in rows])


def label(value, digits=4):
    return f"{value:.{digits}f}".replace("-", "−")


def canvas(title, subtitle="Participant-balanced estimates across 20 records from 6 participants"):
    fig = plt.figure(figsize=(8, 5.9), facecolor="white")
    fig.text(.04,.955,title,fontsize=17.5,fontweight="bold")
    fig.text(.041,.916,subtitle,
             fontsize=10.3,color=MUTED)
    return fig


def panel(fig, letter, title, pos):
    left,bottom,width,height=pos
    ax=fig.add_axes(pos)
    fig.text(left-.046,bottom+height+.036,letter,fontsize=13,fontweight="bold")
    fig.text(left+.002,bottom+height+.036,title,fontsize=12.4,fontweight="bold")
    ax.tick_params(length=3,width=.65,pad=3)
    ax.set_axisbelow(True)
    return ax


def stage_axis(ax, ylabel, limits, ticks):
    ax.set(xlim=(-.42,2.42),ylim=limits,xticks=X,xticklabels=STAGES,yticks=ticks,ylabel=ylabel)
    ax.grid(axis="y",color=GRID,lw=.55)
    ax.tick_params(axis="x",length=0,pad=5)


def radial_waterfall(fig):
    normal, pre = values("relative_distance")[:2]
    change_initial = float(contrasts["delta_r0"]["estimate"])
    change_reference = float(contrasts["delta_ru"]["estimate"])
    total_change = float(contrasts["delta_d"]["estimate"])
    subtotal = normal + change_initial
    if not np.allclose([subtotal - change_reference, pre - normal],
                       [pre, total_change], atol=0.00005, rtol=0):
        raise ValueError("Stage means and paired differences disagree at manuscript precision")

    left, width = .594, .365
    ax = fig.add_axes([left, .132, width, .195])
    fig.text(left-.046, .447, "d", fontsize=13, fontweight="bold")
    fig.text(left+.002, .447, "Decomposition of the decrease", fontsize=12.4, fontweight="bold")
    fig.text(left+.002, .415, "in relative radial distance", fontsize=12.4, fontweight="bold")
    fig.text(left+.002, .375, "d = r₀ − rᵤ       Δd = Δr₀ − Δrᵤ", fontsize=10.3)
    fig.text(left+.002, .347,
             f"Δd = {label(change_initial)} − {label(change_reference)} = {label(total_change)}",
             fontsize=10.3)

    ax.set(xlim=(-.55,3.55), ylim=(-.45,.24), ylabel="Relative radial distance, d",
           yticks=[-.4,-.2,0,.2], xticks=range(4),
           xticklabels=["Normal","Initial\nradius (Δr₀)","Reference\nradius (−Δrᵤ)","Pre-anomaly"])
    ax.tick_params(axis="x", length=0, pad=5, labelsize=8.7)
    ax.tick_params(axis="y", length=3, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.55)
    ax.axhline(0, color=MUTED, lw=.95)
    bar_width = .77
    for x, level in enumerate([normal, subtotal, pre]):
        ax.plot([x + bar_width/2, x + 1 - bar_width/2], [level, level],
                color=MUTED, lw=.85, zorder=2)
    ax.bar(range(4), [normal, change_initial, -change_reference, pre],
           bottom=[0, normal, subtotal, 0], width=bar_width,
           color=[STAGE_COLORS[0], BLUE, OCHRE, RED], zorder=3)
    for x, y, number, dy, color in [
        (0, normal, normal, 3, INK),
        (1, (normal + subtotal)/2, change_initial, 0, "white"),
        (2, subtotal, -change_reference, 4, OCHRE),
        (3, pre, pre, 4, "white"),
    ]:
        align = "bottom" if dy > 0 else "top" if dy < 0 else "center"
        ax.annotate(label(number), (x,y), xytext=(0,dy), textcoords="offset points",
                    ha="center", va=align, fontsize=9.6, fontweight="bold", color=color)
    share = 100 * change_initial / total_change
    fig.text(left+.002,.038, f"The initial radius accounts for {share:.1f}% of the decrease in d.",
             fontsize=9.1,color=INK)


def joint_scatter(ax, points, summary, zoom=False, large=False):
    from matplotlib.colors import to_rgba_array
    x, y, stage = points.T
    low, high = (-.90, -.80) if zoom else (-1., 0.)
    keep = (x >= low) & (x <= high)
    colours = to_rgba_array(STAGE_COLORS)[stage[keep].astype(int)]
    colours[:, 3] = .65
    ax.scatter(x[keep], y[keep], s=15 if large else 9, c=colours, edgecolors="none", zorder=2)
    # Sample densely in r to resolve the vertical tangent as beta approaches zero.
    rr = np.linspace(np.sqrt(-high),np.sqrt(-low),500)
    ax.plot(-rr**2, rr, color="#182531", linestyle=(0,(3.4,2.3)), lw=1.15, zorder=4)
    ax.scatter(summary[:,0], summary[:,1], marker="D", s=49 if large else 29,
               c=STAGE_COLORS, edgecolors="white", linewidths=.95, zorder=5)
    ax.set(xlim=(low,high), ylim=(0,2.13), xlabel="Radial coefficient, β₀",
           ylabel="Initial amplitude, r₀", yticks=[0,1,2],
           xticks=[-.90,-.85,-.80] if zoom else [-1,-.75,-.5,-.25,0])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(
        lambda v,pos: label(v,2) if zoom else f"{v:g}".replace("-","−")))
    ax.yaxis.grid(True,color=GRID,lw=.55)
    ax.set_axisbelow(True)
    ax.tick_params(length=3,width=.65,pad=3)
    if not zoom:
        box = dict(facecolor="white", edgecolor="none", alpha=.86, pad=.5)
        ax.text(-.32,1.88,"r₀ > rᵤ",fontsize=9,color=INK,bbox=box,zorder=6)
        ax.text(-.30,.12,"r₀ < rᵤ",fontsize=9,color=INK,bbox=box,zorder=6)
    return ax


def stage_key(ax, anchor, size=8.7, show_mean=False):
    from matplotlib.lines import Line2D
    handles = [Line2D([],[],marker="o",linestyle="none",ms=5,mec="none",mfc=c,label=k)
               for k,c in zip(STAGES,STAGE_COLORS)]
    if show_mean:
        handles.append(Line2D([],[],marker="D",linestyle="none",ms=4.5,mec=INK,mfc="white",label="Stage mean"))
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=anchor,ncol=len(handles),
              frameon=False,fontsize=size,columnspacing=.9,handletextpad=.25,handlelength=.75,
              borderaxespad=0)
