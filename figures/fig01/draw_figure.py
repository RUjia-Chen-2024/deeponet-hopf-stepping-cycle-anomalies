import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
FONT = "Times New Roman"
plt.rcParams.update({"font.family":FONT, "font.size":12.5, "axes.labelsize":13,
                     "xtick.labelsize":11, "ytick.labelsize":11, "axes.labelcolor":"#16191a",
                     "text.color":"#111214","svg.fonttype":"none","pdf.fonttype":42,
                     "svg.hashsalt":"hopf-principles-reference-layout","figure.facecolor":"white"})


def panel(fig,x0,x1,y0,y1,title):
    # Vector frames and title strips sit behind the axes and remain editable in PPT.
    frame=FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle="round,pad=0,rounding_size=.009",
                         transform=fig.transFigure,facecolor="white",edgecolor="#c9d1e2",
                         linewidth=.85,zorder=-10)
    fig.add_artist(frame)
    height=.036
    bar=Rectangle((x0+.0007,y1-height),x1-x0-.0014,height-.0010,
                  transform=fig.transFigure,facecolor="#e4e8f2",edgecolor="none",zorder=-9)
    fig.add_artist(bar)
    fig.text(x0+.012,y1-height/2-.0005,title,va="center",fontsize=15.8,
             fontweight="bold",color="#101115")
