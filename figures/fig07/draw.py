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
import matplotlib as mpl
from matplotlib.patches import Rectangle
RED, BLUE, GRAY = '#ae4947', '#3c7097', '#87929a'


def draw(tally, sample):
    mpl.rcParams.update({'font.family':'STIXGeneral',
        'mathtext.fontset':'stix','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.titlesize':11,'axes.titleweight':'bold','xtick.labelsize':9.5,'ytick.labelsize':9.5,
        'axes.edgecolor':'#748089','axes.linewidth':.75,'xtick.major.width':.7,
        'ytick.major.width':.7,'xtick.direction':'out','ytick.direction':'out',
        'axes.spines.top':False,'axes.spines.right':False})
    fig = plt.figure(figsize=(7.1,3.82))
    a = fig.add_axes([.032,.174,.378,.706])
    b = fig.add_axes([.474,.143,.401,.753])
    fig.text(.020,.940,'(a) Event outcome transitions',fontsize=11,fontweight='bold')
    fig.text(.437,.940,'(b) First accepted peak timing',fontsize=11,fontweight='bold')
    a.set_xlim(-.64,2.02); a.set_ylim(-.14,2.58); a.axis('off')
    a.text(1,2.21,'Deterministic phase',ha='center',va='bottom',fontweight='bold')
    for i, name in enumerate(['No event','Event']):
        a.text(i+.5,1.98,name,ha='center',va='bottom',fontsize=9)
    a.text(-.70,.96,'Stochastic phase',ha='center',rotation=90,va='center',fontweight='bold')
    for y,name in [(1,'No event'),(0,'Event')]:
        a.text(-.06,y+.47,name,ha='right',va='center',fontsize=9)
    for x,y,key,label,colour,bg in [
        (0,1,'neither_event','Neither','#45535f','#f3f5f6'),
        (1,1,'deterministic_only','▲ Introduced',RED,'#f9e9e8'),
        (0,0,'stochastic_only','● Removed',BLUE,'#e9f0f5'),
        (1,0,'both_event','Both','#45535f','#f3f5f6')]:
        a.add_patch(Rectangle((x+.018,y+.018),.964,.89,facecolor=bg,edgecolor='white'))
        a.text(x+.5,y+.57,f"{tally.loc[key,'all_pairs']:,}",ha='center',va='center',
               color=colour,fontweight='bold',fontsize=14)
        a.text(x+.5,y+.27,label,ha='center',va='center',color=colour,fontsize=9.5)
    if sample is None:
        b.axis("off")
        b.text(.5, .53, "Peak-offset scatter available with\na local paired-path sample",
               ha="center", va="center", fontsize=10, color=GRAY)
        fig.savefig(OUT / "fig07_outcome_counts.pdf")
        plt.close(fig)
        return
    detail = 1.25
    main_sample = sample.loc[(sample.x_s.abs() <= detail) & (sample.y_s.abs() <= detail)]
    for removed, colour, marker in [(True, BLUE, 'o'),(False, RED, '^')]:
        d=main_sample[main_sample.removed==removed]
        b.scatter(d.x_s,d.y_s,s=15,marker=marker,color=colour,alpha=.62,linewidth=0)
    b.axhline(0,color='#505b65',lw=.85,ls='--',zorder=0)
    b.axvline(0,color='#505b65',lw=.85,ls='--',zorder=0)
    detail_ticks = [-1, -.5, 0, .5, 1]
    b.set(xlim=(-detail,detail),ylim=(-detail,detail),xticks=detail_ticks,yticks=detail_ticks)
    b.set_aspect('equal', adjustable='box')
    # Only opposite-side first peaks identify the direction of an initial timeout.
    quadrants = [
        (.055,.955,'Introduced',RED,'left','top'),
        (.945,.955,'Both late','#53606a','right','top'),
        (.45,.055,'Both on time','#53606a','right','bottom'),
        (.945,.055,'Removed',BLUE,'right','bottom'),
    ]
    for x, y, label, color, horizontal, vertical in quadrants:
        b.text(x,y,label,transform=b.transAxes,ha=horizontal,va=vertical,color=color,
               fontsize=6.5)
    # Inset retains the full range of the same random sample, including origins
    # whose historical peak deadline was already in the past.
    overview = fig.add_axes([.900,.619,.093,.229])
    for removed, colour, marker in [(True, BLUE, 'o'),(False, RED, '^')]:
        d=sample[sample.removed==removed]
        overview.scatter(d.x_s,d.y_s,s=3.4,marker=marker,color=colour,alpha=.59,linewidth=0)
    overview.add_patch(Rectangle((-detail,-detail),2*detail,2*detail,edgecolor='#46525b',facecolor='none',lw=.45))
    def inset_limits(s):
        pad = .045 * (s.max()-s.min())
        return (min(s.min()-pad,-detail-.2), s.max()+pad), [0, 2 * np.floor(s.max()/2)]
    x_range,x_ticks = inset_limits(sample.x_s)
    y_range,y_ticks = inset_limits(sample.y_s)
    overview.set(xlim=x_range,ylim=y_range,xticks=x_ticks,yticks=y_ticks,aspect='equal')
    overview.tick_params(length=1,pad=1,labelsize=6)
    overview.spines[['bottom','left']].set_linewidth(.45)
    overview.set_title('Full offsets (s)',fontsize=7.5,fontweight='normal',pad=1)
    b.set_xlabel(r'Stochastic phase, $p_1^{\mathrm{sto}}-d_0$ (s)',fontsize=10)
    b.set_ylabel(r'Deterministic phase, $p_1^{\mathrm{det}}-d_0$ (s)',fontsize=10,labelpad=1)
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/f'fig7_phase.{ext}',dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    tally = pd.read_csv(HERE / "fig7_all_pairs.csv", index_col="outcome")
    path = Path(os.environ.get("HOPF_FIG07_SAMPLE", HERE / "display_sample.csv"))
    sample = pd.read_csv(path) if path.is_file() else None
    assert (sample is None or len(sample) == 350) and tally.loc["all_outcomes", "all_pairs"] == 1021568
    draw(tally, sample)
