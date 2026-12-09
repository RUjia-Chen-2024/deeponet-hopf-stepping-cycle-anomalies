"""Draw Figure 10 from the audited numerical and Monte Carlo tables in this folder."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from pathlib import Path
import os
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HOPF_FIGURE_DIR", HERE.parent / "generated"))
OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED, BLUE, RUST, GRID = '#202B36', '#536574', '#356486', '#A84F3E', '#DFE5E8'


def style():
    plt.rcParams.update({
        'font.family':'STIXGeneral', 'mathtext.fontset':'stix', 'font.size':10,
        'axes.labelsize':10.5, 'axes.labelcolor':INK, 'axes.edgecolor':'#6B7881',
        'text.color':INK, 'xtick.color':MUTED, 'ytick.color':MUTED,
        'xtick.labelsize':9, 'ytick.labelsize':9, 'axes.linewidth':.7,
        'xtick.major.size':3, 'ytick.major.size':3, 'axes.unicode_minus':True,
        'axes.spines.top':False, 'axes.spines.right':False,
        'legend.frameon':False, 'pdf.fonttype':42, 'svg.fonttype':'none',
        'savefig.facecolor':'white', 'figure.facecolor':'white',
    })


def heading(fig, x, y, label, subtitle):
    fig.text(x,y,label,fontsize=13,weight='bold',va='top')
    fig.text(x,y-.040,subtitle,fontsize=9.3,color=MUTED,va='top')


def y_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=GRID,linewidth=.65)


def radial(fig):
    from deterministic import benchmark
    local = os.environ.get("HOPF_FIG10_TRACE")
    r = pd.read_csv(local) if local else benchmark()
    heading(fig,.035,.976,'(a) Numerical trajectory accuracy',
            r'$r(0)=0.9,\ \beta=-0.85,\ f=1$ Hz, $\sigma=0$')
    ax = fig.add_axes([.103,.607,.354,.285])
    ax.plot(r.time_s,r.reference_radius,color=INK,lw=1.35,label='High-accuracy reference')
    sparse = r.iloc[::20]
    ax.plot(sparse.time_s,sparse.split_5ms_radius,ls='none',marker='o',mfc='white',
            mec=BLUE,mew=1.0,ms=4.3,label='Split solver, 5 ms',clip_on=False)
    err = abs(r.iloc[-1].signed_radius_error)
    ax.text(.98,.99,rf'At 2 s, $|r_{{\rm split}}-r_{{\rm ref}}|={err*1e5:.2f}\times10^{{-5}}$',
            ha='right',va='top',transform=ax.transAxes,fontsize=9.2)
    ax.set(xlim=(0.,2.), ylim=(.8765,.9028), xticks=[0,.5,1,1.5,2],
           yticks=[.880,.885,.890,.895,.900],xlabel='Time (s)',ylabel='Radius, $r$')
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax.legend(loc='lower left',handlelength=1.9,fontsize=8.9,handletextpad=.5)
    y_grid(ax)


def step_refinement(fig):
    local = os.environ.get("HOPF_FIG10_RECORDS")
    pooled = pd.read_csv(HERE/"integration_pooled.csv").iloc[0]
    each = pd.read_csv(local).query("record != 'ALL'") if local else None
    heading(fig,.535,.976,'(b) Step-size sensitivity','5 vs 2.5 ms on paired stochastic paths')
    metrics = [
        ('event_flip_pct','2-s outcomes changed (%)',.32,[0,.1,.2,.3],BLUE,'o','{:.3f}%'),
        ('mean_abs_first_peak_shift_ms','Mean |first-peak shift| (ms)',11.1,[0,2,4,6,8,10],RUST,'^','{:.3f} ms'),
    ]
    for i,(col,label,limit,ticks,color,marker,fmt) in enumerate(metrics):
        left = [.600,.806][i]
        ax = fig.add_axes([left,.622,.147,.240])
        vals = each[col].to_numpy() if each is not None else np.array([])
        # Beeswarm along x in display-equivalent y bands. Positions have no data meaning.
        swarm = []
        for val in vals:
            neighbors = [old_x for old_y,old_x in swarm if abs(val-old_y)<limit*.047]
            candidates = [0.,.075,-.075,.15,-.15,.225,-.225,.30,-.30]
            place = next((x for x in candidates if all(abs(x-u)>.065 for u in neighbors)),0.)
            swarm.append((val,place))
        ax.scatter([x for _,x in swarm],vals,s=16,marker=marker,facecolors='white',
                   edgecolors=color,lw=.75,zorder=3)
        val = pooled[col]
        ax.plot([-.38,.38],[val,val],c=INK,lw=1.65,zorder=4)
        ax.set(xlim=(-.41,.41),ylim=(-limit*.02,limit),xticks=[],yticks=ticks)
        ax.spines['bottom'].set_visible(False)
        ax.text(.5,1.05,label,transform=ax.transAxes,ha='center',va='bottom',fontsize=9.2)
        ax.text(.5,-.075,fmt.format(val),transform=ax.transAxes,ha='center',va='top',
                color=color,weight='bold',fontsize=10.2)
        if i == 0:
            base = f'{int(pooled.changed):,} / {int(pooled.paths):,} paths'
        else:
            base = f'{int(pooled.peak_pairs):,} peak pairs'
        ax.text(.5,-.198,base,transform=ax.transAxes,ha='center',va='top',fontsize=8.3,color=MUTED)
        y_grid(ax)
    fig.text(.597,.523,'Open symbols, 21 recordings' if each is not None else 'Pooled comparisons only',va='bottom',fontsize=8.8,color=MUTED)
    fig.add_artist(Line2D([.811,.836],[.534,.534],transform=fig.transFigure,color=INK,lw=1.65))
    fig.text(.845,.523,'Pooled paths',va='bottom',fontsize=8.8,color=MUTED)


def ensembles(fig):
    data = pd.read_csv(HERE/'mc_path_counts.csv')
    heading(fig,.035,.476,'(c) Number of paths','7,981 reference-normal origins')
    ax = fig.add_axes([.103,.112,.354,.276])
    paths = data.paths.to_numpy()
    diffs = 100*data.disjoint_reference_mae.to_numpy()
    ax.plot(np.arange(len(paths)),diffs,'o-',color=BLUE,lw=1.5,ms=4.4,mfc='white',mew=1.1)
    main = list(paths).index(128)
    ax.vlines(main,0,diffs[main],colors=MUTED,linestyles='dashed',lw=.7,zorder=1)
    ax.plot(main,diffs[main],'D',ms=6.2,color=INK,zorder=4)
    for i,v in enumerate(diffs):
        if i == main:
            ax.annotate(f'128 paths (primary)\n{v:.2f} pp',(i,v),
                        xytext=(5,23),textcoords='offset points',ha='left',va='bottom',
                        fontsize=9,weight='bold',linespacing=1.1,
                        bbox=dict(facecolor='white',edgecolor='none',pad=1),
                        arrowprops=dict(arrowstyle='-',lw=.7,color=MUTED,shrinkB=5))
            continue
        ax.annotate(f'{v:.2f}',(i,v),xytext=(0,6),textcoords='offset points',
                    va='bottom',ha='center',fontsize=8.6,color=INK)
    ax.set(xlim=(-.24,len(paths)-.75),ylim=(0,5),xticks=np.arange(len(paths)),
           xticklabels=paths,yticks=[0,1,2,3,4,5],
           xlabel='Ensemble size, $M$',ylabel='Mean absolute risk difference (pp)')
    ax.get_xticklabels()[main].set(weight='bold',color=INK)
    y_grid(ax)
    ax.text(.99,.970,'Independent 256-path reference',transform=ax.transAxes,
            fontsize=8.9,ha='right',va='top',color=MUTED)


def seeds(fig):
    data = pd.read_csv(HERE/'seeds_continuous.csv').sort_values('seed')
    assert list(data.seed)==[1,2,3,4,5]
    assert data.covered.nunique()==data.reference_events.nunique()==1
    counts = data.iloc[0]
    heading(fig,.535,.476,'(d) Inference seeds',
            f'Continuous operation · {int(counts.covered)}/{int(counts.reference_events)} events covered for every seed')
    metrics = [
        ('alarms','Total alarms',[188,190,192,194,196],(187.4,198.1),'o',BLUE,.584),
        ('unmatched','Unmatched alarms',[62,64,66],(61.4,67.25),'s',RUST,.811),
    ]
    for col,title,ticks,ylim,marker,color,left in metrics:
        ax = fig.add_axes([left,.112,.151,.233])
        ax.scatter(data.seed,data[col],s=24,marker=marker,facecolor=color,
                   edgecolor=INK,linewidth=.5,zorder=3)
        for seed, count in zip(data.seed,data[col]):
            ax.annotate(str(int(count)),(seed,count),xytext=(0,5),textcoords='offset points',
                        ha='center',va='bottom',fontsize=8.5)
        ax.set(xlim=(.6,5.4),ylim=ylim,yticks=ticks,xticks=data.seed)
        ax.tick_params(axis='both',labelsize=9,length=2.5,pad=2.5)
        ax.set_title(title,pad=8,fontsize=10.2)
        y_grid(ax)
    fig.text(.775,.055,'Inference seed',ha='center',va='center',fontsize=10.5)


if __name__=='__main__':
    style()
    figure = plt.figure(figsize=(8.,6.3))
    radial(figure)
    step_refinement(figure)
    ensembles(figure)
    seeds(figure)
    for extension in ['pdf','svg','png']:
        figure.savefig(OUT/f'fig10_numerical_mc.{extension}',dpi=450)
    plt.close(figure)
