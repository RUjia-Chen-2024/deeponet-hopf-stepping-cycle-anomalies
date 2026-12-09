"""Six-panel figure from the archived 5-ms split-solver forecast for Pt_33_FD33_4."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from pathlib import Path
import os
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HOPF_FIGURE_DIR", HERE.parent / "generated"))
OUT.mkdir(parents=True, exist_ok=True)

RUN = Path(os.environ.get("HOPF_STUDY_ROOT", HERE.parents[1] / "FOG_final_fit2s"))
RECORD = "Pt_33_FD33_4"
CASE = RUN / "warning/results" / ("case_" + RECORD)
sys.path.insert(0, str(RUN / "rollout/frozen"))
from history_window import history_specification, network_histories

case = json.loads((CASE / "case.json").read_text())
settings = json.loads((RUN / "records" / RECORD / "peak_calibration.json").read_text())
with np.load(CASE / "paths.npz") as saved:
    data = {key: saved[key] for key in saved}
origin = float(data["origin"])
onset = case["reference_onset_s"]
deadline = case["first_deadline_offset_s"]
s = data["s"]
raw = data["raw"]
events = data["event"]
n = len(events)
event2 = events <= 2 + 1e-9
radius = np.linalg.norm(data["z"], axis=-1)
curve = data["coefficients"]
sec = np.arange(1,6)
counts = (events[:,None] <= sec+1e-9).sum(0)
ids = case["representative_path_ids"]
tp, risks = data["origin_times"], data["risks"]
previous = case["previous_origin_s"]
i, = np.flatnonzero(np.isclose(tp,origin,atol=1e-8,rtol=0))
assert radius.shape == (128,501) and curve.shape == (100,3) and np.isfinite(radius).all()
assert np.allclose(radius[:,0],radius[0,0]) and not np.isnan(events).any()
assert np.all(np.diff(counts) >= 0) and event2[ids[0]] and not event2[ids[1]]
assert np.isclose(tp[i-1], previous) and risks[i-1] > .80 and risks[i] > .80
assert np.any(np.isclose(data["alarm_times"],origin)) and np.allclose(deadline+case["peak_age_s"],settings["abnormal_gap"])
assert np.isclose(onset-origin,case["lead_s"]) and np.allclose(s,np.arange(501)*.01)

# Use the published history constructor in force units. Its affine normalization
# commutes with block averaging; verify the model's standardized input separately.
blocks = raw[:len(raw)//5*5].reshape(-1,5,3)
bt = blocks[:,-1,0]
block_id, = np.flatnonzero(np.isclose(bt,origin,atol=1e-8,rtol=0))
spec = history_specification(raw[:,0],5,history_cycles=1.,cycle=settings["cycle"])
assert (spec["raw_samples"],spec["input_blocks"],spec["oldest_block_samples"]) == (114,23,4)
v = blocks[:,:,1:].mean(1)
fit = v[:settings["calibration_stop"]//5]
mu, scale = fit.mean(0), fit.std(0).clip(1e-6)
h = network_histories(v,raw,[block_id],5,np.zeros(2),np.ones(2),spec)[0]
std = network_histories(((v-mu)/scale).astype("float32"),raw,[block_id],5,mu,scale,spec)[0]
np.testing.assert_allclose(h,std*scale+mu,atol=2e-5,rtol=0)
ht = bt[block_id-22:block_id+1]
start = origin-spec["duration_seconds"]

BLUE, ORANGE, RED, TEAL, GREY, GREEN = "#2878B5","#E68632","#C83E4D","#218C8D","#626B73","#1B8A5A"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12.1,
                     "axes.labelsize":10.5,"legend.fontsize":8.6,"xtick.labelsize":9,
                     "ytick.labelsize":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titlelocation":"left","axes.titleweight":"bold",
                     "pdf.fonttype":42,"svg.fonttype":"none"})
fig=plt.figure(figsize=(16.5,9.5),facecolor="white")
gs=fig.add_gridspec(2,3,left=.054,right=.986,bottom=.097,top=.876,wspace=.255,hspace=.49)
a=fig.add_subplot(gs[0,0])
pg=gs[0,1].subgridspec(3,1,hspace=.17)
b=[fig.add_subplot(pg[j]) for j in range(3)]
c=fig.add_subplot(gs[0,2])
d=fig.add_subplot(gs[1,0])
e=fig.add_subplot(gs[1,1])
f=fig.add_subplot(gs[1,2])
fig.suptitle("A test-segment warning case: participant 33, trial 4",y=.981,fontsize=18,weight="bold")
fig.text(.5,.939,f"Forecast at {origin:.2f} s   ·   128 split-solver paths over 5 s   ·   2-s event window",
         ha="center",va="center",fontsize=11,color=GREY)

a.set_title("(a) Observed input and later measurements")
end=onset+.46
a.axvspan(start,origin,color="#DCEBF5",alpha=.72,zorder=0)
sel=(bt>origin+1e-8)&(bt<=end)
for j,(name,col) in enumerate([("X",BLUE),("Y",ORANGE)]):
    a.plot(ht,h[:,j],color=col,lw=1.7,label=name+" force")
    a.plot(bt[sel],v[sel,j],color=col,ls="--",lw=1.3)
a.axvline(origin,color=GREY,ls=":",lw=1.1)
a.axvline(onset,color=RED,ls="--",lw=1.15)
a.set(xlabel="Recording time (s)",ylabel="Paired force (native units)",xlim=(start-.025,end))
a.margins(y=.20)
a.text(.02,.97,"Input history",va="top",transform=a.transAxes,color=BLUE)
a.text(.49,.97,"Later observations",va="top",transform=a.transAxes,color=GREY)
a.legend(loc="lower right",ncol=2,framealpha=.9)

labels=[(r"Radial $\beta$","#73558B"),(r"$f$ (Hz)",BLUE),(r"Diffusion $\sigma$",TEAL)]
for j,(ax,(label,col)) in enumerate(zip(b,labels)):
    ax.stairs(curve[:,j],np.linspace(0,5,101),baseline=None,color=col,lw=1.65)
    ax.set(ylabel=label,xlim=(0,5),xticks=range(6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.ticklabel_format(axis="y",style="plain",useOffset=False)
    ax.tick_params(axis="x",bottom=(j==2),labelbottom=(j==2))
    ax.grid(axis="y",alpha=.2)
b[0].set_title("(b) DeepONet parameter forecasts")
b[-1].set_xlabel("Time since forecast origin (s)")

c.set_title("(c) Stochastic radial evolution")
for use,col,label in [(event2,RED,"Event by 2 s"),(~event2,BLUE,"No event by 2 s")]:
    c.plot(s,radius[use].T,color=col,alpha=.08 if use.sum()>10 else .35,lw=.7,zorder=1)
    q=np.quantile(radius[use],[.1,.5,.9],axis=0)
    c.fill_between(s,q[0],q[2],color=col,alpha=.15,lw=0)
    c.plot(s,q[1],color=col,lw=1.85,label=f"{label}  (n = {use.sum()})")
c.scatter(0,radius[0,0],s=24,c="#192630",zorder=4,clip_on=False)
c.set(xlim=(0,5),ylabel=r"Latent radius $\|Z\|$",xlabel="Forecast time (s)",ylim=(-.025,radius.max()*1.22))
c.legend(loc="upper left",title="Median and 10th–90th percentiles",title_fontsize=8.5,framealpha=.93)

d.set_title("(d) Decoded signal and accepted peaks")
delta=np.abs(data["force"][...,0]-data["force"][...,1])
for path,col in zip(ids,[RED,BLUE]):
    y=delta[path]
    d.plot(s[1:],y,color=col,lw=1.15,label=f"Path {path} · onset at {events[path]:.3f} s")
    p=data["peaks"][data["offsets"][path]:data["offsets"][path+1]]
    ix=np.rint(p/.01).astype(int)-1
    np.testing.assert_allclose(s[1:][ix],p,atol=1e-6)
    d.scatter(p,y[ix],marker="^",s=42,facecolor="white",edgecolor=col,lw=1.2,zorder=4)
d.axvline(deadline,color=RED,lw=1,ls="--",label=f"Initial deadline · {deadline:.3f} s")
d.axhline(settings["height"]*data["peak_scale"].item(),ls=":",lw=1.1,color=GREY,label="Peak-height cutoff")
d.set(xlim=(0,5),ylim=(0,max(delta[ids].max(),settings["height"]*data["peak_scale"].item())*1.35),
      xlabel="Forecast time (s)",ylabel=r"Decoded force difference $|\hat{x}-\hat{y}|$")
d.legend(loc="upper right",fontsize=8.2,framealpha=.92)

e.set_title("(e) Cumulative paths with a new anomaly")
bars=e.bar(sec,counts,width=.62,color=[BLUE,RED,BLUE,BLUE,BLUE])
e.bar_label(bars,padding=4,fontsize=10,weight="bold")
e.text(2,counts[1]/2,f"2-s risk\n{counts[1]/n:.1%}",ha="center",va="center",color="white",fontsize=8.7,weight="bold")
e.set(xticks=sec,ylim=(0,145),yticks=[0,32,64,96,128],xlabel="Time since forecast origin (s)",ylabel="Cumulative paths (out of 128)")

f.set_title("(f) Rolling risk, confirmed warning, and onset")
view=(tp>=origin-1.35)&(tp<onset)
tx,risk=tp[view],risks[view]
for ix in np.split(np.arange(len(tx)),np.flatnonzero(np.diff(tx)>.075)+1):
    f.plot(tx[ix],risk[ix],color="#343B44",lw=1.25,marker="o",ms=2.6,mfc="white",mew=.6)
f.axhline(.8,color=ORANGE,ls="--",lw=1.2,label="Threshold 0.80")
f.axvline(origin,color=GREEN,ls="-.",lw=1.0)
f.axvline(onset,color=RED,ls="--",lw=1.2,label="Reference onset")
f.scatter(previous,risks[i-1],marker="o",s=42,facecolor="white",edgecolor=GREY,zorder=4,label="First exceedance")
f.scatter(origin,risks[i],marker="*",s=105,color=GREEN,zorder=5,label="Confirmed warning")
for alarm in data["alarm_times"]:
    if tx[0] <= alarm < onset and abs(alarm-origin)>1e-8:
        ix,=np.flatnonzero(np.isclose(tp,alarm,rtol=0,atol=1e-8))
        f.scatter(alarm,risks[ix],marker="*",s=52,facecolor="white",edgecolor=GREEN,zorder=4,
                  label="Later warning")
f.annotate("",xy=(onset,.17),xytext=(origin,.17),arrowprops=dict(arrowstyle="<->",color=GREEN,lw=1.25))
f.text((origin+onset)/2,.2,f"{onset-origin:.3f}-s lead",ha="center",color=GREEN,fontsize=9.4)
f.set(xlim=(tx[0],onset+.12),ylim=(-.04,1.25),yticks=[0,.25,.5,.75,1],
      xlabel="Forecast origin time (s)",ylabel="Probability of onset within 2 s")
f.legend(loc="upper left",ncol=2,fontsize=8.1,framealpha=.9,columnspacing=.9)
for ax in (a,c,d,e,f):
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.20)
fig.text(.5,.027,"The network uses 1.13 s of force history. Triangles mark accepted peaks. "
         "The warning is confirmed at the second consecutive risk above 0.80.",ha="center",color=GREY,fontsize=9.7)
for ext in ("svg","pdf","png"):
    fig.savefig(OUT/("fig3_split_case."+ext),dpi=240,facecolor="white")
plt.close(fig)
