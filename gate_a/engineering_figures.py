"""Export the measured throughput and 1x normal shutdown traces for the Gate A report."""
import argparse
import gzip
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

def figures(evidence, h16path):
    out=evidence/"figures"
    out.mkdir(parents=True,exist_ok=True)
    decision=json.loads((evidence/"throughput/decision.json").read_text())
    ns=[1,2,3]
    screen=[decision["quick"][str(n)]["aggregate_rtf"] for n in ns]
    fig,ax=plt.subplots(figsize=(6.8,3.5),layout="constrained")
    bars=ax.bar(ns,screen,width=.55,color="#6a91a2",label="Common 6-episode screen")
    ax.bar_label(bars,fmt="%.3f",padding=3)
    for key,r in decision["formal"].items():
        ax.scatter(int(key)+.14,r["aggregate_rtf"],s=75,marker="D",color="#b64a23",label="50-episode validation")
        ax.annotate(f'{r["aggregate_rtf"]:.3f}',(int(key)+.14,r["aggregate_rtf"]),
                    xytext=(7,0),textcoords="offset points",va="center")
    ax.axhline(1.5,linestyle="--",color="#393c46",label="Operating margin 1.50")
    ax.set(xticks=ns,xlim=(.48,3.62),ylim=(0,max(screen+[x["aggregate_rtf"] for x in decision["formal"].values()])*1.2),
           xlabel="Concurrent Gazebo instances",ylabel="Aggregate end-to-end RTF")
    ax.legend(frameon=False,fontsize=8,loc="upper left")
    fig.savefig(out/"throughput.png",dpi=170)
    plt.close(fig)
    opener=gzip.open if h16path.suffix==".gz" else open
    with opener(h16path,"rt") as f:
        records=[r for line in f if (r:=json.loads(line)).get("stage")=="exit_center"]
    cases=[("1.0x_0.5deg","Four wheels at 0.5°: normal release"),
           ("0.0x_90.0deg","Four wheels at 90°: H16 stopped return")]
    fig,axes=plt.subplots(2,2,figsize=(10,5),layout="constrained",sharex="col")
    for col,(group,title) in enumerate(cases):
        rows=[r for r in records if r["group"]==group]
        if not rows: raise ValueError("missing actual trace: "+group)
        ts=[r["t"]-rows[0]["t"] for r in rows]
        axes[0,col].set_title(title,fontsize=10)
        for j,wheel in enumerate(("FL","FR","RL","RR")):
            axes[0,col].plot(ts,[math.degrees(r["angles"][j]) for r in rows],label=wheel,lw=1.2)
            axes[1,col].plot(ts,[abs(r["rpm"][j]) for r in rows],lw=1.2)
        if col==0:
            axes[0,col].axhspan(-1,1,color="#4e9770",alpha=.14)
            axes[0,col].legend(frameon=False,ncol=2,fontsize=8)
        axes[1,col].axhline(.5,color="#b64a23",linestyle="--",label="Stopped limit")
        axes[1,col].set_xlabel("Simulation seconds after exit request")
    axes[0,0].set_ylabel("Actual steering (deg)")
    axes[1,0].set_ylabel("Actual |drive RPM|")
    axes[1,1].legend(frameon=False)
    fig.savefig(out/"h16-exit.png",dpi=170)
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples",type=Path)
    parser.add_argument("--evidence",type=Path,default=Path("evidence/gate-a"))
    a=parser.parse_args()
    figures(a.evidence,a.samples)
