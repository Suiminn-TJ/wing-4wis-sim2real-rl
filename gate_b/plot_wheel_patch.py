"""Plot the registered routes and diagnostic P4/202 time comparisons."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def main():
    evidence=Path(__file__).resolve().parents[1]/"evidence"
    root=evidence/"gate-b/patch"
    rigid=[r for r in map(json.loads,(evidence/"gate-a/mission/episodes.jsonl").read_text().splitlines())
           if r["route_angle"]==-30 and r["kind"]=="route"]
    rigid.sort(key=lambda r:r["seed"])
    with (evidence/"gate-a/figures/paired-seeds.csv").open() as file:
        paired={r["condition"]:float(r["time_saved_s"]) for r in csv.DictReader(file)
                if r["kind"]=="turn" and r["seed"]=="202"}
    names=["Rigid wheel","Compliant tire","Micro-suspension"]
    support=[[r["four_wheel_fraction"]*100 for r in rigid]]
    gain=[[paired[c] for c in ("parallel","diagonal")]]
    for profile in ("compliant","suspension"):
        data=json.loads((root/profile/"joint-patch-review.json").read_text())
        routes=sorted((r for r in data["runs"] if r["kind"]=="route"),key=lambda r:r["seed"])
        support.append([r["four_wheel_fraction"]*100 for r in routes])
        gain.append([data["pairs"][c]["gain_s"] for c in ("parallel","diagonal")])
    current=json.loads((root/"contemporary-rigid/summary.json").read_text())
    gain.insert(1,[current["pairs"][c]["gain_s"] for c in ("parallel","diagonal")])
    colors=["#146b69","#be582d"]
    fig,(left,right)=plt.subplots(1,2,figsize=(12.8,4.5),layout="constrained")
    for ax,values,labels,fmt in ((left,support,("Route seed 101","Route seed 102"),"%.2f"),
                                  (right,gain,("Parallel steering","Diagonal steering"),"%+.2f")):
        ix=np.arange(len(values))
        for i in range(2):
            bars=ax.bar(ix+(i-.5)*.34,np.asarray(values)[:,i],.32,label=labels[i],color=colors[i])
            ax.bar_label(bars,fmt=fmt,padding=3,fontsize=8)
        ax.set_xticks(ix,names if ax is left else ["Rigid\narchive","Rigid\nreplay","Compliant\ntire","Micro-\nsuspension"],fontsize=9)
        ax.spines[["right","top"]].set_visible(False)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncols=2,frameon=False,fontsize=9)
        ax.grid(axis="y",alpha=.14)
    left.axhline(95,color="#414141",linestyle="--",linewidth=1)
    left.text(-.32,92,"95% gate",fontsize=8,ha="left",va="top")
    left.set_ylim(0,112)
    left.set_ylabel("Four-wheel-contact time (%)")
    left.set_title("Entire primary route · 1 ms samples",loc="left",fontsize=11)
    right.axhline(0,color="#414141",linewidth=1)
    right.set_title("P4 turn · registered diagnostic seed 202",loc="left",fontsize=11)
    right.set_ylabel("Time saved by rear-right pivot (sim s)")
    right.set_ylim(-1.5,3.1)
    fig.suptitle("Wing support and maneuver ranking after wheel-model changes",fontsize=14)
    fig.savefig(root/"physical-replay.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    main()
