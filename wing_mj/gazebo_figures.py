"""Render representative Gazebo scorer tapes and source validation curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np

from gate_scene.geometry import WingSurface, obstacle, route
from .gazebo_replay import decisions, save_table, tick_flags
from .gazebo_release import RELEASE
from .gazebo_stats import read_rows
from .protocol import OUT, RUN

COLORS = ("#28578a","#138369","#8771a2","#ab4c51","#d17b29","#147ba8","#59636d")
LABELS = ("A0 · Mode 1","A1 · Mode 2","A2 · centre","A3 · pivot","A4 · pivot","A5 · Mode 5","A6 · stop")
INK = "#172938"


def style():
    plt.rcParams.update({"figure.facecolor":"white","axes.facecolor":"white","axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":INK,"text.color":INK,"axes.titlecolor":INK,
                         "font.size":9,"font.family":"DejaVu Sans","savefig.bbox":"tight","savefig.dpi":160})


def delivered(t):
    return None if t["delivered"] is None else t["delivered"]["action"]


def legend(fig):
    fig.legend([Line2D([],[],color=c,lw=4) for c in COLORS], LABELS,loc="lower center",ncol=7,
               frameon=False,fontsize=8,bbox_to_anchor=(.5,.005))


def trajectory(out,row,replay,surface):
    ticks,_,records = replay
    pts = np.asarray(route(row["route_angle"]))
    offset = pts[0].copy()
    pts = pts - offset
    use = [t for t in ticks if t["leg"] > 0]
    shown = use or ticks
    xy = np.array([t["true_pose"][:2] for t in shown]) - offset
    color = ["#adb7bc" if delivered(t) is None else COLORS[delivered(t)] for t in shown]
    fig,(ax,notes) = plt.subplots(1,2,figsize=(11.8,5.6),gridspec_kw={"width_ratios":[2.15,1]})
    fig.subplots_adjust(bottom=.13,right=.97,wspace=.13)
    bx,by = surface.boundary
    ax.scatter(bx-offset[0],by-offset[1],s=2,c="#c4cbd0",label="CAD wing edge")
    ax.plot(*pts.T,"--",color="#a6aeb0",lw=1.15)
    cx,cy,radius,_ = obstacle(row["route_angle"])
    ax.add_patch(plt.Circle((cx-offset[0],cy-offset[1]),radius,fc="#f1c5b6",ec="#994d40"))
    ax.add_collection(LineCollection(np.stack((xy[:-1],xy[1:]),axis=1),colors=color[1:],linewidth=2.7))
    for i,(x,y) in enumerate(pts,1):
        ax.plot(x,y,marker="+",ms=6,color=INK)
        ax.annotate(f"P{i}",(x,y),xytext=(5,5),textcoords="offset points",fontsize=8)
    bounds = np.vstack([xy,pts])
    ax.set_xlim(bounds[:,0].min()-.6,bounds[:,0].max()+.6)
    ax.set_ylim(bounds[:,1].min()-.75,bounds[:,1].max()+.75)
    ax.set(aspect="equal",xlabel="East from P1 (m)",ylabel="North from P1 (m)")
    ax.grid(alpha=.13)
    ax.set_title("P1 to P5 · executed macro actions" if use else "Approach only · P1 was not reached",loc="left")
    notes.set_axis_off()
    notes.text(0,.97,f"{row['method']}   /   {row['condition']}",transform=notes.transAxes,fontsize=16,weight="bold",va="top")
    notes.text(0,.87,f"Seed {row['seed']}   ·   fit {row['train_seed']}\n{row['reason']},  {row['elapsed_s']:.2f} s\nP5 error  {row['true_p5_mm']:.1f} mm",
               transform=notes.transAxes,va="top",linespacing=1.5)
    choices = [r for r in records if r["leg_before"]>0] or records
    first = {t["serial"]:t for t in reversed(shown)}
    choices = [r for r in choices if r["serial"] in first]
    picked = []
    switch = [r for i,r in enumerate(choices) if r["switch_s"] or i and r["executed"] != choices[i-1]["executed"]]
    for label,pool,key in [("Longest switch",switch,lambda r:-r["switch_s"]),
                           ("Closest approach",choices,lambda r:r["clearance_min_20ms_m"]),
                           ("Final decision",choices,lambda r:-r["end_s"])]:
        pool = [r for r in pool if r not in picked]
        if not pool:
            continue
        rec = min(pool,key=key)
        picked.append(rec)
        p = np.asarray(first[rec["serial"]]["true_pose"][:2])-offset
        index = len(picked)
        ax.scatter(*p,s=105,facecolors="white",edgecolors=INK,zorder=4)
        ax.text(*p,str(index),va="center",ha="center",zorder=5,fontsize=8)
        deg = "/".join(f"{rec[w+'_deg']:.0f}" for w in ("fl","fr","rl","rr"))
        notes.text(0,.65-.215*(index-1),
                   f"{index}. {label}  ·  {rec['start_s']:.2f} s  ·  A{rec['executed']}\n"
                   f"FL/FR/RL/RR   {deg}°\nsettled {int(rec['settled'])}   |   switch {rec['switch_s']:.2f} s\n"
                   f"min clearance  {1000*rec['clearance_min_20ms_m']:.1f} mm",
                   transform=notes.transAxes,va="top",fontsize=8.4,linespacing=1.22)
    legend(fig)
    fig.savefig(out/f"trajectory-{row['method']}-{row['condition']}.png")
    plt.close(fig)


def timeline(out, rows, datasets):
    fig,(g,wait,progress) = plt.subplots(3,1,figsize=(11,9),gridspec_kw={"height_ratios":[1,1.1,1.15]})
    colors = ("#345e82","#ad6b1b","#267f67","#8c5194")
    fig.subplots_adjust(hspace=.47,bottom=.105)
    for i,(row,(ticks,_,_)) in enumerate(zip(rows,datasets,strict=True)):
        start=ticks[0]["start_s"]
        seq=[delivered(t) for t in ticks]
        first=0
        for j in range(1,len(ticks)+1):
            if j==len(ticks) or seq[j]!=seq[first]:
                x=ticks[first]["start_s"]-start
                width=ticks[j-1]["end_s"]-ticks[first]["start_s"]
                g.broken_barh([(x,width)],(i-.28,.56),facecolors=COLORS[seq[first]] if seq[first] is not None else "#d8dfe2")
                first=j
        delta = np.array([t["end_s"]-t["start_s"] for t in ticks])
        time = np.array([t["end_s"]-start for t in ticks])
        stop = np.array([t["settled"] or any(tick_flags(t)) for t in ticks])
        wait.plot(time,np.cumsum(stop*delta),label=row["method"],color=colors[i],lw=1.7)
        wp = [0]
        times = [0.]
        for leg in range(1,5):
            at = next((t for t in ticks if t["leg"] >= leg),None)
            if at is not None:
                wp.append(leg);times.append(at["start_s"]-start)
        if row["p5_exit_result"]=="centered_and_released":
            wp.append(5);times.append(row["elapsed_s"])
        progress.plot(wp,times,"o-",color=colors[i],lw=1.4,label=row["method"],ms=4)
        if i==0:
            raw=[t["raw_steer_rad"] for t in ticks]
            pairs=[(float(np.max(np.abs(np.rad2deg(np.asarray(raw[k])-raw[k-1])))),k)
                   for k in range(1,len(ticks)) if raw[k] is not None and raw[k-1] is not None]
            if pairs:
                peak,j=max(pairs)
                if not np.isclose(peak,row["max_raw_request_jump_deg"],atol=1e-6):
                    raise ValueError("B2 raw spike differs from sealed safety maximum")
                g.plot(time[j],i,"v",color="#b03d30",zorder=5)
                g.annotate(f"B2 raw {peak:.2f}° at {time[j]:.2f} s",(time[j],i),
                           xytext=(5,13),textcoords="offset points",color="#943b31")
        g.text(row["elapsed_s"]+.55,i,f"{row['elapsed_s']:.1f}s",va="center",fontsize=8)
    g.set_yticks(range(len(rows)),[r["method"] for r in rows])
    g.set_ylim(-.6,3.55);g.set_xlim(0,max(r["elapsed_s"] for r in rows)+10)
    wait.set_xlim(g.get_xlim());wait.set_xlabel("Mission simulation time (s)");g.set_xlabel("Mission simulation time (s)")
    wait.set_ylabel("Cumulative standstill or\nH16 transition (s)");wait.legend(ncol=4,frameon=False)
    progress.set_xticks(range(6),["Start","P1 held","P2","P3","P4","P5 released"])
    progress.set_ylabel("Cumulative mission time (s)")
    progress.grid(axis="y",alpha=.2);wait.grid(axis="y",alpha=.2)
    g.set_title(f"Same Gazebo scenario {rows[0]['seed']}  ·  {rows[0]['condition']}",loc="left",weight="bold")
    legend(fig);fig.savefig(out/"timeline-friction.png");plt.close(fig)


def convergence(out):
    fig,axs=plt.subplots(2,3,figsize=(12,6.5),sharex="col")
    for col,method in enumerate(("b5","m1","m2")):
        for fit in json.loads((OUT/"target-protocol.json").read_text())["fits"]:
            area=RUN/str(fit)/method
            pts = []
            pattern="fit-*/validation.json" if method=="m1" else "fit-*.json"
            for f in area.glob(pattern):
                p=json.loads(f.read_text())
                if method=="m1": pts.append((p["episodes"],p["variants"][method]))
                elif method=="b5": pts.append((p["episodes"],p))
                elif "validation" in p: pts.append((p["episodes"],p["validation"]))
            if not pts: raise ValueError(f"missing source validation {fit} {method}")
            pts.sort(key=lambda v:v[0])
            x=[n for n,_ in pts]
            axs[0,col].plot(x,[s["success"]/s["n"] for _,s in pts],"o-",ms=3,label=str(fit))
            axs[1,col].plot(x,[s["capped_iqm_s"] for _,s in pts],"o-",ms=3)
        axs[0,col].set_title(method.upper());axs[0,col].set_ylim(-.05,1.05);axs[1,col].set_xlabel("Training episodes")
    axs[0,0].set_ylabel("Source validation\nsuccess fraction");axs[1,0].set_ylabel("Capped elapsed IQM (s)")
    axs[0,-1].legend(title="Initialization",fontsize=8,frameon=False)
    fig.tight_layout();fig.savefig(out/"source-validation.png");plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(10,6.5),sharex="col")
    for col,(primary,variant) in enumerate((("m1","m1-no-residual"),("m2","m2-no-steer"))):
        for j,fit in enumerate(json.loads((OUT/"target-protocol.json").read_text())["fits"]):
            for name,line in ((primary,"-"),(variant,"--")):
                area=RUN/str(fit)/("m1" if primary=="m1" else name)
                pattern="fit-*/validation.json" if primary=="m1" else "fit-*.json"
                points=[]
                for path in area.glob(pattern):
                    q=json.loads(path.read_bytes())
                    val=q["variants"][name] if primary=="m1" else q.get("validation")
                    if val is not None:points.append((q["episodes"],val))
                points.sort(key=lambda t:t[0])
                if not points:raise ValueError(f"no validation evidence for {name} fit {fit}")
                x=[n for n,_ in points]
                style=dict(color=f"C{j}",linestyle=line,marker=".",linewidth=1.3)
                axs[0,col].plot(x,[v["success"]/v["n"] for _,v in points],**style)
                axs[1,col].plot(x,[v["capped_iqm_s"] for _,v in points],label=f"{fit} {name}",**style)
        axs[0,col].set(title=f"{primary.upper()} and {variant}",ylim=(-.05,1.05))
        axs[1,col].set_xlabel("Source training episodes")
        axs[1,col].legend(fontsize=6.5,ncol=2,frameon=False)
    axs[0,0].set_ylabel("Validation success fraction")
    axs[1,0].set_ylabel("Capped time IQM (s)")
    fig.tight_layout();fig.savefig(out/"source-ablation-validation.png",dpi=160);plt.close(fig)


def render(root,out):
    style()
    protocol=json.loads((OUT/"target-protocol.json").read_text())
    data=read_rows(root,protocol)
    fit=json.loads(RELEASE.read_text())["selected_on_source"]
    sample=next(s for s in protocol["scenarios"] if s["layout"]=="parallel" and s["angle"]==-30)
    out.mkdir(parents=True,exist_ok=True)
    surf=WingSurface()
    for field in ("nominal","friction"):
        view=[]
        rows=[]
        for method in ("B2","B4","M1","M2"):
            row=data[(method,fit.get(method),sample["seed"],field)]
            rep=decisions(root,row)
            if method in ("M1","M2"):
                trajectory(out,row,rep,surf)
                save_table(out,f"{method}-{field}",row,rep)
            view.append(rep);rows.append(row)
        if field=="friction":timeline(out,rows,view)
    convergence(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-root",default=RUN/"gazebo-target",type=Path)
    p.add_argument("--out",default=OUT/"target",type=Path)
    a=p.parse_args();render(a.run_root,a.out)
