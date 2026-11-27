"""Render Gate A trajectories, paired effects and the complete recorded attempt matrix."""
import argparse
import csv
import gzip
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

from gate_a.statistics import METHODS, calculate, read_design, read_rows, safe
from gate_scene.geometry import TAG, WingSurface, entry, obstacle, projected_box, route

INK = "#213047"
GREEN = "#087c71"
RED = "#c35742"
GOLD = "#cd9946"


def finish(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def outcomes(rows, pairs, out):
    if not rows: return
    def block(r):
        name = "continuous route" if r["kind"]=="route" else (
            "stop / rolling supplement" if r["condition"] in ("stopped","rolling") else "primary")
        return r["kind"], str(r.get("route_angle","")), name
    panels = sorted({block(r) for r in rows})
    counts = [len({(r["condition"], r["method"]) for r in rows if block(r)==g}) for g in panels]
    by_max = max(len({r["seed"] for r in rows if block(r)==g}) for g in panels)
    fig,axes=plt.subplots(len(panels),1,squeeze=False,
        figsize=(min(18,max(7.5,.32*by_max+3)),max(4,.36*sum(counts)+1.2*len(panels)+1.3)),
        gridspec_kw={"height_ratios":[n+1 for n in counts]})
    def failure_label(r):
        reason=str(r.get("reason") or "unclassified failure")
        return "safety/evidence gate" if reason=="success" else reason.replace("_"," ")
    reasons=sorted({failure_label(r) for r in rows if r.get("valid_start") and not safe(r)})
    palette=["#b64940","#914a7c","#cb6946","#785385","#ad5b73","#845f42"]
    colors=["#ecedef",GREEN,GOLD]+[palette[i%len(palette)] for i in range(len(reasons))]
    labels=["Missing within block","Safe completion","Invalid start"]+reasons
    unmatched = {(p["kind"],p["route_angle"],p["condition"],p["seed"]) for p in pairs if
                 p["exclusion"] in ("unmatched initial pose/steering","missing/nonfinite initial feedback",
                                    "rolling start below stopped band","static start above stopped band")}
    sensor_mismatch = {(p["kind"],p["route_angle"],p["condition"],p["seed"]) for p in pairs
                       if p["exclusion"]=="inadequate cloud/IMU coverage"}
    for ax,g in zip(axes[:,0],panels):
        batch=[r for r in rows if block(r)==g]
        expected=[p for p in pairs if (p["kind"],str(p["route_angle"]),
                  "primary" if p["block"]=="primary" else "stop / rolling supplement")==g]
        groups=sorted({(r["condition"],r["method"]) for r in batch} |
                      {(p["condition"],m) for p in expected for m in METHODS[p["kind"]]})
        seeds=sorted({int(r["seed"]) for r in batch} | {p["seed"] for p in expected})
        data=np.zeros((len(groups),len(seeds)),dtype=int)
        mismatch=[]
        sensor=[]
        for r in batch:
            i=groups.index((r["condition"],r["method"])); col=seeds.index(int(r["seed"]))
            if data[i,col]: raise ValueError(f"duplicate recorded status for {g}, seed {r['seed']}")
            data[i,col]=1 if safe(r) else (3+reasons.index(failure_label(r)) if r.get("valid_start") else 2)
            evidence_key = (r["kind"],r.get("route_angle"),r["condition"],r["seed"])
            if evidence_key in unmatched: mismatch.append((col,i))
            if evidence_key in sensor_mismatch: sensor.append((col,i))
        ax.imshow(data,aspect="auto",interpolation="nearest",cmap=ListedColormap(colors),vmin=-.5,vmax=len(colors)-.5)
        if mismatch:
            x,y=zip(*mismatch); ax.scatter(x,y,marker="x",s=20,c=INK,lw=.8)
        if sensor:
            x,y=zip(*sensor); ax.scatter(x,y,marker="D",s=28,facecolors="none",edgecolors=INK,lw=1.2)
        step=max(1,math.ceil(len(seeds)/16))
        ax.set_xticks(np.arange(0,len(seeds),step),[str(x) for x in seeds[::step]],rotation=25,ha="right",fontsize=8)
        ax.set_yticks(range(len(groups)),[f"{c} · {m}" for c,m in groups],fontsize=9)
        ax.set_title(f"{g[0]} · {g[2]} · {g[1]}°",loc="left",weight="bold",fontsize=10)
    handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)]
    handles.append(Line2D([],[],marker="x",c=INK,ls="",label="Initial states unmatched"))
    if sensor_mismatch:
        handles.append(Line2D([],[],marker="D",c=INK,markerfacecolor="none",ls="",label="Pair excluded by sensor coverage"))
    fig.suptitle("All recorded attempts by seed",x=.02,ha="left",weight="bold")
    fig.legend(handles=handles,ncol=3,loc="lower center",frameon=False)
    fig.tight_layout(rect=[0,.045+.025*math.ceil(len(handles)/3),1,.965])
    finish(fig,out/"all-attempts.png")


def effect_plot(summary,pairs,out):
    effects=summary["effects"]
    if not effects: return
    fig,axs=plt.subplots(1,2,figsize=(11,max(3.4,.65*len(effects)+1.9)),sharey=True)
    for ax,field,scale,xlabel in zip(axs,("time_saved_s","extra_clearance_m"),(1,100),
                                   ("Time saved by candidate (s)","Extra minimum clearance (cm)")):
        ax.axvline(0,c="#617184",lw=.9,ls="--")
        for i,e in enumerate(effects):
            est=e[field]
            points=[p[field]*scale for p in pairs if p["included"] and p["kind"]==e["kind"]
                    and p["condition"]==e["condition"] and p["route_angle"]==e["route_angle"]]
            if not points:
                ax.text(.015,i,"No qualified pair",color="#737780",fontsize=8,transform=ax.get_yaxis_transform(),va="center")
                continue
            jitter=np.linspace(-.12,.12,len(points)) if len(points)>1 else np.array([0])
            ax.scatter(points,i+jitter,color="#9aaeae",alpha=.65,s=13,lw=0)
            low,high=np.asarray(est["ci95"])*scale
            ax.plot((low,high),(i,i),color=GREEN,lw=2.4)
            ax.scatter(est["median"]*scale,i,c=INK,s=30,zorder=4)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x",alpha=.15)
        ax.spines[["top","right","left"]].set_visible(False)
    names=[f"{e['candidate']} vs {e['reference']} · {e['condition']}\n{e['route_angle']}°  |  n={e['time_saved_s']['n']}" for e in effects]
    axs[0].set_yticks(range(len(effects)),names,fontsize=9)
    axs[0].set_ylim(len(effects)-.5,-.5)
    fig.suptitle("Paired time and clearance differences",x=.02,ha="left",weight="bold")
    fig.text(.02,.005,"Points: seed pairs. Dark marker: median. Line: 95% paired bootstrap interval.",fontsize=9,color=INK)
    fig.tight_layout(rect=[0,.06,1,.95])
    finish(fig,out/"paired-effects.png")


def trace_data(r,mission,columns):
    name=r.get("trace")
    if not name: return np.empty((0,len(columns)))
    base=mission.resolve()
    path=(base/name).resolve()
    if not path.is_relative_to(base): raise ValueError(f"Trace escapes mission directory: {name}")
    if not path.is_file(): raise FileNotFoundError(path)
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8") as fp:
        return np.array([tuple(float(s[c]) for c in columns) for s in csv.DictReader(fp)],dtype=float).reshape(-1,len(columns))


def routes_plot(rows,mission,out):
    cases=[r for r in rows if r["kind"]=="route"]
    if not cases: return
    angles=sorted(set(int(r["route_angle"]) for r in cases))
    fig,axes=plt.subplots(1,len(angles),figsize=(5.8*len(angles),6),squeeze=False)
    bx,by=WingSurface().boundary
    for ax,angle in zip(axes[0],angles):
        planned=np.array(route(angle))
        extent=np.vstack((planned,np.array(entry(angle)),np.array(TAG[:2])))
        ax.scatter(bx,by,s=5,c="#bbc1c6",marker=".",alpha=.55,lw=0)
        ax.plot(planned[:,0],planned[:,1],color="#455e79",lw=1.4,ls="--",zorder=3)
        ax.scatter(planned[:,0],planned[:,1],s=15,c=INK,zorder=5)
        for idx,(x,y) in enumerate(planned,1):
            ax.annotate(str(idx),(x,y),xytext=(4,4),textcoords="offset points",fontsize=8,color=INK)
        cx,cy,rad,_=obstacle(angle)
        ax.add_patch(Circle((cx,cy),rad,color=GOLD,zorder=5))
        ax.scatter(*TAG[:2],marker="*",s=75,c="#926b90",zorder=4)
        ax.scatter(*entry(angle),marker="o",s=34,facecolors="white",edgecolors=INK,zorder=6)
        for r in sorted((r for r in cases if r["route_angle"]==angle),key=lambda x:(not safe(x),x["seed"])):
            tv=trace_data(r,mission,("x","y"))
            if not len(tv):continue
            mask=np.isfinite(tv).all(axis=1)
            if mask.any():
                extent=np.vstack((extent,np.nanmin(tv[mask],axis=0),np.nanmax(tv[mask],axis=0)))
            good=safe(r)
            ax.plot(tv[:,0],tv[:,1],color=GREEN if good else RED,lw=1.0,alpha=.38 if good else .65)
            if not good and mask.any(): ax.scatter(*tv[mask][-1],marker="x",s=24,c=RED,zorder=5)
        ax.set_xlim(extent[:,0].min()-.8,extent[:,0].max()+.8)
        ax.set_ylim(extent[:,1].min()-.8,extent[:,1].max()+.8)
        ax.set_aspect("equal"); ax.set_title(f"Route registration {angle}°",loc="left",weight="bold")
        ax.set_xlabel("World x (m)"); ax.set_ylabel("World y (m)")
        ax.ticklabel_format(axis="both",useOffset=False)
        ax.grid(alpha=.12)
    handles=[Line2D([],[],c="#455e79",ls="--",label="Five-waypoint reference"),
        Line2D([],[],c=GREEN,label="Completed"),Line2D([],[],c=RED,label="Failed"),
        Line2D([],[],marker="o",markerfacecolor="white",c=INK,ls="",label="Entry"),
        Line2D([],[],marker="*",c="#926b90",ls="",label="Marker"),
        Patch(color=GOLD,label="Support obstacle"),Line2D([],[],marker=".",c="#a4aab1",ls="",label="Wing boundary")]
    fig.legend(handles=handles,loc="lower center",ncol=4,frameon=False)
    fig.tight_layout(rect=[0,.12,1,1])
    finish(fig,out/"inspection-routes.png")


def maneuver_paths(rows, mission, out, posthoc=False):
    design = read_design(mission)
    if not design:
        return
    seed = 202 if posthoc else int(design["seeds"][0])
    kinds = ("turn",) if posthoc else ("dock","turn")
    angle = int(design["angle"])
    cases = [r for r in rows if r["kind"] in kinds and int(r["seed"])==seed
             and r["condition"] in ("parallel","diagonal") and r["route_angle"]==angle]
    if not cases:
        return
    fig, axes = plt.subplots(len(kinds),2,figsize=(11,6.6) if posthoc else (9.3,8),
                             squeeze=False,sharex=True,sharey=True)
    colors = {"omni":GREEN,"turn_drive":"#a65a38","pivot":"#366fab","center":"#aa5764"}
    extent = [np.array([[0.,0.]])]
    annotations = {}
    for i,kind in enumerate(kinds):
        spec = design["cases"][kind]
        origin = np.array(spec["start"][:2])
        goal = np.array(spec["goal"][:2]) - origin
        for j,cond in enumerate(("parallel","diagonal")):
            ax = axes[i,j]
            ax.scatter(0,0,marker="o",c=INK,s=15,zorder=6)
            ax.scatter(*goal,marker="*",c=INK,s=65,zorder=6)
            extent.append(goal.reshape(1,2))
            if kind=="turn":
                cx,cy,r,_ = obstacle(angle)
                delta=np.array([cx,cy])-origin
                ax.add_patch(Circle(delta,r,facecolor=GOLD,alpha=.7))
                extent.append(np.vstack((delta-r,delta+r)))
            details=[]
            for row in sorted((r for r in cases if r["kind"]==kind and r["condition"]==cond),
                              key=lambda r:METHODS[kind].index(r["method"])):
                pose = trace_data(row,mission,("x","y","yaw","roll","pitch"))
                pose = pose[np.isfinite(pose).all(axis=1)]
                if not len(pose): continue
                xy = pose[:,:2]-origin
                color = colors[row["method"]]
                if posthoc:
                    angles=", ".join(f"{math.degrees(x):.1f}" for x in row["start_angles"])
                    details.extend([f"{row['method']}   T = {row['elapsed_s']:.2f} s   clearance = {1000*row['min_clearance_m']:.1f} mm",
                                    f"FL, FR, RL, RR (°) = [{angles}]"])
                ax.plot(*xy.T,c=color,lw=1.75)
                extent.append(xy)
                if not safe(row): ax.scatter(*xy[-1],marker="x",c=color,s=48,zorder=6)
                if kind=="turn":
                    for k in sorted({0,len(pose)//2,len(pose)-1}):
                        ox,oy,c,s,l,w = projected_box(*pose[k])
                        signed=np.array([[-l,-w],[l,-w],[l,w],[-l,w],[-l,-w]])
                        poly=signed@np.array([[c,s],[-s,c]])+np.array([ox,oy])-origin
                        ax.plot(*poly.T,color=color,lw=.8,alpha=.31)
                        extent.append(poly)
            if details:
                annotations[(i,j)] = "\n".join(details)
            ax.set_title(f"{'P1 docking' if kind=='dock' else 'P4 turn'} · {cond}",loc="left",weight="bold")
            ax.set_aspect("equal",adjustable="box")
            ax.grid(alpha=.14)
    ex=np.vstack(extent)
    for ax in axes.flat:
        ax.set_xlim(ex[:,0].min()-.045,ex[:,0].max()+.045)
        ax.set_ylim(ex[:,1].min()-.045,ex[:,1].max()+.045)
    for ax in axes[-1]: ax.set_xlabel("World x from initial reference (m)")
    for ax in axes[:,0]: ax.set_ylabel("World y from initial reference (m)")
    handles=[Line2D([],[],c=colors[m],label=m) for k in kinds for m in METHODS[k]]
    handles += [Line2D([],[],marker="o",color=INK,ls="",label="Initial reference"),
               Line2D([],[],marker="*",color=INK,ls="",label="Goal"),Line2D([],[],marker="x",color=INK,ls="",label="Failed endpoint"),
               Patch(color=GOLD,label="Support obstacle")]
    title = "Post hoc P4 example" if posthoc else "Body paths and three sampled P4 footprints"
    fig.suptitle(f"{title} · seed {seed}",x=.045,y=.975,ha="left",weight="bold")
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.93),ncol=4,
               frameon=False,fontsize=9)
    fig.subplots_adjust(left=.09,right=.98,wspace=.12,hspace=.20,
                        top=.775 if posthoc else .805,bottom=.28 if posthoc else .085)
    for (i,j),label in annotations.items():
        fig.text(axes[i,j].get_position().x0,.153,label,fontsize=9,linespacing=1.35,ha="left",va="top")
    finish(fig,out/("posthoc-p4-seed202.png" if posthoc else "paired-body-paths.png"))


def contact_raster(rows, mission, out):
    cases=sorted((r for r in rows if r["kind"]=="route" and int(r["route_angle"])==-30),key=lambda r:(r.get("coverage_valid") is False,r["seed"]))
    if not cases: return
    row=cases[0]
    root=mission.resolve()
    source=(root/"runs"/row["run"]/"score/contact-runs.csv.gz").resolve()
    if not source.is_relative_to(root): raise ValueError(f"Contact evidence escaped mission folder: {source}")
    step_ns=1_000_000
    t0=int(round(row["start_t"]*1e9))
    count=round((row["end_t"]-row["start_t"])*1000)
    if count<=0: raise ValueError("Episode has no scored contact steps")
    # -1 marks missing raw data. Bounds are (episode start, episode end].
    data=np.full((4,count),-1,dtype=np.int8)
    with gzip.open(source,"rt") as fp:
        for rec in csv.DictReader(fp):
            if rec["id"]!=row["id"]:continue
            first,last=int(rec["first_ns"]),int(rec["last_ns"])
            lo=(first-t0)//step_ns-1
            hi=(last-t0)//step_ns
            if ((first-t0)%step_ns or (last-t0)%step_ns or not 0<=lo<hi<=count
                    or hi-lo!=int(rec["last_step"])-int(rec["first_step"])+1):
                raise ValueError("Contact run is off the 1 ms clock or exceeds the scored window")
            if np.any(data[:,lo:hi]!=-1): raise ValueError("Duplicate raw contact run")
            mask=int(rec["wing_mask"])
            data[:,lo:hi]=np.array([(mask>>i)&1 for i in range(4)])[:,None]
    width=max(1,math.ceil(count/1400))
    starts=np.arange(0,count,width)
    lo,hi=np.minimum.reduceat(data,starts,axis=1),np.maximum.reduceat(data,starts,axis=1)
    # Narrow interruption is preserved in overview bins with mixed contact.
    overview=np.where(lo<0,3,np.where(lo!=hi,2,lo))
    losses=(data==0)
    maxrun,center=0,count//2
    for trace in losses:
        edges=np.flatnonzero(np.diff(np.r_[False,trace,False]))
        for a,b in edges.reshape(-1,2):
            if b-a>maxrun: maxrun,center=b-a,(a+b)//2
    span=min(count,500)
    left=max(0,min(count-span,center-span//2))
    right=left+span
    fig,axes=plt.subplots(2,1,figsize=(11,4.6))
    palette=ListedColormap([RED,GREEN,GOLD,"#c9cbd0"])
    # pcolormesh preserves the exact width of a shorter final overview bin.
    for ax,cells,edges,title in (
            (axes[0],overview,np.r_[starts,count]/1000,f"Entire route · each column covers up to {width} ms"),
            (axes[1],np.where(data[:,left:right]<0,3,data[:,left:right]),np.arange(left,right+1)/1000,
             "Native 1 ms steps around the longest unsupported interval" if maxrun else "Native 1 ms steps at the route midpoint")):
        ax.pcolormesh(edges,np.arange(5),cells,vmin=-.5,vmax=3.5,cmap=palette,rasterized=True)
        ax.set_yticks(np.arange(4)+.5,["FL","FR","RL","RR"],fontsize=9)
        ax.set_ylim(4,0)
        ax.set_title(title,loc="left",fontsize=10)
        ax.set_xlabel("Elapsed simulation time (s)")
    fig.suptitle(f"Wheel contact with the original wing · −30° · seed {row['seed']}",x=.04,ha="left",weight="bold")
    handles=[Patch(color=c,label=l) for c,l in zip(palette.colors,("No wing support","Wing support","Mixed bin","Missing raw evidence"))]
    fig.legend(handles=handles,loc="lower center",ncol=4,frameon=False)
    fig.tight_layout(rect=[0,.07,1,.95])
    finish(fig,out/"route-wheel-contact-1ms.png")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mission",type=Path,default=Path("evidence/gate-a/mission"))
    p.add_argument("--out",type=Path,default=Path("evidence/gate-a/figures"))
    args=p.parse_args()
    rows=read_rows(args.mission/"episodes.jsonl")
    summary,pairs=calculate(rows,read_design(args.mission))
    args.out.mkdir(parents=True,exist_ok=True)
    outcomes(rows,pairs,args.out)
    effect_plot(summary,pairs,args.out)
    routes_plot(rows,args.mission,args.out)
    maneuver_paths(rows,args.mission,args.out)
    maneuver_paths(rows,args.mission,args.out,posthoc=True)
    contact_raster(rows,args.mission,args.out)


if __name__=="__main__": main()
