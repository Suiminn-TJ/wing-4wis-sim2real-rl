"""Summarize independent calibration evidence using only realized measurements."""
import csv
import gzip
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .protocol import OUT

def main():
    p=json.loads((OUT/"mujoco-physics.json").read_text())
    short=json.loads((OUT/"mujoco-sequence.json").read_text())
    with gzip.open(OUT/"common-control-trajectory.csv.gz","rt") as f:
        rows=list(csv.DictReader(f))
    t=np.array([int(r["elapsed_ns"])*1e-9 for r in rows])
    xy=np.array([[float(r["gz_x"]),float(r["gz_y"]),float(r["mu_x"]),float(r["mu_y"])] for r in rows])
    err=np.array([float(r["aligned_xy_error_m"]) for r in rows])*1000
    base=xy[0].copy()
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    ax=axs[0,0]
    for i,lab,col in ((0,"Gazebo","#245777"),(2,"MuJoCo","#b06023")):
        ax.plot(xy[:,i]-base[i],xy[:,i+1]-base[i+1],label=lab,color=col)
    ax.set_aspect("equal",adjustable="datalim");ax.set_xlabel("East displacement (m)");ax.set_ylabel("North displacement (m)")
    ax.set_title("Matched ingress controls");ax.legend()
    ax=axs[0,1];ax.plot(t,err,color="#245777");ax.axhline(30,color="gray",linestyle="--",label="RMS gate, 30 mm")
    ax.set_title(f"Aligned XY error  ·  RMS {1000*short['common_time']['aligned_xy_rms_m']:.1f} mm")
    ax.set_xlabel("Simulation time since takeover (s)");ax.set_ylabel("Distance (mm)"); ax.legend()
    ax=axs[1,0];x=[d["mu"] for d in p["domains"]];y=[d["measured_traction_mu"] for d in p["domains"]]
    ax.plot([0,1],[0,1],"--",color="gray");ax.scatter(x,y,color="#245777")
    ax.set_xlabel("Specified friction");ax.set_ylabel("Measured traction coefficient");ax.set_title("Lateral tow, flat calibration pad")
    ax=axs[1,1];ax.bar(["FL","FR","RL","RR"],p["static"]["sag_mm"],color="#447965",width=.55)
    ax.axhspan(3,6,color="#447965",alpha=.12);ax.set_ylim(0,7);ax.set_title("Settled wheel-center compression");ax.set_ylabel("Sag (mm)")
    for a in axs.flat:a.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"physical-calibration.png",dpi=180);plt.close(fig)

if __name__=="__main__":main()
