"""Decompose released navigation error using matched public and examiner samples."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from gate_scene.geometry import route


def columns(rows, names):
    return np.asarray([[float(r[n]) for n in names] for r in rows])


def rotate(v, theta):
    c,s=np.cos(theta),np.sin(theta)
    x,y=v.T
    return np.column_stack((c*x-s*y,s*x+c*y))


def native(area, engine):
    if engine=="mujoco":
        with np.load(area/"native.npz",allow_pickle=False) as tape:
            t,poses=tape["stamps"],tape["poses"][:,-1]
            start=t[0]-20_000_000
            return np.r_[start,t],np.vstack((tape["start_pose"],poses)),np.vstack((np.full(4,np.nan),tape["rpm"]))
    path,=area.rglob("controls.jsonl.gz")
    with gzip.open(path,"rt") as stream:
        rows=[json.loads(line) for line in stream]
    return (np.array([round(r["end_s"]*1e9) for r in rows]),
            np.array([r["true_pose"] for r in rows]),np.array([r["measured_rpm"] for r in rows]))


def at(stamps, truth, times):
    idx=np.searchsorted(stamps,np.rint(times*1e9).astype("int64"))
    if (idx>=len(stamps)).any() or not np.array_equal(stamps[idx],np.rint(times*1e9)):
        raise ValueError("no native pose at a public source timestamp")
    return truth[idx]


def audit(area):
    result=json.loads((area/"result.json").read_bytes())
    path,=area.rglob("gate-conditions.csv")
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    stamps,truth,wheel_tape=native(area,result["engine"])
    # P1 and early rounds can include camera innovations or the reset prior.
    # Use the final fresh-tag watermark, then retain through actual handover.
    fresh=max(i for i,r in enumerate(rows) if r["tag_fresh"]=="True")
    rows=rows[fresh:]
    times,sim=columns(rows,("board_s","sim_s")).T
    if len(rows)<2 or (np.diff(times)<=0).any():
        raise ValueError("expected a strictly increasing post-tag source window")
    positions=at(stamps,truth,times)
    final=at(stamps,truth,sim[-1:])[0]
    nav=columns(rows,("nav_x","nav_y","nav_yaw"))
    # Navigation.estimate integrates the current encoder sample at midpoint yaw.
    angles=columns(rows,[f"angle_{wheel}" for wheel in ("fl","fr","rl","rr")])[1:]
    rpm=columns(rows,[f"rpm_{wheel}" for wheel in ("fl","fr","rl","rr")])
    wire_error=float(np.max(abs(rpm-at(stamps,wheel_tape,times))))
    if not np.isfinite(wire_error):
        raise ValueError("missing native wheel readings after the last tag")
    rpm=rpm[1:]
    distance=np.diff(times)*.0535*(2*np.pi/60)
    wheel=np.column_stack(((rpm*np.cos(angles)).mean(1),(rpm*np.sin(angles)).mean(1)))*distance[:,None]
    heading=np.unwrap(nav[:,2])
    actual_yaw=np.unwrap(positions[:,5])
    midpoint=lambda angle:(angle[1:]+angle[:-1])*.5
    estimated=rotate(wheel,midpoint(heading))
    aligned=rotate(wheel,midpoint(actual_yaw))
    roll,pitch=midpoint(positions[:,3]),midpoint(positions[:,4])
    x,y=wheel.T
    pitched=np.column_stack((np.cos(pitch)*x+np.sin(pitch)*np.sin(roll)*y,np.cos(roll)*y))
    projected=rotate(pitched,midpoint(actual_yaw))
    actual=np.diff(positions[:,:2],axis=0)
    contributions=dict(initial=nav[0,:2]-positions[0,:2],
                       remaining_navigation=(np.diff(nav[:,:2],axis=0)-estimated).sum(0),
                       heading=(estimated-aligned).sum(0),tilt=(aligned-projected).sum(0),
                       wheel_contact=(projected-actual).sum(0),transport=positions[-1,:2]-final[:2])
    error=nav[-1,:2]-final[:2]
    np.testing.assert_allclose(sum(contributions.values()),error,atol=1e-10)
    goal=route(result["angle"])[-1]
    np.testing.assert_allclose(1000*np.linalg.norm(final[:2]-goal),result["true_p5_mm"],atol=.001)
    report=dict(engine=result["engine"],condition=result["condition"],seed=result["seed"],
                pose_source_s=[float(times[0]),float(times[-1])],last_capture_s=float(sim[-1]),
                frames=len(rows),true_p5_mm=result["true_p5_mm"],max_aligned_wheel_error_rpm=wire_error,
                measured_delay_ms=(np.unique(np.rint((sim-times)*1e9))/1e6).tolist(),
                public_p5_mm=1000*np.linalg.norm(nav[-1,:2]-goal),
                nav_minus_native_mm=(1000*error).tolist(),
                heading_terminal_deg=float(np.degrees(np.arctan2(np.sin(heading[-1]-actual_yaw[-1]),
                                                                 np.cos(heading[-1]-actual_yaw[-1])))),
                components_mm={k:(1000*v).tolist() for k,v in contributions.items()})
    legs=np.asarray([int(r["leg"]) for r in rows][1:])
    report["legs"]={int(leg):dict(wheel_m=float(np.linalg.norm(projected[legs==leg],axis=1).sum()),
                                 native_m=float(np.linalg.norm(actual[legs==leg],axis=1).sum()),
                                 residual_mm=(1000*(projected-actual)[legs==leg].sum(0)).tolist())
                    for leg in sorted(set(legs))}
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster",type=Path)
    args=parser.parse_args()
    data=json.loads(args.roster.read_bytes())
    areas=[Path(r["receipt"]).parent for r in data["rows"] if r["method"]=="M1" and r["fast_envelope"]]
    print(json.dumps([audit(area) for area in areas],indent=2,allow_nan=False))

