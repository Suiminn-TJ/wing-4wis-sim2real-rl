"""Fail-only independent examiner for positively clocked evaluation worlds."""
import ctypes
import json
import math
import os
from pathlib import Path
import numpy as np

from gate_scene.geometry import obstacle, projected_box

FLOOR_M = .050
CORNER_STEP_M = .003
NATIVE_S = .001


class ExamInterrupted(RuntimeError):
    """The test world stopped. No policy transition is emitted."""


def write_geometry(directory, surface, angle):
    boundary = np.ascontiguousarray(np.column_stack(surface.boundary), dtype=np.float64)
    post = obstacle(angle)[:3]
    path = directory/"geometry.txt"
    with path.open("x") as out:
        print(*post, len(boundary), file=out)
        np.savetxt(out, boundary, fmt="%.17g")
    return path


def arm(directory, start, pose):
    tmp = directory/"armed.tmp"
    with tmp.open("x") as out:
        print(round(start*1e9), *pose, file=out)
    tmp.replace(directory/"armed.txt")


def corners(pose):
    x,y,_,r,p,yaw = pose
    ox,oy,c,s,hx,hy = projected_box(x,y,yaw,r,p)
    return [(ox+c*u-s*v,oy+s*u+c*v) for v in (-hy,hy) for u in (-hx,hx)]


def motion_audit(poses, surface):
    """Validate the displacement assumption and exact triangle support at every 1 ms."""
    a=np.asarray(poses,dtype=np.float64)
    if a.ndim != 2 or a.shape[1]!=6 or len(a)<2 or not np.isfinite(a).all():
        raise ValueError("missing or invalid physical poses")
    x,y,_,r,p,yaw=a.T
    c,s,cr,sr,cp,sp=np.cos(yaw),np.sin(yaw),np.cos(r),np.sin(r),np.cos(p),np.sin(p)
    hx=np.abs(cp)*.25+np.abs(sp*sr)*.20+np.abs(sp*cr)*.096
    hy=np.abs(cr)*.20+np.abs(sr)*.096
    ox=x+c*sp*cr*.0425+s*sr*.0425
    oy=y+s*sp*cr*.0425-c*sr*.0425
    peak=0.
    for u,v in ((-1,-1),(1,-1),(-1,1),(1,1)):
        px,py=ox+c*hx*u-s*hy*v,oy+s*hx*u+c*hy*v
        peak=max(peak,float(np.hypot(np.diff(px),np.diff(py)).max()))
    # Recompute WingSurface._raw_top with the identical triangle buckets, in
    # chunks so a 135,000-frame audit does not allocate the whole product.
    cells=np.floor(a[:,:2]/surface.bucket).astype(int)
    order=np.lexsort((cells[:,1],cells[:,0]))
    blocks=np.split(order,np.nonzero(np.any(np.diff(cells[order],axis=0),axis=1))[0]+1)
    for block in blocks:
        ids=surface.bins.get(tuple(cells[block[0]]))
        if ids is None:
            raise ValueError("native center outside supported mesh")
        ids=ids[np.abs(surface.det[ids])>1e-12]
        base, uz, vz=surface.tri[ids,0], surface.u[ids], surface.v[ids]
        for indices in np.array_split(block,max(1,math.ceil(len(block)/128))):
            dx=x[indices,None]-base[:,0]; dy=y[indices,None]-base[:,1]
            l=(dx*vz[:,1]-dy*vz[:,0])/surface.det[ids]
            m=(uz[:,0]*dy-uz[:,1]*dx)/surface.det[ids]
            z=base[:,2]+l*uz[:,2]+m*vz[:,2]
            z=np.where((l>=-1e-8)&(m>=-1e-8)&(l+m<=1+1e-8),z,-np.inf).max(axis=1)
            if not ((z>2.5)&(z<6.)).all():
                raise ValueError("native center outside supported mesh")
    return dict(max_center_mps=float(np.hypot(np.diff(x),np.diff(y)).max()/NATIVE_S),
                max_corner_step_m=peak, native_support_frames=len(a)-1)


class NativeExam(ctypes.Structure):
    _fields_ = [("post", ctypes.c_double*3), ("edge",ctypes.c_void_p),
                ("n",ctypes.c_int), ("corners",ctypes.c_double*8),
                ("clearance",ctypes.c_double),("peak",ctypes.c_double),("stop",ctypes.c_int),
                ("boundary_pad",ctypes.c_double),("window_minimum",ctypes.c_double)]

    def __init__(self, *args, boundary_pad=.05 / (2. ** .5)):
        super().__init__(*args)
        if not 0. < boundary_pad <= .05:
            raise ValueError("invalid boundary sampling error bound")
        self.boundary_pad = boundary_pad


class MuJoCoExam:
    def __init__(self, directory, start, pose, surface, angle, native_arm, physics_start=0.):
        self.directory, self.start, self.count = directory, start, 0
        self.physics_start = physics_start
        self.boundary = np.ascontiguousarray(np.column_stack(surface.boundary), dtype=np.float64)
        self.native = NativeExam((ctypes.c_double*3)(*obstacle(angle)[:3]),
                                 self.boundary.ctypes.data,len(self.boundary))
        native_arm(ctypes.byref(self.native),np.ascontiguousarray(pose,dtype=np.float64).ctypes.data)
        if self.native.stop:
            raise ExamInterrupted("unsafe initial independent examination geometry")
        arm(directory,start,pose)

    def record(self,count,poses,masks,hits,physics_time):
        self.count += count
        if abs(physics_time-self.physics_start-self.count*NATIVE_S)>1e-7:
            self.native.stop = 2
            raise ExamInterrupted("missing native examination step")
        if not self.native.stop:
            return
        # Save every actual substep since the last complete 20 ms actor observation.
        np.savez_compressed(self.directory/"exam-native-tail.npz",poses=poses[:count],
                            masks=masks[:count],hits=hits,start_ns=round(self.start*1e9))
        end = self.start + self.count*NATIVE_S
        receipt = dict(reason="exam_interrupted", start_s=self.start, stop_s=end,
                       elapsed_s=self.count*NATIVE_S,true_clearance_m=self.native.clearance,
                       native_final_xy_m=list(poses[count-1,:2]), max_corner_step_m=self.native.peak,
                       domain_violation=self.native.stop!=1)
        with (self.directory/"independent-exam-stop.json").open("x") as out:
            json.dump(receipt,out,allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        raise ExamInterrupted("independent examiner stopped the world")


def replay(path, trace, output):
    import csv
    import gzip
    import hashlib
    import json
    from gate_scene.geometry import projected_box, post_clearance
    proof = json.loads(path.read_text())
    digest = hashlib.sha256()
    with trace.open("rb") as binary:
        for chunk in iter(lambda: binary.read(1024*1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != proof["source_sha256"]:
        raise ValueError("native archive digest mismatch")
    begin, end = proof["start_exclusive_ns"], proof["end_inclusive_ns"]
    last = first_stop = first_below = None
    max_v = max_corner = 0.
    last_corners=None
    min_clear = math.inf
    n = 0
    with gzip.open(trace, "rt") as file:
        for row in csv.DictReader(file):
            ns = int(row["sim_ns"])
            if ns < begin or ns > end:
                continue
            pose = tuple(float(row[k]) for k in ("x","y","z","roll","pitch","yaw"))
            current_corners=corners(pose)
            if last_corners is not None:
                max_corner=max(max_corner,max(math.dist(a,b) for a,b in zip(current_corners,last_corners)))
            last_corners=current_corners
            if last is not None:
                if ns-last[0] != 1_000_000:
                    raise ValueError("missing native replay row")
                max_v = max(max_v, math.dist(pose[:2], last[1][:2])/.001)
            last = ns, pose
            n += 1
            x,y,_,r,p,yaw = pose
            # The decisive violation in this fixture is the post. The native
            # result file independently verifies positive wing-edge clearance.
            actual = post_clearance(projected_box(x,y,yaw,r,p), -30)
            min_clear = min(min_clear, actual)
            if first_below is None and actual < FLOOR_M:
                first_below=ns
            # Archived edge minimum is independently bracketed above .64 m,
            # so only the post can trip in this registered trajectory.
            if proof["clearance"]["edge_min_bracket_m"][0] <= FLOOR_M+CORNER_STEP_M:
                raise ValueError("this post-only replay requires independently certified edge clearance")
            if first_stop is None and actual <= FLOOR_M+CORNER_STEP_M:
                first_stop=dict(sim_ns=ns, measured_m=actual, lower_m=actual-CORNER_STEP_M)
    if n != (end-begin)//1_000_000+1 or first_stop is None or first_below is None:
        raise ValueError("the registered failure was not fully reproduced")
    if first_stop["sim_ns"] >= first_below or max_corner > CORNER_STEP_M:
        raise ValueError("late intervention or invalid displacement budget in this capture")
    report = dict(archive=trace.name, raw_sha256=proof["source_sha256"], observed_minimum_m=min_clear,
                  first_below_s=first_below/1e9, predicted_stop=first_stop,
                  lead_s=(first_below-first_stop["sim_ns"])/1e9, speed_max_measured_mps=max_v,
                  max_measured_corner_step_m=max_corner, displacement_budget_m=CORNER_STEP_M,
                  independent_test_only=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    cli = argparse.ArgumentParser()
    cli.add_argument("native_window", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    import json
    data = json.loads(args.native_window.read_text())
    print(json.dumps(replay(args.native_window, args.native_window.parent/data["source"], args.output)))
