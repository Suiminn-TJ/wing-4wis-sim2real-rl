"""Exercise the A5 alternative sweep on an onboard grid, including loss of evidence."""
import json
import math
import numpy as np
from .motion_guard import ObstacleBypass
from .scan import SectorMap


def check(side):
    pose=(0.,0.,0.)
    grid=SectorMap()
    grid._center(pose)
    grid.last=0.
    grid.last_pose=pose
    grid.motion_history.append((0.,0.))
    grid.layers[[0,1,5]]=0.
    # A 4 mm positive lidar voxel alongside the forward corner.
    grid.occupied_history.append((0.,np.array([[79,side*52]],int)))
    state=ObstacleBypass()
    motion=(.22,0.,0.)
    def sweep(dx,dy,a):
        return grid.sweep(0.,pose,(0,0),a,dx=dx,dy=dy)
    ordinary=sweep(.066,0.,0.)
    assert ordinary["obstacle_cells"]
    alt=state.select(0.,3,pose,(.40,0.),motion,ordinary,sweep,transit=True)
    assert alt is not None,ordinary
    vx,vy,cert=alt
    assert side*vy<0 and math.hypot(vx,vy)<=.1+1e-10
    assert cert["authorized"] and cert["observable"] and not cert["drop_cells"]
    assert sweep(.30*vx,.30*vy,0.)["authorized"]
    # Revoke support during the same maneuver. A retained bearing has no authority.
    grid.layers[0].fill(-math.inf)
    assert state.select(.02,3,pose,(.40,0.),motion,sweep(.066,0.,0.),sweep,transit=True) is None
    grid.layers[0].fill(0.)
    grid.layers[3].fill(.0)
    drop=sweep(.066,0.,0.)
    assert drop["drop_cells"] and state.select(.04,3,pose,(.40,0.),motion,drop,sweep,transit=True) is None
    stale=grid.sweep(.26,pose,(0,0),0.,dx=.066)
    assert state.select(.26,4,pose,(.40,0.),motion,stale,sweep,transit=True) is None
    return dict(obstacle_side=side,original_blocked_voxels=ordinary["obstacle_cells"],
                effective_vx_mps=vx,effective_vy_mps=vy,certified_margin_m=cert["margin_m"])


def latch_and_progress():
    pose=(0.,0.,0.)
    missing=dict(reason="unknown_support",authorized=False,observable=False,drop_cells=0,
                 obstacle_cells=0,min_obstacle_m=.02,margin_m=-1.)
    valid={**missing,"reason":"observed_sweep","authorized":True,"observable":True,"margin_m":.02}
    blocked={**missing,"reason":"obstacle","obstacle_cells":1}
    # The certified short command can enter the transit disk before the
    # longer lookahead hits an obstacle. No new candidate should be queried.
    state=ObstacleBypass()
    assert state.select(0.,3,pose,(.037,0.),(.032,0.,.016),valid,
                        lambda *_: (_ for _ in ()).throw(AssertionError("past the waypoint")),transit=True) is None
    # Front obstruction, one provable flank, and a reachable point inside the
    # unchanged transit disk. World-frame target persists as the chassis moves.
    def sensed(dx,dy,angle):
        return blocked if dx>.08 and dy>-.014 else valid
    first=state.select(.02,3,pose,(.15,0.),(.12,0.,0.),blocked,sensed,transit=True)
    target=state.target
    assert first and math.dist(target,(.15,0.))<=.029 and target[1]<0.
    for i in range(1,5):
        moved=(i*.001,-i*.0002,0.)
        vector=(.15-moved[0],-moved[1])
        assert state.select(.02+i*.02,3,moved,vector,(.12,0.,0.),blocked,sensed,transit=True)
        assert state.target==target
    # Odometry frozen for >0.7s despite control commands. Reject the old
    # subgoal and prevent the next plan from selecting its neighborhood.
    for i in range(5,80):
        state.select(.02+i*.02,3,moved,vector,(.12,0.,0.),blocked,sensed,transit=True)
    assert state.replans>0 and any(p==target for p,t in state.rejected)
    assert state.target is None or math.dist(state.target,target)>=.014
    return dict(in_disk_direct_cert_retained=True,latched_point=target,no_progress_replans=state.replans)


if __name__=="__main__":
    print(json.dumps([check(-1),check(1),latch_and_progress()],allow_nan=False))
