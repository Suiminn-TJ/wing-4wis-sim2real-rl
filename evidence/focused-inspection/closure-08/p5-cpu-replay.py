import math,numpy as np,collections
from gate_b.onboard_pose import primitive_velocity,capture_geometry,LINE_YAW
from gate_b.planning.model import rotate,wrap
from gate_b.native import allocate
cases=[]
for a in [1,5]:
 for beta in np.deg2rad(np.arange(0,360,15)):
  for yaw_deg in ([0] if a==1 else [-12,0,12]):
   dx,dy=.25*math.cos(beta),.25*math.sin(beta);err=math.radians(yaw_deg)
   angles=np.ones(4)*math.radians(65); peak=None
   for i in range(2000):
    vx,vy,w=primitive_velocity(a,1,dx,dy,err,True,False)
    if capture_geometry(math.hypot(dx,dy),err,False):
     assert (vx,vy,w)==(0.,0.,0.);break
    if vx or vy or w:
     targets,_=allocate((vx,vy,w,0.,0.),angles);angles=np.asarray(targets);peak=max(abs(angles))
    dx,dy=rotate(dx-vx*.02,dy-vy*.02,-w*.02);err=wrap(err-w*.02)
   cases.append((a,round(math.degrees(beta)),yaw_deg,i*.02,math.hypot(dx,dy),math.degrees(err),math.degrees(peak)))
primitive_cases=cases

from pathlib import Path
import math,numpy as np
from gate_b.planning.model import *
from gate_b.planning.policy import load_policy
from gate_b.planning.checks import example
p=load_policy(Path.home()/'wing_tournament_runs/m2-repair-dev/planning-models-08/b4/model.json')
rollouts=[]
for beta,yaw_deg in [(0,0),(-113.5,0),(-113.5,3),(-113.5,-6),(90,0)]:
 x=example();x[27]=1.;x[19]=0.;x[20]=1;x[51]=.8
 x[34]=x[36]=.25*math.cos(math.radians(beta))/8;x[35]=x[37]=.25*math.sin(math.radians(beta))/8
 x[38:40]=(math.sin(math.radians(yaw_deg)),math.cos(math.radians(yaw_deg)))
 m=np.array([1,1,1,0,0,1,1],bool);acts=[]
 for i in range(25):
  a=p.act(x,m);q=option(x,a);t=estimate_time(q,p.coefficients);y,m=project(x,m,q,t);acts.append(a);x=y
  if q.terminal_exit:break
 rollouts.append(dict(bearing_deg=beta,initial_yaw_error_deg=yaw_deg,model_terminal_exit=q.terminal_exit,actions=acts,final_xy_error_m=math.hypot(*goal(x)[:2]),final_yaw_error_deg=math.degrees(goal(x)[2])))
from pathlib import Path
import numpy as np,math,json,csv
from gate_b.planning.model import *
from gate_b.planning.policy import load_policy,sha
from gate_b.planning.fsm import goal
from gate_scene.geometry import route
from gate_b.onboard_pose import capture_geometry
run=Path.home()/'wing_tournament_runs/m2-focus-dev/three-seeds-01';fit=Path.home()/'wing_tournament_runs/m2-repair-dev/planning-models-08/b4/model.json'
p=load_policy(fit);pt=route(-30)[4];former=[]
for dr in sorted((run/'attempts').glob('*/attempt-01')):
 eng=next(s for s in dr.glob('engine-*') if s.is_dir());dec=[json.loads(s) for s in (dr/'decisions.jsonl').open()]
 pp=list(csv.DictReader((eng/'public-pose.csv').open()))[-1];x=dec[-2]['public'];m=np.asarray(dec[-2]['masks'],bool);z=np.array(x,np.float32)
 yaw=float(pp['nav_yaw']);dx,dy=rotate(pt[0]-float(pp['nav_x']),pt[1]-float(pp['nav_y']),-yaw);e=wrap(math.radians(-30)-yaw)
 z[34:38]=(dx/8,dy/8,dx/8,dy/8);z[38:40]=(math.sin(e),math.cos(e));idx=[];xy=[]
 for _ in range(15):
  a=p.act(z,m);o=option(z,a);t=estimate_time(o,p.coefficients);nx,mm=project(z,m,o,t);idx.append(a);xy.append(math.hypot(*goal(nx)[:2]));z,m=nx,mm
  if o.terminal_exit:break
 former.append(dict(seed=int(dr.parent.name),actual_terminal_nav_d_m=math.hypot(dx,dy),nav_body_xy_m=[dx,dy],nav_error_deg=math.degrees(e),counterfactual_actions=idx,forecast_distances_m=xy,predicted_exit=o.terminal_exit))


from gate_b.onboard_pose import P5_CONTROL_M, CAPTURE_M, primitive_velocity
from gate_b.planning.policy import local_cost
import hashlib
assert all(r[4]<=.008 and abs(r[5])<=3 and r[6]<1.e-6 for r in primitive_cases)
assert all(r['model_terminal_exit'] and r['final_xy_error_m']<=.008 for r in rollouts)
assert all(r['predicted_exit'] and r['forecast_distances_m'][-1]<=.008 for r in former)
boundaries=[]
for d in (.00799,.008,.00801,.011,.017,.0229,.0299,.030,.03001):
 r=dict(distance_m=d,p1=capture_geometry(d,0,True),p5=capture_geometry(d,0,False),mode5_wants_motion=any(primitive_velocity(5,1,-d,0.,0.,True,True)))
 assert r["p1"]==(d<=.03) and r["p5"]==(d<=.008) and r["mode5_wants_motion"]!=(d<=.008)
 boundaries.append(r)
actual_terminal={}
for row in json.loads((run/'score.json').read_text())['cases']:
 actual_terminal[str(row['seed'])]={k:v for k,v in row.items() if k in ('outcome','final_p5_truth_m','final_public_to_p5_m','final_nav_truth_m','final_true_yaw_error_deg')}
plant=(Path.cwd()/'gate_b/plant.py').read_text()
guards=['self.dwell is not None and row.t-self.dwell>=.5-1e-8','held=reached and max(map(abs,row.rpm))<=.5',
  'reached=capture_geometry(xy,yawerr,self.leg==0,row.t-self.nav.last_tag<=.22)','true_ok=(math.hypot(row.pose[0]-gx,row.pose[1]-gy)<=.03',
  'self.sim.control.phase=="idle" and not row.owner','if self.sim.control.centered is not True:',
  'centered=(math.hypot(row.pose[0]-gx,row.pose[1]-gy)<=.03','abs(wrap(math.radians(self.angle)-row.pose[5]))<=math.radians(3))']
assert all(g in plant for g in guards)
info=dict(scope="CPU only: no simulator/dynamics or physical performance claim; SDK allocation, public control law, archived development poses and model predictions",
 model_sha256=sha(fit),physical_experiment_source_sha256=sha(run/'score.json'),previous_physical_endpoints=actual_terminal,
 capture_boundaries=boundaries,physical_gate_static_source=dict(sha256=hashlib.sha256(plant.encode()).hexdigest(),verified_conditions=guards),
 primitive_checks=dict(n=len(primitive_cases),initial_distance_m=.25,modes=[2,5],approach_bearings=24,heading_errors_deg_mode5=[-12,0,12],sample_s=.02,
 passed=len(primitive_cases),max_time_s=max(r[3] for r in primitive_cases),max_capture_m=max(r[4] for r in primitive_cases),max_last_nonzero_target_deg=max(r[6] for r in primitive_cases)),
 planner_rollouts=rollouts,archives=former,archive_assumption="Reconstruct terminal-relative P5 XY/yaw from the last onboard pose and the registered public P5; fill the other actor slots and mask from the last recorded decision. All subsequent macro states are modeled, not measured.")
out=Path(__file__).parent/'summary.json'
with out.open('x') as f:json.dump(info,f,indent=2,allow_nan=False);f.write('\n')
print('passed',sha(out),len(primitive_cases),len(former),len(rollouts))