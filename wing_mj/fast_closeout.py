"""Recompute the compressed tournament's physics, resource and budget receipts from its source records."""
from collections import Counter
import gzip
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gate_scene.geometry import obstacle, route
from .collect import digest, write_json
from .fast_stats import registration, read_rows
from .protocol import OUT, RUN, seed_for, training_case, validation_cases
from .refine import verify_validation
from .train import verify_artifacts

WHEELS=("fl","fr","rl","rr")
NS=1_000_000


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(a,b,tolerance=1e-8):
    return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b))<=tolerance


def restricted(root,name):
    path=(root/name).resolve(strict=True)
    path.relative_to(root.resolve())
    return path


def dose_check(engine,case,ready,slot):
    att=read(engine/"physics-attestation.json")
    require(att["validated"] and att["solver"]=="ode" and near(att["step_s"],.001) and not att["springs"]
            and near(att["mass_kg"],16.11) and att["domain"]==108+slot,"physical model or slot changed")
    engine_config=read(engine/"runtime.json")
    require(engine_config["domain"]==108+slot and engine_config["port"]==15508+slot and "enable_lidar:=true" in engine_config["launch"],
            "wrong Gazebo master, namespace or physical LiDAR setting")
    from hashlib import sha256
    sdf=gzip.decompress((engine/"spawn.sdf.gz").read_bytes())
    require(sha256(sdf).hexdigest()==att["compiled_sdf_sha256"],"expanded SDF hash mismatch")
    for w in WHEELS:
        xml=att["wheels"][w]
        c=xml["contact"]
        live=att["ode_readback"][w]
        require(near(c["kp"],4050) and near(c["kd"],550) and near(c["min_depth"],.0001)
                and near(xml["radius_m"],.0535) and near(live["mu"],case["mu"])
                and near(live["mu2"],case["mu"]) and near(live["physical_rpm"],case["steer_rpm"])
                and near(live["sdk_reference_rpm"],50),"wrong rubber, friction or motor parameters")
    last=json.loads((engine/"dr-transport.jsonl").read_text().splitlines()[-1])
    require(last["generation"]==ready["generation"],"transport belongs to another world")
    for side in ("command","observation"):
        t=last[side]
        require(t["configured_ms"]==case["delay_ms"] and t["received"]>0 and t["sent"]==t["received"]+t["pending"]
                and t["min_ns"]==t["max_ns"]==case["delay_ms"]*NS,
                f"wrong measured {side} delay for {engine}")
    return att["compiled_sdf_sha256"]


def post_distances(frame,angle):
    """Compute the minimum of the tilted body footprint to the vertical cylinder at every native sample."""
    x,y,roll,pitch,yaw=(frame[k].to_numpy() for k in ("x","y","roll","pitch","yaw"))
    c,s=np.cos(yaw),np.sin(yaw)
    cr,sr,cp,sp=np.cos(roll),np.sin(roll),np.cos(pitch),np.sin(pitch)
    zmid,half_z=(.1385-.0535)/2,(.1385+.0535)/2
    ox,oy=sp*cr*zmid,-sr*zmid
    half_x=np.abs(cp)*.25+np.abs(sp*sr)*.20+np.abs(sp*cr)*half_z
    half_y=np.abs(cr)*.20+np.abs(sr)*half_z
    px,py,radius,_=obstacle(angle)
    dx,dy=px-(x+c*ox-s*oy),py-(y+s*ox+c*oy)
    fx,fy=np.abs(c*dx+s*dy)-half_x,np.abs(-s*dx+c*dy)-half_y
    return np.hypot(np.maximum(fx,0.),np.maximum(fy,0.))+np.minimum(np.maximum(fx,fy),0.)-radius


def audit_case(root,r):
    trial=restricted(root,r["trace"]).parent
    n=read(restricted(root,r["native_proof"]))
    start=read(trial/"initial.json")
    terminal=read(trial/"terminal.json")
    sensor=start["ready"]
    require(start["generation"]==sensor["generation"]==sensor["source_generation"]==n["epoch"]==r["generation"]
            and sensor["finite_xyz"]>0 and start["time"]-sensor["imu_t"]<=.1000001
            and all(sensor["after_t"]<s<=start["time"]+1e-8 for s in [sensor["imu_t"],sensor["cloud_t"],*sensor["joint_t"]])
            and len(sensor["joint_t"])==8,"invalid post-reset sensor generation or sample timestamps")
    contacts=restricted(trial,n["source"])
    engine=contacts.parent
    reset_events=[json.loads(line) for line in (engine/"reset-audit.jsonl").read_text().splitlines()]
    require(any([e["world_id"],e["generation"]]==n["epoch"] for e in reset_events),"raw engine reset identity mismatch")
    sdf=dose_check(engine,r,start,n["slot"])
    require(digest(contacts)==n["source_sha256"],f"native gzip changed: {contacts}")
    a,b=n["start_exclusive_ns"],n["end_inclusive_ns"]
    require(a==round(start["time"]*1e9) and b-a==round(r["elapsed_s"]*1e9) and (b-a)%NS==0,
            "misaligned control takeover or terminal timestamp")
    cols=["epoch","sim_ns","step","mask","obstacle_mask","body_wing","body_obstacle","ground_mask",
          "x","y","roll","pitch","yaw"]
    raw=pd.read_csv(contacts,usecols=cols)
    raw=raw.loc[(raw.sim_ns>a)&(raw.sim_ns<=b)]
    expected=(b-a)//NS
    require(len(raw)==expected==n["expected_steps"]==n["counted_steps"]==r["physics_steps"] and n["missing_steps"]==0
            and np.array_equal(raw.sim_ns.to_numpy(),a+NS*np.arange(1,expected+1))
            and np.all(np.diff(raw.step)==1) and raw.epoch.nunique()==1
            and np.isfinite(raw.to_numpy()).all(),"nonfinite, missing, duplicate or cross-generation native physics step")
    masks=raw["mask"].to_numpy()
    require(((0<=masks)&(masks<16)).all(),"invalid wheel bit mask")
    histogram=np.bincount(masks,minlength=16)
    require({str(k):int(x) for k,x in enumerate(histogram) if x}==n["wheel_mask_histogram"]
            and int(histogram[15])==n["four_wheel_steps"] and near(histogram[15]/expected,r["four_wheel_contact_fraction"]),
            "native four-wheel support differs from the formal result")
    for i,w in enumerate(WHEELS):
        require(near(np.count_nonzero(masks&(1<<i))/expected,r[f"contact_fraction_{w}"]),f"wrong {w} support")
    contacts_by_step={k:int(np.count_nonzero(raw[col])) for k,col in (
        ("chassis_on_wing","body_wing"),("wheel_obstacle","obstacle_mask"),
        ("any_chassis_obstacle","body_obstacle"),("ground_wheels","ground_mask"))}
    require(contacts_by_step==n["contact_pairs_by_step"],"native obstacle or chassis counts differ")
    p5=route(r["route_angle"])[-1]
    last=raw.iloc[-1]
    true_mm=1000*math.dist((last.x,last.y),p5)
    yaw_error=abs(math.degrees(math.remainder(last.yaw-math.radians(r["route_angle"]),math.tau)))
    clearance=n["clearance"]
    post_min=float(np.min(post_distances(raw,r["route_angle"])))
    edge=clearance["edge_min_bracket_m"]
    require(near(true_mm,r["true_p5_mm"],1e-6) and near(true_mm,clearance["terminal_p5"]["true_p5_mm"],1e-6)
            and near(post_min,clearance["post_min_m"]) and edge[0]<=edge[1]
            and near(min(post_min,edge[0]),r["min_clearance_m"]),"independent endpoint or geometric clearance differs")
    if edge[0]<post_min:
        from gate_b.tournament_eval.native import clearance as replay_clearance
        rebuilt=replay_clearance(trial,n,r["route_angle"])
        require(np.allclose(rebuilt["edge_min_bracket_m"],edge,rtol=0,atol=1e-8),"limiting wing-edge bound mismatch")
    physics=terminal["physics"]
    require(terminal["reason"]==r["reason"] and near(terminal["elapsed_s"],r["elapsed_s"])
            and (0<r["elapsed_s"]<=135.000001) and (r["reason"]!="timeout" or near(r["elapsed_s"],135.))
            and near(r["capped_elapsed_s"],r["elapsed_s"] if r["success"] else 135.),"terminal label or duration mismatch")
    if r["success"]:
        require(r["p1_reached"] and r["p5_exit_result"]=="centered_and_released" and true_mm<=50.00001
                and yaw_error<=3.00001 and physics["h16_centered"] and not physics["owner_present"],
                "successful outcome fails independent P5 position, yaw or release")
    wheel_times=[r[f"tracking_excess_{w}_s"] for w in WHEELS]
    require(np.allclose(wheel_times,physics["tracking_excess_s_wheel"],rtol=0,atol=1e-8)
            and near(r["tracking_excess_s"],physics["tracking_excess_s"]) and min(wheel_times)>=0
            and max(wheel_times)-1e-8<=r["tracking_excess_s"]<=min(r["elapsed_s"],sum(wheel_times))+1e-8,
            "inconsistent any-wheel and per-wheel tracking duration")
    if r["method"]=="B2":
        from gate_b.steering_trace import verify
        verify(restricted(root,r["steering_trace"]),n["epoch"][1],physics)
    return dict(steps=expected,four=int(histogram[15]),contacts=contacts_by_step,terminal_yaw_error_deg=yaw_error,
                min_post_m=post_min,edge_limited=edge[0]<post_min,sdf=sdf,slot=n["slot"])


def source_ledger(p,release):
    launched=read(RUN/"fast-source-launch.json")["utc_ns"]
    handoff=read(OUT/"fast"/"budget-handoff.json")
    expected_fits={str(f) for f in p["fits"]}
    require({d.name for d in RUN.iterdir() if d.is_dir() and d.name.isdecimal()}==expected_fits,"unexpected source initialization")
    groups={}
    by_age=Counter()
    new_sim_s=0.
    min_fast_memory=None
    target_seeds={s["seed"] for s in p["scenarios"]}
    rep=validation_cases()
    for fit in p["fits"]:
        plans=p["training"][str(fit)]
        root=RUN/str(fit)
        require({s.parent.name for s in root.glob("*/fast-selection.json")}=={k.lower() for k in plans},
                "incomplete or unregistered source selection")
        for method,budget in plans.items():
            area=root/method.lower()
            file=area/"fast-selection.json"
            point=read(file)
            stream=method.split("-")[0]
            require(point["episodes"]==point["trained_episodes"]==budget and point["fast_protocol_sha256"]==digest(OUT/"fast-protocol.json"),
                    f"wrong final fit {area}")
            if stream=="M1":
                variants=["m1",*(["m1-no-residual"] if fit in p["method_fits"]["M1-no-residual"] else [])]
                target=Path(point["models"]).resolve()
                require(target==area/f"fit-{budget}" and set(point["variants"])==set(variants),"wrong residual ablation identity")
                validations={target/f"valid-{v}":(point["variants"][v],target/v/"model.json",v) for v in variants}
            else:
                verify_artifacts(area,point["artifacts"])
                model=area/point["artifacts"]["onnx"]
                validations={area/f"valid-{budget}":(point if stream=="B5" else point["validation"],model,method.lower())}
            scores={}
            for d,(score,model,variant) in validations.items():
                verify_validation(d,score,model)
                scores[variant]=dict(n=score["n"],success=score["success"],capped_iqm_s=score["capped_iqm_s"])
                if variant!="b5-no-steer":
                    formal_method=next(m for m in release["artifacts"] if m.lower()==variant)
                    published=release["artifacts"][formal_method][str(fit)]
                    require(published["selected_sha256"]==digest(file) and published["model_sha256"]==digest(model)
                            and published["success"]==score["success"] and near(published["capped_iqm_s"],score["capped_iqm_s"]),
                            "target release and source selection differ")
            train=Counter()
            sim_s=Counter()
            steps=Counter()
            expert=Counter()
            outcomes=Counter()
            source_age=Counter()
            minimum_memory=None
            seen=set()
            for sf in sorted(area.rglob("episode.json")):
                r=read(sf)
                a=r["assignment"];i=a["id"]
                folder=sf.parent.parent.parent
                role="training" if folder==area else "final_validation" if folder in validations else "historical_validation"
                require(sf.parent.name==f"{i:05d}" and Path(a["folder"])==folder and
                        a["case"]==(training_case(fit,stream,i) if role=="training" else rep[i])
                        and a["no_steer"]==method.endswith("-no-steer") and a["policy_seed"]==seed_for("action",fit,stream,i)
                        and a["mode"]==({"B5":"dagger","M1":"m1data","M2":"ppo"}[stream] if role=="training" else "validate")
                        and digest(sf.parent/"trajectory.npz")==r["trajectory_sha256"],f"unregistered source receipt: {sf}")
                if role=="training":
                    require(i not in seen,"duplicate training episode ID")
                    case=a["case"]
                    require(case["angle"]==-30 and case["seed"] not in target_seeds and
                            not (case["mu"]<=.40 and case["steer_rpm"]<=30 and case["delay_ms"]>=60),
                            "target seed, transfer route or withheld extreme entered training")
                    seen.add(i);outcomes[r["reason"]]+=1
                age="new" if sf.stat().st_mtime_ns>=launched else "reused"
                source_age[f"{role}_{age}"]+=1;by_age[f"{role}_{age}"]+=1
                train[role]+=1;sim_s[role]+=r["elapsed_s"];steps[role]+=r["steps"];expert[role]+=r["expert_calls"]
                minimum_memory=r["min_available_kib"] if minimum_memory is None else min(minimum_memory,r["min_available_kib"])
                if age=="new":
                    new_sim_s+=r["elapsed_s"]
                    min_fast_memory=r["min_available_kib"] if min_fast_memory is None else min(min_fast_memory,r["min_available_kib"])
            require(seen==set(range(budget)) and train["final_validation"]==p["validation_cases"]*len(validations),
                    f"wrong source budget or evaluation count at {area}")
            groups[f"{fit}/{method}"]=dict(episodes=train,sim_s=sim_s,decisions=steps,expert_calls=expert,
                    training_outcomes=outcomes,receipt_age=source_age,final_validation=scores,
                    min_episode_sampled_available_kib=minimum_memory,selected_sha256=digest(file))
    require(by_age=={"training_new":1450,"training_reused":1400,"final_validation_new":112,
                "final_validation_reused":32,"historical_validation_reused":160}
            and sum(v["training"] for v in handoff["completed"].values())==by_age["training_reused"],
            "historical handoff and final source ledger differ")
    finish=max(s.stat().st_mtime_ns for f in p["fits"] for s in (RUN/str(f)).glob("*/fast-selection.json"))
    return dict(methods=groups,counts=by_age,train_episodes=2850,final_source_validations=144,
                additional_historical_validations=160,min_fast_source_episode_sampled_available_kib=min_fast_memory,fast_start_ns=launched,final_selection_ns=finish,
                fast_wall_s=(finish-launched)/1e9,new_sim_s=new_sim_s,new_aggregate_rtf=new_sim_s/((finish-launched)/1e9))


def resources(root,begin,end,minimum):
    file=root/"resource-monitor.jsonl"
    samples=[json.loads(line) for line in file.read_text().splitlines() if line.strip()]
    require(len(samples)>=2,"formal resource monitor missing")
    t=np.array([s["wall_ns"] for s in samples],dtype=np.int64)
    dt=np.diff(t)/1e9
    require(t[0]<=begin and t[-1]>=end-2_000_000_000,"formal resource window misses the campaign")
    backwards=dt<=0
    memory=[r["available_kib"] for r in samples]; swap=[r["swap_kib"] for r in samples]
    io={}
    for key in ("pswpin","pswpout"):
        counter=np.array([s[key] for s in samples],dtype=np.int64)
        delta=np.diff(counter)
        require((delta>=0).all(),"swap counter reset during target measurements")
        # Keep counter order. An unclockable interval with zero transferred pages still has zero throughput.
        unknown=bool(np.any(delta[backwards]>0))
        io[key]=dict(delta_pages=int(delta.sum()),peak_sample_pages=int(delta.max()),
                     peak_sample_pages_per_s=None if unknown else float(np.max(delta[~backwards]/dt[~backwards])))
    peak=max(swap)
    qual=read(OUT/"fast"/"gazebo-resource-qualification.json")
    return dict(samples=len(samples),sample_source="fast-target/resource-monitor.jsonl",sample_sha256=digest(file),
                first=samples[0],last=samples[-1],median_interval_s=float(np.median(dt)),max_interval_s=float(np.max(dt)),
                wall_timestamp_backwards_count=int(backwards.sum()),minimum_signed_interval_s=float(dt.min()),
                first_case_lead_s=(begin-int(t[0]))/1e9,last_case_lag_s=(int(t[-1])-end)/1e9,
                minimum_available_kib=min(memory),minimum_available_gib=min(memory)/1024**2,
                peak_swap_kib=peak,swap_page_bytes=os.sysconf("SC_PAGESIZE"),swap_io=io,
                zero_swap_and_memory_gate_passed=min(memory)>=minimum and peak==0 and all(v["delta_pages"]==0 for v in io.values()),
                formal_tree_rss_kib=None,formal_block_device_io_bytes=None,
                resource_scope="Formal half-second host samples measure memory and swap I/O. Block I/O and process-tree RSS were not sampled in the formal run.",
                qualification=dict(slots=qual["slots"],peak_tree_rss_kib=qual["peak_tree_rss_kib"],
                    min_available_kib=qual["min_available_kib"],peak_swap_used_kib=qual["peak_swap_used_kib"]))


def watch_campaign_process():
    """Bound the full process lifetime independently of WSL realtime clock corrections."""
    import select
    candidates=[]
    for p in Path("/proc").glob("[0-9]*"):
        try:
            args=(p/"cmdline").read_bytes().split(b"\0")
            if b"wing_mj.fast_campaign" in args:
                candidates.append(p)
        except (OSError,PermissionError):
            continue
    require(len(candidates)==1,"exactly one live fast campaign is required for the monotonic observation")
    p=candidates[0]
    fd=os.pidfd_open(int(p.name))
    try:
        ticks=int((p/"stat").read_text().rsplit(")",1)[1].split()[19])
        hz=os.sysconf("SC_CLK_TCK")
        poll=select.poll()
        poll.register(fd,select.POLLIN)
        clock=lambda:time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        observing=clock()
        live=observing
        while True:
            before=clock()
            if poll.poll(0):break
            live=before
            if poll.poll(250):break
        after=clock()
        return dict(pid=int(p.name),boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                    start_ticks=ticks,ticks_per_second=hz,observation_began_ns=observing,
                    last_known_live_ns=live,exit_observed_ns=after,clock="Linux CLOCK_BOOTTIME, /proc/PID/stat field 22 and pidfd POLLIN",
                    wall_s_lower=live/1e9-(ticks+1)/hz,wall_s_upper=after/1e9-ticks/hz)
    finally:
        os.close(fd)


def main(monotonic=None):
    p,release=registration()
    root=RUN/"fast-target"
    records=read_rows(root,p,release)
    source=source_ledger(p,release)
    freeze=read(OUT/"fast"/"source-freeze.json")
    begin=min(r["case_wall_start_ns"] for r in records.values())
    end=max(r["case_wall_end_ns"] for r in records.values())
    require(source["final_selection_ns"]<freeze["target_release_mtime_ns"]<=begin and freeze["first_native_case_started_ns"]==begin,
            "target reused after access or before source freeze")
    methods={};results=[]
    for key,r in records.items():
        try:
            results.append(audit_case(root,r))
        except Exception as e:
            raise ValueError(f"native audit failed for {key}: {e}") from e
    rows=list(records.values())
    for method in p["methods"]:
        subset=[r for r in rows if r["method"]==method]
        methods[method]=dict(outcomes=Counter(r["reason"] for r in subset),
            maximum_raw_request_deg=max((r["max_raw_request_jump_deg"] for r in subset if r["max_raw_request_jump_deg"] is not None),default=None),
            maximum_issued_deg=max(r["max_reference_jump_deg"] for r in subset),maximum_actual_deg=max(r["max_actual_jump_deg"] for r in subset),
            minimum_clearance_m=min(r["min_clearance_m"] for r in subset))
    intervals={slot:sorted((r["case_wall_start_ns"],r["case_wall_end_ns"]) for r,z in zip(rows,results) if z["slot"]==slot)
               for slot in sorted({z["slot"] for z in results})}
    events=[]
    for slot,windows in intervals.items():
        require(all(a<b for a,b in windows) and all(x[1]<=y[0] for x,y in zip(windows,windows[1:])),f"overlapping campaigns in Gazebo slot {slot}")
        for a,b in windows:events.extend(((a,1),(b,-1)))
    active=np.cumsum([sign for _,sign in sorted(events)])
    require(active.min()>=0 and active[-1]==0,"invalid worker timing")
    resource=resources(root,begin,end,p["minimum_available_kib"])
    require(active.max()<=resource["qualification"]["slots"],"campaign exceeded measured concurrency")
    require(resource["zero_swap_and_memory_gate_passed"],"formal physical campaign resource gate failed")
    sim=sum(r["elapsed_s"] for r in rows)
    target_seconds=(end-begin)/1e9
    native_steps=sum(z["steps"] for z in results)
    all_contact=sum(z["four"] for z in results)
    require(near(sim,native_steps/1000.,1e-6),"mission duration differs from number of native samples")
    contacts=Counter()
    for z in results:contacts.update(z["contacts"])
    paths=[(root/r["trace"]).parent/"sim2sim.json" for r in rows]
    physical_close=max(f.stat().st_mtime_ns for f in paths)
    require(physical_close>=end,"published target result precedes the native close")
    status=read(RUN/"fast-status.json")
    folder=OUT/"fast";path=folder/"closeout.json"
    prior=read(path) if path.exists() else {}
    verified=prior.get("first_verified_ns") or time.time_ns()
    # The supervisor records report completion independently of the auditing process.
    # While rendering is in progress keep that timestamp explicitly unavailable.
    report_closed=status["utc_ns"] if status["stage"]=="complete" else prior.get("report_pipeline_closed_ns")
    closed=report_closed if report_closed is not None else end
    process=monotonic if monotonic is not None else prior.get("gazebo_process_monotonic")
    if process is not None:
        process=dict(process)
        require(0<process["wall_s_lower"]<=process["wall_s_upper"],"invalid monotonic campaign bounds")
        process.update(rtf_lower=sim/process["wall_s_upper"],rtf_upper=sim/process["wall_s_lower"])
    source["target_release_ns"]=freeze["target_release_mtime_ns"]
    q=dict(gazebo_process_monotonic=process,methods=methods,outcomes=Counter(r["reason"] for r in rows),source_ledger=source,
           target_complete=len(rows),source_training_episodes=source["train_episodes"],total_physics_steps=native_steps,missing_native_steps=0,
           four_wheel_native_steps=all_contact,time_weighted_four_wheel_contact_fraction=all_contact/native_steps,
           min_four_wheel_fraction=min(r["four_wheel_contact_fraction"] for r in rows),
           cases_below_95pct_support=sum(r["four_wheel_contact_fraction"]<.95 for r in rows),
           contact_pairs_by_physical_step=contacts,edge_limited_cases=sum(z["edge_limited"] for z in results),
           worst_success_true_p5_mm=max((r["true_p5_mm"] for r in rows if r["success"]),default=None),
           worst_success_true_p5_heading_deg=max((z["terminal_yaw_error_deg"] for z,r in zip(results,rows) if r["success"]),default=None),
           wheel_excess_seconds_FL_FR_RL_RR=[sum(r[f"tracking_excess_{w}_s"] for r in rows) for w in WHEELS],
           tracking_excess_any_seconds=sum(r["tracking_excess_s"] for r in rows),
           independent_replay="Every 1 ms native (takeover, terminal] step, true P5 XY/yaw and pillar distance. The CAD edge lower bound is replayed when it limits the result. All B2 steering series are replayed; other strategies' per-wheel tracking times are checked against the sealed scorer.",
           physical_sdfs=Counter(z["sdf"] for z in results),cases_by_slot=Counter(z["slot"] for z in results),
           infrastructure_attempts=len(list(root.glob("*/*/attempts/*/*/infrastructure.json"))),
           trial_start_ns=begin,trial_end_ns=end,trial_wall_s=target_seconds,simulated_s=sim,aggregate_whole_mission_rtf=sim/target_seconds,
           compressed_budget_start_ns=p["clock_start_utc_ns"],closed_ns=closed,compressed_elapsed_s=(closed-p["clock_start_utc_ns"])/1e9,
           target_published_ns=physical_close,compressed_through_last_target_publication_s=(physical_close-p["clock_start_utc_ns"])/1e9,
           report_pipeline_closed_ns=report_closed,first_verified_ns=verified,
           compressed_through_native_seal_s=(end-p["clock_start_utc_ns"])/1e9,
           compressed_through_report_pipeline_s=None if report_closed is None else (report_closed-p["clock_start_utc_ns"])/1e9,
           wall_time_scope="trial_wall_s spans first trial start to last episode seal. closed_ns is the recorded report-completion timestamp when available, otherwise the last native result seal. first_verified_ns is independent of campaign timing.",
           peak_simultaneous_case_intervals=int(active.max()),qualified_world_slots=resource["qualification"]["slots"],
           resource_samples=resource["samples"],resource_window_first=resource["first"],resource_window_last=resource["last"],resources=resource)
    write_json(path,q)
    return q


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch-live",action="store_true",help="observe an active Gazebo campaign through kernel process exit")
    args=parser.parse_args()
    observed=watch_campaign_process() if args.watch_live else None
    if observed is not None:print(json.dumps(observed),flush=True)
    q=main(observed)
    print(q["target_complete"],q["outcomes"],q["trial_wall_s"],q["compressed_elapsed_s"])
