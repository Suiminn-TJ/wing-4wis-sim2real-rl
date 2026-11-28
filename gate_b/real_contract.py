"""Brief three-WSL-worker physical Gym/Maskable contract; never optimizes a policy."""
import argparse
from functools import partial
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import threading
import time

import numpy as np

from .observations import PUBLIC_KEYS, require_ready

ROOT=Path(__file__).resolve().parents[1]


class Resources:
    def __init__(self):
        self.samples=[]
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.lock=threading.Lock()
        self.cpu={}
        self.workers=[]

    def snapshot(self):
        with self.lock:
            page=os.sysconf("SC_PAGE_SIZE")
            by_pid={}
            for path in Path("/proc").glob("[0-9]*/stat"):
                try:
                    line=path.read_text()
                    bracket=line.rindex(")")
                    tail=line[bracket+2:].split()
                    by_pid[int(path.parent.name)]=(int(tail[1]),line[line.index("(")+1:bracket],
                        int(tail[21])*page,int(tail[19]),int(tail[11])+int(tail[12]))
                except (FileNotFoundError,ProcessLookupError,PermissionError,IndexError,ValueError):
                    continue
            def family(root):
                members={root}
                while True:
                    children={pid for pid,data in by_pid.items() if data[0] in members}
                    if children<=members:break
                    members.update(children)
                return {pid for pid in members if pid in by_pid}
            group=family(os.getpid())
            for pid in group:
                data=by_pid[pid]
                self.cpu[(pid,data[3])]=data[4]
            available=next(int(row.split()[1])*1024 for row in Path("/proc/meminfo").read_text().splitlines()
                           if row.startswith("MemAvailable:"))
            gzs=[by_pid[pid] for pid in group if by_pid[pid][1]=="gzserver"]
            slots=[sum(by_pid[pid][2] for pid in family(worker)) for worker in self.workers]
            row=dict(wall_s=time.monotonic(),available=available,rss=sum(by_pid[pid][2] for pid in group),
                     gz=len(gzs),gz_rss=sum(g[2] for g in gzs),slot_rss=slots,
                     tree_cpu_s=sum(self.cpu.values())/os.sysconf("SC_CLK_TCK"))
            self.samples.append(row)
            return row

    def run(self):
        while not self.stop.is_set():
            self.snapshot()
            self.stop.wait(.25)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join(3.)

    def check(self):
        if self.samples and self.samples[-1]["available"]<2*2**30:
            raise RuntimeError("available WSL memory dropped below 2 GiB")


def reset_audit(packet):
    require_ready(packet["ready"],packet["public"]["t"])
    assert set(packet["public"])==PUBLIC_KEYS
    return {"generation":packet["generation"],"ready":packet["ready"],"time":packet["public"]["t"],
            "public_keys":sorted(packet["public"]),"min_sector_m":min(packet["public"]["sectors"]),
            "max_sector_m":max(packet["public"]["sectors"])}


def archive_contacts(directory):
    for src in directory.glob("engine-*/contacts.csv"):
        compressed=src.with_suffix(".csv.gz")
        with src.open("rb") as data,gzip.open(compressed,"wb",compresslevel=2) as dest:
            shutil.copyfileobj(data,dest)
        with src.open("rb") as raw,gzip.open(compressed,"rb") as restored:
            hashes=[hashlib.sha256() for unused in range(2)]
            for stream,h in zip((raw,restored),hashes):
                for data in iter(lambda:stream.read(2**20),b""):
                    h.update(data)
            if hashes[0].digest()!=hashes[1].digest():
                raise IOError("contact compression changed the evidence")
        src.unlink()


def reap_owned(run):
    """A VecEnv pipe can break before SB3 calls env.close() on sibling workers."""
    marker=("WING_B_CONTRACT_OWNER="+str(run)).encode()
    def owned():
        members=[]
        for path in Path("/proc").glob("[0-9]*/environ"):
            try:
                pid=int(path.parent.name)
                if pid==os.getpid() or path.stat().st_uid!=os.getuid() or marker not in path.read_bytes().split(b"\0"):
                    continue
                status=(path.parent/"stat").read_text().split(") ",1)[1].split()
                if status[0]!="Z":
                    members.append(pid)
            except (FileNotFoundError,PermissionError,ProcessLookupError):
                continue
        return members
    survivors=owned()
    for sig,timeout in ((signal.SIGTERM,3.),(signal.SIGKILL,1.)):
        if not survivors:break
        for pid in survivors:
            try:os.kill(pid,sig)
            except ProcessLookupError:pass
        until=time.monotonic()+timeout
        while owned() and time.monotonic()<until:
            time.sleep(.1)
        survivors=owned()
    return survivors


def main():
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from sb3_contrib.common.maskable.utils import get_action_masks
    from .worker import make_env
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--limit",type=float,default=3.)
    args=parser.parse_args()
    if not .04<=args.limit<=8. or abs(args.limit/.020-round(args.limit/.020))>1e-8:
        parser.error("short contract duration must lie in [.04,8] simulation seconds")
    dest=args.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    vec=None
    events=[]
    from .tournament_profile import MANIFEST, apply_profile, digest, profile
    definition=profile()
    apply_profile(definition,os.environ)
    os.environ["WING_B_CONTRACT_OWNER"]=str(dest)
    summary={"source":"real three-slot tournament physics benchmark; no optimizer or formal evaluation",
             "profile":definition["profile"],"physics_parameters":definition["environment"],
             "manifest_sha256":digest(MANIFEST.read_bytes()),
             "passed":False,"duration_per_worker_s":args.limit}
    with Resources() as res:
        try:
            factories=[partial(make_env,slot=i,angle=-30,run_root=dest,limit_s=args.limit,training=False)
                       for i in range(3)]
            vec=SubprocVecEnv(factories,start_method="forkserver")
            res.workers=[p.pid for p in vec.processes]
            vec.seed(941001)
            vec.set_options([{"layout":layout} for layout in ("parallel","diagonal","parallel")])
            obs=vec.reset()
            assert obs["actor"].shape==(3,100) and not obs["critic"].any()
            first=[reset_audit(p) for p in vec.get_attr("packet")]
            summary["initial_resets"]=first
            res.check()
            action_set=np.asarray([0,1,5],dtype=np.int64)
            def timed_phase(duration,label):
                # Short timeout probes retain fixed actions. In the 30 s load test
                # each worker receives the same cyclic policy with an offset.
                # This prevents a slot assigned only safe holds from controlling
                # the duration of every synchronous SubprocVecEnv.step.
                def policy_at(tick):
                    return np.roll(action_set,-(tick%3)) if label=="throughput" else action_set
                action_schedule=[policy_at(i).tolist() for i in range(3 if label=="throughput" else 1)]
                (dest/("release-"+label+".json")).write_text(json.dumps({
                    "phase":label,"scheduled_actions_by_tick_and_slot":action_schedule,
                    "requested_sim_seconds_per_worker":duration,
                    "measurement":"common release to last terminal and native SB3 autoreset",
                    "completed_slots":"park after verified terminal" if label=="hard_limit" else "remain in synchronous VecEnv.step",
                },indent=2)+"\n")
                actual_sim=[0.]*3
                counted_decisions=[0]*3
                all_decisions=[0]*3
                first_resources=res.snapshot()
                timed=first_resources["wall_s"]
                finals=[[] for _ in range(3)]
                valid_sim=[0.]*3
                target_s=duration
                max_steps=1+math.ceil((2*duration)/.020)
                for tick in range(max_steps):
                    chosen=policy_at(tick)
                    mask=get_action_masks(vec)
                    assert mask.shape==(3,7) and mask[np.arange(3),chosen].all()
                    active_slots=[j for j in range(3) if valid_sim[j]<target_s-1e-7]
                    if label=="hard_limit" and len(active_slots)<3:
                        # SB3 subprocess "step" includes the real Gym step and
                        # native autoreset. Park workers whose timeout has already
                        # been verified; do not generate unrelated reset traffic.
                        for j in active_slots:
                            vec.remotes[j].send(("step",chosen[j]))
                        results=[]
                        for j in active_slots:
                            _,rew,finished,info,reset_info=vec.remotes[j].recv()
                            latest=list(vec.reset_infos)
                            latest[j]=reset_info
                            vec.reset_infos=latest
                            results.append((j,rew,finished,info))
                    else:
                        _,rewards,dones,infos=vec.step(chosen)
                        results=list(zip(range(3),rewards,dones,infos))
                    for j,rew,finished,info in results:
                        all_decisions[j]+=1
                        actual_sim[j]+=info["tau_s"]
                        if valid_sim[j]>=target_s-1e-7:
                            continue
                        counted_decisions[j]+=1
                        event={"slot":j,"phase":label,"tick":tick,"action":int(chosen[j]),
                               "mask":mask[j].tolist(),"tau_s":info["tau_s"],"elapsed_s":info["elapsed_s"],
                               "reason":info["reason"],"physics":info["physics"],"reward":float(rew)}
                        events.append(event)
                        assert info["tau_s"]>0 and 0<=info["elapsed_s"]<=duration+1e-7
                        assert sum(event["physics"]["tracking_excess_s_wheel"])>=event["physics"]["tracking_excess_s"]-1e-8
                        if finished:
                            assert info["TimeLimit.truncated"] is False
                            if info["reason"]=="timeout":
                                assert info["reward_terms"]["terminal"]==-20.
                                assert math.isclose(info["elapsed_s"],duration,abs_tol=1e-7)
                                valid_sim[j]+=info["elapsed_s"]
                            assert info["terminal_observation"]["actor"].shape==(100,)
                            assert not info["terminal_observation"]["critic"].any()
                            finals[j].append(event)
                    res.check()
                    if all(v>=target_s-1e-7 for v in valid_sim):
                        break
                last_resources=res.snapshot()
                elapsed=last_resources["wall_s"]-timed
                samples=[r for r in res.samples if timed<=r["wall_s"]<=last_resources["wall_s"]]
                at_peak=max(samples,key=lambda x:x["rss"])
                measured_resources=dict(
                    available_min_gib=min(r["available"] for r in samples)/2**30,
                    peak_tree_rss_gib=at_peak["rss"]/2**30,
                    per_slot_tree_rss_at_group_peak_gib=[v/2**30 for v in at_peak["slot_rss"]],
                    peak_gzserver_sum_gib=max(r["gz_rss"] for r in samples)/2**30,
                    tree_cpu_s=last_resources["tree_cpu_s"]-first_resources["tree_cpu_s"],
                    mean_tree_vcpu=(last_resources["tree_cpu_s"]-first_resources["tree_cpu_s"])/elapsed,
                    resource_samples=len(samples))
                reasons=[e["reason"] for batch in finals for e in batch]
                return dict(resources=measured_resources,finals=finals,worker_sim_seconds=valid_sim,counted_sim_s=sum(valid_sim),
                            action_schedule=action_schedule,total_executed_decision_s_by_slot=actual_sim,
                            total_executed_decision_s=sum(actual_sim),
                            extra_decision_s_by_slot=[max(0.,a-b) for a,b in zip(actual_sim,valid_sim)],
                            counted_decisions_by_slot=counted_decisions,total_decisions_by_slot=all_decisions,
                            failures=[r for r in reasons if r!="timeout"],completed_target=all(v>=target_s-1e-7 for v in valid_sim),
                            end_to_end_wall_s=elapsed,aggregate_rtf=sum(valid_sim)/elapsed,
                            release_monotonic=timed,end_monotonic=timed+elapsed)

            summary["warmup_hard_limit"]=timed_phase(args.limit,"hard_limit")
            after=vec.get_attr("packet")
            for i,pkt in enumerate(after):assert pkt["generation"]!=first[i]["generation"]
            summary["auto_reset_epochs"]=[p["generation"] for p in after]
            # Shared release after all workers are at a new episode boundary.
            vec.set_attr("limit_s",30.)
            vec.seed(941101)
            vec.set_options([{"layout":layout} for layout in ("parallel","diagonal","parallel")])
            vec.reset()
            summary["throughput_resets"]=[reset_audit(p) for p in vec.get_attr("packet")]
            summary["throughput"]=timed_phase(30.,"throughput")
            timed=summary["throughput"]
            assert all(t>=30.-1e-7 for t in timed["worker_sim_seconds"])
            summary.update({"counted_sim_s":timed["counted_sim_s"],"end_to_end_wall_s":timed["end_to_end_wall_s"],
                            "aggregate_rtf":timed["aggregate_rtf"],"timing":"post-warmup common release to last terminal with SB3 autoreset; additional stepped episodes in finished slots excluded",
                            "passed":not timed["failures"] and not summary["warmup_hard_limit"]["failures"]})
            # This separate snapshot is outside the timed throughput result. Use only
            # actually legal pivot actions; record an unavailable pivot explicitly.
            vec.set_attr("limit_s",4.)
            vec.seed(941201)
            vec.set_options([{"diagnostic_p4":True,"layout":x} for x in ("parallel","diagonal","parallel")])
            vec.reset()
            packets=vec.get_attr("packet")
            masks=get_action_masks(vec)
            requested=(2,3,4)
            selected=[action if masks[i,action] else 2 for i,action in enumerate(requested)]
            _,_,_,info=vec.step(selected)
            summary["p4_sensor_diagnostic"]=[
                {"slot":i,"requested":a,"applied":selected[i],"requested_legal":bool(masks[i,a]),
                 "public_sectors_m":p["public"]["sectors"],"mask":masks[i].tolist(),
                 "public_pivot_options":p.get("pivot_options"),
                 "scorer_only_clearance_m":p["critic"][3],"reset":reset_audit(p),
                 "measured_option_s":info[i]["tau_s"],"outcome":info[i]["reason"]}
                for i,(a,p) in enumerate(zip(requested,packets))]
        except BaseException as exc:
            summary["failure"]=repr(exc)
            # Broken sibling pipes can otherwise make SubprocVecEnv.close() wait forever.
            summary["remaining_after_failure"]=reap_owned(dest)
            raise
        finally:
            if vec is not None:
                try:
                    vec.close()
                except (BrokenPipeError,EOFError,ConnectionResetError) as exc:
                    summary["passed"]=False
                    summary["close_error"]=repr(exc)
            if not summary["passed"]:
                summary["remaining_owned_processes"]=reap_owned(dest)
            summary["wall_including_startup_shutdown_s"]=time.monotonic()-started
            if res.samples:
                summary["min_available_gib"]=min(s["available"] for s in res.samples)/2**30
                summary["peak_tree_rss_gib"]=max(s["rss"] for s in res.samples)/2**30
                summary["max_simultaneous_gzservers"]=max(s["gz"] for s in res.samples)
                with (dest/"resources.jsonl").open("w") as f:
                    for row in res.samples:f.write(json.dumps(row)+"\n")
                if summary["max_simultaneous_gzservers"]!=3 or summary["min_available_gib"]<2.:
                    summary["passed"]=False
            attestations={}
            for engine in sorted(p for p in dest.glob("engine-*") if p.is_dir()):
                manifest=engine/"physics-attestation.json"
                record=json.loads(manifest.read_text()) if manifest.exists() else {}
                attestations[engine.name]={"validated":record.get("validated",False),
                    "domain":record.get("domain"),"compiled_sdf_sha256":record.get("compiled_sdf_sha256")}
            summary["world_attestations"]=attestations
            if ({r["domain"] for r in attestations.values()}!={108,109,110}
                    or not all(r["validated"] and r["compiled_sdf_sha256"]==definition["compiled_sdf_sha256"]
                               for r in attestations.values())):
                summary["passed"]=False
            with (dest/"transitions.jsonl").open("w") as f:
                for row in events:f.write(json.dumps(row,allow_nan=False)+"\n")
            (dest/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
            archive_contacts(dest)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("throughput","warmup_hard_limit","initial_resets","throughput_resets")}))
    if not summary["passed"]:
        raise SystemExit(2)

if __name__=="__main__":
    main()
