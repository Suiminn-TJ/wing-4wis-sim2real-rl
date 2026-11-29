"""Isolated 4/5-slot target Gazebo driver and development-only resource qualification."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import threading
import time

from gate_b.worker import RemotePlant
from .gazebo_speed import resource_sample


class FastPlant(RemotePlant):
    def __init__(self,slot,angle,run_root,*,steering_trace=False):
        if slot not in range(5):
            raise ValueError("registered resource qualification covers slots 0 through 4")
        self.slot,self.angle=slot,angle
        self.steering_trace=steering_trace
        self.episode=self.terminal=None
        self.run_root=Path(run_root).resolve()
        self.run_root.mkdir(parents=True,exist_ok=True)
        self._start(self._fresh_path())


def make_env(slot,angle,run_root,*,steering_trace=False,**options):
    from gate_b.env import GateBEnv
    return GateBEnv(FastPlant(slot,angle,run_root,steering_trace=steering_trace),**options)


def swap():
    mem={k:int(v.split()[0]) for k,v in (x.split(":") for x in Path("/proc/meminfo").read_text().splitlines())}
    vm={k:int(v) for k,v in (x.split() for x in Path("/proc/vmstat").read_text().splitlines()) if k in ("pswpin","pswpout")}
    return mem["MemAvailable"],mem["SwapTotal"]-mem["SwapFree"],vm["pswpin"],vm["pswpout"]


def dump(f,value):
    tmp=f.with_suffix(".tmp");tmp.write_text(json.dumps(value,allow_nan=False,indent=2)+"\n");os.replace(tmp,f)


def probe_slot(job):
    slot,slots,base,full=job
    area=base/str(slot);area.mkdir()
    with make_env(slot,-30,area,training=False,fixed_action=5,limit_s=12.) as env:
        results=[]
        for j,limit in enumerate((12.,135.) if full else (12.,)):
            env.limit_s=limit
            seed=4834580+slot+j*10
            layout=("parallel","diagonal")[slot%2]
            start=time.monotonic()
            env.reset(seed=seed,options={"layout":layout})
            ready=env.packet["ready"]
            (area/f"ready-{j}").touch()
            until=time.monotonic()+150
            while len(list(base.glob(f"*/ready-{j}")))<slots:
                if (base/"halt").exists() or time.monotonic()>until:
                    raise RuntimeError("peer failed qualification or readiness deadline")
                time.sleep(.10)
            active=time.monotonic();requests=[]
            while True:
                if (base/"halt").exists():
                    raise RuntimeError("stopped by measured resource gate")
                _,_,done,trunc,info=env.step(5);requests.append(5)
                if done or trunc:break
            metrics=info["physics"]
            if trunc or not metrics["finite_xyz"] or metrics["cloud_frames"]<=0 or ready["finite_xyz"]<=0:
                raise RuntimeError("invalid real sensor/control episode")
            if j==0 and (info["reason"]!="timeout" or abs(info["elapsed_s"]-12.)>1e-7):
                raise RuntimeError("12-second physics window truncated")
            raw=json.loads(next((env.driver.out).glob("physics-attestation.json")).read_text())
            if not raw["validated"]:raise RuntimeError("invalid ODE fingerprint")
            row=dict(slot=slot,domain=108+slot,master=15508+slot,seed=seed,layout=layout,limit_s=limit,
                     elapsed_s=info["elapsed_s"],reason=info["reason"],finite_xyz=metrics["finite_xyz"],
                     scans=metrics["cloud_frames"],four_contact=metrics["four_wheel_steps"]/metrics["physics_steps"],
                     sdk_control_steps=metrics["control_intervals"],action_count=len(requests),actions=requests,
                     start_wall_s=start,active_start_wall_s=active,end_wall_s=time.monotonic(),world=str(env.driver.out),
                     sdf_sha=raw["compiled_sdf_sha256"])
            results.append(row);dump(area/f"episode-{j}.json",row)
        return results


def probe(base,slots,full):
    base.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();stop=threading.Event();samples=[];init=swap();failure=[]
    def meter():
        while not stop.is_set():
            avail,used,pin,pout=swap()
            _,rss,_=resource_sample(os.getpid())
            proc=sum(1 for p in Path("/proc").glob("[0-9]*/comm") if proc_name(p)=="gzserver")
            samples.append(dict(t_s=time.monotonic()-start,available_kib=avail,tree_rss_kib=rss,
                                swap_used_kib=used,pswpin=pin,pswpout=pout,gzservers=proc))
            if avail<2*1024**2 or used>0 or pin>init[2] or pout>init[3]:
                failure.append("memory/swap gate");(base/"halt").touch()
            stop.wait(.25)
    monitor=threading.Thread(target=meter);monitor.start()
    try:
        with ProcessPoolExecutor(slots,mp_context=multiprocessing.get_context("spawn")) as pool:
            items=list(pool.map(probe_slot,[(s,slots,base,full) for s in range(slots)]))
    finally:
        stop.set();monitor.join()
        dump(base/"resource.json",samples)
    wall=time.monotonic()-start
    waves=[]
    for j in range(2 if full else 1):
        rows=[r[j] for r in items]
        secs=sum(r["elapsed_s"] for r in rows)
        active=max(r["end_wall_s"] for r in rows)-min(r["active_start_wall_s"] for r in rows)
        waves.append(dict(rows=rows,sim_s=secs,concurrent_active_wall_s=active,active_rtf=secs/active))
    elapsed=sum(w["sim_s"] for w in waves)
    ok=not failure and max(r["gzservers"] for r in samples)>=slots
    summary=dict(slots=slots,passed=ok,waves=waves,wall_s=wall,total_sim_s=elapsed,total_rtf=elapsed/wall,
                 min_available_kib=min(r["available_kib"] for r in samples),peak_tree_rss_kib=max(r["tree_rss_kib"] for r in samples),
                 peak_swap_used_kib=max(r["swap_used_kib"] for r in samples),
                 swap_in_delta=samples[-1]["pswpin"]-init[2],swap_out_delta=samples[-1]["pswpout"]-init[3],
                 max_simultaneous_worlds=max(r["gzservers"] for r in samples))
    dump(base/"summary.json",summary)
    if not ok:raise RuntimeError("resource qualification failed")
    return summary


def proc_name(path):
    try:return path.read_text().strip()
    except (OSError,UnicodeError):return ""


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path);p.add_argument("--slots",type=int,choices=(4,5),required=True)
    p.add_argument("--full",action="store_true")
    args=p.parse_args()
    os.environ.update(WING_M3_MU="1",WING_M3_STEER_RPM="50",WING_GATE_DELAY_MS="0",
                      OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    result=probe(args.base,args.slots,args.full)
    print(json.dumps({k:v for k,v in result.items() if k!="waves"}))
