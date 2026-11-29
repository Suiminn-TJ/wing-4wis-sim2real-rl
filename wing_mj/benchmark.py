"""Compare six fixed twelve-second B2 development missions, including startup and reset."""
import argparse
from concurrent.futures import ProcessPoolExecutor,wait
import multiprocessing
import os
import time

from .gazebo_speed import resource_sample

from .collect import write_json
from .protocol import OUT,memory_kib

def batch(indices,cpu):
    os.sched_setaffinity(0,{cpu})
    from .env import make_env
    result=[]
    env=make_env(angle=-30,training=False,fixed_action=5,limit_s=12.)
    try:
        for i in indices:
            start=time.monotonic()
            seed=4833110+i
            layout=("parallel","diagonal")[i%2]
            env.reset(seed=seed,options={"layout":layout})
            actions=[]
            while True:
                if not env.action_masks()[5]:
                    raise RuntimeError("B2 public controller shield has no legal A5")
                _,_,done,trunc,info=env.step(5)
                actions.append(5)
                if done or trunc:break
            if abs(info["elapsed_s"]-12.)>.001 or info["reason"]!="timeout":
                raise RuntimeError("benchmark case terminated early")
            result.append(dict(seed=seed,layout=layout,actions=actions,sim_s=info["elapsed_s"],
                wall_s=time.monotonic()-start,worker=os.getpid()))
    finally:
        env.close()
    return result

def bench(count):
    before=time.monotonic()
    lowest=memory_kib()
    peak=0
    _,_,baseline=resource_sample(os.getpid())
    cpu_s={}
    with ProcessPoolExecutor(count,mp_context=multiprocessing.get_context("spawn")) as pool:
        cpus=sorted(os.sched_getaffinity(0))
        fs=[pool.submit(batch,list(range(w,6,count)),cpus[w]) for w in range(count)]
        while True:
            _,pending=wait(fs,timeout=.1)
            free,rss,cpu=resource_sample(os.getpid())
            lowest=min(lowest,free)
            cpu_s.update(cpu)
            peak=max(peak,rss*1024)
            if lowest<2*1024**2:
                raise MemoryError("2 GiB reserve violated")
            if not pending:break
        rows=sorted(sum((f.result() for f in fs),[]),key=lambda r:r["seed"])
    wall=time.monotonic()-before
    from .physics import DEFAULT_REF
    from .protocol import ROOT
    from .collect import digest
    code={n:digest(ROOT/"wing_mj"/n) for n in ("env.py","physics.py","physics_step.c","sensors.py","h16_bridge.py")}
    return dict(runtime_sha256=code,contact_solref_s=DEFAULT_REF,workers=count,worker_cpus=cpus[:count],episodes=rows,sim_s=sum(r["sim_s"] for r in rows),wall_s=wall,
        aggregate_rtf=sum(r["sim_s"] for r in rows)/wall,peak_sum_rss_bytes=peak,monitored_cpu_core_equiv=(sum(cpu_s.values())-sum(baseline.values()))/wall,
        min_memavailable_kib=lowest,thread_env={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("workers",type=int,choices=(1,3,6));a=p.parse_args()
    result=bench(a.workers)
    write_json(OUT/f"mujoco-bench-{a.workers}.json",result)
    print(result["workers"],result["wall_s"],result["aggregate_rtf"],result["min_memavailable_kib"])
