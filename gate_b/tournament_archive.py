"""Publish the acceptance index for a completed local tournament, retaining the signed data in WSL."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from .tournament import DEFAULT_RUN, PROJECT, digest_file, immutable_json, verify_execution
from .tournament_selection import verify_freeze


def archive(root, *, commit=False):
    root=root.resolve(strict=True)
    report=root/"report"
    inputs=report/"report-inputs.json"
    if not inputs.is_file():
        raise RuntimeError("formal report inputs are incomplete")
    verify_execution(root)
    verify_freeze(root)
    hashes=json.loads(inputs.read_bytes())
    for item,expected in hashes.items():
        path=(root/item).resolve(strict=True)
        if not(path.is_relative_to(root) or path.is_relative_to(PROJECT)) or digest_file(path)!=expected:
            raise ValueError(f"changed final report input: {item}")
    reg=json.loads((root/"registration.json").read_bytes())
    stats=json.loads((root/"heldout/statistics.json").read_bytes())
    if (not stats["coverage"]["complete"] or stats["coverage"]["physical"]!=2880
            or stats["repeat_count"]!=10000 or reg["total_training_episodes"]!=25000):
        raise ValueError("acceptance requires all registered physical trials and paired intervals")
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=PROJECT,text=True).strip()
    if branch!="phase2/milestone2-tournament":
        raise RuntimeError("original tournament branch must be checked out for its local acceptance archive")
    location=PROJECT/"evidence/tournament/formal"
    location.mkdir(exist_ok=True)
    files={
        "正式打擂报告":report/"里程碑2正式打擂验收报告.md","分层安全结果":report/"分层终局与机械安全.md",
        "模型与权重":report/"模型与权重.md","对照图":report/"paired-results.png","物理证据索引":report/"physical-evidence.csv",
        "逐情景 CSV":root/"heldout/per-scenario.csv","逐情景 JSON":root/"heldout/per-scenario.json",
        "尝试台账":root/"heldout/ledger.jsonl","置信区间":root/"heldout/statistics.json",
        "训练预算":report/"training-budget.csv","运行源码锁":root/"execution-lock.json","模型冻结清单":root/"model-freeze.json",
        "报告输入校验":inputs,
    }
    index={title:dict(path=os.path.relpath(path,location),sha256=digest_file(path)) for title,path in files.items()}
    immutable_json(location/"验收归档.json",dict(run_directory=str(root),registered_training=25000,
        previous_teacher_training=3,heldout=stats["coverage"]["physical"],paired_resamples=stats["repeat_count"],files=index))
    lines=["# 里程碑 2 正式验收归档","",
           "本次验收使用修正教师的 25,000 个真实训练回合和 2,880 个配对留出回合。旧教师的三个超时回合单独归档。",
           ""]
    lines.extend(f"- [{name}](<{item['path']}>)" for name,item in index.items())
    md=location/"验收归档.md"
    encoded=("\n".join(lines)+"\n").encode()
    if md.is_file() and md.read_bytes()!=encoded:
        raise ValueError("an existing acceptance index points to another delivery")
    if not md.exists():
        with md.open("xb") as out:
            out.write(encoded)
    if commit:
        paths=[str((location/k).relative_to(PROJECT)) for k in ("验收归档.md","验收归档.json")]
        subprocess.run(["git","add","--",*paths],cwd=PROJECT,check=True)
        pending=subprocess.run(["git","diff","--quiet","HEAD","--",*paths],cwd=PROJECT).returncode
        if pending not in (0,1):
            raise RuntimeError("could not check acceptance index before committing")
        if pending:
            subprocess.run(["git","-c","user.name=Codex","-c","user.email=codex@localhost","commit",
                            "--only","-m","Archive complete physical Milestone 2 tournament and paired evidence","--",*paths],
                           cwd=PROJECT,check=True)
    return md


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT_RUN)
    p.add_argument("--commit",action="store_true")
    args=p.parse_args()
    print(archive(args.root,commit=args.commit))
