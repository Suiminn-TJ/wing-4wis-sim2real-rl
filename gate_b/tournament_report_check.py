"""Temporary CPU-only signed-shape reporting fixture. No real held-out directory or simulator is opened."""
import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import tournament_report as R
from . import tournament_progress as P
from .evaluation import METHODS,WHEELS,COMPARISONS,expected,evaluate


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,allow_nan=False)+"\n")


def budget_fixture(root,cfg):
    n=0
    for train in cfg["training"]["seeds"]:
        for method,variants in (("b5",R.B5_VARIANTS),("m2",R.M2_VARIANTS)):
            for v in variants:
                base=root/"learning"/method/v/str(train)
                file=base/"episodes.jsonl";base.mkdir(parents=True)
                rows=[dict(assignment={"id":e},source="gazebo",native_sha256="fixture-only",steps=3,sim_s=.6,teacher_steps=1) for e in range(2)]
                file.write_text("".join(json.dumps(r)+"\n" for r in rows))
                save(base/"training.json",dict(seed=train,method=method,variant=v,source="gazebo",angle=-30,ledger_sha256=R.digest_file(file)));n+=2
        save(root/"m1-models"/str(train)/"fit.json",dict(kind="m1",train_seed=train,episodes=[dict(episode=0,steps=3,sim_s=.5,expert_calls=2)]));n+=1
    return n


def fixture_models(root, cfg):
    import torch
    from .learning.contracts import ClockFixture
    from .learning.smdp_ppo import TimedMaskablePPO
    from .learning.training_job import publish as publish_actor
    from . import tournament_selection as selection
    from .tournament_eval import bundle

    torch.set_num_threads(1)
    probe=root/"cpu-fixture-actors";probe.mkdir()
    model=TimedMaskablePPO(env=ClockFixture(0),n_steps=4,batch_size=2,device="cpu",seed=123)
    for seed in cfg["training"]["seeds"]:
        sample=publish_actor(model,probe,f"seed-{seed}",seed)
        for group,variants in (("b5",R.B5_VARIANTS),("m2",R.M2_VARIANTS)):
            for variant in variants:
                base=root/"learning"/group/variant/str(seed)
                meta=R.read(base/"training.json")
                save(base/"registration.json",dict(variant=variant,seed=seed))
                meta["registration_sha256"]=R.digest_file(base/"registration.json")
                meta["artifacts"]={}
                for name in (("bc","dagger-round-3","dagger") if group=="b5" else ("m2-750","m2")):
                    record=dict(sample,zip=name+".zip",onnx=name+".onnx",episodes=2)
                    for suffix in ("zip","onnx"):
                        os.link(probe/sample[suffix],base/record[suffix])
                    meta["artifacts"][name]=record
                save(base/"training.json",meta)
    for method,slug in selection.BUNDLES.items():
        for seed in [None] if method in R.STATIC else cfg["training"]["seeds"]:
            base=root/"planning-models" if seed is None else root/"m1-models"/str(seed)
            dest=base/slug/"model.json"
            payload={}
            if method!="B3":
                save(dest.parent/"timing.json",{"test_only":True})
                payload["timing.json"]=R.digest_file(dest.parent/"timing.json")
            save(dest,dict(method=method,train_seed=seed,abi=bundle.ABI,files=payload,reporting_test_only=True))
            fit=R.read(base/"fit.json")
            fit.setdefault("model_sha256",{})[slug]=R.digest_file(dest)
            fit["release_sha256"]=R.digest_file(selection.RELEASE)
            save(base/"fit.json",fit)
    records=[];decisions=[];digests={}
    with patch.object(bundle,"PROTOCOL",root/"protocol.json"):
        for method,seed,options in selection.outputs(root,cfg["training"]["seeds"]):
            chosen="earlier" if "earlier" in options and seed==19 else "final"
            for label,source in options.items():
                bundle.publish(root/"candidates"/label,method,seed,source)
            manifest=bundle.publish(root/"bundles",method,seed,options[chosen])
            digest=R.digest_file(manifest)
            digests[f"{method}/{seed or 'static'}"]=digest
            records.append(dict(method=method,train_seed=seed,path=str(manifest.relative_to(root)),sha256=digest))
            decisions.append(dict(method=method,train_seed=seed,scores={label:{} for label in options},selected=chosen))
    save(root/"selection-results.json",decisions)
    save(root/"model-freeze.json",dict(bundles=records,selection_sha256=R.digest_file(root/"selection-results.json")))
    return digests


def inputs(root):
    cfg=dict(training=dict(routes=[-30,-40],seeds=[19,43],held_out=[dict(seed=s,layout=l) for s,l in
             ((11,"parallel"),(12,"diagonal"),(13,"parallel"),(14,"diagonal"))],paired_resamples=40,
             bootstrap_seed=921,demonstrations=1,dagger_rounds=1,dagger_episodes_per_round=1,m2_episodes=2,m1_episodes=1),
             smdp={"full_deadline_s":135.})
    cfg["training_episode_budget"]=budget_fixture(root,cfg)
    allcases=sorted(expected(cfg),key=str);cfg["official_test_episodes"]=len(allcases)
    save(root/"protocol.json",cfg);save(root/"release.json",dict(sdk_release="fixture-only",business_rtf=1.79))
    save(root/"registration.json",dict(baseline="CPU fixture",training_seeds=cfg["training"]["seeds"],selection_scenarios=[{}]*6,
         b5_variants=R.B5_VARIANTS,m2_variants=R.M2_VARIANTS,calibration_seeds=[100,101,102]))
    save(root/"planning-models/fit.json",dict(episodes=[{},{}]))
    bundles=fixture_models(root,cfg)
    boundary=root/"deployment/probe/boundary.json";save(boundary,dict(passed=True,models_sha256=bundles))
    save(root/"deployment/verified.json",dict(path=str(boundary.relative_to(root)),sha256=R.digest_file(boundary)))
    held=root/"heldout";held.mkdir();save(held/"partition.json",{"fixture":True})
    rows=[]
    for serial,(m,train,a,l,seed) in enumerate(allcases):
        d=held/f"case-{serial}";d.mkdir()
        base=d.name+"/"
        success=m not in ("B2","M2-no-warmup") and seed!=13
        r=dict(method=m,train_seed=train,route_angle=a,layout=l,seed=seed,source="gazebo",trace=base+"episode.json",
            reason="success" if success else "h16_fault",elapsed_s=3. if success else 2.,generation=["fixture",serial],
            case_wall_start_ns=(1000+serial%3)*10**9,case_wall_end_ns=(1010+serial%3)*10**9,
            native_proof=base+"native-window.json",manifest_sha256=bundles[f"{m}/{train or 'static'}"],
            min_clearance_m=.04,tracking_excess_s=.02,control_intervals=150 if success else 100,
            **{f"tracking_excess_{w}_s":.02 if w=="rl" else 0. for w in WHEELS},raw_comparable_intervals=0,
            max_raw_request_jump_deg=None,raw_pair_fraction=0.,max_reference_jump_deg=1.3,max_actual_jump_deg=1.1,
            four_wheel_contact_fraction=1.,mode_changes=1,extra_stops=0,shield_interventions=0,public_guard_holds=0,
            public_caution_ticks=0,p5_exit_result="not_started" if success else "protected_abort")
        r.update(physics_steps=round(r["elapsed_s"]*1000),failure_trace=None if success else base+"decisions.jsonl",
                 steering_trace=base+"steering.csv" if m=="B2" else None)
        if m=="B2":(d/"steering.csv").write_text("fixture\n")
        if not success:(d/"decisions.jsonl").write_text("{}\n")
        save(d/"native-window.json",dict(epoch=r["generation"],source="fixture-contacts",counted_steps=r["physics_steps"],
             missing_steps=0,four_wheel_steps=r["physics_steps"],source_sha256="fixture-only"))
        (d/"fixture-contacts").write_text("fixture only\n");save(d/"episode.json",r)
        rows.append({**r,"attempt":1})
    save(held/"per-scenario.json",rows)
    with (held/"per-scenario.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    (held/"ledger.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    stats=evaluate(rows,cfg,artifact_root=held);save(held/"statistics.json",stats)
    return cfg,rows


def wall_checks(root,cfg):
    folder=root/"commands";folder.mkdir()
    def command(label,begin,end=None,codes=(0,),**extra):
        ns=begin*10**9
        base=dict(label=label,start_ns=ns,command_arguments=[["one"] for _ in codes])
        save(folder/f"{ns}-{label}.started.json",dict(**base,**extra))
        if end is not None:
            save(folder/f"{ns}-{label}.json",dict(**base,wall_s=end-begin,exit_codes=codes))
    command("b5-primary-19",1,7,(0,0,0))
    command("m1-19",4,9)
    command("b5-primary-19",11,13,(1,))
    command("m2-no-mask-19",8,boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            supervisor_pid=os.getpid(),supervisor_start_ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]))
    command("fit-m1-43",10,supervisor_pid=os.getpid(),supervisor_start_ticks=-1,boot_id="retired")
    for slot in range(3):(folder/f"25000000000-b4-calibration-{slot}.log").touch()
    command("validation-final",26,30);command("heldout",31,35)
    wall=P.wall_clock(root,now_ns=14*10**9)
    train=wall["stages"]["training"]
    assert train["closed_union_s"]==10 and train["observed_union_s"]==13 and train["unknown_end_commands"]==1
    assert train["active_commands"]==1 and train["failed_commands"]==1
    assert wall["stages"]["calibration"]["unknown_end_commands"]==1
    group=P.evaluation_progress(root,R.read(root/"registration.json"),cfg["training"],wall,1.803)
    b2=group["heldout/B2"]
    assert b2["episode_window_union_s"]<=12 and b2["covered_case_windows"]==b2["sealed"]
    # Exercise the read-only snapshot, excluding all evaluation ledgers by default.
    with patch.object(P,"PROTOCOL",root/"protocol.json"),patch.object(P,"RELEASE",root/"release.json"):
        progress=P.snapshot(root,now_ns=14*10**9)
        assert progress["eval_receipts_read"]=="none" and not progress["evaluation"]
        b5=progress["training"]["B5"]
        assert b5["sealed"]==4 and b5["effective_sim_s"]==2.4 and b5["wall_s"]==8.
        assert progress["training"]["M2"]["eta_basis"]=="unmeasured"
    return dict(closed_union_s=train["closed_union_s"],provisional_union_s=train["observed_union_s"],
                failed=train["failed_commands"],unknown=train["unknown_end_commands"])


def model_index_checks(root, out, cfg):
    import onnx
    from onnx import numpy_helper
    import numpy as np
    with (out/"model-artifacts.csv").open() as fp:
        index=list(csv.DictReader(fp))
    selected=[r for r in index if r["selection_role"]=="selected"]
    learned=[r for r in index if r["kind"]=="onnx"]
    assert len(selected)==5+8*len(cfg["training"]["seeds"])
    assert len(learned)==17*len(cfg["training"]["seeds"])
    assert len([r for r in learned if r["selection_role"]=="training_publication_only"])==6*len(cfg["training"]["seeds"])
    assert all(r["recorded_masks"]==r["replay_masks"]==r["replay_identical_actions"]=="127"
               and r["recorded_illegal_nonzero"]==r["replay_illegal_nonzero"]=="0" for r in learned)
    for r in selected:
        for k in ("candidate_manifest","frozen_manifest","source_model","source_onnx","deployed_entry"):
            if r[k]:assert not Path(r[k]).is_absolute() and R.digest_file(root/r[k])==r[k+"_sha256"]
    assert {r["candidate"] for r in selected if r["method"]=="M2"}=={"earlier","final"}
    assert all(r["fixed_action"] in ("0","5") and not r["source_onnx"] for r in selected if r["kind"]=="fixed")
    assert all(r["source_weights_sha256"] and not r["source_onnx"] for r in selected if r["kind"]=="planning")
    links=(out/"模型与权重.md").read_text()
    assert "[ZIP](<../learning/" in links and "[部署文件](<../bundles/" in links
    assert (out/"model-artifacts.csv").is_file()
    seed=cfg["training"]["seeds"][0]
    base=root/"learning/b5/primary"/str(seed)
    record=base/"training.json";meta=R.read(record)
    art=meta["artifacts"]["bc"]
    before=record.read_bytes()
    for field,bad in (("rows",126),("identical_actions",126),("illegal_nonzero_probabilities",1)):
        broken=R.read(record);broken["artifacts"]["bc"]["onnx_parity"][field]=bad;save(record,broken)
        try:R.training_assets(root,[seed])
        except ValueError:pass
        else:raise AssertionError("accepted illegal 127-mask export receipt")
        record.write_bytes(before)
    broken=R.read(record);broken["artifacts"]["bc"]["zip_sha256"]="bad";save(record,broken)
    try:R.training_assets(root,[seed])
    except ValueError:pass
    else:raise AssertionError("accepted mismatched source ZIP hash")
    record.write_bytes(before)
    graph=onnx.load(base/art["onnx"])
    weight=next(w for w in graph.graph.initializer if len(w.dims)==2)
    weight.CopyFrom(numpy_helper.from_array(np.zeros_like(numpy_helper.to_array(weight)),name=weight.name))
    changed=root/"cpu-fixture-actors/different.onnx";onnx.save(graph,changed)
    try:R.replay_actor(base/art["zip"],changed,seed,art["actor_sha256"],art["onnx_parity"])
    except AssertionError:pass
    else:raise AssertionError("accepted ONNX probabilities from different weights")
    return dict(artifacts=len(index),selected=len(selected),published_actors=len(learned),mask_cases_per_actor=127,
                synthetic_changed_weights_rejected=True,partial_receipts_rejected=True,zip_hash_mismatch_rejected=True)


def checks():
    with TemporaryDirectory(prefix="wing-report-fixture-") as tmp:
        root=Path(tmp);cfg,rows=inputs(root)
        wall=wall_checks(root,cfg)
        reg=root/"registration.json"
        save(reg,{**json.loads(reg.read_bytes()),"prior_training_receipt_sha256":R.digest_file(R.PREVIOUS_RUN)})
        teacher=root/"planning-models/b4/model.json"
        source=R.digest_file(teacher)
        for i in (1,2):
            proof_dir=root/"preflight"/f"teacher-r2-{i:02}"
            cases=[]
            for c in range(3):
                ep=proof_dir/f"case-{c}.json";save(ep,{"fixture":True})
                cases.append(dict(physical_trace=ep.name,physical_trace_sha256=R.digest_file(ep),seed=100+c,
                                  layout="parallel" if c%2 else "diagonal",sim_s=3.+c,decisions=4,outcome="h16_fault"))
            save(proof_dir/"summary.json",dict(cases=cases,model_sha256=source if i==2 else "fixture-prior"))
        save(root/"preflight/planning-near-deadline-limit.json",{"synthetic":True})
        save(root/"teacher-release.json",dict(qa_path=str(proof_dir.relative_to(root)),qa_sha256=R.digest_file(proof_dir/"summary.json"),
                                               teacher_sha256=source))
        from .tournament_eval import bundle
        from .tournament import verify_execution
        verify_execution(root,freeze=True)
        with patch.object(bundle,"PROTOCOL",root/"protocol.json"),patch.object(R,"PROTOCOL",root/"protocol.json"),patch.object(R,"RELEASE",root/"release.json"),patch.object(R,"verify_freeze",return_value=None):
            dest=R.write_report(root)
            models=model_index_checks(root,dest.parent,cfg)
            text=dest.read_text();extra=(dest.parent/"分层终局与机械安全.md").read_text()
            assert all(x in text for x in ("P5 保护中止","区间含零","−","原生取证","预算","教师开发共 6 个","2.7–3.4 s","实际墙钟","environment.lock","sim-prefix-lock.tsv","execution-lock.json","model-artifacts.csv"))
            assert len(list(csv.DictReader((dest.parent/"teacher-development.csv").read_text().splitlines())))==6
            assert all(x in extra for x in ("左前","右前","左后","右后","无可比拍","无样本（0/40）","支承","下发峰值 °"))
            with (dest.parent/"paired-intervals.csv").open() as f:
                intervals=list(csv.DictReader(f))
            assert any(r["scope"]=="route_-40_diagonal" and r["metric"]=="tracking_excess_rl_s" for r in intervals)
            assert any(r["method_or_contrast"]=="M1 minus B4" and r["metric"]=="h16_fault" for r in intervals)
            with (dest.parent/"physical-evidence.csv").open() as f:
                index=list(csv.DictReader(f))
            assert all(r["steering_trace"] and r["steering_trace_sha256"] for r in index if r["method"]=="B2")
            assert (dest.parent/"paired-results.png").stat().st_size>5000
            assert set(R.read(dest.parent/"report-inputs.json"))>={"heldout/ledger.jsonl","report/paired-results.png"}
            stats=R.read(root/"heldout/statistics.json")
            broken=rows+rows[:1]
            try:R.verify_inputs(root,cfg,stats,broken)
            except ValueError:pass
            else:raise AssertionError("duplicate fixture scenario accepted")
            badroot=root/"deployment/verified.json";save(badroot,dict(path="deployment/probe/boundary.json",sha256="tampered"))
            try:R.verify_inputs(root,cfg,stats,rows)
            except ValueError:pass
            else:raise AssertionError("tampered isolation accepted")
        limited=R.show(dict(point=1.25,ci95=[.5,2.],defined_resamples=16),reps=40)
        assert "16/40" in limited
        for cell in (dict(point=None,ci95=[0,1],defined_resamples=0),dict(point=1.,ci95=[2,1],defined_resamples=40)):
            try:R.show(cell,reps=40)
            except ValueError:pass
            else:raise AssertionError("invalid interval accepted")
    return dict(wall_union_fixture=wall,model_index=models,scope="CPU-only temporary models, bookkeeping and charts. No production weights, physical held-out files or simulator opened.",
                configurations=len(METHODS),fixture_scenario_rows=len(rows),paired_comparisons=len(COMPARISONS),
                table_interval_rows=len(intervals),fixture_resamples=40,validated=["all four layout-route cells","13 methods",
                "four separate wheel exposure fields","B2 raw/reference/actual trace SHA","missing CI and conditional finite draw count",
                "rendered PNG","per-episode evidence","duplicate scenario rejected","tampered deployment rejected","invalid interval rejected"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path);args=parser.parse_args()
    result=checks()
    if args.out:save(args.out,result)
    print(json.dumps(result,ensure_ascii=False))
