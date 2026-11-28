"""Temporary CPU-only signed-shape reporting fixture. No real held-out directory or simulator is opened."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import tournament_report as R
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
                rows=[dict(assignment={"id":e},source="gazebo",steps=3,sim_s=.6,teacher_steps=1) for e in range(2)]
                file.write_text("".join(json.dumps(r)+"\n" for r in rows))
                save(base/"training.json",dict(seed=train,method=method,variant=v,source="gazebo",angle=-30,ledger_sha256=R.digest_file(file)));n+=2
        save(root/"m1-models"/str(train)/"fit.json",dict(kind="m1",train_seed=train,episodes=[dict(episode=0,steps=3,sim_s=.5,expert_calls=2)]));n+=1
    return n


def inputs(root):
    cfg=dict(training=dict(routes=[-30,-40],seeds=[19,43],held_out=[dict(seed=s,layout=l) for s,l in
             ((11,"parallel"),(12,"diagonal"),(13,"parallel"),(14,"diagonal"))],paired_resamples=40,
             bootstrap_seed=921,demonstrations=1,dagger_rounds=1,dagger_episodes_per_round=1,m2_episodes=2,m1_episodes=1),
             smdp={"full_deadline_s":135.})
    cfg["training_episode_budget"]=budget_fixture(root,cfg)
    allcases=sorted(expected(cfg),key=str);cfg["official_test_episodes"]=len(allcases)
    save(root/"protocol.json",cfg);save(root/"release.json",dict(sdk_release="fixture-only",business_rtf=1.79))
    save(root/"registration.json",dict(baseline="CPU fixture",selection_scenarios=[{}]*6))
    save(root/"planning-models/fit.json",dict(episodes=[{},{}]))
    bundles={f"{m}/{seed or 'static'}":f"test-{m}-{seed}" for m,s,a,l,c in allcases for seed in [s]}
    frozen=[]
    for m,train in sorted({r[:2] for r in allcases},key=str):
        frozen.append(dict(method=m,train_seed=train,sha256=bundles[f"{m}/{train or 'static'}"]))
    save(root/"model-freeze.json",dict(bundles=frozen))
    save(root/"selection-results.json",[dict(scores={"final":{}}) for _ in frozen])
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


def checks():
    with TemporaryDirectory(prefix="wing-report-fixture-") as tmp:
        root=Path(tmp);cfg,rows=inputs(root)
        with patch.object(R,"PROTOCOL",root/"protocol.json"),patch.object(R,"RELEASE",root/"release.json"),patch.object(R,"verify_freeze",return_value=None):
            dest=R.write_report(root)
            text=dest.read_text();extra=(dest.parent/"分层终局与机械安全.md").read_text()
            assert all(x in text for x in ("P5 保护中止","区间含零","−","原生取证","预算"))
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
    return dict(scope="CPU-only temporary bookkeeping and chart fixture. No real held-out file, fitted actor or simulator opened.",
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
