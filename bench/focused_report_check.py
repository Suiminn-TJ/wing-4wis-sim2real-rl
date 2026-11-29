"""Exercise the report only in a synthetic temporary run. Never access a real holdout."""
import argparse
import csv
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import unquote

from PIL import Image

from bench.focused_report import build, digest, read, m2_terminal_diagnosis, p1_qualification, repair_comparison
from gate_b.evaluation import append_attempt
from gate_b.learning import focus_eval as ev
from gate_b.learning.focus_eval_check import prepare, make_row
from gate_b.learning.episode_store import atomic_json
from gate_b.tournament_eval.bundle import verify


def model_receipts(root,plan):
    for method,seed in plan["bundles"]:
        if method not in ("M2","M2-no-steer","B5"):continue
        family="b5" if method=="B5" else "m2";variant="no-steering" if method=="M2-no-steer" else "primary"
        base=root/"learning"/family/variant/str(seed)
        base.mkdir(parents=True)
        asset="m2" if family=="m2" else "dagger"
        actor=base/(asset+".onnx")
        actor.write_bytes((root/"bundles"/method/str(seed)/"actor.onnx").read_bytes())
        zipfile=base/(asset+".zip");zipfile.write_bytes(b"synthetic checkpoint fixture")
        proof=dict(rows=127,identical_actions=127,max_abs_probability_error=1e-7,illegal_nonzero_probabilities=0,inputs=["public","masks"])
        a=dict(zip=zipfile.name,zip_sha256=digest(zipfile),onnx=actor.name,onnx_sha256=digest(actor),onnx_parity=proof)
        atomic_json(base/"training.json",dict(method=family,variant=variant,seed=seed,artifacts={asset:a}))


def check_links(report):
    content=report.read_text()
    links=re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',content)
    assert links
    for url in links:
        assert (report.parent/unquote(url)).is_file(),url
    return len(links)


def p1_pulse_fixture(temp):
    import gzip
    from gate_b.reward import potential, route_terms, transition_reward
    from gate_scene.geometry import TAG_YAW, route

    area=Path(temp)/"p1-pulse";area.mkdir()
    p=route(-30)
    for dx,bonus,wanted in ((.026,True,"passed"),(.032,False,"failed")):
        raw=area/"contacts.csv.gz"
        xy=(p[0][0]+dx,p[0][1])
        with gzip.open(raw,"wt") as f:
            writer=csv.writer(f);writer.writerow(["sim_ns","x","y","yaw"])
            for i in range(901):writer.writerow([i*1_000_000,*xy,TAG_YAW])
        before,after=[potential(*route_terms(xy,TAG_YAW,p,leg,TAG_YAW,TAG_YAW)) for leg in (0,1)]
        score,_=transition_reward(.6,before,after,.20,bonus,None)
        q=dict(op="request",sim_t=.3,public=[0.]*100)
        t=dict(op="transition",sim_t=.9,reward=score,phase=1,tau=.6)
        journal=area/"decisions.jsonl";journal.write_text(json.dumps(q)+"\n"+json.dumps(t)+"\n")
        row=dict(route_angle=-30,failure_trace=journal.name,failure_trace_sha256=digest(journal))
        result=p1_qualification(area,row,{"start_exclusive_ns":0},raw)
        assert result["p1_true_verdict"]==wanted and result["p1_awarded_bonus"]==int(bonus)*15
        assert result["p1_native_samples"]==501 and abs(result["p1_max_distance_mm"]-dx*1000)<1e-6


def terminal_diagnostic_fixture(temp):
    root=Path(temp)/"m2-diagnosis"
    directory=root/"paired-evaluation"/"case"
    directory.mkdir(parents=True)
    out=root/"out";out.mkdir()
    actor=[0.]*100
    actor[19]=actor[27]=1.
    actor[34]=actor[36]=.011/8
    masks=[True]*7
    requests=[]
    for i in range(31):
        action=5 if i==0 else 6
        requests.extend((dict(op="request",sim_t=i,requested=action,executing=action,public=actor,masks=masks),
                         dict(op="transition",sim_t=i+1,requested=action,executing=action,
                              reason="timeout" if i==30 else "",waypoint=[.011,0.])))
    journal=directory/"decisions.jsonl"
    journal.write_text("".join(json.dumps(e)+"\n" for e in requests))
    atomic_json(directory/"terminal.json",dict(reason="timeout",physics={"p5_exit_in_progress":False}))
    atomic_json(directory/"native.json",dict(end_inclusive_ns=31_000_000_000))
    atomic_json(directory/"episode.json",{})
    row=dict(method="M2",train_seed=7321,route_angle=-30,seed=901,layout="diagonal",reason="timeout",
             trace="case/episode.json",failure_trace="case/decisions.jsonl",failure_trace_sha256=digest(journal),
             native_proof="case/native.json",true_p5_mm=9.2,p5_exit_result="not_started")
    text="\n".join(m2_terminal_diagnosis(root,out,[row]))
    rec=next(csv.DictReader((out/"m2-terminal-decisions.csv").open()))
    assert rec["window_decisions"]==rec["executed_A6"]==rec["A5_available"]==rec["settled_under23_A6_available"]=="30"
    assert rec["executed_A5"]=="0" and float(rec["public_p5_mm"])==11. and rec["exit_started"]=="False"
    assert "11.00 / 9.20" in text and "最高概率" in text

def test():
    with TemporaryDirectory(prefix="focus-report-synthetic-") as temp:
        p1_pulse_fixture(temp)
        terminal_diagnostic_fixture(temp)
        root=Path(temp)/"run"
        root.mkdir()
        plan,registration=prepare(root)
        registration.update(methods=list(dict.fromkeys(m for m,_ in plan["bundles"])),training_route=-30,transfer_only=-40,
                            maximum_slots=3,wall_limit_s=8*3600,second_seed_margin=1.2)
        atomic_json(root/"focus-protocol.json",registration)
        atomic_json(root/"status.json",dict(phase="CPU-fixture-only"))
        # Before freeze, even an unreadable held-out file must not be traversed.
        (root/"evaluation-coverage.json").write_text("poison")
        cold=build(root,Path(temp)/"cold")
        assert "尚无留出评分" in cold.read_text()
        (root/"evaluation-coverage.json").unlink()
        atomic_json(root/"teacher-release.json", dict(development_root=str(root/"dev"), model=str(root/"model.json"),
                                                   calibration=str(root/"calibration")))
        atomic_json(root/"evaluation-freeze.json",plan)
        area=root/"paired-evaluation";area.mkdir()
        jobs=ev.cases(plan)
        for a,b in ((0,100),(50,150)):
            name=root/"commands"/f"test-{a}"
            atomic_json(name.with_suffix(".started.json"),dict(label="test-only",started_utc_ns=a*10**9))
            atomic_json(name.with_suffix(".ended.json"),dict(ended_utc_ns=b*10**9,completed=True))
        atomic_json(root/"second-seed-decision.json",dict(admit=False,first_wall_s=1200.,eval_reserve_s=600.,remaining_s_at_decision=660.))
        (root/"environment.lock").write_text("synthetic CPU fixture\n")
        model_receipts(root,plan)
        training=Path(temp)/"train.csv";training.write_text("method,variant,train_seed,episode,elapsed_s,true_p5_mm\nb5,primary,7321,0,1.0,5.0\n")
        with patch.object(ev,"config",return_value=registration),patch.object(ev,"verify",side_effect=lambda p,m,s:verify(p,m,s,allow_probe=True)):
            for c in jobs[:-1]:append_attempt(area/"ledger.jsonl",make_row(area,plan,c))
            ev.report(root,plan)
            piece=build(root,Path(temp)/"partial",training)
            assert "71/72" in piece.read_text() and "部分覆盖" in piece.read_text()
            assert sum(1 for _ in csv.DictReader((piece.parent/"intervals.csv").open()))==0
            assert list(csv.DictReader((piece.parent/"per-scenario.csv").open()))[-1]["status"]=="missing"
            assert "2.5 分钟" in piece.read_text()
            plinks=check_links(piece)
            early=make_row(area,plan,jobs[-1])
            early["reason"]="early_finish"
            early["success"]=False
            early["p5_exit_result"]="centered_and_released"
            base=(area/early["trace"]).parent
            atomic_json(area/early["trace"],early)
            atomic_json(base/"engine-0-fixture"/"terminal-7.json",dict(generation=early["generation"],outcome="early_finish",
                        seed=early["seed"],terminal_s=early["elapsed_s"],score=dict(p1_reached=False)))
            append_attempt(area/"ledger.jsonl",early)
            ev.report(root,plan)
        final=build(root,Path(temp)/"full",training)
        text=final.read_text()
        assert "72/72" in text and "10,000" in text and "完整" in text and "3 个冻结 ONNX" in text
        ci=list(csv.DictReader((final.parent/"intervals.csv").open()))
        assert any(r["type"]=="paired_differences" and r["metric"]=="true_p5_mm" and r["layout"]=="diagonal" for r in ci)
        assert any(r["method"]=="B1" and r["metric"]=="success" and r["point"]=="0.25" and r["estimator"]=="proportion" for r in ci)
        assert all(k in {r["metric"] for r in ci} for k in ("max_raw_request_jump_deg","max_reference_jump_deg","max_actual_jump_deg","tracking_excess_rr_s"))
        records=list(csv.DictReader((final.parent/"episode-evidence.csv").open()))
        failures=list(csv.DictReader((final.parent/"failures.csv").open()))
        assert len(records)==72 and len(failures)>0 and all(r["true_p5_mm"] for r in failures)
        assert all((final.parent/r["steering_trace"]).is_file() for r in records if r["method"]=="B2")
        models=list(csv.DictReader((final.parent/"models.csv").open()))
        assert sum(r["format"]=="onnx" and r["rows"]=="127" for r in models)==3
        sizes={}
        for kind in ("completion","terminal-p5"):
            with Image.open(final.parent/(kind+".png")) as pic:
                sizes[kind]=pic.size
                assert pic.size[0]>1500 and pic.size[1]>650 and pic.convert("L").getextrema()[0]<60
        assert "仅成功耗时" in text and "换模 IQM" in text and "最多" in text and "P1 独立判定未定" in text and "P1 真值未通过" not in text
        assert "test -s build/gate-scene/gate-minus40.world" in text and "gate_scene.world --angle -40" in text
        assert "第二种子决策" in text
        mirrors=("focus-protocol.json","status.json","environment.lock","evaluation-freeze.json","focused-statistics.json","paired-evaluation/ledger.jsonl")
        for n in mirrors:assert digest(final.parent/"receipts"/n)==digest(root/n)
        for source in (root/"bundles").rglob("*"):
            if source.is_file():assert digest(final.parent/source.relative_to(root))==digest(source)
        index={r["path"] for r in csv.DictReader((final.parent/"evidence-sha256.csv").open())}
        assert "bundles/B2/static/manifest.json" in index and "receipts/environment.lock" in index and "receipts/paired-evaluation/ledger.jsonl" in index
        assert len(list((final.parent/"receipts/early-finish").rglob("terminal-7.json")))==1
        assert read(final.parent/"summary.json")["command_union_wall_s"]==150
        nlinks=check_links(final)
        result=dict(synthetic_only=True,held_out_read=False,gazebo_started=False,
            before_freeze="poison guarded",partial_coverage="71/72",complete_coverage="72/72",
            valid_relative_links=dict(partial=plinks,complete=nlinks),metrics_rows=len(ci),indexed_episode_endpoints=len(records),
            failure_trajectory_rows=len(failures),onnx_127mask_records=3,union_wall_s=150,images_pixels=sizes,local_bundles=True,local_receipts=True,early_finish_missing_p1_transition_is_undetermined=True)
        # Prior and current evidence here are wholly synthetic; create a known changed paired cell.
        baseline=Path(temp)/"registered-prior.csv"
        with (final.parent/"per-scenario.csv").open() as f:
            present=list(csv.DictReader(f))
        previous=[r.copy() for r in present]
        b1=next(r for r in previous if r["method"]=="B1" and r["reason"]=="success")
        b1["reason"]="timeout"; b1["capped_elapsed_s"]="135"
        with baseline.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=previous[0]);writer.writeheader();writer.writerows(previous)
        atomic_json(root/"focus-protocol.json",{**registration,"repair_revision":"fixture"})
        proof=root/"repair-checks"/"sampling.json";atomic_json(proof,{"synthetic":True})
        gate=root/"offline-gate.json";atomic_json(gate,{"checks":{"evidence/sampling.json":digest(proof)}})
        teacher=root/"teacher-release.json";atomic_json(teacher,{**read(teacher),"offline_gate_sha256":digest(gate)})
        with patch("bench.focused_report.PRIOR_CSV",baseline), patch("bench.focused_report.PRIOR_CSV_SHA",digest(baseline)):
            revised=build(root,Path(temp)/"retest",training)
            assert "已用于诊断" in revised.read_text() and "独立盲测" in revised.read_text()
            assert digest(revised.parent/"receipts/repair-checks/sampling.json")==digest(proof)
            assert digest(revised.parent/"receipts/offline-gate.json")==digest(gate)
            report_rows=list(csv.DictReader((revised.parent/"retest-by-route.csv").open()))
            outcome=next(r for r in report_rows if r["method"]=="B1" and r["metric"]=="success" and r["route_angle"]==b1["route_angle"])
            assert abs(float(outcome["new_minus_old"])-.25)<1e-9
            assert check_links(revised)>nlinks
            # A second initialization must not be paired with a first-seed historical result.
            other=[{**r,"train_seed":"9413"} for r in present if r["train_seed"]=="7321"]
            alt=Path(temp)/"paired-two-seeds";alt.mkdir()
            other_plan={**plan,"bundles":plan["bundles"]+[[m,9413] for m,s in plan["bundles"] if s==7321]}
            repair_comparison(alt,present+other,other_plan,True)
            assert (alt/"retest-pairs.csv").read_bytes()==(revised.parent/"retest-pairs.csv").read_bytes()
            assert (alt/"retest-by-route.csv").read_bytes()==(revised.parent/"retest-by-route.csv").read_bytes()
        result["paired_retest_includes_static_and_common_initialization_only"]=True
        result["m2_terminal_action_and_dead_zone_diagnosis"]=True
        result["p1_one_time_reward_reconstruction"]=True
        # The report must reject a modified source; changing only the fixture is intentional.
        b2=next(r for r in records if r["method"]=="B2")
        steering=(final.parent/b2["steering_trace"]).resolve()
        steering.write_bytes(steering.read_bytes()+b"tamper")
        try:build(root,Path(temp)/"tampered",training)
        except ValueError as e:assert "SHA256" in str(e)
        else:raise AssertionError("changed B2 native steering trace was accepted")
        result["tampered_b2_trace_rejected"]=True
        return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path)
    args=p.parse_args();res=test()
    if args.out:atomic_json(args.out,res)
    print(json.dumps(res))
