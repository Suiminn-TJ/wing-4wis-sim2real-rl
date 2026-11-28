"""Produce the final Chinese report only from a complete, frozen physical tournament."""
import csv
from collections import Counter
import math
import os
import json
from pathlib import Path

from .evaluation import COMPARISONS, METHODS, STATIC, WHEELS, coverage, identity
from .tournament import B5_VARIANTS, M2_VARIANTS, PREVIOUS_RUN, PROJECT, PROTOCOL, RELEASE, digest_file, verify_execution
from .tournament_selection import candidates, verify_freeze
from .tournament_progress import evaluation_progress,wall_clock


def read(path):
    return json.loads(path.read_bytes())


def budget(root):
    cfg=read(PROTOCOL)
    groups=[]
    for seed in cfg["training"]["seeds"]:
        t=cfg["training"]
        n5=t["demonstrations"]+t["dagger_rounds"]*t["dagger_episodes_per_round"]
        for method,variants,expected in [("b5",B5_VARIANTS,n5),("m2",M2_VARIANTS,t["m2_episodes"])]:
            for variant in variants:
                base=root/"learning"/method/variant/str(seed)
                meta=read(base/"training.json")
                ledger=base/"episodes.jsonl"
                rows=[json.loads(line) for line in ledger.read_text().splitlines()]
                if (len(rows)!=expected or meta["method"]!=method or meta["source"]!="gazebo" or meta["angle"]!=-30 or meta["seed"]!=seed
                        or meta["variant"]!=variant or digest_file(ledger)!=meta["ledger_sha256"]):
                    raise ValueError(f"incomplete training budget at {base}")
                ids={r["assignment"]["id"] for r in rows}
                if ids!=set(range(expected)) or any(r["source"]!="gazebo" for r in rows):
                    raise ValueError("invalid physical episode registration")
                steps=sum(r["steps"] for r in rows)
                teacher=sum(r["teacher_steps"] for r in rows)
                if not 0<=teacher<=steps:raise ValueError(f"invalid expert step count in {ledger}")
                groups.append(dict(method=method,variant=variant,seed=seed,episodes=len(rows),steps=steps,
                                 sim_s=sum(r["sim_s"] for r in rows),
                                 expert_calls=steps if method=="b5" else teacher,expert_actions=teacher,
                                 ledger=str(ledger.relative_to(root)),sha256=digest_file(ledger)))
        fit=read(root/"m1-models"/str(seed)/"fit.json")
        rows=fit["episodes"]
        expected=t["m1_episodes"]
        if fit["kind"]!="m1" or fit["train_seed"]!=seed or len(rows)!=expected or {r["episode"] for r in rows}!=set(range(expected)):
            raise ValueError("incomplete M1 episode assignment")
        groups.append(dict(method="m1",variant="shared",seed=seed,episodes=len(rows),steps=sum(r["steps"] for r in rows),
                           sim_s=sum(r["sim_s"] for r in rows),expert_calls=sum(r["expert_calls"] for r in rows),
                           expert_actions=sum(r["expert_calls"] for r in rows),
                           ledger=f"m1-models/{seed}/fit.json",sha256=digest_file(root/f"m1-models/{seed}/fit.json")))
    if sum(r["episodes"] for r in groups)!=cfg["training_episode_budget"]:
        raise ValueError("wrong aggregate physical training budget")
    return groups


def show(estimate,scale=1.,digits=2,*,reps):
    point,ci,n=estimate["point"],estimate["ci95"],estimate["defined_resamples"]
    if type(n) is not int or not 0<=n<=reps:
        raise ValueError("invalid count of defined resamples")
    if point is None:
        if ci is not None or n:raise ValueError("undefined estimate has a confidence interval")
        return f"无样本（0/{reps}）"
    if not math.isfinite(point):raise ValueError("invalid point estimate")
    prefix=f"{scale*point:.{digits}f}"
    if not n:
        if ci is not None:raise ValueError("interval without finite resamples")
        return f"{prefix}（区间无样本）"
    if (not isinstance(ci,list) or len(ci)!=2 or not all(math.isfinite(v) for v in ci) or ci[0]>ci[1]):
        raise ValueError("invalid percentile interval")
    note="" if n==reps else f"（{n}/{reps}）"
    return f"{prefix} [{scale*ci[0]:.{digits}f}, {scale*ci[1]:.{digits}f}]{note}"


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]+["---:"]*(len(headers)-1))+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def csv_file(path,headers,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(rows)


def chart(output, strata):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axs=plt.subplots(1,2,figsize=(12,7),sharey=True,layout="constrained")
    for ax,metric,label,unit in zip(axs,("success","capped_elapsed_s"),("Completion","All-attempt cycle time"),("%","s")):
        for offset,angle,color in ((-.12,-30,"#0c7490"),(.12,-40,"#ab5528")):
            data=[strata[f"route_{angle}"][m][metric] for m in METHODS]
            v=np.array([d["point"] for d in data])
            limits=np.array([d["ci95"] for d in data]);scale=100 if unit=="%" else 1
            y=np.arange(len(METHODS))+offset
            ax.hlines(y,limits[:,0]*scale,limits[:,1]*scale,color=color,lw=1.7)
            ax.plot(v*scale,y,"o",color=color,ms=4,label=f"{angle} degrees")
        ax.set(xlabel=f"{label} ({unit})",yticks=np.arange(len(METHODS)),yticklabels=METHODS)
        ax.grid(axis="x",alpha=.25)
        ax.legend()
    axs[0].invert_yaxis()
    fig.savefig(output,dpi=180)
    plt.close(fig)



MOTION=("successful_elapsed_s","capped_elapsed_s","four_wheel_contact_fraction","min_clearance_m")
OUTCOME=("success","timeout","collision","off_wing","h16_fault","early_finish","p5_protected_abort")
STEER=("tracking_excess_s",*(f"tracking_excess_{w}_s" for w in WHEELS))
JUMPS=("max_raw_request_jump_deg","max_reference_jump_deg","max_actual_jump_deg","raw_pair_fraction")
INTERVENTION=("mode_changes","extra_stops","shield_interventions","public_guard_holds","public_caution_ticks")
OUTCOME_LABELS=("完赛","超时","碰撞","落翼","H16 故障","提前完成","P5 保护中止")


def relative_file(base,name):
    p=(base/name).resolve(strict=True)
    p.relative_to(base.resolve())
    if not p.is_file():raise ValueError(f"missing file {name}")
    return p


def replay_actor(checkpoint, graph_path, seed, actor_sha, receipt):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from .learning.policy import DeployActor
    from .learning.smdp_ppo import TimedMaskablePPO
    from .learning.training_job import state_sha

    torch.set_num_threads(1)
    model = TimedMaskablePPO.load(str(checkpoint), device="cpu")
    if state_sha(model.policy.actor) != actor_sha:
        raise ValueError(f"training actor tensor digest differs in {checkpoint}")
    graph = onnx.load(graph_path)
    onnx.checker.check_model(graph)
    weights = [i.name for i in graph.graph.initializer]
    if (not weights or weights != receipt["graph_initializers"]
            or any("critic" in i.lower() or "anchor" in i.lower() for i in weights)):
        raise ValueError(f"unexpected deployment graph weights in {graph_path}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(graph_path), sess_options=options, providers=["CPUExecutionProvider"])
    if ([i.name for i in session.get_inputs()] != ["public", "masks"]
            or [o.name for o in session.get_outputs()] != ["probabilities", "action"]):
        raise ValueError(f"public deployment ABI differs in {graph_path}")
    public = np.random.default_rng(seed).uniform(-1, 1, (127, 100)).astype("float32")
    masks = (np.arange(1, 128)[:, None] & (1 << np.arange(7))) != 0
    with torch.no_grad():
        ref, expected = DeployActor(model.policy.actor.cpu().eval())(torch.from_numpy(public),torch.from_numpy(masks))
    probs, action = session.run(None, {"public":public, "masks":masks})
    if probs.shape != (127, 7) or action.shape != (127,) or not np.isfinite(probs).all() or not np.isfinite(ref.numpy()).all():
        raise ValueError(f"invalid output shape or probabilities in {graph_path}")
    np.testing.assert_allclose(probs, ref.numpy(), atol=1e-6, rtol=3e-6)
    np.testing.assert_array_equal(action, expected.numpy())
    if np.count_nonzero(probs[~masks]) or not masks[np.arange(127), action].all():
        raise ValueError(f"graph produced an illegal action or probability in {graph_path}")
    return dict(replay_masks=len(masks), replay_identical_actions=int(np.sum(action == expected.numpy())),
                replay_illegal_nonzero=int(np.count_nonzero(probs[~masks])),
                replay_max_abs_probability_error=float(np.max(np.abs(probs - ref.numpy()))))


def training_assets(root, seeds):
    rows = {}
    # Some stage aliases can refer to the same bytes. Reuse a replay only with identical inputs and receipt.
    replayed = {}
    for seed in seeds:
        for group, variants in (("b5", B5_VARIANTS), ("m2", M2_VARIANTS)):
            names = ("bc","dagger-round-3","dagger") if group == "b5" else ("m2-750","m2")
            for variant in variants:
                base = root/"learning"/group/variant/str(seed)
                record = base/"training.json"
                meta = read(record)
                if ((meta["method"],meta["variant"],meta["seed"],meta["source"],meta["angle"]) != (group,variant,seed,"gazebo",-30)
                        or set(meta["artifacts"]) != set(names)
                        or digest_file(base/"episodes.jsonl") != meta["ledger_sha256"]
                        or digest_file(base/"registration.json") != meta["registration_sha256"]):
                    raise ValueError(f"unexpected training publication at {base}")
                for name in names:
                    art = meta["artifacts"][name]
                    if art["zip"] != name+".zip" or art["onnx"] != name+".onnx":
                        raise ValueError(f"unexpected publication filename at {base}/{name}")
                    checkpoint = relative_file(base, art["zip"])
                    graph = relative_file(base, art["onnx"])
                    proof = art["onnx_parity"]
                    if digest_file(checkpoint) != art["zip_sha256"] or digest_file(graph) != art["onnx_sha256"]:
                        raise ValueError(f"publication hash differs at {graph}")
                    if (proof["inputs"] != ["public","masks"] or proof["rows"] != 127 or proof["identical_actions"] != 127
                            or proof["illegal_nonzero_probabilities"] != 0 or not 0 <= proof["max_abs_probability_error"] <= 4e-6):
                        raise ValueError(f"incomplete export parity receipt at {graph}")
                    key=(art["zip_sha256"], art["onnx_sha256"], art["actor_sha256"], seed, json.dumps(proof,sort_keys=True))
                    if key not in replayed:
                        replayed[key] = replay_actor(checkpoint, graph, seed, art["actor_sha256"], proof)
                    rows[graph] = dict(method=group.upper(), variant=variant, train_seed=seed, checkpoint=name,
                        kind="onnx", selection_role="training_publication_only", episodes=art["episodes"],
                        training_record=record.relative_to(root),training_record_sha256=digest_file(record),
                        source_model=checkpoint.relative_to(root),source_model_sha256=art["zip_sha256"],
                        source_onnx=graph.relative_to(root),source_onnx_sha256=art["onnx_sha256"], actor_state_sha256=art["actor_sha256"],
                        receipt_pointer="/artifacts/"+name+"/onnx_parity", recorded_masks=proof["rows"],
                        recorded_identical_actions=proof["identical_actions"],recorded_illegal_nonzero=proof["illegal_nonzero_probabilities"],
                        recorded_max_abs_probability_error=proof["max_abs_probability_error"], **replayed[key])
    return rows


def attempt_terminal(root, base, name, expected_sha, seed, layout, generation, slot):
    """Old native receipts use absolute out paths. Rebase their engines/ subtree when moving a run."""
    p=Path(name)
    if p.is_absolute():
        suffix=base.relative_to(root).parts+("engines",)
        matches=[i for i in range(len(p.parts)) if p.parts[i:i+len(suffix)]==suffix]
        if len(matches)!=1:raise ValueError(f"native receipt outside training slot: {name}")
        p=Path(*p.parts[matches[0]+len(suffix)-1:])
    target=relative_file(base,p)
    native=read(target)
    digest=digest_file(target)
    if ((expected_sha and expected_sha!=digest) or native["seed"]!=seed or native["options"]["layout"]!=layout
            or native["slot"]!=slot or (generation is not None and native["generation"]!=generation)):
        raise ValueError(f"wrong native terminal for registered training attempt: {target}")
    duration=native["terminal_s"]-native["start_s"]
    if not math.isfinite(duration) or duration<=0:raise ValueError(f"invalid native duration: {target}")
    return dict(native_terminal=str(target.relative_to(root)),native_sha256=digest,
                terminal_outcome=native["outcome"],terminal_sim_s=duration)


def learning_attempts(root, base, method, variant, train_seed):
    ledger=base/"episodes.jsonl"
    for text in ledger.read_text().splitlines():
        final=json.loads(text)
        spec=final["assignment"]
        episode=spec["id"]
        folder=base/"episodes"/f"{episode:05d}"
        file=folder/"episode.json"
        if read(file)!=final or spec["train_seed"]!=train_seed:
            raise ValueError(f"training receipt differs from durable ledger: {file}")
        duration=final["sim_s"]
        selected=final["attempt"]
        dirs=sorted(d for d in folder.glob("attempt-*") if d.is_dir())
        if not dirs or dirs[-1].name!=selected or [d.name for d in dirs]!=[f"attempt-{n:04d}" for n in range(1,len(dirs)+1)]:
            raise ValueError(f"missing or out-of-order attempt directory: {folder}")
        for number,attempt in enumerate(dirs,1):
            error=attempt/"error.json";reset=attempt/"reset.json"
            settled=attempt.name==selected
            r=dict(method=method,variant=variant,train_seed=train_seed,stage=spec["stage"],scene_seed=spec["scene_seed"],
                   layout=spec["layout"],slot=spec["slot"],episode=episode,attempt_id=attempt.name,
                   attempt_number=number,same_assignment_replay=number>1,counts_training_episode=settled,
                   attempt_dir=str(attempt.relative_to(root)),assignment_final_attempt=selected,
                   assignment_final_receipt=str(file.relative_to(root)),assignment_final_receipt_sha256=digest_file(file))
            header=read(reset) if reset.exists() else {}
            if settled and not header:raise ValueError(f"sealed training attempt is missing its reset record: {reset}")
            if header:
                if header["assignment"]!=spec:raise ValueError(f"wrong assignment in {reset}")
                r.update(reset_record=str(reset.relative_to(root)),reset_sha256=digest_file(reset))
            if error.exists():
                event=read(error)
                if event["assignment"]!=spec:raise ValueError(f"replay changed registered training assignment: {error}")
                r.update(error_kind=event["kind"],error_detail=event["detail"],
                         error_record=str(error.relative_to(root)),error_record_sha256=digest_file(error))
            terminal=final["native_terminal"] if settled else header.get("terminal_path")
            if terminal:
                try:
                    native=attempt_terminal(root,base,terminal,final["native_sha256"] if settled else None,
                                            spec["scene_seed"],spec["layout"],header.get("generation"),spec["slot"])
                except FileNotFoundError:
                    if settled:raise
                else:r.update(native)
            if settled:
                r.update(sealed_receipt=r["assignment_final_receipt"],sealed_receipt_sha256=r["assignment_final_receipt_sha256"])
                if r.get("terminal_outcome")!=final["reason"] or abs(r["terminal_sim_s"]-duration)>1e-6:
                    raise ValueError(f"registered training outcome disagrees with native receipt: {file}")
                state="sealed_terminal_with_error" if error.exists() else "sealed_terminal"
            elif r.get("native_terminal"):state="native_terminal_without_training_seal"
            elif error.exists():state="infrastructure_no_terminal"
            else:state="unfinished_no_terminal"
            yield dict(r,state=state)


def planner_attempts(root,train_seed):
    base=root/"m1-data"/str(train_seed)
    file=base/"attempts.jsonl";audit={}
    for line_no,text in enumerate(file.read_text().splitlines(),1):
        e=json.loads(text);audit.setdefault((e["episode"],e["attempt"]),[]).append((line_no,e))
    audit_sha=digest_file(file)
    fit=root/"m1-models"/str(train_seed)/"fit.json"
    episodes={e["episode"]:e for e in read(fit)["episodes"]}
    if {episode for episode,_ in audit}!=set(episodes):
        raise ValueError(f"planner attempt allocation differs from fit at {file}")
    counts=Counter();settled=Counter()
    for (eid,uid),events in audit.items():
        start=events[0][1];fr=episodes[eid]
        if (start["state"]!="started" or start["seed"]!=fr["seed"] or start["layout"]!=fr["layout"]
                or start["train_seed"]!=train_seed or sum(e["state"]=="started" for _,e in events)!=1):
            raise ValueError(f"unmatched planner attempt start: {uid}")
        counts[eid]+=1
        attempt=base/"attempts"/f"{eid:04d}"/uid
        if Path(uid).name!=uid or not attempt.is_dir():raise ValueError(f"missing planner attempt {uid}")
        r=dict(method="M1",variant="shared",train_seed=train_seed,stage="m1",scene_seed=fr["seed"],layout=fr["layout"],
                slot=start["slot"],episode=eid,attempt_id=uid,attempt_number=counts[eid],same_assignment_replay=counts[eid]>1,
                attempt_dir=str(attempt.relative_to(root)),audit_path=str(file.relative_to(root)),audit_sha256=audit_sha,
                audit_lines=",".join(str(n) for n,_ in events))
        errors=[(n,e) for n,e in events if e["state"] in ("infrastructure_error","interrupted")]
        if errors:
            r.update(error_kind="; ".join(e["state"] for _,e in errors),error_detail="; ".join(e["error"] for _,e in errors),
                     error_record=str(file.relative_to(root)),error_record_sha256=audit_sha,error_lines=",".join(str(n) for n,_ in errors))
            if start.get("wall") is not None and errors[-1][1].get("wall") is not None:
                r["start_to_last_error_wall_s"]=errors[-1][1]["wall"]-start["wall"]
        terminals=[e for _,e in events if e["state"] in ("sealed","sealed_terminal_missing_public_transition")]
        reset=attempt/"reset.json"
        if reset.exists():
            header=read(reset)
            if header["seed"]!=fr["seed"] or header["episode"]!=eid:raise ValueError(f"mismatched M1 reset: {reset}")
            r.update(reset_record=str(reset.relative_to(root)),reset_sha256=digest_file(reset))
        terminal=terminals[-1] if terminals else None
        if terminal:
            r.update(attempt_terminal(root,base,terminal["native_trace"],terminal["native_sha256"],fr["seed"],fr["layout"],
                                      terminal.get("generation"),start["slot"]))
        elif reset.exists():
            target=Path(header["engine"])/f'terminal-{int(header["generation"][1])}.json'
            if (base/target).exists():r.update(attempt_terminal(root,base,target,None,fr["seed"],fr["layout"],header["generation"],start["slot"]))
        is_final=bool(r.get("native_sha256") and r["native_sha256"]==fr["native_sha256"])
        if is_final:
            artifact=relative_file(base,f"episodes/{eid:04d}.npz")
            if (digest_file(artifact)!=fr["sha256"] or r["terminal_outcome"]!=fr["reason"]
                    or abs(fr["sim_s"]-r["terminal_sim_s"])>1e-6):
                raise ValueError(f"fitted training trajectory differs from terminal {artifact}")
            settled[eid]+=1
            r.update(sealed_receipt=str(artifact.relative_to(root)),sealed_receipt_sha256=fr["sha256"],collection_wall_s=fr.get("wall_s"))
            state="sealed_terminal_with_error" if errors else "sealed_terminal"
        elif r.get("native_terminal"):state="native_terminal_without_training_seal"
        elif errors:state="interrupted_no_terminal" if errors[-1][1]["state"]=="interrupted" else "infrastructure_no_terminal"
        else:state="unfinished_no_terminal"
        yield dict(r,state=state,counts_training_episode=is_final)
    if settled!=Counter({eid:1 for eid in episodes}):raise ValueError(f"M1 seal identity missing or duplicated: {file}")


def training_attempt_index(root,out,cfg):
    rows=[]
    for seed in cfg["training"]["seeds"]:
        for method,variants in (("B5",B5_VARIANTS),("M2",M2_VARIANTS)):
            for variant in variants:
                rows.extend(learning_attempts(root,root/"learning"/method.lower()/variant/str(seed),method,variant,seed))
        rows.extend(planner_attempts(root,seed))
    if sum(row["counts_training_episode"] for row in rows)!=cfg["training_episode_budget"]:
        raise ValueError("training attempt index does not reconcile to sealed training budget")
    columns=list(dict.fromkeys(k for row in rows for k in row))
    for field in ("terminal_sim_s","collection_wall_s","start_to_last_error_wall_s","error_record_sha256"):
        if field not in columns:columns.append(field)
    csv_file(out/"training-attempts.csv",columns,rows)
    summary=[]
    for m in ("B5","M1","M2"):
        part=[row for row in rows if row["method"]==m]
        states=Counter(row["state"] for row in part)
        summary.append([m,len(part),sum(r["same_assignment_replay"] for r in part),sum(r["counts_training_episode"] for r in part),
                        states["sealed_terminal_with_error"],states["infrastructure_no_terminal"],states["interrupted_no_terminal"]+
                        states["unfinished_no_terminal"],states["native_terminal_without_training_seal"],sum(r.get("terminal_sim_s") is None for r in part)])
    return ["## 训练尝试与同种子重放",
        table(("方法","全部尝试","同分配重放","计入预算的终局","有错误回执且已封存","基础设施错误无终局","中断或未完成无终局","有原生终局但未入训练","终局时长缺测"),summary),
        "每个训练分配按场景种子、初角、训练种子与回合号核对。原生终局和训练回执均已封存时，即使通信也报错，该业务终局仍计一次。无原生终局的尝试保留错误和重放关系，时长留空。M1 留存 attempts.jsonl 的行号及摘要，B5、M2 保留逐次 error.json。各路径相对于运行根目录。[训练尝试、错误及原生终局索引](training-attempts.csv)"]


def model_index(root, out, seeds):
    from .tournament_eval.bundle import locate, verify
    publications = training_assets(root, seeds)
    selections = read(root/"selection-results.json")
    decisions = {(d["method"], d["train_seed"]):d for d in selections}
    frozen = read(root/"model-freeze.json")
    keys = {(m,s) for m in METHODS for s in ([None] if m in STATIC else seeds)}
    if (set(decisions) != keys or len(decisions) != len(selections)
            or len(frozen["bundles"]) != len(keys) or {(r["method"],r["train_seed"]) for r in frozen["bundles"]} != keys
            or frozen["selection_sha256"] != digest_file(root/"selection-results.json")):
        raise ValueError("freeze and selection have different model allocations")
    assigned = set()
    rows = []
    for freeze in frozen["bundles"]:
        method, seed = freeze["method"], freeze["train_seed"]
        decision = decisions[method, seed]
        options = candidates(root, method, seed)
        chosen = decision["selected"]
        if chosen not in options or set(decision["scores"]) != set(options):
            raise ValueError(f"unmatched selection labels for {method}/{seed}")
        frozen_manifest = relative_file(root,freeze["path"])
        if frozen_manifest != locate(root/"bundles", method, seed) or digest_file(frozen_manifest) != freeze["sha256"]:
            raise ValueError(f"deployment manifest changed for {method}/{seed}")
        frozen_spec = verify(frozen_manifest, method, seed)
        for label, source in options.items():
            manifest = locate(root/"candidates"/label, method, seed)
            spec = verify(manifest, method, seed)
            if source is not None and digest_file(source) != spec["files"][spec["entry"]]:
                raise ValueError(f"selection candidate differs from the original {method}/{seed}/{label}")
            if label == chosen and spec != frozen_spec:
                raise ValueError(f"selected candidate differs from the frozen bundle {method}/{seed}/{label}")
            if spec["kind"] == "onnx":
                row = dict(publications[source])
                assigned.add(source)
            else:
                row = dict(kind=spec["kind"], variant="fixed" if source is None else "planning",
                    checkpoint=label, source_model=source.relative_to(root) if source else "", source_model_sha256=digest_file(source) if source else "",
                    fixed_action={"B1":0,"B2":5}.get(method))
                if spec["kind"] == "planning":
                    payload={}
                    for filename, expected in read(source)["files"].items():
                        weight = relative_file(source.parent,filename)
                        if digest_file(weight) != expected:
                            raise ValueError(f"original planner payload differs at {weight}")
                        payload[str(weight.relative_to(root))]=expected
                    row["source_weights_sha256"] = json.dumps(payload,sort_keys=True)
            row.update(method=method, train_seed=seed, candidate=label,
                       selection_role="selected" if label == chosen else "evaluated_not_selected",
                       candidate_manifest=manifest.relative_to(root),candidate_manifest_sha256=digest_file(manifest))
            if label == chosen:
                row.update(frozen_manifest=frozen_manifest.relative_to(root), frozen_manifest_sha256=freeze["sha256"])
                if frozen_spec["entry"]:
                    entry = relative_file(frozen_manifest.parent,frozen_spec["entry"])
                    row.update(deployed_entry=entry.relative_to(root), deployed_entry_sha256=digest_file(entry))
            rows.append(row)
    rows.extend(publications[p] for p in sorted(set(publications)-assigned))
    csv_file(out/"model-artifacts.csv",dict.fromkeys(k for r in rows for k in r),rows)
    def link(row,key,label):
        return f"[{label}](<{os.path.relpath(root/row[key],out)}>)" if row.get(key) else "—"
    headings = ("方法","变体","种子","候选","训练回执","原始模型","发布 ONNX","冻结部署","相同动作 / 掩码","最大概率绝对差")
    selected = [r for r in rows if r["selection_role"] == "selected"]
    display = [[r["method"],r["variant"],r["train_seed"] if r["train_seed"] is not None else "固定",r["candidate"],
        link(r,"training_record","training.json"),link(r,"source_model","ZIP" if r["kind"]=="onnx" else "model.json"),
        link(r,"source_onnx","ONNX"),link(r,"frozen_manifest","manifest.json")+" "+link(r,"deployed_entry","部署文件"),
        f'{r["replay_identical_actions"]}/{r["replay_masks"]}' if r["kind"]=="onnx" else "—",
        f'{r["replay_max_abs_probability_error"]:.3g}' if r["kind"]=="onnx" else "—"] for r in selected]
    (out/"模型与权重.md").write_text("# 模型与权重复核\n\nCSV 路径相对于运行根目录。模型文件以 SHA-256 绑定到选型候选与冻结部署。对于学习方法，CPU 重载原始 ZIP，并用全部 127 种非空掩码与发布 ONNX 逐项比较。概率容差为绝对 1×10⁻⁶、相对 3×10⁻⁶。"
        "表中列出入选模型；全部候选及用于预热的训练发布物见 [模型索引](model-artifacts.csv)。规划器使用 model.json 和其声明的标定表或 NumPy 权重；B1、B2 由冻结控制器执行动作 0、5。\n\n"+
        table(headings,display)+"\n")
    return rows


def verify_inputs(root,cfg,stats,rows):
    held=root/"heldout"
    ledger=[json.loads(line) for line in (held/"ledger.jsonl").read_text().splitlines() if line.strip()]
    physical,counts=coverage(ledger,cfg,artifact_root=held)
    registered={identity(r):r for r in rows}
    if (counts!=stats["coverage"] or not counts["complete"] or len(rows)!=cfg["official_test_episodes"]
            or len(registered)!=len(rows) or physical!=registered or stats["repeat_count"]!=cfg["training"]["paired_resamples"]
            or stats["bootstrap_seed"]!=cfg["training"]["bootstrap_seed"]):
        raise ValueError("physical ledger, scenario index, budget or bootstrap registration disagree")
    with (held/"per-scenario.csv").open(newline="") as f:
        keys=[(r["method"],int(r["train_seed"]) if r["train_seed"] else None,int(r["route_angle"]),r["layout"],int(r["seed"])) for r in csv.DictReader(f)]
    if len(keys)!=len(registered) or set(keys)!=set(registered):raise ValueError("per-scenario CSV does not match ledger")
    frozen={f"{r['method']}/{r['train_seed'] or 'static'}":r["sha256"] for r in read(root/"model-freeze.json")["bundles"]}
    signed=read(root/"deployment/verified.json")
    boundary=relative_file(root,signed["path"])
    isolation=read(boundary)
    if (digest_file(boundary)!=signed["sha256"] or isolation["passed"] is not True or isolation["models_sha256"]!=frozen):
        raise ValueError("per-model deployment evidence does not match frozen policy hashes")
    index=[]
    for row in rows:
        file=relative_file(held,row["trace"])
        if read(file)!={k:v for k,v in row.items() if k!="attempt"}:raise ValueError(f"episode archive disagrees with ledger {file}")
        proof=relative_file(held,row["native_proof"]);native=read(proof)
        data=relative_file(proof.parent,native["source"])
        denominator=native["counted_steps"]
        if (native["epoch"]!=row["generation"] or denominator!=row["physics_steps"] or native["missing_steps"]!=0
                or denominator!=round(row["elapsed_s"]*1000)
                or not math.isclose(native["four_wheel_steps"]/denominator,row["four_wheel_contact_fraction"])
                or row["manifest_sha256"]!=frozen[f"{row['method']}/{row['train_seed'] or 'static'}"]):
            raise ValueError(f"physical scoring window or actor mismatch {file}")
        failed=row["reason"]!="success"
        if failed!=bool(row["failure_trace"]):raise ValueError("outcome and failure trace disagree")
        stream=relative_file(held,row["failure_trace"]) if failed else None
        steer=relative_file(held,row["steering_trace"]) if row.get("steering_trace") else None
        if row["method"]=="B2" and steer is None:raise ValueError("B2 full 20 ms steering trace is missing")
        index.append(dict(method=row["method"],train_seed=row["train_seed"],route_angle=row["route_angle"],
                          layout=row["layout"],seed=row["seed"],reason=row["reason"],
                          summary=str(file.relative_to(root)),summary_sha256=digest_file(file),
                          native_proof=str(proof.relative_to(root)),native_proof_sha256=digest_file(proof),
                          native_data=str(data.relative_to(root)),native_archive_sha256=native["source_sha256"],
                          failure_decisions=str(stream.relative_to(root)) if failed else "",
                          steering_trace=str(steer.relative_to(root)) if steer else "",
                          steering_trace_sha256=digest_file(steer) if steer else ""))
    return index,boundary


def printable(d,keys,reps):
    return [show(d[k],100.,1,reps=reps) if k in OUTCOME or k in ("four_wheel_contact_fraction","raw_pair_fraction")
            else show(d[k],1.,3 if k=="min_clearance_m" else 2,reps=reps) for k in keys]


def detailed_tables(label,metrics,rows,reps):
    groups={m:[r for r in rows if r["method"]==m] for m in METHODS}
    if any(not data for data in groups.values()):raise ValueError("missing method in reporting stratum")
    sections=["## "+label]
    groupspec=[("物理回合与终局发生率（%）",OUTCOME,OUTCOME_LABELS),
               ("任务耗时、支承与净空",MOTION,("成功用时 s","全尝试用时 s","四轮支承 %","最小净空 m")),
               ("每回合舵角超差累计时长（s）",STEER,("任一轮","左前","右前","左后","右后")),
               ("每回合单拍最大机械跳变与原始请求覆盖",JUMPS,("原始 °","下发 °","实测 °","原始可比拍占比 %")),
               ("换模、停稳与公开保护",INTERVENTION,("换模次","额外停稳次","动作拦截次","保持停车拍","低速谨慎拍"))]
    for title,keys,labels in groupspec:
        counts=keys==OUTCOME
        head=["方法"]+(["实际回合"] if counts else [])+list(labels)
        body=[[m]+([len(groups[m])] if counts else [])+printable(metrics[m],keys,reps) for m in METHODS]
        sections.extend(["### "+title,table(head,body)])
    observed=[]
    for m,data in groups.items():
        raw=[r["max_raw_request_jump_deg"] for r in data if r["max_raw_request_jump_deg"] is not None]
        actual=sum(r["raw_comparable_intervals"] for r in data)
        total=sum(r["control_intervals"] for r in data)
        observed.append([m,f"{len(raw)}/{len(data)}",f"{actual}/{total}",f"{actual/total:.1%}",
                         f"{max(raw):.3f}" if raw else "无可比拍",
                         f"{max(r['max_reference_jump_deg'] for r in data):.3f}",
                         f"{max(r['max_actual_jump_deg'] for r in data):.3f}"])
    sections.extend(["### 实测覆盖计数与样本峰值",
                     table(("方法","有原始对的回合","原始对/控制拍","拍覆盖率","原始峰值 °","下发峰值 °","机械实测峰值 °"),observed)])
    return sections


def interval_csv(stats):
    reps=stats["repeat_count"]
    output=[]
    scopes={"pooled":stats["estimates"],**stats["stratified_estimates"]}
    for scope,series in scopes.items():
        for label,data in series.items():
            for metric,v in data.items():
                show(v,reps=reps)
                low,high=v["ci95"] or (None,None)
                output.append(dict(scope=scope,method_or_contrast=label,metric=metric,point=v["point"],
                                   low95=low,high95=high,defined_resamples=v["defined_resamples"],total_resamples=reps))
    return output


def wall_report(root,out,cfg,reg,baseline):
    wall=wall_clock(root)
    groups=evaluation_progress(root,reg,cfg["training"],wall,baseline)
    old=None
    if reg.get("prior_three_timeouts_separate"):
        old=read(PREVIOUS_RUN)
        if digest_file(PREVIOUS_RUN)!=reg["prior_training_receipt_sha256"]:raise ValueError("previous revision evidence differs")
        original=Path(old["original_run"])
        previous_commands=wall_clock(original)["method_commands"].get("B5") if original.is_dir() else None
        old=dict(episodes=old["registered_episode_count"],sim_s=old["total_sim_s"],
                 outcomes=dict(Counter(r["reason"] for r in old["rows"])),replacement_budget=old["training_budget_in_replacement"],
                 source=os.path.relpath(PREVIOUS_RUN,root),sha256=digest_file(PREVIOUS_RUN),command_wall=previous_commands)
    wall.update(evaluation_by_method=groups,previous_revision=old)
    (out/"wall-clock.json").write_text(json.dumps(wall,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    cpu=lambda g: "未登记" if not g["completed_commands"]+g["failed_commands"] else f"{g['closed_union_s']/3600:,.3f}"
    labels={"calibration":"B4 标定与拟合","training":"训练与训练期拟合","selection":"候选选型","heldout":"正式留出","other":"其他已登记命令"}
    sections=["## 实际墙钟与调度覆盖",
        "每个调度命令按开始时刻及单调钟实测时长还原区间。并发槽、嵌套或相互重叠的时间只计一次。失败和重启的已结束命令都纳入时长；仅有启动证明、尚无结束证明的命令列入缺段。",
        table(("阶段","成功命令","失败命令","活动命令","结束未知","已闭合并集 h"),
              [[labels[k],v["completed_commands"],v["failed_commands"],v["active_commands"],v["unknown_end_commands"],cpu(v)]
               for k,v in wall["stages"].items()]+[["全部已登记命令",*(wall["command_totals"][k] for k in
                      ("completed_commands","failed_commands","active_commands","unknown_end_commands")),cpu(wall["command_totals"])]]),
        "训练命令通常同时覆盖采集、GPU 更新、拟合和快照。跨版本复用的标定不会给本版本增加采集墙钟。命令之外的等待、独立 QA、数据归档和报告生成没有统一起止记录。各阶段小时数以本表的覆盖范围为准。"]
    if wall["method_commands"]:
        sections+=[table(("训练或标定任务","成功命令","失败命令","未知结束","命令并集 h"),[
             [m,g["completed_commands"],g["failed_commands"],g["unknown_end_commands"],cpu(g)] for m,g in sorted(wall["method_commands"].items())])]
    # Evaluation workers interleave models. These measured case spans include post-run native scoring.
    sections+=[table(("方法","选型回合窗口 h","选型覆盖","选型基础设施失败","留出回合窗口 h","留出覆盖","留出基础设施失败"),
              [[m,*[v for stage in ("selection","heldout") for g in [groups[f"{stage}/{m}"]]
                    for v in ((f"{g['episode_window_union_s']/3600:,.3f}" if g["covered_case_windows"] else "未登记"),
                              f"{g['covered_case_windows']}/{g['sealed']}",g["infra_attempts"])]] for m in METHODS]),
        "每法回合墙钟取 case_wall_start_ns 至 case_wall_end_ns 的时间并集，包含原生复评分；如恢复后才封存，回合跨度也包含中间停顿。方法间可能同时占用不同槽，因此不能把各方法行相加。基础设施失败的已结束调度时间进入阶段总计；没有回合终点的尝试没有可归属的回合时长。[逐次命令、结束状态与并集](wall-clock.json)"]
    if old:
        duration="缺少该版调度收尾" if old["command_wall"] is None else f"该版 B5 命令的已闭合并集为 {old['command_wall']['closed_union_s']:.1f} s，未知结束 {old['command_wall']['unknown_end_commands']} 次"
        sections.append(f"旧教师版本墙钟另列。{duration}。")
    return sections


def teacher_development(root,official):
    records=[];sources=[]
    for summary in sorted((root/"preflight").glob("teacher-r2-*/summary.json")):
        data=read(summary);signed=summary.resolve()==official.resolve()
        registrations=read(root/"registration.json")["calibration_seeds"][:3]
        if len(data["cases"])!=len(registrations) or {c["seed"] for c in data["cases"]}!=set(registrations):
            raise ValueError("teacher QA does not cover its registered development cases")
        if signed and data["model_sha256"]!=read(root/"teacher-release.json")["teacher_sha256"]:
            raise ValueError("signed QA model identity differs from teacher release")
        for case in data["cases"]:
            trace=relative_file(summary.parent,case["physical_trace"])
            if digest_file(trace)!=case["physical_trace_sha256"] or not 0<case["sim_s"]<=135.000001:
                raise ValueError("teacher development physical receipt mismatch")
            records.append(dict(candidate=summary.parent.name,final_signed=signed,teacher_sha256=data["model_sha256"],
                                seed=case["seed"],layout=case["layout"],reason=case["outcome"],
                                sim_s=case["sim_s"],decisions=case["decisions"],
                                source=str(trace.relative_to(root)),sha256=case["physical_trace_sha256"]))
        sources.append(summary)
    if official.resolve() not in {p.resolve() for p in sources}:
        raise ValueError("signed QA missing from all teacher development attempts")
    if len({r["source"] for r in records})!=len(records):raise ValueError("duplicate teacher-development trace")
    return records,sources


def first100_training_diagnostic(root, out):
    """Include the verified training cohort when its signed evidence is present."""
    path = root / "preflight/b5-first100-route-budget.json"
    if not path.is_file():
        return [], []
    archive = PROJECT / "evidence/tournament/algorithms/b5-primary-7321-bc" / path.name
    data = read(path)
    if (digest_file(path) != digest_file(archive)
            or data["run_registration"] != digest_file(root / "registration.json")
            or data["teacher"] != digest_file(root / "teacher-release.json")):
        raise ValueError("first-100 diagnostic differs from the archived training cohort")
    for episode in data["episodes"]:
        if digest_file(relative_file(root, episode["archive"])) != episode["archive_sha256"]:
            raise ValueError(f"first-100 training receipt changed: {episode['episode']}")

    stats = data["groups"]["all"]
    waypoints = [stats["waypoint_true_xy"][f"P{i}"] for i in range(1, 6)]
    independent = "、".join(str(p["any_true_xy_disk"]) for p in waypoints)
    ordered = "、".join(str(p["ordered_true_xy_chain"]) for p in waypoints)
    decisions = stats["total_decisions_by_executed_action"]
    pivots = decisions.get("3", 0) + decisions.get("4", 0)
    gap = stats["robust_gap_m"]
    return [
        "### B5 首批训练回合的路线与限速",
        f"−30° 主路线、训练种子 7321 的 ID 0–99 包含 50 个示教和 50 个首轮 DAgger 回合。"
        f"{stats['outcomes']['timeout']}/100 超时，{stats['final_observation_targets_p5']}/100 的最后公开目标为 P5。"
        f"按 1 ms 车体中心真值独立计数，进入 P1 至 P5 的 30 mm 圆盘分别有 {independent} 回合。"
        f"要求各圆盘按序命中时，分别为 {ordered}。截止时距 P5 的直线距离中位数为 {stats['native_final_p5_xy_dist_m']['median']:.3f} m。",
        f"盲区限速及硬保持的时间中位数分别为 {stats['caution_s']['median']:.2f} s 和 {stats['hard_hold_s']['median']:.2f} s。"
        f"扣除 A6 和 P1 驻留后，有完整扫掠证据的非零运动放行时长中位数至多 {stats['full_sweep_upper_s_excluding_a6_and_p1_dwell']['median']:.2f} s。"
        f"该批共执行 {pivots} 次支点转。即使对进场平移也采用 0.22 m/s 上限，仍有 {stats['samples_nominal_cap_below_physical_lower_bound']}/100 个回合的名义命令距离"
        f"小于依次经过各真实圆盘所需的车体中心路程下界，逐回合差额为 {gap['min']:.3f}–{gap['max']:.3f} m。"
        f"这个比较使用该批训练轨迹实际触发的保护分支。跟踪、惯性和滑移会改变实走路程，留出结果按各方法另行统计。"
        f"[逐回合轨迹与复算公式](<{os.path.relpath(path, out)}>)"
    ], [path]


def write_report(root):
    root=Path(root).resolve()
    verify_freeze(root)
    verify_execution(root)
    cfg=read(PROTOCOL)
    stats=read(root/"heldout/statistics.json");rows=read(root/"heldout/per-scenario.json")
    groups=budget(root)
    proof,boundary=verify_inputs(root,cfg,stats,rows)
    reps=stats["repeat_count"]
    out=root/"report";out.mkdir(exist_ok=True)
    model_index(root,out,cfg["training"]["seeds"])
    env_lock=PROJECT/"evidence/tournament/upstream-5d324254/p0/environment.lock"
    sim_lock=PROJECT/"evidence/environment/sim-prefix-lock.tsv"
    source_lock=root/"execution-lock.json"
    csv_file(out/"training-budget.csv",list(groups[0]),groups)
    csv_file(out/"physical-evidence.csv",list(proof[0]),proof)
    intervals=interval_csv(stats)
    csv_file(out/"paired-intervals.csv",list(intervals[0]),intervals)
    strata=stats["stratified_estimates"]
    chart(out/"paired-results.png",strata)
    b=read(RELEASE)
    infra=sum(stats["coverage"]["infra_attempts"].values())
    base=read(root/"registration.json")
    teacher_release=read(root/"teacher-release.json")
    teacher_evidence=root/teacher_release["qa_path"]/"summary.json"
    if digest_file(teacher_evidence)!=teacher_release["qa_sha256"] or teacher_release["teacher_sha256"]!=digest_file(root/"planning-models/b4/model.json"):
        raise ValueError("revised teacher differs from its physical admission")
    qa,qa_sources=teacher_development(root,teacher_evidence)
    csv_file(out/"teacher-development.csv",list(qa[0]),qa)
    cohort_text,cohort_sources=first100_training_diagnostic(root,out)
    deadline_proof=relative_file(root,"preflight/planning-near-deadline-limit.json")
    prior=read(PREVIOUS_RUN)
    if base["prior_training_receipt_sha256"]!=digest_file(PREVIOUS_RUN):
        raise ValueError("old teacher accounting receipt changed")
    scenarios=cfg["training"]["held_out"]
    seeds=cfg["training"]["seeds"]
    choices=read(root/"selection-results.json")
    selected=sum(len(r["scores"]) for r in choices)*len(base["selection_scenarios"])
    cal=read(root/"planning-models/fit.json")
    train_rows=[[method,variant,sum(g["episodes"] for g in groups if (g["method"],g["variant"])==(method,variant)),
                 f"{sum(g['sim_s'] for g in groups if (g['method'],g['variant'])==(method,variant)):,.1f}",
                 sum(g["steps"] for g in groups if (g["method"],g["variant"])==(method,variant)),
                 sum(g["expert_calls"] for g in groups if (g["method"],g["variant"])==(method,variant)),
                 sum(g["expert_actions"] for g in groups if (g["method"],g["variant"])==(method,variant))]
                for method,variant in dict.fromkeys((g["method"],g["variant"]) for g in groups)]
    train_rows.append(["合计","",sum(g["episodes"] for g in groups),f"{sum(g['sim_s'] for g in groups):,.1f}",
                       sum(g["steps"] for g in groups),sum(g["expert_calls"] for g in groups),sum(g["expert_actions"] for g in groups)])
    sections=["# 里程碑 2 正式打擂验收报告",
        f"已完成 {len(METHODS)} 个方法配置、{len(rows):,} 个配对物理回合，正式留出使用 45 份冻结发布物。签署底座为 {base['baseline']}，SDK 为 {b['sdk_release'][:8]}。三槽底座 RTF 实测为 {b['business_rtf']:.3f}×。",
        "![两条路线的完赛率和全尝试用时](paired-results.png)",
        "## 采集与训练预算",
        f"训练均在 −30° 进行。{len(seeds)} 个初始化共采集 {sum(g['episodes'] for g in groups):,} 个物理训练回合。B4 的 {len(cal['episodes'])} 个标定回合单列；六个固定选型情景累计运行 {selected} 个候选回合。B5-BC 复用已采示范，M1 耗时代理消融复用同一个训练集。正式留出覆盖 {len(scenarios)} 组场景种子及其登记初角，在两条路线上重复。留出另记录 {infra} 次基础设施失败，逐次保留原始记录。",
        f"冻结教师修正前另有 {len(prior['rows'])} 趟真实 B5 示教，均于 135 s 超时，合计 {prior['total_sim_s']:.0f} 仿真秒。每个旧回合的终态、轨迹和教师哈希单列保存。加上这三趟，训练采集实际共 {sum(g['episodes'] for g in groups)+len(prior['rows']):,} 趟。[旧教师回合账本]("+os.path.relpath(PREVIOUS_RUN,out)+")",
        f"教师开发共 {len(qa)} 个物理回合、{sum(r['sim_s'] for r in qa):,.1f} 仿真秒、{sum(r['decisions'] for r in qa):,} 次决策。每个候选在同一开发情景上的独立复跑均计入研发成本。最终签署回合见下表。[全部教师开发回合与原生轨迹](teacher-development.csv) · [教师签署凭据](../teacher-release.json)",
        table(("教师候选","签署","开发回合","有效仿真秒","物理终局"),
              [[k,"是" if part[0]["final_signed"] else "否",len(part),f"{sum(r['sim_s'] for r in part):.2f}",
                "、".join(f"{name} {n}" for name,n in sorted(Counter(r["reason"] for r in part).items()))]
               for k in dict.fromkeys(r["candidate"] for r in qa) for part in [[r for r in qa if r["candidate"]==k]]]),
        "B1 以模式 1 每 20 ms 更新受限纯追踪（RPP）和原地转向（Rotation Shim）。B2 以相同周期在模式 5 下同时跟踪平移和航向。两者共用定位、实测障碍保护、P1 驻留和 P5 回正。B3 用公开航向、距离和净空设置转入与转出的迟滞阈值，换模时结合四轮停稳反馈与速度流状态决定是否先停车。",
        "B5 以三步 B4 为教师。各训练种子先用 50 个专家回合做带精确动作掩码的行为克隆，再用四轮各 50 个在策略回合累积 DAgger 标签。离线 BC 对照使用同一组最初示教。",
        "B4 从公开观测及安全掩码出发，以标定的换模、动作与回正耗时作三事件、宽度 3 的束搜索；B4-2 保持相同束宽、代价和叶节点估计，只将深度减为两个事件。M1 在同一公开信息及冻结 SDK 轮分配器上枚举两个事件，用已拟合的价值函数评分叶节点，用短时残差修正耗时；M1-no-residual 使用同一训练数据与价值函数。",
        "在距目标 3 m、剩余时间约 2.7–3.4 s 的合成诊断中，B4 可偏好很快结束的 A2，使不可避免的超时代价落在三个事件的搜索视野以外。环境仍按 135 s 截止、−20 和零自举结算。这个诊断界定了三步对照的适用条件，实际失败原因以各回合的决策与原生轨迹为准。[临近截止诊断]("+os.path.relpath(deadline_proof,out)+")",
        "M2 使用与输入版本匹配的 B5 参数预热非对称 MaskablePPO。KL 锚定系数从 0.1 退到 0，JSRL 专家前缀同步缩短至零。PPO 的在策略梯度只使用由在线策略选择动作请求的步骤。去参数预热将在线 Actor 随机初始化，继续使用同一教师、KL 锚点及 JSRL 日程。",
        "去舵角消融将当前四轮舵角、对应角度裕度及三次历史中的四轮角增量置零。各法共用的上游里程计仍使用板端关节反馈。去策略掩码允许 Actor 请求全部七种动作，执行侧继续执行 H16 硬保护，逐步记录请求、实际动作与干预。",
        "训练、标定与选型只使用 −30° 路线；−40° 在候选冻结后用于独立迁移。摩擦、舵速和通信延迟在本次柔顺胎工况均采用名义值，训练期 Critic 另读真实净空。迁移结论限于本次机翼几何、两种初角和冻结物参。",
        table(["训练方法","变体","实际回合","仿真秒","决策次数","专家查询次数","实际执行专家动作次数"],train_rows),
        "[入选模型、原始权重及逐种子 ONNX 对照](模型与权重.md) · [全部候选、概率误差及 SHA-256](model-artifacts.csv)",
        "各种子明细包含实际回合、专家查询/执行及输入台账摘要。[训练预算明细](training-budget.csv) · [独立选型结果](../selection-results.json) · [模型冻结清单](../model-freeze.json) · [部署负测](../deployment/verified.json)",
        *cohort_text,
        *training_attempt_index(root,out,cfg),
        *wall_report(root,out,cfg,base,b["business_rtf"]),
        "## 统计口径",
        f"每种方法的完赛、超时、碰撞、落翼、H16 故障和提前完成按互斥的真实终局计数。P5 保护中止是可与终局重叠的独立标志，分母为全部物理尝试。成功用时只覆盖完赛回合；全尝试用时将业务失败记为 135 s。其余有效连续量使用 rliable IQM。",
        f"共 {reps:,} 次配对 bootstrap，随机种子 {stats['bootstrap_seed']}。每次先抽训练初始化，再按登记初角在各层内抽场景种子。抽样索引在各方法及两条路线间共享。静态方法每组场景只计一次。区间采用 2.5% 和 97.5% 分位数；条件指标出现缺测时，单元格给出有定义的重采样数。表中的 95% 区间为逐项区间，未校正多重比较。[各估计及有效重复数](paired-intervals.csv)",
        "每轮按 20 ms 控制拍累计实际舵角与该拍下发参考相差严格超过 0.15 rad 的时长；任一轮按时间并集累计。原始请求跳变只使用连续两拍都有 SDK 原始目标的区间，真实机械角和下发角按相邻控制拍计算。B2 每个回合的 steering_trace 保留每 20 ms 四轮原始请求、生效参考与机械实测角，可逐拍重算。四轮同时支承以 1 ms 原生物理步为分母。最小净空取柱体几何距离与离散翼缘保守下界的较小值。[原生取证与失败轨迹索引](physical-evidence.csv)"]
    extra=["# 逐路线、逐初角的终局与机械安全指标",
           "各单元格为点估计与 95% 配对重采样区间。连续量用 IQM，发生率用比例。每回合先取单拍峰值，再计算组间 IQM。单列的所有观察峰值和覆盖计数列出实际观察值。"]
    for angle in cfg["training"]["routes"]:
        key=f"route_{angle}";title=f"{angle}° "+("主路线" if angle==-30 else "迁移路线")
        data=[r for r in rows if r["route_angle"]==angle]
        metrics=strata[key]
        sections+=["## "+title,table(("方法","物理回合","完赛 %","碰撞 %","落翼 %","成功用时 s","全尝试用时 s"),
                  [[m,sum(r["method"]==m for r in data),*printable(metrics[m],("success","collision","off_wing",
                                                               "successful_elapsed_s","capped_elapsed_s"),reps)] for m in METHODS])]
        sections+=["### 预登记配对差值",
            table(("左侧方法 − 右侧方法","完赛率差（百分点）","全尝试用时差（秒）"),
                  [[f"{a} − {other}",*printable(metrics[f"{a} minus {other}"],("success","capped_elapsed_s"),reps)]
                   for a,other in COMPARISONS])]
        extra+=detailed_tables(title,metrics,data,reps)
        for layout,word in (("parallel","平行初角"),("diagonal","对角初角")):
            extra+=detailed_tables(title+"，"+word,strata[f"{key}_{layout}"],[r for r in data if r["layout"]==layout],reps)
    support=[]
    for angle in cfg["training"]["routes"]:
        for layout,label in (("parallel","平行"),("diagonal","对角")):
            for method in ("M1","M2"):
                diff=strata[f"route_{angle}_{layout}"][method+" minus B4"]
                def interpretation(key,larger_better):
                    ci=diff[key]["ci95"]
                    if ci is None or diff[key]["defined_resamples"]!=reps:return "有效配对不足"
                    if ci[0]>0:return "主法较优" if larger_better else "B4 较优"
                    if ci[1]<0:return "B4 较优" if larger_better else "主法较优"
                    return "区间含零"
                support.append([angle,label,method,show(diff["success"],100.,1,reps=reps),interpretation("success",True),
                                show(diff["capped_elapsed_s"],reps=reps),interpretation("capped_elapsed_s",False)])
    sections+=["## 相对三步标定搜索的支持范围",
               "下表限于实际评测的两条路线、两种初角和登记种子。完赛率越高越好，全尝试用时越低越好。零位于区间内时，这一层的配对数据不足以确定优劣。",
               table(("路线 °","初角","主法","完赛率差（百分点）","方向","全尝试用时差 s","方向"),support)]
    failures=Counter(r["reason"] for r in rows)
    p5=Counter(r["p5_exit_result"] for r in rows)
    sections+=["## 终局与复核",
        table(("真实终局","物理回合"),[(name,failures[name]) for name in ("success","timeout","collision","off_wing","h16_fault","early_finish")]),
        table(("P5 自动退出情况","物理回合"),sorted(p5.items())),
        "[各路线与初角的机械安全明细](分层终局与机械安全.md) · [逐情景 CSV](../heldout/per-scenario.csv) · [逐情景 JSON](../heldout/per-scenario.json) · [原始尝试台账](../heldout/ledger.jsonl) · [完整区间 JSON](../heldout/statistics.json) · [证据文件摘要](report-inputs.json)",
        "## 复现",
        f"[Python 环境锁](<{os.path.relpath(env_lock,out)}>) · [仿真环境锁](<{os.path.relpath(sim_lock,out)}>) · [执行源码锁](../execution-lock.json) · [模型与权重 SHA-256](model-artifacts.csv) · [逐种子模型下载与概率对照](模型与权重.md)",
        f"只复核模型时，在工程目录运行 `~/.local/wing-rl/bin/python -B -m gate_b.tournament_report --models-only --root {root}`。该命令重载源权重并重算 ONNX 对照。",
        "从工程目录执行以下命令。调度器会复核签署证据和模型，按运行目录中已结算的回合续跑。",
        "\x60\x60\x60bash\n~/.local/wing-rl/bin/python -B -m gate_b.tournament all --root "+str(root)+"\n\x60\x60\x60"]
    (out/"分层终局与机械安全.md").write_text("\n\n".join(extra)+"\n")
    dest=out/"里程碑2正式打擂验收报告.md"
    dest.write_text("\n\n".join(sections)+"\n")
    inputs=[PROTOCOL,RELEASE,PREVIOUS_RUN,source_lock,env_lock,sim_lock,out/"model-artifacts.csv",out/"模型与权重.md",out/"training-attempts.csv",root/"teacher-release.json",teacher_evidence,root/"heldout/statistics.json",root/"heldout/per-scenario.csv",root/"heldout/per-scenario.json",
            root/"heldout/ledger.jsonl",root/"heldout/partition.json",root/"registration.json",root/"selection-results.json",
            root/"model-freeze.json",root/"deployment/verified.json",boundary,root/"planning-models/fit.json",
            deadline_proof,*qa_sources,*cohort_sources,out/"teacher-development.csv",out/"training-budget.csv",out/"wall-clock.json",out/"physical-evidence.csv",out/"paired-intervals.csv",out/"分层终局与机械安全.md",out/"paired-results.png",dest]
    (out/"report-inputs.json").write_text(json.dumps({os.path.relpath(path,root):digest_file(path) for path in inputs},indent=2,ensure_ascii=False)+"\n")
    return dest


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Reproduce the frozen model comparison or the complete report.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models-only", action="store_true", help="Verify model publication and exports without opening evaluation results.")
    args=parser.parse_args()
    root=args.root.resolve()
    if args.models_only:
        verify_freeze(root)
        verify_execution(root)
        output=root/"report"
        output.mkdir(exist_ok=True)
        model_index(root,output,read(PROTOCOL)["training"]["seeds"])
        print(output/"model-artifacts.csv")
    else:
        print(write_report(root))
