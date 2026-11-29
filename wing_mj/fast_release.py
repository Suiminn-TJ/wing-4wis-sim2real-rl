"""Verify the two source initializations and freeze the 176-case zero-shot roster."""
import json
import shutil
from pathlib import Path

from gate_b.tournament_eval.bundle import locate,publish,verify
from .collect import digest
from .gazebo_release import selected
from .protocol import OUT,RUN,freeze
from .train import held_gate

PROTOCOL=OUT/"fast-protocol.json"
BUNDLES=OUT/"fast-bundles"
RELEASE=OUT/"fast-target-release.json"

def seal():
    held_gate()
    spec=json.loads(PROTOCOL.read_bytes())
    artifacts={}
    reps={}
    for method,roster in spec["method_fits"].items():
        if roster==[None]:
            src=locate(OUT.parent/"milestone3-final/bundles",method,None)
            verify(src,method,None)
            artifacts[method]={"archive_sha256":digest(src)}
            continue
        group="m1" if method.startswith("M1") else method.lower()
        records={}
        for fit in roster:
            area=RUN/str(fit)/group
            point=json.loads((area/"fast-selection.json").read_bytes())
            expected=spec["training"][str(fit)]["M1" if method.startswith("M1") else method]
            if point["episodes"]!=expected:
                raise ValueError(f"ineligible checkpoint for {fit}/{method}: {point['episodes']}")
            sealed=list((area/"episodes").glob("*/episode.json"))
            if len(sealed)!=expected:
                raise ValueError(f"session does not have the exact registered training budget: {area}")
            model,rec=selected(RUN,method,fit,receipt_name="fast-selection.json")
            if rec["source_n"]!=16:
                raise ValueError("unverified final validation cohort")
            manifest=publish(BUNDLES,method,fit,model,registered_seeds=tuple(spec["fits"]))
            rec.update(manifest_sha256=digest(manifest),budget_episodes=expected)
            if method=="M1":
                root=model.parent.parent
                head=root/"value-and-time.onnx"
                proof=root/"head-parity.json"
                evidence=json.loads(proof.read_text())
                if evidence["rows"]!=32 or evidence["onnx_sha256"]!=digest(head) or evidence["network_sha256"]!=digest(model.parent/"networks.npz"):
                    raise ValueError("exported M1 heads and planning bundle disagree")
                dest=OUT/"fast"/"source-onnx"/str(fit)
                dest.mkdir(parents=True,exist_ok=True)
                for file in (head,proof):
                    if (dest/file.name).exists() and digest(dest/file.name)!=digest(file):
                        raise ValueError("frozen M1 head differs from source")
                    if not (dest/file.name).exists():shutil.copyfile(file,dest/file.name)
                rec["heads"]={file.name:digest(file) for file in (head,proof)}
            records[str(fit)]=rec
        artifacts[method]=records
        reps[method]=max(roster,key=lambda x:(records[str(x)]["success"],-records[str(x)]["capped_iqm_s"]))
    if sum(len(x) for x in spec["method_fits"].values())*len(spec["fields"])*len(spec["scenarios"])!=176:
        raise ValueError("incorrect target evaluation roster")
    freeze(RELEASE,dict(artifacts=artifacts,selected_on_source=reps,
        source_release_sha256=digest(OUT/"source-release.json"),target_protocol_sha256=digest(PROTOCOL),
        selection_rule=spec["source_selection"],target_cases=176))
    print("Sealed eight learned bundles and three fixed baselines for 176 target missions",flush=True)

if __name__=="__main__":seal()
