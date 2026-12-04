"""Render evidence-backed comparisons from the frozen, complete paired cohort."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from wing_mj.collect import digest, write_json
from .evaluate import METHODS, TOPOLOGIES, assignments, identity
from .route import CONDITIONS, FIT_SEEDS, FLOOR, TARGET_SEEDS

BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 1911405


def iqm(values):
    ordered = np.sort(np.asarray(values), axis=-1)
    n = ordered.shape[-1]
    ranks = np.arange(n)
    weights = np.maximum(0., np.minimum(ranks + 1, .75 * n) - np.maximum(ranks, .25 * n))
    return (ordered * weights).sum(-1) / weights.sum()


def summarize(paired):
    expected = {identity(c) for c in assignments()}
    seen = {identity(r["case"]) for r in paired}
    if seen != expected or len(seen) != len(paired):
        raise ValueError(f"incomplete or duplicate paired cohort: {len(seen)}/{len(expected)}")
    table, deltas = [], []
    by = defaultdict(dict)
    for row in paired:
        case = row["case"]
        key = case["topology"], case["condition"], case["method"]
        by[key][case["fit"], case["scenario"]] = row
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    for topology in TOPOLOGIES:
        for condition in CONDITIONS:
            seed_idx = generator.integers(len(TARGET_SEEDS), size=(BOOTSTRAP, 1, len(TARGET_SEEDS)))
            train_idx = generator.integers(len(FIT_SEEDS), size=(BOOTSTRAP, len(FIT_SEEDS), 1))
            boots = {}
            for method in METHODS:
                trained = method.startswith("Arm-")
                fits = FIT_SEEDS if trained else (None,)
                cohort = by[topology, condition, method]
                rows = [[cohort[fit, seed] for seed in TARGET_SEEDS] for fit in fits]
                finish = np.array([[r["success"] for r in fit] for fit in rows])
                elapsed = np.array([[r["capped_time_s"] for r in fit] for fit in rows])
                clearance = np.array([[r["clearance_m"] for r in fit] for fit in rows])
                selected = train_idx if trained else np.zeros((1, 1, 1), dtype=int)
                stop = sum(int(r["safety_stop"]) for fit in rows for r in fit)
                hit = sum(int(r["contacts"]) for fit in rows for r in fit)
                success_boot = finish[selected, seed_idx].mean((1, 2))
                time_boot = iqm(elapsed[selected, seed_idx].reshape(BOOTSTRAP, -1))
                clearance_boot = clearance[selected, seed_idx].min((1, 2))
                boots[method] = (success_boot, time_boot, clearance_boot)
                latency = np.array([r["latency_ms"] for fit in rows for r in fit])
                table.append(dict(topology=topology, condition=condition, method=method,
                                  count=int(finish.size), finished=int(finish.sum()), success=float(finish.mean()),
                                  capped_iqm_s=float(iqm(elapsed.ravel())), minimum_m=float(clearance.min()),
                                  stops=stop, contacts=hit, case_latency_ms=np.median(latency, axis=0).tolist(),
                                  ci_success=_ci(success_boot), ci_iqm_s=_ci(time_boot),
                                  ci_minimum_m=_ci(clearance_boot)))
            for newer, older in (("Arm-2", "Arm-1"), ("Arm-3", "Arm-2")):
                new, old = [next(r for r in table[-len(METHODS):] if r["method"] == m) for m in (newer, older)]
                delta = np.asarray(boots[newer]) - np.asarray(boots[older])
                deltas.append(dict(topology=topology, condition=condition, comparison=f"{newer} - {older}",
                                   success_delta=new["success"]-old["success"], success_95=_ci(delta[0]),
                                   capped_iqm_delta_s=new["capped_iqm_s"]-old["capped_iqm_s"], iqm_95_s=_ci(delta[1]),
                                   min_clearance_delta_m=new["minimum_m"]-old["minimum_m"], clearance_95_m=_ci(delta[2])))
    gated = all(r["clearance_m"] >= FLOOR and r["contacts"] == 0 and
                r["examiner_valid"] for r in paired)
    return dict(table=table, paired_deltas=deltas, safety_gate=gated, bootstrap=BOOTSTRAP,
                bootstrap_seed=BOOTSTRAP_SEED)


def _ci(samples):
    return np.quantile(samples, [.025, .975]).tolist()


def curves(root):
    result = []
    for seed in FIT_SEEDS:
        for arm in (1, 2, 3):
            folder = root / "fits" / str(seed) / f"arm-{arm}"
            cumulative = 0
            paths = [folder / name / "wave.json" for name in ("sft", "warmup")]
            paths.extend(sorted(folder.glob("planar-*/wave.json")))
            for path in paths:
                if not path.is_file():
                    continue
                receipt = json.loads(path.read_bytes())
                output = receipt["output"]
                cumulative += output["interactions"]
                if "validation" in output:
                    result.append(dict(arm=arm, seed=seed, progress=cumulative,
                                       level=receipt["inputs"]["level"], **output["validation"]))
    return result


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as raw:
        writer = csv.DictWriter(raw, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _render_representatives(root, paired, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exported = []
    for row in paired:
        if "trace_sha256" not in row:
            continue
        case = row["case"]
        source = root / "paired" / identity(case) / "trace.json"
        if digest(source) != row["trace_sha256"]:
            raise ValueError("representative trace changed")
        trace = json.loads(source.read_bytes())
        topo = case["topology"]
        _write_csv(target / f"trace-{topo}.csv", trace["log"])
        walls, center = np.array(trace["walls"]), np.array(trace["centerline"])
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.plot(*center.T, "--", color=".45", linewidth=1, label="Reference")
        ax.plot(*walls.T, ".", color=".75", markersize=1)
        points = trace["log"]
        for mode in sorted({p["actual_mode"] for p in points}):
            examples = [p for p in points if p["actual_mode"] == mode]
            ax.scatter([p["x"] for p in examples], [p["y"] for p in examples], s=16, label=f"Mode {mode}")
        ax.set(xlabel="x (m)", ylabel="y (m)", title=f"Topology {topo} - Arm-3 - {row['reason']}")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="best")
        fig.savefig(target / f"trace-{topo}.png", dpi=160)
        plt.close(fig)
        exported.append(topo)
    return exported


def render(root, target, report_path, latencies):
    paired = json.loads((root / "paired.json").read_bytes())
    report = summarize(paired)
    target.mkdir(parents=True, exist_ok=True)
    timings = json.loads((root / "budget.json").read_bytes())
    panel = report["table"]
    _write_csv(target / "metrics.csv", panel)
    _write_csv(target / "paired-deltas.csv", report["paired_deltas"])
    _write_csv(target / "sample-efficiency.csv", curves(root))
    traces = _render_representatives(root, paired, target)
    write_json(target / "onnx-latency.json", latencies)
    write_json(target / "protocol.json", json.loads((root / "protocol.json").read_bytes()))
    for seed in FIT_SEEDS:
        for arm in (1, 2, 3):
            source = root / "fits" / str(seed) / f"arm-{arm}"
            shutil.copyfile(source / "actor.onnx", target / f"arm-{arm}-{seed}.onnx")
            shutil.copyfile(source / "export.json", target / f"arm-{arm}-{seed}.json")
    write_json(target / "sha256.json", {file.name: digest(file) for file in sorted(target.iterdir())
                                      if file.is_file() and file.name != "sha256.json"})
    lines = [
        "# V3 route generalization and SFT ablation", "",
        f"Physical attempts: {len(paired)}. Registered fit seeds: {', '.join(map(str, FIT_SEEDS))}.",
        f"Safety gate: {'PASS' if report['safety_gate'] else 'FAIL'}.",
        f"Measured source-pilot forecast: {timings['projected_hours']:.2f} hours.",
        "", "A/B/C use painted, surveyed fiducials observed through a delayed and quantized 10 Hz pose transducer. "
            "Topology D uses the V2 sensor broker and independent wing examiner.",
        "", "| Topology | Condition | Method | Complete | Capped IQM (s) | Min gap (mm) | Stops | Contacts |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in panel:
        lines.append(f"| {row['topology']} | {row['condition']} | {row['method']} | {row['finished']}/{row['count']} | "
                     f"{row['capped_iqm_s']:.3f} | {1000*row['minimum_m']:.2f} | {row['stops']} | {row['contacts']} |")
    lines.extend(["", "Paired 95% intervals and training curves are in the accompanying evidence tables.",
                  f"Registered representative traces: {', '.join(traces)}.",
                  "Negative time differences mean that the newer arm uses less capped time.",
                  "Representative choices and confirmed modes are separate fields. A protection-triggered "
                  "change is identified using the examiner outcome and handover phase.", ""])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report
