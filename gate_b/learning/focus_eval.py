"""Evaluate only frozen focus cases and summarize paired physical outcomes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import math

import numpy as np

from gate_b.evaluation import MEASURES as BASE_MEASURES, PROPORTIONS, WHEELS, identity, metric_values, validate
from gate_b.tournament_eval.bundle import beneath, locate, verify
from .episode_store import atomic_json, read, sha, synced_replace
from .focus_protocol import METHODS, SEEDS, STATIC, config


MEASURES = (*BASE_MEASURES, "true_p5_mm")


def cases(plan):
    return [dict(method=m, train_seed=s, route_angle=a, **scenario)
            for m, s in plan["bundles"] for a in plan["routes"] for scenario in plan["scenarios"]]


def verify_plan(root, plan):
    # Finish every check before inspecting result directories or opening the ledger.
    registration = read(root/"focus-protocol.json")
    if registration != config("repair_revision" in registration) or read(root/"evaluation-freeze.json") != plan:
        raise ValueError("evaluation requires the intact preregistration and on-disk freeze")
    if any(plan[k] != v for k, v in registration["paired_evaluation"].items()):
        raise ValueError("evaluation split differs from preregistration")
    seeds = plan["full_initializations"]
    expected = {(m, None) for m in STATIC} | {(m, s) for m in METHODS if m not in STATIC for s in seeds}
    bundles = set(map(tuple, plan["bundles"]))
    if seeds != list(SEEDS[:len(seeds)]) or bundles != expected or len(bundles) != len(plan["bundles"]):
        raise ValueError("incomplete or unregistered frozen roster")
    hashes = {}
    for m, s in bundles:
        manifest = locate(root/"bundles", m, s)
        key = str(manifest.relative_to(root))
        hashes[key] = sha(beneath(root, key))
        if plan["sha256"].get(key) != hashes[key]:
            raise ValueError("deployment manifest changed after freeze")
        verify(manifest, m, s)
    if hashes != plan["sha256"]:
        raise ValueError("unexpected files in evaluation freeze")
    return sha(root/"evaluation-freeze.json")


def ledger_rows(area, plan):
    allowed = {identity(c) for c in cases(plan)}
    attempts, sealed = [], {}
    counts = Counter()
    ledger = area/"ledger.jsonl"
    if ledger.is_file():
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            validate(row)
            key = identity(row)
            counts[key] += 1
            if key not in allowed or key in sealed or row["attempt"] != counts[key]:
                raise ValueError("unregistered, duplicate or out-of-order evaluation attempt")
            trace = beneath(area, row["trace"])
            if row["reason"] == "infrastructure_error":
                if read(trace)["error"] != row["error"]:
                    raise ValueError("infrastructure record differs from its trace")
            else:
                # append_attempt adds the attempt ordinal only to ledger.jsonl.
                if read(trace) != {k: v for k, v in row.items() if k != "attempt"}:
                    raise ValueError("episode.json and physical ledger disagree")
                if row["manifest_sha256"] != plan["sha256"][f"bundles/{key[0]}/{key[1] or 'static'}/manifest.json"]:
                    raise ValueError("episode was evaluated with another bundle")
                if row["elapsed_s"] > 135.+1e-7 or row["reason"] == "timeout" and abs(row["elapsed_s"]-135.) > 1e-7:
                    raise ValueError("physical episode time violates the registered cap")
                sealed[key] = row
            attempts.append(row)
    return attempts, sealed


def run_cases(root, plan):
    verify_plan(root, plan)
    from gate_b.tournament_eval.run import work_case
    area = root/"paired-evaluation"
    area.mkdir(exist_ok=True)
    _, sealed = ledger_rows(area, plan)
    jobs = [c for c in cases(plan) if identity(c) not in sealed]
    def slot(i):
        for case in jobs[i::3]:
            work_case(area, case, i, root/"bundles")
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(slot, range(3)))


def evidence(area, row):
    proof_path = beneath(area, row["native_proof"])
    episode_path = beneath(area, row["trace"])
    proof = read(proof_path)
    if proof_path.parent != episode_path.parent or proof["epoch"] != row["generation"]:
        raise ValueError("native proof belongs to another episode")
    count = proof["counted_steps"]
    if (count != row["physics_steps"] or count != proof["expected_steps"] or proof["missing_steps"] != 0 or
            abs(row["elapsed_s"]*1e3-count) > 1e-5 or
            abs(proof["four_wheel_steps"]/count-row["four_wheel_contact_fraction"]) > 1e-9):
        raise ValueError("native contact window differs from scored episode")
    for index, wheel in enumerate(WHEELS):
        active = sum(n for mask, n in proof["wheel_mask_histogram"].items() if int(mask) & (1 << index))
        if abs(active/count-row[f"contact_fraction_{wheel}"]) > 1e-9:
            raise ValueError("per-wheel contact result disagrees with native window")
    raw = beneath(proof_path.parent, proof["source"])
    if sha(raw) != proof["source_sha256"]:
        raise ValueError("native contact source changed")
    from gate_scene.geometry import route
    endpoint = proof["clearance"]["terminal_p5"]
    goal_xy = list(route(row["route_angle"])[-1])
    if (endpoint["sim_ns"] != proof["end_inclusive_ns"] or endpoint["step"] != proof["last_physical_step"]["step"]
            or endpoint["route_angle"] != row["route_angle"] or endpoint["p5_xy_m"] != goal_xy
            or len(endpoint["native_xy_m"]) != 2):
        raise ValueError("wrong terminal physics stamp, route or P5 in proof")
    distance = 1000. * math.dist(endpoint["native_xy_m"], goal_xy)
    if not all(math.isclose(distance, v, rel_tol=0., abs_tol=1e-8)
               for v in (endpoint["true_p5_mm"], row["true_p5_mm"])) or not math.isfinite(distance):
        raise ValueError("terminal XY-to-P5 error does not match physical row")
    closest = min(proof["clearance"]["post_min_m"], proof["clearance"]["edge_min_bracket_m"][0])
    if abs(closest-row["min_clearance_m"]) > 1e-9:
        raise ValueError("native minimum clearance differs")
    hashes = dict(episode_sha256=sha(episode_path), native_proof_sha256=sha(proof_path),
                  native_contact_sha256=proof["source_sha256"])
    if row["reason"] != "success":
        hashes["failure_trace_sha256"] = sha(beneath(area, row["failure_trace"]))
    if row["method"] == "B2":
        from gate_b.steering_trace import verify as verify_series
        series = beneath(area, row["steering_trace"])
        if series.parent.parent != episode_path.parent or series.parent != raw.parent:
            raise ValueError("continuous controller trace belongs to another engine")
        safety = read(episode_path.parent/"terminal.json")["physics"]
        measurements = verify_series(series, row["generation"][1], safety)
        for name in ("max_raw_request_jump_deg", "max_reference_jump_deg", "max_actual_jump_deg",
                     "raw_comparable_intervals", "control_intervals", "tracking_excess_s"):
            if measurements[name] != row[name] and (measurements[name] is None or row[name] is None
                    or not np.isclose(measurements[name], row[name], rtol=0., atol=1e-9)):
                raise ValueError(f"B2 native steering and episode differ: {name}")
        if not np.allclose(measurements["tracking_excess_s_wheel"],
                           [row[f"tracking_excess_{w}_s"] for w in WHEELS], rtol=0., atol=1e-9):
            raise ValueError("B2 native per-wheel tracking durations differ")
        hashes["steering_trace_sha256"] = sha(series)
    return hashes


def trimmed(matrix):
    a = np.sort(matrix, axis=-1)
    n = np.isfinite(a).sum(axis=-1)
    cut = n//4
    idx = np.arange(a.shape[-1])
    keep = (idx >= cut[..., None]) & (idx < (n-cut)[..., None])
    total = np.where(keep, a, 0.).sum(axis=-1)
    return np.divide(total, n-2*cut, out=np.full_like(total, np.nan), where=n>0)


def interval(point, draws, estimator):
    finite = draws[np.isfinite(draws)]
    return dict(point=float(point) if np.isfinite(point) else None, estimator=estimator,
                ci95=np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None,
                defined_resamples=len(finite))


def statistics(plan, rows, repetitions=10000):
    from rliable import metrics
    seeds = plan["full_initializations"]
    scenarios = plan["scenarios"]
    groups = {m: [s for x, s in plan["bundles"] if x == m] for m, _ in plan["bundles"]}
    rng = np.random.default_rng(20261128)
    # One set of paired draws for all methods and both routes, preserving layout counts.
    ids = np.arange(len(scenarios))
    scene_draw = np.empty((repetitions, len(ids)), dtype=int)
    partitions = {}
    for label in ("parallel","diagonal"):
        selected = np.array([i for i,c in enumerate(scenarios) if c["layout"] == label])
        scene_draw[:, selected] = rng.choice(selected, (repetitions, len(selected)))
        partitions[label] = selected
    seed_draw = rng.integers(max(1,len(seeds)), size=(repetitions,max(1,len(seeds))))
    results = {}
    for angle in plan["routes"]:
        def values_for(m, s, c):
            row = rows[identity(dict(method=m, train_seed=s, route_angle=angle, **c))]
            return (*metric_values(row, 135.), row["true_p5_mm"])
        data = {m: np.asarray([[values_for(m,s,c) for c in scenarios] for s in ([None] if m in STATIC else seeds)],float)
                for m in groups}
        by_scope = {}
        for scope, indices in {"all":ids, **partitions}.items():
            points, boot, estimates = {}, {}, {}
            for m, a in data.items():
                estimates[m] = {}
                points[m] = np.empty(len(MEASURES))
                boot[m] = np.empty((len(MEASURES), repetitions))
                for j, name in enumerate(MEASURES):
                    values = a[:,:,j]
                    source = values[:,indices].ravel()
                    source = source[np.isfinite(source)]
                    draw = scene_draw[:,indices]
                    sample = (values[0, draw] if m in STATIC else
                              values[seed_draw[:,:,None],draw[:,None,:]].reshape(repetitions,-1))
                    rate = name in PROPORTIONS
                    point = (source.mean() if rate else metrics.aggregate_iqm(source)) if len(source) else np.nan
                    draws = sample.mean(axis=-1) if rate else trimmed(sample)
                    points[m][j], boot[m][j] = point, draws
                    estimates[m][name] = dict(**interval(point, draws, "proportion" if rate else "rliable_iqm"),
                                              defined_episodes=len(source), physical_episodes=len(values[:,indices].ravel()))
            diffs = {}
            for lhs in ("M1","M2"):
                for rhs in groups:
                    if lhs not in estimates or lhs == rhs: continue
                    diffs[f"{lhs} minus {rhs}"] = {name: interval(points[lhs][j]-points[rhs][j],
                        boot[lhs][j]-boot[rhs][j], "difference_of_proportions" if name in PROPORTIONS
                        else "difference_of_iqms") for j,name in enumerate(MEASURES)}
            by_scope[scope] = dict(methods=estimates, paired_differences=diffs)
        results[str(angle)] = dict(**by_scope["all"], layouts={k:by_scope[k] for k in partitions})
    return dict(routes=results, initializations=seeds, repeats=repetitions, bootstrap_seed=20261128,
        bootstrap="joint fit-seed and within-layout scenario draws, shared across methods/routes; each static case occurs once",
        conditional_missing="successful time requires success; raw jump requires consecutive valid raw commands; null CI when no defined resamples",
        scope="Four paired scenarios per route, two per layout; inference conditional on the registered set and completed training initializations.")


def _coverage(root, plan):
    freeze_sha = verify_plan(root, plan)
    area = root/"paired-evaluation"
    area.mkdir(exist_ok=True)
    attempts, rows = ledger_rows(area, plan)
    all_cases = cases(plan)
    records = []
    for c in all_cases:
        row = rows.get(identity(c))
        if row is None:
            records.append(dict(**c, status="missing", true_p5_mm=None))
        else:
            records.append(dict(**row, status="measured", **evidence(area,row)))
    columns = list(dict.fromkeys(key for rec in records for key in rec))
    csvfile = io.StringIO(newline="")
    writer = csv.DictWriter(csvfile, columns)
    writer.writeheader()
    for row in records:
        writer.writerow({k: json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    csvpath = area/"per-scenario.csv"
    synced_replace(csvpath, lambda f: f.write(csvfile.getvalue().encode("utf-8")))
    ledger = area/"ledger.jsonl"
    summary = dict(formal_scope="focused 8h only", physical=len(rows), expected=len(all_cases),
        complete=len(rows)==len(all_cases), scenarios=plan["scenarios"], routes=plan["routes"],
        full_initializations=plan["full_initializations"], methods=plan["bundles"], original_25000_tournament=False,
        missing=[r for r in records if r["status"]=="missing"], outcome_counts=dict(Counter(r["reason"] for r in rows.values())),
        infrastructure_attempts=[a for a in attempts if a["reason"] == "infrastructure_error"],
        evaluation_freeze_sha256=freeze_sha, per_scenario_csv=str(csvpath.relative_to(root)), per_scenario_csv_sha256=sha(csvpath),
        source_ledger=str(ledger.relative_to(root)), source_ledger_sha256=sha(ledger) if ledger.exists() else None)
    atomic_json(root/"evaluation-coverage.json",summary)
    return summary, rows


def coverage(root, plan):
    """Write physical/missing rows and audited evidence without computing intervals."""
    return _coverage(root, plan)[0]


def report(root, plan):
    summary, rows = _coverage(root, plan)
    if summary["complete"]:
        result=statistics(plan,rows)
        result.update(source_ledger_sha256=summary["source_ledger_sha256"], evaluation_freeze_sha256=summary["evaluation_freeze_sha256"],
                      per_scenario_csv=summary["per_scenario_csv"])
        atomic_json(root/"focused-statistics.json",result)
    return summary
