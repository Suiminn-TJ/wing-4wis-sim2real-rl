"""Render the two formal result CSVs as a standalone milestone 3 figure (CPU/Agg)."""
import argparse
import csv
import json
import math
from pathlib import Path

from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter


METHODS = ("B2", "B3", "B4", "B5", "M1", "M1-no-residual", "M2")
PROFILES = ("nominal", "friction", "steer", "delay", "extreme")
LABEL = {"M1-no-residual": "M1 w/o residual"}
PAIRS = (("M1", "B4"), ("M1", "B5"), ("M1", "M1-no-residual"), ("M2", "B4"), ("M2", "B5"))
PLANNED = 8
INK = "#183249"
MUTED = "#546675"


def read_counts(path):
    cells = {(profile, method): {} for method in METHODS for profile in PROFILES}
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"profile", "method", "seed", "layout", "route_angle", "reason"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"missing per-scenario columns in {path}")
        for row in reader:
            cell = cells[row["profile"], row["method"]]
            seed = row["seed"]
            if not seed or seed in cell or not row["reason"] or row["reason"] == "infrastructure_error":
                raise ValueError(f"invalid or repeated official terminal for {row['method']} / {seed}")
            cell[seed] = (row["route_angle"], row["layout"], row["reason"] == "success")
            if len(cell) > PLANNED:
                raise ValueError("too many recorded scenarios in one cell")
    return cells


def read_contrasts(path, cells):
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"scope", "kind", "lhs_profile", "rhs_profile", "metric", "lhs_method",
                    "rhs_method", "point", "ci95", "estimator"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"missing paired-difference columns in {path}")
        for row in reader:
            pair = (row["lhs_method"], row["rhs_method"])
            if (row["scope"] != "all" or row["kind"] != "method" or pair not in PAIRS
                    or row["lhs_profile"] != "extreme" or row["rhs_profile"] != "extreme"
                    or row["metric"] != "capped_elapsed_s"):
                continue
            if pair in result or row["estimator"] != "difference_of_iqms":
                raise ValueError(f"duplicate or incompatible contrast for {pair}")
            a, b = (cells["extreme", m] for m in pair)
            if len(a) != PLANNED or a.keys() != b.keys() or any(a[k][:2] != b[k][:2] for k in a):
                raise ValueError(f"unmatched scenarios for published contrast {pair}")
            if not row["point"] or not row["ci95"]:
                result[pair] = None
                continue
            point = float(row["point"])
            low, high = json.loads(row["ci95"])
            if not all(math.isfinite(x) for x in (point, low, high)) or low > high:
                raise ValueError(f"invalid paired estimate for {pair}")
            result[pair] = (point, low, high)
    return result


def render(directory):
    cells = read_counts(directory / "per-scenario.csv")
    contrasts = read_contrasts(directory / "paired-differences.csv", cells)
    fig = Figure(figsize=(13.4, 6.0), facecolor="white")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(1, 2, left=.112, right=.985, top=.76, bottom=.25,
                           width_ratios=[1.20, 1.15], wspace=.48)
    heat = fig.add_subplot(grid[0])
    split = grid[1].subgridspec(1, 2, width_ratios=[1.15,.92], wspace=.07)
    forest = fig.add_subplot(split[0])
    numbers = fig.add_subplot(split[1], sharey=forest)
    cmap = colormaps["Blues"]
    for i, method in enumerate(METHODS):
        for j, profile in enumerate(PROFILES):
            attempts = cells[profile, method]
            n = len(attempts)
            wins = sum(item[2] for item in attempts.values())
            rate = wins / n if n else 0.
            heat.add_patch(Rectangle((j-.5, i-.5), 1, 1,
                                     facecolor=cmap(rate) if n else "#e8edf0",
                                     edgecolor="white", linewidth=1.6))
            if n < PLANNED:
                heat.add_patch(Rectangle((j-.5, i-.5), 1, 1, facecolor="none",
                                         hatch="//", edgecolor="#8798a6", linewidth=0))
            heat.text(j, i, f"{wins}/{n}" if n else "—/0", ha="center", va="center",
                      color="white" if n and rate > .56 else INK, fontsize=11, weight="semibold")
    heat.set(xlim=(-.5, len(PROFILES)-.5), ylim=(len(METHODS)-.5, -.5))
    heat.set_xticks(range(len(PROFILES)), ["Nominal","Friction","Steering","Delay","Extreme"])
    heat.set_yticks(range(len(METHODS)), [LABEL.get(m,m) for m in METHODS])
    heat.tick_params(length=0, colors=INK, labelsize=10, pad=6)
    heat.set_title("A   Completion by condition", loc="left", color=INK, fontsize=13, pad=15, weight="bold")

    # The numeric column shares the forest's y scale, including missing rows.
    forest.set_ylim(len(PAIRS)-.5,-.5)
    forest.set_yticks(range(len(PAIRS)), [f"{a} − {LABEL.get(b,b)}" for a,b in PAIRS])
    forest.tick_params(axis="y", length=0, labelsize=9, colors=INK, pad=6)
    forest.tick_params(axis="x", colors=MUTED, labelsize=9)
    forest.xaxis.set_major_locator(MaxNLocator(nbins=5))
    forest.set_axisbelow(True)
    forest.grid(axis="x", color="#dce3e7", linewidth=.8)
    forest.axvline(0, color="#697984", linewidth=1.2, linestyle="--")
    extent = max([1., *(abs(v) for contrast in contrasts.values() if contrast for v in contrast)])
    forest.set_xlim(-1.10*extent, 1.10*extent)
    forest.set_xlabel("Difference of capped-time IQMs (s)", color=INK, fontsize=9, labelpad=9)
    for i,pair in enumerate(PAIRS):
        est = contrasts.get(pair)
        if est is None:
            numbers.text(.04,i,"Unavailable",color=MUTED,va="center",fontsize=9)
            continue
        point, low, high = est
        forest.hlines(i, low, high, color="#235c75", linewidth=2.1)
        forest.vlines([low,high], i-.075, i+.075, color="#235c75", linewidth=1.25)
        forest.plot(point,i,marker="o",color="#163d58",markersize=6)
        numbers.text(.04,i,f"{point:+.1f}  [{low:+.1f}, {high:+.1f}]",
                     va="center",fontsize=9,color=INK)
    numbers.axis("off")
    forest.set_title("B   Extreme combined disturbance", loc="left", color=INK, fontsize=13, pad=15, weight="bold")
    for spine in (*heat.spines.values(), *forest.spines.values()):
        spine.set_visible(False)
    forest.spines["bottom"].set_visible(True)
    forest.spines["bottom"].set_color("#a5b2b9")

    from matplotlib.cm import ScalarMappable
    bar = fig.add_axes([.112,.133,.20,.014])
    fig.colorbar(ScalarMappable(norm=Normalize(0,1), cmap=cmap), cax=bar, orientation="horizontal",
                 ticks=[0,.5,1], format=PercentFormatter(1))
    bar.tick_params(length=2, labelsize=8, colors=MUTED)
    bar.set_title("Completion rate", loc="left", fontsize=9, color=MUTED, pad=4)
    fig.text(.112,.927,"Wing inspection under simulated disturbances",fontsize=18,
             weight="bold",color=INK)
    fig.text(.112,.867,"Seven frozen methods  ·  Two routes  ·  Eight paired scenarios per condition",
             fontsize=11,color=MUTED)
    fig.text(.333,.135,"Cells: successes / recorded.\nHatching: fewer than 8 recorded.",
             va="center",color=MUTED,fontsize=8.5,linespacing=1.4)
    fig.text(.595,.138,"Points and bars: paired differences and 95% stratified bootstrap intervals.\n"
                       "Negative values favor the first method. Business failures count as 135 s.",
             va="center",color=MUTED,fontsize=8.5,linespacing=1.4)
    output = directory / "robustness.png"
    fig.savefig(output, dpi=190, facecolor="white")
    fig.clear()
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1] /
                        "evidence/milestone3-final")
    print(render(parser.parse_args().dir))
