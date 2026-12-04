"""Vector-first publication figures for the final native benchmark."""

import math

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import numpy as np

from .final_eval import METHODS, RL
from .final_report import METRICS, SLUGS, tag
from .report import COLORS as MODE_COLORS
from .route import CONDITIONS, FAMILIES, heldout_fixture

PALETTE = dict(zip(METHODS, ("#3f4754", "#d55e00", "#56b4e9", "#009e73",
                            "#b07d06", "#b66096", "#666e9f", "#0063a8"), strict=True))
SHORT = dict(zip(METHODS, ("M1 only", "M1 shuffle", "M2 only", "B2", "M1 direct", "B3", "B4", "V4-PPO"), strict=True))
DISTURBANCE = ("Nominal", "Low friction", "Slow steer", "Combined")
RADAR = ("Completion", "Clearance", "Path tracking", "Pose", "Efficiency", "Actuation", "Latency")
INK = "#243246"
GRID = "#dce3ea"
PPO = PALETTE[RL]


def panel(ax, mark, title):
    ax.set_title(f"{mark}   {title}", loc="left", fontsize=10, weight="semibold")

def save(fig, directory, name):
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def index(absolute):
    return {(r["method"], r["metric"]): r["point"] for r in absolute if r["scope"] == "W1–W5"}


def overview(directory, absolute, scores):
    points = index(absolute)
    fig = plt.figure(figsize=(11.4, 5.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, .10], width_ratios=[1.02, 1])
    a = fig.add_subplot(grid[0, 0], projection="polar")
    b = fig.add_subplot(grid[0, 1])
    footer = fig.add_subplot(grid[1, :])
    footer.axis("off")
    theta = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    a.set_theta_direction(-1)
    a.set_theta_offset(np.pi / 2)
    a.set_xticks(theta, RADAR, fontsize=8)
    a.tick_params(axis="x", pad=9)
    a.set_ylim(0, 110)
    a.set_yticks([25, 50, 75, 100], ["25", "50", "75", "100"], fontsize=6, color="#526578")
    a.set_rlabel_position(22)
    a.grid(color=GRID, lw=.55)
    a.spines["polar"].set_color(GRID)
    for method, profile in scores.items():
        a.plot(np.r_[theta, theta[0]], np.r_[profile, profile[0]], color=PALETTE[method],
               lw=2 if method == RL else 1.0, ls="-" if method == RL else (0, (4, 2)), alpha=.86)
        if method == RL:
            a.fill(np.r_[theta, theta[0]], np.r_[profile, profile[0]], color=PPO, alpha=.07)
    panel(a, "a", "Seven normalized dimensions")

    time = np.asarray([points[m, "capped_s"] for m in METHODS])
    gap = np.asarray([points[m, "min_clearance_m"] for m in METHODS])
    radius = np.asarray([scores[m][[2, 3]].mean() for m in METHODS])
    nondominated = [i for i, (t, g) in enumerate(zip(time, gap))
                    if not any((time <= t) & (gap >= g) & ((time < t) | (gap > g)))]
    frontier = sorted(nondominated, key=lambda i: time[i])
    b.plot(time[frontier], gap[frontier], c="#65778c", ls="--", lw=1., zorder=1, label="Time–clearance front")
    offsets = ((6, 6), (4, -13), (6, 7), (-5, 12), (-47, 6), (9, -17), (47, 24), (49, -6))
    for i, method in enumerate(METHODS):
        hollow = method in ("Mode-1-Only", "B3")
        b.scatter(time[i], gap[i], s=32 + 1.42 * radius[i], lw=1.,
                  facecolors="none" if hollow else PALETTE[method],
                  edgecolors=PALETTE[method] if hollow else "white", zorder=4 if hollow else 3)
        leader = (dict(arrowstyle="-", color=PALETTE[method], lw=.55, shrinkB=3.)
                  if method in ("B4", RL) else None)
        b.annotate(SHORT[method], (time[i], gap[i]), xytext=offsets[i], textcoords="offset points",
                   fontsize=7.4, color=PALETTE[method], arrowprops=leader)
    b.axhline(50, color="#ac3030", lw=.9, alpha=.78)
    b.set(title="", xlabel="Capped IQM time (s)", ylabel="Minimum native clearance (mm)", ylim=(48, max(gap) + 6.5),
          xlim=(max(0, min(time) - 13), max(time) + 18))
    b.grid(axis="y", zorder=0)
    b.legend(loc="lower right", fontsize=7.1)
    b.text(.96, .91, "Marker area encodes path and pose score", transform=b.transAxes, color="#526578",
           fontsize=7.6, ha="right")
    panel(b, "b", "Time–clearance Pareto comparison")
    footer.legend(handles=[Line2D([], [], color=PALETTE[m], lw=1.9, label=SHORT[m]) for m in METHODS],
                  loc="center", ncols=8, columnspacing=1.05, fontsize=8)
    save(fig, directory, SLUGS[0])


def forest(directory, effects):
    wanted = ("capped_s", "finish", "cte_rms_m", "yaw_rms_deg")
    records = {(r["metric"], r["method"]): r for r in effects if r["scope"] == "W1–W5"}
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 6.75), layout="constrained")
    for i, (key, ax) in enumerate(zip(wanted, axes.ravel(), strict=True)):
        title, _, _, unit, higher = METRICS[key]
        unit = "percentage points" if key == "finish" else unit
        ax.axvline(0, color="#60778a", ls="--", lw=.85, zorder=0)
        y = np.arange(len(METHODS) - 1)
        finite = [records[key, m] for m in METHODS[:-1]]
        lo = min(0., *(r["lo"] for r in finite))
        hi = max(0., *(r["hi"] for r in finite))
        padding = max(.04, (hi - lo) * .10)
        ax.set_xlim(lo - padding, hi + padding)
        for j, (m, row) in enumerate(zip(METHODS[:-1], finite, strict=True)):
            significant = row["lo"] > 0 or row["hi"] < 0
            ax.hlines(j, row["lo"], row["hi"], color=PALETTE[m], lw=1.25, zorder=2)
            ax.vlines((row["lo"], row["hi"]), j-.067, j+.067, color=PALETTE[m], lw=.95, zorder=2)
            ax.plot(row["point"], j, marker="o", ms=5.7, c=PALETTE[m],
                    mfc=PALETTE[m] if significant else "white", zorder=3)
        ax.set_yticks(y, [SHORT[m] for m in METHODS[:-1]], fontsize=8)
        ax.set_ylim(len(y)-.35, -.65)
        direction = "Positive" if higher else "Negative"
        ax.set_xlabel(f"V4-PPO minus baseline ({unit})\n{direction} favors PPO")
        ax.grid(axis="y", lw=.45)
        panel(ax, chr(97+i), title)
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="", c=INK, label="95% CI excludes zero"),
                        Line2D([], [], marker="o", mfc="white", linestyle="", c=INK, label="95% CI includes zero")],
               loc="outside lower center", ncols=2, fontsize=8)
    save(fig, directory, SLUGS[1])


def heatmap(directory, cohorts):
    table = {(r["family"], r["condition"], r["method"]): r for r in cohorts}
    fig, axes = plt.subplots(2, 4, figsize=(13.3, 7.65), layout="constrained")
    norm = Normalize(0, 100)
    cmap = plt.get_cmap("cividis")
    for i, (method, ax) in enumerate(zip(METHODS, axes.ravel(), strict=True)):
        block = [[table[f, d, method] for d in CONDITIONS] for f in FAMILIES]
        values = np.array([[100 * row["finish"] / row["n"] for row in line] for line in block])
        ax.pcolormesh(np.arange(5) - .5, np.arange(6) - .5, values,
                      cmap=cmap, norm=norm, shading="flat", rasterized=False)
        ax.invert_yaxis()
        for y, line in enumerate(block):
            for x, row in enumerate(line):
                rgba = cmap(norm(values[y, x]))
                luma = sum(c * w for c, w in zip(rgba[:3], (.2126, .7152, .0722)))
                fore = "white" if luma < .49 else "#111821"
                ax.text(x, y-.105, f"{values[y,x]:.0f}%", color=fore, ha="center", va="center", fontsize=8.1,
                        weight="semibold")
                ax.text(x, y+.19, f"{row['capped_iqm_s']:.0f} s", color=fore, ha="center", va="center", fontsize=6.7)
        ax.set_xticks(range(4), ["Nom.", "Fric.", "Steer", "Comb."], fontsize=7.4)
        ax.set_yticks(range(5), FAMILIES, fontsize=8)
        ax.tick_params(length=0)
        ax.set_title(f"{chr(97+i)}   {SHORT[method]}", loc="left", color=PALETTE[method], weight="bold")
    colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                            ax=axes[:, -1], shrink=.98, pad=.025, label="Finish rate (%)")
    colorbar.solids.set_rasterized(False)
    fig.supxlabel("Each cell shows finish rate and capped IQM time. Fric. = low friction. Comb. = combined.", fontsize=8.7)
    save(fig, directory, SLUGS[2])


def distributions(directory, rows):
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.35), layout="constrained")
    specs = (("cte_rms_m", 1000, "Path tracking", "Cross-track RMS (mm)", 20),
             ("yaw_rms_deg", 1, "Pose tracking", "Heading RMS (deg)", .5),
             ("terminal_position_m", 1000, "Stopping position", "Terminal position error (mm)", 25),
             ("min_clearance_m", 1000, "Native safety", "Minimum clearance (mm)", None))
    rng = np.random.default_rng(95)
    for i, ((metric, unit, title, ylabel, threshold), ax) in enumerate(zip(specs, axes.ravel(), strict=True)):
        if threshold:
            ax.set_yscale("symlog", linthresh=threshold)
        for j, method in enumerate(METHODS):
            values = unit * np.array([r[metric] for r in rows if r["family"] != "D" and r["method"] == method])
            if threshold:
                transform = ax.yaxis.get_transform()
                coords = transform.transform(values)
            else:
                coords = values
            if np.ptp(coords) > 1e-6:
                violin = ax.violinplot(coords, [j], widths=.80, showextrema=False, points=100)
                for v in violin["bodies"]:
                    if threshold:
                        for path in v.get_paths():
                            path.vertices[:, 1] = transform.inverted().transform(path.vertices[:, 1])
                    v.set_facecolor(PALETTE[method])
                    v.set_alpha(.23)
            ax.scatter(j + rng.uniform(-.22, .22, len(values)), values, s=3., c=PALETTE[method], alpha=.16,
                       edgecolors="none", zorder=2)
            p25, median, p75 = np.percentile(values, [25, 50, 75])
            ax.plot([j, j], [p25, p75], color=PALETTE[method], lw=3., solid_capstyle="round", zorder=4)
            ax.scatter(j, median, marker="_", c=INK, linewidths=1.0, s=49, zorder=5)
        if not threshold:
            for y, color, style, label in ((50, "#a31828", "-", "50 mm floor"), (70, "#637488", "--", "70 mm target")):
                ax.axhline(y, color=color, ls=style, lw=1.0, label=label)
            ax.legend(loc="upper right", fontsize=7)
            ax.set_ylim(bottom=47)
        ax.set_xlim(-.52, 7.55)
        ax.set_xticks(range(8), [SHORT[m] for m in METHODS], rotation=32, ha="right", fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", lw=.55, zorder=0)
        panel(ax, chr(97+i), title)
    save(fig, directory, SLUGS[3])


def hardware(directory, absolute):
    points = index(absolute)
    specs = (
        ("Steering tracking", "raw_steering_jump_deg", "steering_excess_s", "Raw jump (deg)", "Tracking excess (s)"),
        ("Mode switching", "effective_switches", "ineffective_switches", "Effective switches / run", "Ineffective / run"),
        ("Maneuvering", "reversals", "travelled_m", "Reversals / run", "Distance (m / run)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.45), layout="constrained")
    x = np.arange(8)
    color = [PALETTE[m] for m in METHODS]
    for i, ((title, key1, key2, label1, label2), ax) in enumerate(zip(specs, axes, strict=True)):
        right = ax.twinx()
        left_values = [points[m, key1] or 0. for m in METHODS]
        right_values = [points[m, key2] or 0. for m in METHODS]
        ax.bar(x-.19, left_values, width=.32, color=color, alpha=.95)
        right.bar(x+.19, right_values, width=.32, color="white", edgecolor=color, hatch="///", linewidth=.85)
        ax.set_xticks(x, [SHORT[m] for m in METHODS], rotation=35, ha="right", fontsize=7)
        ax.set_ylabel(label1)
        right.set_ylabel(label2, labelpad=5)
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(1., max(left_values) * 1.18))
        right.set_ylim(0, max(1., max(right_values) * 1.24))
        for j, method in enumerate(METHODS):
            if points[method, key1] is None:
                ax.text(j-.19, ax.get_ylim()[1]*.04, "NA", ha="center", fontsize=6.7)
        ax.legend(handles=[Patch(facecolor=INK, label="Left axis"),
                           Patch(facecolor="white", edgecolor=INK, hatch="///", label="Right axis")],
                  loc="upper left", ncols=2, fontsize=6.5)
        panel(ax, chr(97+i), title)
    save(fig, directory, SLUGS[4])


def trace(folder, r):
    name = tag(r["family"], r["seed"], r["condition"], r["method"], r["fit_seed"]) + ".csv"
    return np.genfromtxt(folder / name, delimiter=",", names=True, dtype=None, encoding="utf-8")


def route_panel(ax, r, data, fixture, letter):
    ax.add_collection(LineCollection(fixture.deck, colors="#b33b43", linewidths=1.0, zorder=1))
    for obstacle in fixture.obstacles:
        ax.add_patch(Polygon(obstacle, closed=True, color="#697786", alpha=.92))
    ax.plot(*fixture.knots[:, :2].T, color="#8293a4", ls=":", linewidth=.8, zorder=2)
    preview = fixture.sample(np.linspace(0, fixture.station[-1], 18))
    ax.quiver(preview[:, 0], preview[:, 1], .115*np.cos(preview[:, 2]), .115*np.sin(preview[:, 2]),
              width=.003, angles="xy", scale_units="xy", scale=1, color="#8293a4", zorder=2)
    xy = np.c_[data["x_m"], data["y_m"]]
    mode = data["confirmed_mode"]
    colors = [MODE_COLORS.get(k, "#4b596b") for k in mode[1:]]
    ax.add_collection(LineCollection(np.stack((xy[:-1], xy[1:]), axis=1), colors=colors,
                                     linewidths=1.75, zorder=4))
    ax.scatter(*xy[0], marker="o", facecolor=INK, s=14, edgecolors="white", linewidth=.55, zorder=5)
    ax.scatter(*fixture.knots[-1, :2], marker="x", c="#a73726", s=23, zorder=5)
    changes = np.flatnonzero(np.diff(mode)) + 1
    for k in changes:
        ax.scatter(*xy[k], marker="D", facecolor=MODE_COLORS.get(mode[k], "#4b596b"),
                   edgecolors="white", linewidth=.50, s=15, zorder=6)
    spin = np.flatnonzero(mode == 3)
    for segment in np.split(spin, np.flatnonzero(np.diff(spin) > 1) + 1):
        if len(segment) < 2:
            continue
        angle = data["yaw_rad"][segment]
        center = xy[segment].mean(axis=0)
        arc = center + .13 * np.c_[np.cos(angle), np.sin(angle)]
        ax.plot(*arc.T, c=MODE_COLORS[3], linewidth=1.1, zorder=6)
    ax.autoscale()
    ax.set_aspect("equal")
    extent = np.reshape(fixture.deck, (-1, 2))
    ax.set_xlim(extent[:, 0].min()-.15, extent[:, 0].max()+.15)
    ax.set_ylim(extent[:, 1].min()-.15, extent[:, 1].max()+.15)
    ax.grid(lw=.45, zorder=0)
    ax.set(xlabel="x (m)", ylabel="y (m)")
    elapsed = r["elapsed_s"]
    suffix = "finish" if r["finish"] else r["outcome"].replace("_", " ")
    panel(ax, letter, f"{r['family']} · {SHORT[r['method']]}    {elapsed:.2f} s | {r['reversals']} reversals | {suffix}")


def hero(directory, assets, chosen):
    fig = plt.figure(figsize=(12.0, 13.0), layout="constrained")
    g = fig.add_gridspec(6, 2, height_ratios=[1.8, 1.6, .95, .95, .95, .36])
    plotted = {}
    for j, family in enumerate(("W4", "W5")):
        for i, r in enumerate(chosen[family]):
            plotted[family, i] = data = trace(assets, r)
            ax = fig.add_subplot(g[j, i])
            route_panel(ax, r, data, heldout_fixture(family, r["seed"]), chr(97+2*j+i))
    left, right = plotted["W4", 0], plotted["W4", 1]
    translating = heldout_fixture("W4", chosen["W4"][0]["seed"]).travel > 0
    t = right["time_s"]
    cuts = np.r_[0, np.flatnonzero(np.diff(right["confirmed_mode"]))+1, len(t)]
    start = None
    for i, (column, factor, label) in enumerate((
            ("decoupling_rad", 180/math.pi, "Desired decoupling (deg)"),
            ("cross_track_m", 1000., "Cross-track error (mm)"),
            ("clearance_m", 1000., "Native clearance (mm)"))):
        ax = fig.add_subplot(g[2+i, :], sharex=start)
        if start is None:
            start = ax
            panel(ax, "e", "W4 synchronized telemetry")
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            ax.axvspan(0. if lo == 0 else t[lo-1], t[hi-1],
                       color=MODE_COLORS.get(right["confirmed_mode"][lo], "#a0a8ad"), alpha=.12, lw=0)
        lookup = lambda data: (np.where(translating[data["leg"]], data[column], np.nan)
                               if i == 0 else data[column])
        ax.plot(left["time_s"], np.abs(lookup(left))*factor, color=PALETTE["Mode-1-Shuffle"], lw=.99,
                label=SHORT["Mode-1-Shuffle"])
        ax.plot(t, np.abs(lookup(right))*factor, color=PPO, lw=1.28, label=SHORT[RL])
        ax.set_ylabel(label)
        ax.grid(axis="y", lw=.50)
        if i == 2:
            ax.axhline(50, color="#aa313d", ls="--", lw=.85)
            ax.set_xlabel("Native simulation time (s)")
        else:
            ax.tick_params(labelbottom=False)
        if i == 0:
            ax.legend(fontsize=8, loc="upper right")
        ax.set_xlim(0, max(t[-1], left["time_s"][-1]) * 1.016)
    footer = fig.add_subplot(g[-1, :])
    footer.axis("off")
    handles = [Line2D([], [], color=c, lw=2, label=f"Mode {m}" if m != 3 else "Mode 3 / spin")
               for m, c in MODE_COLORS.items()]
    handles += [Line2D([], [], color="#b33b43", lw=1, label="Wing edge"),
                Line2D([], [], color="#8293a4", ls=":", label="SE(2) reference"),
                Line2D([], [], color=INK, marker="D", ls="", label="Confirmed switch")]
    footer.legend(handles=handles, loc="center", ncols=7, fontsize=7.5)
    save(fig, directory, SLUGS[5])


def make_figures(assets, directory, absolute, effects, rows, scores, cohorts, examples):
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8.7, "axes.labelsize": 8.6, "axes.titlesize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
        "axes.edgecolor": "#7d8b99", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "grid.color": GRID, "grid.linewidth": .55,
        "legend.frameon": False, "pdf.fonttype": 42, "figure.facecolor": "white",
    }):
        overview(directory, absolute, scores)
        forest(directory, effects)
        heatmap(directory, cohorts)
        distributions(directory, rows)
        hardware(directory, absolute)
        hero(directory, assets, examples)
