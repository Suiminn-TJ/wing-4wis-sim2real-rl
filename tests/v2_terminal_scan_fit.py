"""Offline marker/P5 cloud alignment diagnostic. Only scoring reads native poses."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def cloud_frame(file):
    with np.load(file, allow_pickle=False) as d:
        pos = d["public_xyyaw"]
        pitch, roll = d["pitch_roll"]
        cy, cp, cr = np.cos([pos[2], pitch, roll])
        sy, sp, sr = np.sin([pos[2], pitch, roll])
        matrix = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                           [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                           [-sp, cp*sr, cp*cr]])
        points = d["xyz"].astype(float)
        points = points[np.isfinite(points).all(axis=1)]
        points[:, 2] += .20  # calibrated LiDAR height above body origin
        points = points@matrix.T
        points[:, :2] += pos[:2]
        return float(d["stamp"]), pos, points


def downsample(points, spacing):
    # Centroids per voxel; no map geometry or simulator object identity.
    _, inverse, counts = np.unique(np.floor(points/spacing).astype(int), axis=0,
                                   return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(inverse, weights=points[:, j])/counts for j in range(3)])


def build_atlas(frames):
    cloud = downsample(np.concatenate([f[2] for f in frames]), .025)
    tree = cKDTree(cloud[:, :2])
    distance, ix = tree.query(cloud[:, :2], k=20)
    nearby = cloud[ix]
    mean = nearby.mean(axis=1)
    delta = nearby-mean[:, None, :]
    values, basis = np.linalg.eigh(np.einsum("nki,nkj->nij", delta, delta)/len(ix[0]))
    normals = basis[:, :, 0]
    keep = (distance[:, -1] <= .23) & (values[:, 1] >= .0001) & (values[:, 0] <= .00015)
    return cKDTree(mean[keep, :2]), mean[keep], normals[keep]


def register(frame, atlas, bias, *, fix_heading=False):
    _, pos, body = frame
    tree, planes, normals = atlas
    cloud = downsample(body, .055)
    t = np.array([*bias, 0.])
    angle = 0.
    for step in range(28):
        cy, sy = np.cos(angle), np.sin(angle)
        rot = np.array([[cy, -sy], [sy, cy]])
        radius = (cloud[:, :2]-pos[:2]) @ rot.T
        q = cloud.copy()
        q[:, :2] = radius + pos[:2]
        q += t
        dist, ix = tree.query(q[:, :2])
        keep = dist <= .085
        if keep.sum() < 100:
            return None
        n = normals[ix[keep]]
        resid = np.einsum("ij,ij->i", n, q[keep]-planes[ix[keep]])
        j = np.column_stack([n, n[:, 1]*radius[keep, 0]-n[:, 0]*radius[keep, 1]])
        weight = np.sqrt(np.minimum(1., .008/np.maximum(np.abs(resid), 1.e-10)))
        design = weight[:, None]*(j[:, :3] if fix_heading else j)
        inc, _, _, sv = np.linalg.lstsq(design, -resid*weight, rcond=None)
        inc[:2] = np.clip(inc[:2], -.05, .05)
        t += inc[:3]
        if not fix_heading:
            angle += np.clip(inc[3], -.02, .02)
        if np.linalg.norm(inc) < .0001:
            break
    return dict(xy=(pos[:2]+t[:2]).tolist(), yaw_correction_deg=float(np.degrees(angle)),
                samples=len(q), capped_plane_cost_mm=float(1000*(np.minimum(np.abs(resid), .024).sum() + .024*(len(q)-len(resid)))/len(q)),
                condition=float(sv[0]/sv[-1]), matched=int(keep.sum()),
                median_plane_residual_mm=float(1000*np.median(np.abs(resid))))


def native_positions(folder, label):
    file = folder / f"{label}-native.csv"
    if not file.is_file():
        file, = (folder / label).glob("engine-*/contacts.csv")
    with file.open() as stream:
        return {int(r["sim_ns"]): np.array([float(r["x"]), float(r["y"])]) for r in csv.DictReader(stream)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--challenge", action="store_true", help="aggregate eight public scans and test the 150 mm capture range")
    p.add_argument("--production", action="store_true", help="score the candidate correction and abstention decisions")
    p.add_argument("--multiview", action="store_true", help="compare an altitude-aligned map of public, marker-fresh viewpoints")
    p.add_argument("--candidate", action="store_true", help="use the actual two-map acceptance and conflict veto")
    opts = p.parse_args()
    folder = opts.folder
    p1 = [cloud_frame(f) for f in sorted(folder.glob("p1-*.npz"))]
    p5 = [cloud_frame(f) for f in sorted(folder.glob("p5-*.npz"))]
    if not p1 or not p5:
        raise RuntimeError("missing timestamped real scans")
    atlas = build_atlas(p1)
    native = native_positions(folder, "p5")  # exclusively for independent table, never passed to fit
    results = []
    if opts.production:
        from gate_b.terminal_localization import build_atlas as runtime_atlas, position_fix
        stationary = [f[2] for f in p1]
        runtime = runtime_atlas(stationary)
        from gate_b.terminal_localization import multiview_atlas, choose_fix
        if opts.multiview or opts.candidate:
            views = [cloud_frame(path)[2] for path in sorted(folder.glob("view-*.npz"))]
            multiple = multiview_atlas(stationary, views)
            if opts.multiview:
                runtime = multiple
        for window in (p5[:4], p5[-4:]):
            if len(window) < 4:
                raise ValueError("need two four-frame terminal windows")
            stamp, pos, _ = window[-1]
            truth = native[round(stamp*1e9)]
            for offset in ((0.,0.),(.10,0.),(-.10,0.),(0.,.10),(0.,-.10),(.12,-.09)):
                bias = np.array([*offset,0.])
                frames = [f[2]+bias for f in window]
                fix = position_fix(frames, pos+bias, runtime)
                if opts.candidate:
                    fix = choose_fix(fix, position_fix(frames, pos+bias, multiple))
                prior = pos[:2]+bias[:2]
                results.append(dict(t=stamp,bias=list(offset),
                    prior_mm=float(1000*np.linalg.norm(prior-truth)),
                    after_mm=None if fix is None else float(1000*np.linalg.norm(prior+fix[0]-truth)),
                    spread_mm=None if fix is None else 1000*fix[1]))
        name = "candidate-fixes.json" if opts.candidate else ("multiview-fixes.json" if opts.multiview else "production-fixes.json")
        (folder/name).write_text(json.dumps(results,indent=2)+"\n")
        errors=[r["after_mm"] for r in results if r["after_mm"] is not None]
        print("accepted",len(errors),"of",len(results),"maximum mm",max(errors,default=None))
        return
    if opts.challenge:
        from itertools import product
        # Nine candidate poses per search, centered on a perturbed wheel estimate.
        # A cached 5x5 lattice gives exactly the same fits to overlapping searches.
        frame = (*p5[-1][:2], np.concatenate([f[2] for f in p5]))
        true = native[round(frame[0]*1e9)]
        for fixed in [True, False]:
            candidates = {ij: register(frame, atlas, (.15*ij[0], .15*ij[1]), fix_heading=fixed)
                          for ij in product(range(-2,3), repeat=2)}
            for ix, iy in product(range(-1,2), repeat=2):
                fits = [candidates[ix+dx, iy+dy] for dx, dy in product(range(-1,2), repeat=2)
                        if candidates[ix+dx, iy+dy]]
                for key in ("median_plane_residual_mm", "capped_plane_cost_mm"):
                    best = min(fits, key=lambda fit: fit[key])
                    results.append(dict(fix_heading=fixed, selection=key, xy_bias_m=[.15*ix,.15*iy],
                                        after_mm=float(1000*np.linalg.norm(best["xy"]-true)), **best))
        (folder/"cloud-pose-multistart.json").write_text(json.dumps(dict(
            P1_frames=len(p1), P5_frames=len(p5), stamp=frame[0], valid_atlas_planes=len(atlas[1]),
            rows=results),indent=2)+"\n")
        for fixed in (True, False):
            for key in ("median_plane_residual_mm", "capped_plane_cost_mm"):
                err=[r["after_mm"] for r in results if r["fix_heading"]==fixed and r["selection"]==key]
                print(fixed, key, np.round(np.percentile(err, [0,50,100]), 2).tolist())
        return
    for frame in p5:
        stamp, pos, cloud = frame
        true = native[round(stamp*1e9)]
        for offset in ((0., 0.), (.10, 0.), (-.10, 0.), (0., .10), (0., -.10)):
            result = register(frame, atlas, offset)
            result = {} if result is None else result
            if "xy" in result:
                result["after_mm"] = float(1000*np.linalg.norm(result["xy"]-true))
            result.update(stamp=stamp, pose_bias_m=offset,
                          before_mm=float(1000*np.linalg.norm(pos[:2]+offset-true)))
            results.append(result)
    data = dict(P1_frames=len(p1), P5_frames=len(p5), valid_atlas_planes=len(atlas[1]), rows=results)
    (folder/"cloud-pose-pilot.json").write_text(json.dumps(data, indent=2)+"\n")
    solved = [r for r in results if "after_mm" in r]
    print(len(p1), len(p5), len(atlas[1]), len(solved), "solved of", len(results))
    if solved:
        print([(r["pose_bias_m"], round(r["before_mm"],1), round(r["after_mm"],1),
                round(r["median_plane_residual_mm"],1), round(r["condition"],1)) for r in solved[:5]])


if __name__ == "__main__":
    main()
