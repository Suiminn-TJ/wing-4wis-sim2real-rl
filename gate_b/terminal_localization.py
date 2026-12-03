"""Marker-anchored registration of onboard LiDAR scans at the tagless terminal."""
from itertools import product
import math

import numpy as np

from .scan import LIDAR_Z


class PlanarIndex:
    """Exact XY neighbours in the existing training or ROS Python environment."""
    def __init__(self, xy):
        self.origin = np.asarray(xy[0], dtype=float)
        local = np.ascontiguousarray(xy-self.origin, dtype=np.float32)
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            import cv2
            self.tree = cv2.flann_Index(local, dict(algorithm=1, trees=1))
            self.flann = True
        else:
            self.tree = cKDTree(local)
            self.flann = False

    def query(self, xy, k=1):
        local = np.ascontiguousarray(xy-self.origin, dtype=np.float32)
        if self.flann:
            ix, d2 = self.tree.knnSearch(local, k, params=dict(checks=-1))
            if k == 1:
                ix, d2 = ix[:, 0], d2[:, 0]
            return np.sqrt(d2), ix
        return self.tree.query(local, k=k)


def public_cloud(xyz, pose, pitch, roll):
    cy, cp, cr = np.cos([pose[2], pitch, roll])
    sy, sp, sr = np.sin([pose[2], pitch, roll])
    matrix = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                       [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                       [-sp, cp*sr, cp*cr]])
    points = np.asarray(xyz, dtype=float)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 100:
        return None
    points[:, 2] += LIDAR_Z
    cloud = points @ matrix.T
    cloud[:, :2] += pose[:2]
    return cloud


def voxel_means(points, size):
    _, ix, n = np.unique(np.floor(points/size).astype(int), axis=0, return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(ix, weights=points[:, j])/n for j in range(3)])


def build_atlas(frames):
    cloud = voxel_means(np.concatenate(frames), .025)
    if len(cloud) < 100:
        return None
    distances, ix = PlanarIndex(cloud[:, :2]).query(cloud[:, :2], 20)
    nearby = cloud[ix]
    mean = nearby.mean(axis=1)
    centered = nearby - mean[:, None]
    variances, basis = np.linalg.eigh(np.einsum("nki,nkj->nij", centered, centered)/20.)
    good = (distances[:, -1] <= .23) & (variances[:, 1] >= .0001) & (variances[:, 0] <= .00015)
    if good.sum() < 100:
        return None
    return PlanarIndex(mean[good, :2]), mean[good], basis[good, :, 0]


def multiview_atlas(marker, views):
    """Align unknown height independently at each marker-anchored viewpoint."""
    if len(views) < 3 or not marker:
        return None
    reference = voxel_means(np.concatenate(marker), .025)
    tree = PlanarIndex(reference[:, :2])
    aligned = []
    for scan in views:
        distance, ix = tree.query(scan[:, :2])
        covered = distance <= .050
        if covered.sum() < 100:
            continue
        dz = reference[ix[covered], 2] - scan[covered, 2]
        offset = np.median(dz)
        if np.median(np.abs(dz-offset)) <= .025:
            frame = scan.copy()
            frame[:, 2] += offset
            aligned.append(frame)
    return build_atlas([*marker, *aligned]) if len(aligned) >= 3 else None


def choose_fix(single, multi):
    # An added view may promote a fix only when independent search origins
    # agree within the scanner's 8 mm range-noise scale. Retain the broad
    # single-view veto if the two geometric explanations contradict.
    if multi is None or multi[1] > .008:
        return single
    if single is not None and np.linalg.norm(multi[0]-single[0]) > .025+single[1]+multi[1]:
        return None
    return multi


def hypothesis(cloud, origin, atlas, initial):
    tree, planes, normals = atlas
    translation = np.array([*initial, 0.])
    angle = 0.
    for _ in range(28):
        c, s = math.cos(angle), math.sin(angle)
        radii = (cloud[:, :2]-origin) @ np.array(((c, s), (-s, c)))
        q = cloud.copy()
        q[:, :2] = radii + origin
        q += translation
        distance, ix = tree.query(q[:, :2])
        matched = distance <= .085
        if matched.sum() < 100:
            return None
        n, r = normals[ix[matched]], radii[matched]
        residual = np.sum(n*(q[matched]-planes[ix[matched]]), axis=1)
        jac = np.column_stack((n, n[:, 1]*r[:, 0]-n[:, 0]*r[:, 1]))
        scale = np.sqrt(np.minimum(1., .008/np.maximum(np.abs(residual), 1e-12)))
        delta, _, rank, sv = np.linalg.lstsq(jac * scale[:, None], -scale*residual, rcond=None)
        if rank != 4 or sv[-1] <= 0 or sv[0]/sv[-1] > 200.:
            return None
        translation[:2] += np.clip(delta[:2], -.05, .05)
        translation[2] += delta[2]
        angle += np.clip(delta[3], -.02, .02)
        if np.linalg.norm(delta) < .0001:
            break
    if np.linalg.norm(translation[:2]) > .22 or abs(angle) > math.radians(3.):
        return None
    return translation[:2], float(np.median(np.abs(residual))), int(matched.sum())


def position_fix(frames, pose, atlas):
    """Return a supported correction and dispersion, or abstain on ambiguous matches."""
    if atlas is None:
        return None
    cloud = voxel_means(np.concatenate(frames), .055)
    if len(cloud) < 100:
        return None
    origin = np.asarray(pose[:2])
    fits = [q for start in product((-.15, 0., .15), repeat=2)
            if (q := hypothesis(cloud, origin, atlas, start)) is not None]
    return consensus(fits)


def consensus(fits):
    if len(fits) < 5:
        return None
    # Surface residual cannot discriminate between two distant parts of a
    # wing. Include competitive basins on common support instead of choosing
    # the single smallest residual. 8 mm is the public scanner noise scale.
    coverage = max(q[2] for q in fits)
    good = np.array([q[0] for q in fits if q[1] <= .008 and q[2] >= .9*coverage])
    if len(good) < 5:
        return None
    center = np.median(good, axis=0)
    spread = float(np.linalg.norm(good-center, axis=1).max())
    return (center, spread) if spread <= .025 else None


class EndpointLocalization:
    def __init__(self):
        self.marker = []
        self.views = []
        self.view_xy = []
        self.multi_atlas = None
        self.terminal = []
        self.atlas = None
        self.last_stamp = -math.inf
        self.last_fit = -math.inf
        self.fix_pose = None
        self.spread = math.inf
        self.rejected = 0
        self.accepted = 0

    def sample(self, stamp, xyz, pose, imu, *, leg, goal, marker_fresh, stopped):
        if stamp <= self.last_stamp or pose is None or imu is None:
            return None
        if stamp - self.last_stamp > .25:
            self.terminal.clear()
        self.last_stamp = stamp
        distance = math.dist(pose[:2], goal)
        if leg in (0, 1) and marker_fresh:
            at_marker = leg == 0 and distance <= .055
            new_view = (len(self.views) < 32 and
                        all(math.dist(old, pose[:2]) >= .060 for old in self.view_xy))
            if at_marker or new_view:
                cloud = public_cloud(xyz, pose, *imu[1:])
                if cloud is not None:
                    if at_marker:
                        self.marker = (self.marker + [cloud])[-8:]
                    if new_view:
                        self.views.append(cloud)
                        self.view_xy.append(tuple(pose[:2]))
            return None
        if leg != 4 or distance > .10 or not stopped:
            self.terminal.clear()
            return None
        if len(self.marker) < 4:
            return None
        if (self.fix_pose is not None and stamp-self.last_fit <= .80
                and math.dist(self.fix_pose, pose[:2]) <= .010):
            return None
        cloud = public_cloud(xyz, pose, *imu[1:])
        if cloud is None:
            return None
        self.terminal = (self.terminal + [cloud])[-4:]
        if len(self.terminal) < 4 or stamp-self.last_fit < .50:
            return None
        self.last_fit = stamp
        if self.atlas is None:
            self.atlas = build_atlas(self.marker)
            self.multi_atlas = multiview_atlas(self.marker, self.views)
        single = position_fix(self.terminal, pose, self.atlas)
        multi = position_fix(self.terminal, pose, self.multi_atlas)
        fix = choose_fix(single, multi)
        self.terminal.clear()
        if fix is None:
            self.fix_pose = None
            self.rejected += 1
            return None
        shift, self.spread = fix
        self.fix_pose = np.asarray(pose[:2])+shift
        self.accepted += 1
        return shift

    def ready(self, now, xy, goal):
        # A pose fix only authorizes the release at the observed location.
        # The native business scorer independently retains its 50 mm limit.
        return (self.fix_pose is not None and 0 <= now-self.last_fit <= 1.05
                and math.dist(xy, self.fix_pose) <= .010
                and math.dist(xy, goal)+self.spread <= .030)
