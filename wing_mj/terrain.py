"""Exact, rigid, nonconvex C919 contact triangles within the mission footprint."""
from functools import lru_cache
import xml.etree.ElementTree as ET

import numpy as np
from gate_scene.geometry import WingSurface, entry, route


@lru_cache(maxsize=1)
def source_surface():
    return WingSurface()


@lru_cache(maxsize=128)
def crop(angle,tile=None):
    points = np.array([entry(angle), *route(angle)])
    skin = source_surface()
    # Include complete original facets whose AABB intersects the entire route box.
    # Keep upper and underside facets. Do not convexify the aircraft or close the edge.
    lo, hi = points.min(axis=0)-1.25, points.max(axis=0)+1.25
    if tile is not None:
        # 1m static buckets with a 0.55m guard beyond the bucket boundary.
        lo,hi=np.array(tile)-.55,np.array(tile)+1.55
    selection = np.all(skin.lo <= hi, axis=1) & np.all(skin.hi >= lo, axis=1)
    tri = skin.tri[selection]
    nondegenerate = np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>1e-10
    tri = tri[nondegenerate]
    vertices, inverse = np.unique(tri.reshape(-1,3), axis=0, return_inverse=True)
    # Some joined CAD parts repeat facets. A physical triangle occurs once.
    faces = inverse.reshape(-1,3)
    _, unique = np.unique(np.sort(faces,axis=1), axis=0, return_index=True)
    return vertices, faces[np.sort(unique)]


def add_skin(world, angle, contact,tile=None):
    points, faces = crop(angle,tile)
    flex = ET.SubElement(world, "flexcomp", name="skin", type="direct", dim="2", rigid="true",
                         radius="0.00001", point=" ".join(format(v,'.15g') for v in points.flat),
                         element=" ".join(map(str,faces.flat)))
    ET.SubElement(flex, "contact", selfcollide="none", contype="1",
                  conaffinity="2", **contact)
