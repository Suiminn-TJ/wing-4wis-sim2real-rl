"""Produce the fixed aircraft and the paired collision-only ODE throughput worlds."""
import collections
import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "assets/scene"
AIR = SCENE / "airplane_formation_control"
OUT = ROOT / "evidence/scene"
WING = AIR / "worlds/c919_single.stl"
SPAWN = (-42.0, -94.0, 4.25)
POSE = (-50.0, -100.0, 0.1)
SCALE = 50.0
# Keep every facet touching this swept footprint, plus a margin beyond the centre limits.
REGION = (-43.5, -40.5, -95.5, -92.5)
CENTRES = (-43.0, -41.0, -95.0, -93.0)
FACET = struct.Struct("<12fH")
MAX_COLLAPSE = 0.10  # metres in the map frame

def load_stl(path):
    data = path.read_bytes()
    count, = struct.unpack_from("<I", data, 80)
    if len(data) != 84 + count * FACET.size:
        raise ValueError(f"Invalid binary STL: {path}")
    index, vertices, faces = {}, [], []
    for record in FACET.iter_unpack(memoryview(data)[84:]):
        face = []
        for offset in (3, 6, 9):
            v = record[offset:offset + 3]
            if v not in index:
                index[v] = len(vertices)
                vertices.append(v)
            face.append(index[v])
        faces.append(tuple(face))
    return vertices, faces

def world_vertex(p):
    return tuple(p[i] * SCALE + POSE[i] for i in range(3))

def normal(face, vertices):
    a, b, c = (vertices[i] for i in face)
    x, y, z = (b[i] - a[i] for i in range(3))
    u, v, w = (c[i] - a[i] for i in range(3))
    n = (y*w-z*v, z*u-x*w, x*v-y*u)
    length = math.hypot(*n)
    return tuple(q / length for q in n) if length else (0., 0., 0.)

def dot(a, b):
    return sum(x*y for x, y in zip(a, b))

def overlaps(face, world_vertices):
    x, y, _ = zip(*(world_vertices[i] for i in face))
    x0,x1,y0,y1 = REGION
    return min(x) <= x1 and max(x) >= x0 and min(y) <= y1 and max(y) >= y0

def reduce_collision(vertices, faces, world):
    """One pass of disjoint, topology-checked edge collapses onto existing vertices."""
    original_normals = [normal(f, vertices) for f in faces]
    edges = collections.defaultdict(list)
    incident = [set() for _ in vertices]
    locked = set()
    for i, face in enumerate(faces):
        for a,b in zip(face, (face[1],face[2],face[0])):
            incident[a].add(i)
            edges[min(a,b),max(a,b)].append(i)
        if overlaps(face, world):
            locked.update(face)
    candidates = []
    for (a,b), pair in edges.items():
        if len(pair) != 2:
            locked.update((a,b))
            continue
        n1,n2 = (original_normals[i] for i in pair)
        if dot(n1,n2) < math.cos(math.radians(25)) or n1[2]*n2[2] <= 0:
            locked.update((a,b))  # Keep sharp edges, open seams and plan-view silhouettes.
        length = math.dist(world[a],world[b])
        if length <= MAX_COLLAPSE:
            candidates.append((length,a,b))
    reduced = faces.copy()
    moved = []
    for length,a,b in sorted(candidates):
        if a in locked or b in locked:
            continue
        fan_a, fan_b = incident[a], incident[b]
        shared = fan_a & fan_b
        if len(shared) != 2:
            continue
        neighbours_a = {v for i in fan_a for v in reduced[i]}
        neighbours_b = {v for i in fan_b for v in reduced[i]}
        if neighbours_a & neighbours_b != {v for i in shared for v in reduced[i]}:
            continue  # The edge link must consist of precisely its two opposite vertices.
        changed = {i: tuple(a if v == b else v for v in reduced[i]) for i in fan_b-shared}
        if any(dot(normal(face, vertices), original_normals[i]) < math.cos(math.radians(5))
               for i,face in changed.items()):
            continue
        for i in shared:
            for v in reduced[i]:
                incident[v].discard(i)
            reduced[i] = None
        for i,face in changed.items():
            reduced[i] = face
            incident[a].add(i)
        incident[b].clear()
        locked.update((a,b))  # No vertex is moved twice.
        moved.append(length)
    return [f for f in reduced if f is not None], max(moved, default=0.)

def write_stl(path, vertices, faces, original_faces):
    # Preserve original facet normals and the attribute word of every unchanged triangle.
    raw = memoryview(WING.read_bytes())
    offsets = {face: 84 + FACET.size*i for i,face in enumerate(original_faces)}
    with path.open("wb") as stream:
        stream.write(b"wing_mode_rl collision benchmark".ljust(80,b"\0"))
        stream.write(struct.pack("<I",len(faces)))
        for f in faces:
            position = offsets.get(f)
            if position is not None:
                stream.write(raw[position:position + FACET.size])
            else:
                stream.write(FACET.pack(*normal(f,vertices), *(v for i in f for v in vertices[i]), 0))

def plane_height(tri, x, y):
    a,b,c = tri
    dx1,dy1,dz1 = (b[i]-a[i] for i in range(3))
    dx2,dy2,dz2 = (c[i]-a[i] for i in range(3))
    det = dx1*dy2 - dx2*dy1
    if abs(det) < 1e-12:
        return None
    dx,dy = x-a[0],y-a[1]
    u,v = (dy2*dx-dx2*dy)/det, (dx1*dy-dy1*dx)/det
    if min(u,v,1-u-v) < -1e-8:
        return None
    return a[2]+u*dz1+v*dz2

def top(triangles, x, y):
    hits = [z for t in triangles if (z := plane_height(t,x,y)) is not None]
    if not hits:
        raise ValueError(f"No surface at {x} {y}")
    return max(hits)

def clip(poly, axis, bound, sign):
    result = []
    for a,b in zip(poly, poly[1:]+poly[:1]):
        a_in = sign*(a[axis]-bound) >= 0
        b_in = sign*(b[axis]-bound) >= 0
        if a_in:
            result.append(a)
        if a_in != b_in:
            q = (bound-a[axis])/(b[axis]-a[axis])
            result.append(tuple(av+q*(bv-av) for av,bv in zip(a,b)))
    return result

def wheel_clearance(triangles, x, y):
    # Horizontal cylinder aligned with +Y at spawn. On each clipped polygon edge the
    # requirement is z(x) + sqrt(R²-(x-cx)²); evaluate endpoints and its stationary point.
    radius = .0535
    half_width = .041/2
    candidates = []
    for t in triangles:
        p = list(t)
        for axis,bound,sign in [(0,x-radius,1),(0,x+radius,-1),
                                (1,y-half_width,1),(1,y+half_width,-1)]:
            p = clip(p,axis,bound,sign)
        for a,b in zip(p, p[1:]+p[:1]):
            ax, bx = a[0]-x, b[0]-x
            candidates.append(a[2] + math.sqrt(max(0., radius**2-ax**2)))
            if abs(bx-ax) > 1e-12:
                slope = (b[2]-a[2])/(bx-ax)
                q = radius*slope/math.hypot(1.,slope)
                if min(ax,bx) <= q <= max(ax,bx):
                    candidates.append(a[2]+slope*(q-ax)+math.sqrt(max(0.,radius**2-q**2)))
    return max(candidates)

def unlimited(tree):
    physics = tree.find("world/physics")
    physics.set("default", "1")
    physics.find("max_step_size").text = "0.001"
    if physics.find("real_time_update_rate") is None:
        ET.SubElement(physics,"real_time_update_rate")
    physics.find("real_time_update_rate").text = "0"
    factor = physics.find("real_time_factor")
    if factor is not None:
        physics.remove(factor)

def write_xml(tree, path):
    ET.indent(tree, space="  ")
    tree.write(path,encoding="utf-8",xml_declaration=True)

def make_world(collision, path):
    tree = ET.parse(AIR / "worlds/airport_rl.world")
    world = tree.find("world")
    world.remove(world.find("state"))  # Discard the ROS 1 saved simulation clock/poses.
    unlimited(tree)
    airport = world.find("model[@name='c919_ground']/link")
    ground_uri = (SCENE / "c919_ground/meshes/base_link.STL").as_uri()
    for mesh in airport.findall(".//geometry/mesh/uri"):
        mesh.text = ground_uri
    # The old GUI's preview-only material name was never installed.
    material = airport.find("visual/material")
    for tag in ("shader", "script"):
        if material.find(tag) is not None:
            material.remove(material.find(tag))
    model = ET.SubElement(world,"model",name="c919_inspection_aircraft")
    ET.SubElement(model,"static").text = "true"
    ET.SubElement(model,"pose").text = " ".join(map(str, (*POSE, 0, 0, 0)))
    link = ET.SubElement(model,"link",name="body")
    for tag,geometry_file in (("collision",collision),("visual",WING)):
        item = ET.SubElement(link,tag,name="skin" if tag == "collision" else "skin_visual")
        mesh = ET.SubElement(ET.SubElement(item,"geometry"),"mesh")
        ET.SubElement(mesh,"uri").text = geometry_file.as_uri()
        ET.SubElement(mesh,"scale").text = "50 50 50"
        if tag == "visual":
            mat = ET.SubElement(item,"material")
            ET.SubElement(mat,"diffuse").text = "1 1 0 1"
    write_xml(tree,path)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    vertices, faces = load_stl(WING)
    world = [world_vertex(p) for p in vertices]
    reduced, displacement = reduce_collision(vertices,faces,world)
    reduced_file = OUT / "c919-collision-reduced.stl"
    write_stl(reduced_file, vertices, reduced, faces)
    old_local = {f for f in faces if overlaps(f,world)}
    new_local = {f for f in reduced if overlaps(f,world)}
    if old_local != new_local or len(reduced) >= len(faces):
        raise ValueError("Collision reduction failed the protected-footprint invariant")
    local = [[world[i] for i in f] for f in sorted(old_local)]
    x0,x1,y0,y1 = REGION
    elevations = [top(local,x0+ix/10,y0+iy/10)
                  for ix in range(1+round((x1-x0)*10)) for iy in range(1+round((y1-y0)*10))]
    airport_vertices, airport_faces = load_stl(SCENE / "c919_ground/meshes/base_link.STL")
    airport_tree = ET.parse(AIR / "worlds/airport_rl.world")
    terrain = airport_tree.find("world/model[@name='c919_ground']")
    terrain_pose = tuple(map(float, terrain.findtext("pose").split()))
    if terrain_pose[:2] != (0., 0.) or any(terrain_pose[3:]):
        raise ValueError("Recheck the terrain transform against the source world")
    airport_world = [(x, y, z + terrain_pose[2]) for x, y, z in airport_vertices]
    ground = [[airport_world[i] for i in f] for f in airport_faces if overlaps(f,airport_world)]
    wheels = {}
    for label,dx,dy in (("FL",.185,.130),("FR",.185,-.130),("RL",-.185,.130),("RR",-.185,-.130)):
        x,y = SPAWN[0]+dx, SPAWN[1]+dy
        wheels[label] = {"surface_z_m":top(local,x,y), "minimum_axle_z_m":wheel_clearance(local,x,y),
                         "airport_terrain_z_m":top(ground,x,y)}
    gap = SPAWN[2]-max(row["minimum_axle_z_m"] for row in wheels.values())
    if not .010 < gap < .025:
        raise ValueError(f"Unexpected minimum spawn gap: {gap} m")
    make_world(WING,OUT/"wing-original.world")
    make_world(reduced_file,OUT/"wing-reduced.world")
    # A/B worlds must differ in exactly one URI. Assert this after XML serialization.
    original_world = ET.parse(OUT/"wing-original.world")
    paired_world = ET.parse(OUT/"wing-reduced.world")
    uri_path = "world/model[@name='c919_inspection_aircraft']/link/collision/geometry/mesh/uri"
    if paired_world.findtext(uri_path) != reduced_file.as_uri():
        raise ValueError("Reduced collision is missing")
    paired_world.find(uri_path).text = WING.as_uri()
    if ET.tostring(original_world.getroot()) != ET.tostring(paired_world.getroot()):
        raise ValueError("Worlds differ outside the aircraft collision URI")
    flat = ET.parse(ROOT/"src/wing_nav_chassis_sim/worlds/flat.world")
    unlimited(flat)
    write_xml(flat,OUT/"flat-unlimited.world")
    report = {"spawn_xyz_yaw":[*SPAWN,0.], "stl_scale":SCALE, "stl_translation_m":POSE,
              "aircraft_motion":"static fixture", "solver":"ODE", "step_s":.001, "update_rate_hz":0,
              "original_faces":len(faces), "reduced_faces":len(reduced),
              "max_vertex_displacement_m":displacement, "exact_contact_rectangle_xy_m":REGION,
              "identical_facets_projecting_into_rectangle":len(local), "sampled_coverage_pitch_m":.1,
              "surface_z_range_m":[min(elevations),max(elevations)],
              "centre_test_limits_xy_m":CENTRES,"wheels_yaw0":wheels,
              "minimum_spawn_axle_gap_m":gap,
              "mesh_sha256":{p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (WING,reduced_file,SCENE/"c919_ground/meshes/base_link.STL")}}
    (OUT/"geometry.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__ == "__main__":
    main()
