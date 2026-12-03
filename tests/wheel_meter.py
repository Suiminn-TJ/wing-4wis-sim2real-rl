"""Native measurement adapters used only by the independent wire benchmark."""
from contextlib import contextmanager
import csv
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("fl","fr","rl","rr")


def gazebo_scene(out, angle):
    from wing_mj.gazebo_archive import ARCHIVE
    cpp = ROOT / "tests/wheel_meter_gazebo.cpp"
    flags = subprocess.check_output(["pkg-config","--cflags","--libs","gazebo"], text=True)
    so = out / "libv2_wheel_meter.so"
    subprocess.run([os.environ.get("CXX","c++"),"-O2","-fPIC","-shared",str(cpp),
                    *shlex.split(flags),"-std=c++17","-o",str(so)], check=True)
    source = ARCHIVE / f"build/gate-scene/gate-minus{abs(angle)}.world"
    tree = ET.parse(source)
    plugin = ET.SubElement(tree.find("world"), "plugin", name="v2_wheel_meter", filename=str(so))
    ET.SubElement(plugin,"trace").text = str(out/"native-wheel.csv")
    scene = out / "measured.world"
    tree.write(scene, encoding="utf-8")
    (out/"meter-identity.json").write_text(json.dumps({
        "archived_world_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
        "plugin_sha256":hashlib.sha256(so.read_bytes()).hexdigest(),
        "source_sha256":hashlib.sha256(cpp.read_bytes()).hexdigest()}, indent=2))
    return scene


def metered_kernel(source, output_library):
    import mujoco
    from wing_mj import physics
    pkg = Path(mujoco.__file__).parent
    header = ROOT / "tests/wheel_meter_mujoco.h"
    lib = next(pkg.glob("libmujoco.so.*"))
    subprocess.run([shutil.which("cc") or str(Path.home()/".local/wing-sim/bin/cc"),
        "-O3","-std=c11","-fPIC","-shared","-I"+str(pkg/"include"),"-I"+str(ROOT/"wing_mj"),"-include",str(header),
        str(source),str(lib),"-Wl,-rpath,"+str(pkg),"-lm","-o",str(output_library)],check=True)
    meter = ctypes.CDLL(str(output_library))
    core,arm = physics.native()
    meter.advance.argtypes = core.argtypes
    meter.advance.restype = core.restype
    meter.wing_mj_exam_arm.argtypes = arm.argtypes
    meter.wing_mj_exam_arm.restype = arm.restype
    meter.begin_wheel_meter.argtypes = [ctypes.c_char_p,ctypes.c_double]
    return meter


@contextmanager
def source_meter(plant, out, *, kernel=None):
    if kernel is None:
        src = ROOT/"wing_mj/physics_step.c"
        so = out/"meter-mujoco.so"
        meter = metered_kernel(src, so)
    else:
        src, so, meter = kernel
    if not meter.begin_wheel_meter(os.fsencode(out/"native-wheel.csv"), plant.physics.data.time):
        raise OSError("MuJoCo wheel meter failed to open its native trace")
    original = plant.physics._advance
    plant.physics._advance = meter.advance
    try:
        yield
    finally:
        plant.physics._advance = original
        meter.end_wheel_meter()
    (out/"meter-identity.json").write_text(json.dumps({
        "solver_source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),
        "observer_header_sha256":hashlib.sha256((ROOT/"tests/wheel_meter_mujoco.h").read_bytes()).hexdigest(),
        "observed_kernel_sha256":hashlib.sha256(so.read_bytes()).hexdigest()}, indent=2))


def samples(folder, gazebo):
    with gzip.open(folder/"wire.json.gz", "rt") as f:
        run = json.load(f)
    count = 20*len(run["rows"])
    # Gazebo's post-update callback reports the beginning of the completed
    # 1-ms interval. The controller observes the result at the next begin.
    # MuJoCo increments d->time inside mj_step2. Verify the mapping against
    # every returned controller wheel feedback before aligning motor loads.
    origin = round(run["first_sim_s"]*1e9)-1_000_000 if gazebo else 0
    with (folder/"native-wheel.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if 0<int(r["time_ns"])-origin<=count*1_000_000]
    if len(rows) != 4*count:
        raise ValueError(("incomplete native wheel record", folder, len(rows), 4*count))
    feedback_errors = []
    for i,r in enumerate(rows):
        elapsed = int(r["time_ns"])-origin
        if (elapsed,r["wheel"]) != ((1+i//4)*1_000_000, NAMES[i%4]):
            raise ValueError(("unordered native wheel record", folder, elapsed, r["wheel"]))
        if elapsed % 20_000_000 == 0:
            feedback = run["rows"][elapsed//20_000_000-1]["rpm"][i%4]
            feedback_errors.append(abs(float(r["rpm"])-feedback))
    max_error = max(feedback_errors)
    if max_error > 1e-8:
        raise ValueError(("native sensor and controller feedback disagree",folder,max_error))
    return run, rows, origin, max_error


def wheel_summary(out):
    records = {}
    for name in ("mujoco","gazebo"):
        run, rows, origin, max_error = samples(out/name, name=="gazebo")
        count = len(rows)//4
        traction = next((i for i,r in enumerate(run["rows"],1) if max(map(abs,r["target_rpm"]))>.5),None)
        unpowered = rows[:(traction-1)*20*4] if traction else rows
        details={}
        for wheel in NAMES:
            wheel_rows=[r for r in unpowered if r["wheel"]==wheel]
            limit=max(float(r["drive_limit_nm"]) for r in wheel_rows)
            if abs(limit-2.)>1e-8: raise ValueError((wheel,limit))
            peak=max(wheel_rows,key=lambda r:abs(float(r["rpm"])))
            details[wheel]={"drive_limit_nm":limit,"peak_rpm":float(peak["rpm"]),
                "peak_at_ms":(int(peak["time_ns"])-origin)//1000000,
                "drive_reaction_nm_at_peak":float(peak["drive_reaction_nm"]),
                "contact_spin_nm_at_peak":float(peak["contact_spin_nm"]),
                "normal_n_at_peak":float(peak["normal_n"]), "slip_mps_at_peak":float(peak["slip_mps"])}
        records[name]={"complete_native_ms":count,"feedback_max_error_rpm":max_error,"first_traction_tick":traction,"unpowered":details}
    return records
