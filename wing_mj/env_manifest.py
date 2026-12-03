"""Record what an already initialized worker actually loaded, including its native solver."""
from functools import lru_cache
import hashlib
import inspect
import marshal
import os
from pathlib import Path

from .h16_messages import ROOT
from . import physics,terrain


def digest(data):return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def runtime_manifest():
    paths=[Path(physics.__file__),Path(terrain.__file__),ROOT/"wing_mj/physics_step.c", ROOT/"gate_b/exam_geometry.h",
           ROOT/"wing_mj/sensors.py",ROOT/"wing_mj/h16_bridge.py",ROOT/"wing_mj/h16_stream.cpp",
           ROOT/"wing_mj/env.py",ROOT/"gate_b/plant.py"]
    files={str(f.relative_to(ROOT)):digest(f.read_bytes()) for f in paths}
    libraries=sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                      if "/build/wing_mj/physics-" in line or ("/build/wing-mj/" in line and line.rstrip().endswith("/h16-stream.so"))})
    native={str(Path(f).relative_to(ROOT)):digest(Path(f).read_bytes()) for f in libraries}
    code={}
    for label,fn in vars(physics).items():
        if inspect.isfunction(fn) and fn.__module__==physics.__name__:
            code[label]=digest(marshal.dumps(fn.__code__))
    for label,fn in vars(physics.ChassisPhysics).items():
        if inspect.isfunction(fn):code["ChassisPhysics."+label]=digest(marshal.dumps(fn.__code__))
    constants={k:v for k,v in vars(physics).items()
               if k.isupper() and type(v) in (float,int,str)}
    model_id=digest(("\n".join(k+" "+v for k,v in sorted(native.items()))+
                     "\n"+"\n".join(k+" "+v for k,v in sorted(code.items()))+
                     "\n"+repr(sorted(constants.items()))).encode())
    return dict(model_id=model_id,source_at_first_initialization_sha256=files,
                loaded_native_sha256=native,loaded_physics_functions_sha256=code,
                physics_constants=constants)
