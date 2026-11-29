"""In-process value types for the frozen H16 service. Fields and constants follow the archived ROS IDL."""
from pathlib import Path
import re
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    result = ModuleType(name)
    sys.modules[name] = result
    if "." in name:
        parent, child = name.rsplit(".", 1)
        setattr(sys.modules[parent], child, result)
    return result


def declare(name, text, known):
    constants, fields = {}, {}
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        typ, field = line.split(maxsplit=1)
        if "=" in field:
            key, value = field.split("=", 1)
            constants[key] = int(value)
        else:
            fields[field] = typ

    def init(self, **kwargs):
        for key, typ in fields.items():
            if key in kwargs:
                value = kwargs.pop(key)
            elif "[" in typ:
                size = re.search(r"\[(\d+)\]", typ)
                value = [0.] * int(size[1]) if size else []
            elif typ in known:
                value = known[typ]()
            elif typ == "string":
                value = ""
            elif typ == "bool":
                value = False
            else:
                value = 0
            setattr(self, key, value)
        if kwargs:
            raise TypeError(f"unknown {name} fields {tuple(kwargs)}")
    return type(name, (), {**constants, "__slots__": tuple(fields), "__init__": init})


def install():
    try:
        from chassis_ros.srv import Command
        from builtin_interfaces.msg import Time
        return
    except ImportError:
        pass
    if "builtin_interfaces.msg" not in sys.modules:
        module("builtin_interfaces")
        tm = module("builtin_interfaces.msg")
        tm.Time = declare("Time", "int32 sec\nuint32 nanosec", {})
    known = {"builtin_interfaces/Time": sys.modules["builtin_interfaces.msg"].Time}
    module("chassis_ros")
    msg, srv = module("chassis_ros.msg"), module("chassis_ros.srv")
    for path in sorted((ROOT / "vendor/h16/msg").glob("*.msg")):
        value = declare(path.stem, path.read_text(), known)
        known["chassis_ros/" + path.stem] = value
        setattr(msg, path.stem, value)
    for path in sorted((ROOT / "vendor/h16/srv").glob("*.srv")):
        req, resp = path.read_text().split("---")
        setattr(srv, path.stem, type(path.stem, (), {
            "Request": declare(path.stem + "Request", req, known),
            "Response": declare(path.stem + "Response", resp, known)}))
