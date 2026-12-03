"""Opt-in scored ODE world with an isolated, native fail-stop examiner."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import xml.etree.ElementTree as ET
from wing_mj.v2_plugin import BUILD_ROOT, ROOT, sha
from wing_mj.gazebo_archive import ARCHIVE

FROZEN_SCORER = "172880603e9021042d907bf6d493c13232513267d4f0f6f8221c53071a8a861d"


def exam_world(scene, out):
    paths=[ROOT/"gate_scene/contacts.cpp", ROOT/"gate_scene/native_exam.hpp",
           ROOT/"gate_b/exam_geometry.h",Path(__file__).resolve()]
    if sha(paths[0])!=FROZEN_SCORER or sha(ARCHIVE/"gate_scene/contacts.cpp")!=FROZEN_SCORER:
        raise ValueError("original benchmark ODE scorer fingerprint differs")
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    signature=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    build=BUILD_ROOT/"exam"/signature
    build.mkdir(parents=True,exist_ok=True)
    so=build/"libgate_scene_native_exam.so"
    with (build/"build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not so.exists():
            flags=shlex.split(subprocess.check_output(["pkg-config","--cflags","--libs","gazebo"],text=True))
            tmp=build/f"candidate-{os.getpid()}.so"
            # Compile an external derivative of the hash-checked original. Its
            # existing writer, native contact semantics, and row order are
            # verbatim; append the private guard immediately after the row.
            original=paths[0].read_text()
            after="    if (step%200==0) std::fflush(out_);"
            member="  unsigned epoch_=0;"
            if original.count(after)!=1 or original.count(member)!=1:
                raise ValueError("frozen scorer instrumentation points differ")
            generated=build/"contacts_with_exam.cpp"
            generated.write_text('#include "native_exam.hpp"\n'+original.replace(after,after+
                "\n    exam_.sample(time,{pose.Pos().X(),pose.Pos().Y(),pose.Pos().Z(),"
                "angles.X(),angles.Y(),angles.Z()},out_);").replace(member,"  NativeExam exam_;\n"+member)
                .replace("GATE_CONTACTS_FILE","WING_EXAM_CONTACTS_FILE")
                .replace("WingContacts","V2ExamContacts")
                .replace("connection_=gazebo::event::Events::ConnectWorldUpdateEnd",
                         "before_next_=gazebo::event::Events::ConnectWorldUpdateBegin("
                         "[this](const gazebo::common::UpdateInfo &){exam_.before_next();});\n    "
                         "connection_=gazebo::event::Events::ConnectWorldUpdateEnd")
                .replace("gazebo::event::ConnectionPtr connection_;",
                         "gazebo::event::ConnectionPtr before_next_,connection_;"))
            subprocess.run([os.environ.get("CXX","c++"),"-O2","-shared","-fPIC",
                            "-I"+str(paths[1].parent),str(generated),
                            *flags,"-std=c++17","-o",str(tmp)],check=True)
            if hashes!={str(p.relative_to(ROOT)):sha(p) for p in paths}:
                raise RuntimeError("independent examiner changed at build time")
            tmp.replace(so)
    doc=ET.parse(scene)
    scorer=doc.find("./world/plugin[@name='gate_contacts']")
    if scorer is None or scorer.get("filename")!="libgate_scene_contacts.so":
        raise ValueError("unrecognized original ODE score stream")
    # Keep the independently hash-checked, original scorer loaded and writing
    # the canonical contacts.csv alongside the isolated exam observation.
    ET.SubElement(doc.find("./world"),"plugin",name="v2_native_exam",filename=str(so))
    os.environ["WING_EXAM_CONTACTS_FILE"]=str(out/"exam-contacts.csv")
    copy=out/"independent-exam.world"
    doc.write(copy,encoding="utf-8")
    (out/"exam-plugin.json").write_text(json.dumps(dict(sources=hashes,executable=str(so),
        sha256=sha(so),frozen_scorer_sha256=FROZEN_SCORER,
        instrumented_source_sha256=sha(build/"contacts_with_exam.cpp"),source_world_sha256=sha(scene),exam_world_sha256=sha(copy)),indent=2))
    return copy,so
