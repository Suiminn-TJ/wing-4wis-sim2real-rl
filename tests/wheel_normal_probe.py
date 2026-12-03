"""Run the frozen material's ODE normal law on individual MuJoCo contacts."""
import argparse
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from functools import partial
from pathlib import Path
from unittest.mock import patch
from tests.golden_wire_probe import dump, run_backend
from tests.wheel_identification import signal, comparison
from tests.wheel_square_probe import replace_once, make_source
from tests import wheel_meter
from wing_mj import physics, physics_calibrate

ROOT=Path(__file__).resolve().parents[1]


def native_level_contacts():
    c=physics.ChassisPhysics(flat=True)
    c.reset(0,0,0)
    for _ in range(110):
        c.step([0]*4,[0]*4)
    d,m=c.data,c.model
    inertia=np.empty((m.nv,m.nv))
    mujoco.mj_fullM(m,d,inertia)
    rows=[]
    for i,contact in enumerate(d.contact):
        if int(c.ids[8]) not in contact.geom or contact.efc_address<0:
            continue
        row=contact.efc_address
        J=d.efc_J.reshape(-1,m.nv)
        jac=(J[row]+J[row+1])*.5 if m.opt.cone==mujoco.mjtCone.mjCONE_PYRAMIDAL else J[row]
        f=np.empty(6);mujoco.mj_contactForce(m,d,i,f)
        rows.append(dict(depth_mm=-1000*contact.dist,normal_n=float(f[0]),
            true_effective_mass_kg=float(1/(jac@np.linalg.solve(inertia,jac))),
            native_R_inverse_kg=float(d.efc_R[row]),
            island_R_inverse_kg=float(d.iefc_R[d.map_efc2iefc[row]]),
            native_D_kg=float(d.efc_D[row])))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--urdf-cylinder",action="store_true",help="use the actual 53.5 by 20.5 mm half-size ODE cylinder")
    p.add_argument("--ode-square",action="store_true",help="combine material with the rotated native friction pyramid")
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    K=1/(1/4050+1/1e12)
    C=551.;h=.001
    dump(args.out/"registered.json",dict(stiffness_n_m=K,damping_ns_m=C,dt_s=h,layer_m=.0001,
        correction_max_m_s=.1,erp=h*K/(h*K+C),cfm=1/(h*K+C),row_regularizer_kg_inv=1/(h*(h*K+C)),
        shape="URDF cylinder" if args.urdf_cylinder else "calibrated crown",
        tangent="ODE square with 4*Rn independent ray regularizer at pure normal" if args.ode_square else "production elliptic",
        rule="all original independent pad gates pass, both RPM and normal load RMSE improve on both entries"))
    if args.ode_square:
        base=args.out/"square-rows.c"
        make_source(base)
    else:
        base=ROOT/"wing_mj/physics_step.c"
    original=base.read_text()
    kernel=replace_once(original,"int advance(",(ROOT/"tests/ode_normal_contact.h").read_text()+"\nint advance(")
    # After reference and contact Jacobian projection, before mj_step2 enters
    # forward constraint solve. Only native wheel normal row is changed.
    kernel=replace_once(kernel,"    mj_referenceConstraint(m,d);",
                        "    mj_referenceConstraint(m,d);\n    apply_ode_normal(m,d,id);")
    src=args.out/"normal.c";src.write_text(kernel);so=args.out/"normal.so"
    meter=wheel_meter.metered_kernel(src,so)
    context=partial(wheel_meter.source_meter,kernel=(src,so,meter))
    result={"original_flat_fl":native_level_contacts()}
    if args.urdf_cylinder:
        original_model=physics.model_xml
        def xml(angle,flat,tc,imp,tile=None):
            model=ET.fromstring(original_model(angle,flat,tc,imp,tile))
            for geom in model.findall(".//geom"):
                if geom.get("name","").endswith("_tire"):
                    del geom.attrib["mesh"]
                    geom.set("type","cylinder");geom.set("size",".0535 .0205")
            return ET.tostring(model,encoding="unicode")
        physics.model_xml=xml
        physics._compiled.cache_clear()
    with patch.object(physics,"native",return_value=(meter.advance,meter.wing_mj_exam_arm)), patch.object(wheel_meter,"source_meter",context):
        result["tested_flat_fl"]=native_level_contacts()
        result["pad"]=physics_calibrate.pad(args.out)
        for mu,rpm in ((1.,50),(.55,35),(.30,25),(.30,50),(1.,25)):
            result[f"pad-{mu}-{rpm}"]=physics_calibrate.domain(args.out,mu,rpm)
        for stage in ("development","validation"):
            target,traction=signal(args.bench/stage/"gazebo",gazebo=True)
            run_backend("mujoco",args.out/stage,True,validation=stage=="validation",meter=True)
            result[stage]=dict(target_traction_tick=traction,baseline=comparison(args.bench/stage/"mujoco",target),
                               direct_material=comparison(args.out/stage,target))
    dump(args.out/"result.json",result)
    print({k:result[k] for k in ("development","validation")})
if __name__=="__main__":
    main()
