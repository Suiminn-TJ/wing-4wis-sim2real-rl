"""Test an exactly box-shaped wheel friction feasible set on independent trials."""
import argparse
import json
from statistics import mean, median
from functools import partial
from pathlib import Path
from unittest.mock import patch

from tests.golden_wire_probe import dump, run_backend
from tests.wheel_identification import comparison, signal
from tests import wheel_meter
from wing_mj import physics, physics_calibrate

ROOT = Path(__file__).resolve().parents[1]


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("solver source changed, review experiment injection", old)
    return source.replace(old, new)


def make_source(output):
    src = (ROOT/"wing_mj/physics_step.c").read_text()
    # Use the production steering and drive constraints, integrator, masks,
    # sensor reads, and wheel belt arm. Replace only the contact solver.
    src = replace_once(src, "int advance(", (ROOT/"tests/ode_square_contact.h").read_text()+"\nint advance(")
    src = replace_once(src, "    mj_step1(m,d);", """    m->opt.cone=mjCONE_PYRAMIDAL;
    for (int w=0;w<4;w++) {
      m->geom_condim[id[8+w]]=3; tire[4+w]=0;
    }
    mj_step1(m,d);
    ode_pyramid_rows(m,d,id);""")
    src = replace_once(src, """      if (c->dim==3) for (int t=1;t<3;t++)
        d->efc_J[(c->efc_address+t)*m->nv+dof]*=ratio;""",
        """      if (c->dim==3) for (int t=0;t<4;t+=2) {
        double *positive=d->efc_J+(c->efc_address+t)*m->nv+dof;
        double *negative=positive+m->nv;
        double normal=.5*(*positive+*negative);
        *positive=normal+ratio*(*positive-normal);
        *negative=normal+ratio*(*negative-normal);
      }""")
    src = replace_once(src, "if (c->efc_address<0 || d->efc_force[c->efc_address]<=0) continue;",
        """if (c->efc_address<0) continue;
      double native_force[6]; mj_contactForce(m,d,i,native_force);
      if (native_force[0]<=0) continue;""")
    src = replace_once(src, "double fn=d->efc_force[c->efc_address];", "double fn=native_force[0];")
    src = replace_once(src, """hypot(d->efc_force[c->efc_address+1],
                                           d->efc_force[c->efc_address+2])""",
                       "hypot(native_force[1],native_force[2])")
    output.write_text(src)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fit-pad", action="store_true", help="identify normal compliance solely on the external level-pad reference")
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    src,so = args.out/"square.c",args.out/"square.so"
    make_source(src)
    meter = wheel_meter.metered_kernel(src,so)
    context = partial(wheel_meter.source_meter,kernel=(src,so,meter))
    result = {}
    with patch.object(physics,"native",return_value=(meter.advance,meter.wing_mj_exam_arm)), patch.object(wheel_meter,"source_meter",context):
        if args.fit_pad:
            # Pyramidal contacts share solver rows between tangent and normal
            # forces. Remove the production elliptic-only 100:1 impedance
            # ratio before matching the level-pad deflection independently.
            xml = physics.model_xml
            tc = .072
            def pad_model(angle, flat, requested, imp, tile=None):
                return replace_once(xml(angle,flat,tc,imp,tile), 'impratio="100"', 'impratio="1"')
            physics.model_xml = pad_model
            path=ROOT/"evidence/gate-b/physics/rubber-4050/calibration.json"
            target = median(json.loads(path.read_text())["results"]["level"]["depth_mm_median"])
            lo,hi = .005,.18
            def sag(t):
                nonlocal tc
                tc=t
                physics._compiled.cache_clear()
                return mean(physics_calibrate.pad(args.out)["sag_mm"])
            if not sag(lo)<target<sag(hi):
                raise ValueError("external pad deflection not bracketed")
            for _ in range(14):
                mid=(lo+hi)/2
                value=sag(mid)
                if abs(value-target)<.01:
                    break
                if value<target:
                    lo=mid
                else:
                    hi=mid
            result["fit"] = dict(target_mm=target,actual_mm=value,tc_s=tc,impratio=1.)
        result["pad"] = physics_calibrate.pad(args.out)
        for mu, rpm in ((1.,50),(.35,50),(1.,25)):
            name=f"pad-{mu}-{rpm}"
            result[name] = physics_calibrate.domain(args.out,mu,rpm)
        for stage in ("development","validation"):
            target, traction = signal(args.bench/stage/"gazebo",gazebo=True)
            run_backend("mujoco",args.out/stage,True,validation=stage=="validation",meter=True)
            result[stage] = dict(target_traction_tick=traction,
                baseline=comparison(args.bench/stage/"mujoco",target),
                square=comparison(args.out/stage,target))
    dump(args.out/"result.json",result)
    print({k:result[k] for k in ("development","validation")})


if __name__=="__main__":
    main()
