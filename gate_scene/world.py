"""Generate an original-mesh Classic world with a deterministic post and private contact scorer."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

from bench.scene.prepare import WING, make_world, write_xml
from .geometry import WingSurface, obstacle


def _private_state(world):
    state=ET.SubElement(world,"plugin",name="gate_private_state",filename="libgazebo_ros_state.so")
    ET.SubElement(ET.SubElement(state,"ros"),"namespace").text="/gate_private"
    ET.SubElement(state,"update_rate").text="1.0"


def generate(path,angle=-30,surface=None):
    path=Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    surface=surface if surface is not None else WingSurface()
    x,y,r,height=obstacle(angle)
    z=surface.height(x,y)
    make_world(WING,path)
    tree=ET.parse(path)
    world=tree.find("world")
    model=ET.SubElement(world,"model",name="gate_obstacle")
    ET.SubElement(model,"static").text="true"
    ET.SubElement(model,"pose").text=f"{x:.12f} {y:.12f} {z+height/2:.12f} 0 0 0"
    link=ET.SubElement(model,"link",name="post")
    for tag in ("collision","visual"):
        section=ET.SubElement(link,tag,name=f"gate_{tag}")
        cylinder=ET.SubElement(ET.SubElement(section,"geometry"),"cylinder")
        ET.SubElement(cylinder,"radius").text=str(r)
        ET.SubElement(cylinder,"length").text=str(height)
    _private_state(world)
    ET.SubElement(world,"plugin",name="gate_contacts",filename="libgate_scene_contacts.so")
    write_xml(tree,path)
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle",type=int,choices=(-30,-40),default=-30)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(generate(args.output,args.angle))
