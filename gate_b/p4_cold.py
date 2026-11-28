"""P4 cold-placement negative control through the production Gym/ROS/Gazebo bridge."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil

from .worker import make_env


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--slot",type=int,choices=(0,1,2),default=0)
    args=parser.parse_args()
    dest=args.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    env=make_env(args.slot,-30,run_root=dest,training=False,limit_s=3.)
    try:
        obs,_=env.reset(seed=202,options={"diagnostic_p4":True,"layout":"diagonal"})
        p=env.packet
        scan_source=Path(__file__).with_name("scan.py")
        audit={"case":"cold placement at P4; no ingress or previous-world memory",
               "domain":108+args.slot,"scan_sha256":hashlib.sha256(scan_source.read_bytes()).hexdigest(),
               "actor_dim":len(obs["actor"]),"eval_critic":obs["critic"].tolist(),"ready":p["ready"],
               "heading_request_deg":math.degrees(p["public"]["heading_rad"]),
               "mask":env.action_masks().tolist(),"sectors":p["public"]["sectors"],"choices":p["pivot_options"]}
        (dest/"result.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
        if audit["mask"][3] or audit["mask"][4] or abs(audit["heading_request_deg"]+109.93)>3.:
            raise AssertionError("unexpected cold-placement pivot or heading")
    finally:
        env.close()
        for raw in dest.glob("engine-*/contacts.csv"):
            compressed=raw.with_suffix(".csv.gz")
            with raw.open("rb") as source, gzip.open(compressed,"xb",compresslevel=3) as output:
                shutil.copyfileobj(source,output)
            with gzip.open(compressed,"rb") as source:
                if hashlib.sha256(source.read()).digest()!=hashlib.sha256(raw.read_bytes()).digest():
                    raise IOError("native contact archive mismatch")
            raw.unlink()


if __name__=="__main__":
    main()
