"""Local P5 diagnostic; its precompleted P1 flag is explicit and excluded from route scores."""
import argparse
import json
from pathlib import Path
from .worker import make_env


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--slot", type=int, choices=range(3), default=0)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    # The worker loads and verifies the current registered native tire profile.
    env=make_env(args.slot,-30,run_root=args.out,training=False,limit_s=8.)
    try:
        obs,info=env.reset(seed=88213,options={"diagnostic_p5":True,"layout":"centered"})
        trace=[]
        for _ in range(20):
            obs,reward,done,truncated,info=env.step(5)
            trace.append(dict(tau=info["tau_s"],reason=info["reason"],reward=reward,parts=info["reward_terms"],
                              phase=info["physics"]["h16_phase"],centered=info["physics"]["h16_centered"],
                              owner=info["physics"]["owner_present"]))
            if done:break
        proof=dict(fixture="P5 local only, prior P1 supplied by test",steps=trace,
                   correct_success=bool(done and not truncated and info["reason"]=="success"
                                        and trace[-1]["centered"] and not trace[-1]["owner"]))
        (args.out/"result.json").write_text(json.dumps(proof,indent=2)+"\n")
        print(proof)
        if not proof["correct_success"]:
            raise RuntimeError("P5 fixture failed its centered release")
    finally:
        env.close()
