"""Compare sealed B2 developer trials with the final source physics. Reads existing tapes only."""
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .protocol import OUT
from gate_b.onboard_pose import primitive_velocity, wrap, DOCK_RADIUS_M, LINE_LATERAL_M, LINE_YAW
from gate_b.motion_guard import UNKNOWN_SPEED_M_S,UNKNOWN_YAW_RAD_S

SOURCE = "c11e68d1fc1b93da936f1379e60e84ffc7190d8b9feb0c58f59ded0a1488c9f5"
DT = .020


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(seed):
    info=json.loads((OUT/f"gazebo-B2-{seed}-odometry.json").read_bytes())
    gz=Path(info["source_tape"])
    if digest(gz)!=info["tape_sha256"]:
        raise ValueError("Gazebo native tape digest changed")
    area=OUT/"diagnosis"/SOURCE[:16]
    ref=area/f"B2-{seed}.csv.gz"
    proof=json.loads((area/f"B2-{seed}.json").read_bytes())
    if proof["model_id"] != SOURCE:
        raise ValueError("MuJoCo tape does not belong to final physics")
    with gzip.open(ref,"rt") as f:
        mj=[dict(leg=int(r["leg"]),action=int(r["action"]),guard=r["guard"] or "neutral",
                 nav=[float(r[k]) for k in ("nav_x","nav_y","nav_yaw")],
                 xy=[float(r["x"]),float(r["y"])],yaw=float(r["yaw"]),
                 wheels=[float(r["rpm_"+w]) for w in ("fl","fr","rl","rr")],
                 angles=[float(r["steer_"+w]) for w in ("fl","fr","rl","rr")]) for r in csv.DictReader(f)]
    with gzip.open(gz,"rt") as f:
        gzdata=[json.loads(s) for s in f]
    gaz=[dict(leg=r["leg"],action=r["request"],guard=r["guard"] or "neutral",
              nav=r["public_pose"],xy=r["true_pose"][:2],yaw=r["true_pose"][5],wheels=r["measured_rpm"],angles=r["measured_steer_rad"])
         for r in gzdata]
    if not all(r["request"]==r["delivered"]["action"]==5 for r in gzdata) or any(r["action"]!=5 for r in mj):
        raise ValueError("B2 series does not represent fixed A5 at nominal zero delay")
    return gaz,mj,info,proof,dict(gazebo=info["tape_sha256"],mujoco=digest(ref))


def measure(rows, points):
    p5 = points[-1]
    prev_nav = [None]+[r["nav"] for r in rows[:-1]]
    for r,nav in zip(rows,prev_nav):
        if not r["leg"] or nav is None:
            continue
        leg=r["leg"]
        gx,gy=np.asarray(points[leg])-nav[:2]
        c,s=math.cos(nav[2]),math.sin(nav[2])
        dx,dy=c*gx+s*gy,-s*gx+c*gy
        err=wrap(math.radians(-30)-nav[2])
        f,l,w=primitive_velocity(5,1,dx,dy,err,leg==4,True)
        r["cap_reduces"]=(r["guard"].startswith("caution_") and
                          (math.hypot(f,l)>UNKNOWN_SPEED_M_S+1e-8 or abs(w)>UNKNOWN_YAW_RAD_S+1e-8))
        if leg==4:
            r["docking"]=("outside" if math.hypot(dx,dy)>DOCK_RADIUS_M else
                          "longitudinal" if abs(dy)<=LINE_LATERAL_M and abs(err)<=LINE_YAW else "lateral_or_yaw")
            r["detail"] = ("outside" if r["docking"]=="outside" else
                           "horizontal_error_only" if abs(dy)>LINE_LATERAL_M and abs(err)<=LINE_YAW else
                           "heading_error_only" if abs(dy)<=LINE_LATERAL_M and abs(err)>LINE_YAW else
                           "both_errors" if r["docking"]=="lateral_or_yaw" else
                           "qualified_geometry" if math.hypot(dx,dy)<=.008 else "closing_along_axis")
    results=[]
    for leg in range(5):
        group=[r for r in rows if r["leg"]==leg]
        counter=Counter(r["guard"] for r in group)
        speeds=[];real=[];travel=Counter();goal_time=0.;x0=None
        for r in group:
            xy=np.asarray(r["xy"])
            goal_time+=int(np.linalg.norm(xy-p5)<=.060)*DT
            if x0 is not None:
                yaw=r["yaw"]
                native=(xy-x0)/DT
                dtbody=np.array([np.cos(yaw)*native[0]+np.sin(yaw)*native[1],-np.sin(yaw)*native[0]+np.cos(yaw)*native[1]])
                travel[r["guard"]]+=DT*np.linalg.norm(dtbody)
                a=np.asarray(r["angles"]);v=np.asarray(r["wheels"])*(.0535*math.tau/60)
                enc=np.array([np.mean(v*np.cos(a)),np.mean(v*np.sin(a))])
                if r["guard"]==prev=="clear" and np.linalg.norm(enc)>=.10:
                    speeds.append(enc);real.append(dtbody)
            x0=xy;prev=r["guard"]
        if speeds:
            vel,body=np.asarray(speeds),np.asarray(real)
            coefficient=float((vel*body).sum()/(vel*vel).sum())
        else:coefficient=None
        results.append(dict(leg=leg,elapsed_s=round(len(group)*DT,3),
            seconds_by_guard={k:round(v*DT,3) for k,v in counter.items()},
            reconstructed_actually_capped_s=round(sum(r["cap_reduces"] for r in group)*DT,3) if leg else None,
            p5_public_geometry_s=({k:round(v*DT,3) for k,v in Counter(r["docking"] for r in group).items()} if leg==4 else None),
            p5_detail_s=({k:round(v*DT,3) for k,v in Counter(r["detail"] for r in group).items()} if leg==4 else None),
            native_path_by_guard_m=dict(travel),true_path_first_to_last_m=sum(travel.values()),
            native_inside_p5_60mm_s=round(goal_time,3), clear_motion_samples=len(speeds),
            clear_empirical_body_to_encoder=coefficient))
    return results


def main():
    evidence={}
    table=[]
    for seed in (101,102):
        gaz,mj,g,m,hashes=read(seed)
        p5=m["points"][-1]
        obj={}
        for engine,rows,proof in (("Gazebo",gaz,g),("MuJoCo",mj,m)):
            obs=measure(rows,m["points"])
            elapsed=round(len(rows)*DT,6)
            if abs(elapsed-proof["elapsed_s"])>1e-7:
                raise ValueError("duration incomplete")
            obj[engine]=dict(segments=obs,elapsed_s=elapsed,true_p5_mm=proof["true_p5_mm"],reason=proof["reason"])
        evidence[seed]=dict(engines=obj,sha256=hashes)
        for leg in range(5):
            gg,mm=obj["Gazebo"]["segments"][leg],obj["MuJoCo"]["segments"][leg]
            a,b=gg["seconds_by_guard"],mm["seconds_by_guard"]
            names=set(a)|set(b)
            delta={k:round(a.get(k,0.)-b.get(k,0.),3) for k in names}
            table.append((seed,leg,gg["elapsed_s"],mm["elapsed_s"],gg["elapsed_s"]-mm["elapsed_s"],delta))
    trace=json.loads((OUT/"mujoco-sequence.json").read_bytes())
    common=trace["common_time"]
    data=dict(source_model=SOURCE,layout={"101":"parallel","102":"diagonal"},route_deg=-30,option="fixed B2 A5",
              sign="Gazebo minus MuJoCo",scope="existing development tapes only",
              transfer="Least-squares horizontal native body velocity / nominal RPM-based velocity. A5, consecutive clear guard ticks, encoder norm >=0.10 m/s. Includes tilt and slip.",
              by_seed=evidence,short_common=common)
    (OUT/"full-route-comparison.json").write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    lines=["# 标称全线 B2 的跨引擎分段对照","",
      "在同一 −30° 路线，101 同向与 102 对角的两组开发回合均完成 P1 驻留、P5 回正和交权。两端每次均请求 A5。下表按当前目标点分段，时差取 Gazebo 减 MuJoCo。","",
      "|开发初态|Gazebo 全程 s|MuJoCo 全程 s|时差 s|Gazebo P5 真距 mm|MuJoCo P5 真距 mm|",
      "|---|---:|---:|---:|---:|---:|"]
    for seed,name in [(101,"101 同向"),(102,"102 对角")]:
        g,m=(evidence[seed]["engines"][k] for k in ("Gazebo","MuJoCo"))
        lines.append(f"|{name}|{g['elapsed_s']:.2f}|{m['elapsed_s']:.2f}|{g['elapsed_s']-m['elapsed_s']:+.2f}|{g['true_p5_mm']:.2f}|{m['true_p5_mm']:.2f}|")
    lines.extend(["","|种子|路段|Gazebo s|MuJoCo s|时差 s|其中局部缺证限速 Δs|跌落判定硬停 Δs|公开检查放行 Δs|",
             "|---:|---|---:|---:|---:|---:|---:|---:|"])
    labels=("进场→P1","P1→P2","P2→P3","P3→P4","P4→P5")
    for seed,leg,g,m,d,q in table:
        caution=q.get("caution_partial_observation",0.)+q.get("caution_entry",0.)
        lines.append(f"|{seed}|{labels[leg]}|{g:.2f}|{m:.2f}|{d:+.2f}|{caution:+.2f}|{q.get('below_surface',0.):+.2f}|{q.get('clear',0.):+.2f}|")
    lines+=["","动作末尾的驻留、回正和起步等待仍计入路段总时长。局部缺证列给出限速规则生效时的占用时长；当原请求已低于上限，控制量仍可原样通过。完整互斥状态时账及真实位移见 JSON。",""]
    for seed in (101,102):
        keyleg=4 if seed==101 else 2
        g,m=(evidence[seed]["engines"][k]["segments"][keyleg] for k in ("Gazebo","MuJoCo"))
        if seed==101:
            lines.append(f"- 101 的总时差 +27.82 s，其中 +26.94 s 位于 P4→P5。局部缺证限速实测 Gazebo 20.24 s、MuJoCo 0.56 s；公开检查放行分别 37.20 和 29.96 s。使用前一拍的板端位姿重新计算 A5 请求，实际达到限幅条件的时长仅 {g['reconstructed_actually_capped_s']:.2f} / {m['reconstructed_actually_capped_s']:.2f} s。对位盘外用时差 +0.90 s；公开估距进入 220 mm 对位盘后，两端航偏均已 ≤1°，横向误差仍 >4 mm 的时间分别为 20.14 / 4.58 s；满足纵向收口方向、但公开距离仍 >8 mm 的时间为 13.68 / 2.72 s。满足终端几何并驻留回正的时间分别为 1.06 / 1.54 s。该段真实路径 {g['true_path_first_to_last_m']:.3f} / {m['true_path_first_to_last_m']:.3f} m，真实位置处于 P5 60 mm 圈内的累计时间 {g['native_inside_p5_60mm_s']:.2f} / {m['native_inside_p5_60mm_s']:.2f} s。")
        else:
            lines.append(f"- 102 的 P2→P3 用时 Gazebo 26.10 s、MuJoCo 43.92 s。MuJoCo 866 拍公共跌落保护累计 17.32 s，这段期间车体累计实移 {1000*m['native_path_by_guard_m']['below_surface']:.1f} mm；Gazebo 的这一段无该触发。Gazebo 随后 P4→P5 多用 5.52 s，合计全程快 10.84 s。")
    lines+=["","两端记录中均未触发主动障碍绕行。101 的额外时间主要集中在终端低速位置反馈收敛；102 有一段直接量得的公共保护停车。不同扫描成像、微小姿态变化及真实运动共同影响栅格分类，现有轨迹无法单独识别哪一项初始误差引起首次分岔。","",
            "## 已检验的物理传递范围","",
            f"独立短对照使用预登记的相同七个宏动作。两端取共同的 {common['common_ticks']} 个 20 ms 时刻，平面位移 RMS {common['aligned_xy_rms_m']*1000:.1f} mm，共同时刻终点差 {common['aligned_endpoint_m']*1000:.1f} mm。该试验覆盖起步和换模；全路线上的两个反馈系统各自从公开感知重新生成速度与保护指令。","",
            "|种子|路段|Gazebo / MuJoCo 放行移动拍数|Gazebo / MuJoCo 车体与编码器速度比|","|---:|---|---|---|"]
    for s in (101,102):
        for leg in (2,3,4):
            g,m=(evidence[s]["engines"][k]["segments"][leg] for k in ("Gazebo","MuJoCo"))
            lines.append(f"|{s}|{labels[leg]}|{g['clear_motion_samples']} / {m['clear_motion_samples']}|{g['clear_empirical_body_to_encoder']:.4f} / {m['clear_empirical_body_to_encoder']:.4f}|")
    lines+=["","速度比取连续两拍放行、名义编码器线速 ≥0.10 m/s 的样本，以四轮实际 RPM、实际舵角和 0.0535 m 名义半径投影出的车体速度为自变量，对真实水平车体速度作过原点最小二乘拟合。该量同时含倾斜与滑移。两条开发轨迹不足以给出扰动泛化结论。","","[分段时账与路径](full-route-comparison.json) · [短对照](mujoco-sequence.json) · [MuJoCo 全线原始轨迹目录](diagnosis/c11e68d1fc1b93da) · [Gazebo 101](gazebo-B2-101-odometry.json) · [Gazebo 102](gazebo-B2-102-odometry.json)"]
    (OUT/"全线配对与反馈分岔.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
