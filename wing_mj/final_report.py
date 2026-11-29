"""Build the combined acceptance report from sealed calibration, source and zero-shot outcomes."""
import json
from pathlib import Path
from .protocol import OUT,FIT_SEEDS,RUN
from .collect import digest

def read(p):
    return json.loads(p.read_bytes())

def main():
    import subprocess,sys
    subprocess.run([sys.executable,"-B","-m","wing_mj.source_accounting","--final"],check=True)
    final=OUT/"target"
    source=read(OUT/"source-release.json")
    target=read(OUT/"target-release.json")
    rows=read(final/"per-scenario.json")
    if not source["passed"] or target["source_release_sha256"]!=digest(OUT/"source-release.json") or len(rows)!=760:
        raise RuntimeError("signed complete acceptance data required")
    seq=read(OUT/"mujoco-sequence.json")["common_time"]
    phys=read(OUT/"mujoco-physics.json")
    h16=read(OUT/"mujoco-h16.json")
    hgz=read(OUT/"gazebo-h16.json")
    mu=read(OUT/"mujoco-p1.json")
    gz=read(OUT/"gazebo-p1-extreme.json")
    info=read(OUT/"information-gate.json")
    lines=["# MuJoCo→Gazebo Sim2Sim 终审验收报告","","## 两端对齐与训练放行","",
        f"训练源为 MuJoCo 的四舵四驱物理模型。零样本考场使用归档 `f5b9239` 的原网格、Gazebo 全量雷达和 SDK/H16。三组独立初始化全部在 −30° 上接受训练和选型。−40° 及极端组合用于冻结后的泛化评测。","",
        f"七步同动作序列在 {seq['common_ticks']} 对 20 ms 控制拍上逐时刻对齐，水平 RMS {seq['aligned_xy_rms_m']*1000:.2f} mm，末拍差 {seq['aligned_endpoint_m']*1000:.2f} mm。平面每轮静态压陷为 "+' / '.join(f"{v:.3f}" for v in phys["static"]["sag_mm"])+" mm。","",
        "| H16 流程 | MuJoCo (s) | Gazebo (s) |","|---|---:|---:|"]
    for k,title in (("fast_next_feedback_s","已停稳快切"),("moving_switch_s","运动中换模"),("exit_s","退出回正交权")):
        lines.append(f"| {title} | {h16[k]:.3f} | {hgz[k]:.3f} |")
    lines+=["","| 开发种子 | 源域四轮支承 | P5 真距 (mm) | 原生步 |","|---|---:|---:|---:|"]
    for r in phys["routes"]:
        lines.append(f"| {r['seed']} | {r['four_contact_fraction']:.3%} | {r['true_p5_mm']:.2f} | {r['native_steps']:,} |")
    lines+=["",f"双链增加 80 ms 的极端开发情景中，300 ms 标签采集龄窗口使 MuJoCo / Gazebo 分别在 {mu['elapsed_s']:.2f} / {gz['p1_elapsed_s']:.2f} s 完成 P1 的 500 ms 驻留。ONNX 与 PyTorch 在 {info['same_actions']}/{info['rows']} 个实测状态选出相同动作。","",
        "![物理校准](../physical-calibration.png)","","## 端到端吞吐","","同一组 6 个配对开发回合各取 12 仿真秒，计入工作进程创建、重置和关闭。","","| 工人数 | MuJoCo 总 RTF | Gazebo 总 RTF | 同并发比 | MuJoCo 最小可用内存 (GiB) |","|---:|---:|---:|---:|---:|"]
    for n in (1,3,6):
        b=read(OUT/f"mujoco-bench-{n}.json"); m=b["aggregate_rtf"]
        g=read(OUT/f"gazebo-throughput-{n}.json")["total_rtf"] if n<6 else None
        lines.append(f"| {n} | {m:.3f}× | "+(f"{g:.3f}× | {m/g:.2f}×" if g else "— | —")+f" | {b['min_memavailable_kib']/1024**2:.2f} |")
    lines+=["","## 源域学习与部署","","| 方法 | 初始化 | 实际采集回合 | 选用检查点 | 选型验证完赛数 |","|---|---:|---:|---:|---:|"]
    for fit in FIT_SEEDS:
        for name in ("b5","b5-no-steer","m1","m1-no-residual","m2","m2-no-steer"):
            group="m1" if name.startswith("m1") else name
            place=RUN/str(fit)/group
            d=read(place/("selected.json" if name=="b5-no-steer" else "refined-selection.json"))
            v=d["variants"][name] if name.startswith("m1") else d.get("validation",d)
            n=d.get("trained_episodes",600 if name.startswith("m1") else 500)
            lines.append(f"| {name} | {fit} | {n} | {d['episodes']} | {v['success']}/{v['n']} |")
    lines+=["","首个 B5 种子的前 500 回合出现验证表现波动。此后在打开目标考场前冻结了源域续训判据，三个种子共用同一套判据和每种子 1,000 回合上限。检查点的选择只使用源域验证集。M1 两分支复用同批物理轨迹和价值网络，去残差版本直接使用标定耗时。去舵角版本在部署、DAgger 学生及在线 PPO 的 Actor 输入中移除当前角度、裕度和角增量历史 20 项。它的示教和 JSRL 专家前缀沿用全公开输入 B4，共享执行保护也使用实测反馈。","",
        "两端完整闭环受传感器近似影响。4 cm 栅格与全量雷达在个别翼面区域产生不同的保护时长。固定动作时序对齐和完整控制器的节拍差分别见开发记录与零样本评测。","",
        "[训练与源验证成本](source-costs.csv) · [完整路线分岔](../全线配对与反馈分岔.md) · [复现入口](../复现.md) · [物理台架原始记录](../mujoco-physics.json) · [配对考场注册](../target-protocol.json)",""]
    contents=(final/"Gazebo零样本终审结果.md").read_text().splitlines()
    lines+=contents[1:]
    lines+=["","![源域消融与主法逐初始化验证](source-ablation-validation.png)"]
    (final/"MuJoCo→Gazebo Sim2Sim终审验收报告.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":main()
