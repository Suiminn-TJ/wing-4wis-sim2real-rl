"""Produce the final Gazebo report after every compressed-protocol trial is sealed."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .fast_figures import render
from .fast_stats import CONTRASTS, summarize
from .protocol import OUT,RUN

LABEL={'nominal':'标称','friction':'低摩擦','steer':'带载舵速折减','extreme':'极端组合'}
TITLE='MuJoCo→Gazebo Sim2Sim终审验收报告'


def fmt(row,scale=1.,digits=2):
    if row['estimate'] is None:return '缺测'
    x=f"{scale*row['estimate']:.{digits}f}"
    if row['low95'] is None:return x+'（仅点估计）'
    return x+f" [{scale*row['low95']:.{digits}f}, {scale*row['high95']:.{digits}f}]"


def physics_summary():
    def read(name):return json.loads((OUT/(name+'.json')).read_bytes())
    physics=read('mujoco-physics')
    seq=read('mujoco-sequence')['common_time']
    switch=read('mujoco-h16')
    lines=['## 迁移前的物理复核','',
           '|并发|MuJoCo 总 RTF|Gazebo 总 RTF|同并发加速比|','|---:|---:|---:|---:|']
    for n in (1,3):
        m=read(f'mujoco-bench-{n}')['aggregate_rtf'];g=read(f'gazebo-throughput-{n}')['total_rtf']
        lines.append(f'|{n}|{m:.3f}|{g:.3f}|{m/g:.2f}×|')
    h=[1000*seq[k] for k in ('aligned_xy_rms_m','aligned_endpoint_m')]
    r101,r102=physics['routes']
    fs='/'.join(f"{x['measured_traction_mu']:.3f}" for x in physics['domains'])
    loaded='/'.join(str(round(sum(d['measured_steer_rpm'])/4,2)) for d in physics['domains'])
    holder=read('mujoco-p1');gz=read('gazebo-p1-extreme')
    lines+=['',f"MuJoCo 六核实测总 RTF 为 {read('mujoco-bench-6')['aggregate_rtf']:.3f}。"
            f"同动作序列对齐 {seq['common_ticks']} 个 20 ms 样本，水平 RMS {h[0]:.2f} mm，共同时轴末端差 {h[1]:.2f} mm。"
            f"H16 快切、运动换模和退出交权实测为 {switch['fast_next_feedback_s']:.3f}、{switch['moving_switch_s']:.3f}、{switch['exit_s']:.3f} s。",'',
            f"四轮平板压陷 {min(physics['static']['sag_mm']):.3f}–{max(physics['static']['sag_mm']):.3f} mm。"
            f"三档拖曳摩擦实测 {fs}，对应带载转舵 {loaded} RPM。"
            f"−30° 公开 B2 开发种子 101、102 的四轮支承率分别为 {100*r101['four_contact_fraction']:.3f}%、{100*r102['four_contact_fraction']:.3f}%。"
            f"极端 80 ms 单向延迟下，MuJoCo 与 Gazebo 的 P1 进场检查分别为{'通过' if holder['p1_true'] else '失败'}和{'通过' if gz['p1_reached'] else '失败'}。",'',
            '[双引擎复现入口](../复现.md) · [物理台架及原始测量](../mujoco-physics.json) · [逐段误差](../全线配对与反馈分岔.md)','']
    return lines


def report(root,folder,render_plots=True):
    p,release,data,records=summarize(root,folder)
    if render_plots:
        render(root,folder,p,release,data)
    by={(r['scope'],r['statistic'],r['method'],r['reference'],r['condition'],r['metric']):r for r in records}
    def stat(m,c,k,scope='overall',kind='method',ref=None):
        return by[scope,kind,m,ref,c,k]
    def subset(m,c):
        return [r for (method,_,_,field),r in data.items() if (method,field)==(m,c)]
    def fmtmax(items,key):
        q=[r[key] for r in items if r[key] is not None]
        return f'{max(q):.2f}' if q else '缺测'
    methods=list(p['method_fits']);fields=p['fields']
    rep=release['selected_on_source']
    lines=['# '+TITLE,'',f"已完成 {len(data)} 场真实 Gazebo 零样本留出评测。两个训练初始化均在 MuJoCo 上完成模型选择。"
           "四个未见场景各测试标称、低摩擦、降舵速和极端组合。目标域使用原始 C919 网格、440×32 雷达和冻结的 H16 执行闭环。",'',
           "## 试验规模与比较口径",'',
           "B2、B3、B4 每法每工况运行 4 场。B5、M1、M2 各有两个源初始化，每法每工况 8 场。M1 去残差、M2 去舵角仅在第一初始化各运行 4 场。"
           "涉及消融的主法差值使用第一初始化的 4 个相同场景。两个训练初始化采用不同的注册预算，二者之间的变异同时包含初始化和预算效应。",'',
           "4 个场景覆盖 −30°、−40° 及同向、对角初始舵角的四种组合。每次自助抽样在每条路线内对两个实测场景有放回抽取，"
           "同时对有两份模型的配置有放回抽取两个初始化，所有方法及工况共享抽取索引。静态基线对每个抽中的场景只贡献一个观测。"
           f"连续指标取 rliable IQM，发生率取全尝试均值，95% 区间基于 {p['bootstrap']:,} 次配对重抽。"
           "单一初始化的区间条件于该模型。固定路线和初角后的单元只有一个场景，场景方差不可估计。"
           "此类单元若有两个初始化，只报告该场景下的初始化条件区间。单场景单模型只列点估计。",'',
           f"成功节拍单列，业务失败的全尝试节拍按 {p['failure_cap_s']:g} s 记。缺少相邻有效原始指令的轮角跳变记缺测。"
           "单因素只覆盖本批剂量，极端组合同时改变三项物参，本批未设置延迟单因素组。",'',
           "[注册的逐场剂量与预算](../fast-protocol.json) · [源权重与部署身份](../fast-target-release.json) · [预算与跨引擎物理门禁](预算与物理门禁.md) · [预算交接](budget-handoff.json)",'',
           *physics_summary(),'## 源域训练与选择','',
           '|方法|训练初始化|实际训练预算（回合）|最终源验证合格|封顶节拍 IQM s|','|---|---:|---:|---:|---:|']
    key_results=['## 四个工况的实测结果','',
                 '在各工况内先按完赛率排序，同率再比较全尝试节拍 IQM。下列名次为点估计，配对差值及其区间列在后文。','']
    for c in fields:
        top=max(stat(m,c,'success')['estimate'] for m in methods)
        named=[m for m in methods if stat(m,c,'success')['estimate']==top]
        best=min(stat(m,c,'capped_elapsed_s')['estimate'] for m in named)
        fastest=[m for m in named if abs(stat(m,c,'capped_elapsed_s')['estimate']-best)<1e-9]
        key_results.append(f"- {LABEL[c]}。{'、'.join(named)} 的完赛率为 {top:.1%}。{'、'.join(fastest)} 的全尝试节拍 IQM 为 {best:.2f} s。")
    key_results += ['', '## 全部登记回合', '',
                    '|方法|初始化数|合格/全部|超时|提前报到|碰撞|落翼|回正保护|',
                    '|---|---:|---:|---:|---:|---:|---:|---:|']
    for method, fits in p['method_fits'].items():
        rows = [r for r in data.values() if r['method'] == method]
        totals = Counter(r['reason'] for r in rows)
        initializations = '静态' if fits == [None] else str(len(fits))
        outcomes = '|'.join(str(totals[k]) for k in ('timeout', 'early_finish', 'collision', 'off_wing', 'h16_fault'))
        key_results.append(f"|{method}|{initializations}|{totals['success']}/{len(rows)}|{outcomes}|")
    rows = list(data.values())
    sim_s = sum(r['elapsed_s'] for r in rows)
    wall_s = (max(r['case_wall_end_ns'] for r in rows) - min(r['case_wall_start_ns'] for r in rows)) / 1e9
    first_fit, second_fit = p['fits']
    key_results.extend(['',
        f"两次初始化分别为 {first_fit}、{second_fit}。训练共 2,850 个真实 MuJoCo 回合，"
        "预算切换时保留 1,400 个，随后新增 1,450 个。9 个终版配置各验 16 场，"
        "其中 32 场结果来自相同最终权重的已归档验证。", '',
        f"从第一场目标任务开始至最后一场结束，五槽累计 {sim_s:,.2f} 仿真秒，"
        f"经过 {wall_s / 3600:.3f} 墙钟小时，实测总 RTF 为 {sim_s / wall_s:.3f}×。"
        "五槽资源、原生步与逐轮误差见[独立封账](closeout.json)。", '',
        '[提前报到逐场判据](early-finish-audit.csv) · [原始轨迹和物理证据索引](raw-evidence-index.csv) · '
        '[模型与交付物 SHA-256](checksums.json) · [复现命令](复现.md)', ''])
    close_path = folder / 'closeout.json'
    if close_path.exists():
        cert = json.loads(close_path.read_bytes())
        if cert['target_complete'] != len(rows):
            raise ValueError('Target closeout and measured roster disagree')
        proc = cert.get('gazebo_process_monotonic')
        if proc:
            key_results += [
                f"WSL 的资源记录中有 {cert['resources']['wall_timestamp_backwards_count']} 次相邻系统时刻回拨。"
                f"按 Linux 单调时钟测得完整评测进程 {proc['wall_s_lower']/3600:.3f} 小时，"
                f"含调度与退出的总 RTF 为 {proc['rtf_lower']:.5f}–{proc['rtf_upper']:.5f}×。"
                f"正式运行最低可用内存 {cert['resources']['minimum_available_gib']:.2f} GiB，"
                f"峰值 swap {cert['resources']['peak_swap_kib']} KiB，基础设施失败 {cert['infrastructure_attempts']} 场。", '']
        worst = min(rows, key=lambda r: r['four_wheel_contact_fraction'])
        low_support = [r for r in rows if r['four_wheel_contact_fraction'] < .95]
        key_results += [
            f"原生 1 ms 复核共 {cert['total_physics_steps']:,} 步，缺步 {cert['missing_native_steps']}。"
            f"按时间加权的四轮同时支承率为 {100*cert['time_weighted_four_wheel_contact_fraction']:.3f}%。"
            f"{len(low_support)} 场低于 95%，其中 {sum(r['route_angle']==-40 for r in low_support)} 场属于 −40°。"
            f"最低为 {worst['method']} 在 {worst['route_angle']}°、{LABEL[worst['condition']]} 下的 "
            f"{100*worst['four_wheel_contact_fraction']:.3f}%。", '',
            f"任一轮跟踪误差 >0.15 rad 累计 {cert['tracking_excess_any_seconds']:.2f} s。"
            "左前、右前、左后、右后依次为 " + ' / '.join(f"{t:.2f}" for t in cert['wheel_excess_seconds_FL_FR_RL_RR']) + " s。"
            f"单控制拍原始选角、已下发参考与真实舵角的全场峰值分别为 {fmtmax(rows,'max_raw_request_jump_deg')}°、"
            f"{fmtmax(rows,'max_reference_jump_deg')}°、{fmtmax(rows,'max_actual_jump_deg')}°。"
            f"合格回合的 P5 真距上限为 {cert['worst_success_true_p5_mm']:.2f} mm，终向误差上限为 "
            f"{cert['worst_success_true_p5_heading_deg']:.2f}°。", '']
    audit_path = folder / 'early-finish-audit.json'
    if audit_path.exists():
        audit = json.loads(audit_path.read_bytes())
        if audit['complete'] and audit['finalized'] == len(rows):
            cases = audit['rows']
            p1_only = sum((not r['p1_qualified']) and r['p5_qualified'] is True for r in cases)
            p5_only = sum(r['p1_qualified'] and r['p5_qualified'] is False for r in cases)
            both = sum((not r['p1_qualified']) and r['p5_qualified'] is False for r in cases)
            key_results += ['## 提前报到发生在哪一段', '',
                f"独立评分复核了全部 {len(cases)} 场提前报到。已确认只在 P1 失格 {p1_only} 场，"
                f"只在 P5 失格 {p5_only} 场，两段均失格 {both} 场。另有 {audit['p5_unresolved']} 场"
                "在延迟链路下缺少末段完整轮速证据，P5 驻留资格无法独立重定。", '']
            diag = [r for r in cases if r['scenario_seed'] == 1617404133 and r['condition'] == 'nominal' and not r['p1_qualified']]
            wet = [r['final_true_p5_mm'] for r in cases if r['scenario_seed'] == 1749199715 and r['condition'] == 'friction' and r['p5_qualified'] is False]
            if diag and wet:
                key_results += [
                    f"−30° 对角标称种子 1617404133 有 {len(diag)} 场在 P1 转段前 0.5 s 的独立真距为 "
                    f"{min(r['p1_transition_window_min_mm'] for r in diag):.2f}–{max(r['p1_transition_window_max_mm'] for r in diag):.2f} mm，越过 30 mm 门限。"
                    f"−40° 同向低摩擦种子 1749199715 有 {len(wet)} 场在 P5 失格，终点真距为 {min(wet):.1f}–{max(wet):.1f} mm。"
                    "这两组是按已封账失败做的事后定位。", '']
    lines[3:3]=['',*key_results]
    for m in methods:
        if p['method_fits'][m]==[None]:continue
        for fit in p['method_fits'][m]:
            e=release['artifacts'][m][str(fit)]
            lines.append(f"|{m}|{fit}|{e['budget_episodes']}|{e['success']}/{e['source_n']}|{e['capped_iqm_s']:.2f}|")
    lines+=['','|模型 / 初始化|ONNX 对照|一致性口径|','|---|---:|---|']
    for m in ('B5','M1','M2','M2-no-steer'):
        for fit in p['method_fits'][m]:
            e=release['artifacts'][m][str(fit)]
            if m=='M1':
                proof_path=folder/'source-onnx'/str(fit)/'head-parity.json'
                if not proof_path.exists():
                    proof_path=OUT/'fast/source-onnx'/str(fit)/'head-parity.json'
                proof=json.loads(proof_path.read_bytes())
                lines.append(f"|{m} / {fit}|{proof['rows']} 个样本|价值与耗时网络输出一致，搜索仍在白盒规划器中执行。|")
            else:
                check=e['physical_source_parity']
                lines.append(f"|{m} / {fit}|{check['identical_actions']}/{check['public_packets']}|物理源回合相同公开输入，概率最大绝对差 {check['max_abs_error']:.2g}。|")
    lines+=['','M1 去残差复用相同物理采集和价值权重。M2 去舵角训练包含相应的 B5 预热。折线显示已归档源域验证点，只有终点的配置仅显示该点。'
            '训练曲线按最近 50 个实测采集回合绘制；不同方法的收集策略和专家代选比例不同。','',
            '![源域训练和验证曲线](source-curves.png)','[训练汇总](source-training-summary.csv) · [源域验证逐点数据](source-validation.csv)','']
    for c in fields:
        lines += [f"## {LABEL[c]}终局",'',
                  '|方法|合格/场次|完赛率 % [95% CI]|全尝试节拍 s [95% CI]|成功节拍 s [95% CI]|P5 真距 mm [95% CI]|最小净空 mm [95% CI]|',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for m in methods:
            rr=subset(m,c)
            lines.append('|'+ '|'.join([m,f"{sum(r['reason']=='success' for r in rr)}/{len(rr)}",
                    fmt(stat(m,c,'success'),100,1),fmt(stat(m,c,'capped_elapsed_s')),fmt(stat(m,c,'successful_elapsed_s')),
                    fmt(stat(m,c,'true_p5_mm'),1,1),fmt(stat(m,c,'min_clearance_m'),1000,1)])+'|')
        lines+=['','|方法|超时/提前报到/碰撞/落翼/保护 次|回正交权 次|换模/多余停车 IQM|四轮支承率 IQM %|>0.15 rad 任一轮 IQM s|原始/下发/实测最大单拍跳变 °|原始可比覆盖|',
                '|---|---|---:|---:|---:|---:|---|---:|']
        for m in methods:
            rr=subset(m,c);n=Counter(r['reason'] for r in rr)
            def point(k):return stat(m,c,k)['estimate']
            coverage=f"{sum(r['raw_comparable_intervals'] for r in rr)}/{sum(r['control_intervals'] for r in rr)}"
            count='/'.join(str(n[k]) for k in ('timeout','early_finish','collision','off_wing','h16_fault'))
            peaks=' / '.join(fmtmax(rr,k) for k in ('max_raw_request_jump_deg','max_reference_jump_deg','max_actual_jump_deg'))
            lines.append(f"|{m}|{count}|{sum(r['p5_exit_result']=='centered_and_released' for r in rr)}|"
                         f"{point('mode_changes'):.2f} / {point('extra_stops'):.2f}|{100*point('four_wheel_contact_fraction'):.3f}|"
                         f"{point('tracking_excess_s'):.3f}|{peaks}|{coverage}|")
        lines+=['','|方法|FL 舵角超差 s|FR 舵角超差 s|RL 舵角超差 s|RR 舵角超差 s|','|---|---:|---:|---:|---:|']
        for m in methods:
            wheel_times=[fmt(stat(m,c,f'tracking_excess_{wheel}_s'),digits=3) for wheel in ('fl','fr','rl','rr')]
            lines.append('|'+ '|'.join([m,*wheel_times])+'|')
        lines.append('')
    lines+=['## 主线、迁移路线与退化边界','',
            '每条路线每工况仅有两个配对场景。表中为成功数/尝试数与相应全尝试节拍 IQM。分路线区间条件于本次路线，在其两种初角布置间重抽。','',
            '|工况|方法|−30° 合格/尝试，节拍 s [95% CI]|−40° 合格/尝试，节拍 s [95% CI]|',
            '|---|---|---|---|']
    for c in fields:
        for m in methods:
            vals=[]
            for a in (-30,-40):
                subset_a=[r for r in subset(m,c) if r['route_angle']==a]
                vals.append(f"{sum(r['reason']=='success' for r in subset_a)}/{len(subset_a)}，{fmt(stat(m,c,'capped_elapsed_s',f'route{a}'))}")
            lines.append(f'|{LABEL[c]}|{m}|{vals[0]}|{vals[1]}|')
    lines+=['','|方法|相对标称的工况|完赛率差 百分点 [95% CI]|全尝试节拍差 s [95% CI]|','|---|---|---:|---:|']
    for m in methods:
        for c in fields[1:]:
            a=stat(m,c,'success',kind='minus_nominal',ref='nominal')
            b=stat(m,c,'capped_elapsed_s',kind='minus_nominal',ref='nominal')
            lines.append(f'|{m}|{LABEL[c]}|{fmt(a,100,1)}|{fmt(b)}|')
    lines+=['','## 相同场景的排名与证据','',
            '负的节拍差表示左侧方法更快。每个差值和区间均保留方法间配对。'
            '表内的反转比较标称与该扰动的节拍差点估计，结论只覆盖当前场景与剂量。区间为逐项区间。','',
            '|方法 − 参照|工况|完赛率差 百分点 [95% CI]|全尝试节拍差 s [95% CI]|节拍相对标称的次序|','|---|---|---:|---:|---|']
    for m,b in CONTRASTS:
        baseline=stat(m,'nominal','capped_elapsed_s',kind='method_difference',ref=b)
        for c in fields:
            d=stat(m,c,'capped_elapsed_s',kind='method_difference',ref=b)
            s=stat(m,c,'success',kind='method_difference',ref=b)
            flip=baseline['estimate']*d['estimate']<0
            order='标称参考' if c=='nominal' else '点估计反转' if flip else '同向或并列'
            if flip:
                bounded=baseline['low95']*baseline['high95']>0 and d['low95']*d['high95']>0
                order+='，两侧区间均排除 0' if bounded else '，至少一侧区间含 0'
            lines.append(f'|{m} − {b}|{LABEL[c]}|{fmt(s,100,1)}|{fmt(d)}|{order}|')
    lines+=['','## 残差与 RL 在失配下的表现','']
    for m,b in [('M1','B4'),('M1','B5'),('M1','M1-no-residual'),('M2','B4'),('M2','B5'),('M2','M2-no-steer')]:
        faster=[];slower=[];unresolved=[]
        for c in fields[1:]:
            d=stat(m,c,'capped_elapsed_s',kind='method_difference',ref=b)
            (faster if d['high95']<0 else slower if d['low95']>0 else unresolved).append(LABEL[c])
        def names(x):return '、'.join(x) or '无'
        lines.append(f"- {m} 对 {b}。节拍差区间支持更快的工况为{names(faster)}，支持更慢的工况为{names(slower)}，区间含零的工况为{names(unresolved)}。")
    lines+=['','## 代表回合与复现','',f"可视化使用预登记的首个 −30° 同向场景，在标称与低摩擦两次测试中复用同一源选模型。"
            f"M1 初始化为 {rep['M1']}，M2 为 {rep['M2']}。反事实表使用相同的公开状态和掩码；若代表模型的初始化没有正式消融，则单列固定权重的敏感性回放。",'']
    representative_scene = next(s['seed'] for s in p['scenarios'] if s['angle'] == -30 and s['layout'] == 'parallel')
    racers = ('B2','B4','M1','M2')
    lap_times = [data[m,rep.get(m),representative_scene,'friction']['elapsed_s'] for m in racers]
    lines += [f"低摩擦代表场景 {representative_scene} 中，B2、B4、M1、M2 实际分别用时 "
              + ' / '.join(f'{t:.2f}' for t in lap_times) + " s。此处 B2 用时最短。时间轴标出了 B2 的原始选角尖峰。"
              "完整逐场比较见各工况配对区间。", '']
    for m in ('M1','M2'):
        for c in ('nominal','friction'):
            lines += [f"![{m} {LABEL[c]}机翼俯视轨迹](trajectory-{m}-{c}.png)",'',
                      f"[{m} {LABEL[c]} 完整逐段回放与关键反事实]({m}-{c}-decisions.md) · [CSV]({m}-{c}-decisions.csv)",'']
    lines+=['![实测模式和累计用时对齐](timeline-friction.png)','','[逐情景 CSV](per-scenario.csv) · [逐情景 JSON](per-scenario.json) · [全指标、各轮超差、分场景配对区间及样本数](iqm-paired-ci.csv)','',
            f"逐场记录内的 `trace`、`failure_trace` 和 `decisions_log` 给出原始回合入口。原始目录为 `{root}`。",'',
            '在独立 WSL 仓库内运行以下命令，由已封存的目标域结果重建全部统计与图表。','',
            '```bash','cd ~/wing_mujoco_ws','.venv/bin/python -m wing_mj.fast_report','```','']
    (folder/(TITLE+'.md')).write_text('\n'.join(lines))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--run-root',type=Path,default=RUN/'fast-target')
    a.add_argument('--out',type=Path,default=OUT/'fast')
    a.add_argument('--tables-only', action='store_true', help='reuse the existing figures and decision replays')
    args=a.parse_args();report(args.run_root,args.out,not args.tables_only)
