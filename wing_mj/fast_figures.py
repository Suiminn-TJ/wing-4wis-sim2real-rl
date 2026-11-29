"""Source-selected trajectories, timeline and same-state counterfactuals for the compressed roster."""
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from gate_b.planning.model import estimate_time, option
from gate_b.planning.policy import Planner, load_policy
from gate_b.tournament_eval.bundle import locate
from gate_b.tournament_eval.deployment import TournamentActor
from gate_scene.geometry import WingSurface
from .fast_release import BUNDLES
from .gazebo_eval import ARCHIVED
from .gazebo_figures import plt,style,trajectory,timeline
from .gazebo_replay import ablated,decisions
from .gazebo_stats import write_csv
from .protocol import RUN

WHEELS=('fl','fr','rl','rr')
VARIANTS={'M1':'M1-no-residual','M2':'M2-no-steer'}


def counterfactual(row,replay,protocol):
    _,requests,records=replay
    method,fit=row['method'],row['train_seed']
    variant=VARIANTS[method]
    manifest=locate(BUNDLES,method,fit)
    timing=json.loads((ARCHIVED/'B4/static/timing.json').read_bytes())['coefficients']
    with ExitStack() as stack:
        exact=stack.enter_context(TournamentActor(manifest,method,fit))
        if fit in protocol['method_fits'][variant]:
            other=stack.enter_context(TournamentActor(locate(BUNDLES,variant,fit),variant,fit))
            label=f'{variant} 同初始化正式消融'
        elif method=='M2':
            other=exact
            label='同一 M2 主网络输入遮挡'
        else:
            planner=load_policy(manifest.parent/'model.json')
            other=Planner('M1-no-residual',planner.coefficients,planner.network)
            label='同一 M1 固定价值与参数，仅关闭残差修正'
        for req,r in zip(requests,records,strict=True):
            x=np.asarray(req['public'],dtype=np.float32)
            mask=np.asarray(req['masks'],dtype=bool)
            if exact.act(x,mask)!=r['requested']:
                raise ValueError('Frozen primary did not reproduce its recorded action')
            action=int(other.act(ablated(x) if method=='M2' else x,mask))
            if not mask[action]:
                raise ValueError('Counterfactual produced an illegal action')
            main_time=estimate_time(option(x,r['requested']),timing)
            other_time=estimate_time(option(x,action),timing)
            r.update(counterfactual_action=action,counterfactual_changed=action!=r['requested'],
                     counterfactual_method=label,counterfactual_fit=fit,
                     model_requested_s=main_time,model_alternative_s=other_time,
                     model_alternative_minus_requested_s=other_time-main_time)
    return label


def save_replay(folder,row,replay,protocol):
    ticks,_,records=replay
    label=counterfactual(row,replay,protocol)
    name=f"{row['method']}-{row['condition']}-decisions"
    write_csv(folder/(name+'.csv'),records)
    lines=[f"# {row['method']} 逐决策回放","",
           f"场景 {row['seed']}，{row['condition']}，源域选定初始化 {row['train_seed']}。舵角顺序是 FL、FR、RL、RR。"
           f"请求前列为策略当拍可见的四轮反馈；到线首拍列为同一选项首个命令送达后 20 ms 控制拍末的四轮实测反馈。换模、主动执行与退出按实际到达底盘的命令计时。每行净空是该决策内 20 ms 真值评分的最小值，全回合 1 ms 真值最小净空为 {row['min_clearance_m']*1000:.1f} mm。","",
           f"共 {len(records)} 个决策、{len(ticks):,} 个连续控制拍，选项历时合计 {sum(r['tau_s'] for r in records):.2f} s。",'',
           "|请求 s|前往|请求前板端舵角 °|请求时停稳|到线首拍末 s / 实测舵角 °|合法 A0–A6|请求 / 执行|模式 / 支点|选项 s|换模 s|主动执行 s|回正交权 s|净空 mm|反事实|",
           "|---:|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|"]
    for r in records:
        angles='/'.join(f"{r[w+'_deg']:.1f}" for w in WHEELS)
        wire='未送达'
        if r['wire_first_s'] is not None:
            wire_angles='/'.join(f"{r['wire_'+w+'_deg']:.1f}" for w in WHEELS)
            wire=f"{r['wire_first_s']:.2f} / {wire_angles}"
        lines.append(f"|{r['start_s']:.2f}|P{r['leg_before']+1}|{angles}|{int(r['settled'])}|{wire}|{r['legal_mask']}|"
                     f"A{r['requested']} / A{r['executed']}|{r['modes']} / {r['pivots']}|{r['tau_s']:.2f}|"
                     f"{r['switch_s']:.2f}|{r['active_s']:.2f}|{r['exit_s']:.2f}|{1000*r['clearance_min_20ms_m']:.1f}|A{r['counterfactual_action']}|")
    changed=[r for r in records if r['counterfactual_changed']]
    picked=[]
    for key in (lambda r:r['clearance_min_20ms_m'],lambda r:-abs(r['model_alternative_s']-r['model_requested_s']),
                lambda r:-r['switch_s']):
        remain=[r for r in changed if r not in picked] or [r for r in records if r not in picked]
        if remain: picked.append(min(remain,key=key))
    lines+=['','## 同一公开状态的反事实','',
            f'主策略重放 {len(records)}/{len(records)} 次一致。{label}在相同合法掩码下改变 {len(changed)} 个动作。'
            '两种动作的预测历时均来自冻结的 B4 标定模型。替代分支只重放本拍决策，实际执行耗时与净空仅对原选项有测量。','']
    if row['method']=='M2':
        lines+=['遮挡将当前四轮舵角、角度裕度及最近三次决策的四轮舵角增量置零。保留公开里程计和本拍实测合法掩码。'
                + ('本次重放两侧共用主网络权重，记录输入敏感性。' if row['train_seed'] not in protocol['method_fits']['M2-no-steer']
                   else '本次重放使用同一训练初始化独立冻结的去舵角网络。'),'']
    for r in picked:
        lines.append(f"- {r['start_s']:.2f} s 前往 P{r['leg_before']+1}，主动作 A{r['requested']}，替代动作 A{r['counterfactual_action']}。"
                     f"两项预测为 {r['model_requested_s']:.2f} s 和 {r['model_alternative_s']:.2f} s，替代减主动作 {r['model_alternative_minus_requested_s']:+.2f} s。"
                     f"主选项实测 {r['tau_s']:.2f} s，最小净空 {r['clearance_min_20ms_m']*1000:.1f} mm。")
    (folder/(name+'.md')).write_text('\n'.join(lines)+'\n')


def validation(point,method):
    if method.startswith('M1'):
        return point['variants'].get(method.lower())
    if method.startswith('M2'):
        return point.get('validation')
    return point if 'success' in point and 'n' in point else None


def source_curves(folder,protocol,source=RUN):
    main=('B5','M1','M2')
    all_methods=(*main,'M1-no-residual','M2-no-steer')
    historical=[];training=[]
    fig,axes=plt.subplots(3,3,figsize=(12.5,8.7),sharex='col',squeeze=False)
    for method in all_methods:
        col=main.index(method.split('-')[0])
        group='m1' if method.startswith('M1') else method.lower()
        for fi,fit in enumerate(protocol['method_fits'][method]):
            budget=protocol['training'][str(fit)]['M1' if method.startswith('M1') else method]
            area=source/str(fit)/group
            final=json.loads((area/'fast-selection.json').read_bytes())
            if final['episodes']!=budget:
                raise ValueError('Source checkpoint differs from registered budget')
            style_={'color':f'C{fi}','linestyle':'--' if '-' in method else '-',
                    'label':f"{fit} {method}"}
            if method!='M1-no-residual':
                success=[];time=[]
                for i in range(budget):
                    row=json.loads((area/'episodes'/f'{i:05d}'/'episode.json').read_bytes())
                    if row['assignment']['id']!=i:raise ValueError('Noncontiguous source episodes')
                    success.append(int(row['success']))
                    time.append(float(row['elapsed_s']) if row['success'] else 135.)
                width=50
                y=np.convolve(success,np.ones(width)/width,mode='valid')
                axes[0,col].plot(np.arange(width,budget+1),y,lw=1.2,**style_)
                training.append(dict(method=method,fit=fit,episodes=budget,source_success=sum(success),
                                     source_capped_time_mean_s=float(np.mean(time))))
            checks={}
            pattern='fit-*/validation.json' if method.startswith('M1') else 'fit-*.json'
            for path in area.glob(pattern):
                old=json.loads(path.read_bytes())
                score=validation(old,method)
                if score and old['episodes']<=budget:
                    checks[old['episodes']]=score
            checks[budget]=validation(final,method)
            if not checks[budget]:raise ValueError('Missing final source validation')
            xs=sorted(checks)
            for n in xs:
                v=checks[n]
                historical.append(dict(method=method,fit=fit,episodes=n,final_budget=n==budget,n_validation=v['n'],
                                       successes=v['success'],capped_time_iqm_s=v['capped_iqm_s']))
            # A hollow ring, plus and cross remain distinct at coincident validation points.
            marker='x' if '-' in method else '+' if fi else 'o'
            marks=dict(marker=marker,ms=7,markerfacecolor='none',markeredgewidth=1.35)
            axes[1,col].plot(xs,[checks[n]['success']/checks[n]['n'] for n in xs],**marks,**style_)
            axes[2,col].plot(xs,[checks[n]['capped_iqm_s'] for n in xs],**marks,**style_)
    for col,method in enumerate(main):
        axes[0,col].set_title(method)
        axes[0,col].set_ylim(-.05,1.05);axes[1,col].set_ylim(-.05,1.05)
        axes[2,col].set_xlabel('Source training episodes')
        axes[2,col].legend(fontsize=6.5,frameon=False)
    axes[0,0].set_ylabel('Training success\n50-episode moving mean')
    axes[1,0].set_ylabel('Source validation\nsuccess fraction')
    axes[2,0].set_ylabel('Source validation\ncapped IQM time (s)')
    fig.tight_layout();fig.savefig(folder/'source-curves.png');plt.close(fig)
    write_csv(folder/'source-validation.csv',historical)
    write_csv(folder/'source-training-summary.csv',training)


def render(root,out,p,release,data):
    style()
    scene=next(s for s in p['scenarios'] if s['angle']==-30 and s['layout']=='parallel')
    fit=release['selected_on_source']
    surface=WingSurface()
    for field in ('nominal','friction'):
        rows=[];replays=[]
        for method in ('B2','B4','M1','M2'):
            row=data[method,fit.get(method),scene['seed'],field]
            rep=decisions(root,row)
            if method in VARIANTS:
                trajectory(out,row,rep,surface)
                save_replay(out,row,rep,p)
            rows.append(row);replays.append(rep)
        if field=='friction':timeline(out,rows,replays)
    source_curves(out,p)
