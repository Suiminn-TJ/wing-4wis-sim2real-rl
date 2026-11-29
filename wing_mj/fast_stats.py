"""Four paired target scenes with route-stratified resampling and unequal method rosters."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .fast_release import PROTOCOL, RELEASE
from .gazebo_stats import (MEASURES, aggregates, ci_rows, rliable_point, vector,
                           write_csv)
from .protocol import OUT, RUN

CONTRASTS=(('M1','B4'),('M1','B5'),('M1','M1-no-residual'),('M2','B4'),
           ('M2','B5'),('M2','M2-no-steer'),('M2','M1'))


def read_rows(root, protocol, release):
    registered={(method,fit,scene['seed'],field)
                for method,fits in protocol['method_fits'].items() for fit in fits
                for scene in protocol['scenarios'] for field in protocol['fields']}
    if len(registered)!=protocol['case_count'] or len(registered)!=release['target_cases']:
        raise ValueError('Registered and sealed target counts differ')
    scenes={r['seed']:r for r in protocol['scenarios']}
    rows={}
    for file in root.glob('*/*/attempts/*/attempt-*/sim2sim.json'):
        r=json.loads(file.read_bytes())
        method,fit,seed,field=key=r['method'],r['train_seed'],r['seed'],r['condition']
        if key not in registered or key in rows:
            raise ValueError(f'Unexpected or duplicated target result {key}')
        scene=scenes[seed]
        artifact=release['artifacts'][method]
        model=artifact['archive_sha256'] if fit is None else artifact[str(fit)]['manifest_sha256']
        if (r['release_sha256']!=model or r['protocol_sha256']!=release['target_protocol_sha256']
                or (r['route_angle'],r['layout'])!=(scene['angle'],scene['layout'])
                or [r['mu'],r['steer_rpm'],r['delay_ms']]!=scene['fields'][field]):
            raise ValueError(f'Target release, dose or scene mismatch in {file}')
        rows[key]=r
    if set(rows)!=registered:
        raise ValueError(f'{len(rows)}/{len(registered)} distinct formal results sealed')
    return rows


def registration():
    release=json.loads(RELEASE.read_bytes())
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()!=release['target_protocol_sha256']:
        raise ValueError('Target protocol changed after freeze')
    return json.loads(PROTOCOL.read_bytes()),release


def paired_indices(rng,scenes,draws,nfits):
    # Preserve each route's two places. Resampling the two actual scenes within
    # each route intentionally allows the initial-layout composition to vary.
    picks=np.tile(np.arange(len(scenes)),(draws,1))
    for angle in sorted({s['angle'] for s in scenes}):
        group=[i for i,s in enumerate(scenes) if s['angle']==angle]
        picks[:,group]=rng.choice(group,size=(draws,len(group)),replace=True)
    return picks,rng.integers(0,nfits,size=(draws,nfits))


def statistics(data,p):
    scenes=p['scenarios']
    fields=p['fields']
    roster=p['method_fits']
    arrays={m:np.asarray([[[vector(data[m,f,s['seed'],c]) for c in fields]
                            for s in scenes] for f in fits],dtype=float) for m,fits in roster.items()}
    draws=p['bootstrap']
    scene_samples,fit_samples=paired_indices(np.random.default_rng(p['bootstrap_seed']),scenes,draws,len(p['fits']))
    groups={'overall':list(range(len(scenes)))}
    for angle in sorted({s['angle'] for s in scenes}):
        group=[i for i,s in enumerate(scenes) if s['angle']==angle]
        groups[f'route{angle}']=group
        for i in group:
            groups[f"route{angle}_{scenes[i]['layout']}"]=[i]
    result=[]
    for scope,group in groups.items():
        cache={}
        def calculate(method,fits):
            key=method,tuple(fits)
            if key not in cache:
                a=arrays[method][[roster[method].index(f) for f in fits]]
                point=rliable_point(a,group)
                if len(group)==1:
                    sampled=np.full((draws,1),group[0],dtype=int)
                else:
                    sampled=scene_samples[:,group]
                boot=np.concatenate([aggregates(a,sampled[i:i+128],fit_samples[i:i+128])
                                     for i in range(0,draws,128)])
                cache[key]=(point,boot)
            return cache[key]

        def append(method,reference,kind,point,samples,conditions,left,right=()):
            variable=len(left)>1 or len(right)>1
            infer=len(group)>1 or variable
            basis=('route_stratified_scene_and_fit' if variable else 'route_stratified_scene') if len(group)>1 else (
                  'fixed_scene_fit_only' if variable else 'single_scene_descriptive')
            tags=dict(scope=scope,statistic=kind,method=method,reference=reference,n_scenes=len(group),
                      n_method_runs_per_condition=len(group)*len(left),n_reference_runs_per_condition=len(group)*len(right),
                      method_fits=list(left),reference_fits=list(right),uncertainty=basis)
            rows=ci_rows(point,samples,conditions,tags)
            for row in rows:
                if not infer:
                    row.update(low95=None,high95=None,finite_resamples=0)
            result.extend(rows)

        for m,fit in roster.items():
            point,boot=calculate(m,fit)
            append(m,None,'method',point,boot,fields,fit)
            append(m,'nominal','minus_nominal',point[1:]-point[0],boot[:,1:]-boot[:,0:1],fields[1:],fit,fit)
        for m,base in CONTRASTS:
            fm,fb=roster[m],roster[base]
            if None not in fm and None not in fb:
                both=[f for f in fm if f in fb]
                if not both: raise ValueError(f'No matched initialization for {m} and {base}')
                fm=fb=both
            a,ab=calculate(m,fm);b,bb=calculate(base,fb)
            append(m,base,'method_difference',a-b,ab-bb,fields,fm,fb)
    return result


def summarize(root,output):
    p,sealed=registration()
    data=read_rows(root,p,sealed)
    stats=statistics(data,p)
    output.mkdir(parents=True,exist_ok=True)
    rows=[data[m,f,s['seed'],c] for s in p['scenarios'] for c in p['fields']
          for m,fits in p['method_fits'].items() for f in fits]
    write_csv(output/'per-scenario.csv',rows)
    (output/'per-scenario.json').write_text(json.dumps(rows,allow_nan=False,indent=2)+'\n')
    write_csv(output/'iqm-paired-ci.csv',stats)
    return p,sealed,data,stats


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-root',type=Path,default=RUN/'fast-target')
    ap.add_argument('--out',type=Path,default=OUT/'fast')
    ns=ap.parse_args()
    summarize(ns.run_root,ns.out)
