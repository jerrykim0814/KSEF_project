#!/usr/bin/env python3
"""Reproducible fixed-trait A/B/C experiments with matched event streams.

Default: 400 tissue cells, 30 days, 64 replicates per condition, no GA.
Experiment B uses two predeclared MHC suppression rates rather than claiming
that an arbitrary rate lies above an estimated threshold. C changes explicitly
listed mechanisms while holding other settings fixed. Independent ligand
evasion is retained in the revised background and disabled in the reference.

Raw records, signed fitness components, exact configurations and code hashes
are saved before inference. Statistical analysis is in paper_statistics.py.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import importlib
import inspect
import json
import multiprocessing
from pathlib import Path
import platform
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
MODEL_FILES=('parameters.py','signals.py','cell.py','virus.py','surveillance.py',
             'environment.py','simulation.py','fitness.py','evolution.py',
             'analysis.py','visualization.py','main.py')
SEEDS={'A':2026111801,'B':2026111802,'C':2026111803}
_MODELS={}
_CONFIGS={}
_META={}
_PARAMETER_SET=None
_SIMULATION=None
_EVALUATOR=None


def clean(value):
    if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)): return [clean(v) for v in value]
    if isinstance(value,(float,np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer): return int(value)
    if isinstance(value,np.bool_): return bool(value)
    if isinstance(value,Path): return str(value)
    return value


def save_json(path,value):
    path=Path(path)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def load_model(directory):
    global _PARAMETER_SET,_SIMULATION,_EVALUATOR
    directory=Path(directory).resolve()
    if str(directory) not in sys.path: sys.path.insert(0,str(directory))
    modules={name:importlib.import_module(name) for name in ('parameters','simulation','fitness')}
    for name,module in modules.items():
        if Path(module.__file__).resolve().parent!=directory:
            raise RuntimeError(f'Wrong backend imported for {name}: {module.__file__}')
    _PARAMETER_SET=modules['parameters'].ParameterSet
    _SIMULATION=modules['simulation'].Simulation
    _EVALUATOR=modules['fitness'].FitnessEvaluator
    if 'paired_streams' not in inspect.signature(_SIMULATION.run_replicate).parameters:
        raise RuntimeError('Backend must support process-separated paired_streams.')
    p=_PARAMETER_SET.default()
    if not hasattr(p.virus,'nk_ligand_downregulation_max'):
        raise RuntimeError('Use the explicitly bundled revised two-axis backend.')
    return p


def number_id(value): return f'{value:g}'.replace('.','p')


def make_design(cells=400,days=30.,high_rate=2.,only=None):
    configs={}; metadata={}
    def base(experiment,background='revised'):
        p=_PARAMETER_SET.default()
        p=p.copy_with(cells=p.cells.copy_with(n_cells=cells,carrying_capacity=float(cells)),
                      simulation=p.simulation.copy_with(t_max=days,seed=SEEDS[experiment]))
        if background=='mhc_only':
            p=p.copy_with(virus=p.virus.copy_with(nk_ligand_downregulation_rate=0.,
                                                 nk_ligand_downregulation_max=0.))
        return p.validate()
    def add(name,p,experiment,background,condition,depths,overrides=None,reference=None):
        p=p.copy_with(label=name).validate()
        configs[name]=p.to_dict()
        metadata[name]={'experiment':experiment,'background':background,'condition':condition,
                        'depths':depths,'mhc_rate':p.virus.mhc_downregulation_rate,
                        'mhc_max':p.virus.mhc_downregulation_max,
                        'ligand_max':p.virus.nk_ligand_downregulation_max,
                        'ctl_floor':p.immune.ctl_costimulation_floor,
                        'budget':p.immune.total_atp_budget,'overrides':overrides or {},
                        'reference_scenario':reference}
    if only in (None,'A'):
        rates=[.2,.4,.6,.8,1.,1.2,1.4,1.6,2.]
        for background in ('mhc_only','revised'):
            for rate in rates:
                p=base('A',background).with_path('virus.mhc_downregulation_rate',rate)
                add(f'A__{background}__rate_{number_id(rate)}',p,'A',background,
                    'mhc_rate_sweep',[1,2,3],{'virus.mhc_downregulation_rate':rate})
    if only in (None,'B'):
        rates=list(dict.fromkeys([.8,high_rate]))
        for background in ('mhc_only','revised'):
            for rate in rates:
                prefix=f'B__{background}__rate_{number_id(rate)}__budget_'
                for budget in [60.,80.,100.,150.,200.,400.]:
                    p=base('B',background).with_path('virus.mhc_downregulation_rate',rate)
                    p=p.with_path('immune.total_atp_budget',budget)
                    add(prefix+number_id(budget),p,'B',background,'budget_sweep',list(range(1,9)),
                        {'virus.mhc_downregulation_rate':rate,'immune.total_atp_budget':budget},
                        None if budget==100. else prefix+'100')
    if only in (None,'C'):
        interventions={
          'baseline':{},
          'mhc_axis_off':{'virus.mhc_downregulation_rate':0.,'virus.mhc_downregulation_max':0.},
          'ligand_axis_off':{'virus.nk_ligand_downregulation_rate':0.,'virus.nk_ligand_downregulation_max':0.},
          'both_axes_off':{'virus.mhc_downregulation_rate':0.,'virus.mhc_downregulation_max':0.,
                           'virus.nk_ligand_downregulation_rate':0.,'virus.nk_ligand_downregulation_max':0.},
          'mhc_rate_high_only':{'virus.mhc_downregulation_rate':1.6},
          'budget_rich_only':{'immune.total_atp_budget':400.},
          'budget_poor_only':{'immune.total_atp_budget':60.},
          'mhc_suppression_067':{'virus.mhc_downregulation_max':.67},
          'ctl_costimulation_independent':{'immune.ctl_costimulation_floor':1.},
        }
        for condition,overrides in interventions.items():
            p=base('C')
            for key,value in overrides.items(): p=p.with_path(key,value)
            add('C__revised__'+condition,p,'C','revised',condition,[1,2,3],overrides,
                None if condition=='baseline' else 'C__revised__baseline')
    return configs,metadata


def initialize_worker(configs,metadata,model_dir):
    global _CONFIGS,_META,_MODELS
    load_model(model_dir)
    _CONFIGS=configs;_META=metadata;_MODELS={}


def run_one(task):
    name,depth,replicate=task
    if name not in _MODELS:
        p=_PARAMETER_SET.from_dict(_CONFIGS[name])
        _MODELS[name]=(p,_SIMULATION(p),_EVALUATOR(p.fitness))
    p,sim,evaluator=_MODELS[name]
    result=sim.run_replicate(depth,replicate,record=False,paired_streams=True)
    parts=evaluator.evaluate_replicate(result.outcome,p.cells.n_cells,p.simulation.t_max,depth)
    components={key:float(value) for key,value in parts.benefits.items()}
    components.update({key:-float(value) for key,value in parts.costs.items()})
    fitness=max(p.fitness.min_fitness,parts.raw_fitness)
    components['floor_adjustment']=fitness-parts.raw_fitness
    if not np.isclose(sum(components.values()),fitness,atol=1e-12):
        raise AssertionError('Fitness decomposition failed')
    return {'experiment':_META[name]['experiment'],'background':_META[name]['background'],
            'scenario':name,'n_layers':depth,'replicate':replicate,'seed':result.seed,
            'fitness':fitness,'n_steps_run':result.n_steps_run,
            'outcome':result.outcome,'components':components}


def write_raw_csv(path,rows):
    core=['experiment','scenario','background','n_layers','replicate','seed','fitness','n_steps_run']
    keys=sorted({k for r in rows for k in r['outcome']})
    parts=sorted({k for r in rows for k in r['components']})
    fields=core+['outcome_'+k for k in keys]+['component_'+k for k in parts]
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:
            flat={k:row[k] for k in core}
            for prefix,items in [('outcome_',row['outcome']),('component_',row['components'])]:
                for key,value in items.items():
                    value=clean(value)
                    flat[prefix+key]=json.dumps(value) if isinstance(value,(list,dict)) else value
            writer.writerow(flat)


def verify_design(configs,metadata):
    p=_PARAMETER_SET.default()
    if not np.isclose(p.virus.mhc_downregulation_max,.9):
        raise AssertionError('Reference default MHC suppression unexpectedly changed')
    # Exact one-mechanism interventions: compare every leaf, excluding label.
    def leaves(d,prefix=''):
        result={}
        for key,value in d.items():
            path=prefix+key
            if isinstance(value,dict):result.update(leaves(value,path+'.'))
            else:result[path]=value
        return result
    c_baseline='C__revised__baseline'
    checks=[]
    if c_baseline in configs:
        baseline=leaves(configs[c_baseline])
        for name,meta in metadata.items():
            if meta['experiment']!='C':continue
            changed={k for k,v in leaves(configs[name]).items() if k!='label' and baseline[k]!=v}
            expected=set(meta['overrides'])
            if changed!=expected: raise AssertionError((name,changed,expected))
            checks.append({'scenario':name,'changed_paths':sorted(changed)})
    # All depths in an experiment share a replicate seed under paired_streams.
    first=next(iter(configs.values()))
    sim=_PARAMETER_SET.from_dict(first).simulation
    seed=[sim.derive_seed(0) for _ in (1,2,3)]
    return {'passed':True,'C_exact_changed_paths':checks,
            'paired_seed_example':seed,'no_infection_truth_gate_added':True,
            'source_model':'bundled revised independent-ligand and costimulation model'}


def analyze(output,bootstrap_samples):
    from paper_statistics import summarize_results
    manifest=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    rows=json.loads((output/'replicates.json').read_text(encoding='utf-8'))
    summary=summarize_results(rows,manifest['scenarios'],bootstrap_samples=bootstrap_samples,seed=9123)
    save_json(output/'summary.json',summary)
    # One compact CSV per experiment; all uncertainty remains in summary JSON.
    for experiment in sorted({r['experiment'] for r in rows}):
        groups=[g for g in summary['groups'] if g['experiment']==experiment]
        fields=['scenario','background','n_layers','n','fitness_mean','fitness_sem','fitness_ci_low','fitness_ci_high']
        with (output/f'{experiment}_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for g in groups:
                fs=g['fitness']
                w.writerow({'scenario':g['scenario'],'background':g['background'],'n_layers':g['n_layers'],
                    'n':fs['n'],'fitness_mean':fs['mean'],'fitness_sem':fs['sem'],
                    'fitness_ci_low':fs['ci95'][0],'fitness_ci_high':fs['ci95'][1]})
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir',type=Path,default=HERE/'model')
    ap.add_argument('--output',type=Path,default=ROOT/'results')
    ap.add_argument('--quick',action='store_true')
    ap.add_argument('--only',choices=['A','B','C'])
    ap.add_argument('--cells',type=int)
    ap.add_argument('--days',type=float)
    ap.add_argument('--replicates',type=int)
    ap.add_argument('--workers',type=int,default=16)
    ap.add_argument('--evasion-rate',type=float,default=2.,help='Predeclared high-rate regime for B; not automatically an A threshold')
    ap.add_argument('--bootstrap-samples',type=int,default=20000)
    ap.add_argument('--skip-analysis',action='store_true')
    ap.add_argument('--analyze-only',action='store_true')
    args=ap.parse_args()
    if args.bootstrap_samples<200:ap.error('bootstrap-samples must be >=200')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    if args.analyze_only:
        analyze(output,args.bootstrap_samples);print('ANALYSIS_COMPLETE',output,flush=True);return
    if (output/'manifest.json').exists():
        raise FileExistsError('Choose a new output directory; existing experiment records are preserved.')
    cells=args.cells or (200 if args.quick else 400)
    days=args.days or (18. if args.quick else 30.)
    reps=args.replicates or (8 if args.quick else 64)
    if cells<10 or days<=0 or reps<2 or args.workers<1 or args.evasion_rate<0:
        ap.error('Require cells>=10, days>0, replicates>=2, workers>=1, evasion-rate>=0')
    load_model(args.model_dir)
    configs,metadata=make_design(cells,days,args.evasion_rate,args.only)
    verification=verify_design(configs,metadata)
    save_json(output/'design_validation.json',verification)
    tasks=[(name,n,r) for name,meta in metadata.items() for n in meta['depths'] for r in range(reps)]
    economy=[]
    for name,meta in metadata.items():
        if meta['experiment']=='B':
            for row in _PARAMETER_SET.from_dict(configs[name]).atp_table(meta['depths']):
                economy.append({'scenario':name,**row})
    save_json(output/'resource_economy.json',economy)
    manifest={'profile':'quick' if args.quick else 'full','cells':cells,'days':days,
        'replicates_per_condition':reps,'workers':args.workers,'seeds':SEEDS,
        'scenarios':metadata,'parameters':configs,'expected_evaluations':len(tasks),
        'model_directory':str(args.model_dir.resolve()),'python':sys.version,'numpy':np.__version__,
        'platform':platform.platform(),'model_source_sha256':{f:hashlib.sha256((args.model_dir/f).read_bytes()).hexdigest() for f in MODEL_FILES},
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'randomization':'same experiment-level replicate seed; process/layer/time-indexed random streams; within-process state-dependent draws may differ',
        'inference':'separate experiment-wise families of all planned fitness layer/intervention contrasts; no claim of combined A+B+C FWER',
        'B_design':'predeclared rates 0.8 and high-rate endpoint; not selected as an established A threshold',
        'biological_scope':'fixed default host traits; normalized resources; hypothetical layers; uncalibrated coefficients; no GA or host-pathogen coevolution',
        'C_design':'listed changes only, both_axes_off explicitly a joint intervention; no legacy confounded presets'}
    save_json(output/'manifest.json',manifest)
    save_json(output/'status.json',{'state':'running','completed':0,'target':len(tasks)})
    print(f'CONFIG cells={cells} days={days} reps={reps} tasks={len(tasks)} workers={args.workers}',flush=True)
    started=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),
        initializer=initialize_worker,initargs=(configs,metadata,str(args.model_dir.resolve()))) as pool:
        with (output/'replicates.ndjson').open('w',encoding='utf-8') as log:
            futures=[pool.submit(run_one,t) for t in tasks]
            for future in as_completed(futures):
                row=future.result();rows.append(row)
                log.write(json.dumps(clean(row),allow_nan=False)+'\n')
                if len(rows)%128==0 or len(rows)==len(tasks):
                    log.flush()
                    status={'state':'running','completed':len(rows),'target':len(tasks),'elapsed_seconds':time.perf_counter()-started}
                    save_json(output/'status.json',status)
                    print('PROGRESS',status,flush=True)
    rows.sort(key=lambda r:(r['experiment'],r['scenario'],r['n_layers'],r['replicate']))
    save_json(output/'replicates.json',rows)
    write_raw_csv(output/'replicates.csv',rows)
    save_json(output/'status.json',{'state':'raw_complete','completed':len(rows),'target':len(tasks),'elapsed_seconds':time.perf_counter()-started})
    if not args.skip_analysis:analyze(output,args.bootstrap_samples)
    save_json(output/'status.json',{'state':'complete' if not args.skip_analysis else 'raw_complete',
        'completed':len(rows),'target':len(tasks),'elapsed_seconds':time.perf_counter()-started})
    print('COMPLETE',output,flush=True)


if __name__=='__main__':
    multiprocessing.freeze_support()
    main()
