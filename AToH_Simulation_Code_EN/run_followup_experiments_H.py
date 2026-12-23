#!/usr/bin/env python3
"""Follow-up experiments D, E, F, G (added 2026-11-21) for the CTL-NK study.

These answer the main weaknesses found in the A/B/C results. They reuse the
same model, worker, raw-record format and statistics as run_paper_experiments.py
so the outputs can be read by the same notebook and paper_statistics.py.

D  Ligand-evasion dose sweep (fixes: revised background was only ever tested
   at the two extremes, ligand suppression 0 vs 0.9, and 0.9 floors survival).
   ligand_max {0, 0.25, 0.5, 0.75, 0.9} x MHC rate {0.8, 2.0}, n = 1..3.
   Reference for each rate: ligand_max = 0 (no ligand evasion).

E  NK detection-threshold sensitivity (fixes: at slow MHC loss NK never
   engages an infected cell, so n=1 and n=2 are identical by construction).
   NK detection threshold {0.28 default, 0.20, 0.14} x background
   {mhc_only, revised} x MHC rate {0.2, 0.8, 2.0}, n = 1, 2.
   Reference: default threshold 0.28 at the same background and rate.

F  High-replicate repeat of key unresolved contrasts (fixes: 64 replicates
   cannot resolve the C baseline or the A transition region).
   revised rate 0.8 (= C baseline) and mhc_only rates 1.2, 1.4, 1.6; n = 1..3;
   256 replicates each, new seed base.

G  Optimistic hypothetical layers (fixes: n >= 3 might lose only because its
   extrapolation rules were chosen to be unfavourable - circular reasoning).
   All decay/growth extrapolation factors set to 1, so NK2... are copies of NK
   on fresh independent channels. background {mhc_only, revised} x
   {default rules, optimistic rules} x budget {100, 400}; MHC rate 2.0;
   n = 1..4. Reference: default rules at the same background and budget.

H  Direct CTL impairment without extra MHC-I loss (added 2026-11-21, last
   addition). Viruses can also weaken CTLs themselves (e.g. T-cell
   exhaustion, viral immunosuppressive cytokines), which leaves MHC-I and
   therefore NK's missing-self signal unchanged. Tests whether NK helps
   whenever CTL is weak, or only when CTL is evaded through MHC-I loss.
   CTL kill-probability factor {1.0, 0.75, 0.5, 0.25} (x default 0.85) x
   MHC rate {0, 0.8, 2.0}; MHC-only background (no ligand evasion); n = 1, 2.
   Reference: factor 1.0 at the same MHC rate. Static weakening from day 0
   is a simplification of exhaustion, which develops over weeks.

Usage (from the package directory):
  python code/run_followup_experiments.py --output followup_results/full_01 --workers 4
  python code/run_followup_experiments.py --only D --output followup_results/D_only --workers 4
  python code/run_followup_experiments.py --quick --output followup_results/quick_01
  python code/run_followup_experiments.py --only H --output followup_results/H_full --workers 4
Every new simulation run needs a NEW output directory (existing ones are kept).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_paper_experiments as base_runner  # noqa: E402  (shared worker + I/O)

FOLLOWUP_SEEDS = {'D': 2026112101, 'E': 2026112102, 'F': 2026112103, 'G': 2026112104,
                  'H': 2026112105}
CTL_KILL_FACTORS = (1.0, 0.75, 0.5, 0.25)
F_REPLICATES = 256

# Extrapolation factors that make every hypothetical layer as good as NK.
OPTIMISTIC_LAYER_RULES = {
    'immune.novelty_decay': 1.0, 'immune.efficacy_decay': 1.0,
    'immune.sensitivity_decay': 1.0, 'immune.fp_growth': 1.0,
    'immune.threshold_growth': 1.0, 'immune.delay_growth': 1.0,
    'immune.pathology_growth': 1.0,
    'signals.hypothetical_amplitude_decay': 1.0,
    'signals.hypothetical_noise_growth': 1.0,
    'signals.hypothetical_baseline_growth': 1.0,
}


def make_followup_design(cells=400, days=30., reps=64, f_reps=F_REPLICATES, only=None):
    P = base_runner._PARAMETER_SET
    configs, metadata = {}, {}
    nid = base_runner.number_id

    def base(experiment, background='revised'):
        p = P.default()
        p = p.copy_with(cells=p.cells.copy_with(n_cells=cells, carrying_capacity=float(cells)),
                        simulation=p.simulation.copy_with(t_max=days, seed=FOLLOWUP_SEEDS[experiment]))
        if background == 'mhc_only':
            p = p.copy_with(virus=p.virus.copy_with(nk_ligand_downregulation_rate=0.,
                                                   nk_ligand_downregulation_max=0.))
        return p.validate()

    def add(name, p, experiment, background, condition, depths, overrides, reference, n_reps):
        p = p.copy_with(label=name).validate()
        configs[name] = p.to_dict()
        metadata[name] = {
            'experiment': experiment, 'background': background, 'condition': condition,
            'depths': depths, 'replicates': n_reps,
            'mhc_rate': p.virus.mhc_downregulation_rate,
            'mhc_max': p.virus.mhc_downregulation_max,
            'ligand_max': p.virus.nk_ligand_downregulation_max,
            'ctl_floor': p.immune.ctl_costimulation_floor,
            'budget': p.immune.total_atp_budget,
            'nk_detection_threshold': p.immune.nk_template.detection_threshold,
            'nk_inhibition_threshold': p.immune.nk_inhibition_threshold,
            'overrides': overrides, 'reference_scenario': reference}

    def apply(p, overrides):
        for key, value in overrides.items():
            p = p.with_path(key, value)
        return p

    if only in (None, 'D'):
        for rate in (0.8, 2.0):
            prefix = f'D__rate_{nid(rate)}__ligand_'
            for lig in (0.0, 0.25, 0.5, 0.75, 0.9):
                ov = {'virus.mhc_downregulation_rate': rate,
                      'virus.nk_ligand_downregulation_max': lig}
                if lig == 0.0:
                    ov['virus.nk_ligand_downregulation_rate'] = 0.0
                background = 'mhc_only' if lig == 0.0 else 'revised'
                add(prefix + nid(lig), apply(base('D'), ov), 'D', background,
                    'ligand_dose', [1, 2, 3], ov,
                    None if lig == 0.0 else prefix + '0', reps)

    if only in (None, 'E'):
        for background in ('mhc_only', 'revised'):
            for rate in (0.2, 0.8, 2.0):
                prefix = f'E__{background}__rate_{nid(rate)}__nkthr_'
                for thr in (0.28, 0.20, 0.14):
                    ov = {'virus.mhc_downregulation_rate': rate,
                          'immune.nk_template.detection_threshold': thr}
                    add(prefix + nid(thr), apply(base('E', background), ov), 'E', background,
                        'nk_detection_threshold', [1, 2], ov,
                        None if thr == 0.28 else prefix + '0p28', reps)

    if only in (None, 'F'):
        for background, rate in (('revised', 0.8), ('mhc_only', 1.2),
                                 ('mhc_only', 1.4), ('mhc_only', 1.6)):
            ov = {'virus.mhc_downregulation_rate': rate}
            add(f'F__{background}__rate_{nid(rate)}', apply(base('F', background), ov), 'F',
                background, 'high_replicate', [1, 2, 3], ov, None, f_reps)

    if only in (None, 'G'):
        for background in ('mhc_only', 'revised'):
            for budget in (100.0, 400.0):
                prefix = f'G__{background}__budget_{nid(budget)}__'
                for rules in ('default', 'optimistic'):
                    ov = {'virus.mhc_downregulation_rate': 2.0,
                          'immune.total_atp_budget': budget}
                    if rules == 'optimistic':
                        ov.update(OPTIMISTIC_LAYER_RULES)
                    add(prefix + rules, apply(base('G', background), ov), 'G', background,
                        f'{rules}_layer_rules', [1, 2, 3, 4], ov,
                        None if rules == 'default' else prefix + 'default', reps)
    if only in (None, 'H'):
        ctl_default = P.default().immune.ctl_template.base_kill_probability
        for rate in (0.0, 0.8, 2.0):
            prefix = f'H__mhc_only__rate_{nid(rate)}__ctlkill_'
            for factor in CTL_KILL_FACTORS:
                ov = {'virus.mhc_downregulation_rate': rate,
                      'immune.ctl_template.base_kill_probability': round(ctl_default * factor, 6)}
                add(prefix + nid(factor), apply(base('H', 'mhc_only'), ov), 'H', 'mhc_only',
                    'ctl_impairment', [1, 2], ov,
                    None if factor == 1.0 else prefix + '1', reps)
    return configs, metadata


def verify_followup_design(configs, metadata):
    """Each non-reference scenario may differ from its reference only in the
    fields listed in its overrides (plus label)."""
    def leaves(d, prefix=''):
        out = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out.update(leaves(v, prefix + k + '.'))
            else:
                out[prefix + k] = v
        return out
    checks = []
    for name, meta in metadata.items():
        ref = meta['reference_scenario']
        if not ref:
            continue
        a, b = leaves(configs[ref]), leaves(configs[name])
        changed = {k for k in b if k != 'label' and a.get(k) != b[k]}
        # A field may differ only if this scenario or its reference sets it.
        allowed = set(meta['overrides']) | set(metadata[ref]['overrides'])
        unexpected = {k for k in changed if k not in allowed}
        if unexpected:
            raise AssertionError((name, sorted(unexpected)))
        checks.append({'scenario': name, 'reference': ref, 'changed_paths': sorted(changed)})
    default = base_runner._PARAMETER_SET.default()
    if not np.isclose(default.immune.nk_inhibition_threshold, 0.5):
        raise AssertionError('Default NK inhibition threshold changed; A/B/C would not reproduce')
    return {'passed': True, 'reference_checks': checks}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model-dir', type=Path, default=HERE / 'model')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--only', choices=['D', 'E', 'F', 'G', 'H'])
    ap.add_argument('--quick', action='store_true', help='200 cells, 18 days, 8 reps (F: 16): workflow check only')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--bootstrap-samples', type=int, default=20000)
    ap.add_argument('--skip-analysis', action='store_true')
    ap.add_argument('--analyze-only', action='store_true')
    args = ap.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        base_runner.analyze(output, args.bootstrap_samples)
        print('ANALYSIS_COMPLETE', output, flush=True)
        return
    if (output / 'manifest.json').exists():
        raise FileExistsError('Choose a new output directory; existing experiment records are preserved.')
    cells, days, reps, f_reps = (200, 18., 8, 16) if args.quick else (400, 30., 64, F_REPLICATES)
    base_runner.load_model(args.model_dir)
    configs, metadata = make_followup_design(cells, days, reps, f_reps, args.only)
    base_runner.save_json(output / 'design_validation.json', verify_followup_design(configs, metadata))
    tasks = [(name, n, r) for name, meta in metadata.items()
             for n in meta['depths'] for r in range(meta['replicates'])]
    model_files = base_runner.MODEL_FILES
    manifest = {
        'profile': 'quick' if args.quick else 'full', 'cells': cells, 'days': days,
        'replicates_per_condition': reps, 'replicates_experiment_F': f_reps,
        'workers': args.workers, 'seeds': FOLLOWUP_SEEDS,
        'scenarios': metadata, 'parameters': configs, 'expected_evaluations': len(tasks),
        'model_directory': str(args.model_dir.resolve()), 'python': sys.version,
        'numpy': np.__version__, 'platform': platform.platform(),
        'model_source_sha256': {f: hashlib.sha256((args.model_dir / f).read_bytes()).hexdigest()
                                for f in model_files},
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'optimistic_layer_rules': OPTIMISTIC_LAYER_RULES,
        'note': ('Follow-up D/E/F/G. Same model as A/B/C plus a configurable NK inhibition '
                 'threshold (default 0.50 = original) and NK kill/veto diagnostics; '
                 'defaults reproduce A/B/C bit-for-bit.'),
        'inference': 'one simultaneous family per experiment (D, E, F, G separately)'}
    base_runner.save_json(output / 'manifest.json', manifest)
    print(f'CONFIG cells={cells} days={days} reps={reps} F_reps={f_reps} tasks={len(tasks)} '
          f'workers={args.workers}', flush=True)
    started = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=base_runner.initialize_worker,
                             initargs=(configs, metadata, str(args.model_dir.resolve()))) as pool:
        with (output / 'replicates.ndjson').open('w', encoding='utf-8') as log:
            futures = [pool.submit(base_runner.run_one, t) for t in tasks]
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                log.write(json.dumps(base_runner.clean(row), allow_nan=False) + '\n')
                if len(rows) % 256 == 0 or len(rows) == len(tasks):
                    log.flush()
                    status = {'state': 'running', 'completed': len(rows), 'target': len(tasks),
                              'elapsed_seconds': time.perf_counter() - started}
                    base_runner.save_json(output / 'status.json', status)
                    print('PROGRESS', status, flush=True)
    rows.sort(key=lambda r: (r['experiment'], r['scenario'], r['n_layers'], r['replicate']))
    base_runner.save_json(output / 'replicates.json', rows)
    base_runner.write_raw_csv(output / 'replicates.csv', rows)
    if not args.skip_analysis:
        base_runner.analyze(output, args.bootstrap_samples)
    base_runner.save_json(output / 'status.json', {
        'state': 'complete' if not args.skip_analysis else 'raw_complete',
        'completed': len(rows), 'target': len(tasks),
        'elapsed_seconds': time.perf_counter() - started})
    print('COMPLETE', output, flush=True)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
