"""Reproducible six-weight OAT sensitivity; never reruns infection trajectories.

Python 3.11+, NumPy. CLI defaults resolve relative to this portable package.
All intervals are newly computed, simultaneous over within-scenario layer pairs
and the 13 tested settings, with independent experiment resampling blocks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np

WEIGHT_NAMES = ['clearance', 'atp', 'immunopathology', 'tissue_loss', 'layer_cost', 'failure']
WEIGHT_LABELS = ['Time to clearance', 'Resource cost', 'Immunopathology', 'Tissue loss', 'Layer maintenance', 'Failure to clear infection']
BASE_WEIGHTS = np.array([0.35, 0.30, 0.40, 0.45, 0.02, 0.25], dtype=float)
TIE_TOLERANCE = 1e-12


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_bool(value):
    if value == 'True':
        return True
    if value == 'False':
        return False
    raise ValueError(f'Expected True/False, received {value!r}')


def score_outcome(row, weights=BASE_WEIGHTS, *, n_cells=400, horizon=30.0,
                  reference_time=12.0, reference_atp=100.0, floor=-5.0):
    """Independent outcome-based equation, including censored clearance time."""
    raw_time = float(row['outcome_clearance_time']) if row['outcome_clearance_time'] else float('nan')
    cleared = parse_bool(row['outcome_cleared']) and math.isfinite(raw_time)
    t = max(0.0, raw_time if cleared else horizon)
    normalized_costs = np.array([
        t / (t + reference_time), float(row['outcome_atp_consumed']) / reference_atp,
        float(row['outcome_immunopathology']) / max(1, n_cells),
        1.0 - float(row['outcome_tissue_integrity']), float(row['n_layers']), float(not cleared)])
    raw = float(parse_bool(row['outcome_survived'])) - float(normalized_costs @ weights)
    return max(floor, raw)


def configurations():
    configs = [dict(setting='baseline', weight='baseline', label_en='Baseline', multiplier=1.0,
                    changed_value='', weights=BASE_WEIGHTS.tolist())]
    for index, (name, label) in enumerate(zip(WEIGHT_NAMES, WEIGHT_LABELS)):
        for multiplier, suffix in [(0.5, 'minus50'), (1.5, 'plus50')]:
            weights = BASE_WEIGHTS.copy()
            weights[index] *= multiplier
            configs.append(dict(setting=f'{name}_{suffix}', weight=name,
                                label_en=f'{label} {"-50%" if multiplier < 1 else "+50%"}',
                                multiplier=multiplier, changed_value=float(weights[index]), weights=weights.tolist()))
    return configs


def signed_components(row):
    return np.array([float(row['component_' + name]) for name in WEIGHT_NAMES])


def reweight_rows(rows, configs, floor=-5.0):
    """Use signed baseline components, remove old floor, then apply new floor."""
    costs = np.array([signed_components(row) for row in rows])
    survival = np.array([float(row['component_survival']) for row in rows])
    multipliers = np.array([c['weights'] for c in configs]) / BASE_WEIGHTS
    raw = survival[:, None] + costs @ multipliers.T
    return np.maximum(floor, raw), raw


def affine_oat_certificate(shallow_intercepts, shallow_slopes, deep_intercepts, deep_slopes,
                           low=0.5, high=1.5):
    """Minimum observed-mean shallow advantage on a continuous OAT interval.

    max(two shallow lines) minus any deep line is convex piecewise affine;
    its minimum occurs at an endpoint or the shallow-line intersection.
    """
    locations = [low, high]
    denominator = shallow_slopes[0] - shallow_slopes[1]
    if abs(denominator) > np.finfo(float).eps * max(1.0, float(np.max(np.abs(shallow_slopes)))):
        crossing = (shallow_intercepts[1] - shallow_intercepts[0]) / denominator
        if low < crossing < high:
            locations.append(float(crossing))
    candidates = []
    for multiplier in locations:
        shallow = np.asarray(shallow_intercepts) + multiplier * np.asarray(shallow_slopes)
        deep = np.asarray(deep_intercepts) + multiplier * np.asarray(deep_slopes)
        di = int(np.argmax(deep))
        candidates.append((float(max(shallow) - deep[di]), multiplier, di))
    return min(candidates, key=lambda v: v[0]), locations


def paired_bootstrap_maxima(differences, n_draws, rng, chunk_size=256):
    """Fixed-observed-SE centered max standardized deviation, not bootstrap-t.

    Every column shares the same multinomial count vector within each draw.
    Numerically constant paired differences get point intervals.
    """
    n, p = differences.shape
    means = np.array([math.fsum(differences[:, j]) / n for j in range(p)])
    constant_tolerance = 64 * np.finfo(float).eps * np.maximum(1.0, np.max(np.abs(differences), axis=0))
    constant = np.ptp(differences, axis=0) <= constant_tolerance
    sem = np.std(differences, axis=0, ddof=1) / math.sqrt(n)
    sem[constant] = 0.0
    active = ~constant
    maxima = np.zeros(n_draws)
    if active.any():
        values = differences[:, active].copy()
        values -= values[0:1]
        values -= np.mean(values, axis=0, keepdims=True)
        values -= np.mean(values, axis=0, keepdims=True)
        standardized = values / sem[active]
        probabilities = np.full(n, 1.0 / n)
        for start in range(0, n_draws, chunk_size):
            stop = min(n_draws, start + chunk_size)
            counts = rng.multinomial(n, probabilities, size=stop - start)
            deviations = counts @ standardized / n
            maxima[start:stop] = np.max(np.abs(deviations), axis=1)
    return means, sem, constant, maxima


def main(argv=None):
    package = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=package / 'data/replicates_A_H.csv')
    parser.add_argument('--scenarios', type=Path, default=package / 'data/scenarios_A_H.csv')
    parser.add_argument('--output', type=Path, default=package / 'rerun/results')
    parser.add_argument('--bootstrap-samples', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=20261212)
    parser.add_argument('--confidence', type=float, default=0.95)
    parser.add_argument('--chunk-size', type=int, default=256)
    args = parser.parse_args(argv)
    if args.bootstrap_samples < 1000 or not 0 < args.confidence < 1:
        parser.error('Use at least 1000 bootstrap samples and confidence in (0,1).')
    if args.chunk_size < 1:
        parser.error('chunk-size must be positive')
    start = time.perf_counter()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows, metadata = read_csv(args.input), {r['scenario']: r for r in read_csv(args.scenarios)}
    configs = configurations()
    scored, raw_scores = reweight_rows(rows, configs)
    source_scores = np.array([float(r['fitness']) for r in rows])
    baseline_error = float(np.max(np.abs(scored[:, 0] - source_scores)))
    outcome_error = max(abs(score_outcome(r) - float(r['fitness'])) for r in rows)
    component_error = max(abs(math.fsum([float(r['component_survival']), *signed_components(r), float(r['component_floor_adjustment'])]) - float(r['fitness'])) for r in rows)
    if max(baseline_error, outcome_error, component_error) > 1e-12:
        raise ValueError('Baseline reconstruction failed; check source parameters/components.')

    group_indices, seed_pairs, experiment_seed_pairs, keys = defaultdict(list), defaultdict(set), defaultdict(set), set()
    for index, row in enumerate(rows):
        key = (row['experiment'], row['scenario'], int(row['n_layers']), int(row['replicate']))
        if key in keys:
            raise ValueError(f'Duplicate input key: {key}')
        keys.add(key)
        group_indices[key[:3]].append(index)
        seed_pairs[(key[0], key[1], key[3])].add(row['seed'])
        experiment_seed_pairs[(key[0], key[3])].add(row['seed'])
    if any(len(values) != 1 for values in seed_pairs.values()):
        raise ValueError('Within-scenario paired seeds do not match across depths.')
    if any(len(values) != 1 for values in experiment_seed_pairs.values()):
        raise ValueError('Experiment-wise joint resampling requires matched seeds across scenarios.')
    experiments = sorted({r['experiment'] for r in rows})
    if set(metadata) != {r['scenario'] for r in rows}:
        raise ValueError('Scenario metadata and raw scenario sets differ.')
    for scenario, record in metadata.items():
        observed = sorted(k[2] for k in group_indices if k[1] == scenario)
        if observed != sorted(json.loads(record['depths'])):
            raise ValueError(f'Missing or unexpected depth groups: {scenario}')

    seed_sequences = np.random.SeedSequence(args.seed).spawn(len(experiments))
    maxima_by_experiment, family_info, pair_records, group_records = {}, {}, [], []
    group_means = {}
    pair_lookup = {}
    all_raw_parts = np.array([signed_components(r) for r in rows])
    for experiment, seed_sequence in zip(experiments, seed_sequences):
        groups = sorted(k for k in group_indices if k[0] == experiment)
        indices = [sorted(group_indices[k], key=lambda i: int(rows[i]['replicate'])) for k in groups]
        counts = {len(v) for v in indices}
        if len(counts) != 1:
            raise ValueError(f'Unequal replicate counts in experiment {experiment}')
        n = counts.pop()
        if n < 2:
            raise ValueError('At least two replicates per group are required.')
        for ix in indices:
            if [int(rows[i]['replicate']) for i in ix] != list(range(n)):
                raise ValueError('Incomplete or nonconsecutive replicate indices')
        values = np.stack([scored[ix, :] for ix in indices], axis=2)  # n x settings x groups
        pairs = [(a, b) for a in range(len(groups)) for b in range(a + 1, len(groups)) if groups[a][1] == groups[b][1]]
        a_indices, b_indices = np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])
        differences = (values[:, :, b_indices] - values[:, :, a_indices]).reshape(n, -1)
        print(f'BOOTSTRAP {experiment}: {n} replicates, {len(groups)} groups, {len(pairs)} pairs x {len(configs)} settings', flush=True)
        means, sem, constant, maxima = paired_bootstrap_maxima(differences, args.bootstrap_samples, np.random.default_rng(seed_sequence), args.chunk_size)
        maxima_by_experiment[experiment] = maxima
        family_info[experiment] = dict(replicates=n, groups=len(groups), within_scenario_pairs=len(pairs), settings=len(configs), contrasts=len(pairs) * len(configs), constant_contrasts=int(constant.sum()), experiment_critical=float(np.quantile(maxima, args.confidence)), rng_spawn_key=list(seed_sequence.spawn_key))
        for k, config in enumerate(configs):
            for gi, group in enumerate(groups):
                mean = float(math.fsum(values[:, k, gi]) / n)
                group_means[(config['setting'], group[1], group[2])] = mean
                group_records.append(dict(setting=config['setting'], experiment=experiment, scenario=group[1], background=metadata[group[1]]['background'], n_layers=group[2], n_replicates=n, fitness_mean=mean, fitness_sem=float(np.std(values[:, k, gi], ddof=1) / math.sqrt(n))))
            for pi, (a, b) in enumerate(pairs):
                column = k * len(pairs) + pi
                record = dict(setting=config['setting'], experiment=experiment, scenario=groups[a][1], a_depth=groups[a][2], b_depth=groups[b][2], direction='b minus a', n_replicates=n, mean=float(means[column]), sem=float(sem[column]), numerically_constant=bool(constant[column]))
                pair_records.append(record)
                pair_lookup[(config['setting'], groups[a][1], groups[a][2], groups[b][2])] = record
    global_maxima = np.max(np.stack(list(maxima_by_experiment.values())), axis=0)
    critical = float(np.quantile(global_maxima, args.confidence))
    for record in pair_records:
        radius = critical * record['sem']
        record.update(simultaneous_ci_low=record['mean'] - radius, simultaneous_ci_high=record['mean'] + radius,
                      family='all_experiments_scenarios_layer_pairs_13_settings')

    def contrast(setting, scenario, a_depth, b_depth):
        """Return b-a mean/CI for either ordering."""
        if a_depth == b_depth:
            return 0.0, 0.0, 0.0
        if a_depth < b_depth:
            c = pair_lookup[(setting, scenario, a_depth, b_depth)]
            return c['mean'], c['simultaneous_ci_low'], c['simultaneous_ci_high']
        c = pair_lookup[(setting, scenario, b_depth, a_depth)]
        return -c['mean'], -c['simultaneous_ci_high'], -c['simultaneous_ci_low']

    scenario_records = []
    for config in configs:
        setting = config['setting']
        for scenario, meta in sorted(metadata.items()):
            depths = sorted(json.loads(meta['depths']))
            means = {d: group_means[(setting, scenario, d)] for d in depths}
            maximum = max(means.values())
            bests = [d for d in depths if maximum - means[d] <= TIE_TOLERANCE]
            best = min(bests)
            candidates = [d for d in depths if contrast(setting, scenario, d, best)[1] <= 0]
            high_depths = [d for d in depths if d > 2]
            baseline_means = {d: group_means[('baseline', scenario, d)] for d in depths}
            baseline_best = min(d for d in depths if max(baseline_means.values()) - baseline_means[d] <= TIE_TOLERANCE)
            record = dict(setting=setting, experiment=meta['experiment'], scenario=scenario, background=meta['background'],
                          condition=meta['condition'], mhc_rate=meta.get('mhc_rate', ''), budget=meta.get('budget', ''),
                          depths_tested=json.dumps(depths), n_replicates=len(group_indices[(meta['experiment'], scenario, depths[0])]),
                          eligible_high_depth_comparison=bool(high_depths), observed_best_depth=best,
                          observed_best_depths=json.dumps(bests), best_fitness_mean=maximum,
                          baseline_best_depth=baseline_best, exact_best_changed=best != baseline_best,
                          compatible_depths=json.dumps(candidates), compatible_high_depths=json.dumps([d for d in candidates if d > 2]),
                          all_high_depths_excluded=bool(high_depths) and all(d not in candidates for d in high_depths),
                          best_shallow_depth='', best_deeper_depth='', deeper_minus_shallow_mean='', deeper_minus_shallow_ci_low='', deeper_minus_shallow_ci_high='')
            if high_depths:
                shallow = max([d for d in depths if d <= 2], key=lambda d: means[d])
                deeper = max(high_depths, key=lambda d: means[d])
                diff, lower, upper = contrast(setting, scenario, shallow, deeper)
                record.update(best_shallow_depth=shallow, best_deeper_depth=deeper, deeper_minus_shallow_mean=diff,
                              deeper_minus_shallow_ci_low=lower, deeper_minus_shallow_ci_high=upper)
            scenario_records.append(record)

    continuous_records = []
    location_count = 0
    if (raw_scores <= -5.0).any():
        raise ValueError('A score floor binds; affine continuous certificate needs piecewise-floor handling.')
    for scenario, meta in sorted(metadata.items()):
        depths = sorted(json.loads(meta['depths']))
        if not any(d > 2 for d in depths):
            continue
        if 1 not in depths or 2 not in depths:
            raise ValueError('Continuous certificate requires n1 and n2')
        baseline = np.array([group_means[('baseline', scenario, d)] for d in depths])
        signed_means = np.stack([np.mean(all_raw_parts[group_indices[(meta['experiment'], scenario, d)], :], axis=0) for d in depths])
        for wi, name in enumerate(WEIGHT_NAMES):
            slopes = signed_means[:, wi]
            intercepts = baseline - slopes
            (margin, multiplier, deep_index), locations = affine_oat_certificate(intercepts[:2], slopes[:2], intercepts[2:], slopes[2:])
            location_count += len(locations)
            continuous_records.append(dict(experiment=meta['experiment'], scenario=scenario, weight=name,
                multiplier_low=0.5, multiplier_high=1.5, tested_locations=json.dumps(locations),
                minimum_shallow_advantage=margin, minimizing_multiplier=multiplier, closest_deeper_depth=depths[2 + deep_index],
                strictly_shallow_optimum_all_interval=margin > TIE_TOLERANCE))

    setting_summary = []
    for config in configs:
        records = [r for r in scenario_records if r['setting'] == config['setting']]
        eligible = [r for r in records if r['eligible_high_depth_comparison']]
        all_counts, eligible_counts = Counter(r['observed_best_depth'] for r in records), Counter(r['observed_best_depth'] for r in eligible)
        setting_summary.append({**{k: config[k] for k in ['setting', 'weight', 'label_en', 'multiplier', 'changed_value']},
            'all_scenarios': len(records), 'best_n1_all': all_counts[1], 'best_n2_all': all_counts[2], 'best_gt2_all': sum(v for d, v in all_counts.items() if d > 2),
            'eligible_scenarios': len(eligible), 'best_n1_eligible': eligible_counts[1], 'best_n2_eligible': eligible_counts[2], 'best_gt2_eligible': sum(v for d, v in eligible_counts.items() if d > 2),
            'exact_best_changed_all': sum(r['exact_best_changed'] for r in records),
            'all_high_depths_excluded_eligible': sum(r['all_high_depths_excluded'] for r in eligible),
            'high_depth_compatible_eligible': sum(bool(json.loads(r['compatible_high_depths'])) for r in eligible)})
    by_experiment = []
    for experiment in experiments:
        for config in configs:
            records = [r for r in scenario_records if r['experiment'] == experiment and r['setting'] == config['setting']]
            eligible = [r for r in records if r['eligible_high_depth_comparison']]
            by_experiment.append(dict(experiment=experiment, setting=config['setting'], scenarios=len(records), eligible=len(eligible),
                best_n1=sum(r['observed_best_depth'] == 1 for r in records), best_n2=sum(r['observed_best_depth'] == 2 for r in records),
                best_gt2=sum(r['observed_best_depth'] > 2 for r in records), high_depth_compatible=sum(bool(json.loads(r['compatible_high_depths'])) for r in eligible)))
    closest = sorted((r for r in scenario_records if r['eligible_high_depth_comparison']), key=lambda r: r['deeper_minus_shallow_mean'], reverse=True)[:15]
    switched = sorted({r['scenario'] for r in scenario_records if r['exact_best_changed']})
    all_settings_excluded = [s for s in metadata if any(r['scenario'] == s and r['eligible_high_depth_comparison'] for r in scenario_records)
                             and all(r['all_high_depths_excluded'] for r in scenario_records if r['scenario'] == s)]
    uncertain_any_setting = sorted({r['scenario'] for r in scenario_records if json.loads(r['compatible_high_depths'])})
    summary = dict(
        compiled_date_seoul='2026-12-12', analysis='six_weights_one_at_a_time_plus_minus_50_percent',
        record_count=len(rows), scenario_count=len(metadata), group_count=len(group_indices), settings_count=len(configs),
        rescored_record_count=int(scored.size), resimulation=False, survival_weight=1.0, weight_sum_renormalized=False,
        baseline_weights=dict(zip(WEIGHT_NAMES, BASE_WEIGHTS.tolist())), configurations=configs,
        inference=dict(bootstrap_samples=args.bootstrap_samples, seed=args.seed, confidence=args.confidence,
            global_critical_value=critical, global_contrasts=len(pair_records),
            family=f'All within-scenario layer pairs across {len(metadata)} scenarios and the {len(configs)} tested weight settings.',
            method='Centered paired bootstrap maximum absolute standardized deviation; observed SE fixed; not bootstrap-t.',
            resampling='One joint matched-replicate multinomial vector per experiment per draw; experiment blocks independent. F has 256 replicates; all others 64.',
            constant_rule='ptp <= 64 * float64 eps * max(1, max(abs(paired differences))); point interval at mean.',
            rng='NumPy default_rng PCG64; SeedSequence(seed).spawn in sorted experiment order.',
            quantile_method='numpy.quantile linear',
            continuous_interval_coverage=False, by_experiment=family_info),
        primary=dict(eligible_scenarios=sum(bool(json.loads(r['depths'])[-1] > 2) for r in metadata.values()),
            restricted_scenarios=sum(json.loads(r['depths'])[-1] <= 2 for r in metadata.values()),
            observed_all_endpoints_within_1_2=all(r['observed_best_depth'] <= 2 for r in scenario_records),
            exact_winner_switch_scenarios=len(switched), switched_scenarios=switched,
            all_high_depths_excluded_at_all_settings_count=len(all_settings_excluded),
            high_depth_compatible_at_any_setting_count=len(uncertain_any_setting),
            high_depth_compatible_at_any_setting_scenarios=uncertain_any_setting),
        continuous_oat=dict(interval=[0.5, 1.5], certificate_rows=len(continuous_records), endpoint_and_crossing_locations=location_count,
            minimum_shallow_advantage=min(r['minimum_shallow_advantage'] for r in continuous_records),
            all_pass=all(r['strictly_shallow_optimum_all_interval'] for r in continuous_records),
            scope='Observed mean rankings only; one weight at a time; no statistical simultaneous coverage over the continuum.'),
        validation=dict(passed=True, unique_records=len(keys), duplicate_count=0, paired_seed_alignment=True,
            experiment_wide_paired_seed_alignment=True,
            baseline_fitness_max_error=baseline_error, independent_outcome_equation_max_error=outcome_error,
            component_sum_max_error=component_error, reweighted_floor_active_count=int(np.sum(raw_scores <= -5.0)),
            minimum_reweighted_raw_score=float(raw_scores.min()), input_sha256=sha256(args.input), scenarios_sha256=sha256(args.scenarios)),
        setting_summary=setting_summary, by_experiment=by_experiment, closest_competitors=closest,
        runtime_seconds=time.perf_counter() - start,
        environment=dict(python=sys.version, numpy=np.__version__, platform=platform.platform()),
        notes=['Observed optimum is over tested depths only; no claim about untested depths.',
               'E and H test n1/n2 only and cannot exclude n>=3.',
               'Similar conditions are never pooled across experiments.',
               'OAT robustness does not establish robustness to joint changes in several weights or validate the baseline biological weights.'])
    weight_rows = []
    for config in configs:
        weight_rows.append({**{k: config[k] for k in ['setting', 'weight', 'label_en', 'multiplier', 'changed_value']},
                            **dict(zip(WEIGHT_NAMES, config['weights'])), 'survival': 1.0})
    write_csv(output / 'weight_settings.csv', weight_rows)
    write_csv(output / 'group_scores.csv', group_records)
    write_csv(output / 'pairwise_simultaneous_ci.csv', pair_records)
    write_csv(output / 'scenario_optima.csv', scenario_records)
    write_csv(output / 'setting_summary.csv', setting_summary)
    write_csv(output / 'experiment_summary.csv', by_experiment)
    write_csv(output / 'continuous_oat_certificate.csv', continuous_records)
    write_csv(output / 'closest_competitors.csv', closest)
    np.savez_compressed(output / 'bootstrap_maxima.npz', global_maxima=global_maxima, **maxima_by_experiment)
    write_json(output / 'summary.json', summary)
    print(json.dumps({k: summary[k] for k in ['primary', 'continuous_oat', 'validation', 'runtime_seconds']}, ensure_ascii=False, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    main()
