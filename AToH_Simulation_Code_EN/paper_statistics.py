"""Paired, experiment-wise simultaneous uncertainty for the A/B/C studies.

The simultaneous interval uses a centered bootstrap maximum absolute
standardized deviation, with the observed standard error held fixed. It is
NOT a bootstrap-t interval: standard errors are not re-estimated in each
resample. Independent replicate indices are jointly resampled across every
condition and depth in one experiment, preserving matched-seed dependence.
Each experiment is a separate family, jointly spanning its backgrounds.
Paired differences whose range is within 64 float64 eps * max(1, maxabs) are
treated as numerically constant. This handles subtraction roundoff, not a
biological equivalence or variance threshold. The rule is saved in metadata.
"""
from __future__ import annotations

from itertools import combinations
import math
from typing import Any

import numpy as np


CONFIDENCE = 0.95
NUMERICAL_CONSTANT_EPS_MULTIPLIER = 64.0


def _column_means(matrix):
    return np.array([math.fsum(matrix[:, j])/matrix.shape[0]
                     for j in range(matrix.shape[1])])


def _constant_tolerances(matrix):
    return (NUMERICAL_CONSTANT_EPS_MULTIPLIER * np.finfo(np.float64).eps
            * np.maximum(1.0, np.max(np.abs(matrix), axis=0)))


def _center_columns(matrix):
    # Translate by the first observation before computing the column mean.
    # This avoids subtracting an imprecisely summed large constant offset.
    shifted = matrix-matrix[0:1]
    shifted -= _column_means(shifted)
    # Explicitly remove any remaining summation residual before resampling.
    shifted -= _column_means(shifted)
    return shifted


def _numeric_means(records, key):
    keys = sorted({name for row in records for name in row.get(key, {})})
    means, counts = {}, {}
    for name in keys:
        values = [row[key][name] for row in records if name in row.get(key, {})]
        values = [float(v) for v in values
                  if isinstance(v, (bool, int, float, np.number))
                  and np.isfinite(float(v))]
        if values:
            means[name] = float(np.mean(values))
            counts[name] = len(values)
    return means, counts


def _sem(matrix):
    centered = _center_columns(matrix)
    result = np.sqrt(np.sum(centered*centered, axis=0)
                     / (matrix.shape[0]-1) / matrix.shape[0])
    # Paired subtraction can leave a few ulps of variation in an otherwise
    # constant difference. Standardizing that residue would amplify numerical
    # summation error into the family maximum. The recorded tolerance is
    # tied only to float64 precision and the scale of the observations.
    constant = np.ptp(matrix, axis=0) <= _constant_tolerances(matrix)
    result[constant] = 0.0
    return result, constant


def _joint_bootstrap(values, pairs, bootstrap_samples, seed, block_size=512):
    n, n_groups = values.shape
    means = _column_means(values)
    group_sem, constant_groups = _sem(values)
    differences = (np.column_stack([values[:, b]-values[:, a] for a, b in pairs])
                   if pairs else np.empty((n, 0)))
    diff_means = _column_means(differences)
    diff_sem, constant_differences = (_sem(differences) if pairs else
                                    (np.empty(0), np.empty(0, dtype=bool)))
    active = ~constant_differences & (diff_sem > 0)
    centered = _center_columns(differences[:, active])
    centered_values = _center_columns(values)
    centered_values[:, constant_groups] = 0.0
    rng = np.random.default_rng(seed)
    # Memory is O(B * number_of_groups), never O(B * n * contrasts). Each
    # resample is a count-weight vector; all means share those same weights.
    bootstrap_means = np.empty((bootstrap_samples, n_groups), dtype=float)
    maximum_deviations = np.zeros(bootstrap_samples, dtype=float)
    probabilities = np.full(n, 1.0/n)
    for start in range(0, bootstrap_samples, block_size):
        stop = min(bootstrap_samples, start+block_size)
        weights = rng.multinomial(n, probabilities, size=stop-start)
        bootstrap_means[start:stop] = means + weights @ centered_values/n
        if active.any():
            deviations = (weights @ centered/n)/diff_sem[active]
            maximum_deviations[start:stop] = np.max(np.abs(deviations), axis=1)
    critical = (float(np.quantile(maximum_deviations, CONFIDENCE, method='higher'))
                if active.any() else 0.0)
    group_ci = np.quantile(bootstrap_means, [0.025, 0.975], axis=0).T
    group_ci[constant_groups] = np.column_stack(
        [means[constant_groups], means[constant_groups]])
    contrast_ci = []
    for j, (a, b) in enumerate(pairs):
        if constant_differences[j]:
            contrast_ci.append([float(diff_means[j]), float(diff_means[j])])
        else:
            contrast_ci.append(np.quantile(bootstrap_means[:, b]-bootstrap_means[:, a],
                                          [0.025, 0.975]).tolist())
    simultaneous = np.column_stack([diff_means-critical*diff_sem,
                                    diff_means+critical*diff_sem])
    return dict(means=means, group_sem=group_sem, group_ci=group_ci,
                differences=diff_means, difference_sem=diff_sem,
                difference_ci=contrast_ci, simultaneous_ci=simultaneous,
                constant_differences=constant_differences,
                exact_constant_differences=np.all(differences == differences[0:1], axis=0),
                difference_ranges=np.ptp(differences, axis=0),
                numerical_constant_tolerances=_constant_tolerances(differences),
                critical_value=critical,
                active_contrasts=int(active.sum()),
                zero_se_contrasts=int(constant_differences.sum()))


def _oriented_interval(lookup, scenario, low_layer, high_layer, sign=1):
    record = lookup[(scenario, min(low_layer, high_layer),
                     max(low_layer, high_layer))]
    orientation = sign * (1 if high_layer > low_layer else -1)
    interval = record['simultaneous_ci95']
    return ([interval[0], interval[1]] if orientation > 0 else
            [-interval[1], -interval[0]])


def _depth_selections(summaries, contrasts):
    grouped = {}
    for row in summaries:
        grouped.setdefault(row['scenario'], []).append(row)
    lookup = {(row['scenario'], row['a']['n_layers'], row['b']['n_layers']): row
              for row in contrasts if row['kind'] == 'depth'}
    selections = []
    for scenario, group in sorted(grouped.items()):
        group.sort(key=lambda row: row['n_layers'])
        highest = max(row['fitness_mean'] for row in group)
        bests = [row['n_layers'] for row in group if row['fitness_mean'] == highest]
        best = bests[0]
        candidates = []
        all_supported = True
        for row in group:
            layer = row['n_layers']
            if layer == best:
                candidates.append(layer)
                continue
            interval = _oriented_interval(lookup, scenario, layer, best)
            if interval[0] <= 0:
                candidates.append(layer)
                all_supported = False
        selections.append(dict(experiment=group[0]['experiment'],
            scenario=scenario, background=group[0]['background'],
            observed_best_layer=best, observed_best_layers=bests,
            supported_unique_best=best if all_supported and len(bests) == 1 else None,
            compatible_candidate_set=candidates,
            candidate_definition='Not shown inferior to the observed best by the experiment-wise simultaneous interval'))
    return selections


def _sign(interval):
    if interval[1] < 0:
        return 'negative'
    if interval[0] > 0:
        return 'positive'
    return 'unclear'


def _thresholds(metadata, contrasts):
    grouped = {}
    for row in contrasts:
        if row['experiment'] == 'A' and row['kind'] == 'depth' \
                and row['a']['n_layers'] == 1 and row['b']['n_layers'] == 2:
            meta = metadata[row['scenario']]
            if 'mhc_rate' not in meta:
                raise ValueError('Experiment A metadata requires mhc_rate')
            grouped.setdefault(row['background'], []).append((float(meta['mhc_rate']), row))
    results = []
    for background, grid in sorted(grouped.items()):
        grid.sort(key=lambda pair: pair[0])
        xs = [pair[0] for pair in grid]
        if len(set(xs)) != len(xs):
            raise ValueError('Duplicate A mhc_rate within a background')
        points = [dict(scenario=row['scenario'], mhc_rate=x,
                       difference_mean=row['mean'],
                       simultaneous_ci95=row['simultaneous_ci95'],
                       supported_sign=_sign(row['simultaneous_ci95'])) for x, row in grid]
        supported, observed = [], []
        for left, right in zip(points[:-1], points[1:]):
            interval = dict(mhc_rate_low=left['mhc_rate'],
                mhc_rate_high=right['mhc_rate'],
                actual_grid_width=right['mhc_rate']-left['mhc_rate'],
                left_scenario=left['scenario'], right_scenario=right['scenario'])
            if left['supported_sign'] == 'negative' and right['supported_sign'] == 'positive':
                supported.append(dict(interval))
            if left['difference_mean'] <= 0 <= right['difference_mean']:
                observed.append(dict(interval))
        results.append(dict(experiment='A', background=background,
            contrast='F(n=2) minus F(n=1)', axis='mhc_rate', points=points,
            status='supported_sign_change_bracket' if supported else 'not_resolved',
            supported_sign_change_brackets=supported,
            observed_zero_brackets=observed,
            observed_zero_points=[p['mhc_rate'] for p in points if p['difference_mean'] == 0],
            bracket_rule='Adjacent sampled points only: left simultaneous upper < 0 and right simultaneous lower > 0; no interpolation through unclear points'))
    return results


def _higher_budget_records(metadata, selections):
    lookup = {row['scenario']: row for row in selections}
    records = []
    for name, meta in sorted(metadata.items()):
        if meta.get('experiment') != 'B' or name not in lookup:
            continue
        budget = float(meta['budget'])
        reference_name = meta.get('reference_scenario')
        if not reference_name or reference_name == name:
            continue
        reference = metadata[reference_name]
        baseline_budget = float(reference['budget'])
        # Deeper-candidate comparisons use only elevations above the baseline.
        if budget <= baseline_budget:
            continue
        selection, baseline = lookup[name], lookup[reference_name]
        records.append(dict(experiment='B', scenario=name,
            background=meta['background'], mhc_rate=float(meta['mhc_rate']),
            budget=budget, reference_scenario=reference_name,
            reference_budget=baseline_budget,
            observed_best_layer=selection['observed_best_layer'],
            reference_observed_best_layer=baseline['observed_best_layer'],
            supported_unique_best=selection['supported_unique_best'],
            reference_supported_unique_best=baseline['supported_unique_best'],
            compatible_candidate_set=selection['compatible_candidate_set'],
            reference_compatible_candidate_set=baseline['compatible_candidate_set'],
            deeper_compatible_candidates=[n for n in selection['compatible_candidate_set']
                if n > baseline['observed_best_layer']]))
    return records


def summarize_results(rows, metadata, bootstrap_samples=20000, seed=9123) -> dict[str, Any]:
    """Return descriptive estimates and simultaneous decisions for A/B/C rows.

    All groups in an experiment must have exactly the same replicate indices
    and one identical seed per replicate. Missing pairs or mismatched seeds
    raise rather than silently reducing the sample. Experiment families cover
    all within-scenario layer pairs and C/B reference-condition contrasts.
    """
    if bootstrap_samples < 100:
        raise ValueError('bootstrap_samples must be >=100')
    if not rows:
        raise ValueError('No rows supplied')
    grouped = {}
    for row in rows:
        name, layer = row['scenario'], int(row['n_layers'])
        if name not in metadata:
            raise ValueError('Missing scenario metadata: '+name)
        meta = metadata[name]
        if row['experiment'] != meta['experiment'] or row['background'] != meta['background']:
            raise ValueError('Row and scenario metadata disagree: '+name)
        if not np.isfinite(row['fitness']):
            raise ValueError('Non-finite fitness: '+name)
        grouped.setdefault((row['experiment'], name, layer), []).append(row)
    experiments = sorted({key[0] for key in grouped})
    summaries, contrasts, families = [], [], {}
    for experiment_index, experiment in enumerate(experiments):
        keys = sorted(key for key in grouped if key[0] == experiment)
        group_indices = {key: index for index, key in enumerate(keys)}
        common_replicates = None
        seed_by_replicate = None
        ordered_records = []
        for key in keys:
            group = sorted(grouped[key], key=lambda row: row['replicate'])
            reps = [int(row['replicate']) for row in group]
            if len(reps) != len(set(reps)) or len(reps) < 2:
                raise ValueError('Duplicated replicate or fewer than 2 paired replicates: '+str(key))
            seeds = {int(row['replicate']): int(row['seed']) for row in group}
            if common_replicates is None:
                common_replicates, seed_by_replicate = reps, seeds
            elif reps != common_replicates or seeds != seed_by_replicate:
                raise ValueError('Replicate indices/seeds are not matched across experiment '+experiment)
            ordered_records.append(group)
        values = np.column_stack([[row['fitness'] for row in group] for group in ordered_records])
        pairs, descriptors = [], []
        scenario_names = sorted({key[1] for key in keys})
        for name in scenario_names:
            meta = metadata[name]
            layers = sorted(key[2] for key in keys if key[1] == name)
            for lower, higher in combinations(layers, 2):
                pairs.append((group_indices[(experiment,name,lower)],
                              group_indices[(experiment,name,higher)]))
                descriptors.append(dict(experiment=experiment, scenario=name,
                    background=meta['background'], kind='depth',
                    a=dict(scenario=name,n_layers=lower),
                    b=dict(scenario=name,n_layers=higher), direction='B minus A'))
            reference = meta.get('reference_scenario')
            # Follow-up D/E/G also declare reference scenarios (A never does).
            if experiment != 'A' and reference and reference != name:
                if reference not in metadata or metadata[reference]['experiment'] != experiment:
                    raise ValueError('Invalid reference_scenario: '+name)
                for layer in layers:
                    reference_key = (experiment,reference,layer)
                    if reference_key not in group_indices:
                        raise ValueError('Reference lacks requested depth: '+str(reference_key))
                    pairs.append((group_indices[reference_key],
                                  group_indices[(experiment,name,layer)]))
                    descriptors.append(dict(experiment=experiment,scenario=name,
                        background=meta['background'],
                        kind='budget_vs_reference' if experiment=='B' else 'intervention_vs_reference',
                        a=dict(scenario=reference,n_layers=layer),
                        b=dict(scenario=name,n_layers=layer),direction='B minus A'))
        family_seed = int(np.random.SeedSequence(
            [seed, *experiment.encode('utf-8')]).generate_state(1)[0])
        stats = _joint_bootstrap(values,pairs,bootstrap_samples,family_seed)
        for index, (key, records) in enumerate(zip(keys,ordered_records)):
            outcomes, outcome_counts = _numeric_means(records,'outcome')
            components, component_counts = _numeric_means(records,'components')
            summaries.append(dict(experiment=experiment,scenario=key[1],
                background=metadata[key[1]]['background'],n_layers=key[2],
                n_replicates=len(common_replicates), fitness_mean=float(stats['means'][index]),
                fitness_sem=float(stats['group_sem'][index]),
                fitness_pointwise_ci95=stats['group_ci'][index].tolist(),
                fitness=dict(n=len(common_replicates),mean=float(stats['means'][index]),
                    sem=float(stats['group_sem'][index]),
                    ci95=stats['group_ci'][index].tolist()),
                outcome_means=outcomes,outcome_finite_counts=outcome_counts,
                component_means=components,component_finite_counts=component_counts))
        for index, descriptor in enumerate(descriptors):
            contrasts.append(dict(descriptor,n_replicates=len(common_replicates),
                mean=float(stats['differences'][index]),
                sem=float(stats['difference_sem'][index]),
                pointwise_ci95=stats['difference_ci'][index],
                simultaneous_ci95=stats['simultaneous_ci'][index].tolist(),
                zero_standard_error=bool(stats['constant_differences'][index]),
                exact_constant=bool(stats['exact_constant_differences'][index]),
                replicate_difference_range=float(stats['difference_ranges'][index]),
                numerical_constant_tolerance=float(stats['numerical_constant_tolerances'][index]),
                family=experiment))
        families[experiment]=dict(n_replicates=len(common_replicates),
            replicate_indices=common_replicates, n_conditions=len(keys),
            n_contrasts=len(pairs), n_active_contrasts=stats['active_contrasts'],
            n_zero_se_contrasts=stats['zero_se_contrasts'],
            n_exact_constant_contrasts=int(stats['exact_constant_differences'].sum()),
            n_roundoff_only_contrasts=int((stats['constant_differences']
                                          & ~stats['exact_constant_differences']).sum()),
            critical_value=stats['critical_value'],bootstrap_samples=bootstrap_samples,
            seed=family_seed,confidence=CONFIDENCE,
            resampling='Joint count-weight resampling of matched replicate indices',
            interval_method='Centered bootstrap max absolute standardized deviation; observed SE fixed; not bootstrap-t',
            zero_se_rule='Numerically constant within recorded float64 tolerance: point interval at the observed mean',
            numerical_constant_rule='ptp <= 64 * float64 eps * max(1, max(abs(observations)))',
            float64_epsilon=float(np.finfo(np.float64).eps),
            centering='Translate by first observation, subtract math.fsum column mean, subtract residual math.fsum column mean again',
            scope='All backgrounds and prespecified contrasts within this experiment')
    selections = _depth_selections(summaries,contrasts)
    return dict(summary_schema_version=1,
        method=dict(confidence=CONFIDENCE,bootstrap_samples=bootstrap_samples,seed=seed,
            simultaneous_family='One family per experiment, across backgrounds',
            pointwise_method='Paired percentile bootstrap',
            numerical_constant_rule='ptp <= 64 * float64 eps * max(1, max(abs(observations)))',
            centering='First-observation translation followed by two math.fsum mean subtractions',
            simultaneous_method='Centered bootstrap maximum standardized deviation with fixed observed SE; not bootstrap-t'),
        groups=summaries,summaries=summaries,contrasts=contrasts,families=families,
        depth_selections=selections,A_thresholds=_thresholds(metadata,contrasts),
        B_higher_budget_comparisons=_higher_budget_records(metadata,selections))
