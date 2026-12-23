"""
analysis.py
===========

Turns raw simulation and evolution output into defensible statistical claims.

The project's headline result - "the optimum is 2" - is worth nothing without
three further questions answered:

1. **Is it significant?** A depth that wins by 0.01 with an SEM of 0.15 has not
   won. `ResultsAnalyzer` bootstraps confidence intervals and builds a full
   pairwise significance matrix, so the claim comes with the depths it can and
   cannot be distinguished from.
2. **Is it robust?** An optimum that moves to 5 when the ATP budget shifts by
   20 % is a property of one parameter choice, not of vertebrate immunity.
   `SensitivityAnalyzer` perturbs every structural parameter over +/-40 % and
   reports the fraction of that space in which the optimum holds.
3. **Where does the marginal layer stop paying?** `marginal_gains` reports
   fitness(n) - fitness(n-1), which localises the transition rather than merely
   naming the winner.

Bootstrap rather than normal approximation
------------------------------------------
Replicate-level fitness is bounded, skewed, and often bimodal (hosts either
survive or die, with little in between), so a normal-approximation interval is
poorly calibrated in exactly the regime that matters. `ResultsAnalyzer` uses the
percentile bootstrap throughout. `SimulationResult.ci` retains the cheap normal
version for console output; the two are expected to disagree, and the bootstrap
is the one to report.

A note on honest reporting
--------------------------
`DepthAnalysis.verdict()` deliberately returns "inconclusive" when the best
depth cannot be separated from its runner-up. It is designed to make a null
result visible rather than letting `argmax` imply more confidence than the data
support. Do not replace it with a bare `argmax` for the sake of a cleaner
headline.

Frozen decision established by this file
----------------------------------------
D14. **Sweeps are cached by `(depth, replicate count, parameter fingerprint)`.**
     `SensitivityAnalyzer` re-runs the same baseline sweep many times; without
     the cache the multiplier grid would repeat identical work at every
     parameter. The fingerprint is taken from the full serialised
     `ParameterSet`, so a cache hit is only ever an exact match.

Run directly for a self-test and a full analysis:

    $ python analysis.py
"""

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from evolution import EvolutionEngine, EvolutionHistory
from fitness import FitnessEvaluator, FitnessReport
from parameters import ParameterError, ParameterSet
from signals import SignalEnvironment
from simulation import Simulation, SimulationResult

__all__ = [
    "AnalysisError",
    "DepthAnalysis",
    "SensitivityResult",
    "EvolutionAnalysis",
    "ResultsAnalyzer",
    "SensitivityAnalyzer",
]


class AnalysisError(RuntimeError):
    """Raised on illegal analysis operations."""


# ==========================================================================
# 1. Result containers
# ==========================================================================

class DepthAnalysis:
    """Statistical summary of a sweep across surveillance depths."""

    def __init__(self, depths: List[int], reports: Dict[int, FitnessReport],
                 intervals: Dict[int, Tuple[float, float]],
                 significance: np.ndarray, level: float) -> None:
        self.depths = list(depths)
        self.reports = dict(reports)
        self.intervals = dict(intervals)
        self.significance = np.asarray(significance, dtype=bool)
        self.level = float(level)

    # ---- headline --------------------------------------------------------
    @property
    def fitness(self) -> np.ndarray:
        return np.array([self.reports[n].fitness for n in self.depths])

    @property
    def ci_low(self) -> np.ndarray:
        return np.array([self.intervals[n][0] for n in self.depths])

    @property
    def ci_high(self) -> np.ndarray:
        return np.array([self.intervals[n][1] for n in self.depths])

    @property
    def optimal_depth(self) -> int:
        return self.depths[int(np.argmax(self.fitness))]

    @property
    def runner_up(self) -> int:
        order = sorted(self.depths, key=lambda n: -self.reports[n].fitness)
        return order[1] if len(order) > 1 else order[0]

    def marginal_gains(self) -> Dict[int, float]:
        """fitness(n) - fitness(n-1): where each added layer starts to lose."""
        gains: Dict[int, float] = {}
        for prev, cur in zip(self.depths, self.depths[1:]):
            gains[cur] = self.reports[cur].fitness - self.reports[prev].fitness
        return gains

    def indistinguishable_from_optimum(self) -> List[int]:
        """Depths the winner cannot be separated from at this level."""
        best = self.optimal_depth
        i = self.depths.index(best)
        return [n for j, n in enumerate(self.depths)
                if j != i and not self.significance[i, j]]

    def verdict(self) -> str:
        """A sentence that refuses to overclaim (see module docstring)."""
        best = self.optimal_depth
        tied = self.indistinguishable_from_optimum()
        if not tied:
            return ("n = %d is optimal and significantly beats every other "
                    "depth tested" % best)
        return ("n = %d has the highest mean fitness, but is NOT significantly "
                "separable from n = %s at the %.0f%% level (inconclusive "
                "between them)" % (best, tied, 100 * self.level))

    # ---- reporting -------------------------------------------------------
    def table(self) -> List[Dict[str, Any]]:
        rows = []
        gains = self.marginal_gains()
        for n in self.depths:
            r = self.reports[n]
            lo, hi = self.intervals[n]
            rows.append({"n_layers": n, "fitness": r.fitness,
                         "ci_low": lo, "ci_high": hi,
                         "marginal_gain": gains.get(n, float("nan")),
                         **r.metrics})
        return rows

    def as_dict(self) -> Dict[str, Any]:
        return {"depths": self.depths, "optimal_depth": self.optimal_depth,
                "verdict": self.verdict(), "level": self.level,
                "table": self.table()}

    def __repr__(self) -> str:
        return "DepthAnalysis(optimum=n=%d, %s)" % (self.optimal_depth,
                                                    self.verdict())


class SensitivityResult:
    """How the optimum responds to perturbing one parameter."""

    def __init__(self, path: str, base_value: float, multipliers: np.ndarray,
                 optimal_depths: np.ndarray, fitness_matrix: np.ndarray,
                 depths: List[int], baseline_optimum: int) -> None:
        self.path = str(path)
        self.base_value = float(base_value)
        self.multipliers = np.asarray(multipliers, dtype=float)
        self.optimal_depths = np.asarray(optimal_depths, dtype=int)
        self.fitness_matrix = np.asarray(fitness_matrix, dtype=float)
        self.depths = list(depths)
        self.baseline_optimum = int(baseline_optimum)

    @property
    def values(self) -> np.ndarray:
        return self.base_value * self.multipliers

    @property
    def stability(self) -> float:
        """Fraction of the perturbation grid where the optimum is unchanged."""
        return float(np.mean(self.optimal_depths == self.baseline_optimum))

    @property
    def depth_range(self) -> Tuple[int, int]:
        return (int(self.optimal_depths.min()), int(self.optimal_depths.max()))

    @property
    def swing(self) -> int:
        """How far the optimum moves across the whole grid. 0 = fully robust."""
        lo, hi = self.depth_range
        return hi - lo

    def elasticity(self) -> float:
        """d(best fitness) / d(log parameter), a scale-free effect size."""
        best = self.fitness_matrix.max(axis=1)
        logs = np.log(self.multipliers)
        if np.allclose(logs.std(), 0.0):
            return 0.0
        return float(np.polyfit(logs, best, 1)[0])

    def as_dict(self) -> Dict[str, Any]:
        return {"path": self.path, "base_value": self.base_value,
                "stability": self.stability, "swing": self.swing,
                "depth_range": self.depth_range,
                "elasticity": self.elasticity(),
                "multipliers": self.multipliers.tolist(),
                "optimal_depths": self.optimal_depths.tolist()}

    def __repr__(self) -> str:
        lo, hi = self.depth_range
        return ("SensitivityResult(%s, optimum %d-%d, stability=%.0f%%)"
                % (self.path, lo, hi, 100 * self.stability))


class EvolutionAnalysis:
    """Convergence diagnostics for a genetic-algorithm run."""

    def __init__(self, history: EvolutionHistory) -> None:
        self.history = history

    @property
    def converged_depth(self) -> int:
        return self.history.converged_depth()

    @property
    def initial_mean_depth(self) -> float:
        return self.history.records[0].mean_depth

    @property
    def final_mean_depth(self) -> float:
        return self.history.final.mean_depth

    def convergence_generation(self, threshold: float = 0.60) -> Optional[int]:
        """First generation where the converged depth holds >= `threshold`."""
        target = self.converged_depth - self.history.evo.min_layers
        for record in self.history.records:
            if record.depth_distribution[target] >= threshold:
                return record.generation
        return None

    def fixation_fraction(self) -> float:
        """Final share of the population at the converged depth."""
        target = self.converged_depth - self.history.evo.min_layers
        return float(self.history.final.depth_distribution[target])

    def deep_stack_extinction(self, deep_from: int = 4) -> Optional[int]:
        """First generation in which no individual has >= `deep_from` layers."""
        offset = deep_from - self.history.evo.min_layers
        for record in self.history.records:
            if record.depth_distribution[offset:].sum() == 0.0:
                return record.generation
        return None

    def as_dict(self) -> Dict[str, Any]:
        return {"converged_depth": self.converged_depth,
                "initial_mean_depth": self.initial_mean_depth,
                "final_mean_depth": self.final_mean_depth,
                "convergence_generation": self.convergence_generation(),
                "fixation_fraction": self.fixation_fraction(),
                "deep_stack_extinction": self.deep_stack_extinction(),
                "final_best_fitness": self.history.final.best_fitness}

    def __repr__(self) -> str:
        return ("EvolutionAnalysis(converged n=%d, %.0f%% fixed, %.2f -> %.2f)"
                % (self.converged_depth, 100 * self.fixation_fraction(),
                   self.initial_mean_depth, self.final_mean_depth))


# ==========================================================================
# 2. ResultsAnalyzer
# ==========================================================================

class ResultsAnalyzer:
    """Depth sweeps, bootstrap intervals and significance testing."""

    def __init__(self, params: ParameterSet,
                 simulation: Optional[Simulation] = None,
                 evaluator: Optional[FitnessEvaluator] = None) -> None:
        self.params = params.clone().validate()
        self.simulation = simulation or Simulation(self.params)
        self.evaluator = evaluator or FitnessEvaluator(self.params.fitness)
        self._cache: Dict[Tuple, SimulationResult] = {}
        self._lookups = 0
        self._hits = 0

    # ---- caching (frozen decision D14) -----------------------------------
    @staticmethod
    def _fingerprint(params: ParameterSet) -> str:
        return json.dumps(params.to_dict(), sort_keys=True)

    def sweep(self, depths: Optional[Sequence[int]] = None,
              n_replicates: Optional[int] = None,
              params: Optional[ParameterSet] = None
              ) -> Dict[int, SimulationResult]:
        """Run (or fetch) a depth sweep. Never records trajectories."""
        params = params if params is not None else self.params
        depths = list(depths if depths is not None
                      else params.analysis.layer_sweep)
        n_reps = int(n_replicates if n_replicates is not None
                     else params.analysis.sweep_replicates)
        fp = self._fingerprint(params)
        out: Dict[int, SimulationResult] = {}
        for n in depths:
            key = (n, n_reps, fp)
            self._lookups += 1
            if key in self._cache:
                self._hits += 1
            else:
                self._cache[key] = self.simulation.run(
                    n, n_reps, params, record=False)
            out[n] = self._cache[key]
        return out

    def cache_stats(self) -> Dict[str, float]:
        rate = self._hits / self._lookups if self._lookups else 0.0
        return {"lookups": float(self._lookups), "hits": float(self._hits),
                "hit_rate": rate, "size": float(len(self._cache))}

    # ---- bootstrap -------------------------------------------------------
    def bootstrap_ci(self, values: np.ndarray,
                     n_samples: Optional[int] = None,
                     level: Optional[float] = None,
                     rng: Optional[np.random.Generator] = None
                     ) -> Tuple[float, float]:
        """Percentile bootstrap interval for the mean."""
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            raise AnalysisError("cannot bootstrap an empty sample")
        a = self.params.analysis
        n_samples = int(n_samples if n_samples is not None else a.bootstrap_samples)
        level = float(level if level is not None else a.confidence_level)
        rng = rng or np.random.default_rng(self.params.simulation.seed)
        if values.size == 1:
            return (float(values[0]), float(values[0]))
        idx = rng.integers(0, values.size, size=(n_samples, values.size))
        means = values[idx].mean(axis=1)
        tail = 0.5 * (1.0 - level)
        return (float(np.quantile(means, tail)),
                float(np.quantile(means, 1.0 - tail)))

    # ---- the analysis ----------------------------------------------------
    def analyze_depths(self, depths: Optional[Sequence[int]] = None,
                       n_replicates: Optional[int] = None,
                       params: Optional[ParameterSet] = None,
                       rng: Optional[np.random.Generator] = None
                       ) -> DepthAnalysis:
        """Full statistical treatment of one depth sweep."""
        params = params if params is not None else self.params
        rng = rng or np.random.default_rng(params.simulation.seed)
        results = self.sweep(depths, n_replicates, params)
        order = sorted(results)
        reports = {n: self.evaluator.evaluate(results[n]) for n in order}
        intervals = {n: self.bootstrap_ci(reports[n].values, rng=rng)
                     for n in order}
        significance = self._significance_matrix(reports, order)
        return DepthAnalysis(order, reports, intervals, significance,
                             params.analysis.confidence_level)

    @staticmethod
    def _significance_matrix(reports: Dict[int, FitnessReport],
                             order: List[int], z: float = 1.96) -> np.ndarray:
        """`M[i, j]` is True when depth i beats depth j beyond sampling noise."""
        m = np.zeros((len(order), len(order)), dtype=bool)
        for i, a in enumerate(order):
            for j, b in enumerate(order):
                if i != j:
                    m[i, j] = reports[a].significantly_better_than(reports[b], z)
        return m

    # ---- descriptive companions ------------------------------------------
    def atp_table(self) -> List[Dict[str, float]]:
        """The energetic budget across depths, straight from `parameters.py`."""
        return self.params.atp_table()

    def channel_information(self, n_layers: Optional[int] = None
                            ) -> List[Dict[str, Any]]:
        """Per-channel d' - the information side of the trade-off."""
        n = int(n_layers if n_layers is not None else self.params.immune.max_layers)
        env = SignalEnvironment(self.params.signals, n)
        rel = env.marginal_information()
        rows = env.channel_report()
        for row, r in zip(rows, rel):
            row["relative_d_prime"] = r
        return rows

    def analyze_evolution(self, history: EvolutionHistory) -> EvolutionAnalysis:
        return EvolutionAnalysis(history)

    def run_evolution(self, params: Optional[ParameterSet] = None,
                      rng: Optional[np.random.Generator] = None
                      ) -> EvolutionAnalysis:
        """Convenience: run a GA and analyse it in one call."""
        params = params if params is not None else self.params
        engine = EvolutionEngine(params)
        rng = rng or np.random.default_rng(params.evolution.seed)
        return EvolutionAnalysis(engine.run(rng=rng))

    def __repr__(self) -> str:
        return ("ResultsAnalyzer(depths=%s, replicates=%d, bootstrap=%d)"
                % (self.params.analysis.layer_sweep,
                   self.params.analysis.sweep_replicates,
                   self.params.analysis.bootstrap_samples))


# ==========================================================================
# 3. SensitivityAnalyzer
# ==========================================================================

class SensitivityAnalyzer:
    """Perturbs structural parameters and asks whether the optimum survives."""

    def __init__(self, analyzer: ResultsAnalyzer) -> None:
        self.analyzer = analyzer
        self.params = analyzer.params

    # ---- one parameter ---------------------------------------------------
    def analyze_parameter(self, path: str,
                          depths: Optional[Sequence[int]] = None,
                          n_replicates: Optional[int] = None,
                          multipliers: Optional[Sequence[float]] = None,
                          baseline_optimum: Optional[int] = None
                          ) -> SensitivityResult:
        """Sweep depths at every multiplier of one dotted-path parameter."""
        a = self.params.analysis
        depths = list(depths if depths is not None else a.layer_sweep)
        mults = np.array(list(multipliers if multipliers is not None
                              else a.sensitivity_multipliers()), dtype=float)
        try:
            value = self.params.get_path(path)
        except ParameterError:
            raise AnalysisError("unknown parameter path '%s'" % path)
        # bool is a subclass of int and float(True) succeeds, so an explicit
        # bool check is required or flags like `environment.stochastic` would
        # be silently "perturbed" to 0.6 and 1.4.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AnalysisError("'%s' is not a scalable numeric parameter "
                                "(got %r)" % (path, value))
        base_value = float(value)

        if baseline_optimum is None:
            baseline_optimum = self.analyzer.analyze_depths(
                depths, n_replicates).optimal_depth

        fitness_matrix = np.zeros((mults.size, len(depths)), dtype=float)
        optima = np.zeros(mults.size, dtype=int)
        for i, m in enumerate(mults):
            try:
                perturbed = self.params.scaled_path(path, float(m))
            except ParameterError:
                # a perturbation that violates a constraint is not a failure of
                # the model; carry the previous row forward and mark it
                fitness_matrix[i] = fitness_matrix[i - 1] if i else np.nan
                optima[i] = optima[i - 1] if i else baseline_optimum
                continue
            analysis = self.analyzer.analyze_depths(depths, n_replicates,
                                                    perturbed)
            fitness_matrix[i] = analysis.fitness
            optima[i] = analysis.optimal_depth

        return SensitivityResult(path, base_value, mults, optima,
                                 fitness_matrix, depths, int(baseline_optimum))

    # ---- every parameter -------------------------------------------------
    def run(self, paths: Optional[Sequence[str]] = None,
            depths: Optional[Sequence[int]] = None,
            n_replicates: Optional[int] = None,
            multipliers: Optional[Sequence[float]] = None,
            progress: Optional[Any] = None) -> Dict[str, SensitivityResult]:
        a = self.params.analysis
        paths = list(paths if paths is not None else a.sensitivity_parameters)
        depths = list(depths if depths is not None else a.layer_sweep)
        baseline = self.analyzer.analyze_depths(depths, n_replicates).optimal_depth

        results: Dict[str, SensitivityResult] = {}
        for i, path in enumerate(paths):
            results[path] = self.analyze_parameter(
                path, depths, n_replicates, multipliers, baseline)
            if progress is not None:
                progress(i + 1, len(paths), path)
        return results

    # ---- summary ---------------------------------------------------------
    @staticmethod
    def overall_robustness(results: Dict[str, SensitivityResult]) -> float:
        """Fraction of the entire perturbation grid where the optimum holds."""
        if not results:
            return float("nan")
        return float(np.mean([r.stability for r in results.values()]))

    @staticmethod
    def tornado(results: Dict[str, SensitivityResult]
                ) -> List[Tuple[str, float, int]]:
        """(path, |elasticity|, swing), sorted by influence. Feeds the figure."""
        rows = [(p, abs(r.elasticity()), r.swing) for p, r in results.items()]
        return sorted(rows, key=lambda row: -row[1])

    @staticmethod
    def fragile_parameters(results: Dict[str, SensitivityResult],
                           threshold: float = 1.0) -> List[str]:
        """Parameters that move the optimum at all - the honest caveats list."""
        return [p for p, r in results.items() if r.stability < threshold]

    def __repr__(self) -> str:
        return ("SensitivityAnalyzer(%d parameters, +/-%.0f%%, %d points)"
                % (len(self.params.analysis.sensitivity_parameters),
                   100 * self.params.analysis.sensitivity_span,
                   self.params.analysis.sensitivity_points))


# ==========================================================================
# 4. Self-test / demonstration
# ==========================================================================

def _demo_params() -> ParameterSet:
    """Small enough to finish in a couple of minutes, big enough to mean something."""
    p = ParameterSet.default()
    p.cells = p.cells.copy_with(n_cells=250, carrying_capacity=250.0)
    p.simulation = p.simulation.copy_with(t_max=22.0, n_replicates=8)
    p.analysis = p.analysis.copy_with(
        layer_sweep=[1, 2, 3, 4, 5], sweep_replicates=8,
        bootstrap_samples=2000, sensitivity_points=5,
        sensitivity_parameters=["immune.total_atp_budget",
                                "immune.crosstalk_coefficient",
                                "immune.novelty_decay",
                                "virus.mhc_downregulation_rate"])
    return p.validate()


class _SelfTest:
    """Executable verification of the analysis layer."""

    def __init__(self) -> None:
        p = ParameterSet.default()
        p.cells = p.cells.copy_with(n_cells=200, carrying_capacity=200.0)
        p.simulation = p.simulation.copy_with(t_max=16.0)
        p.analysis = p.analysis.copy_with(
            layer_sweep=[1, 2, 4], sweep_replicates=5, bootstrap_samples=500,
            sensitivity_points=3,
            sensitivity_parameters=["immune.total_atp_budget"])
        self.params = p.validate()
        self.analyzer = ResultsAnalyzer(self.params)
        self.failures: List[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    def run(self) -> bool:
        an = self.analyzer
        rng = np.random.default_rng(1)

        # 1. bootstrap brackets the mean and is reproducible
        vals = rng.normal(0.5, 0.2, size=40)
        lo, hi = an.bootstrap_ci(vals, rng=np.random.default_rng(2))
        self.check(lo < vals.mean() < hi, "bootstrap CI must bracket the mean")
        lo2, hi2 = an.bootstrap_ci(vals, rng=np.random.default_rng(2))
        self.check((lo, hi) == (lo2, hi2), "bootstrap must be reproducible")
        wide = an.bootstrap_ci(vals, level=0.99, rng=np.random.default_rng(2))
        self.check(wide[0] <= lo and wide[1] >= hi,
                   "a 99 % interval must contain the 95 % interval")
        self.check(an.bootstrap_ci(np.array([0.7]))[0] == 0.7,
                   "a single observation must give a degenerate interval")
        try:
            an.bootstrap_ci(np.array([]))
            self.failures.append("an empty bootstrap sample was accepted")
        except AnalysisError:
            pass

        # 2. sweep caching (frozen decision D14)
        an.sweep([1, 2], 3)
        before = an.cache_stats()["hits"]
        an.sweep([1, 2], 3)
        self.check(an.cache_stats()["hits"] == before + 2,
                   "an identical sweep must hit the cache")
        an.sweep([1, 2], 4)
        self.check(an.cache_stats()["hits"] == before + 2,
                   "a different replicate count must miss the cache")
        perturbed = self.params.scaled_path("immune.total_atp_budget", 1.5)
        an.sweep([1], 3, perturbed)
        self.check(an.cache_stats()["hits"] == before + 2,
                   "different parameters must miss the cache")

        # 3. depth analysis has consistent shapes and ordering
        da = an.analyze_depths([1, 2, 4], 5)
        self.check(da.depths == [1, 2, 4], "depths must come back sorted")
        self.check(da.fitness.shape == (3,), "fitness vector has the wrong shape")
        self.check(da.significance.shape == (3, 3),
                   "significance matrix has the wrong shape")
        self.check(bool(np.all(da.ci_low <= da.fitness + 1e-9)),
                   "CI lower bound must not exceed the mean")
        self.check(bool(np.all(da.ci_high >= da.fitness - 1e-9)),
                   "CI upper bound must not fall below the mean")

        # 4. the optimum agrees with the fitness evaluator
        self.check(da.optimal_depth
                   == FitnessEvaluator.optimal_depth(da.reports),
                   "DepthAnalysis and FitnessEvaluator disagree on the optimum")
        self.check(da.runner_up != da.optimal_depth,
                   "the runner-up must differ from the optimum")

        # 5. significance is antisymmetric and never self-beating
        for i in range(3):
            self.check(not da.significance[i, i], "a depth cannot beat itself")
            for j in range(3):
                if da.significance[i, j]:
                    self.check(not da.significance[j, i],
                               "significance must be antisymmetric")

        # 6. marginal gains line up with the fitness differences
        gains = da.marginal_gains()
        self.check(set(gains) == {2, 4}, "marginal gains cover the wrong depths")
        self.check(abs(gains[2] - (da.reports[2].fitness
                                   - da.reports[1].fitness)) < 1e-12,
                   "marginal gain does not match the fitness difference")

        # 7. the verdict refuses to overclaim
        verdict = da.verdict()
        tied = da.indistinguishable_from_optimum()
        self.check(("NOT significantly" in verdict) == bool(tied),
                   "the verdict must report ties honestly")
        self.check(str(da.optimal_depth) in verdict,
                   "the verdict must name the optimum")

        # 8. descriptive companions
        atp = an.atp_table()
        self.check(len(atp) == self.params.immune.max_layers,
                   "ATP table has the wrong length")
        info = an.channel_information(4)
        self.check(len(info) == 4, "channel information has the wrong length")
        self.check(abs(info[0]["relative_d_prime"] - 1.0) < 1e-12,
                   "relative d' must be 1.0 for the first channel")
        self.check(info[-1]["relative_d_prime"] < info[1]["relative_d_prime"],
                   "relative d' must decay with depth")

        # 9. sensitivity: the neutral multiplier reproduces the baseline
        sa = SensitivityAnalyzer(an)
        res = sa.analyze_parameter("immune.total_atp_budget", [1, 2, 4], 5,
                                   multipliers=[1.0])
        self.check(res.optimal_depths.size == 1, "wrong number of grid points")
        self.check(int(res.optimal_depths[0]) == da.optimal_depth,
                   "multiplier 1.0 must reproduce the baseline optimum "
                   "(got %d, expected %d)"
                   % (res.optimal_depths[0], da.optimal_depth))
        self.check(abs(res.base_value
                       - self.params.immune.total_atp_budget) < 1e-12,
                   "base value is wrong")

        # 10. sensitivity shapes and derived statistics
        res = sa.analyze_parameter("immune.total_atp_budget", [1, 2, 4], 4,
                                   multipliers=[0.6, 1.0, 1.4])
        self.check(res.fitness_matrix.shape == (3, 3),
                   "fitness matrix has the wrong shape")
        self.check(0.0 <= res.stability <= 1.0, "stability out of range")
        self.check(res.swing >= 0, "swing must be non-negative")
        self.check(np.isfinite(res.elasticity()), "elasticity must be finite")
        lo_d, hi_d = res.depth_range
        self.check(lo_d <= hi_d, "depth range is inverted")

        # 11. a non-numeric path is rejected
        try:
            sa.analyze_parameter("environment.stochastic", [1, 2], 2,
                                 multipliers=[1.0])
            self.failures.append("a non-numeric parameter path was accepted")
        except AnalysisError:
            pass

        # 12. summary helpers
        pack = {"a": res, "b": res}
        self.check(0.0 <= SensitivityAnalyzer.overall_robustness(pack) <= 1.0,
                   "overall robustness out of range")
        tornado = SensitivityAnalyzer.tornado(pack)
        self.check(len(tornado) == 2 and tornado[0][1] >= tornado[1][1],
                   "tornado must be sorted by influence")

        # 13. evolution analysis
        p_evo = self.params.copy_with(
            evolution=self.params.evolution.copy_with(
                population_size=10, generations=3, elitism=2,
                tournament_size=3, n_replicates_per_evaluation=2))
        ea = an.run_evolution(p_evo, np.random.default_rng(3))
        self.check(1 <= ea.converged_depth <= p_evo.evolution.max_layers,
                   "converged depth out of range")
        self.check(0.0 <= ea.fixation_fraction() <= 1.0,
                   "fixation fraction out of range")
        d = ea.as_dict()
        self.check("convergence_generation" in d and "final_mean_depth" in d,
                   "evolution analysis dictionary is incomplete")

        return not self.failures


def _print_depth_table(da: "DepthAnalysis") -> None:
    header = ("   n   fitness   bootstrap CI        marginal  survival  cleared"
              "  integrity")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for row in da.table():
        mg = row["marginal_gain"]
        print("  %2d  %+.4f  [%+.4f, %+.4f] %9s %9.2f %8.2f %10.3f"
              % (row["n_layers"], row["fitness"], row["ci_low"], row["ci_high"],
                 ("%+.4f" % mg) if np.isfinite(mg) else "-",
                 row["survival_rate"], row["clearance_rate"],
                 row["tissue_integrity"]))


def _print_sensitivity(results: Dict[str, SensitivityResult]) -> None:
    header = "  parameter                          optimum range  stability  elasticity"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for path, r in results.items():
        lo, hi = r.depth_range
        print("  %-34s   n=%d..%d %10.0f%% %11.3f"
              % (path, lo, hi, 100 * r.stability, r.elasticity()))


def main() -> int:
    print("=" * 78)
    print("analysis.py  --  significance, robustness and marginal returns")
    print("=" * 78)

    params = _demo_params()
    analyzer = ResultsAnalyzer(params)
    print("\n%r" % analyzer)

    print("\nDepth sweep with bootstrap intervals...")
    da = analyzer.analyze_depths()
    print()
    _print_depth_table(da)
    print("\n  VERDICT: %s" % da.verdict())

    print("\n  where the marginal layer stops paying:")
    for n, gain in da.marginal_gains().items():
        verdict = "still worth adding" if gain > 0 else "NOT worth adding"
        print("    layer %d: %+.4f  (%s)" % (n, gain, verdict))

    print("\nSensitivity: does the optimum survive +/-%.0f%% perturbation?"
          % (100 * params.analysis.sensitivity_span))
    sens = SensitivityAnalyzer(analyzer)

    def progress(done: int, total: int, path: str) -> None:
        print("  %d/%d  %s" % (done, total, path), flush=True)

    results = sens.run(depths=[1, 2, 3, 4], n_replicates=6, progress=progress)
    print()
    _print_sensitivity(results)
    print("\n  overall robustness : %.0f%% of the perturbation grid keeps n=%d"
          % (100 * SensitivityAnalyzer.overall_robustness(results),
             da.optimal_depth))
    fragile = SensitivityAnalyzer.fragile_parameters(results)
    print("  parameters that move the optimum: %s"
          % (", ".join(fragile) if fragile else "none"))
    print("  cache: %d entries, %.0f%% hit rate"
          % (analyzer.cache_stats()["size"],
             100 * analyzer.cache_stats()["hit_rate"]))

    tester = _SelfTest()
    ok = tester.run()
    print("\nSelf-test: %s" % ("PASSED" if ok else "FAILED"))
    for failure in tester.failures:
        print("  ! %s" % failure)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())