"""
fitness.py
==========

Converts simulation outcomes into a scalar Darwinian fitness, and decomposes
that scalar into named benefits and costs so the result can be explained rather
than merely asserted.

The fitness function
--------------------
Fitness is evaluated **per replicate** and then averaged, rather than being
computed from averaged metrics. The two differ whenever a term is non-linear
(the clearance term is), and the per-replicate form is the correct one: it is
individual hosts, not cohort averages, that live or die.

    fitness = w_survival        * survived
            - w_clearance       * saturate(clearance_time, reference)
            - w_atp             * (atp_consumed / reference_atp)
            - w_immunopathology * (weighted_pathology / n_cells)
            - w_tissue_loss     * (1 - tissue_integrity)
            - w_layer_cost      * n_layers
            - failure_penalty   * (virus never cleared)

Two normalisation choices deserve comment.

*Clearance* uses a saturating transform ``t / (t + reference)`` rather than a
linear ratio. A linear ratio is unbounded, so a host that never clears would
contribute a cost of ``t_max / 12 = 2.5`` and swamp every other term. The
saturating form is bounded in [0, 1), monotone, and still discriminates
strongly in the region that matters (t = 9 gives 0.43, t = 27 gives 0.69).

*Clearance time is censored*: replicates that never clear are scored at
``t_max``, not dropped. Dropping them inverts the answer. In the sweep printed
by `simulation.py`, the 8-layer stack shows a mean clearance time of 9.6 days
against CTL+NK's 19.3 - but only because 80 % of its replicates never cleared
at all and contributed no data point. Censoring turns that 9.6 into 25.9.

What this module does NOT do
----------------------------
It never inspects `n_layers` except through `w_layer_cost`, and it never knows
which layer is CTL, NK or hypothetical. All of the structure that makes depth
expensive is already in the outcome metrics - ATP, pathology, tissue loss,
failure to clear. If the optimum lands at 2, that is because the *biology*
produced it, not because the fitness function was told to prefer shallow
stacks. `w_layer_cost` is deliberately tiny (0.02) so it cannot manufacture the
result on its own; the self-test verifies that setting it to zero leaves the
ranking unchanged.

Run directly for a self-test and a fitness decomposition across depths:

    $ python fitness.py
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from parameters import FitnessParameters, ParameterSet
from simulation import Simulation, SimulationResult

__all__ = [
    "FitnessError",
    "FitnessComponents",
    "FitnessReport",
    "FitnessEvaluator",
]


class FitnessError(RuntimeError):
    """Raised on illegal fitness operations."""


# ==========================================================================
# 1. Component decomposition
# ==========================================================================

class FitnessComponents:
    """Named benefits and costs whose signed sum is the fitness.

    Kept as an explicit object rather than a bare float so `analysis.py` and
    `visualization.py` can show *why* a depth wins, not just that it does.
    """

    #: Cost keys, in the order used by stacked figures.
    COST_KEYS = ("clearance", "atp", "immunopathology", "tissue_loss",
                 "layer_cost", "failure")
    BENEFIT_KEYS = ("survival",)

    __slots__ = ("benefits", "costs")

    def __init__(self, benefits: Dict[str, float],
                 costs: Dict[str, float]) -> None:
        self.benefits = dict(benefits)
        self.costs = dict(costs)

    @property
    def total_benefit(self) -> float:
        return float(sum(self.benefits.values()))

    @property
    def total_cost(self) -> float:
        return float(sum(self.costs.values()))

    @property
    def raw_fitness(self) -> float:
        """Signed sum before the `min_fitness` floor is applied."""
        return self.total_benefit - self.total_cost

    def as_dict(self) -> Dict[str, float]:
        out = {"benefit_%s" % k: v for k, v in self.benefits.items()}
        out.update({"cost_%s" % k: v for k, v in self.costs.items()})
        out["total_benefit"] = self.total_benefit
        out["total_cost"] = self.total_cost
        return out

    @classmethod
    def mean(cls, items: Sequence["FitnessComponents"]) -> "FitnessComponents":
        if not items:
            raise FitnessError("cannot average an empty component list")
        benefits = {k: float(np.mean([c.benefits[k] for c in items]))
                    for k in items[0].benefits}
        costs = {k: float(np.mean([c.costs[k] for c in items]))
                 for k in items[0].costs}
        return cls(benefits, costs)

    def __repr__(self) -> str:
        return ("FitnessComponents(benefit=%.3f, cost=%.3f, net=%.3f)"
                % (self.total_benefit, self.total_cost, self.raw_fitness))


# ==========================================================================
# 2. Report
# ==========================================================================

class FitnessReport:
    """Fitness of one surveillance depth, with uncertainty and decomposition."""

    __slots__ = ("n_layers", "values", "components", "metrics", "params")

    def __init__(self, n_layers: int, values: np.ndarray,
                 components: FitnessComponents, metrics: Dict[str, float],
                 params: FitnessParameters) -> None:
        if values.size == 0:
            raise FitnessError("a FitnessReport needs >= 1 replicate value")
        self.n_layers = int(n_layers)
        self.values = np.asarray(values, dtype=float)
        self.components = components
        self.metrics = dict(metrics)
        self.params = params

    # ---- statistics ------------------------------------------------------
    @property
    def fitness(self) -> float:
        return float(self.values.mean())

    @property
    def n_replicates(self) -> int:
        return int(self.values.size)

    @property
    def std(self) -> float:
        return float(self.values.std(ddof=1)) if self.n_replicates > 1 else 0.0

    @property
    def sem(self) -> float:
        return self.std / np.sqrt(self.n_replicates) if self.n_replicates > 1 else 0.0

    def ci(self, z: float = 1.96) -> tuple:
        return (self.fitness - z * self.sem, self.fitness + z * self.sem)

    def significantly_better_than(self, other: "FitnessReport",
                                  z: float = 1.96) -> bool:
        """Welch-style test on the difference of two mean fitnesses.

        Used by `analysis.py` so the reported optimum comes with a claim about
        whether it is actually distinguishable from its neighbours.
        """
        se = float(np.sqrt(self.sem ** 2 + other.sem ** 2))
        if se <= 0.0:
            return self.fitness > other.fitness
        return (self.fitness - other.fitness) / se > z

    # ---- reporting -------------------------------------------------------
    def as_dict(self) -> Dict[str, float]:
        out = {"n_layers": float(self.n_layers), "fitness": self.fitness,
               "fitness_std": self.std, "fitness_sem": self.sem,
               "n_replicates": float(self.n_replicates)}
        out.update(self.components.as_dict())
        out.update({"metric_%s" % k: v for k, v in self.metrics.items()})
        return out

    def __lt__(self, other: "FitnessReport") -> bool:
        return self.fitness < other.fitness

    def __repr__(self) -> str:
        return ("FitnessReport(n=%d, fitness=%.4f +/- %.4f)"
                % (self.n_layers, self.fitness, self.sem))


# ==========================================================================
# 3. Evaluator
# ==========================================================================

class FitnessEvaluator:
    """Turns simulation outcomes into fitness.

    Stateless: one evaluator may be shared across every depth, replicate and
    GA generation.
    """

    def __init__(self, params: FitnessParameters) -> None:
        self.params = params.clone().validate()

    # ---- normalisation helpers -------------------------------------------
    @staticmethod
    def saturate(value: float, reference: float) -> float:
        """Bounded monotone map [0, inf) -> [0, 1), equal to 0.5 at `reference`."""
        value = max(0.0, float(value))
        return value / (value + float(reference))

    # ---- one replicate ---------------------------------------------------
    def evaluate_replicate(self, outcome: Dict[str, Any], n_cells: int,
                           t_max: float, n_layers: int) -> FitnessComponents:
        """Score a single host. Pure function of the outcome dictionary.

        Accepting a plain dict (rather than a `SimulationResult`) keeps the
        fitness function unit-testable on synthetic outcomes, without running
        any biology.
        """
        required = ("survived", "cleared", "clearance_time", "tissue_integrity",
                    "immunopathology", "atp_consumed")
        missing = [k for k in required if k not in outcome]
        if missing:
            raise FitnessError("outcome is missing keys: %s" % missing)

        p = self.params

        # censoring: a host that never cleared is scored at the horizon
        raw_time = float(outcome["clearance_time"])
        cleared = bool(outcome["cleared"]) and np.isfinite(raw_time)
        clearance_time = raw_time if cleared else float(t_max)

        benefits = {
            "survival": p.w_survival * float(bool(outcome["survived"])),
        }
        costs = {
            "clearance": p.w_clearance * self.saturate(
                clearance_time, p.reference_clearance_time),
            "atp": p.w_atp * (float(outcome["atp_consumed"]) / p.reference_atp),
            "immunopathology": p.w_immunopathology * (
                float(outcome["immunopathology"]) / max(1, int(n_cells))),
            "tissue_loss": p.w_tissue_loss * (
                1.0 - float(outcome["tissue_integrity"])),
            "layer_cost": p.w_layer_cost * float(n_layers),
            "failure": p.failure_penalty * (0.0 if cleared else 1.0),
        }
        return FitnessComponents(benefits, costs)

    def score_replicate(self, outcome: Dict[str, Any], n_cells: int,
                        t_max: float, n_layers: int) -> float:
        """Floored scalar fitness of a single host."""
        raw = self.evaluate_replicate(outcome, n_cells, t_max, n_layers).raw_fitness
        return float(max(self.params.min_fitness, raw))

    # ---- a whole SimulationResult ----------------------------------------
    def evaluate(self, result: SimulationResult) -> FitnessReport:
        """Score every replicate, then average (see module docstring)."""
        params: ParameterSet = result.params
        n_cells = params.cells.n_cells
        t_max = params.simulation.t_max
        n = result.n_layers

        components = [self.evaluate_replicate(r.outcome, n_cells, t_max, n)
                      for r in result.replicates]
        values = np.array([max(self.params.min_fitness, c.raw_fitness)
                           for c in components], dtype=float)

        metrics = {
            "survival_rate": result.survival_rate,
            "clearance_rate": result.clearance_rate,
            "clearance_time_censored": result.mean_clearance_time_censored,
            "tissue_integrity": result.mean_integrity,
            "immunopathology": result.mean_immunopathology,
            "atp_utilisation": result.mean_atp_utilisation,
            "mean_sufficiency": result.mean("mean_sufficiency"),
        }
        return FitnessReport(n, values, FitnessComponents.mean(components),
                             metrics, self.params)

    def evaluate_sweep(self, results: Dict[int, SimulationResult]
                       ) -> Dict[int, FitnessReport]:
        return {n: self.evaluate(r) for n, r in sorted(results.items())}

    # ---- conclusions -----------------------------------------------------
    @staticmethod
    def optimal_depth(reports: Dict[int, FitnessReport]) -> int:
        if not reports:
            raise FitnessError("no reports to compare")
        return max(reports, key=lambda n: reports[n].fitness)

    @staticmethod
    def ranking(reports: Dict[int, FitnessReport]) -> List[int]:
        return sorted(reports, key=lambda n: -reports[n].fitness)

    @staticmethod
    def is_optimum_significant(reports: Dict[int, FitnessReport],
                               z: float = 1.96) -> bool:
        """True if the best depth beats the runner-up beyond sampling noise."""
        order = FitnessEvaluator.ranking(reports)
        if len(order) < 2:
            return False
        return reports[order[0]].significantly_better_than(reports[order[1]], z)

    def __repr__(self) -> str:
        w = {f: getattr(self.params, f) for f in
             ("w_survival", "w_clearance", "w_atp", "w_immunopathology",
              "w_tissue_loss", "w_layer_cost")}
        return "FitnessEvaluator(%s)" % w


# ==========================================================================
# 4. Self-test / demonstration
# ==========================================================================

def _synthetic(survived: bool = True, cleared: bool = True,
               clearance_time: float = 12.0, integrity: float = 0.9,
               pathology: float = 0.0, atp: float = 50.0) -> Dict[str, Any]:
    """A minimal outcome dictionary for unit-testing the fitness function."""
    return {"survived": survived, "cleared": cleared,
            "clearance_time": clearance_time if cleared else float("nan"),
            "tissue_integrity": integrity, "immunopathology": pathology,
            "atp_consumed": atp}


class _SelfTest:
    """Executable verification of the fitness function."""

    N_CELLS = 400
    T_MAX = 30.0

    def __init__(self) -> None:
        self.params = FitnessParameters()
        self.ev = FitnessEvaluator(self.params)
        self.failures: List[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    def score(self, n_layers: int = 2, **kwargs: Any) -> float:
        return self.ev.score_replicate(_synthetic(**kwargs), self.N_CELLS,
                                       self.T_MAX, n_layers)

    def run(self) -> bool:
        ev = self.ev

        # 1. components sum exactly to the raw fitness
        c = ev.evaluate_replicate(_synthetic(), self.N_CELLS, self.T_MAX, 2)
        self.check(abs(c.raw_fitness - (c.total_benefit - c.total_cost)) < 1e-12,
                   "components must sum to the raw fitness")
        self.check(set(c.costs) == set(FitnessComponents.COST_KEYS),
                   "cost keys drifted from COST_KEYS")

        # 2. monotonicity in every argument, holding the rest fixed
        self.check(self.score(survived=True) > self.score(survived=False),
                   "survival must increase fitness")
        self.check(self.score(integrity=0.9) > self.score(integrity=0.4),
                   "tissue loss must decrease fitness")
        self.check(self.score(pathology=0.0) > self.score(pathology=100.0),
                   "immunopathology must decrease fitness")
        self.check(self.score(atp=50.0) > self.score(atp=100.0),
                   "ATP expenditure must decrease fitness")
        self.check(self.score(clearance_time=8.0) > self.score(clearance_time=25.0),
                   "slow clearance must decrease fitness")
        self.check(self.score(n_layers=2) > self.score(n_layers=8),
                   "extra layers must carry a direct cost")

        # 3. censoring: never clearing is worse than clearing at the horizon
        never = self.score(cleared=False)
        late = self.score(cleared=True, clearance_time=self.T_MAX)
        self.check(never < late,
                   "failing to clear must score below clearing at t_max "
                   "(%.4f vs %.4f)" % (never, late))

        # 4. the saturating transform is bounded and monotone
        vals = [FitnessEvaluator.saturate(t, 12.0) for t in (0, 6, 12, 30, 1e6)]
        self.check(all(0.0 <= v < 1.0 for v in vals), "saturate left [0, 1)")
        self.check(all(b > a for a, b in zip(vals, vals[1:])),
                   "saturate must be strictly increasing")
        self.check(abs(vals[2] - 0.5) < 1e-12,
                   "saturate must equal 0.5 at the reference")

        # 5. zeroing all weights leaves only survival
        bare = FitnessEvaluator(self.params.copy_with(
            w_clearance=0.0, w_atp=0.0, w_immunopathology=0.0,
            w_tissue_loss=0.0, w_layer_cost=0.0, failure_penalty=0.0))
        s = bare.score_replicate(_synthetic(survived=True), self.N_CELLS,
                                 self.T_MAX, 5)
        self.check(abs(s - self.params.w_survival) < 1e-12,
                   "with all costs zeroed, fitness must equal w_survival")

        # 6. the floor is non-binding in the realistic range but does clamp
        worst = self.ev.score_replicate(
            _synthetic(survived=False, cleared=False, integrity=0.0,
                       pathology=1e6, atp=1e6), self.N_CELLS, self.T_MAX, 8)
        self.check(worst == self.params.min_fitness,
                   "an absurd genome must be clamped to min_fitness")
        normal = self.score()
        self.check(normal > self.params.min_fitness + 1.0,
                   "the floor must not bind on a normal genome")

        # 7. determinism and purity
        a = ev.evaluate_replicate(_synthetic(), self.N_CELLS, self.T_MAX, 2)
        b = ev.evaluate_replicate(_synthetic(), self.N_CELLS, self.T_MAX, 2)
        self.check(a.as_dict() == b.as_dict(), "the fitness function must be pure")

        # 8. missing keys are rejected loudly
        try:
            ev.evaluate_replicate({"survived": True}, self.N_CELLS, self.T_MAX, 2)
            self.failures.append("an incomplete outcome was accepted")
        except FitnessError:
            pass

        # 9. per-replicate averaging differs from averaging-then-scoring.
        #    Confirms the non-linearity is real, so the choice matters.
        outcomes = [_synthetic(cleared=True, clearance_time=4.0),
                    _synthetic(cleared=True, clearance_time=28.0)]
        per_rep = np.mean([ev.score_replicate(o, self.N_CELLS, self.T_MAX, 2)
                           for o in outcomes])
        pooled = ev.score_replicate(_synthetic(cleared=True, clearance_time=16.0),
                                    self.N_CELLS, self.T_MAX, 2)
        self.check(abs(per_rep - pooled) > 1e-6,
                   "the clearance term should be non-linear; if these agree, "
                   "per-replicate scoring is pointless")

        # 10. report statistics
        vals = np.array([0.1, 0.2, 0.3, 0.4])
        rep = FitnessReport(2, vals, FitnessComponents({"survival": 1.0},
                                                       {"atp": 0.5}),
                            {}, self.params)
        self.check(abs(rep.fitness - 0.25) < 1e-12, "mean fitness is wrong")
        lo, hi = rep.ci()
        self.check(lo < rep.fitness < hi, "CI must bracket the mean")
        strong = FitnessReport(3, vals + 5.0,
                               FitnessComponents({"survival": 1.0}, {"atp": 0.5}),
                               {}, self.params)
        self.check(strong.significantly_better_than(rep),
                   "a large separation must register as significant")
        self.check(not rep.significantly_better_than(rep),
                   "a report cannot beat itself")

        # 11. THE KEY CONTROL: w_layer_cost must not be what produces the answer
        params = ParameterSet.default()
        params.cells = params.cells.copy_with(n_cells=300, carrying_capacity=300.0)
        params.simulation = params.simulation.copy_with(t_max=25.0)
        params.validate()
        sweep = Simulation(params).run_sweep([1, 2, 3, 5, 8], n_replicates=6,
                                             record=False)
        with_cost = FitnessEvaluator(self.params).evaluate_sweep(sweep)
        no_cost = FitnessEvaluator(
            self.params.copy_with(w_layer_cost=0.0)).evaluate_sweep(sweep)
        self.check(FitnessEvaluator.optimal_depth(with_cost)
                   == FitnessEvaluator.optimal_depth(no_cost),
                   "the optimum must NOT depend on the explicit per-layer cost "
                   "(with=%d, without=%d)"
                   % (FitnessEvaluator.optimal_depth(with_cost),
                      FitnessEvaluator.optimal_depth(no_cost)))

        # 12. ranking is a permutation of the depths present
        order = FitnessEvaluator.ranking(with_cost)
        self.check(sorted(order) == sorted(with_cost),
                   "ranking must cover every depth exactly once")

        return not self.failures


def _print_fitness_table(reports: Dict[int, FitnessReport]) -> None:
    header = ("   n   fitness        surv   -clear   -atp   -path  -tissue"
              "  -layer   -fail")
    print(header)
    print("  " + "-" * (len(header) - 2))
    best = FitnessEvaluator.optimal_depth(reports)
    for n in sorted(reports):
        r = reports[n]
        c = r.components
        mark = "  <== optimum" if n == best else ""
        print("  %2d  %+.4f+/-%.3f  %.3f  %6.3f %6.3f %6.3f %7.3f %7.3f %7.3f%s"
              % (n, r.fitness, r.sem, c.benefits["survival"],
                 c.costs["clearance"], c.costs["atp"],
                 c.costs["immunopathology"], c.costs["tissue_loss"],
                 c.costs["layer_cost"], c.costs["failure"], mark))


def main() -> int:
    print("=" * 78)
    print("fitness.py  --  outcomes to Darwinian fitness")
    print("=" * 78)

    params = ParameterSet.default()
    params.cells = params.cells.copy_with(n_cells=400, carrying_capacity=400.0)
    params.validate()

    ev = FitnessEvaluator(params.fitness)
    print("\n%r" % ev)

    n_reps = 10
    print("\nEvaluating %d depths x %d replicates..."
          % (len(params.analysis.layer_sweep), n_reps))
    sweep = Simulation(params).run_sweep(params.analysis.layer_sweep,
                                         n_replicates=n_reps, record=False)
    reports = ev.evaluate_sweep(sweep)

    print("\nFitness decomposition (benefit minus each cost):")
    _print_fitness_table(reports)

    order = FitnessEvaluator.ranking(reports)
    print("\n  ranking          : %s" % " > ".join("n=%d" % n for n in order))
    print("  optimal depth    : n = %d" % order[0])
    print("  beats runner-up  : %s"
          % ("yes" if FitnessEvaluator.is_optimum_significant(reports)
             else "NOT significantly (needs more replicates)"))

    tester = _SelfTest()
    ok = tester.run()
    print("\nSelf-test: %s" % ("PASSED" if ok else "FAILED"))
    for failure in tester.failures:
        print("  ! %s" % failure)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())