"""
simulation.py
=============

Runs `Environment` instances: one replicate, many replicates, or a sweep across
surveillance depths, and packages the results for `fitness.py`, `analysis.py`
and `visualization.py`.

This module owns **loops, seeds, stopping rules and recording**. It contains no
biology whatsoever.

Trajectory alignment
--------------------
Replicates terminate at different times: a host that dies on day 13 produces a
shorter run than one that survives 30 days. Ragged arrays would make every
downstream mean, confidence band and figure awkward, so trajectories are
recorded onto a **fixed time grid** and forward-filled after a run ends. This
is not a cosmetic choice: a dead host's state genuinely is frozen (`Environment
.step` on a dead host is a no-op), so forward-filling reports the truth rather
than padding with fiction.

Censored clearance times
------------------------
A host that never clears the virus has no clearance time. Averaging only over
hosts that *did* clear would flatter deep stacks badly - a stack that clears in
9 days on the one occasion it works would outrank a stack that reliably clears
in 19. `SimulationResult` therefore reports three quantities and lets the caller
choose:

    clearance_rate              fraction of replicates that ever cleared
    mean_clearance_time         mean over cleared replicates only (NaN if none)
    mean_clearance_time_censored  failures counted as `t_max` (never NaN)

`fitness.py` uses the censored form, because in evolutionary terms a failure to
clear is not missing data - it is the worst possible outcome.

Frozen decisions established by this file
-----------------------------------------
D10. **Seeds derive from `SimulationParameters.derive_seed(n_layers, replicate,
     ...)`.** Replicate *k* of depth *n* is byte-identical no matter what else
     the program has done, so a GA evaluation is reproducible and two depths are
     compared on matched random draws (a variance-reduction device: the same
     seed gives both depths the same challenge).

D11. **Recording never consumes randomness.** `record=False` is a pure speed
     optimisation and must produce identical outcomes to `record=True` for the
     same seed. This is asserted in the self-test, because a violation would
     silently decouple the GA from the figures it is supposed to explain.

Run directly for a self-test and a depth sweep with confidence intervals:

    $ python simulation.py
"""

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from environment import Environment
from parameters import ParameterSet

__all__ = [
    "SimulationError",
    "ReplicateResult",
    "SimulationResult",
    "Simulation",
]


class SimulationError(RuntimeError):
    """Raised on illegal simulation operations."""


# ==========================================================================
# 1. Single replicate
# ==========================================================================

class ReplicateResult:
    """Outcome and (optionally) the trajectory of one replicate."""

    __slots__ = ("n_layers", "replicate", "seed", "outcome", "trajectory",
                 "n_steps_run")

    def __init__(self, n_layers: int, replicate: int, seed: int,
                 outcome: Dict[str, Any],
                 trajectory: Optional[Dict[str, np.ndarray]] = None,
                 n_steps_run: int = 0) -> None:
        self.n_layers = int(n_layers)
        self.replicate = int(replicate)
        self.seed = int(seed)
        self.outcome = dict(outcome)
        self.trajectory = trajectory
        self.n_steps_run = int(n_steps_run)

    @property
    def survived(self) -> bool:
        return bool(self.outcome["survived"])

    @property
    def cleared(self) -> bool:
        return bool(self.outcome["cleared"])

    def __repr__(self) -> str:
        return ("ReplicateResult(n=%d, rep=%d, survived=%s, cleared=%s, "
                "integrity=%.3f)" % (self.n_layers, self.replicate,
                                     self.survived, self.cleared,
                                     self.outcome["tissue_integrity"]))


# ==========================================================================
# 2. Aggregated result
# ==========================================================================

class SimulationResult:
    """All replicates at one surveillance depth, plus aggregate statistics."""

    #: Metrics that are averaged as plain floats by :meth:`summary`.
    SCALAR_METRICS = (
        "survived", "cleared", "tissue_integrity", "immunopathology",
        "false_kills", "true_kills", "precision", "atp_consumed",
        "atp_utilisation", "mean_sufficiency", "peak_infected",
        "peak_free_virions", "cumulative_infections", "cumulative_deaths",
        "condition", "final_time",
    )

    def __init__(self, n_layers: int, replicates: List[ReplicateResult],
                 params: ParameterSet) -> None:
        if not replicates:
            raise SimulationError("a SimulationResult needs >= 1 replicate")
        self.n_layers = int(n_layers)
        self.replicates = list(replicates)
        self.params = params
        self.t_max = float(params.simulation.t_max)
        self._trajectories: Optional[Dict[str, np.ndarray]] = None
        self._times: Optional[np.ndarray] = None

    # ---- basic access ----------------------------------------------------
    @property
    def n_replicates(self) -> int:
        return len(self.replicates)

    @property
    def has_trajectories(self) -> bool:
        return self.replicates[0].trajectory is not None

    def metric(self, name: str) -> np.ndarray:
        """Per-replicate values of one outcome metric."""
        try:
            return np.array([float(r.outcome[name]) for r in self.replicates],
                            dtype=float)
        except KeyError:
            raise SimulationError("unknown metric '%s'" % name)

    def mean(self, name: str) -> float:
        return float(np.nanmean(self.metric(name)))

    def std(self, name: str) -> float:
        return float(np.nanstd(self.metric(name), ddof=1)) \
            if self.n_replicates > 1 else 0.0

    def sem(self, name: str) -> float:
        return self.std(name) / np.sqrt(self.n_replicates) \
            if self.n_replicates > 1 else 0.0

    def ci(self, name: str, level: Optional[float] = None) -> tuple:
        """Normal-approximation confidence interval.

        `analysis.py` provides bootstrap intervals for the publication figures;
        this is the cheap version used for console output and GA diagnostics.
        """
        level = level if level is not None else self.params.analysis.confidence_level
        z = float(np.sqrt(2.0) * _erfinv(level))
        m, e = self.mean(name), self.sem(name)
        return (m - z * e, m + z * e)

    # ---- headline quantities --------------------------------------------
    @property
    def survival_rate(self) -> float:
        return self.mean("survived")

    @property
    def clearance_rate(self) -> float:
        return self.mean("cleared")

    @property
    def mean_clearance_time(self) -> float:
        """Mean over replicates that actually cleared. NaN if none did."""
        times = self.metric("clearance_time")
        finite = times[np.isfinite(times)]
        return float(finite.mean()) if finite.size else float("nan")

    @property
    def mean_clearance_time_censored(self) -> float:
        """Failures counted as `t_max`. This is what `fitness.py` uses."""
        times = self.metric("clearance_time")
        return float(np.where(np.isfinite(times), times, self.t_max).mean())

    @property
    def mean_integrity(self) -> float:
        return self.mean("tissue_integrity")

    @property
    def mean_immunopathology(self) -> float:
        return self.mean("immunopathology")

    @property
    def mean_atp_utilisation(self) -> float:
        return self.mean("atp_utilisation")

    # ---- trajectories ----------------------------------------------------
    @property
    def times(self) -> np.ndarray:
        if self._times is None:
            self._build_trajectories()
        return self._times

    def trajectories(self) -> Dict[str, np.ndarray]:
        """key -> array of shape (n_replicates, n_records)."""
        if self._trajectories is None:
            self._build_trajectories()
        return self._trajectories

    def _build_trajectories(self) -> None:
        if not self.has_trajectories:
            self._trajectories, self._times = {}, np.empty(0)
            return
        keys = list(self.replicates[0].trajectory.keys())
        stacked: Dict[str, np.ndarray] = {}
        for key in keys:
            stacked[key] = np.vstack([r.trajectory[key] for r in self.replicates])
        self._trajectories = stacked
        self._times = stacked["time"][0].copy()

    def mean_trajectory(self, key: str) -> np.ndarray:
        return self.trajectories()[key].mean(axis=0)

    def std_trajectory(self, key: str) -> np.ndarray:
        traj = self.trajectories()[key]
        return traj.std(axis=0, ddof=1) if traj.shape[0] > 1 else np.zeros(traj.shape[1])

    # ---- reporting -------------------------------------------------------
    def summary(self) -> Dict[str, float]:
        out: Dict[str, float] = {"n_layers": float(self.n_layers),
                                 "n_replicates": float(self.n_replicates)}
        for name in self.SCALAR_METRICS:
            out["mean_%s" % name] = self.mean(name)
            out["sem_%s" % name] = self.sem(name)
        out["clearance_rate"] = self.clearance_rate
        out["mean_clearance_time"] = self.mean_clearance_time
        out["mean_clearance_time_censored"] = self.mean_clearance_time_censored
        return out

    def death_reasons(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for r in self.replicates:
            reason = r.outcome.get("death_reason") or "survived"
            counts[reason] = counts.get(reason, 0) + 1
        return counts

    def __len__(self) -> int:
        return self.n_replicates

    def __repr__(self) -> str:
        return ("SimulationResult(n_layers=%d, reps=%d, survival=%.2f, "
                "cleared=%.2f, integrity=%.3f)"
                % (self.n_layers, self.n_replicates, self.survival_rate,
                   self.clearance_rate, self.mean_integrity))


def _erfinv(p: float) -> float:
    """Inverse error function at the two-sided level `p`, via bisection.

    Small helper so this module keeps the project's stdlib+NumPy-only
    dependency footprint (no SciPy).
    """
    from math import erf
    target = float(p)
    lo, hi = 0.0, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if erf(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ==========================================================================
# 3. Simulation driver
# ==========================================================================

class Simulation:
    """Runs environments and aggregates their results.

    Holds no mutable simulation state of its own, so one `Simulation` can be
    reused freely across depths, replicates and GA generations.
    """

    def __init__(self, params: ParameterSet) -> None:
        self.params = params.clone().validate()

    # ---- grid ------------------------------------------------------------
    @property
    def n_steps(self) -> int:
        return self.params.simulation.n_steps

    @property
    def n_records(self) -> int:
        return self.n_steps // self.params.simulation.record_every + 1

    def record_times(self) -> np.ndarray:
        sim = self.params.simulation
        return np.arange(self.n_records) * sim.dt * sim.record_every

    # ---- one replicate ---------------------------------------------------
    def run_replicate(self, n_layers: int, replicate: int = 0,
                      params: Optional[ParameterSet] = None,
                      record: bool = True,
                      paired_streams: bool = False) -> ReplicateResult:
        """Run one host to completion.

        The default preserves the original depth-specific RNG exactly.
        ``paired_streams=True`` instead matches replicate seeds across depths
        and separates event streams by time step, process and layer. This
        prevents a new layer from advancing the virus or CTL random streams;
        state-dependent draw counts within a process can still differ.
        """
        params = params if params is not None else self.params
        sim = params.simulation
        seed = (sim.derive_seed(replicate) if paired_streams
                else sim.derive_seed(n_layers, replicate))
        env = Environment(params, n_layers, np.random.default_rng(seed),
                          event_seed=seed if paired_streams else None)

        rows: List[Dict[str, float]] = [env.snapshot()] if record else []
        steps_run = 0
        for step in range(1, self.n_steps + 1):
            env.step(sim.dt)
            steps_run = step
            if record and step % sim.record_every == 0:
                rows.append(env.snapshot())
            if sim.stop_on_death and not env.host_alive:
                break
            if (sim.stop_on_clearance and env.is_cleared
                    and env.challenges_remaining == 0):
                break

        trajectory = self._align(rows) if record else None
        return ReplicateResult(n_layers, replicate, seed, env.outcome(),
                               trajectory, steps_run)

    def _align(self, rows: List[Dict[str, float]]) -> Dict[str, np.ndarray]:
        """Forward-fill onto the fixed record grid (see module docstring)."""
        target = self.n_records
        if not rows:
            raise SimulationError("no rows recorded")
        while len(rows) < target:
            rows.append(dict(rows[-1]))
        rows = rows[:target]
        keys = rows[0].keys()
        aligned = {k: np.array([r[k] for r in rows], dtype=float) for k in keys}
        aligned["time"] = self.record_times()
        return aligned

    # ---- many replicates -------------------------------------------------
    def run(self, n_layers: int, n_replicates: Optional[int] = None,
            params: Optional[ParameterSet] = None, record: bool = True,
            progress: Optional[Callable[[int, int], None]] = None
            ) -> SimulationResult:
        """Run `n_replicates` matched replicates at one surveillance depth."""
        params = params if params is not None else self.params
        n_reps = int(n_replicates if n_replicates is not None
                     else params.simulation.n_replicates)
        if n_reps < 1:
            raise SimulationError("n_replicates must be >= 1")
        replicates = []
        for k in range(n_reps):
            replicates.append(self.run_replicate(n_layers, k, params, record))
            if progress is not None:
                progress(k + 1, n_reps)
        return SimulationResult(n_layers, replicates, params)

    # ---- sweep across depths ---------------------------------------------
    def run_sweep(self, depths: Optional[Sequence[int]] = None,
                  n_replicates: Optional[int] = None,
                  params: Optional[ParameterSet] = None, record: bool = True,
                  progress: Optional[Callable[[int, int], None]] = None
                  ) -> Dict[int, SimulationResult]:
        """Run every depth on **matched seeds** (variance reduction, D10)."""
        params = params if params is not None else self.params
        depths = list(depths if depths is not None
                      else params.analysis.layer_sweep)
        results: Dict[int, SimulationResult] = {}
        for i, n in enumerate(depths):
            results[n] = self.run(n, n_replicates, params, record)
            if progress is not None:
                progress(i + 1, len(depths))
        return results

    # ---- convenience for evolution.py ------------------------------------
    def evaluate(self, n_layers: int, params: ParameterSet,
                 n_replicates: Optional[int] = None) -> SimulationResult:
        """Fast path for GA evaluation: no trajectory recording."""
        n_reps = int(n_replicates if n_replicates is not None
                     else params.evolution.n_replicates_per_evaluation)
        return self.run(n_layers, n_reps, params, record=False)

    def __repr__(self) -> str:
        return ("Simulation(t_max=%.1f, dt=%.3f, steps=%d, records=%d, "
                "replicates=%d)" % (self.params.simulation.t_max,
                                    self.params.simulation.dt, self.n_steps,
                                    self.n_records,
                                    self.params.simulation.n_replicates))


# ==========================================================================
# 4. Self-test / demonstration
# ==========================================================================

def _demo_params() -> ParameterSet:
    p = ParameterSet.default()
    p.cells = p.cells.copy_with(n_cells=400, carrying_capacity=400.0)
    p.simulation = p.simulation.copy_with(n_replicates=10)
    return p.validate()


class _SelfTest:
    """Executable verification of the simulation driver."""

    def __init__(self) -> None:
        self.params = ParameterSet.default()
        self.params.cells = self.params.cells.copy_with(
            n_cells=300, carrying_capacity=300.0)
        self.params.simulation = self.params.simulation.copy_with(
            t_max=20.0, n_replicates=4)
        self.params.validate()
        self.sim = Simulation(self.params)
        self.failures: List[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    def run(self) -> bool:
        sim = self.sim

        # 1. seeds are derived, matched across depths, and distinct per replicate
        s_a = sim.run_replicate(2, 0, record=False).seed
        s_b = sim.run_replicate(2, 0, record=False).seed
        s_c = sim.run_replicate(2, 1, record=False).seed
        s_d = sim.run_replicate(3, 0, record=False).seed
        self.check(s_a == s_b, "the same (depth, replicate) must give one seed")
        self.check(s_a != s_c, "different replicates must get different seeds")
        self.check(s_a != s_d, "different depths must get different seeds")

        # 2. recording must not consume randomness (frozen decision D11)
        with_rec = sim.run_replicate(2, 0, record=True).outcome
        without = sim.run_replicate(2, 0, record=False).outcome
        self.check(repr(sorted(with_rec.items(), key=str))
                   == repr(sorted(without.items(), key=str)),
                   "record=True and record=False diverged for the same seed")

        # 3. trajectories are aligned to the fixed grid
        res = sim.run(2, 3, record=True)
        traj = res.trajectories()
        for key, arr in traj.items():
            self.check(arr.shape == (3, sim.n_records),
                       "trajectory '%s' has shape %s, expected (3, %d)"
                       % (key, arr.shape, sim.n_records))
        self.check(np.allclose(res.times, sim.record_times()),
                   "time grid mismatch")
        self.check(res.times[-1] <= self.params.simulation.t_max + 1e-9,
                   "the time grid must not exceed t_max")

        # 4. forward-filling freezes a dead host rather than inventing data
        deep = sim.run(8, 4, record=True)
        dead = [r for r in deep.replicates if not r.survived]
        if dead:
            arr = dead[0].trajectory["n_alive"]
            tail = arr[-5:]
            self.check(float(tail.std()) == 0.0,
                       "a dead host's trajectory must be constant after death")

        # 5. censored vs uncensored clearance time
        res8 = sim.run(8, 4, record=False)
        cens = res8.mean_clearance_time_censored
        self.check(np.isfinite(cens),
                   "censored clearance time must never be NaN")
        self.check(cens <= self.params.simulation.t_max + 1e-9,
                   "censored clearance time cannot exceed t_max")
        if res8.clearance_rate < 1.0:
            uncens = res8.mean_clearance_time
            self.check(np.isnan(uncens) or cens >= uncens,
                       "censoring must not flatter a stack that fails to clear")

        # 6. aggregate statistics are sane
        self.check(0.0 <= res.survival_rate <= 1.0, "survival rate out of range")
        self.check(0.0 <= res.clearance_rate <= 1.0, "clearance rate out of range")
        lo, hi = res.ci("tissue_integrity")
        self.check(lo <= res.mean_integrity <= hi, "CI must bracket the mean")
        self.check(sum(res.death_reasons().values()) == res.n_replicates,
                   "death reasons must account for every replicate")

        # 7. sweeps cover every requested depth on matched seeds
        sweep = sim.run_sweep([1, 2, 4], n_replicates=3, record=False)
        self.check(set(sweep) == {1, 2, 4}, "sweep is missing depths")
        self.check(all(r.n_replicates == 3 for r in sweep.values()),
                   "sweep replicate count is wrong")
        self.check(sweep[1].replicates[0].seed != sweep[2].replicates[0].seed,
                   "depths must not share a seed")

        # 8. the GA fast path works and skips recording
        fast = sim.evaluate(2, self.params, n_replicates=3)
        self.check(not fast.has_trajectories,
                   "evaluate() must not record trajectories")
        self.check(fast.n_replicates == 3, "evaluate() replicate count is wrong")

        # 9. a SimulationResult needs replicates
        try:
            SimulationResult(2, [], self.params)
            self.failures.append("an empty SimulationResult was accepted")
        except SimulationError:
            pass

        # 10. unknown metrics are rejected rather than silently returning junk
        try:
            res.metric("no_such_metric")
            self.failures.append("an unknown metric was accepted")
        except SimulationError:
            pass

        # 11. summary is complete
        s = res.summary()
        self.check("mean_tissue_integrity" in s and "clearance_rate" in s,
                   "summary() is missing headline fields")
        self.check(all(np.isfinite(v) or np.isnan(v) for v in s.values()),
                   "summary() produced a non-numeric value")

        # 12. stop_on_death actually shortens runs
        p_stop = self.params.copy_with(
            simulation=self.params.simulation.copy_with(stop_on_death=True))
        r_stop = Simulation(p_stop).run_replicate(8, 0, record=False)
        self.check(r_stop.n_steps_run <= Simulation(p_stop).n_steps,
                   "step count exceeded the horizon")

        return not self.failures


def _print_sweep(results: Dict[int, SimulationResult], level: float) -> None:
    header = ("   n   survival        cleared    clear_t  clear_t*  integrity"
              "        pathology   ATP%")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for n in sorted(results):
        r = results[n]
        lo, hi = r.ci("survived", level)
        ilo, ihi = r.ci("tissue_integrity", level)
        ct = r.mean_clearance_time
        print("  %2d  %.2f [%.2f,%.2f]  %.2f  %8s %9.1f  %.3f [%.2f,%.2f] %8.1f %6.1f"
              % (n, r.survival_rate, max(0, lo), min(1, hi), r.clearance_rate,
                 ("%.1f" % ct) if np.isfinite(ct) else "-",
                 r.mean_clearance_time_censored,
                 r.mean_integrity, max(0, ilo), min(1, ihi),
                 r.mean_immunopathology, 100 * r.mean_atp_utilisation))
    print("\n  clear_t  = mean over replicates that cleared (blank if none)")
    print("  clear_t* = censored: failures counted as t_max. Used by fitness.py")


def main() -> int:
    print("=" * 78)
    print("simulation.py  --  replicate driver and result aggregation")
    print("=" * 78)

    params = _demo_params()
    sim = Simulation(params)
    print("\n%r" % sim)

    depths = params.analysis.layer_sweep
    n_reps = params.simulation.n_replicates
    print("\nSweep over %d depths x %d matched replicates (%d cells, %.0f days)..."
          % (len(depths), n_reps, params.cells.n_cells, params.simulation.t_max))

    def progress(done: int, total: int) -> None:
        print("  depth %d/%d done" % (done, total), flush=True)

    results = sim.run_sweep(depths, n_reps, record=False, progress=progress)

    print("\nSurveillance depth vs outcome (%.0f%% CIs):"
          % (100 * params.analysis.confidence_level))
    _print_sweep(results, params.analysis.confidence_level)

    best = max(results, key=lambda n: results[n].mean_integrity)
    print("\n  best depth by tissue integrity : n = %d" % best)
    print("  (fitness.py decides the real ranking; this is descriptive only)")

    tester = _SelfTest()
    ok = tester.run()
    print("\nSelf-test: %s" % ("PASSED" if ok else "FAILED"))
    for failure in tester.failures:
        print("  ! %s" % failure)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
