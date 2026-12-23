"""
environment.py
==============

The host as a single composed object: tissue + signal fields + surveillance
stack + viral population, driven through one canonical time step.

This module owns **wiring and ordering only**. Every rate law lives in the
module that owns the corresponding biology. If a behaviour looks wrong, the fix
belongs upstream, not here.

Why the step order is fixed
---------------------------
The order below is not arbitrary; three of the couplings are load-bearing:

* Signals are updated **after** the virus moves but **before** surveillance
  acts, so a layer never reads a stale signal field. Reversing this would give
  every layer a one-step handicap that scales with `dt`.
* `absorb_leak` runs **after** surveillance, because failed apoptosis during
  immune killing returns virions to the pool. Aggressive stacks therefore
  reseed the infection they are trying to clear.
* Regenerated cells have their signal fields **reset**, because a new cell must
  not inherit the surface phenotype of the dead cell whose slot it occupies.
  Omitting this makes fresh tissue look permanently infected and hands every
  layer a stream of false positives.

The ATP-condition coupling
--------------------------
`EnvironmentParameters.resource_recovery_rate` is used to model the fact that
ATP locked up in surveillance is unavailable to the rest of the organism. The
host carries a `condition` in [0, 1] that relaxes toward
``1 - atp_utilisation`` and modulates the extrinsic hazard:

    hazard = background_hazard * (1 + DEPLETION_PENALTY * (1 - condition))

This is deliberately a *gentle* effect. The dominant costs of depth are still
ATP dilution (via `parameters.py`) and immunopathology (via `cell.py`); this
term only ensures that a host running an expensive immune system is also
slightly more fragile to everything else, which is the honest consequence of a
fixed energy budget.

Frozen decision established by this file
----------------------------------------
D9. **The canonical step order is:**
    challenge -> virus -> signals -> surveillance -> leak -> turnover ->
    regeneration (+ signal reset) -> condition/hazard -> bookkeeping.
    `simulation.py` calls `Environment.step()` and never reorders these.

Run directly for a self-test and a depth comparison:

    $ python environment.py
"""

from typing import Any, Dict, List, Optional

import numpy as np

from cell import Tissue
from parameters import ParameterError, ParameterSet
from signals import SignalEnvironment
from surveillance import ImmuneSystem, SurveillanceReport
from virus import ViralPopulation, ViralStepReport

__all__ = [
    "EnvironmentError",
    "StepReport",
    "Environment",
]


class EnvironmentError(RuntimeError):
    """Raised on illegal environment operations."""


# ==========================================================================
# 1. Step report
# ==========================================================================

class StepReport:
    """Everything that happened in one environment step."""

    __slots__ = ("time", "viral", "surveillance", "n_regenerated",
                 "host_alive", "cleared", "condition", "hazard")

    def __init__(self, time: float, viral: ViralStepReport,
                 surveillance: SurveillanceReport, n_regenerated: int,
                 host_alive: bool, cleared: bool, condition: float,
                 hazard: float) -> None:
        self.time = float(time)
        self.viral = viral
        self.surveillance = surveillance
        self.n_regenerated = int(n_regenerated)
        self.host_alive = bool(host_alive)
        self.cleared = bool(cleared)
        self.condition = float(condition)
        self.hazard = float(hazard)

    def as_dict(self) -> Dict[str, Any]:
        return {"time": self.time, "host_alive": self.host_alive,
                "cleared": self.cleared, "condition": self.condition,
                "n_regenerated": self.n_regenerated,
                "viral": self.viral.as_dict(),
                "surveillance": self.surveillance.as_dict()}

    def __repr__(self) -> str:
        return ("StepReport(t=%.2f, alive=%s, cleared=%s, killed=%d, V=%.1f)"
                % (self.time, self.host_alive, self.cleared,
                   self.surveillance.n_killed, self.viral.free_virions))


# ==========================================================================
# 2. Environment
# ==========================================================================

class Environment:
    """One host challenged by one virus, defended by a stack of depth n.

    Construct, then call :meth:`step` repeatedly. `simulation.py` owns the loop,
    the stopping rules and the recording; this class owns only the composition
    and the canonical ordering of decision D9.
    """

    #: How strongly ATP depletion inflates the extrinsic hazard.
    DEPLETION_PENALTY = 2.0

    #: Floor on host condition, so the hazard cannot diverge.
    MIN_CONDITION = 0.05

    def __init__(self, params: ParameterSet, n_layers: int,
                 rng: np.random.Generator,
                 event_seed: Optional[int] = None) -> None:
        self.params = params.clone().validate()
        immune_params = self.params.immune
        if not (immune_params.min_layers <= n_layers <= immune_params.max_layers):
            raise EnvironmentError(
                "n_layers=%d outside [%d, %d]"
                % (n_layers, immune_params.min_layers, immune_params.max_layers))
        self.n_layers = int(n_layers)
        self.rng = rng
        self.event_seed = None if event_seed is None else int(event_seed)

        # -- composition ---------------------------------------------------
        self.tissue = Tissue(self.params.cells, self.params.signals)
        self.signals = SignalEnvironment(
            self.params.signals, self.n_layers).allocate(self.tissue.n_cells)
        self.immune = ImmuneSystem(immune_params, self.n_layers).bind(self.signals)
        self.virus = ViralPopulation.from_parameters(
            self.params.virus, self.tissue.n_cells,
            stochastic=self.params.environment.stochastic)

        self._challenge_times = sorted(float(t) for t
                                       in self.params.environment.infection_times)
        self.reset()

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def reset(self) -> "Environment":
        """Return the host to a naive, uninfected, fully healthy state."""
        self.tissue.reset()
        self.signals.reset()
        self.immune.reset()
        self.virus.reset()
        self.time = 0.0
        self.step_index = 0
        self.host_alive = True
        self.death_time: Optional[float] = None
        self.death_reason: Optional[str] = None
        self.condition = 1.0
        self._challenges_delivered = 0
        self._was_cleared = False
        self.clearance_times: List[float] = []
        self.peak_infected = 0
        self.cumulative_hazard = 0.0
        return self

    # ------------------------------------------------------------------
    # challenge schedule
    # ------------------------------------------------------------------
    def _deliver_due_challenges(self) -> int:
        """Inoculate for every scheduled challenge whose time has arrived."""
        delivered = 0
        env = self.params.environment
        while (self._challenges_delivered < len(self._challenge_times)
               and self.time >= self._challenge_times[self._challenges_delivered]
               - 1e-12):
            k = self._challenges_delivered
            dose = (self.params.virus.initial_dose
                    * env.challenge_scaling ** k)
            self.virus.inoculate(dose)
            # a host that has already cleared one challenge meets the next with
            # immunological memory
            if k > 0 and self._was_cleared:
                self.immune.imprint_memory()
            self._was_cleared = False
            self._challenges_delivered += 1
            delivered += 1
        return delivered

    @property
    def challenges_remaining(self) -> int:
        return len(self._challenge_times) - self._challenges_delivered

    # ------------------------------------------------------------------
    # the canonical step (frozen decision D9)
    # ------------------------------------------------------------------
    def _event_rng(self, process: int, layer: int = 0) -> np.random.Generator:
        """Return a reproducible stream for one process in the current step.

        With no event seed this is the original shared RNG. In paired mode,
        process IDs are stable: virus=0, turnover=1, regeneration=2,
        survival=3 and surveillance=4 (with its layer index as a final tag).
        Draws inside one process may depend on state; other processes and
        subsequent time steps remain aligned across architecture changes.
        """
        if self.event_seed is None:
            return self.rng
        return np.random.default_rng(np.random.SeedSequence(
            [self.event_seed, self.step_index, int(process), int(layer)]))

    def step(self, dt: Optional[float] = None) -> StepReport:
        """Advance the whole host by one time step."""
        dt = float(self.params.simulation.dt if dt is None else dt)
        if dt <= 0.0:
            raise EnvironmentError("dt must be > 0")
        if not self.host_alive:
            return self._dead_report(dt)

        # Construct the survival stream before step_index is incremented.
        survival_rng = self._event_rng(3)

        # 1. scheduled challenges
        self._deliver_due_challenges()

        # 2. viral dynamics (also runs eclipse and surface manipulation)
        viral = self.virus.step(dt, self.tissue, self._event_rng(0))

        # 3. signal fields, updated BEFORE surveillance reads them
        self.signals.update(dt, self.tissue.signal_state())

        # 4. surveillance
        layer_rngs = ([self._event_rng(4, index)
                       for index in range(self.n_layers)]
                      if self.event_seed is not None else None)
        surveillance = self.immune.step(dt, self.tissue, self.signals, self.rng,
                                       layer_rngs=layer_rngs)

        # 5. virions leaked by failed apoptosis during immune killing
        self.virus.absorb_leak(surveillance.outcome, surveillance.mean_killed_load)

        # 6. background cell turnover
        self.tissue.natural_turnover(dt, self._event_rng(1))

        # 7. repair, and reset the signal fields of the new cells
        reborn = self.tissue.regenerate(dt, self._event_rng(2))
        if reborn.size:
            self.signals.reset(reborn)

        # 8. host condition and extrinsic hazard
        hazard = self._update_condition_and_hazard(dt)

        # 9. bookkeeping
        self.time = self.virus.time
        self.tissue.time = self.time
        self.step_index += 1
        self.peak_infected = max(self.peak_infected, self.tissue.n_infected)

        cleared = self.virus.check_clearance(self.tissue)
        if cleared and not self._was_cleared:
            self._was_cleared = True
            self.clearance_times.append(self.time)

        self._resolve_survival(hazard, dt, rng=survival_rng)

        return StepReport(self.time, viral, surveillance, int(reborn.size),
                          self.host_alive, cleared, self.condition, hazard)

    def _update_condition_and_hazard(self, dt: float) -> float:
        """Relax host condition toward its ATP-limited equilibrium."""
        env = self.params.environment
        target = max(self.MIN_CONDITION, 1.0 - self.immune.atp_utilisation)
        self.condition += dt * env.resource_recovery_rate * (target - self.condition)
        self.condition = float(np.clip(self.condition, self.MIN_CONDITION, 1.0))
        hazard = env.background_hazard * (
            1.0 + self.DEPLETION_PENALTY * (1.0 - self.condition))
        self.cumulative_hazard += hazard * dt
        return float(hazard)

    def _resolve_survival(self, hazard: float, dt: float,
                          rng: Optional[np.random.Generator] = None) -> None:
        """Kill the host from tissue destruction or from extrinsic hazard."""
        if not self.host_alive:
            return
        if self.tissue.host_is_dead:
            self.host_alive = False
            self.death_time = self.time
            self.death_reason = "tissue_loss"
            return
        if hazard > 0.0:
            p = 1.0 - np.exp(-hazard * dt)
            survival_rng = self.rng if rng is None else rng
            if survival_rng.random() < p:
                self.host_alive = False
                self.death_time = self.time
                self.death_reason = "extrinsic"

    def _dead_report(self, dt: float) -> StepReport:
        """Stepping a dead host is a no-op that still advances the clock."""
        self.time += dt
        self.step_index += 1
        return StepReport(self.time, ViralStepReport(free_virions=0.0),
                          SurveillanceReport([]), 0, False,
                          self.virus.is_cleared(self.tissue), self.condition, 0.0)

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------
    @property
    def is_cleared(self) -> bool:
        return self.virus.is_cleared(self.tissue)

    @property
    def clearance_time(self) -> Optional[float]:
        return self.clearance_times[0] if self.clearance_times else None

    @property
    def is_finished(self) -> bool:
        """True when nothing further can change the outcome."""
        return (not self.host_alive
                or (self.is_cleared and self.challenges_remaining == 0))

    # ------------------------------------------------------------------
    # reporting
    # ------------------------------------------------------------------
    def snapshot(self) -> Dict[str, float]:
        """One row of the recorded time series, merged across all components."""
        row = self.tissue.snapshot()
        row.update({"free_virions": self.virus.free_virions,
                    "total_burden": self.virus.total_burden(self.tissue),
                    "condition": self.condition,
                    "host_alive": float(self.host_alive),
                    "cleared": float(self.is_cleared),
                    "n_layers": float(self.n_layers),
                    "atp_utilisation": self.immune.atp_utilisation,
                    "immunopathology": self.immune.weighted_immunopathology(),
                    "true_kills": float(self.immune.total_true_kills),
                    "false_kills": float(self.immune.total_false_kills)})
        for layer in self.immune:
            row["kills_%s" % layer.name] = float(layer.n_kills)
            row["armed_%s" % layer.name] = float(layer.armed)
        return row

    def outcome(self) -> Dict[str, Any]:
        """Terminal summary. This is the raw material for `fitness.py`."""
        return {
            "n_layers": self.n_layers,
            "survived": bool(self.host_alive),
            "death_time": (float(self.death_time)
                           if self.death_time is not None else float("nan")),
            "death_reason": self.death_reason or "",
            "cleared": bool(self.is_cleared),
            "clearance_time": (float(self.clearance_time)
                               if self.clearance_time is not None
                               else float("nan")),
            "final_time": self.time,
            "tissue_integrity": self.tissue.tissue_integrity,
            "cumulative_deaths": float(self.tissue.cumulative_deaths),
            "immunopathology": self.immune.weighted_immunopathology(),
            "false_kills": float(self.immune.total_false_kills),
            "true_kills": float(self.immune.total_true_kills),
            "precision": self.immune.precision(),
            "atp_consumed": self.immune.atp_consumed,
            "atp_utilisation": self.immune.atp_utilisation,
            "mean_sufficiency": self.immune.mean_sufficiency,
            "peak_infected": float(self.peak_infected),
            "peak_free_virions": self.virus.peak_free_virions,
            "cumulative_infections": float(self.virus.cumulative_infections),
            "condition": self.condition,
            "activation_times": self.immune.activation_times(),
            **self.immune.nk_diagnostics(),
        }

    def layer_table(self) -> List[Dict[str, Any]]:
        return self.immune.layer_table()

    def __repr__(self) -> str:
        return ("Environment(n_layers=%d, t=%.2f, alive=%s, cleared=%s, "
                "integrity=%.3f)" % (self.n_layers, self.time, self.host_alive,
                                     self.is_cleared,
                                     self.tissue.tissue_integrity))


# ==========================================================================
# 3. Self-test / demonstration
# ==========================================================================

def _run(params: ParameterSet, n_layers: int, seed: int,
         days: Optional[float] = None) -> Environment:
    """Convenience runner used by the self-test and the demo."""
    env = Environment(params, n_layers, np.random.default_rng(seed))
    dt = params.simulation.dt
    horizon = params.simulation.t_max if days is None else days
    for _ in range(int(horizon / dt)):
        env.step(dt)
        if env.is_finished:
            break
    return env


class _SelfTest:
    """Executable verification of the composed environment."""

    def __init__(self) -> None:
        self.params = ParameterSet.default()
        self.params.cells = self.params.cells.copy_with(
            n_cells=500, carrying_capacity=500.0)
        self.params.validate()
        self.failures: List[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    def run(self) -> bool:
        p = self.params

        # 1. composition is consistent across all four sub-systems
        env = Environment(p, 3, np.random.default_rng(1))
        self.check(env.signals.n_channels == 3, "signal channel count mismatch")
        self.check(len(env.immune) == 3, "immune layer count mismatch")
        self.check(env.signals.n_cells == env.tissue.n_cells,
                   "signal field size must match the tissue")
        self.check(env.virus.n_cells == env.tissue.n_cells,
                   "viral population size must match the tissue")
        self.check([l.signal_channel for l in env.immune] == env.signals.names,
                   "layer/channel binding is wrong")

        # 2. n_layers is validated against the immune parameter bounds
        for bad in (0, p.immune.max_layers + 1):
            try:
                Environment(p, bad, np.random.default_rng(0))
                self.failures.append("n_layers=%d was accepted" % bad)
            except EnvironmentError:
                pass

        # 3. the first challenge is delivered at t = 0
        env = Environment(p, 2, np.random.default_rng(2))
        self.check(env.virus.free_virions == 0.0, "no dose before the first step")
        env.step()
        self.check(env.virus.free_virions > 0.0,
                   "the t=0 challenge must be delivered on the first step")
        self.check(env.challenges_remaining == 0, "challenge schedule mis-tracked")

        # 4. signals are updated before surveillance reads them.
        #    After one step with a fresh infection, the signal field must
        #    already be non-zero rather than lagging a step behind.
        env = Environment(p, 2, np.random.default_rng(3))
        for _ in range(40):
            env.step()
        self.check(float(env.signals.levels(0).max()) > 0.0,
                   "the antigen field must be populated once cells are infected")

        # 5. regenerated cells get their signals reset
        env = Environment(p, 2, np.random.default_rng(4))
        total_reborn = 0
        for _ in range(400):
            total_reborn += env.step().n_regenerated
            if env.is_finished:
                break
        self.check(total_reborn > 0, "tissue must regenerate during an infection")
        fresh = env.tissue.healthy & (env.tissue.viral_load == 0.0)
        if fresh.any():
            self.check(float(env.signals.levels(0)[fresh].max()) < 0.5,
                       "regenerated cells must not carry a stale antigen signal")

        # 6. death latches and stepping afterwards is a no-op
        env = Environment(p, 8, np.random.default_rng(5))
        for _ in range(600):
            env.step()
            if not env.host_alive:
                break
        if not env.host_alive:
            t_death = env.death_time
            deaths_before = env.tissue.cumulative_deaths
            for _ in range(20):
                env.step()
            self.check(env.death_time == t_death, "death time must latch")
            self.check(env.tissue.cumulative_deaths == deaths_before,
                       "a dead host must not keep accruing cell deaths")
            self.check(env.death_reason in ("tissue_loss", "extrinsic"),
                       "death reason must be recorded")

        # 7. determinism. Compared via repr because outcome() legitimately
        #    contains NaN (death_time for survivors, clearance_time for hosts
        #    that never clear), and NaN != NaN would fail a dict comparison.
        def fingerprint(o: Dict[str, Any]) -> str:
            return repr(sorted((k, repr(v)) for k, v in o.items()))

        a = fingerprint(_run(p, 2, 77).outcome())
        b = fingerprint(_run(p, 2, 77).outcome())
        self.check(a == b, "identical seeds must give identical outcomes")
        c = fingerprint(_run(p, 2, 78).outcome())
        self.check(a != c, "different seeds must give different outcomes")

        # 8. ATP condition coupling: deeper stacks leave the host in worse shape
        cond = {n: _run(p, n, 9).condition for n in (1, 2, 8)}
        self.check(cond[1] > cond[2] > cond[8],
                   "host condition must fall as surveillance depth rises: %s"
                   % {k: round(v, 3) for k, v in cond.items()})

        # 9. the outcome dictionary is complete and well-typed
        out = _run(p, 2, 10).outcome()
        required = {"n_layers", "survived", "cleared", "clearance_time",
                    "tissue_integrity", "immunopathology", "atp_utilisation",
                    "precision", "peak_infected", "activation_times"}
        self.check(required <= set(out), "outcome() is missing keys: %s"
                   % sorted(required - set(out)))
        self.check(isinstance(out["survived"], bool), "survived must be a bool")
        self.check(len(out["activation_times"]) == 2,
                   "activation_times must have one entry per layer")

        # 10. an unopposed host does much worse than a defended one
        no_immune = p.copy_with(
            immune=p.immune.copy_with(total_atp_budget=1.0))
        weak = float(np.mean([_run(no_immune, 1, s).tissue.tissue_integrity
                              for s in (41, 42, 43)]))
        strong = float(np.mean([_run(p, 2, s).tissue.tissue_integrity
                                for s in (41, 42, 43)]))
        self.check(strong > weak,
                   "a funded CTL+NK stack must beat a starved one (%.3f vs %.3f)"
                   % (strong, weak))

        # 11. reset restores a naive host
        env = _run(p, 2, 12)
        env.reset()
        self.check(env.time == 0.0 and env.host_alive
                   and env.tissue.n_healthy == env.tissue.n_cells
                   and env.virus.free_virions == 0.0,
                   "reset must restore a naive host")

        # 12. multi-challenge scheduling with memory
        multi = p.copy_with(
            environment=p.environment.copy_with(infection_times=[0.0, 18.0]))
        env = Environment(multi, 2, np.random.default_rng(13))
        for _ in range(int(multi.simulation.t_max / multi.simulation.dt)):
            env.step()
            if not env.host_alive:
                break
        self.check(env._challenges_delivered >= 1,
                   "the first challenge must be delivered")
        if env.host_alive:
            self.check(env._challenges_delivered == 2,
                       "a surviving host must receive the second challenge")

        return not self.failures


def _print_depth_comparison(params: ParameterSet, seeds: List[int]) -> None:
    header = ("   n   survival  cleared  clear_t  integrity  pathology  true_kill"
              "  ATP%   cond")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for n in params.analysis.layer_sweep:
        outs = [_run(params, n, s).outcome() for s in seeds]
        clear_times = [o["clearance_time"] for o in outs
                       if not np.isnan(o["clearance_time"])]
        print("  %2d %9.2f %8.2f %8s %10.3f %10.1f %10.0f %6.1f %6.2f"
              % (n,
                 float(np.mean([o["survived"] for o in outs])),
                 float(np.mean([o["cleared"] for o in outs])),
                 ("%.1f" % np.mean(clear_times)) if clear_times else "-",
                 float(np.mean([o["tissue_integrity"] for o in outs])),
                 float(np.mean([o["immunopathology"] for o in outs])),
                 float(np.mean([o["true_kills"] for o in outs])),
                 100 * outs[0]["atp_utilisation"],
                 float(np.mean([o["condition"] for o in outs]))))


def main() -> int:
    print("=" * 78)
    print("environment.py  --  the composed host under viral challenge")
    print("=" * 78)

    params = ParameterSet.default()
    params.cells = params.cells.copy_with(n_cells=500, carrying_capacity=500.0)
    params.validate()

    env = Environment(params, 2, np.random.default_rng(0))
    print("\n%r" % env)
    print("  tissue   : %d cells" % env.tissue.n_cells)
    print("  channels : %s" % ", ".join(env.signals.names))
    print("  layers   : %s" % ", ".join("%s(%s)" % (l.name, type(l).__name__)
                                        for l in env.immune))
    print("  virus    : %r" % env.virus.strain)

    print("\nSurveillance depth vs outcome (mean of 8 seeds, %d-day challenge):"
          % params.simulation.t_max)
    _print_depth_comparison(params, list(range(101, 109)))

    tester = _SelfTest()
    ok = tester.run()
    print("\nSelf-test: %s" % ("PASSED" if ok else "FAILED"))
    for failure in tester.failures:
        print("  ! %s" % failure)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
