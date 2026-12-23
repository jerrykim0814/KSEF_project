"""
virus.py
========

Within-host viral dynamics: free virion pool, infection of susceptible cells,
intracellular replication, lysis with burst release, and clearance.

Scope boundary
--------------
`virus.py` decides WHO gets infected and HOW FAST intracellular load grows. It
never decides who gets killed by the immune system, and it never reads ATP or
surveillance state. It talks to the host exclusively through the `Tissue`
interface established in `cell.py`:

    tissue.infect(indices)              new infections
    tissue.set_viral_load(idx, values)  intracellular replication
    tissue.advance_infection(dt, ecl)   eclipse -> productive
    tissue.update_surface(dt, ...)      MHC-I downregulation, stress induction
    tissue.cytopathic_death(idx, rng)   lysis and virus-induced death

The immune-evasion rates are *owned* by `VirusParameters` but *applied* by
`Tissue.update_surface`. `ViralPopulation.step` passes them through, so the
virus stays the authority on its own evasion strategy while the host stays the
authority on its own phenotype.

Normalisation contract (settled when `parameters.py` was frozen)
----------------------------------------------------------------
`VirusParameters.infectivity` is **per virion per unit fraction of susceptible
cells**, so the mass-action term is

    infection hazard per susceptible cell = infectivity * V * (S / N)

and the realised basic reproduction number is tissue-size independent:

    R0 = burst_size * infectivity / (infectivity + virion_decay)

With the default parameters that is 50 * 0.35 / 1.35 ~= 13.0. The
`VirusParameters.basic_reproduction_number()` helper in `parameters.py` is an
unnormalised diagnostic and is *not* used here; :meth:`ViralStrain.r0` is the
authoritative value.

Frozen decisions established by this file
-----------------------------------------
D5. **The free virion pool is a scalar compartment, not a particle list.**
    `Virion` is an inspection-level descriptor (the same pattern as `Cell` in
    `cell.py`): the bulk pool is a float, and `Virion` objects are materialised
    on demand for debugging and discrete inoculum reporting.

D6. **Step order within one time step is fixed and never varies.**
    replicate -> lyse -> cytopathic death -> infect -> decay -> clearance test.
    Infection happens *after* release so that a burst can seed the same step,
    and decay happens last so newly released virions are not decayed before
    they have had a chance to adsorb.

Run directly for a self-test and an unopposed outbreak:

    $ python virus.py
"""

from typing import Any, Dict, List, Optional

import numpy as np

from cell import CellError, DeathCause, KillOutcome, Tissue
from parameters import (
    CellParameters,
    ParameterError,
    SignalParameters,
    VirusParameters,
)

__all__ = [
    "VirusError",
    "Virion",
    "ViralStrain",
    "ViralStepReport",
    "ViralPopulation",
]


class VirusError(RuntimeError):
    """Raised on illegal viral operations."""


# ==========================================================================
# 1. Virion — inspection-level descriptor (frozen decision D5)
# ==========================================================================

class Virion:
    """A single infectious particle.

    The simulation tracks the free pool as a scalar for speed, exactly as
    `Tissue` tracks cells as arrays. `Virion` exists so that inocula, discrete
    challenge doses and debugging output remain object-oriented and
    inspectable. Materialise them with `ViralPopulation.sample_virions(n)`.
    """

    __slots__ = ("strain_id", "birth_time", "generation")

    def __init__(self, strain_id: str, birth_time: float = 0.0,
                 generation: int = 0) -> None:
        self.strain_id = str(strain_id)
        self.birth_time = float(birth_time)
        self.generation = int(generation)

    def age(self, now: float) -> float:
        return max(0.0, float(now) - self.birth_time)

    def survival_probability(self, now: float, decay_rate: float) -> float:
        """P(still infectious at `now`) under first-order decay."""
        return float(np.exp(-decay_rate * self.age(now)))

    def __repr__(self) -> str:
        return ("Virion(strain=%s, born=%.2f, gen=%d)"
                % (self.strain_id, self.birth_time, self.generation))

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, Virion)
                and (other.strain_id, other.birth_time, other.generation)
                == (self.strain_id, self.birth_time, self.generation))

    def __hash__(self) -> int:
        return hash((self.strain_id, self.birth_time, self.generation))


# ==========================================================================
# 2. ViralStrain — rate laws and the evasion phenotype
# ==========================================================================

class ViralStrain:
    """A viral genotype: the rate laws derived from `VirusParameters`.

    Stateless with respect to the host. All host-facing quantities are pure
    functions of the parameters and of arrays passed in, which makes the strain
    safe to share across replicates and cheap to mutate.
    """

    #: Normalised intracellular load seeded at the moment of infection. Load is
    #: expressed as a fraction of `lysis_load`, so a newly infected cell starts
    #: just above zero and grows exponentially toward lysis at 1.0.
    SEED_LOAD = 0.02

    #: Normalised load at which a productively infected cell bursts.
    LYSIS_THRESHOLD = 1.0 - 1e-9

    #: Fraction of a full burst released by a cell whose apoptosis failed
    #: during immune killing, when the pre-kill load is not supplied.
    LEAK_BURST_FRACTION = 0.50

    def __init__(self, params: VirusParameters, strain_id: str = "wt",
                 generation: int = 0) -> None:
        self.params = params.clone().validate()
        self.strain_id = str(strain_id)
        self.generation = int(generation)

    # ---- derived epidemiology -------------------------------------------
    @property
    def r0(self) -> float:
        """Authoritative within-host basic reproduction number (see header)."""
        p = self.params
        return float(p.burst_size * p.infectivity / (p.infectivity + p.virion_decay))

    @property
    def time_to_lysis(self) -> float:
        """Days from infection to burst, absent immune intervention.

        Lysis needs BOTH a productive cell (eclipse over) and a full load, and
        intracellular growth runs concurrently with the eclipse rather than
        after it - so the two clocks race and the slower one wins.
        """
        p = self.params
        growth = np.log(self.LYSIS_THRESHOLD / self.SEED_LOAD) / p.replication_rate
        return float(max(p.eclipse_period, growth))

    @property
    def evasion_half_time(self) -> float:
        """Days for a fully loaded cell to lose half its removable MHC-I."""
        rate = self.params.mhc_downregulation_rate
        return float(np.log(2.0) / rate) if rate > 0 else float("inf")

    # ---- per-step rate laws ---------------------------------------------
    def infection_probability(self, free_virions: float, n_cells: int,
                              dt: float) -> float:
        """Per-susceptible-cell hazard, converted to a probability over `dt`."""
        if n_cells <= 0:
            return 0.0
        hazard = self.params.infectivity * max(0.0, free_virions) / float(n_cells)
        return float(1.0 - np.exp(-hazard * dt))

    def replicate(self, load: np.ndarray, dt: float) -> np.ndarray:
        """Exponential intracellular growth of normalised load, capped at 1."""
        grown = load * np.exp(self.params.replication_rate * dt)
        return np.clip(grown, 0.0, 1.0)

    def cytopathic_probability(self, dt: float) -> float:
        """P(an infected cell dies of virus-induced damage before bursting)."""
        return float(1.0 - np.exp(-self.params.cytopathic_death_rate * dt))

    def decay_factor(self, dt: float) -> float:
        """Surviving fraction of the free virion pool over `dt`."""
        return float(np.exp(-self.params.virion_decay * dt))

    def burst_yield(self, load: np.ndarray) -> np.ndarray:
        """Virions released by dying cells, proportional to their load."""
        return self.params.burst_size * np.clip(load, 0.0, 1.0)

    # ---- evolution of the pathogen ---------------------------------------
    def mutate(self, rng: np.random.Generator) -> "ViralStrain":
        """Return a jittered daughter strain.

        Inactive by default (`VirusParameters.mutation_rate == 0`). Provided so
        that host-pathogen coevolution can be layered on without touching the
        architecture: `evolution.py` may call this if the extension is enabled.
        """
        rate = self.params.mutation_rate
        if rate <= 0.0:
            return self
        def jitter(value: float) -> float:
            return float(max(1e-9, value * (1.0 + rng.normal(0.0, rate))))
        mutated = self.params.copy_with(
            infectivity=min(1.0, jitter(self.params.infectivity)),
            replication_rate=jitter(self.params.replication_rate),
            mhc_downregulation_rate=jitter(self.params.mhc_downregulation_rate),
            stress_induction_rate=jitter(self.params.stress_induction_rate))
        return ViralStrain(mutated, "%s.%d" % (self.strain_id, self.generation + 1),
                           self.generation + 1)

    def report(self) -> Dict[str, float]:
        return {"strain_id": self.strain_id, "r0": self.r0,
                "time_to_lysis": self.time_to_lysis,
                "evasion_half_time": self.evasion_half_time,
                "burst_size": self.params.burst_size,
                "infectivity": self.params.infectivity,
                "virion_decay": self.params.virion_decay}

    def __repr__(self) -> str:
        return ("ViralStrain(%s, R0=%.2f, lysis=%.2f d, evasion_t1/2=%.2f d)"
                % (self.strain_id, self.r0, self.time_to_lysis,
                   self.evasion_half_time))


# ==========================================================================
# 3. Step report
# ==========================================================================

class ViralStepReport:
    """What the virus did in one time step. Consumed by `simulation.py`."""

    __slots__ = ("new_infections", "newly_productive", "lysed", "cytopathic",
                 "released", "adsorbed", "decayed", "free_virions",
                 "intracellular_load", "cleared")

    def __init__(self, new_infections: int = 0, newly_productive: int = 0,
                 lysed: int = 0, cytopathic: int = 0, released: float = 0.0,
                 adsorbed: float = 0.0, decayed: float = 0.0,
                 free_virions: float = 0.0, intracellular_load: float = 0.0,
                 cleared: bool = False) -> None:
        self.new_infections = int(new_infections)
        self.newly_productive = int(newly_productive)
        self.lysed = int(lysed)
        self.cytopathic = int(cytopathic)
        self.released = float(released)
        self.adsorbed = float(adsorbed)
        self.decayed = float(decayed)
        self.free_virions = float(free_virions)
        self.intracellular_load = float(intracellular_load)
        self.cleared = bool(cleared)

    @property
    def deaths(self) -> int:
        return self.lysed + self.cytopathic

    def as_dict(self) -> Dict[str, float]:
        return {name: getattr(self, name) for name in self.__slots__}

    def __repr__(self) -> str:
        return ("ViralStepReport(new=%d, lysed=%d, cyto=%d, V=%.1f, cleared=%s)"
                % (self.new_infections, self.lysed, self.cytopathic,
                   self.free_virions, self.cleared))


# ==========================================================================
# 4. ViralPopulation — the within-host engine
# ==========================================================================

class ViralPopulation:
    """Free virion pool plus the within-host replication cycle.

    One instance per host per replicate. Owns the scalar pool `free_virions`
    and drives the tissue through the fixed step order of decision D6.
    """

    def __init__(self, strain: ViralStrain, n_cells: int,
                 stochastic: bool = True) -> None:
        if n_cells < 1:
            raise VirusError("n_cells must be >= 1")
        self.strain = strain
        self.n_cells = int(n_cells)
        self.stochastic = bool(stochastic)

        self.free_virions = 0.0
        self.time = 0.0
        self.cumulative_released = 0.0
        self.cumulative_infections = 0
        self.peak_free_virions = 0.0
        self.peak_infected_cells = 0
        self.clearance_time: Optional[float] = None
        self._was_ever_present = False
        self._carry: Dict[str, float] = {}

    @classmethod
    def from_parameters(cls, virus_params: VirusParameters, n_cells: int,
                        stochastic: bool = True,
                        strain_id: str = "wt") -> "ViralPopulation":
        """Convenience constructor used by `environment.py`."""
        return cls(ViralStrain(virus_params, strain_id), n_cells, stochastic)

    # ---- shorthand -------------------------------------------------------
    @property
    def params(self) -> VirusParameters:
        return self.strain.params

    # ---- lifecycle -------------------------------------------------------
    def reset(self) -> "ViralPopulation":
        self.free_virions = 0.0
        self.time = 0.0
        self.cumulative_released = 0.0
        self.cumulative_infections = 0
        self.peak_free_virions = 0.0
        self.peak_infected_cells = 0
        self.clearance_time = None
        self._was_ever_present = False
        self._carry = {}
        return self

    def inoculate(self, dose: Optional[float] = None) -> float:
        """Add free virions. Defaults to `VirusParameters.initial_dose`."""
        amount = float(self.params.initial_dose if dose is None else dose)
        if amount < 0.0:
            raise VirusError("dose must be >= 0")
        self.free_virions += amount
        if amount > 0.0:
            self._was_ever_present = True
            self.clearance_time = None
        return self.free_virions

    def add_virions(self, amount: float) -> float:
        self.free_virions = max(0.0, self.free_virions + float(amount))
        return self.free_virions

    def absorb_leak(self, outcome: KillOutcome,
                    mean_load: Optional[float] = None) -> float:
        """Convert failed apoptosis during immune killing into free virions.

        `Tissue.kill` zeroes the load before returning, so `environment.py` may
        pass the pre-kill mean load. Without it, a leaked cell is assumed to
        release `LEAK_BURST_FRACTION` of a full burst.

        This is the mechanism by which *aggressive* surveillance backfires:
        stacks that kill more cells also leak more virions, so raw kill volume
        is not automatically adaptive.
        """
        if outcome.n_leaked == 0:
            return self.free_virions
        fraction = (self.strain.LEAK_BURST_FRACTION if mean_load is None
                    else float(np.clip(mean_load, 0.0, 1.0)))
        released = outcome.n_leaked * self.params.burst_size * fraction
        self.cumulative_released += released
        return self.add_virions(released)

    # ---- sampling (frozen decision D5) -----------------------------------
    def sample_virions(self, n: int = 1) -> List[Virion]:
        """Materialise `n` `Virion` descriptors from the pool, for inspection."""
        n = int(min(max(0, n), int(self.free_virions)))
        return [Virion(self.strain.strain_id, self.time, self.strain.generation)
                for _ in range(n)]

    # ---- stochastic helpers ---------------------------------------------
    def _draw(self, n: int, p: float, rng: np.random.Generator,
              key: str = "default") -> int:
        """Binomial draw, or an expectation with fractional carry-over.

        Deterministic mode must not simply round: early in an outbreak the
        expected number of new infections per step is far below 1 (a dose of 10
        virions against 600 cells gives ~0.18), and rounding to zero every step
        would stall the epidemic permanently. The unused fraction is therefore
        carried forward until it accumulates into a whole event.
        """
        if n <= 0 or p <= 0.0:
            return 0
        p = float(min(1.0, p))
        if self.stochastic:
            return int(rng.binomial(n, p))
        total = n * p + self._carry.get(key, 0.0)
        whole = int(np.floor(total))
        self._carry[key] = total - whole
        return min(whole, n)

    # ---- the step (frozen decision D6) -----------------------------------
    def step(self, dt: float, tissue: Tissue,
             rng: np.random.Generator) -> ViralStepReport:
        """Advance the virus by one time step against `tissue`.

        Fixed order: replicate -> lyse -> cytopathic death -> infect -> decay.
        """
        if dt <= 0.0:
            raise VirusError("dt must be > 0")
        if tissue.n_cells != self.n_cells:
            raise VirusError("tissue has %d cells, population expects %d"
                             % (tissue.n_cells, self.n_cells))
        report = ViralStepReport()

        # -- 0. eclipse progression and surface manipulation ---------------
        report.newly_productive = tissue.advance_infection(
            dt, self.params.eclipse_period)
        tissue.update_surface(dt,
                              self.params.mhc_downregulation_rate,
                              self.params.mhc_downregulation_max,
                              self.params.stress_induction_rate,
                              self.params.nk_ligand_downregulation_rate,
                              self.params.nk_ligand_downregulation_max)

        # -- 1. intracellular replication ----------------------------------
        infected = tissue.infected
        if infected.any():
            idx = np.flatnonzero(infected)
            tissue.set_viral_load(idx, self.strain.replicate(
                tissue.viral_load[idx], dt))

        # -- 2. lysis of fully loaded productive cells ---------------------
        bursting = tissue.productive & (tissue.viral_load >= self.strain.LYSIS_THRESHOLD)
        if bursting.any():
            burst_idx = np.flatnonzero(bursting)
            released = float(self.strain.burst_yield(
                tissue.viral_load[burst_idx]).sum())
            outcome = tissue.cytopathic_death(burst_idx, rng=None)
            report.lysed = outcome.n_killed
            report.released += released
            self.free_virions += released
            self.cumulative_released += released

        # -- 3. cytopathic death before full lysis -------------------------
        survivors = np.flatnonzero(tissue.productive)
        if survivors.size:
            p_cyto = self.strain.cytopathic_probability(dt)
            n_dying = self._draw(survivors.size, p_cyto, rng, key="cytopathic")
            if self.stochastic:
                dying = survivors[rng.random(survivors.size) < p_cyto]
            else:
                dying = survivors[:n_dying]
            if dying.size:
                released = float(self.strain.burst_yield(
                    tissue.viral_load[dying]).sum())
                outcome = tissue.cytopathic_death(dying, rng=None)
                report.cytopathic = outcome.n_killed
                report.released += released
                self.free_virions += released
                self.cumulative_released += released

        # -- 4. infection of susceptible cells -----------------------------
        susceptible = np.flatnonzero(tissue.susceptible)
        if susceptible.size and self.free_virions > 0.0:
            p_inf = self.strain.infection_probability(
                self.free_virions, self.n_cells, dt)
            n_new = self._draw(susceptible.size, p_inf, rng, key="infection")
            n_new = int(min(n_new, int(self.free_virions)))
            if n_new > 0:
                chosen = (rng.choice(susceptible, n_new, replace=False)
                          if self.stochastic else susceptible[:n_new])
                actual = tissue.infect(chosen)
                tissue.set_viral_load(chosen, np.full(actual, self.strain.SEED_LOAD))
                self.free_virions -= actual          # adsorption consumes virions
                report.new_infections = actual
                report.adsorbed = float(actual)
                self.cumulative_infections += actual

        # -- 5. free virion decay ------------------------------------------
        before = self.free_virions
        self.free_virions *= self.strain.decay_factor(dt)
        report.decayed = before - self.free_virions

        # -- 6. bookkeeping and clearance test -----------------------------
        self.time += dt
        tissue.time = self.time
        report.free_virions = self.free_virions
        report.intracellular_load = tissue.total_viral_load
        if self.total_burden(tissue) > 0.0:
            self._was_ever_present = True
        self.peak_free_virions = max(self.peak_free_virions, self.free_virions)
        self.peak_infected_cells = max(self.peak_infected_cells, tissue.n_infected)
        report.cleared = self.check_clearance(tissue)
        return report

    # ---- clearance -------------------------------------------------------
    def total_burden(self, tissue: Tissue) -> float:
        """Free virions plus total intracellular load: the clearance quantity."""
        return float(self.free_virions + tissue.total_viral_load)

    def is_cleared(self, tissue: Tissue) -> bool:
        return (self._was_ever_present
                and tissue.n_infected == 0
                and self.total_burden(tissue) < self.params.extinction_threshold)

    def check_clearance(self, tissue: Tissue) -> bool:
        """Test clearance and latch the first clearance time."""
        cleared = self.is_cleared(tissue)
        if cleared and self.clearance_time is None:
            self.clearance_time = self.time
        elif not cleared:
            self.clearance_time = None
        return cleared

    # ---- reporting -------------------------------------------------------
    def snapshot(self, tissue: Optional[Tissue] = None) -> Dict[str, float]:
        return {"time": self.time,
                "free_virions": self.free_virions,
                "cumulative_released": self.cumulative_released,
                "cumulative_infections": float(self.cumulative_infections),
                "peak_free_virions": self.peak_free_virions,
                "peak_infected_cells": float(self.peak_infected_cells),
                "total_burden": (self.total_burden(tissue)
                                 if tissue is not None else self.free_virions),
                "clearance_time": (float(self.clearance_time)
                                   if self.clearance_time is not None
                                   else float("nan"))}

    def __repr__(self) -> str:
        return ("ViralPopulation(%s, V=%.1f, t=%.2f, cleared=%s)"
                % (self.strain.strain_id, self.free_virions, self.time,
                   self.clearance_time is not None))


# ==========================================================================
# 5. Self-test / demonstration
# ==========================================================================

class _SelfTest:
    """Executable verification of the viral layer."""

    def __init__(self) -> None:
        self.virus_params = VirusParameters()
        self.cell_params = CellParameters(n_cells=600, carrying_capacity=600.0,
                                          regeneration_rate=0.0,
                                          natural_death_rate=0.0)
        self.signal_params = SignalParameters()
        self.failures: List[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    def _fresh(self, **overrides: Any):
        vp = self.virus_params.copy_with(**overrides) if overrides else self.virus_params
        tissue = Tissue(self.cell_params, self.signal_params)
        pop = ViralPopulation.from_parameters(vp, tissue.n_cells)
        return tissue, pop

    def _run(self, tissue: Tissue, pop: ViralPopulation, steps: int,
             dt: float = 0.05, seed: int = 5) -> List[ViralStepReport]:
        rng = np.random.default_rng(seed)
        return [pop.step(dt, tissue, rng) for _ in range(steps)]

    def run(self) -> bool:
        # 1. derived epidemiology is tissue-size independent and sane
        strain = ViralStrain(self.virus_params)
        self.check(abs(strain.r0 - 50 * 0.35 / 1.35) < 1e-9,
                   "R0 formula does not match the frozen normalisation")
        self.check(strain.r0 > 1.0, "default strain must be able to spread")
        big = ViralPopulation.from_parameters(self.virus_params, 10_000)
        self.check(abs(big.strain.r0 - strain.r0) < 1e-12,
                   "R0 must not depend on tissue size")

        # 2. no inoculum means nothing happens
        tissue, pop = self._fresh()
        self._run(tissue, pop, 100)
        self.check(tissue.n_infected == 0 and pop.free_virions == 0.0,
                   "an uninoculated host must stay uninfected")
        self.check(not pop.is_cleared(tissue),
                   "a host that was never infected must not count as 'cleared'")

        # 3. unopposed outbreak devastates the tissue
        tissue, pop = self._fresh()
        pop.inoculate()
        self._run(tissue, pop, 500)
        self.check(pop.cumulative_infections > 0.5 * tissue.n_cells,
                   "an unopposed R0=13 strain must infect most of the tissue")
        self.check(tissue.host_is_dead, "an unopposed outbreak must kill the host")
        tissue.validate_invariants()

        # 4. eclipse really delays productivity
        tissue, pop = self._fresh()
        tissue.infect(np.arange(50))
        tissue.set_viral_load(np.arange(50), np.full(50, ViralStrain.SEED_LOAD))
        rng = np.random.default_rng(1)
        pop.step(0.2, tissue, rng)
        self.check(tissue.n_productive == 0,
                   "cells must stay in eclipse for eclipse_period")
        for _ in range(3):
            pop.step(0.2, tissue, rng)
        self.check(tissue.n_productive > 0, "eclipse must eventually end")

        # 5. replication reaches lysis on schedule.
        #    Isolate one founder: no cytopathic death (which would kill it
        #    before it bursts ~56 % of the time) and no secondary infection
        #    (whose descendants would burst later and be mistaken for it).
        solo = {"cytopathic_death_rate": 0.0, "infectivity": 1e-12}
        expected = ViralStrain(self.virus_params.copy_with(**solo)).time_to_lysis
        tissue, pop = self._fresh(**solo)
        tissue.infect(np.array([0]))
        tissue.set_viral_load(np.array([0]), np.array([ViralStrain.SEED_LOAD]))
        rng = np.random.default_rng(2)
        t_burst = None
        for _ in range(400):
            rep = pop.step(0.02, tissue, rng)
            if rep.lysed:
                t_burst = pop.time
                break
        self.check(t_burst is not None, "an infected cell must eventually burst")
        if t_burst is not None:
            self.check(abs(t_burst - expected) < 0.1,
                       "burst at t=%.2f but time_to_lysis predicts %.2f"
                       % (t_burst, expected))

        # 6. non-infectious virus is cleared by decay
        tissue, pop = self._fresh(infectivity=1e-9)
        pop.inoculate(1000.0)
        self._run(tissue, pop, 600)
        self.check(pop.is_cleared(tissue),
                   "a non-infectious inoculum must decay to clearance")
        self.check(pop.clearance_time is not None and pop.clearance_time > 0,
                   "clearance time must be latched")

        # 7. clearance latch releases if infection resumes
        pop.inoculate(500.0)
        self.check(not pop.is_cleared(tissue),
                   "re-inoculation must clear the clearance flag")

        # 8. MHC-I evasion happens, and only in infected cells
        tissue, pop = self._fresh()
        pop.inoculate()
        self._run(tissue, pop, 200)
        inf = tissue.infected
        if inf.any():
            self.check(float(tissue.mhc_fraction[inf].mean()) < 0.9,
                       "infected cells must downregulate MHC-I")
            self.check(float(tissue.stress_level[inf].mean())
                       > float(tissue.stress_level[tissue.healthy].mean()),
                       "infected cells must display more stress ligand")

        # 9. an evasion-free strain does NOT downregulate MHC-I
        tissue, pop = self._fresh(mhc_downregulation_rate=0.0,
                                  mhc_downregulation_max=0.0)
        pop.inoculate()
        self._run(tissue, pop, 200)
        inf = tissue.infected
        if inf.any():
            self.check(float(tissue.mhc_fraction[inf].mean()) > 0.99,
                       "a non-evasive strain must leave MHC-I intact")

        # 10. leaked virions from failed apoptosis re-enter the pool
        tissue, pop = self._fresh()
        pop.inoculate()
        self._run(tissue, pop, 150)
        before = pop.free_virions
        live_infected = np.flatnonzero(tissue.infected)[:40]
        outcome = tissue.kill(live_infected, DeathCause.IMMUNE_TRUE,
                              np.random.default_rng(4))
        pop.absorb_leak(outcome)
        if outcome.n_leaked:
            self.check(pop.free_virions > before,
                       "failed apoptosis must return virions to the pool")

        # 11. determinism under a fixed seed
        results = []
        for _ in range(2):
            t, p = self._fresh()
            p.inoculate()
            self._run(t, p, 200, seed=777)
            results.append((p.free_virions, t.n_infected, t.n_dead))
        self.check(results[0] == results[1],
                   "identical seeds must give identical trajectories")

        # 12. deterministic mode is reproducible without an rng path
        t, p = self._fresh()
        p.stochastic = False
        p.inoculate()
        self._run(t, p, 200)
        self.check(t.n_infected > 0, "deterministic mode must still spread")

        # 13. guards
        t, p = self._fresh()
        try:
            p.step(0.0, t, np.random.default_rng(0))
            self.failures.append("dt=0 was accepted")
        except VirusError:
            pass
        try:
            ViralPopulation.from_parameters(self.virus_params, 10).step(
                0.05, t, np.random.default_rng(0))
            self.failures.append("tissue/population size mismatch was accepted")
        except VirusError:
            pass

        return not self.failures


def _demo_outbreak() -> None:
    """Unopposed infection: what the immune system has to prevent."""
    cell_params = CellParameters(n_cells=1000, carrying_capacity=1000.0)
    tissue = Tissue(cell_params, SignalParameters())
    pop = ViralPopulation.from_parameters(VirusParameters(), tissue.n_cells)
    pop.inoculate()
    rng = np.random.default_rng(2026)

    print("  %r" % pop.strain)
    print("\n     t   free_V   healthy  exposed  infected   dead   mean_MHC  integrity")
    print("  " + "-" * 76)
    dt = 0.05
    for step in range(401):
        pop.step(dt, tissue, rng)
        tissue.natural_turnover(dt, rng)
        tissue.regenerate(dt, rng)
        if step % 40 == 0:
            s = tissue.snapshot()
            print("  %5.1f %8.1f %9d %8d %9d %6d %9.3f %10.3f"
                  % (pop.time, pop.free_virions, s["n_healthy"], s["n_exposed"],
                     s["n_infected"], s["n_dead"], s["mean_mhc"],
                     s["tissue_integrity"]))
    print("\n  peak free virions   : %.1f" % pop.peak_free_virions)
    print("  peak infected cells : %d" % pop.peak_infected_cells)
    print("  cumulative infections: %d" % pop.cumulative_infections)
    print("  host dead           : %s" % tissue.host_is_dead)
    print("  cleared             : %s" % pop.is_cleared(tissue))


def main() -> int:
    print("=" * 78)
    print("virus.py  --  within-host viral dynamics and MHC-I evasion")
    print("=" * 78)

    print("\nStrain properties under three evasion regimes:")
    print("  regime            R0     lysis(d)  evasion t1/2(d)")
    print("  " + "-" * 52)
    for label, overrides in (
            ("wild type", {}),
            ("highly evasive", {"mhc_downregulation_rate": 1.6}),
            ("non-evasive", {"mhc_downregulation_rate": 0.02})):
        s = ViralStrain(VirusParameters().copy_with(**overrides), label)
        print("  %-16s %5.2f %9.2f %14.2f"
              % (label, s.r0, s.time_to_lysis, s.evasion_half_time))

    print("\nUnopposed outbreak (no immune system at all):")
    _demo_outbreak()

    tester = _SelfTest()
    ok = tester.run()
    print("\nSelf-test: %s" % ("PASSED" if ok else "FAILED"))
    for failure in tester.failures:
        print("  ! %s" % failure)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
