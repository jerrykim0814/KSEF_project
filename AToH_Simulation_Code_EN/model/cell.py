"""
cell.py
=======

The host side of the model: individual cell state, surface phenotype, death
accounting and tissue repair.

Scope boundary (kept strict so modules stay orthogonal)
-------------------------------------------------------
`cell.py` owns *host* biology only. It never computes viral replication,
infection probability or immune killing decisions:

    virus.py         decides WHO gets infected and how fast load grows,
                     then calls Tissue.infect / Tissue.set_viral_load.
    surveillance.py  decides WHO gets killed, then calls Tissue.kill.
    cell.py          owns WHAT a cell is, HOW its surface changes, WHEN it
                     dies of its own accord, and HOW the tissue repairs.

Consequently `Tissue` takes no `VirusParameters`. Rates that belong to the
virus (eclipse duration, MHC-I downregulation rate, stress induction) are
passed *in as arguments* by `environment.py` each step. This is deliberate: it
keeps `cell.py` importable and testable with no knowledge of `virus.py`, and
prevents the two modules from co-evolving hidden assumptions.

State model
-----------
The mandated progression is **Healthy -> Infected -> Dead**. `CellState`
resolves `Infected` into two sub-states because `VirusParameters.eclipse_period`
requires it:

    HEALTHY   susceptible, full MHC-I, baseline stress
    EXPOSED   infected but not yet productive (eclipse phase)  |  "Infected"
    INFECTED  productively infected, shedding virions          |
    DEAD      absorbing state; the slot may later be repopulated

`is_infected` covers EXPOSED | INFECTED everywhere, so the three-state model
holds at the interface level.

Why death *cause* is tracked
----------------------------
`DeathCause` separates `IMMUNE_TRUE` from `IMMUNE_FALSE` kills. That
distinction is the entire cost side of deep surveillance stacks: layers 3..n
raise the false-positive load (see the `FP-load` column printed by
`parameters.py`), and `fitness.py` charges those kills as immunopathology. If
cause were not tracked, adding surveillance layers would look free.

Frozen decision established by this file
----------------------------------------
D4. **`Tissue` holds the authoritative state as NumPy arrays; `Cell` is a
    lightweight *view* onto one row.** Mutating a `Cell` writes through to the
    tissue arrays. `Cell` exists for inspection, debugging and single-cell
    assertions - never inside the simulation's hot loop.

Run directly for a self-test and a demonstration infection:

    $ python cell.py
"""

from enum import IntEnum
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import numpy as np

from parameters import CellParameters, SignalParameters
from signals import TissueSignalState

__all__ = [
    "CellError",
    "CellState",
    "DeathCause",
    "KillOutcome",
    "Cell",
    "Tissue",
]

IndexLike = Union[np.ndarray, Sequence[int], int]


class CellError(RuntimeError):
    """Raised on illegal cell or tissue operations."""


# ==========================================================================
# 1. Enumerations
# ==========================================================================

class CellState(IntEnum):
    """Life-cycle state of a host cell. Stored as int8 in the tissue arrays."""

    HEALTHY = 0
    EXPOSED = 1     # infected, eclipse phase, not yet productive
    INFECTED = 2    # productively infected
    DEAD = 3

    @property
    def is_alive(self) -> bool:
        return self is not CellState.DEAD

    @property
    def is_infected(self) -> bool:
        return self in (CellState.EXPOSED, CellState.INFECTED)

    @property
    def is_susceptible(self) -> bool:
        return self is CellState.HEALTHY

    @classmethod
    def labels(cls) -> List[str]:
        return [s.name.capitalize() for s in cls]


class DeathCause(IntEnum):
    """Why a cell died. Drives the immunopathology term in `fitness.py`."""

    ALIVE = 0
    NATURAL = 1         # background turnover
    CYTOPATHIC = 2      # viral lysis / virus-induced death
    IMMUNE_TRUE = 3     # correctly killed infected cell (beneficial)
    IMMUNE_FALSE = 4    # killed healthy cell: FALSE POSITIVE -> immunopathology

    @property
    def is_immune(self) -> bool:
        return self in (DeathCause.IMMUNE_TRUE, DeathCause.IMMUNE_FALSE)

    @property
    def is_pathology(self) -> bool:
        return self is DeathCause.IMMUNE_FALSE


# ==========================================================================
# 2. Kill outcome
# ==========================================================================

class KillOutcome:
    """Result of one killing event, returned by :meth:`Tissue.kill`.

    `leaked` carries the indices of infected cells whose lysis was *not* clean
    (apoptosis failed, `CellParameters.apoptosis_efficiency`). `virus.py`
    converts those into released virions, so imperfect killing still spreads
    infection - a real cost of aggressive surveillance.
    """

    __slots__ = ("n_killed", "n_true", "n_false", "leaked", "cause")

    def __init__(self, n_killed: int, n_true: int, n_false: int,
                 leaked: np.ndarray, cause: DeathCause) -> None:
        self.n_killed = int(n_killed)
        self.n_true = int(n_true)
        self.n_false = int(n_false)
        self.leaked = np.asarray(leaked, dtype=np.int64)
        self.cause = cause

    @classmethod
    def empty(cls, cause: DeathCause = DeathCause.ALIVE) -> "KillOutcome":
        return cls(0, 0, 0, np.empty(0, dtype=np.int64), cause)

    @property
    def n_leaked(self) -> int:
        return int(self.leaked.size)

    def __add__(self, other: "KillOutcome") -> "KillOutcome":
        return KillOutcome(self.n_killed + other.n_killed,
                           self.n_true + other.n_true,
                           self.n_false + other.n_false,
                           np.concatenate([self.leaked, other.leaked]),
                           self.cause)

    def __repr__(self) -> str:
        return ("KillOutcome(killed=%d, true=%d, false=%d, leaked=%d)"
                % (self.n_killed, self.n_true, self.n_false, self.n_leaked))


# ==========================================================================
# 3. Cell — a view onto one row of the tissue arrays (frozen decision D4)
# ==========================================================================

class Cell:
    """Object-oriented view of a single cell. Writes pass through to `Tissue`.

    Constructed via ``tissue.cell(i)``. Holds no state of its own beyond the
    tissue reference and the row index, so a `Cell` can never drift out of sync
    with the vectorised arrays.
    """

    __slots__ = ("_tissue", "_index")

    def __init__(self, tissue: "Tissue", index: int) -> None:
        if not (0 <= index < tissue.n_cells):
            raise CellError("cell index %d out of range [0, %d)"
                            % (index, tissue.n_cells))
        self._tissue = tissue
        self._index = int(index)

    # ---- identity --------------------------------------------------------
    @property
    def index(self) -> int:
        return self._index

    @property
    def tissue(self) -> "Tissue":
        return self._tissue

    # ---- state -----------------------------------------------------------
    @property
    def state(self) -> CellState:
        return CellState(int(self._tissue.state[self._index]))

    @state.setter
    def state(self, value: CellState) -> None:
        self._tissue.state[self._index] = int(value)

    @property
    def is_alive(self) -> bool:
        return self.state.is_alive

    @property
    def is_infected(self) -> bool:
        return self.state.is_infected

    @property
    def is_susceptible(self) -> bool:
        return self.state.is_susceptible

    @property
    def death_cause(self) -> DeathCause:
        return DeathCause(int(self._tissue.death_cause[self._index]))

    # ---- phenotype -------------------------------------------------------
    @property
    def viral_load(self) -> float:
        return float(self._tissue.viral_load[self._index])

    @viral_load.setter
    def viral_load(self, value: float) -> None:
        self._tissue.viral_load[self._index] = float(np.clip(value, 0.0, 1.0))

    @property
    def mhc_fraction(self) -> float:
        return float(self._tissue.mhc_fraction[self._index])

    @mhc_fraction.setter
    def mhc_fraction(self, value: float) -> None:
        self._tissue.mhc_fraction[self._index] = float(np.clip(value, 0.0, 1.0))

    @property
    def nk_ligand_fraction(self) -> float:
        return float(self._tissue.nk_ligand_fraction[self._index])

    @nk_ligand_fraction.setter
    def nk_ligand_fraction(self, value: float) -> None:
        self._tissue.nk_ligand_fraction[self._index] = float(np.clip(value, 0, 1))

    @property
    def stress_level(self) -> float:
        return float(self._tissue.stress_level[self._index])

    @stress_level.setter
    def stress_level(self, value: float) -> None:
        self._tissue.stress_level[self._index] = float(np.clip(value, 0.0, 1.0))

    @property
    def time_infected(self) -> float:
        return float(self._tissue.time_infected[self._index])

    # ---- actions ---------------------------------------------------------
    def infect(self) -> bool:
        return self._tissue.infect(np.array([self._index], dtype=np.int64)) == 1

    def kill(self, cause: DeathCause = DeathCause.IMMUNE_TRUE,
             rng: Optional[np.random.Generator] = None) -> KillOutcome:
        return self._tissue.kill(np.array([self._index], dtype=np.int64),
                                 cause, rng)

    def revive(self) -> "Cell":
        """Reset this slot to a naive healthy cell (used by regeneration)."""
        self._tissue.reset_cells(np.array([self._index], dtype=np.int64))
        return self

    # ---- presentation ----------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        return {"index": self._index, "state": self.state.name,
                "death_cause": self.death_cause.name,
                "viral_load": self.viral_load, "mhc_fraction": self.mhc_fraction,
                "stress_level": self.stress_level,
                "time_infected": self.time_infected}

    def __repr__(self) -> str:
        return ("Cell(#%d, %s, load=%.3f, mhc=%.3f, stress=%.3f)"
                % (self._index, self.state.name, self.viral_load,
                   self.mhc_fraction, self.stress_level))

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, Cell) and other._index == self._index
                and other._tissue is self._tissue)

    def __hash__(self) -> int:
        return hash((id(self._tissue), self._index))


# ==========================================================================
# 4. Tissue — the authoritative vectorised host state
# ==========================================================================

class Tissue:
    """A population of host cells with fixed slot count `n_cells`.

    Slots are never created or destroyed: a dead slot may be repopulated by
    :meth:`regenerate`, which keeps every array a constant shape and lets
    `signals.py` index cells positionally for the whole run.
    """

    def __init__(self, cell_params: CellParameters,
                 signal_params: SignalParameters) -> None:
        self.params = cell_params.clone().validate()
        self.signal_params = signal_params.clone().validate()
        self.n_cells = int(self.params.n_cells)

        # -- per-cell arrays -----------------------------------------------
        self.state = np.empty(self.n_cells, dtype=np.int8)
        self.death_cause = np.empty(self.n_cells, dtype=np.int8)
        self.viral_load = np.empty(self.n_cells, dtype=float)
        self.mhc_fraction = np.empty(self.n_cells, dtype=float)
        self.nk_ligand_fraction = np.empty(self.n_cells, dtype=float)
        self.stress_level = np.empty(self.n_cells, dtype=float)
        self.time_infected = np.empty(self.n_cells, dtype=float)

        # -- cumulative counters -------------------------------------------
        self.deaths_by_cause: Dict[DeathCause, int] = {}
        self.cumulative_infections = 0
        self.cumulative_regenerated = 0
        self.time = 0.0

        self.reset()

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def reset(self) -> "Tissue":
        """Return the tissue to a naive, fully healthy state."""
        self.reset_cells(None)
        self.deaths_by_cause = {cause: 0 for cause in DeathCause
                                if cause is not DeathCause.ALIVE}
        self.cumulative_infections = 0
        self.cumulative_regenerated = 0
        self.time = 0.0
        return self

    def reset_cells(self, indices: Optional[IndexLike]) -> "Tissue":
        """Reset the given slots (or all, if None) to naive healthy cells."""
        idx = slice(None) if indices is None else self._as_indices(indices)
        self.state[idx] = int(CellState.HEALTHY)
        self.death_cause[idx] = int(DeathCause.ALIVE)
        self.viral_load[idx] = 0.0
        self.mhc_fraction[idx] = 1.0
        self.nk_ligand_fraction[idx] = 1.0
        self.stress_level[idx] = self.params.baseline_stress
        self.time_infected[idx] = 0.0
        return self

    # ------------------------------------------------------------------
    # index helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _as_indices(indices: IndexLike) -> np.ndarray:
        if isinstance(indices, (int, np.integer)):
            return np.array([int(indices)], dtype=np.int64)
        arr = np.asarray(indices)
        if arr.dtype == bool:
            return np.flatnonzero(arr).astype(np.int64)
        return arr.astype(np.int64, copy=False).ravel()

    def cell(self, index: int) -> Cell:
        """Object view of one cell (frozen decision D4)."""
        return Cell(self, index)

    def cells(self, indices: Optional[IndexLike] = None) -> Iterator[Cell]:
        """Iterate `Cell` views. For inspection only - never in the hot loop."""
        idx = range(self.n_cells) if indices is None else self._as_indices(indices)
        for i in idx:
            yield Cell(self, int(i))

    # ------------------------------------------------------------------
    # masks and scalars
    # ------------------------------------------------------------------
    @property
    def alive(self) -> np.ndarray:
        return self.state != int(CellState.DEAD)

    @property
    def healthy(self) -> np.ndarray:
        return self.state == int(CellState.HEALTHY)

    @property
    def exposed(self) -> np.ndarray:
        return self.state == int(CellState.EXPOSED)

    @property
    def productive(self) -> np.ndarray:
        return self.state == int(CellState.INFECTED)

    @property
    def infected(self) -> np.ndarray:
        """EXPOSED or INFECTED - the 'Infected' compartment of the 3-state model."""
        return self.exposed | self.productive

    @property
    def susceptible(self) -> np.ndarray:
        return self.healthy

    @property
    def n_alive(self) -> int:
        return int(self.alive.sum())

    @property
    def n_healthy(self) -> int:
        return int(self.healthy.sum())

    @property
    def n_infected(self) -> int:
        return int(self.infected.sum())

    @property
    def n_productive(self) -> int:
        return int(self.productive.sum())

    @property
    def n_dead(self) -> int:
        return self.n_cells - self.n_alive

    @property
    def total_viral_load(self) -> float:
        return float(self.viral_load[self.alive].sum())

    @property
    def tissue_integrity(self) -> float:
        """Live cells as a fraction of carrying capacity, in [0, 1]."""
        return float(min(1.0, self.n_alive / self.params.carrying_capacity))

    @property
    def tissue_loss(self) -> float:
        """1 - integrity: the quantity compared against `lethal_tissue_loss`."""
        return 1.0 - self.tissue_integrity

    @property
    def host_is_dead(self) -> bool:
        """True once concurrent tissue loss exceeds the lethal threshold."""
        return self.tissue_loss >= self.params.lethal_tissue_loss

    @property
    def immunopathology_deaths(self) -> int:
        """Cumulative healthy cells destroyed by false-positive surveillance."""
        return int(self.deaths_by_cause.get(DeathCause.IMMUNE_FALSE, 0))

    @property
    def immune_kills(self) -> int:
        return int(self.deaths_by_cause.get(DeathCause.IMMUNE_TRUE, 0)
                   + self.deaths_by_cause.get(DeathCause.IMMUNE_FALSE, 0))

    @property
    def cumulative_deaths(self) -> int:
        return int(sum(self.deaths_by_cause.values()))

    # ------------------------------------------------------------------
    # transitions: infection
    # ------------------------------------------------------------------
    def infect(self, indices: IndexLike) -> int:
        """Move susceptible cells into the eclipse phase. Returns the count."""
        idx = self._as_indices(indices)
        if idx.size == 0:
            return 0
        eligible = idx[self.healthy[idx]]
        if eligible.size == 0:
            return 0
        self.state[eligible] = int(CellState.EXPOSED)
        self.time_infected[eligible] = 0.0
        self.cumulative_infections += int(eligible.size)
        return int(eligible.size)

    def set_viral_load(self, indices: IndexLike, values: np.ndarray) -> "Tissue":
        """Write normalised intracellular load, in [0, 1]. Called by `virus.py`."""
        idx = self._as_indices(indices)
        self.viral_load[idx] = np.clip(values, 0.0, 1.0)
        return self

    def advance_infection(self, dt: float, eclipse_period: float) -> int:
        """Age infections and promote EXPOSED -> INFECTED after the eclipse.

        Returns the number of newly productive cells.
        """
        if dt <= 0.0:
            raise CellError("dt must be > 0")
        inf = self.infected
        self.time_infected[inf] += dt
        newly = self.exposed & (self.time_infected >= eclipse_period)
        n_new = int(newly.sum())
        if n_new:
            self.state[newly] = int(CellState.INFECTED)
        return n_new

    # ------------------------------------------------------------------
    # transitions: surface phenotype
    # ------------------------------------------------------------------
    def update_surface(self, dt: float, downregulation_rate: float,
                       downregulation_max: float,
                       stress_induction_rate: float,
                       nk_ligand_downregulation_rate: float = 0.0,
                       nk_ligand_downregulation_max: float = 0.0) -> "Tissue":
        """Evolve MHC-I presentation and stress-ligand display.

        Infected cells lose MHC-I toward the asymptote ``1 - downregulation_max``
        and gain stress ligands toward 1. Healthy cells relax back to the naive
        phenotype. This is the single physical process that simultaneously
        blinds CTL and illuminates NK.
        """
        if dt <= 0.0:
            raise CellError("dt must be > 0")
        inf = self.infected
        heal = self.healthy
        floor = max(0.0, 1.0 - float(downregulation_max))

        # infected: MHC-I falls, stress rises. The drive SATURATES at a low
        # load because MHC-I downregulation is an immediate-early event (HIV
        # Nef, HCMV US2-US11, KSHV K3/K5 all act long before peak replication).
        # Scaling linearly with load would be wrong: a cell spends only ~18 %
        # of its infected lifetime above half load, so linear scaling would
        # leave the tissue's mean MHC-I near 1.0 and the NK channel dark.
        drive = np.minimum(1.0, self.viral_load / self.IMMEDIATE_EARLY_LOAD)
        if inf.any():
            self.mhc_fraction[inf] += dt * (
                -downregulation_rate * drive[inf]
                * (self.mhc_fraction[inf] - floor))
            ligand_floor = 1.0 - nk_ligand_downregulation_max
            self.nk_ligand_fraction[inf] += dt * (
                -nk_ligand_downregulation_rate * drive[inf]
                * (self.nk_ligand_fraction[inf] - ligand_floor))
            self.stress_level[inf] += dt * (
                stress_induction_rate * drive[inf]
                * (1.0 - self.stress_level[inf]))

        # healthy: recovery toward the naive phenotype
        if heal.any():
            recovery = self.RECOVERY_FRACTION * max(downregulation_rate,
                                                    stress_induction_rate)
            self.mhc_fraction[heal] += dt * recovery * (1.0 - self.mhc_fraction[heal])
            ligand_recovery = self.RECOVERY_FRACTION * nk_ligand_downregulation_rate
            self.nk_ligand_fraction[heal] += dt * ligand_recovery * (
                1.0 - self.nk_ligand_fraction[heal])
            self.stress_level[heal] += dt * recovery * (
                self.params.baseline_stress - self.stress_level[heal])

        np.clip(self.mhc_fraction, 0.0, 1.0, out=self.mhc_fraction)
        np.clip(self.nk_ligand_fraction, 0.0, 1.0, out=self.nk_ligand_fraction)
        np.clip(self.stress_level, 0.0, 1.0, out=self.stress_level)
        self.mhc_fraction[~self.alive] = 0.0
        self.nk_ligand_fraction[~self.alive] = 0.0
        self.stress_level[~self.alive] = 0.0
        return self

    #: Rate at which a healthy cell restores its naive surface phenotype,
    #: as a fraction of the viral manipulation rate.
    RECOVERY_FRACTION = 0.50

    #: Normalised intracellular load above which viral surface manipulation
    #: runs at its full rate. Below it the drive scales linearly. Models the
    #: immediate-early kinetics of MHC-I downregulation.
    IMMEDIATE_EARLY_LOAD = 0.10

    # ------------------------------------------------------------------
    # transitions: death
    # ------------------------------------------------------------------
    def kill(self, indices: IndexLike, cause: DeathCause,
             rng: Optional[np.random.Generator] = None) -> KillOutcome:
        """Kill the given live cells and classify each death.

        For immune kills the cause is resolved *per cell* from the target's
        true state, so a layer firing on a healthy cell is automatically
        booked as `IMMUNE_FALSE` immunopathology. `surveillance.py` therefore
        cannot mis-report its own accuracy.
        """
        idx = self._as_indices(indices)
        if idx.size == 0:
            return KillOutcome.empty(cause)
        idx = np.unique(idx[self.alive[idx]])
        if idx.size == 0:
            return KillOutcome.empty(cause)

        was_infected = self.infected[idx]
        n_true = int(was_infected.sum())
        n_false = int(idx.size - n_true)

        if cause.is_immune:
            resolved = np.where(was_infected, int(DeathCause.IMMUNE_TRUE),
                                int(DeathCause.IMMUNE_FALSE))
            self.deaths_by_cause[DeathCause.IMMUNE_TRUE] += n_true
            self.deaths_by_cause[DeathCause.IMMUNE_FALSE] += n_false
        else:
            resolved = np.full(idx.size, int(cause), dtype=np.int8)
            self.deaths_by_cause[cause] += int(idx.size)

        self.state[idx] = int(CellState.DEAD)
        self.death_cause[idx] = resolved
        self.viral_load[idx] = 0.0
        self.mhc_fraction[idx] = 0.0
        self.nk_ligand_fraction[idx] = 0.0
        self.stress_level[idx] = 0.0
        self.time_infected[idx] = 0.0

        # imperfect apoptosis: some infected targets still spill virions
        leaked = np.empty(0, dtype=np.int64)
        if rng is not None and n_true:
            infected_idx = idx[was_infected]
            escaped = rng.random(infected_idx.size) > self.params.apoptosis_efficiency
            leaked = infected_idx[escaped]

        return KillOutcome(int(idx.size), n_true, n_false, leaked, cause)

    def natural_turnover(self, dt: float, rng: np.random.Generator) -> KillOutcome:
        """Background death of live cells, independent of infection."""
        live = np.flatnonzero(self.alive)
        if live.size == 0 or self.params.natural_death_rate <= 0.0:
            return KillOutcome.empty(DeathCause.NATURAL)
        p = 1.0 - np.exp(-self.params.natural_death_rate * dt)
        dying = live[rng.random(live.size) < p]
        return self.kill(dying, DeathCause.NATURAL, rng=None)

    def cytopathic_death(self, indices: IndexLike,
                         rng: Optional[np.random.Generator] = None) -> KillOutcome:
        """Virus-induced death (lysis or cytopathic effect). Called by `virus.py`."""
        return self.kill(indices, DeathCause.CYTOPATHIC, rng)

    # ------------------------------------------------------------------
    # repair
    # ------------------------------------------------------------------
    def regenerate(self, dt: float, rng: np.random.Generator) -> np.ndarray:
        """Repopulate dead slots with naive healthy cells.

        Logistic repair: the rate falls to zero as the tissue approaches
        carrying capacity. Returns the indices of the regenerated slots so
        `environment.py` can reset their signal fields - a new cell must not
        inherit the dead cell's surface signals.
        """
        if dt <= 0.0:
            raise CellError("dt must be > 0")
        dead = np.flatnonzero(~self.alive)
        if dead.size == 0 or self.params.regeneration_rate <= 0.0:
            return np.empty(0, dtype=np.int64)
        headroom = max(0.0, 1.0 - self.n_alive / self.params.carrying_capacity)
        p = 1.0 - np.exp(-self.params.regeneration_rate * headroom * dt)
        reborn = dead[rng.random(dead.size) < p]
        if reborn.size:
            self.reset_cells(reborn)
            self.cumulative_regenerated += int(reborn.size)
        return reborn

    # ------------------------------------------------------------------
    # interface to signals.py
    # ------------------------------------------------------------------
    def signal_state(self) -> TissueSignalState:
        """Normalised drive arrays for `SignalEnvironment.update` (decision D3).

        Arrays are shared, not copied: `signals.py` treats the state as
        read-only, and avoiding a copy per step matters at GA scale.
        """
        return TissueSignalState(
            viral_load=self.viral_load,
            mhc_fraction=self.mhc_fraction,
            stress_level=self.stress_level,
            alive=self.alive,
            infected=self.infected)

    # ------------------------------------------------------------------
    # reporting
    # ------------------------------------------------------------------
    def compartments(self) -> Dict[str, int]:
        return {"healthy": self.n_healthy, "exposed": int(self.exposed.sum()),
                "infected": self.n_productive, "dead": self.n_dead}

    def snapshot(self) -> Dict[str, float]:
        """One row of the time series recorded by `simulation.py`."""
        alive = self.alive
        n_alive = int(alive.sum())
        return {
            "time": self.time,
            "n_healthy": float(self.n_healthy),
            "n_exposed": float(self.exposed.sum()),
            "n_infected": float(self.n_productive),
            "n_dead": float(self.n_dead),
            "n_alive": float(n_alive),
            "tissue_integrity": self.tissue_integrity,
            "total_viral_load": self.total_viral_load,
            "mean_mhc": float(self.mhc_fraction[alive].mean()) if n_alive else 0.0,
            "mean_nk_ligand": float(self.nk_ligand_fraction[alive].mean()) if n_alive else 0.0,
            "mean_stress": float(self.stress_level[alive].mean()) if n_alive else 0.0,
            "deaths_natural": float(self.deaths_by_cause[DeathCause.NATURAL]),
            "deaths_cytopathic": float(self.deaths_by_cause[DeathCause.CYTOPATHIC]),
            "deaths_immune_true": float(self.deaths_by_cause[DeathCause.IMMUNE_TRUE]),
            "deaths_immune_false": float(self.deaths_by_cause[DeathCause.IMMUNE_FALSE]),
            "cumulative_infections": float(self.cumulative_infections),
        }

    def validate_invariants(self) -> "Tissue":
        """Structural checks; called by the self-test and by `simulation.py` in
        debug mode."""
        if self.n_alive + self.n_dead != self.n_cells:
            raise CellError("cell slots not conserved")
        if not np.all((self.viral_load >= 0.0) & (self.viral_load <= 1.0)):
            raise CellError("viral load left [0, 1]")
        if not np.all((self.mhc_fraction >= 0.0) & (self.mhc_fraction <= 1.0)):
            raise CellError("mhc_fraction left [0, 1]")
        if not np.all(np.isfinite(self.nk_ligand_fraction)) or not np.all(
                (self.nk_ligand_fraction >= 0.0) & (self.nk_ligand_fraction <= 1.0)):
            raise CellError("nk_ligand_fraction left [0, 1]")
        if np.any(self.nk_ligand_fraction[~self.alive] != 0.0):
            raise CellError("dead cell retains NK ligand")
        if np.any(self.viral_load[self.healthy] > 0.0):
            raise CellError("a healthy cell carries viral load")
        if np.any(self.alive & (self.death_cause != int(DeathCause.ALIVE))):
            raise CellError("a live cell has a death cause")
        return self

    def __len__(self) -> int:
        return self.n_cells

    def __getitem__(self, index: int) -> Cell:
        return self.cell(index)

    def __repr__(self) -> str:
        c = self.compartments()
        return ("Tissue(n=%d, healthy=%d, exposed=%d, infected=%d, dead=%d, "
                "integrity=%.3f)" % (self.n_cells, c["healthy"], c["exposed"],
                                     c["infected"], c["dead"],
                                     self.tissue_integrity))


# ==========================================================================
# 5. Self-test / demonstration
# ==========================================================================

class _SelfTest:
    """Executable verification of the host layer."""

    def __init__(self) -> None:
        self.cell_params = CellParameters(n_cells=500, carrying_capacity=500.0)
        self.signal_params = SignalParameters()
        self.failures: List[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    def new_tissue(self) -> Tissue:
        return Tissue(self.cell_params, self.signal_params)

    def run(self) -> bool:
        rng = np.random.default_rng(99)
        t = self.new_tissue()

        # 1. naive tissue
        self.check(t.n_healthy == t.n_cells, "fresh tissue must be fully healthy")
        self.check(t.tissue_integrity == 1.0, "fresh integrity must be 1.0")
        self.check(not t.host_is_dead, "fresh host must be alive")
        t.validate_invariants()

        # 2. Healthy -> Infected -> Dead progression with eclipse
        n_inf = t.infect(np.arange(100))
        self.check(n_inf == 100, "infect() must convert 100 healthy cells")
        self.check(int(t.exposed.sum()) == 100, "new infections must be EXPOSED")
        self.check(t.n_productive == 0, "no cell may be productive before eclipse")
        t.advance_infection(0.6, eclipse_period=0.5)
        self.check(t.n_productive == 100, "eclipse must promote EXPOSED -> INFECTED")
        self.check(t.infected.sum() == 100, "infected compartment must be stable")

        # 3. re-infecting an already infected cell is a no-op
        self.check(t.infect(np.arange(100)) == 0,
                   "infected cells must not be re-infected")

        # 4. surface dynamics: MHC falls on infected, holds on healthy
        t.set_viral_load(np.arange(100), np.ones(100))
        for _ in range(200):
            t.update_surface(0.05, downregulation_rate=0.8,
                             downregulation_max=0.9, stress_induction_rate=0.9)
        mhc_inf = float(t.mhc_fraction[:100].mean())
        mhc_well = float(t.mhc_fraction[100:].mean())
        self.check(mhc_inf < 0.20, "infected MHC must collapse (got %.3f)" % mhc_inf)
        self.check(mhc_inf >= 0.10 - 1e-6,
                   "MHC must not fall below the 1 - downregulation_max floor")
        self.check(abs(mhc_well - 1.0) < 1e-9, "healthy MHC must stay at 1.0")
        self.check(float(t.stress_level[:100].mean()) > 0.9,
                   "infected stress must saturate")

        # 5. kill() classifies cause per cell, not per call
        outcome = t.kill(np.arange(150), DeathCause.IMMUNE_TRUE, rng=rng)
        self.check(outcome.n_true == 100, "100 infected targets were true positives")
        self.check(outcome.n_false == 50,
                   "50 healthy targets must be booked as IMMUNE_FALSE")
        self.check(t.immunopathology_deaths == 50,
                   "immunopathology counter must record false-positive kills")
        self.check(0 < outcome.n_leaked < 100,
                   "imperfect apoptosis must leak some, not all, infected cells")
        t.validate_invariants()

        # 6. dead cells cannot be killed, infected or re-counted
        again = t.kill(np.arange(150), DeathCause.IMMUNE_TRUE, rng=rng)
        self.check(again.n_killed == 0, "dead cells must not be killable")
        self.check(t.infect(np.arange(150)) == 0, "dead cells must not be infectable")

        # 7. slot conservation and integrity
        self.check(t.n_dead == 150, "dead count must match kills")
        self.check(abs(t.tissue_integrity - 350 / 500) < 1e-12,
                   "integrity must track live fraction")

        # 8. regeneration repopulates and returns indices for signal reset
        reborn_total = 0
        for _ in range(300):
            reborn_total += int(t.regenerate(0.1, rng).size)
        self.check(reborn_total > 0, "regeneration must repopulate dead slots")
        self.check(t.n_alive > 350, "tissue must recover toward capacity")
        self.check(bool(np.all(t.mhc_fraction[t.healthy] <= 1.0)),
                   "regenerated cells must have valid phenotype")
        t.validate_invariants()

        # 9. lethality threshold
        t2 = self.new_tissue()
        t2.kill(np.arange(int(0.65 * t2.n_cells)), DeathCause.CYTOPATHIC)
        self.check(t2.host_is_dead,
                   "host must die past lethal_tissue_loss (%.2f)"
                   % self.cell_params.lethal_tissue_loss)

        # 10. Cell view writes through to the tissue arrays
        t3 = self.new_tissue()
        c = t3.cell(7)
        c.infect()
        c.viral_load = 0.42
        self.check(t3.state[7] == int(CellState.EXPOSED),
                   "Cell.infect must write through to the tissue")
        self.check(abs(float(t3.viral_load[7]) - 0.42) < 1e-12,
                   "Cell setter must write through to the tissue")
        self.check(t3.cell(7).viral_load == c.viral_load,
                   "two views of one cell must agree")
        c.viral_load = 5.0
        self.check(t3.cell(7).viral_load == 1.0, "Cell setter must clip to [0, 1]")

        # 11. signal_state is valid and shares memory with the tissue
        state = t3.signal_state()
        self.check(state.n_cells == t3.n_cells, "signal state size mismatch")
        self.check(state.viral_load is t3.viral_load,
                   "signal state must share memory, not copy")
        self.check(bool(np.all(state.evasion() >= 0.0)), "evasion must be >= 0")

        # 12. natural turnover is stochastic but bounded
        t4 = self.new_tissue()
        out = t4.natural_turnover(1.0, np.random.default_rng(3))
        self.check(0 <= out.n_killed <= t4.n_cells, "turnover count out of range")
        self.check(out.cause is DeathCause.NATURAL, "turnover cause mislabelled")

        # 13. reset restores everything
        t.reset()
        self.check(t.n_healthy == t.n_cells and t.cumulative_deaths == 0,
                   "reset must restore a naive tissue")

        return not self.failures


def _demo_infection() -> None:
    """Short deterministic outbreak, printed as a compartment trace."""
    params = CellParameters(n_cells=1000, carrying_capacity=1000.0)
    tissue = Tissue(params, SignalParameters())
    rng = np.random.default_rng(2026)
    tissue.infect(rng.choice(tissue.n_cells, 30, replace=False))

    print("   t    healthy  exposed  infected  dead   mean_MHC  mean_stress  FP-kills")
    print("  " + "-" * 76)
    dt = 0.1
    for step in range(201):
        # crude stand-in for virus.py: load grows in infected cells and spreads
        prod = tissue.productive
        tissue.viral_load[tissue.infected] = np.clip(
            tissue.viral_load[tissue.infected] + dt * 1.2, 0.0, 1.0)
        if prod.any() and step % 2 == 0:
            targets = rng.choice(tissue.n_cells,
                                 min(int(prod.sum()), 40), replace=False)
            tissue.infect(targets)
        tissue.advance_infection(dt, eclipse_period=0.5)
        tissue.update_surface(dt, 0.8, 0.9, 0.9)
        # crude stand-in for surveillance.py: kill a few cells, some in error
        if step > 40 and step % 5 == 0:
            live = np.flatnonzero(tissue.alive)
            if live.size:
                tissue.kill(rng.choice(live, min(25, live.size), replace=False),
                            DeathCause.IMMUNE_TRUE, rng)
        tissue.natural_turnover(dt, rng)
        tissue.regenerate(dt, rng)
        tissue.time += dt

        if step % 25 == 0:
            s = tissue.snapshot()
            print("  %5.1f %8d %8d %9d %6d %9.3f %12.3f %9d"
                  % (s["time"], s["n_healthy"], s["n_exposed"], s["n_infected"],
                     s["n_dead"], s["mean_mhc"], s["mean_stress"],
                     int(s["deaths_immune_false"])))
    tissue.validate_invariants()
    print("\n  final: %r" % tissue)
    print("  deaths by cause: %s"
          % {c.name: n for c, n in tissue.deaths_by_cause.items()})


def main() -> int:
    print("=" * 78)
    print("cell.py  --  host cells, surface phenotype and death accounting")
    print("=" * 78)

    print("\nStates: %s" % ", ".join("%d=%s" % (s.value, s.name) for s in CellState))
    print("Causes: %s" % ", ".join("%d=%s" % (c.value, c.name) for c in DeathCause))

    print("\nDemonstration outbreak (virus and surveillance crudely stubbed):")
    _demo_infection()

    tester = _SelfTest()
    ok = tester.run()
    print("\nSelf-test: %s" % ("PASSED" if ok else "FAILED"))
    for failure in tester.failures:
        print("  ! %s" % failure)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
