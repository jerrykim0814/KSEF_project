"""
surveillance.py
===============

The surveillance stack: CTL, NK, and the hypothetical layers NK2 ... NKn.

Why the three classes differ mechanistically, not just by label
--------------------------------------------------------------
If `CTLLayer`, `NKLayer` and `HypotheticalNKLayer` were the same code with
different numbers, the answer to the project question would be smuggled in
through the parameter file. They are therefore given three genuinely different
mechanisms, each taken from real immunology:

    CTLLayer
        Antigen-specific and *primed*: it cannot act until clonal expansion
        completes (long `response_delay`), after which its scanning rate rises
        by `CLONAL_EXPANSION`. Slow to start, then formidable.

    NKLayer
        Innate and fast, but subject to **inhibitory licensing**: a KIR/Ly49
        receptor vetoes killing of any cell still displaying self-MHC-I above
        `MHC_INHIBITION_THRESHOLD`. This is the crucial asymmetry - NK is
        *structurally* protected against autoimmunity, because the very thing
        it looks for (absence of self) is a signal that healthy cells cannot
        counterfeit. NK can be added cheaply because it is safe.

    HypotheticalNKLayer
        A generic stress-ligand detector with **no inhibitory counterpart**.
        There is no "self" reference signal for a generic stress ligand, so
        nothing vetoes a false positive. Its errors are unconstrained, and
        `LayerParameters.immunopathology_weight` grows with depth.

That is the deep answer the simulation should recover: layer 2 is not merely
*better* than layer 3, it is a different kind of object. Missing-self is a
negative signal validated against an unforgeable self-marker; stress ligands
are positive signals with no such validation. Vertebrates got one cheap safe
second layer and then ran out of safe signals - not merely out of ATP.

Detection model (the frozen composition from `signals.py`)
----------------------------------------------------------
    P(engage | infected) = P_detect * (1 - false_negative_rate) * detection_novelty
    P(engage | healthy)  = P_detect + fp - P_detect * fp

`P_detect` is mechanistic (signal amplitude vs threshold, from `signals.py`).
`false_negative_rate` / `false_positive_rate` are phenomenological and
ATP-sensitive (from `parameters.py`). `detection_novelty` is the fraction of
infected-cell states that present this layer's ligand *at all* - a coverage
term, distinct from signal quality, so the two do not double count.

Note that novelty does **not** scale the false-positive branch. A layer that
recognises few infected states still misfires at its full rate: deep layers get
the coverage penalty without any compensating safety benefit.

Frozen decisions established by this file
-----------------------------------------
D7. **Layers act in index order within a step, and kills are exclusive.**
    `Tissue.kill` ignores already-dead cells, so a target removed by CTL is
    simply unavailable to NK2. Redundancy between layers therefore *emerges*
    from the ordering rather than being imposed by a formula.

D8. **`LayerParameters.effective_delay()` is the RECALL delay.** A naive host
    waits `effective_delay() * memory_factor`; a primed host waits
    `effective_delay()`. With the default `memory_factor = 1.0` the two are
    identical, so single-challenge runs are unaffected.

Run directly for a self-test and a stack comparison:

    $ python surveillance.py
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np

from cell import DeathCause, KillOutcome, Tissue
from parameters import (
    ATPAllocation,
    ImmuneParameters,
    LayerParameters,
    ParameterError,
)
from signals import SignalEnvironment

__all__ = [
    "SurveillanceError",
    "LayerReport",
    "SurveillanceReport",
    "SurveillanceLayer",
    "CTLLayer",
    "NKLayer",
    "HypotheticalNKLayer",
    "ImmuneSystem",
]


class SurveillanceError(RuntimeError):
    """Raised on illegal surveillance operations."""


# ==========================================================================
# 1. Reports
# ==========================================================================

class LayerReport:
    """What one layer did in one time step."""

    __slots__ = ("index", "name", "armed", "n_scanned", "n_engaged",
                 "outcome", "mean_killed_load")

    def __init__(self, index: int, name: str, armed: bool,
                 n_scanned: int = 0, n_engaged: int = 0,
                 outcome: Optional[KillOutcome] = None,
                 mean_killed_load: float = 0.0) -> None:
        self.index = int(index)
        self.name = str(name)
        self.armed = bool(armed)
        self.n_scanned = int(n_scanned)
        self.n_engaged = int(n_engaged)
        self.outcome = outcome if outcome is not None else KillOutcome.empty()
        self.mean_killed_load = float(mean_killed_load)

    @property
    def n_killed(self) -> int:
        return self.outcome.n_killed

    @property
    def n_true(self) -> int:
        return self.outcome.n_true

    @property
    def n_false(self) -> int:
        return self.outcome.n_false

    def as_dict(self) -> Dict[str, Any]:
        return {"index": self.index, "name": self.name, "armed": self.armed,
                "n_scanned": self.n_scanned, "n_engaged": self.n_engaged,
                "n_killed": self.n_killed, "n_true": self.n_true,
                "n_false": self.n_false, "n_leaked": self.outcome.n_leaked}

    def __repr__(self) -> str:
        return ("LayerReport(%s, armed=%s, killed=%d [%d true, %d false])"
                % (self.name, self.armed, self.n_killed, self.n_true,
                   self.n_false))


class SurveillanceReport:
    """Aggregate of every layer's action in one step.

    `environment.py` consumes exactly two things from this: `outcome` (to pass
    to `ViralPopulation.absorb_leak`) and `mean_killed_load` (so leaked virions
    are scaled by the real pre-kill load rather than a constant).
    """

    __slots__ = ("layer_reports", "outcome", "mean_killed_load")

    def __init__(self, layer_reports: List[LayerReport]) -> None:
        self.layer_reports = list(layer_reports)
        outcome = KillOutcome.empty(DeathCause.IMMUNE_TRUE)
        for r in self.layer_reports:
            outcome = outcome + r.outcome
        self.outcome = outcome
        weights = [r.n_true for r in self.layer_reports]
        total = sum(weights)
        self.mean_killed_load = (
            float(sum(r.mean_killed_load * w
                      for r, w in zip(self.layer_reports, weights)) / total)
            if total else 0.0)

    @property
    def n_killed(self) -> int:
        return self.outcome.n_killed

    @property
    def n_true(self) -> int:
        return self.outcome.n_true

    @property
    def n_false(self) -> int:
        return self.outcome.n_false

    @property
    def n_leaked(self) -> int:
        return self.outcome.n_leaked

    def kills_by_layer(self) -> List[int]:
        return [r.n_killed for r in self.layer_reports]

    def as_dict(self) -> Dict[str, Any]:
        return {"n_killed": self.n_killed, "n_true": self.n_true,
                "n_false": self.n_false, "n_leaked": self.n_leaked,
                "layers": [r.as_dict() for r in self.layer_reports]}

    def __repr__(self) -> str:
        return ("SurveillanceReport(killed=%d, true=%d, false=%d, by_layer=%s)"
                % (self.n_killed, self.n_true, self.n_false,
                   self.kills_by_layer()))


# ==========================================================================
# 2. Abstract layer
# ==========================================================================

class SurveillanceLayer(ABC):
    """One antiviral surveillance modality.

    Owns a *realised* `LayerParameters` (ATP already allocated), plus the
    activation state machine that implements `response_delay`.
    """

    def __init__(self, params: LayerParameters) -> None:
        if not params.is_realized:
            raise SurveillanceError(
                "%s requires ATP-realised LayerParameters; use "
                "ImmuneParameters.realized_layers(n)" % type(self).__name__)
        self.params = params.clone().validate()
        self.channel_index = int(self.params.index)
        self.reset()

    # ---- identity --------------------------------------------------------
    @property
    def name(self) -> str:
        return self.params.name

    @property
    def index(self) -> int:
        return int(self.params.index)

    @property
    def signal_channel(self) -> str:
        return self.params.signal_channel

    @abstractmethod
    def describe_mechanism(self) -> str:
        """One-line description of what this layer reads and what vetoes it."""

    # ---- activation state machine ---------------------------------------
    def reset(self) -> "SurveillanceLayer":
        self.time = 0.0
        self.trigger_time: Optional[float] = None
        self.arm_time: Optional[float] = None
        self.primed = False
        self.n_scans = 0
        self.n_engagements = 0
        self.n_kills = 0
        self.n_vetoed_infected = 0
        self.n_vetoed_healthy = 0
        self.n_true = 0
        self.n_false = 0
        self.first_kill_time: Optional[float] = None
        return self

    @property
    def current_delay(self) -> float:
        """Delay from first detection to competence (frozen decision D8)."""
        recall = self.params.effective_delay()
        return recall if self.primed else recall * self.params.memory_factor

    @property
    def armed(self) -> bool:
        return self.arm_time is not None and self.time >= self.arm_time

    def imprint_memory(self) -> "SurveillanceLayer":
        """Mark the layer as memory-competent for a subsequent challenge."""
        self.primed = True
        self.trigger_time = None
        self.arm_time = None
        return self

    def _register_trigger(self) -> None:
        if self.trigger_time is None:
            self.trigger_time = self.time
            self.arm_time = self.time + self.current_delay

    # ---- detection -------------------------------------------------------
    def detect(self, signals: SignalEnvironment) -> np.ndarray:
        """Mechanistic P(readout exceeds threshold) for every cell."""
        return signals.detection_probability(self.channel_index,
                                             self.params.effective_threshold())

    def engagement_probability(self, p_detect: np.ndarray, tissue: Tissue
                               ) -> np.ndarray:
        """Compose mechanistic detection with phenomenological FP/FN."""
        fn = self.params.effective_false_negative_rate()
        fp = self.params.effective_false_positive_rate()
        novelty = self.params.detection_novelty

        p_true = p_detect * (1.0 - fn) * novelty
        p_false = p_detect + fp - p_detect * fp
        p = np.where(tissue.infected, p_true, p_false)
        return np.clip(p * tissue.alive, 0.0, 1.0)

    def inhibition_mask(self, tissue: Tissue) -> np.ndarray:
        """Cells this layer is *forbidden* to kill. Default: none."""
        return np.zeros(tissue.n_cells, dtype=bool)

    def ligand_kill_modifier(self, tissue: Tissue):
        """Extra hypothetical layers retain their original independent input."""
        return 1.0

    @property
    def effective_scan_rate(self) -> float:
        """Cells inspected per cell per day. Subclasses may modulate."""
        return self.params.scan_rate

    # ---- the step --------------------------------------------------------
    def scan(self, dt: float, tissue: Tissue, signals: SignalEnvironment,
             rng: np.random.Generator) -> LayerReport:
        """Inspect a sample of cells, engage some, kill some.

        Triggering (first detection) happens even before the layer is armed:
        that is what starts the priming clock. Killing requires `armed`.
        """
        if dt <= 0.0:
            raise SurveillanceError("dt must be > 0")
        self.time += dt

        p_detect = self.detect(signals)
        p_engage = self.engagement_probability(p_detect, tissue)

        # which cells get inspected this step
        p_scan = 1.0 - np.exp(-self.effective_scan_rate * dt)
        live = tissue.alive
        scanned = live & (rng.random(tissue.n_cells) < p_scan)
        n_scanned = int(scanned.sum())
        self.n_scans += n_scanned
        if n_scanned == 0:
            return LayerReport(self.index, self.name, self.armed)

        # engagement
        engaged = scanned & (rng.random(tissue.n_cells) < p_engage)
        vetoed = engaged & self.inhibition_mask(tissue)
        # Follow-up diagnostic only: engagements blocked by the inhibitory
        # veto, split by true infection status. Consumes no randomness.
        self.n_vetoed_infected += int((vetoed & tissue.infected).sum())
        self.n_vetoed_healthy += int((vetoed & ~tissue.infected).sum())
        engaged &= ~vetoed
        n_engaged = int(engaged.sum())
        self.n_engagements += n_engaged

        # any engagement on a genuinely infected cell starts the priming clock
        if n_engaged and bool((engaged & tissue.infected).any()):
            self._register_trigger()

        if not self.armed or n_engaged == 0:
            return LayerReport(self.index, self.name, self.armed,
                               n_scanned, n_engaged)

        # killing
        p_kill = (self.params.effective_kill_probability()
                  * self.ligand_kill_modifier(tissue))
        killing = engaged & (rng.random(tissue.n_cells) < p_kill)
        targets = np.flatnonzero(killing)
        if targets.size == 0:
            return LayerReport(self.index, self.name, True, n_scanned, n_engaged)

        # capture pre-kill load: Tissue.kill zeroes it, but virus.py needs it
        infected_targets = targets[tissue.infected[targets]]
        mean_load = (float(tissue.viral_load[infected_targets].mean())
                     if infected_targets.size else 0.0)

        outcome = tissue.kill(targets, DeathCause.IMMUNE_TRUE, rng)
        self.n_kills += outcome.n_killed
        self.n_true += outcome.n_true
        self.n_false += outcome.n_false
        if outcome.n_killed and self.first_kill_time is None:
            self.first_kill_time = self.time

        return LayerReport(self.index, self.name, True, n_scanned, n_engaged,
                           outcome, mean_load)

    # ---- reporting -------------------------------------------------------
    def precision(self) -> float:
        """True kills as a fraction of all kills. 1.0 means no immunopathology."""
        return self.n_true / self.n_kills if self.n_kills else float("nan")

    def snapshot(self) -> Dict[str, Any]:
        s = self.params.performance_summary()
        s.update({"class": type(self).__name__,
                  "armed": self.armed,
                  "delay": self.current_delay,
                  "arm_time": (float(self.arm_time)
                               if self.arm_time is not None else float("nan")),
                  "scan_rate": self.effective_scan_rate,
                  "n_kills": float(self.n_kills),
                  "n_true": float(self.n_true),
                  "n_false": float(self.n_false),
                  "precision": self.precision()})
        return s

    def __repr__(self) -> str:
        return ("%s(%s, atp=%.1f, s=%.2f, kill=%.3f, delay=%.2f, armed=%s)"
                % (type(self).__name__, self.name,
                   self.params.allocated_atp or 0.0, self.params.sufficiency(),
                   self.params.effective_kill_probability(),
                   self.current_delay, self.armed))


# ==========================================================================
# 3. Concrete layers
# ==========================================================================

class CTLLayer(SurveillanceLayer):
    """Cytotoxic T lymphocytes: antigen-specific, primed, clonally expanding.

    Reads MHC-I-presented viral peptide. Slow to start because naive T cells
    must be primed and expand, but once armed it patrols at
    `CLONAL_EXPANSION` times its baseline rate. Blinded by MHC-I
    downregulation, since its ligand *is* MHC-I.
    """

    #: Increase in scanning rate once the clone has expanded.
    CLONAL_EXPANSION = 2.0
    costimulation_floor = 0.50

    def ligand_kill_modifier(self, tissue: Tissue):
        c = self.costimulation_floor
        # No extra recognition signal; existing peptide/TCR detection remains
        # necessary. Healthy-cell false-positive handling is unchanged.
        return np.where(tissue.infected,
                        c + (1.0-c) * tissue.nk_ligand_fraction, 1.0)

    def describe_mechanism(self) -> str:
        return ("MHC-I peptide, antigen-specific; primed (long delay), then "
                "clonally expanded x%.1f; defeated by MHC-I downregulation"
                % self.CLONAL_EXPANSION)

    @property
    def effective_scan_rate(self) -> float:
        base = self.params.scan_rate
        return base * self.CLONAL_EXPANSION if self.armed else base


class NKLayer(SurveillanceLayer):
    """Natural killer cells: innate, fast, and licensed against self.

    Reads missing self. Its defining feature is the **inhibitory veto**: a cell
    still displaying self-MHC-I above `MHC_INHIBITION_THRESHOLD` cannot be
    killed, whatever the activating signal says. Healthy cells cannot lose
    self-MHC-I, so NK's false positives are structurally capped in a way no
    stress-ligand detector's are. This is why the second layer is cheap to add
    and the third is not.
    """

    #: Surface MHC-I above which the inhibitory receptor vetoes killing.
    MHC_INHIBITION_THRESHOLD = 0.50

    def ligand_kill_modifier(self, tissue: Tissue):
        return tissue.nk_ligand_fraction

    def describe_mechanism(self) -> str:
        return ("missing self; innate (short delay); INHIBITORY VETO on cells "
                "with MHC-I > %.2f, so healthy cells are structurally protected"
                % self.MHC_INHIBITION_THRESHOLD)

    #: Per-instance override set by ImmuneSystem from
    #: ImmuneParameters.nk_inhibition_threshold (default 0.50 = class value).
    inhibition_threshold = MHC_INHIBITION_THRESHOLD

    def inhibition_mask(self, tissue: Tissue) -> np.ndarray:
        """Self-MHC-I licensing: high MHC-I forbids the kill."""
        return tissue.mhc_fraction > self.inhibition_threshold


class HypotheticalNKLayer(SurveillanceLayer):
    """A speculative extra layer NK2 ... NKn reading a generic stress ligand.

    Deliberately given **no inhibitory counterpart**. There is no unforgeable
    self-marker associated with a generic stress ligand, so nothing vetoes a
    false positive: every misfire lands on a healthy cell and is booked as
    immunopathology by `Tissue.kill`.

    This is the class whose proliferation the project is testing. It is not
    handicapped by fiat - it has the same scan/engage/kill machinery as the
    others. It simply lacks a safety mechanism that has no biological analogue.
    """

    def describe_mechanism(self) -> str:
        return ("stress ligand %d; innate; NO inhibitory veto - false "
                "positives are unconstrained (pathology weight %.2f)"
                % (self.index, self.params.immunopathology_weight))


# ==========================================================================
# 4. ImmuneSystem — the stack
# ==========================================================================

class ImmuneSystem:
    """A surveillance stack of depth `n_layers` sharing one fixed ATP budget.

    Construction performs the ATP allocation, so the energetic cost of depth is
    already baked into every layer's realised performance before the first
    step is taken.
    """

    #: index -> class. Index 0 is CTL, index 1 is NK, everything deeper is
    #: hypothetical. Frozen alongside `parameters.channel_name_for_layer`.
    LAYER_CLASSES = {0: CTLLayer, 1: NKLayer}
    DEFAULT_LAYER_CLASS = HypotheticalNKLayer

    def __init__(self, immune_params: ImmuneParameters, n_layers: int) -> None:
        self.params = immune_params.clone().validate()
        self.n_layers = int(n_layers)
        realized, allocation = self.params.realized_layers(self.n_layers)
        self.allocation: ATPAllocation = allocation
        self.layers: List[SurveillanceLayer] = [
            self._build_layer(lp) for lp in realized]
        self.layers[0].costimulation_floor = self.params.ctl_costimulation_floor
        for layer in self.layers:
            if isinstance(layer, NKLayer):
                layer.inhibition_threshold = self.params.nk_inhibition_threshold
        self.time = 0.0

    @classmethod
    def _build_layer(cls, params: LayerParameters) -> SurveillanceLayer:
        layer_class = cls.LAYER_CLASSES.get(params.index, cls.DEFAULT_LAYER_CLASS)
        return layer_class(params)

    # ---- wiring ----------------------------------------------------------
    def bind(self, signals: SignalEnvironment) -> "ImmuneSystem":
        """Assert that layer i really reads channel i, then keep the reference."""
        signals.verify_against([layer.signal_channel for layer in self.layers])
        return self

    # ---- lifecycle -------------------------------------------------------
    def reset(self) -> "ImmuneSystem":
        self.time = 0.0
        for layer in self.layers:
            layer.reset()
        return self

    def imprint_memory(self) -> "ImmuneSystem":
        for layer in self.layers:
            layer.imprint_memory()
        return self

    # ---- the step (frozen decision D7) -----------------------------------
    def step(self, dt: float, tissue: Tissue, signals: SignalEnvironment,
             rng: np.random.Generator,
             layer_rngs: Optional[List[np.random.Generator]] = None
             ) -> SurveillanceReport:
        """Run every layer in index order. Kills are exclusive."""
        if layer_rngs is not None and len(layer_rngs) != self.n_layers:
            raise SurveillanceError("one random stream is required per layer")
        self.time += dt
        reports = [layer.scan(dt, tissue, signals,
                              rng if layer_rngs is None else layer_rngs[index])
                   for index, layer in enumerate(self.layers)]
        return SurveillanceReport(reports)

    # ---- energetics ------------------------------------------------------
    @property
    def atp_consumed(self) -> float:
        return self.allocation.consumed

    @property
    def atp_utilisation(self) -> float:
        return self.allocation.utilisation

    @property
    def atp_surplus(self) -> float:
        return self.allocation.surplus

    @property
    def mean_sufficiency(self) -> float:
        return self.allocation.mean_sufficiency

    @property
    def is_starved(self) -> bool:
        return self.allocation.starved

    # ---- accounting ------------------------------------------------------
    def nk_diagnostics(self) -> Dict[str, float]:
        """Follow-up diagnostic: what the NK layer (index 1) actually did.

        All zeros when n_layers == 1. Does not affect dynamics or RNG.
        """
        nk = next((l for l in self.layers if isinstance(l, NKLayer)), None)
        if nk is None:
            return {"nk_true_kills": 0.0, "nk_false_kills": 0.0,
                    "nk_engagements": 0.0, "nk_vetoed_infected": 0.0,
                    "nk_vetoed_healthy": 0.0, "nk_armed": False,
                    "ctl_true_kills": float(self.layers[0].n_true)}
        return {"nk_true_kills": float(nk.n_true),
                "nk_false_kills": float(nk.n_false),
                "nk_engagements": float(nk.n_engagements),
                "nk_vetoed_infected": float(nk.n_vetoed_infected),
                "nk_vetoed_healthy": float(nk.n_vetoed_healthy),
                "nk_armed": bool(nk.armed),
                "ctl_true_kills": float(self.layers[0].n_true)}

    @property
    def total_kills(self) -> int:
        return sum(layer.n_kills for layer in self.layers)

    @property
    def total_true_kills(self) -> int:
        return sum(layer.n_true for layer in self.layers)

    @property
    def total_false_kills(self) -> int:
        return sum(layer.n_false for layer in self.layers)

    def weighted_immunopathology(self) -> float:
        """False-positive kills weighted by each layer's pathology coefficient.

        This is the quantity `fitness.py` charges. Deep layers are penalised
        twice over: they misfire more often, and each misfire costs more.
        """
        return float(sum(layer.n_false * layer.params.immunopathology_weight
                         for layer in self.layers))

    def precision(self) -> float:
        total = self.total_kills
        return self.total_true_kills / total if total else float("nan")

    def activation_times(self) -> List[float]:
        return [float(layer.arm_time) if layer.arm_time is not None else float("nan")
                for layer in self.layers]

    # ---- reporting -------------------------------------------------------
    def layer_table(self) -> List[Dict[str, Any]]:
        return [layer.snapshot() for layer in self.layers]

    def snapshot(self) -> Dict[str, float]:
        return {"n_layers": float(self.n_layers),
                "atp_consumed": self.atp_consumed,
                "atp_utilisation": self.atp_utilisation,
                "mean_sufficiency": self.mean_sufficiency,
                "total_kills": float(self.total_kills),
                "true_kills": float(self.total_true_kills),
                "false_kills": float(self.total_false_kills),
                "immunopathology": self.weighted_immunopathology(),
                "precision": self.precision()}

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, index: int) -> SurveillanceLayer:
        return self.layers[index]

    def __iter__(self):
        return iter(self.layers)

    def __repr__(self) -> str:
        return ("ImmuneSystem(n=%d, layers=%s, atp=%.1f/%.1f, s=%.2f)"
                % (self.n_layers, [l.name for l in self.layers],
                   self.atp_consumed, self.params.total_atp_budget,
                   self.mean_sufficiency))


# ==========================================================================
# 5. Self-test / demonstration
# ==========================================================================

class _Harness:
    """Minimal wiring of tissue + virus + signals + immunity.

    A preview of `environment.py`; kept here only so this module is executable
    and testable on its own.
    """

    def __init__(self, n_layers: int, seed: int = 11, n_cells: int = 600,
                 **virus_overrides: Any) -> None:
        from parameters import (CellParameters, SignalParameters,
                                VirusParameters)
        from virus import ViralPopulation

        self.cell_params = CellParameters(n_cells=n_cells,
                                          carrying_capacity=float(n_cells))
        self.signal_params = SignalParameters()
        self.virus_params = (VirusParameters().copy_with(**virus_overrides)
                             if virus_overrides else VirusParameters())
        self.tissue = Tissue(self.cell_params, self.signal_params)
        self.signals = SignalEnvironment(self.signal_params, n_layers).allocate(
            self.tissue.n_cells)
        self.immune = ImmuneSystem(ImmuneParameters(), n_layers).bind(self.signals)
        self.virus = ViralPopulation.from_parameters(self.virus_params,
                                                     self.tissue.n_cells)
        self.rng = np.random.default_rng(seed)
        self.virus.inoculate()

    def run(self, days: float = 30.0, dt: float = 0.05) -> "_Harness":
        for _ in range(int(days / dt)):
            self.virus.step(dt, self.tissue, self.rng)
            self.signals.update(dt, self.tissue.signal_state())
            report = self.immune.step(dt, self.tissue, self.signals, self.rng)
            self.virus.absorb_leak(report.outcome, report.mean_killed_load)
            self.tissue.natural_turnover(dt, self.rng)
            reborn = self.tissue.regenerate(dt, self.rng)
            if reborn.size:
                self.signals.reset(reborn)
            if self.tissue.host_is_dead:
                break
        return self

    def result(self) -> Dict[str, Any]:
        return {"n_layers": self.immune.n_layers,
                "survived": not self.tissue.host_is_dead,
                "cleared": self.virus.is_cleared(self.tissue),
                "integrity": self.tissue.tissue_integrity,
                "true_kills": self.immune.total_true_kills,
                "false_kills": self.immune.total_false_kills,
                "pathology": self.immune.weighted_immunopathology(),
                "atp": self.immune.atp_utilisation,
                "sufficiency": self.immune.mean_sufficiency}


class _SelfTest:
    """Executable verification of the surveillance layer."""

    def __init__(self) -> None:
        self.immune_params = ImmuneParameters()
        self.failures: List[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    def run(self) -> bool:
        # 1. the stack is built from the right classes
        for n, expected in ((1, [CTLLayer]),
                            (2, [CTLLayer, NKLayer]),
                            (5, [CTLLayer, NKLayer, HypotheticalNKLayer,
                                 HypotheticalNKLayer, HypotheticalNKLayer])):
            system = ImmuneSystem(self.immune_params, n)
            self.check([type(l) for l in system.layers] == expected,
                       "wrong layer classes at n=%d" % n)
            self.check(len(system) == n, "wrong stack size at n=%d" % n)

        # 2. layers must be ATP-realised
        try:
            CTLLayer(self.immune_params.ctl_template)
            self.failures.append("an unrealised layer was accepted")
        except SurveillanceError:
            pass

        # 3. channel binding is checked, and a mismatch is caught
        from parameters import SignalParameters
        sig = SignalEnvironment(SignalParameters(), 3).allocate(100)
        ImmuneSystem(self.immune_params, 3).bind(sig)
        from signals import SignalError
        try:
            ImmuneSystem(self.immune_params, 2).bind(sig)
            self.failures.append("a layer/channel count mismatch was accepted")
        except SignalError:
            pass

        # 4. ATP starvation degrades every layer
        shallow = ImmuneSystem(self.immune_params, 2)
        deep = ImmuneSystem(self.immune_params, 6)
        self.check(not shallow.is_starved, "n=2 must fit the ATP budget")
        self.check(deep.is_starved, "n=6 must starve")
        self.check(deep[0].params.effective_kill_probability()
                   < shallow[0].params.effective_kill_probability(),
                   "CTL must be weaker inside a deep stack")
        self.check(deep[0].params.effective_false_positive_rate()
                   > shallow[0].params.effective_false_positive_rate(),
                   "a starved CTL must misfire more")

        # 5. the response delay is respected
        h = _Harness(n_layers=2, seed=3)
        ctl, nk = h.immune[0], h.immune[1]
        h.run(days=1.0)
        self.check(ctl.n_kills == 0,
                   "CTL must not kill within its %.1f-day priming delay"
                   % ctl.current_delay)
        h.run(days=10.0)
        self.check(ctl.n_kills > 0, "CTL must eventually act")
        self.check(ctl.arm_time is not None and ctl.arm_time >= ctl.current_delay,
                   "CTL arm time must respect the delay")

        # 6. NK's inhibitory veto: it never kills a high-MHC cell
        h2 = _Harness(n_layers=2, seed=5)
        h2.run(days=25.0)
        nk = h2.immune[1]
        ctl = h2.immune[0]
        nk_precision = nk.precision()
        ctl_precision = ctl.precision()
        self.check(np.isnan(nk_precision) or nk_precision > 0.95,
                   "NK licensing must keep precision very high (got %.3f)"
                   % nk_precision)
        self.check(nk.n_false <= ctl.n_false,
                   "NK must not out-misfire CTL despite a higher raw FP rate")

        # 7. the veto asymmetry, tested deterministically on a healthy tissue.
        #    This is the central structural claim of the module, so it is
        #    checked directly rather than through noisy kill counts.
        from parameters import CellParameters
        healthy_tissue = Tissue(CellParameters(n_cells=200,
                                               carrying_capacity=200.0),
                                SignalParameters())
        system = ImmuneSystem(self.immune_params, 5)
        vetoed = [int(l.inhibition_mask(healthy_tissue).sum()) for l in system]
        self.check(vetoed[0] == 0, "CTL has no inhibitory veto")
        self.check(vetoed[1] == healthy_tissue.n_cells,
                   "NK licensing must veto EVERY healthy (high-MHC) cell")
        self.check(all(v == 0 for v in vetoed[2:]),
                   "hypothetical stress layers must have no veto at all")

        # ... and the veto lifts exactly when MHC-I is lost
        healthy_tissue.mhc_fraction[:50] = 0.1
        self.check(int(system[1].inhibition_mask(healthy_tissue).sum())
                   == healthy_tissue.n_cells - 50,
                   "NK veto must lift on cells that have lost self-MHC-I")

        # 8. immunopathology POTENTIAL must grow with stack depth.
        #    Expected false-positive load on healthy tissue =
        #    sum over layers of (unvetoed fraction) x effective FP x weight.
        def pathology_potential(n: int) -> float:
            sysN = ImmuneSystem(self.immune_params, n)
            total = 0.0
            for layer in sysN:
                free = 1.0 - (layer.inhibition_mask(healthy_tissue).mean())
                total += (free * layer.params.effective_false_positive_rate()
                          * layer.params.immunopathology_weight)
            return total

        potentials = [pathology_potential(n) for n in range(1, 9)]
        self.check(all(b > a for a, b in zip(potentials, potentials[1:])),
                   "pathology potential must increase monotonically with depth: %s"
                   % ["%.5f" % p for p in potentials])
        self.check(potentials[7] > 50 * potentials[1],
                   "an 8-layer stack must be far more dangerous than CTL+NK")

        # 8b. deep stacks really do perform worse in simulation, across seeds
        integ = {}
        for n in (2, 8):
            integ[n] = float(np.mean([_Harness(n, seed=s).run(30.0)
                                      .tissue.tissue_integrity
                                      for s in (31, 32, 33, 34)]))
        self.check(integ[2] > integ[8],
                   "CTL+NK must preserve more tissue than an 8-layer stack "
                   "(%.3f vs %.3f)" % (integ[2], integ[8]))

        # 9. Tissue.kill classifies causes, so precision cannot be faked
        system = ImmuneSystem(self.immune_params, 2)
        self.check(np.isnan(system.precision()), "precision of an idle stack is nan")

        # 10. clonal expansion raises CTL's scan rate only after arming
        h4 = _Harness(n_layers=1, seed=17)
        base = h4.immune[0].params.scan_rate
        self.check(abs(h4.immune[0].effective_scan_rate - base) < 1e-12,
                   "a naive CTL must not be expanded")
        h4.run(days=12.0)
        if h4.immune[0].armed:
            self.check(abs(h4.immune[0].effective_scan_rate
                           - base * CTLLayer.CLONAL_EXPANSION) < 1e-12,
                       "an armed CTL must scan at the expanded rate")

        # 11. memory shortens the delay only when memory_factor > 1
        mem = self.immune_params.copy_with(
            ctl_template=self.immune_params.ctl_template.copy_with(memory_factor=3.0))
        sys_mem = ImmuneSystem(mem, 1)
        naive_delay = sys_mem[0].current_delay
        sys_mem[0].imprint_memory()
        self.check(sys_mem[0].current_delay < naive_delay,
                   "memory must shorten the recall delay")
        plain = ImmuneSystem(self.immune_params, 1)
        d0 = plain[0].current_delay
        plain[0].imprint_memory()
        self.check(abs(plain[0].current_delay - d0) < 1e-12,
                   "memory_factor=1 must leave the delay unchanged")

        # 12. determinism
        a = _Harness(2, seed=99).run(15.0).result()
        b = _Harness(2, seed=99).run(15.0).result()
        self.check(a == b, "identical seeds must give identical outcomes")

        # 13. reset clears all state
        system = ImmuneSystem(self.immune_params, 3)
        system.layers[0].n_kills = 5
        system.reset()
        self.check(system.total_kills == 0, "reset must clear kill counters")

        return not self.failures


def _print_mechanisms() -> None:
    system = ImmuneSystem(ImmuneParameters(), 4)
    for layer in system:
        print("  %-6s %-22s %s" % (layer.name, type(layer).__name__,
                                   layer.describe_mechanism()))


def _print_stack_comparison() -> None:
    header = ("   n   survived  cleared  integrity  true_kills  false_kills  "
              "pathology   ATP%   suff")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for n in (1, 2, 3, 4, 6, 8):
        # average a few seeds so the comparison is not a single lucky draw
        rows = [_Harness(n, seed=s).run(30.0).result() for s in (21, 22, 23)]
        surv = np.mean([r["survived"] for r in rows])
        clr = np.mean([r["cleared"] for r in rows])
        integ = np.mean([r["integrity"] for r in rows])
        tk = np.mean([r["true_kills"] for r in rows])
        fk = np.mean([r["false_kills"] for r in rows])
        pa = np.mean([r["pathology"] for r in rows])
        print("  %2d %9.2f %8.2f %10.3f %11.0f %12.0f %10.1f %6.1f %6.2f"
              % (n, surv, clr, integ, tk, fk, pa,
                 100 * rows[0]["atp"], rows[0]["sufficiency"]))


def main() -> int:
    print("=" * 78)
    print("surveillance.py  --  CTL, NK and hypothetical deeper layers")
    print("=" * 78)

    print("\nMechanisms (these are genuinely different classes, not relabelled):")
    _print_mechanisms()

    print("\nStack comparison, 30-day challenge, mean of 3 seeds:")
    _print_stack_comparison()

    tester = _SelfTest()
    ok = tester.run()
    print("\nSelf-test: %s" % ("PASSED" if ok else "FAILED"))
    for failure in tester.failures:
        print("  ! %s" % failure)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
