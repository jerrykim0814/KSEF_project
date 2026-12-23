"""
parameters.py
=============

Immutable-by-convention configuration layer for the project:

    "Why did vertebrate antiviral immunity evolve to CTL + NK surveillance
     instead of an arbitrarily deep stack of surveillance layers?"

This module is the ONLY source of truth for numerical constants, structural
limits, scaling laws and the ATP economy. It has **no project-internal
dependencies** and uses **standard library only**, so it can be imported by
every other module without circularity.

--------------------------------------------------------------------------
FROZEN MODULE CONTRACT (do not change after this file is written)
--------------------------------------------------------------------------
parameters.py     no deps          ParameterSet, *Parameters, GeneSpec,
                                   ATPAllocation, ParameterError, PRESETS
signals.py        parameters       SignalChannel, SignalField, SignalEnvironment
                                     SignalEnvironment(signal_params, n_layers)
cell.py           parameters,      CellState(Enum), Cell, Tissue
                  signals            Tissue(cell_params, signal_params)
virus.py          parameters       Virion, ViralStrain, ViralPopulation
surveillance.py   parameters,      SurveillanceLayer (ABC), CTLLayer, NKLayer,
                  signals, cell      HypotheticalNKLayer, ImmuneSystem
                                     ImmuneSystem(immune_params, n_layers)
environment.py    all above        Environment(ParameterSet, n_layers, rng)
simulation.py     environment      Simulation(ParameterSet), SimulationResult
fitness.py        simulation       FitnessEvaluator(FitnessParameters),
                                   FitnessReport
evolution.py      fitness          Genome, Individual, Population,
                                   EvolutionEngine(EvolutionParameters)
analysis.py       evolution        ResultsAnalyzer, SensitivityAnalyzer
visualization.py  analysis         FigureFactory(VisualizationParameters)
main.py           all              ExperimentRunner (CLI entry point)

Every downstream module receives configuration exclusively through a
`ParameterSet` instance (or one of its sub-objects). No module may hard-code a
biological constant.

--------------------------------------------------------------------------
CORE MODELLING LOGIC ENCODED HERE
--------------------------------------------------------------------------
1. ATP is a *fixed* organismal budget. Running n surveillance layers costs
   sum(layer demand) + coordination overhead, where overhead grows
   super-linearly (linear per-layer term + pairwise crosstalk term).
2. If the budget is insufficient, every layer is under-funded by the same
   sufficiency ratio s = allocated / demand < 1.
3. Under-funding degrades performance:
       kill probability  -> Michaelis-Menten in s (normalised to 1.0 at s = 1)
       response delay    -> inflated as 1/s
       false negatives   -> increase
       false positives   -> increase  (=> autoimmune / immunopathology cost)
4. Marginal benefit of layer k decays geometrically (`detection_novelty`),
   because each additional surveillance modality inspects an ever more obscure
   and ever more overlapping slice of "infected-cell signal space".
5. Geometric benefit + super-linear cost => an interior optimum. The empirical
   claim of the project is that this optimum sits at n = 2 (CTL + NK).

Run directly for a self-test and a printout of the ATP economy:

    $ python parameters.py
"""

import copy
import json
import math
import os
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "ParameterError",
    "BaseParameters",
    "GeneSpec",
    "SignalChannelParameters",
    "SignalParameters",
    "LayerParameters",
    "ATPAllocation",
    "ImmuneParameters",
    "VirusParameters",
    "CellParameters",
    "EnvironmentParameters",
    "SimulationParameters",
    "FitnessParameters",
    "EvolutionParameters",
    "AnalysisParameters",
    "VisualizationParameters",
    "ParameterSet",
    "PRESETS",
    "CHANNEL_MHC_PEPTIDE",
    "CHANNEL_MISSING_SELF",
    "channel_name_for_layer",
]


# ==========================================================================
# 0. Errors and canonical signal-channel names
# ==========================================================================

class ParameterError(ValueError):
    """Raised when a parameter object fails internal consistency validation."""


#: Signal read by the CTL layer: MHC-I-presented viral peptide density.
CHANNEL_MHC_PEPTIDE = "mhc_peptide"

#: Signal read by the NK layer: "missing self", i.e. loss of surface MHC-I.
CHANNEL_MISSING_SELF = "missing_self"


def channel_name_for_layer(index: int) -> str:
    """Canonical signal-channel name for surveillance layer `index` (0-based).

    Layer 0 = CTL   -> MHC-I peptide presentation
    Layer 1 = NK    -> missing self
    Layer k >= 2    -> hypothetical stress-ligand channel k
    """
    if index < 0:
        raise ParameterError("Layer index must be non-negative.")
    if index == 0:
        return CHANNEL_MHC_PEPTIDE
    if index == 1:
        return CHANNEL_MISSING_SELF
    return "stress_ligand_%d" % index


# ==========================================================================
# 1. Base class: serialisation, copying, validation protocol
# ==========================================================================

@dataclass
class BaseParameters:
    """Common behaviour for every parameter container.

    Subclasses are dataclasses. They are mutable (the evolutionary engine needs
    to derive variants), but the convention is: *never mutate in place* —
    always use :meth:`copy_with`.
    """

    # -- serialisation ----------------------------------------------------
    @staticmethod
    def _encode(value: Any) -> Any:
        if is_dataclass(value):
            return value.to_dict() if isinstance(value, BaseParameters) else \
                {f.name: BaseParameters._encode(getattr(value, f.name))
                 for f in fields(value)}
        if isinstance(value, (list, tuple)):
            return [BaseParameters._encode(v) for v in value]
        if isinstance(value, dict):
            return {k: BaseParameters._encode(v) for k, v in value.items()}
        return value

    def to_dict(self) -> Dict[str, Any]:
        """Recursively convert to a JSON-serialisable dictionary."""
        return {f.name: self._encode(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BaseParameters":
        """Rebuild from :meth:`to_dict` output (flat classes; composites override)."""
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ParameterError(
                "%s: unknown keys %s" % (cls.__name__, sorted(unknown)))
        obj = cls(**{k: v for k, v in data.items() if k in known})
        obj.validate()
        return obj

    # -- functional update -------------------------------------------------
    def copy_with(self, **overrides: Any) -> "BaseParameters":
        """Return a deep copy with `overrides` applied, revalidated."""
        clone = copy.deepcopy(self)
        for key, value in overrides.items():
            if not hasattr(clone, key):
                raise ParameterError(
                    "%s has no parameter '%s'" % (type(self).__name__, key))
            setattr(clone, key, value)
        clone.validate()
        return clone

    def clone(self) -> "BaseParameters":
        """Return an independent deep copy."""
        return copy.deepcopy(self)

    # -- validation --------------------------------------------------------
    def validate(self) -> "BaseParameters":
        """Check internal consistency. Subclasses override and call super()."""
        return self

    def _require(self, condition: bool, message: str) -> None:
        if not condition:
            raise ParameterError("%s: %s" % (type(self).__name__, message))

    def _require_positive(self, name: str) -> None:
        self._require(getattr(self, name) > 0.0, "'%s' must be > 0" % name)

    def _require_non_negative(self, name: str) -> None:
        self._require(getattr(self, name) >= 0.0, "'%s' must be >= 0" % name)

    def _require_probability(self, name: str) -> None:
        value = getattr(self, name)
        self._require(0.0 <= value <= 1.0,
                      "'%s' must lie in [0, 1] (got %r)" % (name, value))

    # -- presentation ------------------------------------------------------
    def describe(self, indent: int = 0) -> str:
        pad = " " * indent
        lines = ["%s%s:" % (pad, type(self).__name__)]
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, BaseParameters):
                lines.append(value.describe(indent + 4))
            elif isinstance(value, list) and value and isinstance(value[0], BaseParameters):
                lines.append("%s    %s: [%d items]" % (pad, f.name, len(value)))
            else:
                lines.append("%s    %-32s %s" % (pad, f.name + ":", value))
        return "\n".join(lines)


# ==========================================================================
# 2. Evolutionary gene specification
# ==========================================================================

@dataclass
class GeneSpec(BaseParameters):
    """Declarative description of one evolvable trait.

    `scope` is either ``"global"`` (one copy per genome) or ``"layer"``
    (one copy per surveillance layer). `evolution.py` builds `Genome` objects
    directly from this list, so adding a trait never requires touching the
    evolutionary machinery.
    """

    name: str = "trait"
    lower: float = 0.5
    upper: float = 2.0
    sigma: float = 0.10
    scope: str = "layer"
    target: str = ""          # LayerParameters attribute this multiplier scales
    integer: bool = False

    def validate(self) -> "GeneSpec":
        self._require(bool(self.name), "gene must be named")
        self._require(self.lower < self.upper, "lower must be < upper")
        self._require_positive("sigma")
        self._require(self.scope in ("global", "layer"),
                      "scope must be 'global' or 'layer'")
        return self

    def clip(self, value: float) -> float:
        """Clamp a proposed allele into legal range (rounding if integral)."""
        value = min(self.upper, max(self.lower, value))
        return float(round(value)) if self.integer else float(value)

    def midpoint(self) -> float:
        """Neutral / wild-type allele value."""
        return self.clip(1.0 if not self.integer
                         else round(0.5 * (self.lower + self.upper)))


def _default_gene_specs() -> List[GeneSpec]:
    return [
        GeneSpec("threshold_scale", 0.40, 2.50, 0.12, "layer", "detection_threshold"),
        GeneSpec("delay_scale", 0.40, 2.50, 0.12, "layer", "response_delay"),
        GeneSpec("kill_scale", 0.40, 1.60, 0.10, "layer", "base_kill_probability"),
        GeneSpec("false_positive_scale", 0.30, 3.00, 0.15, "layer", "false_positive_rate"),
        GeneSpec("false_negative_scale", 0.30, 2.00, 0.12, "layer", "false_negative_rate"),
        GeneSpec("atp_demand_scale", 0.50, 2.00, 0.12, "layer", "atp_demand"),
    ]


# ==========================================================================
# 3. Signal layer parameters
# ==========================================================================

@dataclass
class SignalChannelParameters(BaseParameters):
    """One detectable molecular channel on the surface of a host cell."""

    name: str = CHANNEL_MHC_PEPTIDE
    baseline: float = 0.0            # healthy-cell level
    production_rate: float = 1.0     # per unit viral load per day
    decay_rate: float = 1.2          # per day
    noise_sd: float = 0.05           # multiplicative measurement noise (sd)
    saturation: float = 1.0          # maximum attainable level
    evasion_susceptibility: float = 0.0   # how strongly virus can suppress it

    def validate(self) -> "SignalChannelParameters":
        self._require(bool(self.name), "channel must be named")
        self._require_non_negative("baseline")
        self._require_non_negative("production_rate")
        self._require_positive("decay_rate")
        self._require_non_negative("noise_sd")
        self._require_positive("saturation")
        self._require_probability("evasion_susceptibility")
        self._require(self.baseline <= self.saturation,
                      "baseline cannot exceed saturation")
        return self


@dataclass
class SignalParameters(BaseParameters):
    """Collection of signal channels, one per surveillance layer.

    `signals.py` calls :meth:`channels_for` to instantiate its `SignalField`
    objects. Channels for hypothetical layers (k >= 2) are generated by
    extrapolation from the NK channel, becoming progressively fainter, noisier
    and slower to accumulate — the physical reason deep layers are weak.
    """

    mhc_peptide: SignalChannelParameters = field(
        default_factory=lambda: SignalChannelParameters(
            name=CHANNEL_MHC_PEPTIDE, baseline=0.0, production_rate=1.30,
            decay_rate=0.90, noise_sd=0.04, saturation=1.0,
            evasion_susceptibility=0.85))
    missing_self: SignalChannelParameters = field(
        default_factory=lambda: SignalChannelParameters(
            name=CHANNEL_MISSING_SELF, baseline=0.0, production_rate=1.00,
            decay_rate=1.10, noise_sd=0.08, saturation=1.0,
            evasion_susceptibility=0.10))
    hypothetical_template: SignalChannelParameters = field(
        default_factory=lambda: SignalChannelParameters(
            name="stress_ligand_2", baseline=0.02, production_rate=0.70,
            decay_rate=1.30, noise_sd=0.14, saturation=1.0,
            evasion_susceptibility=0.35))

    # extrapolation laws for k >= 2
    hypothetical_amplitude_decay: float = 0.78   # production shrinks
    hypothetical_noise_growth: float = 1.22      # noise grows
    hypothetical_baseline_growth: float = 1.35   # healthy-cell leak grows
    integration_window: float = 0.50             # days of temporal averaging

    def validate(self) -> "SignalParameters":
        for sub in (self.mhc_peptide, self.missing_self, self.hypothetical_template):
            sub.validate()
        self._require(0.0 < self.hypothetical_amplitude_decay <= 1.0,
                      "amplitude decay must lie in (0, 1]")
        self._require(self.hypothetical_noise_growth >= 1.0,
                      "noise growth must be >= 1")
        self._require(self.hypothetical_baseline_growth >= 1.0,
                      "baseline growth must be >= 1")
        self._require_positive("integration_window")
        return self

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SignalParameters":
        data = dict(data)
        for key in ("mhc_peptide", "missing_self", "hypothetical_template"):
            if key in data and isinstance(data[key], dict):
                data[key] = SignalChannelParameters.from_dict(data[key])
        return super(SignalParameters, cls).from_dict(data)

    def channel_for_layer(self, index: int) -> SignalChannelParameters:
        """Signal channel monitored by surveillance layer `index` (0-based)."""
        if index == 0:
            return self.mhc_peptide.clone()
        if index == 1:
            return self.missing_self.clone()
        step = index - 2
        tpl = self.hypothetical_template
        return tpl.copy_with(
            name=channel_name_for_layer(index),
            production_rate=tpl.production_rate
            * self.hypothetical_amplitude_decay ** step,
            noise_sd=min(0.60, tpl.noise_sd
                         * self.hypothetical_noise_growth ** step),
            baseline=min(0.50, tpl.baseline
                         * self.hypothetical_baseline_growth ** step),
        )

    def channels_for(self, n_layers: int) -> List[SignalChannelParameters]:
        """All channels required to run `n_layers` surveillance layers."""
        if n_layers < 1:
            raise ParameterError("n_layers must be >= 1")
        return [self.channel_for_layer(i) for i in range(n_layers)]


# ==========================================================================
# 4. Surveillance layer parameters (threshold, delay, ATP, kill, FP/FN)
# ==========================================================================

@dataclass
class LayerParameters(BaseParameters):
    """One surveillance layer: the five required traits plus scaling laws.

    A layer object is either an *archetype* (``allocated_atp is None``) or a
    *realised* layer produced by :meth:`realize`, in which case the
    ``effective_*`` methods report ATP-degraded performance. `surveillance.py`
    consumes realised layers only.
    """

    # identity -------------------------------------------------------------
    name: str = "CTL"
    index: int = 0
    signal_channel: str = CHANNEL_MHC_PEPTIDE

    # The five mandated traits.
    #
    # CALIBRATION NOTE on false_positive_rate: it is a PER-CHECK probability,
    # and `surveillance.py` checks each cell roughly `scan_rate` times per day,
    # i.e. ~45 times over a 30-day infection. A per-check rate of 0.02 would
    # therefore destroy ~60 % of the healthy tissue by accident. The defaults
    # below (5e-4 for CTL, 2e-3 for NK) give a few percent cumulative
    # misfire per infection, which is the biologically realistic regime.
    # Depth-driven growth (`fp_growth`) and ATP starvation
    # (`fp_atp_sensitivity`) then multiply these by an order of magnitude in
    # deep stacks - which is exactly the cost the project is measuring.
    # ----------------------------------------------------------------------
    detection_threshold: float = 0.35     # signal level required to fire
    response_delay: float = 3.00          # days from detection to killing
    atp_demand: float = 45.0              # ATP units required for full function
    base_kill_probability: float = 0.85   # P(kill | correctly engaged, per day)
    false_positive_rate: float = 0.0005   # P(engage healthy cell), PER CHECK
    false_negative_rate: float = 0.200    # P(miss infected cell), per check

    # structural / ecological traits ---------------------------------------
    detection_novelty: float = 1.00       # non-redundant share of signal space
    scan_rate: float = 1.00               # cell inspections per effector per day
    immunopathology_weight: float = 1.00  # damage per false-positive kill
    memory_factor: float = 1.00           # speed-up on re-encounter

    # ATP -> performance scaling laws --------------------------------------
    efficacy_half_saturation: float = 0.35   # Michaelis constant in s
    max_sufficiency: float = 1.50            # benefit saturates above this s
    delay_atp_sensitivity: float = 0.60      # delay inflation under starvation
    fp_atp_sensitivity: float = 0.90         # FP inflation under starvation
    fn_atp_sensitivity: float = 1.00         # FN inflation under starvation

    # realisation state ----------------------------------------------------
    allocated_atp: Optional[float] = None

    # ---- validation ------------------------------------------------------
    def validate(self) -> "LayerParameters":
        self._require(bool(self.name), "layer must be named")
        self._require(self.index >= 0, "index must be >= 0")
        self._require_positive("detection_threshold")
        self._require_non_negative("response_delay")
        self._require_positive("atp_demand")
        self._require_probability("base_kill_probability")
        self._require_probability("false_positive_rate")
        self._require_probability("false_negative_rate")
        self._require(0.0 < self.detection_novelty <= 1.0,
                      "detection_novelty must lie in (0, 1]")
        self._require_positive("scan_rate")
        self._require_non_negative("immunopathology_weight")
        self._require_positive("memory_factor")
        self._require_positive("efficacy_half_saturation")
        self._require(self.max_sufficiency >= 1.0, "max_sufficiency must be >= 1")
        for name in ("delay_atp_sensitivity", "fp_atp_sensitivity",
                     "fn_atp_sensitivity"):
            self._require_non_negative(name)
        if self.allocated_atp is not None:
            self._require(self.allocated_atp >= 0.0, "allocated_atp must be >= 0")
        return self

    # ---- ATP realisation -------------------------------------------------
    def realize(self, allocated_atp: float) -> "LayerParameters":
        """Return a copy bound to a concrete ATP allocation."""
        if allocated_atp < 0.0:
            raise ParameterError("allocated_atp must be >= 0")
        return self.copy_with(allocated_atp=float(allocated_atp))

    @property
    def is_realized(self) -> bool:
        return self.allocated_atp is not None

    def sufficiency(self) -> float:
        """s = allocated / demand, capped at `max_sufficiency`. 1.0 if unrealised."""
        if self.allocated_atp is None:
            return 1.0
        return min(self.max_sufficiency, self.allocated_atp / self.atp_demand)

    def _efficacy_factor(self) -> float:
        """Michaelis-Menten response normalised so that s = 1 gives factor 1."""
        s = self.sufficiency()
        k = self.efficacy_half_saturation
        return (s / (s + k)) * (1.0 + k)

    def _starvation(self) -> float:
        """max(0, 1/s - 1): zero when fully funded, grows as ATP is diluted."""
        s = max(self.sufficiency(), 1e-9)
        return max(0.0, 1.0 / s - 1.0)

    # ---- effective (ATP-degraded) traits ---------------------------------
    def effective_kill_probability(self) -> float:
        return min(1.0, self.base_kill_probability * self._efficacy_factor())

    def effective_delay(self) -> float:
        return self.response_delay * (1.0 + self.delay_atp_sensitivity
                                      * self._starvation()) / self.memory_factor

    def effective_false_negative_rate(self) -> float:
        fn = 1.0 - (1.0 - self.false_negative_rate) * min(1.0, self._efficacy_factor())
        fn *= (1.0 + self.fn_atp_sensitivity * self._starvation() * 0.25)
        return min(0.999, fn)

    def effective_false_positive_rate(self) -> float:
        fp = self.false_positive_rate * (1.0 + self.fp_atp_sensitivity
                                         * self._starvation())
        return min(0.999, fp)

    def effective_threshold(self) -> float:
        """Starved layers cannot afford tight discrimination: threshold drifts up."""
        return self.detection_threshold * (1.0 + 0.30 * self._starvation())

    def performance_summary(self) -> Dict[str, float]:
        """Everything `surveillance.py` and `analysis.py` need, in one dict."""
        return {
            "name": self.name,
            "index": float(self.index),
            "allocated_atp": float(self.allocated_atp or 0.0),
            "sufficiency": self.sufficiency(),
            "threshold": self.effective_threshold(),
            "delay": self.effective_delay(),
            "kill_probability": self.effective_kill_probability(),
            "false_positive_rate": self.effective_false_positive_rate(),
            "false_negative_rate": self.effective_false_negative_rate(),
            "detection_novelty": self.detection_novelty,
        }


# ==========================================================================
# 5. ATP allocation result
# ==========================================================================

@dataclass
class ATPAllocation(BaseParameters):
    """Outcome of dividing a fixed ATP budget among n surveillance layers."""

    n_layers: int = 1
    total_budget: float = 0.0
    overhead: float = 0.0
    demands: List[float] = field(default_factory=list)
    allocations: List[float] = field(default_factory=list)
    sufficiency: List[float] = field(default_factory=list)
    surplus: float = 0.0
    starved: bool = False

    def validate(self) -> "ATPAllocation":
        self._require(self.n_layers >= 1, "n_layers must be >= 1")
        self._require(len(self.demands) == self.n_layers,
                      "demand vector length mismatch")
        self._require(len(self.allocations) == self.n_layers,
                      "allocation vector length mismatch")
        return self

    @property
    def consumed(self) -> float:
        """ATP actually spent on surveillance, including coordination overhead."""
        return sum(self.allocations) + self.overhead

    @property
    def utilisation(self) -> float:
        """Fraction of the organismal budget locked up by immune surveillance."""
        if self.total_budget <= 0.0:
            return 0.0
        return min(1.0, self.consumed / self.total_budget)

    @property
    def mean_sufficiency(self) -> float:
        return sum(self.sufficiency) / len(self.sufficiency) if self.sufficiency else 0.0


# ==========================================================================
# 6. Immune system parameters (the ATP economy + layer generation)
# ==========================================================================

@dataclass
class ImmuneParameters(BaseParameters):
    """Structure of the surveillance stack and its energy budget."""

    # budget ---------------------------------------------------------------
    total_atp_budget: float = 100.0
    # Scenario coefficient, not an empirically calibrated universal constant.
    ctl_costimulation_floor: float = 0.50
    # Follow-up (2026-11-21): surface MHC-I fraction above which the NK
    # inhibitory receptor vetoes killing. 0.50 reproduces the A/B/C runs.
    # Scenario coefficient for sensitivity analysis, not a measured value.
    nk_inhibition_threshold: float = 0.50
    coordination_overhead_per_layer: float = 2.50
    crosstalk_coefficient: float = 0.80      # cost of every layer pair
    allocation_mode: str = "proportional"    # proportional | equal | priority
    min_layers: int = 1
    max_layers: int = 8

    # archetypes -----------------------------------------------------------
    ctl_template: LayerParameters = field(
        default_factory=lambda: LayerParameters(
            name="CTL", index=0, signal_channel=CHANNEL_MHC_PEPTIDE,
            detection_threshold=0.35, response_delay=3.00, atp_demand=45.0,
            base_kill_probability=0.85, false_positive_rate=0.0005,
            false_negative_rate=0.200, detection_novelty=1.00,
            scan_rate=1.00, immunopathology_weight=1.00, memory_factor=1.00))
    nk_template: LayerParameters = field(
        default_factory=lambda: LayerParameters(
            name="NK", index=1, signal_channel=CHANNEL_MISSING_SELF,
            detection_threshold=0.28, response_delay=0.50, atp_demand=30.0,
            base_kill_probability=0.55, false_positive_rate=0.0020,
            false_negative_rate=0.350, detection_novelty=0.65,
            scan_rate=1.40, immunopathology_weight=0.85, memory_factor=1.00))

    # extrapolation laws for hypothetical layers NK2 ... NKn ---------------
    novelty_decay: float = 0.55        # non-redundant signal space shrinks fast
    efficacy_decay: float = 0.80       # kill probability decays
    sensitivity_decay: float = 0.85    # true-positive rate decays
    fp_growth: float = 1.35            # false positives grow
    threshold_growth: float = 1.15     # harder to define a clean threshold
    delay_growth: float = 1.05         # slower integration of faint signals
    demand_decay: float = 0.95         # each extra layer is slightly cheaper
    pathology_growth: float = 1.10     # damage per false positive grows

    def validate(self) -> "ImmuneParameters":
        self._require_positive("total_atp_budget")
        self._require_probability("ctl_costimulation_floor")
        self._require_probability("nk_inhibition_threshold")
        self._require_non_negative("coordination_overhead_per_layer")
        self._require_non_negative("crosstalk_coefficient")
        self._require(self.allocation_mode in ("proportional", "equal", "priority"),
                      "allocation_mode must be proportional|equal|priority")
        self._require(1 <= self.min_layers <= self.max_layers,
                      "require 1 <= min_layers <= max_layers")
        self.ctl_template.validate()
        self.nk_template.validate()
        self._require(0.0 < self.novelty_decay <= 1.0, "novelty_decay in (0, 1]")
        self._require(0.0 < self.efficacy_decay <= 1.0, "efficacy_decay in (0, 1]")
        self._require(0.0 < self.sensitivity_decay <= 1.0, "sensitivity_decay in (0, 1]")
        self._require(self.fp_growth >= 1.0, "fp_growth must be >= 1")
        self._require(self.threshold_growth >= 1.0, "threshold_growth must be >= 1")
        self._require(self.delay_growth >= 1.0, "delay_growth must be >= 1")
        self._require(0.0 < self.demand_decay <= 1.0, "demand_decay in (0, 1]")
        self._require(self.pathology_growth >= 1.0, "pathology_growth must be >= 1")
        return self

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ImmuneParameters":
        data = dict(data)
        for key in ("ctl_template", "nk_template"):
            if key in data and isinstance(data[key], dict):
                data[key] = LayerParameters.from_dict(data[key])
        return super(ImmuneParameters, cls).from_dict(data)

    # ---- layer generation ------------------------------------------------
    def _derive_hypothetical(self, index: int) -> LayerParameters:
        """Build layer NK{index} (index >= 2) by extrapolating from NK."""
        step = index - 1                      # NK2 is one step beyond NK
        nk = self.nk_template
        fn = 1.0 - (1.0 - nk.false_negative_rate) * self.sensitivity_decay ** step
        return nk.copy_with(
            name="NK%d" % index,
            index=index,
            signal_channel=channel_name_for_layer(index),
            detection_threshold=nk.detection_threshold * self.threshold_growth ** step,
            response_delay=nk.response_delay * self.delay_growth ** step,
            atp_demand=max(1.0, nk.atp_demand * self.demand_decay ** step),
            base_kill_probability=nk.base_kill_probability * self.efficacy_decay ** step,
            false_positive_rate=min(0.95, nk.false_positive_rate * self.fp_growth ** step),
            false_negative_rate=min(0.999, fn),
            detection_novelty=max(1e-4, nk.detection_novelty * self.novelty_decay ** step),
            immunopathology_weight=nk.immunopathology_weight * self.pathology_growth ** step,
        )

    def layer_templates(self, n_layers: int) -> List[LayerParameters]:
        """Archetypes (no ATP bound) for a stack of depth `n_layers`."""
        if not (self.min_layers <= n_layers <= self.max_layers):
            raise ParameterError(
                "n_layers=%d outside [%d, %d]"
                % (n_layers, self.min_layers, self.max_layers))
        stack = [self.ctl_template.copy_with(index=0)]
        if n_layers >= 2:
            stack.append(self.nk_template.copy_with(index=1))
        for k in range(2, n_layers):
            stack.append(self._derive_hypothetical(k))
        return stack

    # ---- ATP economy -----------------------------------------------------
    def overhead_for(self, n_layers: int) -> float:
        """Linear per-layer cost plus pairwise crosstalk cost."""
        n = float(n_layers)
        return (self.coordination_overhead_per_layer * n
                + self.crosstalk_coefficient * n * (n - 1.0) / 2.0)

    def allocate_atp(self, n_layers: int,
                     templates: Optional[List[LayerParameters]] = None
                     ) -> ATPAllocation:
        """Split the fixed budget across the stack. This is the core trade-off."""
        templates = templates if templates is not None else self.layer_templates(n_layers)
        demands = [t.atp_demand for t in templates]
        overhead = self.overhead_for(n_layers)
        available = max(0.0, self.total_atp_budget - overhead)
        total_demand = sum(demands)

        if total_demand <= available:                       # budget suffices
            allocations = list(demands)
            surplus = available - total_demand
            starved = False
        elif self.allocation_mode == "equal":
            share = available / n_layers
            allocations = [min(d, share) for d in demands]
            leftover = available - sum(allocations)
            if leftover > 0.0:                              # redistribute
                hungry = [i for i, d in enumerate(demands)
                          if allocations[i] < d]
                for i in hungry:
                    allocations[i] += leftover / len(hungry)
            surplus, starved = 0.0, True
        elif self.allocation_mode == "priority":
            allocations, remaining = [], available
            for d in demands:                               # CTL first, then NK, ...
                take = min(d, remaining)
                allocations.append(take)
                remaining -= take
            surplus, starved = 0.0, True
        else:                                               # proportional
            ratio = available / total_demand if total_demand > 0 else 0.0
            allocations = [d * ratio for d in demands]
            surplus, starved = 0.0, True

        sufficiency = [
            min(t.max_sufficiency, a / d) if d > 0 else 0.0
            for a, d, t in zip(allocations, demands, templates)]

        return ATPAllocation(
            n_layers=n_layers, total_budget=self.total_atp_budget,
            overhead=overhead, demands=demands, allocations=allocations,
            sufficiency=sufficiency, surplus=surplus, starved=starved).validate()

    def realized_layers(self, n_layers: int
                        ) -> Tuple[List[LayerParameters], ATPAllocation]:
        """Primary entry point for `surveillance.ImmuneSystem`."""
        templates = self.layer_templates(n_layers)
        allocation = self.allocate_atp(n_layers, templates)
        realized = [t.realize(a) for t, a in zip(templates, allocation.allocations)]
        return realized, allocation

    def effective_coverage(self, n_layers: int) -> float:
        """Union of non-redundant signal space covered by a stack of depth n.

        Uses an inclusion-style product so that coverage saturates below 1.0 —
        the mathematical origin of diminishing returns.
        """
        uncovered = 1.0
        for layer in self.layer_templates(n_layers):
            uncovered *= (1.0 - layer.detection_novelty
                          * (1.0 - layer.false_negative_rate))
        return 1.0 - uncovered


# ==========================================================================
# 7. Virus, cell, environment
# ==========================================================================

@dataclass
class VirusParameters(BaseParameters):
    """Within-host viral dynamics, including MHC-I evasion."""

    initial_dose: float = 10.0            # free virions at t = 0
    infectivity: float = 0.35             # per virion per susceptible cell per day
    eclipse_period: float = 0.50          # days before a cell becomes productive
    replication_rate: float = 1.20        # intracellular growth per day
    burst_size: float = 50.0              # virions released on lysis
    lysis_load: float = 1.00              # intracellular load triggering lysis
    virion_decay: float = 1.00            # free-virion clearance per day
    cytopathic_death_rate: float = 0.25   # per day, infected cells die anyway
    mhc_downregulation_rate: float = 0.80 # per day, drives NK "missing self"
    mhc_downregulation_max: float = 0.90  # asymptotic suppression
    # Independent loss of activating-ligand availability, normalized to the
    # corresponding infected-cell phenotype without this viral evasion.
    nk_ligand_downregulation_rate: float = 0.80
    nk_ligand_downregulation_max: float = 0.90
    stress_induction_rate: float = 0.90   # drives hypothetical stress ligands
    mutation_rate: float = 0.00           # reserved; antigenic drift extension
    extinction_threshold: float = 1e-3    # below this the virus counts as cleared

    def validate(self) -> "VirusParameters":
        for name in ("initial_dose", "eclipse_period", "mutation_rate"):
            self._require_non_negative(name)
        for name in ("infectivity", "replication_rate", "burst_size",
                     "lysis_load", "virion_decay", "extinction_threshold"):
            self._require_positive(name)
        self._require_non_negative("cytopathic_death_rate")
        self._require_non_negative("mhc_downregulation_rate")
        self._require_probability("mhc_downregulation_max")
        self._require_non_negative("nk_ligand_downregulation_rate")
        self._require_probability("nk_ligand_downregulation_max")
        self._require_non_negative("stress_induction_rate")
        return self

    def basic_reproduction_number(self, n_cells: int) -> float:
        """R0 for the well-mixed within-host model (diagnostic only)."""
        death = self.cytopathic_death_rate + 1.0 / max(self.lysis_load
                                                       / self.replication_rate, 1e-6)
        return (self.infectivity * n_cells * self.burst_size) / (self.virion_decay * death)


@dataclass
class CellParameters(BaseParameters):
    """Host tissue: population size, turnover and repair."""

    n_cells: int = 1000
    mhc_baseline: float = 1.00
    natural_death_rate: float = 0.005     # per day
    regeneration_rate: float = 0.080      # per day, toward carrying capacity
    carrying_capacity: float = 1000.0
    lethal_tissue_loss: float = 0.60      # host dies above this cumulative loss
    apoptosis_efficiency: float = 0.95    # P(killed cell is cleared without spread)
    baseline_stress: float = 0.02         # healthy-cell stress-ligand leak

    def validate(self) -> "CellParameters":
        self._require(self.n_cells >= 10, "n_cells must be >= 10")
        self._require_positive("mhc_baseline")
        self._require_non_negative("natural_death_rate")
        self._require_non_negative("regeneration_rate")
        self._require_positive("carrying_capacity")
        self._require(0.0 < self.lethal_tissue_loss <= 1.0,
                      "lethal_tissue_loss in (0, 1]")
        self._require_probability("apoptosis_efficiency")
        self._require_probability("baseline_stress")
        return self


@dataclass
class EnvironmentParameters(BaseParameters):
    """Ecology of the host: challenge schedule and extrinsic hazards."""

    infection_times: List[float] = field(default_factory=lambda: [0.0])
    challenge_scaling: float = 1.00       # dose multiplier per challenge
    stochastic: bool = True
    well_mixed: bool = True
    background_hazard: float = 0.001      # per day, unrelated mortality
    resource_recovery_rate: float = 0.25  # ATP pool relaxation per day

    def validate(self) -> "EnvironmentParameters":
        self._require(len(self.infection_times) >= 1,
                      "at least one infection time is required")
        self._require(all(t >= 0.0 for t in self.infection_times),
                      "infection times must be >= 0")
        self._require_positive("challenge_scaling")
        self._require_non_negative("background_hazard")
        self._require_non_negative("resource_recovery_rate")
        return self


# ==========================================================================
# 8. Simulation, fitness, evolution
# ==========================================================================

@dataclass
class SimulationParameters(BaseParameters):
    """Numerical integration and replication control."""

    dt: float = 0.05
    t_max: float = 30.0
    n_replicates: int = 12
    seed: int = 20260806
    record_every: int = 4
    clearance_tolerance: float = 1e-3
    stop_on_clearance: bool = False
    stop_on_death: bool = True

    def validate(self) -> "SimulationParameters":
        self._require_positive("dt")
        self._require_positive("t_max")
        self._require(self.dt < self.t_max, "dt must be smaller than t_max")
        self._require(self.n_replicates >= 1, "n_replicates must be >= 1")
        self._require(self.record_every >= 1, "record_every must be >= 1")
        self._require_positive("clearance_tolerance")
        return self

    @property
    def n_steps(self) -> int:
        return int(math.ceil(self.t_max / self.dt))

    def derive_seed(self, *tags: int) -> int:
        """Deterministic child seed, so every replicate is reproducible."""
        value = self.seed & 0x7FFFFFFF
        for tag in tags:
            value = (value * 1_000_003 + int(tag) * 2_654_435_761) & 0x7FFFFFFF
        return value


@dataclass
class FitnessParameters(BaseParameters):
    """Weights converting a simulation outcome into Darwinian fitness."""

    w_survival: float = 1.00
    w_clearance: float = 0.35
    w_atp: float = 0.30
    w_immunopathology: float = 0.40
    w_tissue_loss: float = 0.45
    w_layer_cost: float = 0.02
    reference_clearance_time: float = 12.0
    reference_atp: float = 100.0
    # Penalty applied to a replicate in which the virus is never cleared.
    # Kept modest: at 1.0 it swamps every other term, so almost every genome
    # lands on the floor and tournament selection sees no gradient at all.
    failure_penalty: float = 0.25
    # Hard floor on fitness. Deliberately far below the realistic range
    # (roughly -1.0 to +0.1) so that it is NON-BINDING in normal operation and
    # exists only to bound pathological genomes. Negative fitness is fine:
    # `evolution.py` uses tournament selection, which is rank-based and
    # therefore indifferent to sign or scale.
    min_fitness: float = -5.0

    def validate(self) -> "FitnessParameters":
        for f_ in fields(self):
            if f_.name.startswith("w_"):
                self._require_non_negative(f_.name)
        self._require_positive("reference_clearance_time")
        self._require_positive("reference_atp")
        self._require_non_negative("failure_penalty")
        return self

    def total_weight(self) -> float:
        return sum(getattr(self, f_.name) for f_ in fields(self)
                   if f_.name.startswith("w_"))


@dataclass
class EvolutionParameters(BaseParameters):
    """Genetic-algorithm control. `n_layers` is itself an evolvable gene."""

    population_size: int = 60
    generations: int = 40
    elitism: int = 2
    tournament_size: int = 3
    crossover_rate: float = 0.60
    mutation_rate: float = 0.20            # per-gene probability
    layer_mutation_rate: float = 0.15      # probability of +-1 layer
    max_layers: int = 8
    min_layers: int = 1
    initial_layer_distribution: List[float] = field(
        default_factory=lambda: [0.30, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.05])
    n_replicates_per_evaluation: int = 8
    fitness_noise_tolerance: float = 0.01
    seed: int = 424242
    gene_specs: List[GeneSpec] = field(default_factory=_default_gene_specs)

    def validate(self) -> "EvolutionParameters":
        self._require(self.population_size >= 4, "population_size must be >= 4")
        self._require(self.generations >= 1, "generations must be >= 1")
        self._require(0 <= self.elitism < self.population_size,
                      "elitism must be < population_size")
        self._require(2 <= self.tournament_size <= self.population_size,
                      "tournament_size must lie in [2, population_size]")
        self._require_probability("crossover_rate")
        self._require_probability("mutation_rate")
        self._require_probability("layer_mutation_rate")
        self._require(1 <= self.min_layers <= self.max_layers,
                      "require 1 <= min_layers <= max_layers")
        self._require(len(self.initial_layer_distribution) >= self.max_layers,
                      "initial_layer_distribution must cover max_layers")
        self._require(sum(self.initial_layer_distribution) > 0,
                      "initial_layer_distribution must be positive")
        self._require(self.n_replicates_per_evaluation >= 1,
                      "n_replicates_per_evaluation must be >= 1")
        for spec in self.gene_specs:
            spec.validate()
        return self

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvolutionParameters":
        data = dict(data)
        if "gene_specs" in data:
            data["gene_specs"] = [
                GeneSpec.from_dict(g) if isinstance(g, dict) else g
                for g in data["gene_specs"]]
        return super(EvolutionParameters, cls).from_dict(data)

    def layer_prior(self) -> List[float]:
        """Normalised initial distribution over stack depths min..max."""
        window = self.initial_layer_distribution[
            self.min_layers - 1:self.max_layers]
        total = sum(window)
        return [w / total for w in window]

    def layer_genes(self) -> List[GeneSpec]:
        return [g for g in self.gene_specs if g.scope == "layer"]

    def global_genes(self) -> List[GeneSpec]:
        return [g for g in self.gene_specs if g.scope == "global"]


# ==========================================================================
# 9. Analysis and visualization
# ==========================================================================

@dataclass
class AnalysisParameters(BaseParameters):
    """Post-hoc statistics, sweeps and sensitivity analysis."""

    layer_sweep: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8])
    sweep_replicates: int = 24
    confidence_level: float = 0.95
    bootstrap_samples: int = 1000
    sensitivity_parameters: List[str] = field(default_factory=lambda: [
        "immune.total_atp_budget",
        "immune.crosstalk_coefficient",
        "immune.coordination_overhead_per_layer",
        "immune.novelty_decay",
        "immune.efficacy_decay",
        "virus.replication_rate",
        "virus.mhc_downregulation_rate",
        "fitness.w_immunopathology",
    ])
    sensitivity_span: float = 0.40       # +-40 % around the default value
    sensitivity_points: int = 9
    output_directory: str = "results"

    def validate(self) -> "AnalysisParameters":
        self._require(len(self.layer_sweep) >= 1, "layer_sweep must not be empty")
        self._require(all(n >= 1 for n in self.layer_sweep),
                      "layer_sweep entries must be >= 1")
        self._require(self.sweep_replicates >= 1, "sweep_replicates must be >= 1")
        self._require(0.5 < self.confidence_level < 1.0,
                      "confidence_level must lie in (0.5, 1)")
        self._require(self.bootstrap_samples >= 100,
                      "bootstrap_samples must be >= 100")
        self._require(0.0 < self.sensitivity_span < 1.0,
                      "sensitivity_span must lie in (0, 1)")
        self._require(self.sensitivity_points >= 3,
                      "sensitivity_points must be >= 3")
        return self

    def sensitivity_multipliers(self) -> List[float]:
        lo, hi = 1.0 - self.sensitivity_span, 1.0 + self.sensitivity_span
        step = (hi - lo) / (self.sensitivity_points - 1)
        return [lo + i * step for i in range(self.sensitivity_points)]


@dataclass
class VisualizationParameters(BaseParameters):
    """Publication-quality figure settings consumed by `visualization.py`."""

    style: str = "seaborn-v0_8-whitegrid"
    dpi: int = 300
    figure_width: float = 7.2            # inches, single-column journal figure
    figure_height: float = 4.8
    font_family: str = "DejaVu Sans"
    font_size: float = 10.0
    title_size: float = 12.0
    line_width: float = 1.8
    palette: List[str] = field(default_factory=lambda: [
        "#1b3a6b", "#c8102e", "#2e8b57", "#e08214",
        "#6a51a3", "#00868b", "#8b6914", "#4d4d4d"])
    save_formats: List[str] = field(default_factory=lambda: ["png", "pdf"])
    output_directory: str = "figures"
    show: bool = False
    grid_alpha: float = 0.30
    error_style: str = "band"            # band | bar

    def validate(self) -> "VisualizationParameters":
        self._require(self.dpi >= 72, "dpi must be >= 72")
        self._require_positive("figure_width")
        self._require_positive("figure_height")
        self._require_positive("font_size")
        self._require_positive("line_width")
        self._require(len(self.palette) >= 3, "palette needs >= 3 colours")
        self._require(len(self.save_formats) >= 1, "need >= 1 save format")
        self._require(self.error_style in ("band", "bar"),
                      "error_style must be 'band' or 'bar'")
        return self

    def figsize(self, scale: float = 1.0) -> Tuple[float, float]:
        return (self.figure_width * scale, self.figure_height * scale)

    def color(self, index: int) -> str:
        return self.palette[index % len(self.palette)]


# ==========================================================================
# 10. Master container
# ==========================================================================

@dataclass
class ParameterSet(BaseParameters):
    """Aggregate configuration passed to `Environment`, `Simulation`, etc."""

    signals: SignalParameters = field(default_factory=SignalParameters)
    immune: ImmuneParameters = field(default_factory=ImmuneParameters)
    virus: VirusParameters = field(default_factory=VirusParameters)
    cells: CellParameters = field(default_factory=CellParameters)
    environment: EnvironmentParameters = field(default_factory=EnvironmentParameters)
    simulation: SimulationParameters = field(default_factory=SimulationParameters)
    fitness: FitnessParameters = field(default_factory=FitnessParameters)
    evolution: EvolutionParameters = field(default_factory=EvolutionParameters)
    analysis: AnalysisParameters = field(default_factory=AnalysisParameters)
    visualization: VisualizationParameters = field(default_factory=VisualizationParameters)
    label: str = "default"

    _SUBTYPES = {
        "signals": SignalParameters,
        "immune": ImmuneParameters,
        "virus": VirusParameters,
        "cells": CellParameters,
        "environment": EnvironmentParameters,
        "simulation": SimulationParameters,
        "fitness": FitnessParameters,
        "evolution": EvolutionParameters,
        "analysis": AnalysisParameters,
        "visualization": VisualizationParameters,
    }

    # ---- construction ----------------------------------------------------
    @classmethod
    def default(cls) -> "ParameterSet":
        return cls().validate()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParameterSet":
        data = dict(data)
        for key, subtype in cls._SUBTYPES.items():
            if key in data and isinstance(data[key], dict):
                data[key] = subtype.from_dict(data[key])
        return super(ParameterSet, cls).from_dict(data)

    @classmethod
    def preset(cls, name: str) -> "ParameterSet":
        if name not in PRESETS:
            raise ParameterError(
                "unknown preset '%s' (available: %s)" % (name, sorted(PRESETS)))
        return PRESETS[name]()

    # ---- validation ------------------------------------------------------
    def validate(self) -> "ParameterSet":
        for key in self._SUBTYPES:
            getattr(self, key).validate()
        self._require(self.evolution.max_layers <= self.immune.max_layers,
                      "evolution.max_layers exceeds immune.max_layers")
        self._require(self.evolution.min_layers >= self.immune.min_layers,
                      "evolution.min_layers below immune.min_layers")
        self._require(max(self.analysis.layer_sweep) <= self.immune.max_layers,
                      "analysis.layer_sweep exceeds immune.max_layers")
        self._require(self.cells.carrying_capacity >= self.cells.n_cells,
                      "carrying_capacity must be >= n_cells")
        self._require(max(self.environment.infection_times) < self.simulation.t_max,
                      "an infection is scheduled after t_max")
        self._require(self.simulation.dt <= 0.5 / max(
            self.virus.replication_rate, self.virus.virion_decay, 1e-9),
            "dt is too large for numerical stability given viral rates")
        return self

    # ---- dotted-path access (used by SensitivityAnalyzer) ----------------
    def get_path(self, path: str) -> Any:
        obj: Any = self
        for part in path.split("."):
            if not hasattr(obj, part):
                raise ParameterError("invalid parameter path '%s'" % path)
            obj = getattr(obj, part)
        return obj

    def with_path(self, path: str, value: Any) -> "ParameterSet":
        """Return a deep copy with one dotted-path parameter replaced."""
        clone = copy.deepcopy(self)
        parts = path.split(".")
        obj: Any = clone
        for part in parts[:-1]:
            if not hasattr(obj, part):
                raise ParameterError("invalid parameter path '%s'" % path)
            obj = getattr(obj, part)
        if not hasattr(obj, parts[-1]):
            raise ParameterError("invalid parameter path '%s'" % path)
        setattr(obj, parts[-1], value)
        return clone.validate()

    def scaled_path(self, path: str, multiplier: float) -> "ParameterSet":
        """Return a copy with a numeric parameter multiplied (sensitivity sweeps)."""
        current = self.get_path(path)
        if not isinstance(current, (int, float)) or isinstance(current, bool):
            raise ParameterError("'%s' is not a scalable numeric parameter" % path)
        return self.with_path(path, type(current)(current * multiplier))

    # ---- persistence -----------------------------------------------------
    def save(self, path: str) -> str:
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
        return path

    @classmethod
    def load(cls, path: str) -> "ParameterSet":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    # ---- convenience for downstream modules ------------------------------
    def realized_layers(self, n_layers: int
                        ) -> Tuple[List[LayerParameters], ATPAllocation]:
        return self.immune.realized_layers(n_layers)

    def atp_table(self, depths: Optional[List[int]] = None
                  ) -> List[Dict[str, float]]:
        """Diagnostic table of the ATP economy across stack depths."""
        depths = depths or list(range(self.immune.min_layers,
                                      self.immune.max_layers + 1))
        rows: List[Dict[str, float]] = []
        for n in depths:
            layers, alloc = self.realized_layers(n)
            rows.append({
                "n_layers": n,
                "overhead": alloc.overhead,
                "demand": sum(alloc.demands),
                "allocated": sum(alloc.allocations),
                "surplus": alloc.surplus,
                "mean_sufficiency": alloc.mean_sufficiency,
                "utilisation": alloc.utilisation,
                "coverage": self.immune.effective_coverage(n),
                "mean_kill": sum(l.effective_kill_probability() for l in layers) / n,
                "mean_delay": sum(l.effective_delay() for l in layers) / n,
                "total_false_positive": sum(
                    l.effective_false_positive_rate() * l.immunopathology_weight
                    for l in layers),
            })
        return rows

    def summary(self) -> str:
        lines = [
            "ParameterSet '%s'" % self.label,
            "  ATP budget            : %.1f units" % self.immune.total_atp_budget,
            "  layer range           : %d - %d" % (self.immune.min_layers,
                                                   self.immune.max_layers),
            "  tissue                : %d cells" % self.cells.n_cells,
            "  virus R0 (diagnostic) : %.2f" % self.virus.basic_reproduction_number(
                self.cells.n_cells),
            "  horizon               : %.1f days, dt = %.3f (%d steps)" % (
                self.simulation.t_max, self.simulation.dt, self.simulation.n_steps),
            "  GA                    : %d individuals x %d generations" % (
                self.evolution.population_size, self.evolution.generations),
        ]
        return "\n".join(lines)


# ==========================================================================
# 11. Presets
# ==========================================================================

def _preset_default() -> ParameterSet:
    return ParameterSet.default()


def _preset_fast() -> ParameterSet:
    """Small, quick configuration for smoke tests and CI."""
    base = ParameterSet.default()
    base.label = "fast"
    base.cells = base.cells.copy_with(n_cells=250, carrying_capacity=250.0)
    base.simulation = base.simulation.copy_with(
        dt=0.10, t_max=20.0, n_replicates=4)
    base.evolution = base.evolution.copy_with(
        population_size=20, generations=8, tournament_size=3,
        n_replicates_per_evaluation=3)
    base.analysis = base.analysis.copy_with(
        sweep_replicates=6, bootstrap_samples=200, sensitivity_points=5,
        sensitivity_parameters=["immune.total_atp_budget",
                                "immune.crosstalk_coefficient"])
    return base.validate()


def _preset_publication() -> ParameterSet:
    """Large replication for final figures."""
    base = ParameterSet.default()
    base.label = "publication"
    base.simulation = base.simulation.copy_with(n_replicates=40)
    base.evolution = base.evolution.copy_with(
        population_size=120, generations=80, n_replicates_per_evaluation=16)
    base.analysis = base.analysis.copy_with(
        sweep_replicates=100, bootstrap_samples=5000, sensitivity_points=13)
    return base.validate()


def _preset_energy_rich() -> ParameterSet:
    """Counterfactual world with abundant ATP: does the optimum deepen?"""
    base = ParameterSet.default()
    base.label = "energy_rich"
    base.immune = base.immune.copy_with(
        total_atp_budget=400.0, crosstalk_coefficient=0.20)
    return base.validate()


def _preset_energy_poor() -> ParameterSet:
    """Counterfactual world with scarce ATP: does the optimum collapse to CTL?"""
    base = ParameterSet.default()
    base.label = "energy_poor"
    base.immune = base.immune.copy_with(
        total_atp_budget=60.0, crosstalk_coefficient=1.40)
    return base.validate()


def _preset_evasive_virus() -> ParameterSet:
    """Strong MHC-I downregulation: the selective regime that favours NK."""
    base = ParameterSet.default()
    base.label = "evasive_virus"
    base.virus = base.virus.copy_with(
        mhc_downregulation_rate=1.60, mhc_downregulation_max=0.98,
        replication_rate=1.60)
    return base.validate()


def _preset_no_evasion() -> ParameterSet:
    """Virus that never hides from CTL: NK should lose its advantage."""
    base = ParameterSet.default()
    base.label = "no_evasion"
    base.virus = base.virus.copy_with(
        mhc_downregulation_rate=0.02, mhc_downregulation_max=0.05)
    return base.validate()


def _preset_mhc_suppression_067() -> ParameterSet:
    """Sensitivity scenario with asymptotic MHC-I suppression set to 0.67.

    This coefficient is a selected model assumption, not a universal empirical
    upper bound. Other rates and independent NK-ligand evasion are unchanged.
    ParameterSet.default() retains its original 0.90 suppression coefficient.
    """
    base = ParameterSet.default()
    base.label = "mhc_suppression_067"
    base.virus = base.virus.copy_with(mhc_downregulation_max=0.67)
    return base.validate()


PRESETS = {
    "default": _preset_default,
    "fast": _preset_fast,
    "publication": _preset_publication,
    "energy_rich": _preset_energy_rich,
    "energy_poor": _preset_energy_poor,
    "evasive_virus": _preset_evasive_virus,
    "no_evasion": _preset_no_evasion,
    "mhc_suppression_067": _preset_mhc_suppression_067,
}


# ==========================================================================
# 12. Self-test / demonstration
# ==========================================================================

class _SelfTest:
    """Executable verification that this module is internally consistent."""

    def __init__(self) -> None:
        self.params = ParameterSet.default()
        self.failures: List[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    def run(self) -> bool:
        p = self.params

        # 1. all presets validate
        for name, builder in PRESETS.items():
            try:
                builder()
            except ParameterError as exc:
                self.failures.append("preset '%s' invalid: %s" % (name, exc))

        # 2. JSON round trip is lossless
        restored = ParameterSet.from_dict(json.loads(json.dumps(p.to_dict())))
        self.check(restored.to_dict() == p.to_dict(), "JSON round trip lost data")

        # 3. ATP conservation and monotone starvation
        prev_suff = None
        for n in range(1, p.immune.max_layers + 1):
            _, alloc = p.realized_layers(n)
            self.check(alloc.consumed <= p.immune.total_atp_budget + 1e-9,
                       "ATP overspent at n=%d" % n)
            if prev_suff is not None:
                self.check(alloc.mean_sufficiency <= prev_suff + 1e-9,
                           "sufficiency not monotone at n=%d" % n)
            prev_suff = alloc.mean_sufficiency

        # 4. novelty and coverage behave as designed
        layers = p.immune.layer_templates(p.immune.max_layers)
        for a, b in zip(layers[1:], layers[2:]):
            self.check(b.detection_novelty < a.detection_novelty,
                       "novelty must decay with depth")
        cov = [p.immune.effective_coverage(n)
               for n in range(1, p.immune.max_layers + 1)]
        self.check(all(y >= x - 1e-12 for x, y in zip(cov, cov[1:])),
                   "coverage must be non-decreasing")
        self.check(cov[-1] < 1.0, "coverage must saturate below 1")

        # 5. realisation semantics
        ctl = p.immune.ctl_template
        self.check(abs(ctl.realize(ctl.atp_demand).effective_kill_probability()
                       - ctl.base_kill_probability) < 1e-9,
                   "s = 1 must reproduce the base kill probability")
        starved = ctl.realize(ctl.atp_demand * 0.4)
        self.check(starved.effective_kill_probability() < ctl.base_kill_probability,
                   "starvation must reduce killing")
        self.check(starved.effective_delay() > ctl.response_delay,
                   "starvation must inflate delay")
        self.check(starved.effective_false_positive_rate() > ctl.false_positive_rate,
                   "starvation must inflate false positives")

        # 6. dotted-path editing
        scaled = p.scaled_path("immune.total_atp_budget", 2.0)
        self.check(abs(scaled.immune.total_atp_budget
                       - 2.0 * p.immune.total_atp_budget) < 1e-9,
                   "scaled_path failed")
        self.check(p.immune.total_atp_budget == 100.0,
                   "scaled_path mutated the original")

        # 7. signal channels line up with layers
        for n in (1, 2, 5):
            chans = p.signals.channels_for(n)
            tmpl = p.immune.layer_templates(n)
            self.check([c.name for c in chans] == [t.signal_channel for t in tmpl],
                       "signal channels and layers disagree at n=%d" % n)

        return not self.failures


def _print_atp_table(params: ParameterSet) -> None:
    header = ("  n   overhead   demand  allocated   surplus   suff   "
              "cover  kill   delay   FP-load")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for row in params.atp_table():
        print("  %d   %8.2f %8.2f %10.2f %9.2f  %5.2f  %5.3f %5.3f  %5.2f  %7.3f"
              % (row["n_layers"], row["overhead"], row["demand"], row["allocated"],
                 row["surplus"], row["mean_sufficiency"], row["coverage"],
                 row["mean_kill"], row["mean_delay"], row["total_false_positive"]))


def _print_layer_table(params: ParameterSet, n_layers: int) -> None:
    layers, alloc = params.realized_layers(n_layers)
    print("  layer   ATP    s     thresh   delay    kill     FP      FN    novelty")
    print("  " + "-" * 74)
    for layer in layers:
        s = layer.performance_summary()
        print("  %-6s %5.1f  %4.2f  %6.3f  %6.2f  %6.3f  %6.3f  %6.3f  %6.4f"
              % (layer.name, s["allocated_atp"], s["sufficiency"], s["threshold"],
                 s["delay"], s["kill_probability"], s["false_positive_rate"],
                 s["false_negative_rate"], s["detection_novelty"]))
    print("  overhead = %.2f, budget utilisation = %.1f %%"
          % (alloc.overhead, 100.0 * alloc.utilisation))


def main() -> int:
    params = ParameterSet.default()
    print("=" * 78)
    print("parameters.py  --  antiviral surveillance-depth evolution model")
    print("=" * 78)
    print(params.summary())

    print("\nATP economy across stack depths (fixed budget = %.0f units)"
          % params.immune.total_atp_budget)
    _print_atp_table(params)

    for depth in (1, 2, 4):
        print("\nRealised layers at n = %d:" % depth)
        _print_layer_table(params, depth)

    print("\nAvailable presets: %s" % ", ".join(sorted(PRESETS)))

    tester = _SelfTest()
    ok = tester.run()
    print("\nSelf-test: %s" % ("PASSED" if ok else "FAILED"))
    for failure in tester.failures:
        print("  ! %s" % failure)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
