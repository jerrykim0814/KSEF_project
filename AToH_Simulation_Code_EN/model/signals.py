"""
signals.py
==========

The *observable* layer of the model: what a surveillance cell can actually see
when it inspects a host cell.

Biological framing
------------------
A surveillance layer never observes "infection". It observes a noisy molecular
proxy. Three kinds of proxy exist in this model, and they are the reason the
answer to the project question is `2` and not `n`:

    kind            layer   biology
    --------------  ------  ------------------------------------------------
    ANTIGEN         CTL     MHC-I-presented viral peptide. High amplitude,
                            low noise, but *maximally evadable* — the virus
                            simply downregulates MHC-I.
    MISSING_SELF    NK      Absence of surface MHC-I. This channel is
                            **driven by the very evasion that blinds CTL**,
                            which is precisely why NK is the one genuinely
                            complementary second layer.
    STRESS          NK2..n  Hypothetical additional stress-ligand channels.
                            Each is fainter, noisier and leakier on healthy
                            cells than the last, so its discriminability
                            (d-prime) collapses geometrically with depth.

The second layer is therefore *anti-correlated* with the first — it succeeds
exactly where the first fails. Layers 3, 4, 5 ... are merely fainter copies of
layer 2's information and add discriminability that decays toward zero while
their false-positive load grows. `signals.py` produces that asymmetry
mechanistically; it is not asserted anywhere by hand.

Frozen decisions established by this file
-----------------------------------------
D1. **All stochasticity in the project uses `numpy.random.Generator`.**
    Every downstream module receives an `rng` object and calls
    `rng.normal`, `rng.random`, `rng.binomial`. Seeds come exclusively from
    `SimulationParameters.derive_seed(...)`. No module ever calls
    `numpy.random.*` at module level.

D2. **Tissue state is vectorised, one NumPy array per quantity.**
    A `SignalField` holds one channel across the *whole tissue*
    (shape `(n_cells,)`), not one cell. Cells are indexed positions in these
    arrays. This keeps a full GA run (population x replicates x steps x cells)
    computationally feasible.

D3. **Signal drives arriving from `cell.py` are already normalised to [0, 1].**
    `signals.py` never sees viral titres, ATP or virus parameters, so it stays
    decoupled from `virus.py` entirely.

Division of labour with `surveillance.py`
-----------------------------------------
`signals.py` supplies the *mechanistic* detection probability from signal
amplitude, noise and threshold (`SignalEnvironment.detection_probability`).
`surveillance.py` then composes that with the layer's *phenomenological*
`false_positive_rate` / `false_negative_rate` from `LayerParameters`, which
represent everything not modelled here (synapse failure, trafficking, tolerance
checkpoints). The two are combined multiplicatively, never added, so there is
no double counting:

    P(engage | infected) = P_detect(signal) * (1 - false_negative_rate)
    P(engage | healthy)  = P_detect(noise)  + false_positive_rate
                           - P_detect(noise) * false_positive_rate

Run directly for a self-test and a discriminability report:

    $ python signals.py
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from parameters import (
    CHANNEL_MHC_PEPTIDE,
    CHANNEL_MISSING_SELF,
    ParameterError,
    SignalChannelParameters,
    SignalParameters,
)

__all__ = [
    "SignalError",
    "TissueSignalState",
    "SignalChannel",
    "SignalField",
    "SignalEnvironment",
    "normal_cdf",
    "EARLY_DRIVE_LOAD",
]


# ==========================================================================
# 0. Numerics
# ==========================================================================

def normal_cdf(x: np.ndarray) -> np.ndarray:
    """Vectorised standard-normal CDF.

    Uses the Waissi-Rossin tanh approximation (max abs error < 5e-5), which is
    accurate far beyond the precision of the biology and avoids a SciPy
    dependency while remaining fully vectorised.
    """
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.tanh(0.7988 * x * (1.0 + 0.04417 * x * x)))


#: Normalised intracellular load above which viral protein synthesis - and
#: therefore antigen presentation - runs at full rate. Below it the drive scales
#: linearly. Mirrors `cell.Tissue.IMMEDIATE_EARLY_LOAD`: an infected cell
#: presents peptide as soon as it translates viral protein, long before peak
#: load. Without this saturation the antigen signal never reaches the CTL
#: threshold, because a cell spends only ~18 % of its infected life above half
#: load.
EARLY_DRIVE_LOAD = 0.10


class SignalError(RuntimeError):
    """Raised on misuse of the signal layer (shape or lifecycle errors)."""


# ==========================================================================
# 1. Tissue state carrier (filled by cell.py, read by signals.py)
# ==========================================================================

class TissueSignalState:
    """Normalised per-cell quantities that drive signal production.

    Every array has shape ``(n_cells,)``. `cell.Tissue.signal_state()` builds
    one of these each step; `signals.py` never mutates it.

    Parameters
    ----------
    viral_load
        Intracellular viral load normalised to the lysis threshold, in [0, 1].
    mhc_fraction
        Surface MHC-I remaining as a fraction of the healthy baseline, [0, 1].
        Falls as the virus downregulates antigen presentation.
    stress_level
        Generic infection-induced stress-ligand induction, in [0, 1].
    alive, infected
        Boolean masks.
    """

    __slots__ = ("viral_load", "mhc_fraction", "stress_level",
                 "alive", "infected", "n_cells")

    def __init__(self,
                 viral_load: np.ndarray,
                 mhc_fraction: np.ndarray,
                 stress_level: np.ndarray,
                 alive: np.ndarray,
                 infected: np.ndarray) -> None:
        self.viral_load = np.asarray(viral_load, dtype=float)
        self.mhc_fraction = np.asarray(mhc_fraction, dtype=float)
        self.stress_level = np.asarray(stress_level, dtype=float)
        self.alive = np.asarray(alive, dtype=bool)
        self.infected = np.asarray(infected, dtype=bool)
        self.n_cells = int(self.viral_load.size)
        self.validate()

    def validate(self) -> "TissueSignalState":
        shapes = {a.shape for a in (self.viral_load, self.mhc_fraction,
                                    self.stress_level, self.alive, self.infected)}
        if len(shapes) != 1:
            raise SignalError("TissueSignalState arrays have mismatched shapes: %s"
                              % sorted(str(s) for s in shapes))
        if self.viral_load.ndim != 1:
            raise SignalError("TissueSignalState arrays must be 1-D")
        return self

    @classmethod
    def healthy(cls, n_cells: int, baseline_stress: float = 0.0
                ) -> "TissueSignalState":
        """Uninfected reference tissue, used for calibration and self-tests."""
        zeros = np.zeros(n_cells, dtype=float)
        return cls(viral_load=zeros.copy(),
                   mhc_fraction=np.ones(n_cells, dtype=float),
                   stress_level=np.full(n_cells, float(baseline_stress)),
                   alive=np.ones(n_cells, dtype=bool),
                   infected=np.zeros(n_cells, dtype=bool))

    def evasion(self) -> np.ndarray:
        """Degree of virus-driven surface manipulation, in [0, 1].

        Modelled as MHC-I loss. Real viruses that downregulate MHC-I also shed
        or retain stress ligands (HCMV UL16/UL142, KSHV K5), so this single
        quantity gates *all* channels — each with its own susceptibility.
        """
        return np.clip(1.0 - self.mhc_fraction, 0.0, 1.0)

    def summary(self) -> Dict[str, float]:
        n_alive = int(self.alive.sum())
        n_inf = int((self.infected & self.alive).sum())
        return {"n_cells": float(self.n_cells),
                "n_alive": float(n_alive),
                "n_infected": float(n_inf),
                "mean_viral_load": float(self.viral_load[self.alive].mean())
                if n_alive else 0.0,
                "mean_mhc": float(self.mhc_fraction[self.alive].mean())
                if n_alive else 0.0}

    def __repr__(self) -> str:
        s = self.summary()
        return ("TissueSignalState(n=%d, alive=%d, infected=%d, mean_mhc=%.3f)"
                % (s["n_cells"], s["n_alive"], s["n_infected"], s["mean_mhc"]))


# ==========================================================================
# 2. SignalChannel — the physics of one observable
# ==========================================================================

class SignalChannel:
    """Rate law, evasion response and noise model for one molecular channel.

    Stateless with respect to the tissue: it computes drives and noise scales
    from a `TissueSignalState`, but stores no per-cell values (that is
    `SignalField`'s job).
    """

    KIND_ANTIGEN = "antigen"
    KIND_MISSING_SELF = "missing_self"
    KIND_STRESS = "stress"

    #: Additive noise floor as a fraction of `noise_sd * saturation`. Without
    #: it, a channel reading exactly zero would be noiseless and healthy cells
    #: could never generate a mechanistic false positive.
    ADDITIVE_NOISE_FRACTION = 0.50

    def __init__(self, params: SignalChannelParameters, index: int) -> None:
        self.params = params.clone().validate()
        self.index = int(index)
        if self.index < 0:
            raise SignalError("channel index must be >= 0")
        self.kind = self._infer_kind(self.params.name)

    # ---- identity --------------------------------------------------------
    @staticmethod
    def _infer_kind(name: str) -> str:
        if name == CHANNEL_MHC_PEPTIDE:
            return SignalChannel.KIND_ANTIGEN
        if name == CHANNEL_MISSING_SELF:
            return SignalChannel.KIND_MISSING_SELF
        return SignalChannel.KIND_STRESS

    @property
    def name(self) -> str:
        return self.params.name

    @property
    def saturation(self) -> float:
        return self.params.saturation

    @property
    def baseline(self) -> float:
        return self.params.baseline

    # ---- drive and evasion ----------------------------------------------
    def compute_drive(self, state: TissueSignalState) -> np.ndarray:
        """Per-cell production drive in [0, 1] for this channel.

        ANTIGEN tracks viral protein synthesis, which saturates early.
        Its presentation dependence enters through evasion_factor; applying
        mhc_fraction here again would double-count MHC-I loss.
        MISSING_SELF reads loss of surface MHC-I on living cells. This is a
        surface-signal assumption, not an infection-status recognition oracle.
        The drive alone is not a complete NK killing rule.
        STRESS reads a generic induced ligand independent of presentation.
        """
        if self.kind == self.KIND_ANTIGEN:
            drive = np.minimum(1.0, state.viral_load / EARLY_DRIVE_LOAD)
        elif self.kind == self.KIND_MISSING_SELF:
            drive = np.clip(1.0 - state.mhc_fraction, 0.0, 1.0)
        else:
            drive = state.stress_level
        return np.clip(drive, 0.0, 1.0) * state.alive

    def evasion_factor(self, state: TissueSignalState) -> np.ndarray:
        """Multiplicative suppression of production by viral surface evasion."""
        return np.clip(1.0 - self.params.evasion_susceptibility * state.evasion(),
                       0.0, 1.0)

    def effective_production(self, state: TissueSignalState) -> np.ndarray:
        return (self.params.production_rate
                * self.compute_drive(state)
                * self.evasion_factor(state))

    # ---- dynamics --------------------------------------------------------
    def derivative(self, levels: np.ndarray, state: TissueSignalState) -> np.ndarray:
        """dS/dt = production - decay*(S - baseline).

        The baseline term makes healthy cells relax to a non-zero leak level,
        which is what makes deep channels intrinsically false-positive prone.
        """
        return (self.effective_production(state)
                - self.params.decay_rate * (levels - self.params.baseline))

    def equilibrium(self, drive: float = 1.0, evasion: float = 0.0) -> float:
        """Steady-state level for a constant drive (analytic reference)."""
        production = (self.params.production_rate * drive
                      * max(0.0, 1.0 - self.params.evasion_susceptibility * evasion))
        value = self.params.baseline + production / self.params.decay_rate
        return float(min(self.params.saturation, value))

    # ---- observation -----------------------------------------------------
    def noise_sd(self, levels: np.ndarray) -> np.ndarray:
        """Total observation noise: multiplicative plus an additive floor."""
        multiplicative = self.params.noise_sd * np.abs(levels)
        additive = self.params.noise_sd * self.ADDITIVE_NOISE_FRACTION * self.saturation
        return np.sqrt(multiplicative ** 2 + additive ** 2)

    def observe(self, levels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One noisy realisation of the channel readout."""
        return np.clip(levels + rng.normal(0.0, 1.0, size=levels.shape)
                       * self.noise_sd(levels), 0.0, None)

    def detection_probability(self, levels: np.ndarray,
                              threshold: float) -> np.ndarray:
        """P(observed readout exceeds `threshold`), computed analytically.

        Preferred over sampling `observe()` inside the simulation loop: it is
        cheaper, lower-variance and lets `surveillance.py` fold the layer's
        explicit FP/FN rates in as an independent Bernoulli stage.
        """
        sd = np.maximum(self.noise_sd(levels), 1e-12)
        return normal_cdf((levels - float(threshold)) / sd)

    # ---- discriminability ------------------------------------------------
    def theoretical_d_prime(self, drive: float = 1.0,
                            evasion: float = 0.0) -> float:
        """Signal-detection d' between a fully driven cell and a healthy one.

        d' = (mu_signal - mu_noise) / pooled_sd. This single number is the
        information content of the channel, and its geometric decay with layer
        depth is the reason extra layers stop paying for themselves.
        """
        mu_signal = self.equilibrium(drive=drive, evasion=evasion)
        mu_noise = self.equilibrium(drive=0.0, evasion=evasion)
        sd_signal = float(self.noise_sd(np.array([mu_signal]))[0])
        sd_noise = float(self.noise_sd(np.array([mu_noise]))[0])
        pooled = np.sqrt(0.5 * (sd_signal ** 2 + sd_noise ** 2))
        return float((mu_signal - mu_noise) / max(pooled, 1e-12))

    def report(self) -> Dict[str, Any]:
        return {"index": self.index, "name": self.name, "kind": self.kind,
                "baseline": self.baseline,
                "production_rate": self.params.production_rate,
                "decay_rate": self.params.decay_rate,
                "noise_sd": self.params.noise_sd,
                "evasion_susceptibility": self.params.evasion_susceptibility,
                "equilibrium_driven": self.equilibrium(1.0, 0.0),
                "equilibrium_healthy": self.equilibrium(0.0, 0.0),
                "d_prime": self.theoretical_d_prime(),
                "d_prime_under_evasion": self.theoretical_d_prime(1.0, 0.9)}

    def __repr__(self) -> str:
        return ("SignalChannel(%s, kind=%s, d'=%.2f)"
                % (self.name, self.kind, self.theoretical_d_prime()))


# ==========================================================================
# 3. SignalField — one channel across the whole tissue
# ==========================================================================

class SignalField:
    """State of a single channel over all cells (see frozen decision D2).

    Holds two arrays:

    * ``levels``     - the instantaneous molecular level on each cell.
    * ``integrated`` - an exponential moving average over
      ``SignalParameters.integration_window``. Surveillance layers read the
      *integrated* trace, which is why a transient blip does not trigger a
      response and why noisy deep channels lose amplitude as well as gaining
      variance.
    """

    __slots__ = ("channel", "n_cells", "integration_window", "levels", "integrated")

    def __init__(self, channel: SignalChannel, n_cells: int,
                 integration_window: float) -> None:
        if n_cells < 1:
            raise SignalError("n_cells must be >= 1")
        if integration_window <= 0.0:
            raise SignalError("integration_window must be > 0")
        self.channel = channel
        self.n_cells = int(n_cells)
        self.integration_window = float(integration_window)
        self.levels = np.full(self.n_cells, channel.baseline, dtype=float)
        self.integrated = self.levels.copy()

    # ---- lifecycle -------------------------------------------------------
    def reset(self, selector: Optional[np.ndarray] = None) -> "SignalField":
        """Reset cells to the healthy baseline (used when a cell is replaced).

        `selector` may be a boolean mask OR an integer index array, matching the
        convention of `cell.Tissue._as_indices`. `Tissue.regenerate` returns
        integer indices, so accepting both is required, not a convenience.
        """
        if selector is None:
            self.levels[:] = self.channel.baseline
            self.integrated[:] = self.channel.baseline
            return self
        sel = np.asarray(selector)
        if sel.dtype != bool:
            sel = sel.astype(np.int64, copy=False)
        self.levels[sel] = self.channel.baseline
        self.integrated[sel] = self.channel.baseline
        return self

    def clear_dead(self, alive: np.ndarray) -> "SignalField":
        """Dead cells present no surface signal at all."""
        dead = ~np.asarray(alive, dtype=bool)
        self.levels[dead] = 0.0
        self.integrated[dead] = 0.0
        return self

    # ---- dynamics --------------------------------------------------------
    def update(self, dt: float, state: TissueSignalState) -> "SignalField":
        """Advance one explicit-Euler step and update the integrated trace."""
        if state.n_cells != self.n_cells:
            raise SignalError("state has %d cells, field has %d"
                              % (state.n_cells, self.n_cells))
        self.levels = np.clip(
            self.levels + dt * self.channel.derivative(self.levels, state),
            0.0, self.channel.saturation)
        alpha = min(1.0, dt / self.integration_window)
        self.integrated += alpha * (self.levels - self.integrated)
        self.clear_dead(state.alive)
        return self

    # ---- readout ---------------------------------------------------------
    def observe(self, rng: np.random.Generator, integrated: bool = True
                ) -> np.ndarray:
        source = self.integrated if integrated else self.levels
        return self.channel.observe(source, rng)

    def detection_probability(self, threshold: float, integrated: bool = True
                              ) -> np.ndarray:
        source = self.integrated if integrated else self.levels
        return self.channel.detection_probability(source, threshold)

    def empirical_d_prime(self, state: TissueSignalState) -> float:
        """Realised discriminability between infected and healthy live cells."""
        live = state.alive
        pos = live & state.infected
        neg = live & ~state.infected
        if pos.sum() < 2 or neg.sum() < 2:
            return float("nan")
        mu_p, mu_n = self.integrated[pos].mean(), self.integrated[neg].mean()
        var_p = self.integrated[pos].var() + self.channel.noise_sd(
            self.integrated[pos]).mean() ** 2
        var_n = self.integrated[neg].var() + self.channel.noise_sd(
            self.integrated[neg]).mean() ** 2
        pooled = np.sqrt(0.5 * (var_p + var_n))
        return float((mu_p - mu_n) / max(pooled, 1e-12))

    def statistics(self) -> Dict[str, float]:
        return {"mean": float(self.integrated.mean()),
                "max": float(self.integrated.max()),
                "std": float(self.integrated.std())}

    def __repr__(self) -> str:
        return ("SignalField(%s, n=%d, mean=%.3f)"
                % (self.channel.name, self.n_cells, self.integrated.mean()))


# ==========================================================================
# 4. SignalEnvironment — the container handed to surveillance.py
# ==========================================================================

class SignalEnvironment:
    """All signal channels for a stack of depth `n_layers`.

    Constructed once per host (per `Environment`), then bound to a tissue size
    with :meth:`allocate`. Surveillance layer *i* reads channel *i*: the
    index correspondence is guaranteed by
    `parameters.channel_name_for_layer` and asserted in :meth:`verify_against`.
    """

    def __init__(self, signal_params: SignalParameters, n_layers: int) -> None:
        self.params = signal_params.clone().validate()
        if n_layers < 1:
            raise SignalError("n_layers must be >= 1")
        self.n_layers = int(n_layers)
        self.channels: List[SignalChannel] = [
            SignalChannel(cp, i)
            for i, cp in enumerate(self.params.channels_for(self.n_layers))]
        self.fields: List[SignalField] = []
        self._n_cells = 0

    # ---- lifecycle -------------------------------------------------------
    def allocate(self, n_cells: int) -> "SignalEnvironment":
        """Create the per-channel tissue fields. Must precede any update."""
        self._n_cells = int(n_cells)
        self.fields = [SignalField(ch, self._n_cells, self.params.integration_window)
                       for ch in self.channels]
        return self

    @property
    def is_allocated(self) -> bool:
        return bool(self.fields)

    @property
    def n_cells(self) -> int:
        return self._n_cells

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def names(self) -> List[str]:
        return [ch.name for ch in self.channels]

    def _require_allocated(self) -> None:
        if not self.is_allocated:
            raise SignalError("SignalEnvironment.allocate(n_cells) must be called "
                              "before any update or readout")

    def channel(self, index: int) -> SignalChannel:
        return self.channels[self._check_index(index)]

    def field(self, index: int) -> SignalField:
        self._require_allocated()
        return self.fields[self._check_index(index)]

    def index_of(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise SignalError("no channel named '%s' (have: %s)"
                              % (name, self.names))

    def _check_index(self, index: int) -> int:
        if not (0 <= index < self.n_channels):
            raise SignalError("channel index %d out of range [0, %d)"
                              % (index, self.n_channels))
        return int(index)

    # ---- dynamics --------------------------------------------------------
    def update(self, dt: float, state: TissueSignalState) -> "SignalEnvironment":
        """Advance every channel by one step."""
        self._require_allocated()
        if dt <= 0.0:
            raise SignalError("dt must be > 0")
        for f in self.fields:
            f.update(dt, state)
        return self

    def reset(self, selector: Optional[np.ndarray] = None) -> "SignalEnvironment":
        """Reset channels for the given cells (boolean mask or integer indices)."""
        self._require_allocated()
        for f in self.fields:
            f.reset(selector)
        return self

    # ---- readout ---------------------------------------------------------
    def observe(self, index: int, rng: np.random.Generator) -> np.ndarray:
        return self.field(index).observe(rng)

    def observe_all(self, rng: np.random.Generator) -> np.ndarray:
        """Shape ``(n_channels, n_cells)`` noisy readout of every channel."""
        self._require_allocated()
        return np.vstack([f.observe(rng) for f in self.fields])

    def detection_probability(self, index: int, threshold: float) -> np.ndarray:
        """Mechanistic P(fire) for layer `index` on every cell.

        This is the exact function `surveillance.SurveillanceLayer.scan` calls.
        """
        return self.field(index).detection_probability(threshold)

    def levels(self, index: int, integrated: bool = True) -> np.ndarray:
        f = self.field(index)
        return f.integrated if integrated else f.levels

    # ---- diagnostics -----------------------------------------------------
    def verify_against(self, layer_channels: Sequence[str]) -> "SignalEnvironment":
        """Assert that layer i really does read channel i.

        `surveillance.ImmuneSystem` calls this at construction with
        ``[lp.signal_channel for lp in layer_params]``.
        """
        expected = list(layer_channels)
        if expected != self.names:
            raise SignalError("layer/channel mismatch:\n  layers   = %s\n  channels = %s"
                              % (expected, self.names))
        return self

    def discriminability(self, state: Optional[TissueSignalState] = None
                         ) -> List[float]:
        """d' per channel: empirical if a state is given, else theoretical."""
        if state is None:
            return [ch.theoretical_d_prime() for ch in self.channels]
        self._require_allocated()
        return [f.empirical_d_prime(state) for f in self.fields]

    def marginal_information(self) -> List[float]:
        """d' gained by adding each successive channel, as a fraction of layer 1.

        Reported by `analysis.py` as the information-theoretic companion to the
        ATP table in `parameters.py`.
        """
        d = [ch.theoretical_d_prime() for ch in self.channels]
        base = max(d[0], 1e-12)
        return [x / base for x in d]

    def channel_report(self) -> List[Dict[str, Any]]:
        return [ch.report() for ch in self.channels]

    def summary(self) -> Dict[str, Any]:
        return {"n_layers": self.n_layers, "n_channels": self.n_channels,
                "n_cells": self.n_cells, "names": self.names,
                "d_prime": self.discriminability()}

    def __repr__(self) -> str:
        return ("SignalEnvironment(n_layers=%d, n_cells=%d, channels=%s)"
                % (self.n_layers, self._n_cells, self.names))


# ==========================================================================
# 5. Self-test / demonstration
# ==========================================================================

class _SelfTest:
    """Executable verification of the signal layer."""

    def __init__(self) -> None:
        self.params = SignalParameters().validate()
        self.failures: List[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    @staticmethod
    def _infected_state(n_cells: int, mhc: float, fraction_infected: float = 0.5,
                        baseline_stress: float = 0.02) -> TissueSignalState:
        n_inf = int(n_cells * fraction_infected)
        infected = np.zeros(n_cells, dtype=bool)
        infected[:n_inf] = True
        return TissueSignalState(
            viral_load=np.where(infected, 1.0, 0.0),
            mhc_fraction=np.where(infected, mhc, 1.0),
            stress_level=np.where(infected, 1.0, baseline_stress),
            alive=np.ones(n_cells, dtype=bool),
            infected=infected)

    def run(self) -> bool:
        rng = np.random.default_rng(12345)
        env = SignalEnvironment(self.params, n_layers=6).allocate(400)

        # 1. channel/layer index correspondence
        from parameters import channel_name_for_layer
        self.check(env.names == [channel_name_for_layer(i) for i in range(6)],
                   "channel names do not match the canonical layer mapping")
        try:
            env.verify_against(["wrong"] * 6)
            self.failures.append("verify_against failed to detect a mismatch")
        except SignalError:
            pass

        # 2. kinds are inferred correctly
        self.check(env.channel(0).kind == SignalChannel.KIND_ANTIGEN,
                   "layer 0 must be an antigen channel")
        self.check(env.channel(1).kind == SignalChannel.KIND_MISSING_SELF,
                   "layer 1 must be a missing-self channel")
        self.check(all(env.channel(i).kind == SignalChannel.KIND_STRESS
                       for i in range(2, 6)),
                   "layers >= 2 must be stress channels")

        # 3. d' decays geometrically with depth beyond NK
        d = env.discriminability()
        self.check(all(d[i] > d[i + 1] for i in range(2, 5)),
                   "d' must decay monotonically for hypothetical layers")
        self.check(d[-1] < 0.5 * d[2], "deep layers must lose most of their d'")

        # 4. the key asymmetry: evasion destroys CTL's channel but feeds NK's
        state_evaded = self._infected_state(400, mhc=0.05)
        state_naive = self._infected_state(400, mhc=1.00)
        for _ in range(200):
            env.update(0.05, state_evaded)
        d_evaded = env.discriminability(state_evaded)

        env2 = SignalEnvironment(self.params, n_layers=6).allocate(400)
        for _ in range(200):
            env2.update(0.05, state_naive)
        d_naive = env2.discriminability(state_naive)

        self.check(d_evaded[0] < d_naive[0],
                   "MHC-I downregulation must degrade the CTL channel")
        self.check(d_evaded[1] > d_naive[1],
                   "MHC-I downregulation must ENHANCE the NK missing-self channel")

        # 5. dynamics: bounded, and healthy cells relax to baseline
        env3 = SignalEnvironment(self.params, n_layers=4).allocate(100)
        healthy = TissueSignalState.healthy(100, baseline_stress=0.0)
        for _ in range(400):
            env3.update(0.05, healthy)
        for i in range(4):
            f = env3.field(i)
            self.check(np.all(f.levels >= -1e-9), "channel %d went negative" % i)
            self.check(np.all(f.levels <= f.channel.saturation + 1e-9),
                       "channel %d exceeded saturation" % i)
            self.check(abs(float(f.levels.mean()) - f.channel.baseline) < 1e-3,
                       "channel %d did not relax to baseline" % i)

        # 6. detection probability is monotone in threshold and in [0, 1]
        p_low = env.detection_probability(1, 0.05)
        p_high = env.detection_probability(1, 0.95)
        self.check(bool(np.all(p_low >= p_high)),
                   "detection probability must fall as the threshold rises")
        self.check(bool(np.all((p_low >= 0.0) & (p_low <= 1.0))),
                   "detection probability left [0, 1]")

        # 7. deep channels are intrinsically false-positive prone on healthy cells
        fp_shallow = float(env.detection_probability(1, 0.28)[-1])
        fp_deep = float(env.detection_probability(5, 0.28)[-1])
        self.check(fp_deep > fp_shallow,
                   "deep channels must be leakier on healthy cells")

        # 8. dead cells present no signal
        dead_state = self._infected_state(400, mhc=0.5)
        dead_state.alive[:100] = False
        env.update(0.05, dead_state)
        self.check(bool(np.all(env.field(0).integrated[:100] == 0.0)),
                   "dead cells must present no signal")

        # 9. lifecycle guard
        try:
            SignalEnvironment(self.params, 2).update(0.05, healthy)
            self.failures.append("unallocated environment accepted an update")
        except SignalError:
            pass

        # 10. observation noise is actually applied and reproducible
        a = env.observe(1, np.random.default_rng(7))
        b = env.observe(1, np.random.default_rng(7))
        c = env.observe(1, rng)
        self.check(bool(np.allclose(a, b)), "same seed must give same readout")
        self.check(not bool(np.allclose(a, c)), "readout is not stochastic")

        return not self.failures


def _print_channel_report(env: SignalEnvironment) -> None:
    header = ("  ch  name              kind          base   drive_eq   noise   "
              "d'      d'(evaded)  rel_d'")
    print(header)
    print("  " + "-" * (len(header) - 2))
    rel = env.marginal_information()
    for row, r in zip(env.channel_report(), rel):
        print("  %-3d %-17s %-13s %5.3f  %8.3f  %6.3f  %6.2f  %9.2f  %6.3f"
              % (row["index"], row["name"], row["kind"], row["baseline"],
                 row["equilibrium_driven"], row["noise_sd"], row["d_prime"],
                 row["d_prime_under_evasion"], r))


def _print_evasion_contrast(params: SignalParameters) -> None:
    print("  Effect of MHC-I downregulation on each channel's realised d':")
    print("    mhc_fraction   CTL(antigen)   NK(missing-self)   NK2(stress)")
    print("    " + "-" * 62)
    for mhc in (1.00, 0.75, 0.50, 0.25, 0.05):
        env = SignalEnvironment(params, n_layers=3).allocate(600)
        state = _SelfTest._infected_state(600, mhc=mhc)
        for _ in range(300):
            env.update(0.05, state)
        d = env.discriminability(state)
        print("    %8.2f     %10.2f     %14.2f   %11.2f"
              % (mhc, d[0], d[1], d[2]))


def main() -> int:
    params = SignalParameters().validate()

    print("=" * 78)
    print("signals.py  --  observable channels for antiviral surveillance")
    print("=" * 78)

    env = SignalEnvironment(params, n_layers=8).allocate(500)
    print("\n%r\n" % env)
    print("Theoretical channel properties (deeper layers see fainter signals):")
    _print_channel_report(env)

    print("\nThe complementarity that makes exactly TWO layers worthwhile:")
    _print_evasion_contrast(params)

    tester = _SelfTest()
    ok = tester.run()
    print("\nSelf-test: %s" % ("PASSED" if ok else "FAILED"))
    for failure in tester.failures:
        print("  ! %s" % failure)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())