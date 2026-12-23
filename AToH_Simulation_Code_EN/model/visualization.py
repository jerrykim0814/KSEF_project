"""
visualization.py
================

Publication-quality figures. Every figure is a method on `FigureFactory` that
returns a `matplotlib.figure.Figure`; saving is a separate step, so figures can
be composed, inspected or embedded without touching the filesystem.

Design rules
------------
* **Non-interactive by default.** The Agg backend is selected before pyplot is
  imported, so figures render identically on a laptop, a headless server and in
  CI. `VisualizationParameters.show` opts back in.
* **Uncertainty is never hidden.** Any figure showing a mean also shows its
  interval. `fitness_vs_depth` draws the bootstrap band from `analysis.py`, not
  the cheaper normal approximation.
* **Nothing is inferred here.** This module performs no statistics of its own -
  it plots what `analysis.py` computed. If a number appears in a figure that
  cannot be traced to an analyser, that is a bug.
* **The honest-verdict rule carries through.** `fitness_vs_depth` annotates the
  optimum only when `DepthAnalysis` found it separable, and otherwise marks the
  tied depths. A figure must not imply more confidence than the test supports.

The figure that matters most
----------------------------
`threshold_transition` is the project's key result: optimal depth plotted
against viral MHC-I evasion, showing the crossover where CTL+NK overtakes CTL
alone. The other figures characterise the model; this one states the finding.

Run directly for a self-test that renders every figure:

    $ python visualization.py
"""

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")          # must precede the pyplot import
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from analysis import DepthAnalysis, SensitivityResult
from evolution import EvolutionHistory
from fitness import FitnessComponents
from parameters import ParameterSet, VisualizationParameters
from simulation import SimulationResult

__all__ = [
    "VisualizationError",
    "FigureFactory",
]


class VisualizationError(RuntimeError):
    """Raised on illegal plotting operations."""


class FigureFactory:
    """Builds and saves every figure in the project."""

    def __init__(self, params: VisualizationParameters,
                 output_directory: Optional[str] = None) -> None:
        self.params = params.clone().validate()
        self.output_directory = output_directory or self.params.output_directory
        self._apply_style()

    # ------------------------------------------------------------------
    # style
    # ------------------------------------------------------------------
    def _apply_style(self) -> None:
        """Apply the configured style, falling back if it is unavailable.

        Style names change between matplotlib releases, so a missing style must
        degrade gracefully rather than crash a long analysis run at the very
        last step.
        """
        try:
            plt.style.use(self.params.style)
        except (OSError, ValueError):
            plt.style.use("default")
        plt.rcParams.update({
            "figure.dpi": 110,
            "savefig.dpi": self.params.dpi,
            "font.family": "sans-serif",
            "font.sans-serif": [self.params.font_family, "DejaVu Sans"],
            "font.size": self.params.font_size,
            "axes.titlesize": self.params.title_size,
            "axes.labelsize": self.params.font_size,
            "lines.linewidth": self.params.line_width,
            "axes.grid": True,
            "grid.alpha": self.params.grid_alpha,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        })

    def color(self, i: int) -> str:
        return self.params.color(i)

    def _figure(self, scale: float = 1.0, **kwargs: Any) -> Tuple[Figure, Any]:
        return plt.subplots(figsize=self.params.figsize(scale), **kwargs)

    # ------------------------------------------------------------------
    # saving
    # ------------------------------------------------------------------
    def save(self, fig: Figure, name: str) -> List[str]:
        """Write one figure in every configured format. Returns the paths."""
        os.makedirs(self.output_directory, exist_ok=True)
        paths = []
        for fmt in self.params.save_formats:
            path = os.path.join(self.output_directory, "%s.%s" % (name, fmt))
            fig.savefig(path, format=fmt, dpi=self.params.dpi,
                        bbox_inches="tight")
            paths.append(path)
        if not self.params.show:
            plt.close(fig)
        return paths

    def save_all(self, figures: Dict[str, Figure]) -> Dict[str, List[str]]:
        return {name: self.save(fig, name) for name, fig in figures.items()}

    # ==================================================================
    # 1. Fitness vs depth - the headline
    # ==================================================================
    def fitness_vs_depth(self, analysis: DepthAnalysis) -> Figure:
        fig, ax = self._figure()
        x = np.array(analysis.depths, dtype=float)
        y = analysis.fitness

        ax.fill_between(x, analysis.ci_low, analysis.ci_high,
                        color=self.color(0), alpha=0.18,
                        label="%.0f%% bootstrap CI" % (100 * analysis.level))
        ax.plot(x, y, "o-", color=self.color(0), markersize=6,
                label="mean fitness")
        ax.axhline(0.0, color="0.6", linewidth=0.8, linestyle=":")

        best = analysis.optimal_depth
        tied = analysis.indistinguishable_from_optimum()
        ax.plot([best], [analysis.reports[best].fitness], "*",
                color=self.color(1), markersize=16, zorder=5,
                label="optimum (n = %d)" % best)
        # honest-verdict rule: mark ties rather than implying a clean win
        for n in tied:
            ax.plot([n], [analysis.reports[n].fitness], "o",
                    markerfacecolor="none", markeredgecolor=self.color(1),
                    markersize=13, markeredgewidth=1.6, zorder=4)
        if tied:
            ax.text(0.98, 0.04,
                    "open circles: not separable from the optimum",
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=self.params.font_size - 2, color=self.color(1))

        ax.set_xlabel("number of surveillance layers, $n$")
        ax.set_ylabel("fitness")
        ax.set_title("Fitness against surveillance depth")
        ax.set_xticks(x)
        ax.legend(loc="best")
        fig.tight_layout()
        return fig

    # ==================================================================
    # 2. Cost decomposition
    # ==================================================================
    def fitness_decomposition(self, analysis: DepthAnalysis) -> Figure:
        fig, ax = self._figure()
        depths = analysis.depths
        x = np.arange(len(depths), dtype=float)

        benefit = np.array([analysis.reports[n].components.benefits["survival"]
                            for n in depths])
        ax.bar(x, benefit, width=0.62, color=self.color(2), alpha=0.85,
               label="benefit: survival")

        bottom = np.zeros(len(depths))
        for i, key in enumerate(FitnessComponents.COST_KEYS):
            values = np.array([analysis.reports[n].components.costs[key]
                               for n in depths])
            ax.bar(x, -values, width=0.62, bottom=-bottom,
                   color=self.color(i + 3), alpha=0.9,
                   label="cost: %s" % key.replace("_", " "))
            bottom += values

        ax.plot(x, analysis.fitness, "ko-", markersize=5, linewidth=1.6,
                label="net fitness", zorder=6)
        ax.axhline(0.0, color="0.3", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([str(n) for n in depths])
        ax.set_xlabel("number of surveillance layers, $n$")
        ax.set_ylabel("contribution to fitness")
        ax.set_title("What each layer buys and what it costs")
        ax.legend(loc="lower left", ncol=2,
                  fontsize=self.params.font_size - 2)
        fig.tight_layout()
        return fig

    # ==================================================================
    # 3. ATP economy
    # ==================================================================
    def atp_economy(self, params: ParameterSet) -> Figure:
        rows = params.atp_table()
        n = np.array([r["n_layers"] for r in rows], dtype=float)
        demand = np.array([r["demand"] for r in rows])
        allocated = np.array([r["allocated"] for r in rows])
        overhead = np.array([r["overhead"] for r in rows])
        suff = np.array([r["mean_sufficiency"] for r in rows])

        fig, ax = self._figure()
        ax.plot(n, demand, "o--", color=self.color(1), label="ATP demanded")
        ax.plot(n, allocated, "o-", color=self.color(0), label="ATP allocated")
        ax.plot(n, overhead, "s-", color=self.color(3),
                label="coordination overhead")
        ax.axhline(params.immune.total_atp_budget, color="0.4",
                   linestyle=":", linewidth=1.2, label="fixed budget")
        ax.set_xlabel("number of surveillance layers, $n$")
        ax.set_ylabel("ATP (arbitrary units)")
        ax.set_title("A fixed budget divided among more layers")
        ax.set_xticks(n)

        ax2 = ax.twinx()
        ax2.plot(n, suff, "^-", color=self.color(2), alpha=0.85,
                 label="sufficiency $s$")
        ax2.axhline(1.0, color=self.color(2), linestyle=":", linewidth=0.9)
        ax2.set_ylabel("sufficiency $s$ (allocated / demanded)",
                       color=self.color(2))
        ax2.tick_params(axis="y", labelcolor=self.color(2))
        ax2.grid(False)
        ax2.set_ylim(0, 1.15)

        handles, labels = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(handles + h2, labels + l2, loc="upper left",
                  fontsize=self.params.font_size - 2)
        fig.tight_layout()
        return fig

    # ==================================================================
    # 4. Channel information
    # ==================================================================
    def channel_information(self, rows: List[Dict[str, Any]]) -> Figure:
        fig, ax = self._figure()
        x = np.arange(len(rows), dtype=float)
        d_clean = np.array([r["d_prime"] for r in rows])
        d_evaded = np.array([r["d_prime_under_evasion"] for r in rows])

        ax.bar(x - 0.19, d_clean, width=0.38, color=self.color(0),
               label="no MHC-I evasion")
        ax.bar(x + 0.19, d_evaded, width=0.38, color=self.color(1),
               label="strong MHC-I evasion")
        ax.set_xticks(x)
        ax.set_xticklabels([r["name"].replace("_", "\n") for r in rows],
                           fontsize=self.params.font_size - 2)
        ax.set_xlabel("signal channel (layer 0 = CTL, 1 = NK, 2+ = hypothetical)")
        ax.set_ylabel("discriminability $d'$")
        ax.set_title("Information available to each surveillance layer")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.legend(loc="best")
        fig.tight_layout()
        return fig

    # ==================================================================
    # 5. Evolution: depth distribution over generations
    # ==================================================================
    def evolution_heatmap(self, history: EvolutionHistory) -> Figure:
        matrix = history.depth_matrix().T          # depths x generations
        depths = history.depth_axis()
        fig, ax = self._figure()
        im = ax.imshow(matrix, aspect="auto", origin="lower", cmap="magma",
                       extent=(float(history.generations[0]) - 0.5,
                               float(history.generations[-1]) + 0.5,
                               float(depths[0]) - 0.5, float(depths[-1]) + 0.5),
                       vmin=0.0, vmax=1.0)
        ax.set_yticks(depths)
        ax.set_xlabel("generation")
        ax.set_ylabel("number of surveillance layers, $n$")
        ax.set_title("Where the population sits, generation by generation")
        ax.grid(False)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("fraction of population")

        converged = history.converged_depth()
        ax.axhline(converged, color="white", linestyle="--", linewidth=1.2,
                   alpha=0.8)
        ax.text(float(history.generations[-1]), converged + 0.32,
                "converged n = %d" % converged, color="white", ha="right",
                fontsize=self.params.font_size - 2)
        fig.tight_layout()
        return fig

    # ==================================================================
    # 6. Evolution: fitness and depth trajectories
    # ==================================================================
    def evolution_trajectories(self, history: EvolutionHistory) -> Figure:
        gens = history.generations
        fig, ax = self._figure()
        ax.plot(gens, history.series("best_fitness"), "-", color=self.color(0),
                label="best fitness")
        ax.plot(gens, history.series("mean_fitness"), "-", color=self.color(1),
                label="mean fitness")
        std = history.series("std_fitness")
        mean = history.series("mean_fitness")
        ax.fill_between(gens, mean - std, mean + std, color=self.color(1),
                        alpha=0.15)
        ax.set_xlabel("generation")
        ax.set_ylabel("fitness")
        ax.set_title("Selection in progress")

        ax2 = ax.twinx()
        ax2.plot(gens, history.series("mean_depth"), "--", color=self.color(2),
                 label="mean depth")
        ax2.set_ylabel("mean number of layers", color=self.color(2))
        ax2.tick_params(axis="y", labelcolor=self.color(2))
        ax2.grid(False)

        handles, labels = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(handles + h2, labels + l2, loc="best",
                  fontsize=self.params.font_size - 2)
        fig.tight_layout()
        return fig

    # ==================================================================
    # 7. Sensitivity tornado
    # ==================================================================
    def sensitivity_tornado(self, results: Dict[str, SensitivityResult]
                            ) -> Figure:
        rows = sorted(results.items(), key=lambda kv: abs(kv[1].elasticity()))
        labels = [p.split(".")[-1].replace("_", " ") for p, _ in rows]
        values = [r.elasticity() for _, r in rows]
        stability = [r.stability for _, r in rows]

        fig, ax = self._figure()
        y = np.arange(len(rows), dtype=float)
        colors = [self.color(0) if s == 1.0 else self.color(1)
                  for s in stability]
        ax.barh(y, values, color=colors, height=0.62)
        ax.axvline(0.0, color="0.3", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel(r"elasticity: $\partial$ fitness / $\partial \ln$ parameter")
        ax.set_title("Which parameters actually matter")
        for i, (_, r) in enumerate(rows):
            lo, hi = r.depth_range
            note = "n=%d" % lo if lo == hi else "n=%d-%d" % (lo, hi)
            ax.text(values[i], y[i], "  " + note, va="center",
                    ha="left" if values[i] >= 0 else "right",
                    fontsize=self.params.font_size - 2)
        ax.text(0.98, 0.02,
                "red: the optimum moves under perturbation",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=self.params.font_size - 2, color=self.color(1))
        fig.tight_layout()
        return fig

    # ==================================================================
    # 8. Threshold transition - the key result
    # ==================================================================
    def threshold_transition(self, values: Sequence[float],
                             fitness_by_depth: Dict[int, Sequence[float]],
                             xlabel: str,
                             title: str = "Where the second layer starts to pay"
                             ) -> Figure:
        """Fitness of each depth against one driving parameter.

        The crossover point is the project's central finding: NK is worthless
        until viral MHC-I evasion passes a threshold, and decisive after it.
        """
        x = np.asarray(values, dtype=float)
        if not fitness_by_depth:
            raise VisualizationError("no fitness curves supplied")
        for depth, series in fitness_by_depth.items():
            if len(series) != x.size:
                raise VisualizationError(
                    "depth %d has %d points but %d x-values were given"
                    % (depth, len(series), x.size))

        fig, ax = self._figure()
        curves = {d: np.asarray(v, dtype=float)
                  for d, v in sorted(fitness_by_depth.items())}
        for i, (depth, y) in enumerate(curves.items()):
            ax.plot(x, y, "o-", color=self.color(i),
                    label="n = %d" % depth)

        # shade the region where the optimum is not the shallowest depth
        depths = list(curves)
        best = np.array([depths[int(np.argmax([curves[d][k] for d in depths]))]
                         for k in range(x.size)])
        shallow = min(depths)
        deeper = best != shallow
        if deeper.any():
            ax.fill_between(x, *ax.get_ylim(), where=deeper, color="0.85",
                            alpha=0.45, zorder=0, step="mid")
            first = int(np.argmax(deeper))
            if first > 0:
                edge = 0.5 * (x[first - 1] + x[first])
                ax.axvline(edge, color="0.35", linestyle="--", linewidth=1.2)
                ax.text(edge, ax.get_ylim()[1], " transition ", rotation=90,
                        va="top", ha="left",
                        fontsize=self.params.font_size - 2, color="0.35")

        ax.axhline(0.0, color="0.6", linewidth=0.8, linestyle=":")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("fitness")
        ax.set_title(title)
        ax.legend(loc="best")
        fig.tight_layout()
        return fig

    # ==================================================================
    # 9. Example trajectories
    # ==================================================================
    def time_series(self, results: Dict[int, SimulationResult],
                    key: str = "n_infected",
                    ylabel: str = "infected cells") -> Figure:
        fig, ax = self._figure()
        for i, (depth, result) in enumerate(sorted(results.items())):
            if not result.has_trajectories:
                raise VisualizationError(
                    "depth %d has no trajectories; run with record=True" % depth)
            t = result.times
            mean = result.mean_trajectory(key)
            std = result.std_trajectory(key)
            ax.plot(t, mean, "-", color=self.color(i), label="n = %d" % depth)
            if self.params.error_style == "band":
                ax.fill_between(t, mean - std, mean + std,
                                color=self.color(i), alpha=0.15)
        ax.set_xlabel("time (days)")
        ax.set_ylabel(ylabel)
        ax.set_title("Infection dynamics by surveillance depth")
        ax.legend(loc="best")
        fig.tight_layout()
        return fig

    def __repr__(self) -> str:
        return ("FigureFactory(dpi=%d, formats=%s, out=%r)"
                % (self.params.dpi, self.params.save_formats,
                   self.output_directory))


# ==========================================================================
# Self-test / demonstration
# ==========================================================================

def _demo_params() -> ParameterSet:
    p = ParameterSet.default()
    p.cells = p.cells.copy_with(n_cells=200, carrying_capacity=200.0)
    p.simulation = p.simulation.copy_with(t_max=18.0, record_every=8)
    p.analysis = p.analysis.copy_with(
        layer_sweep=[1, 2, 3, 4], sweep_replicates=6, bootstrap_samples=800,
        sensitivity_points=3,
        sensitivity_parameters=["immune.total_atp_budget",
                                "virus.mhc_downregulation_rate"])
    p.evolution = p.evolution.copy_with(
        population_size=10, generations=4, elitism=2, tournament_size=3,
        n_replicates_per_evaluation=2)
    p.visualization = p.visualization.copy_with(
        output_directory="figures", save_formats=["png"])
    return p.validate()


class _SelfTest:
    """Renders every figure and checks the files are real."""

    def __init__(self, params: ParameterSet, data: Dict[str, Any]) -> None:
        self.params = params
        self.data = data
        self.factory = FigureFactory(params.visualization)
        self.failures: List[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    def run(self) -> bool:
        f = self.factory
        d = self.data

        # 1. every figure builds and is a real Figure
        figures = {
            "fig1_fitness_vs_depth": f.fitness_vs_depth(d["depth"]),
            "fig2_cost_decomposition": f.fitness_decomposition(d["depth"]),
            "fig3_atp_economy": f.atp_economy(self.params),
            "fig4_channel_information": f.channel_information(d["channels"]),
            "fig5_evolution_heatmap": f.evolution_heatmap(d["history"]),
            "fig6_evolution_trajectories": f.evolution_trajectories(d["history"]),
            "fig7_sensitivity_tornado": f.sensitivity_tornado(d["sensitivity"]),
            "fig8_threshold_transition": f.threshold_transition(
                d["transition_x"], d["transition_y"],
                "viral MHC-I downregulation rate (per day)"),
            "fig9_time_series": f.time_series(d["trajectories"]),
        }
        for name, fig in figures.items():
            self.check(isinstance(fig, Figure), "%s is not a Figure" % name)

        # 2. saving produces non-empty files in every requested format
        saved = f.save_all(figures)
        self.check(len(saved) == len(figures), "not every figure was saved")
        for name, paths in saved.items():
            self.check(len(paths) == len(self.params.visualization.save_formats),
                       "%s: wrong number of output formats" % name)
            for path in paths:
                self.check(os.path.exists(path), "missing file %s" % path)
                self.check(os.path.getsize(path) > 5000,
                           "%s is suspiciously small (%d bytes)"
                           % (path, os.path.getsize(path)))

        # 3. the honest-verdict rule: ties are only annotated when they exist
        tied = d["depth"].indistinguishable_from_optimum()
        fig = f.fitness_vs_depth(d["depth"])
        texts = [t.get_text() for t in fig.axes[0].texts]
        has_note = any("not separable" in t for t in texts)
        self.check(has_note == bool(tied),
                   "the tie annotation must appear exactly when there is a tie")
        plt.close(fig)

        # 4. an unknown style falls back instead of crashing
        odd = FigureFactory(self.params.visualization.copy_with(
            style="definitely-not-a-real-style"))
        self.check(isinstance(odd.fitness_vs_depth(d["depth"]), Figure),
                   "an unknown style must fall back, not crash")
        plt.close("all")

        # 5. colours cycle rather than overflowing
        palette = self.params.visualization.palette
        self.check(f.color(0) == f.color(len(palette)),
                   "the palette must cycle")

        # 6. mismatched transition data is rejected
        try:
            f.threshold_transition([1.0, 2.0], {2: [0.1]}, "x")
            self.failures.append("mismatched transition lengths were accepted")
        except VisualizationError:
            pass
        try:
            f.threshold_transition([1.0], {}, "x")
            self.failures.append("an empty transition set was accepted")
        except VisualizationError:
            pass

        # 7. time series without recorded trajectories is rejected loudly
        try:
            f.time_series({2: d["unrecorded"]})
            self.failures.append("un-recorded trajectories were accepted")
        except VisualizationError:
            pass

        plt.close("all")
        return not self.failures


def _build_demo_data(params: ParameterSet) -> Dict[str, Any]:
    """Run the analyses each figure needs. This is the slow part."""
    from analysis import ResultsAnalyzer, SensitivityAnalyzer
    from simulation import Simulation

    analyzer = ResultsAnalyzer(params)
    print("  depth sweep...", flush=True)
    depth = analyzer.analyze_depths()

    print("  sensitivity...", flush=True)
    sens = SensitivityAnalyzer(analyzer).run(depths=[1, 2, 3], n_replicates=5)

    print("  evolution...", flush=True)
    history = analyzer.run_evolution(params, np.random.default_rng(7)).history

    print("  transition curve...", flush=True)
    multipliers = [0.5, 1.0, 1.5, 2.0, 2.5]
    x, curves = [], {1: [], 2: [], 3: []}
    for m in multipliers:
        p = params.scaled_path("virus.mhc_downregulation_rate", m)
        da = ResultsAnalyzer(p).analyze_depths([1, 2, 3], 6)
        x.append(p.virus.mhc_downregulation_rate)
        for n in curves:
            curves[n].append(da.reports[n].fitness)

    print("  trajectories...", flush=True)
    sim = Simulation(params)
    trajectories = {n: sim.run(n, 4, record=True) for n in (1, 2, 4)}

    return {"depth": depth, "sensitivity": sens, "history": history,
            "channels": analyzer.channel_information(6),
            "transition_x": x, "transition_y": curves,
            "trajectories": trajectories,
            "unrecorded": sim.run(2, 2, record=False)}


def main() -> int:
    print("=" * 78)
    print("visualization.py  --  publication-quality figures")
    print("=" * 78)

    params = _demo_params()
    factory = FigureFactory(params.visualization)
    print("\n%r" % factory)

    print("\nGenerating the underlying analyses (this takes a few minutes):")
    data = _build_demo_data(params)

    print("\nRendering figures...")
    tester = _SelfTest(params, data)
    ok = tester.run()

    out = params.visualization.output_directory
    if os.path.isdir(out):
        files = sorted(os.listdir(out))
        print("\n  %d files written to %s/" % (len(files), out))
        for name in files:
            size = os.path.getsize(os.path.join(out, name))
            print("    %-36s %7.1f kB" % (name, size / 1024))

    print("\n  key result (fig8): %s"
          % "optimal depth against viral MHC-I evasion")
    print("  headline verdict  : %s" % data["depth"].verdict())

    print("\nSelf-test: %s" % ("PASSED" if ok else "FAILED"))
    for failure in tester.failures:
        print("  ! %s" % failure)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())