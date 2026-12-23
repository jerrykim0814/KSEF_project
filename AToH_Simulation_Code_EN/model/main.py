"""
main.py
=======

Command-line entry point. Wires every module together into reproducible
experiments and writes results to disk.

Nothing in this file does science. It parses arguments, calls the analysers in
the right order, prints a readable report and saves figures. Every number it
displays comes from `analysis.py`; every figure comes from `visualization.py`.
If you want to change a result, change the model, not this file.

Usage
-----
    python main.py                          # quick default experiment
    python main.py --preset fast            # ~1 minute smoke test
    python main.py --preset publication     # full run (slow)
    python main.py --sweep --replicates 40  # depth sweep only
    python main.py --evolve                 # genetic algorithm only
    python main.py --sensitivity            # robustness only
    python main.py --transition             # THE KEY EXPERIMENT
    python main.py --all --figures          # everything, with figures
    python main.py --list-presets

Recommended first run:

    python main.py --preset fast --all --figures

Experiment types
----------------
sweep
    Fitness against surveillance depth, with bootstrap confidence intervals and
    a pairwise significance matrix. Answers "which depth is best, and can we
    tell it apart from its neighbours?"

evolve
    Genetic algorithm starting from a population deliberately biased toward
    DEEP stacks. Answers "does blind selection find the optimum, or do we only
    see it because we looked for it?"

sensitivity
    Perturbs each structural parameter by +/-40 % and re-runs the sweep.
    Answers "is the optimum a property of the model, or of one lucky parameter
    choice?"

transition
    Varies viral MHC-I evasion alone and tracks the optimum. This is the
    project's central experiment: it locates the threshold above which a second
    surveillance layer becomes worth its ATP.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from analysis import (
    DepthAnalysis,
    EvolutionAnalysis,
    ResultsAnalyzer,
    SensitivityAnalyzer,
    SensitivityResult,
)
from fitness import FitnessEvaluator
from parameters import PRESETS, ParameterSet
from simulation import Simulation

__all__ = ["ExperimentRunner", "build_parser", "main"]


# ==========================================================================
# 1. Runner
# ==========================================================================

class ExperimentRunner:
    """Runs experiments, prints reports, saves artefacts."""

    #: Multipliers applied to viral MHC-I evasion in the transition experiment.
    TRANSITION_MULTIPLIERS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)

    def __init__(self, params: ParameterSet, output_directory: str = "results",
                 quiet: bool = False) -> None:
        self.params = params.clone().validate()
        self.output_directory = output_directory
        self.quiet = bool(quiet)
        self.analyzer = ResultsAnalyzer(self.params)
        self.results: Dict[str, Any] = {}
        os.makedirs(self.output_directory, exist_ok=True)

    # ---- output helpers --------------------------------------------------
    def say(self, message: str = "") -> None:
        if not self.quiet:
            print(message, flush=True)

    def rule(self, title: str) -> None:
        self.say("\n" + "=" * 78)
        self.say(title)
        self.say("=" * 78)

    # ---- experiments -----------------------------------------------------
    def run_sweep(self, depths: Optional[Sequence[int]] = None,
                  replicates: Optional[int] = None) -> DepthAnalysis:
        self.rule("EXPERIMENT 1  Fitness against surveillance depth")
        started = time.time()
        analysis = self.analyzer.analyze_depths(depths, replicates)
        self.say("\n   n   fitness   %d%% bootstrap CI     marginal   survival"
                 "  cleared  integrity"
                 % (100 * self.params.analysis.confidence_level))
        self.say("  " + "-" * 74)
        for row in analysis.table():
            gain = row["marginal_gain"]
            self.say("  %2d  %+.4f  [%+.4f, %+.4f] %9s %9.2f %8.2f %10.3f"
                     % (row["n_layers"], row["fitness"], row["ci_low"],
                        row["ci_high"],
                        ("%+.4f" % gain) if np.isfinite(gain) else "-",
                        row["survival_rate"], row["clearance_rate"],
                        row["tissue_integrity"]))
        self.say("\n  VERDICT: %s" % analysis.verdict())
        self.say("\n  marginal value of each added layer:")
        for n, gain in analysis.marginal_gains().items():
            self.say("    layer %d: %+.4f  (%s)"
                     % (n, gain, "worth adding" if gain > 0 else "not worth adding"))
        self.say("\n  [%.0f s]" % (time.time() - started))
        self.results["sweep"] = analysis
        return analysis

    def run_transition(self, multipliers: Optional[Sequence[float]] = None,
                       depths: Sequence[int] = (1, 2, 3),
                       replicates: Optional[int] = None) -> Dict[str, Any]:
        self.rule("EXPERIMENT 2  When does the second layer start to pay?")
        started = time.time()
        multipliers = list(multipliers or self.TRANSITION_MULTIPLIERS)
        depths = list(depths)

        x: List[float] = []
        curves: Dict[int, List[float]] = {n: [] for n in depths}
        optima: List[int] = []
        self.say("\n  varying virus.mhc_downregulation_rate alone; "
                 "everything else fixed\n")
        self.say("   evasion rate   optimum   " +
                 "".join("    n=%d " % n for n in depths))
        self.say("  " + "-" * (28 + 9 * len(depths)))
        for m in multipliers:
            perturbed = self.params.scaled_path("virus.mhc_downregulation_rate", m)
            analysis = ResultsAnalyzer(perturbed).analyze_depths(depths, replicates)
            rate = perturbed.virus.mhc_downregulation_rate
            x.append(rate)
            optima.append(analysis.optimal_depth)
            for n in depths:
                curves[n].append(analysis.reports[n].fitness)
            self.say("  %10.2f %9s   %s"
                     % (rate, "n=%d" % analysis.optimal_depth,
                        "".join("%+7.3f " % analysis.reports[n].fitness
                                for n in depths)))

        shallow = min(depths)
        deeper = [i for i, o in enumerate(optima) if o != shallow]
        if deeper and deeper[0] > 0:
            lo, hi = x[deeper[0] - 1], x[deeper[0]]
            self.say("\n  TRANSITION between evasion rate %.2f and %.2f per day."
                     % (lo, hi))
            self.say("  Below it, one layer is enough and NK is pure ATP cost.")
            self.say("  Above it, CTL is blinded and the missing-self channel pays.")
        elif deeper:
            self.say("\n  The optimum is already deeper than n=%d at the lowest "
                     "evasion tested; widen the range." % shallow)
        else:
            self.say("\n  No transition found in this range: n=%d wins "
                     "throughout." % shallow)

        self.say("\n  [%.0f s]" % (time.time() - started))
        out = {"values": x, "curves": curves, "optima": optima}
        self.results["transition"] = out
        return out

    def run_evolution(self, generations: Optional[int] = None) -> EvolutionAnalysis:
        self.rule("EXPERIMENT 3  Does blind selection find the optimum?")
        started = time.time()
        params = self.params
        if generations is not None:
            params = params.copy_with(
                evolution=params.evolution.copy_with(generations=int(generations)))
        self.say("\n  Starting population is biased toward DEEP stacks on "
                 "purpose,")
        self.say("  so convergence on a shallow optimum cannot be an artefact")
        self.say("  of where the search began.\n")

        analysis = self.analyzer.run_evolution(
            params, np.random.default_rng(params.evolution.seed))
        history = analysis.history

        self.say("  gen   best_fit   mean_fit   mean_n   modal_n   "
                 "population by depth (n=1..%d)" % params.evolution.max_layers)
        self.say("  " + "-" * 76)
        for record in history.records:
            bars = "".join("%4d" % round(100 * v)
                           for v in record.depth_distribution)
            self.say("  %3d   %+.4f   %+.4f %8.2f %9d   %s"
                     % (record.generation, record.best_fitness,
                        record.mean_fitness, record.mean_depth,
                        record.modal_depth, bars))

        self.say("\n  initial mean depth   : %.2f" % analysis.initial_mean_depth)
        self.say("  final mean depth     : %.2f" % analysis.final_mean_depth)
        self.say("  CONVERGED DEPTH      : n = %d" % analysis.converged_depth)
        self.say("  fixation             : %.0f%% of the final population"
                 % (100 * analysis.fixation_fraction()))
        gen = analysis.convergence_generation()
        self.say("  reached 60%% share at : generation %s"
                 % (gen if gen is not None else "never"))
        ext = analysis.deep_stack_extinction()
        self.say("  deep stacks (n>=4) extinct at generation: %s"
                 % (ext if ext is not None else "never"))
        self.say("\n  [%.0f s]" % (time.time() - started))
        self.results["evolution"] = analysis
        return analysis

    def run_sensitivity(self, depths: Optional[Sequence[int]] = None,
                        replicates: Optional[int] = None
                        ) -> Dict[str, SensitivityResult]:
        self.rule("EXPERIMENT 4  Is the optimum robust?")
        started = time.time()
        depths = list(depths or self.params.analysis.layer_sweep)
        baseline = self.analyzer.analyze_depths(depths, replicates).optimal_depth
        sens = SensitivityAnalyzer(self.analyzer)

        def progress(done: int, total: int, path: str) -> None:
            self.say("  %d/%d  %s" % (done, total, path))

        self.say("\n  perturbing each parameter by +/-%.0f%%:"
                 % (100 * self.params.analysis.sensitivity_span))
        results = sens.run(depths=depths, n_replicates=replicates,
                           progress=progress)

        self.say("\n  parameter                             optimum   stability"
                 "   elasticity")
        self.say("  " + "-" * 74)
        for path, r in results.items():
            lo, hi = r.depth_range
            span = "n=%d" % lo if lo == hi else "n=%d-%d" % (lo, hi)
            self.say("  %-36s %9s %9.0f%% %12.4f"
                     % (path, span, 100 * r.stability, r.elasticity()))

        robust = SensitivityAnalyzer.overall_robustness(results)
        fragile = SensitivityAnalyzer.fragile_parameters(results)
        self.say("\n  overall: %.0f%% of the perturbation grid keeps n=%d"
                 % (100 * robust, baseline))
        self.say("  parameters that move the optimum: %s"
                 % (", ".join(fragile) if fragile else "none"))
        if fragile:
            self.say("  -> these are the conditions the result depends on, "
                     "and belong in any honest write-up.")
        self.say("\n  [%.0f s]" % (time.time() - started))
        self.results["sensitivity"] = results
        return results

    # ---- figures ---------------------------------------------------------
    def make_figures(self, figure_directory: Optional[str] = None) -> List[str]:
        from visualization import FigureFactory

        self.rule("FIGURES")
        vis = self.params.visualization
        if figure_directory:
            vis = vis.copy_with(output_directory=figure_directory)
        factory = FigureFactory(vis)
        figures = {}

        if "sweep" in self.results:
            analysis = self.results["sweep"]
            figures["fig1_fitness_vs_depth"] = factory.fitness_vs_depth(analysis)
            figures["fig2_cost_decomposition"] = \
                factory.fitness_decomposition(analysis)
        figures["fig3_atp_economy"] = factory.atp_economy(self.params)
        figures["fig4_channel_information"] = factory.channel_information(
            self.analyzer.channel_information(self.params.immune.max_layers))
        if "evolution" in self.results:
            history = self.results["evolution"].history
            figures["fig5_evolution_heatmap"] = factory.evolution_heatmap(history)
            figures["fig6_evolution_trajectories"] = \
                factory.evolution_trajectories(history)
        if "sensitivity" in self.results:
            figures["fig7_sensitivity_tornado"] = \
                factory.sensitivity_tornado(self.results["sensitivity"])
        if "transition" in self.results:
            t = self.results["transition"]
            figures["fig8_threshold_transition"] = factory.threshold_transition(
                t["values"], t["curves"],
                "viral MHC-I downregulation rate (per day)")

        saved = factory.save_all(figures)
        paths = [p for group in saved.values() for p in group]
        self.say("\n  %d figures written to %s/"
                 % (len(figures), vis.output_directory))
        for name in sorted(saved):
            self.say("    %s" % name)
        return paths

    # ---- persistence -----------------------------------------------------
    def save_report(self, filename: str = "report.json") -> str:
        """Write a machine-readable summary of everything that was run."""
        report: Dict[str, Any] = {
            "preset": self.params.label,
            "parameters": self.params.to_dict(),
        }
        if "sweep" in self.results:
            report["sweep"] = self.results["sweep"].as_dict()
        if "transition" in self.results:
            report["transition"] = self.results["transition"]
        if "evolution" in self.results:
            report["evolution"] = self.results["evolution"].as_dict()
        if "sensitivity" in self.results:
            report["sensitivity"] = {p: r.as_dict() for p, r
                                     in self.results["sensitivity"].items()}
        path = os.path.join(self.output_directory, filename)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, default=str)
        self.say("\n  report saved to %s" % path)
        return path

    # ---- conclusion ------------------------------------------------------
    def conclude(self) -> None:
        self.rule("CONCLUSION")
        if "sweep" in self.results:
            self.say("\n  %s" % self.results["sweep"].verdict())
        if "transition" in self.results:
            optima = self.results["transition"]["optima"]
            values = self.results["transition"]["values"]
            shallow = min(optima)
            switched = [v for v, o in zip(values, optima) if o != shallow]
            if switched:
                self.say("\n  The optimal depth is CONDITIONAL. A second layer "
                         "becomes optimal")
                self.say("  once viral MHC-I evasion exceeds roughly %.2f per "
                         "day." % min(switched))
                self.say("  Below that threshold NK is pure ATP cost; above it, "
                         "CTL is blind")
                self.say("  and the missing-self channel is the only signal "
                         "left.")
        if "evolution" in self.results:
            self.say("\n  Blind selection converged on n = %d from a "
                     "deep-biased start."
                     % self.results["evolution"].converged_depth)
        if "sensitivity" in self.results:
            fragile = SensitivityAnalyzer.fragile_parameters(
                self.results["sensitivity"])
            self.say("\n  The result is insensitive to every tested parameter "
                     "except: %s" % (", ".join(fragile) if fragile else "none"))
        self.say("\n  Caveat: read the confidence intervals. Overlapping "
                 "intervals mean")
        self.say("  the depths involved are NOT distinguishable at this "
                 "replicate count.")

    def __repr__(self) -> str:
        return ("ExperimentRunner(preset=%r, cells=%d, t_max=%.0f, out=%r)"
                % (self.params.label, self.params.cells.n_cells,
                   self.params.simulation.t_max, self.output_directory))


# ==========================================================================
# 2. Command line
# ==========================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Why did vertebrate antiviral immunity stop at CTL + NK?",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Recommended first run:\n"
               "  python main.py --preset fast --all --figures")
    parser.add_argument("--preset", default="default",
                        help="parameter preset (default: default)")
    parser.add_argument("--list-presets", action="store_true",
                        help="list available presets and exit")
    parser.add_argument("--config", default=None,
                        help="load a saved ParameterSet JSON instead of a preset")

    parser.add_argument("--sweep", action="store_true",
                        help="fitness against depth")
    parser.add_argument("--transition", action="store_true",
                        help="THE KEY EXPERIMENT: when the second layer pays")
    parser.add_argument("--evolve", action="store_true",
                        help="genetic algorithm")
    parser.add_argument("--sensitivity", action="store_true",
                        help="robustness to parameter perturbation")
    parser.add_argument("--all", action="store_true",
                        help="run every experiment")

    parser.add_argument("--depths", type=int, nargs="+", default=None,
                        help="surveillance depths to test, e.g. --depths 1 2 3")
    parser.add_argument("--replicates", type=int, default=None,
                        help="replicates per depth")
    parser.add_argument("--generations", type=int, default=None,
                        help="generations for the genetic algorithm")
    parser.add_argument("--cells", type=int, default=None,
                        help="tissue size (override)")
    parser.add_argument("--days", type=float, default=None,
                        help="simulation horizon in days (override)")
    parser.add_argument("--seed", type=int, default=None,
                        help="master random seed")

    parser.add_argument("--figures", action="store_true",
                        help="render and save figures")
    parser.add_argument("--output", default="results",
                        help="output directory (default: results)")
    parser.add_argument("--figure-dir", default=None,
                        help="figure directory (default: figures)")
    parser.add_argument("--save-config", action="store_true",
                        help="write the resolved ParameterSet to the output dir")
    parser.add_argument("--quiet", action="store_true", help="suppress output")
    return parser


def resolve_params(args: argparse.Namespace) -> ParameterSet:
    """Build the ParameterSet from a preset or file, then apply overrides."""
    if args.config:
        params = ParameterSet.load(args.config)
    else:
        params = ParameterSet.preset(args.preset)
    if args.cells is not None:
        params = params.copy_with(cells=params.cells.copy_with(
            n_cells=args.cells, carrying_capacity=float(args.cells)))
    if args.days is not None:
        params = params.copy_with(
            simulation=params.simulation.copy_with(t_max=float(args.days)))
    if args.seed is not None:
        params = params.copy_with(
            simulation=params.simulation.copy_with(seed=int(args.seed)),
            evolution=params.evolution.copy_with(seed=int(args.seed)))
    if args.depths:
        params = params.copy_with(
            analysis=params.analysis.copy_with(layer_sweep=list(args.depths)))
    return params.validate()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        print("Available presets:")
        for name in sorted(PRESETS):
            p = ParameterSet.preset(name)
            print("  %-16s %5d cells, %4.0f days, %3d replicates, "
                  "GA %d x %d" % (name, p.cells.n_cells, p.simulation.t_max,
                                  p.simulation.n_replicates,
                                  p.evolution.population_size,
                                  p.evolution.generations))
        return 0

    try:
        params = resolve_params(args)
    except Exception as exc:                       # noqa: BLE001 - CLI boundary
        print("Could not build the parameter set: %s" % exc, file=sys.stderr)
        return 2

    # default behaviour when no experiment is named
    if not any((args.sweep, args.transition, args.evolve, args.sensitivity,
                args.all)):
        args.sweep = True
        args.transition = True

    runner = ExperimentRunner(params, args.output, args.quiet)
    runner.rule("Why did vertebrate antiviral immunity stop at CTL + NK?")
    runner.say("\n  %r" % runner)
    runner.say(params.summary())

    started = time.time()
    if args.all or args.sweep:
        runner.run_sweep(args.depths, args.replicates)
    if args.all or args.transition:
        runner.run_transition(replicates=args.replicates)
    if args.all or args.evolve:
        runner.run_evolution(args.generations)
    if args.all or args.sensitivity:
        runner.run_sensitivity(args.depths, args.replicates)

    if args.figures:
        runner.make_figures(args.figure_dir)
    if args.save_config:
        params.save(os.path.join(args.output, "parameters.json"))
        runner.say("  parameters saved to %s/parameters.json" % args.output)

    runner.save_report()
    runner.conclude()
    runner.say("\n  total runtime: %.0f s" % (time.time() - started))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())