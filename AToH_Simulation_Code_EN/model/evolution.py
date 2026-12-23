"""
evolution.py
============

The actual test of the project's hypothesis.

Every module so far *described* surveillance stacks. This one asks whether blind
variation and selection **find** the optimum without being told where it is. The
genetic algorithm is given no preference for shallow stacks: the initial
population is deliberately biased toward deep ones (mean starting depth ~3.1),
`n_layers` mutates up as readily as down, and fitness is computed by
`fitness.py`, which was already shown not to depend on its explicit per-layer
cost term.

If evolution converges on 2, that is a result. If it converges on 5, the
hypothesis is wrong and the model says so.

What evolves
------------
A `Genome` carries:

    n_layers          the depth of the stack (an integer gene)
    template genes    multipliers on the CTL and NK archetypes, one per
                      `GeneSpec` with `scope == "layer"`

Only the two *ancestral* templates carry genes. Layers NK2...NKn are generated
by `ImmuneParameters._derive_hypothetical` from the NK template, so they inherit
its evolved values but cannot be tuned independently. This is a deliberate
modelling commitment, not a shortcut: a surveillance layer that does not yet
exist cannot have been pre-adapted by selection. Granting NK7 its own optimised
threshold would be assuming away the very cost of novelty the project is
measuring.

Because deeper layers derive from NK, evolution *can* still improve them - by
improving NK. That is the honest version of the counterfactual.

Caching
-------
Evaluating a genome means running many full host simulations, so identical
genomes are cached by a rounded key. Populations converge, so hit rates climb
steeply across generations; without the cache a publication-scale run is
impractical. `EvolutionEngine.cache_stats()` reports the saving.

Frozen decisions established by this file
-----------------------------------------
D12. **Selection is tournament-based**, hence rank-only. Fitness may be negative
     (it routinely is for deep stacks) and no rescaling or sign correction is
     ever applied.

D13. **Elites are copied unevaluated.** An elite carries its cached
     `FitnessReport` forward rather than being re-run, so the best-of-generation
     curve is monotone by construction and not corrupted by resampling noise.

Run directly for a self-test and a short evolutionary run:

    $ python evolution.py
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from fitness import FitnessEvaluator, FitnessReport
from parameters import EvolutionParameters, GeneSpec, ParameterSet
from simulation import Simulation

__all__ = [
    "EvolutionError",
    "Genome",
    "Individual",
    "Population",
    "GenerationRecord",
    "EvolutionHistory",
    "EvolutionEngine",
]


class EvolutionError(RuntimeError):
    """Raised on illegal evolutionary operations."""


#: Templates that carry genes: index 0 is CTL, index 1 is NK.
TEMPLATE_NAMES = ("ctl", "nk")


# ==========================================================================
# 1. Genome
# ==========================================================================

class Genome:
    """A heritable specification of a surveillance stack."""

    __slots__ = ("n_layers", "templates")

    def __init__(self, n_layers: int,
                 templates: Dict[str, Dict[str, float]]) -> None:
        self.n_layers = int(n_layers)
        self.templates = {name: dict(genes) for name, genes in templates.items()}

    # ---- construction ----------------------------------------------------
    @classmethod
    def random(cls, evo: EvolutionParameters,
               rng: np.random.Generator) -> "Genome":
        """Draw a genome from the initial distribution.

        Depth is drawn from `EvolutionParameters.initial_layer_distribution`,
        which is intentionally weighted toward DEEP stacks so that convergence
        on a shallow optimum cannot be an artefact of the starting point.
        """
        depths = np.arange(evo.min_layers, evo.max_layers + 1)
        n_layers = int(rng.choice(depths, p=evo.layer_prior()))
        templates = {
            name: {spec.name: float(rng.uniform(spec.lower, spec.upper))
                   for spec in evo.layer_genes()}
            for name in TEMPLATE_NAMES}
        return cls(n_layers, templates)

    @classmethod
    def wild_type(cls, evo: EvolutionParameters, n_layers: int = 2) -> "Genome":
        """The neutral genome: every multiplier at 1.0."""
        templates = {name: {spec.name: spec.midpoint()
                            for spec in evo.layer_genes()}
                     for name in TEMPLATE_NAMES}
        return cls(n_layers, templates)

    def copy(self) -> "Genome":
        return Genome(self.n_layers, self.templates)

    # ---- variation -------------------------------------------------------
    def mutate(self, evo: EvolutionParameters,
               rng: np.random.Generator) -> "Genome":
        """Gaussian jitter on multipliers, plus a +/-1 step on depth."""
        child = self.copy()
        specs = {s.name: s for s in evo.layer_genes()}
        for name in child.templates:
            for gene, value in child.templates[name].items():
                if rng.random() < evo.mutation_rate:
                    spec = specs[gene]
                    child.templates[name][gene] = spec.clip(
                        value + rng.normal(0.0, spec.sigma))
        if rng.random() < evo.layer_mutation_rate:
            step = 1 if rng.random() < 0.5 else -1
            child.n_layers = int(np.clip(child.n_layers + step,
                                         evo.min_layers, evo.max_layers))
        return child

    def crossover(self, other: "Genome", evo: EvolutionParameters,
                  rng: np.random.Generator) -> "Genome":
        """Uniform crossover: each gene independently from either parent."""
        templates: Dict[str, Dict[str, float]] = {}
        for name in self.templates:
            templates[name] = {
                gene: (value if rng.random() < 0.5
                       else other.templates[name][gene])
                for gene, value in self.templates[name].items()}
        n_layers = self.n_layers if rng.random() < 0.5 else other.n_layers
        return Genome(n_layers, templates)

    # ---- expression ------------------------------------------------------
    def express(self, base: ParameterSet) -> ParameterSet:
        """Build the `ParameterSet` this genome specifies.

        Multipliers scale the archetype traits. Probabilities are clipped into
        legal ranges here rather than relying on validation to reject them, so
        an extreme mutation degrades the phenotype instead of killing the run.
        """
        immune = base.immune
        targets = {spec.name: spec.target
                   for spec in base.evolution.layer_genes()}
        ctl = self._apply(immune.ctl_template, self.templates["ctl"], targets)
        nk = self._apply(immune.nk_template, self.templates["nk"], targets)
        ctl = self._charge_for_capability(ctl, self.templates["ctl"],
                                          immune.ctl_template)
        nk = self._charge_for_capability(nk, self.templates["nk"],
                                         immune.nk_template)
        return base.copy_with(
            immune=immune.copy_with(ctl_template=ctl, nk_template=nk))

    @staticmethod
    def _apply(template: Any, genes: Dict[str, float],
               targets: Dict[str, str]) -> Any:
        """Scale each targeted trait. The trait a gene acts on comes from
        `GeneSpec.target`, never from parsing the gene's name."""
        scaled: Dict[str, float] = {}
        for gene, factor in genes.items():
            attr = targets.get(gene, gene)
            if not hasattr(template, attr):
                raise EvolutionError("gene '%s' targets unknown trait '%s'"
                                     % (gene, attr))
            scaled[attr] = float(getattr(template, attr)) * float(factor)
        # keep every trait inside its legal domain
        for prob in ("base_kill_probability", "false_positive_rate",
                     "false_negative_rate"):
            if prob in scaled:
                scaled[prob] = float(np.clip(scaled[prob], 1e-6, 0.999))
        for positive in ("detection_threshold", "atp_demand"):
            if positive in scaled:
                scaled[positive] = float(max(1e-3, scaled[positive]))
        if "response_delay" in scaled:
            scaled["response_delay"] = float(max(0.0, scaled["response_delay"]))
        return template.copy_with(**scaled)

    #: Exponent controlling how steeply capability raises ATP demand. At 1.0 a
    #: doubling of capability doubles the cost.
    CAPABILITY_COST_EXPONENT = 1.0

    @classmethod
    def _charge_for_capability(cls, evolved: Any, genes: Dict[str, float],
                               archetype: Any) -> Any:
        """Make better surveillance cost more ATP.

        WHY THIS EXISTS. Without it the genome contains a free lunch: nothing
        stops a mutant from halving `atp_demand` while simultaneously raising
        `base_kill_probability` and cutting `false_negative_rate`. Early runs
        found exactly that exploit - the best genome ran CTL at 50 % of cost
        with a kill probability of 0.999 - and the extra layer question became
        meaningless, because one arbitrarily cheap perfect layer beats any
        stack.

        No real effector works that way. Higher affinity, faster scanning and
        more reliable target discrimination all cost energy. So the realised
        ATP demand is multiplied by a capability index built from the traits
        that were improved:

            capability = kill_scale / sqrt(fn_scale * threshold_scale * delay_scale)

        A genome that improves nothing pays exactly the archetype cost. This
        does not forbid improvement - it forbids improvement for free, which is
        what makes the layer-count comparison meaningful.
        """
        kill = max(1e-6, genes.get("kill_scale", 1.0))
        fn = max(1e-6, genes.get("false_negative_scale", 1.0))
        thr = max(1e-6, genes.get("threshold_scale", 1.0))
        delay = max(1e-6, genes.get("delay_scale", 1.0))
        capability = kill / float(np.sqrt(fn * thr * delay))
        factor = float(capability ** cls.CAPABILITY_COST_EXPONENT)
        return evolved.copy_with(
            atp_demand=max(1e-3, evolved.atp_demand * factor))

    # ---- identity --------------------------------------------------------
    def key(self, decimals: int = 3) -> Tuple:
        """Hashable rounded identity, used for the evaluation cache."""
        return (self.n_layers,) + tuple(
            (name, gene, round(value, decimals))
            for name in sorted(self.templates)
            for gene, value in sorted(self.templates[name].items()))

    def distance(self, other: "Genome") -> float:
        """Euclidean distance in multiplier space, for diversity diagnostics."""
        total = 0.0
        for name in self.templates:
            for gene, value in self.templates[name].items():
                total += (value - other.templates[name][gene]) ** 2
        return float(np.sqrt(total))

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"n_layers": self.n_layers}
        for name in sorted(self.templates):
            for gene, value in sorted(self.templates[name].items()):
                out["%s_%s" % (name, gene)] = value
        return out

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Genome) and other.key() == self.key()

    def __hash__(self) -> int:
        return hash(self.key())

    def __repr__(self) -> str:
        ctl = self.templates["ctl"]
        return ("Genome(n=%d, ctl_kill=%.2f, ctl_thr=%.2f, nk_kill=%.2f)"
                % (self.n_layers, ctl.get("kill_scale", 1.0),
                   ctl.get("threshold_scale", 1.0),
                   self.templates["nk"].get("kill_scale", 1.0)))


# ==========================================================================
# 2. Individual
# ==========================================================================

class Individual:
    """A genome plus its evaluated fitness."""

    __slots__ = ("genome", "report", "generation")

    def __init__(self, genome: Genome, report: Optional[FitnessReport] = None,
                 generation: int = 0) -> None:
        self.genome = genome
        self.report = report
        self.generation = int(generation)

    @property
    def is_evaluated(self) -> bool:
        return self.report is not None

    @property
    def fitness(self) -> float:
        if self.report is None:
            raise EvolutionError("individual has not been evaluated")
        return self.report.fitness

    @property
    def n_layers(self) -> int:
        return self.genome.n_layers

    def __lt__(self, other: "Individual") -> bool:
        return self.fitness < other.fitness

    def __repr__(self) -> str:
        f = ("%.4f" % self.fitness) if self.is_evaluated else "unevaluated"
        return "Individual(n=%d, fitness=%s)" % (self.n_layers, f)


# ==========================================================================
# 3. Population
# ==========================================================================

class Population:
    """A generation of individuals."""

    def __init__(self, individuals: List[Individual], generation: int = 0) -> None:
        if not individuals:
            raise EvolutionError("a population needs >= 1 individual")
        self.individuals = list(individuals)
        self.generation = int(generation)

    def __len__(self) -> int:
        return len(self.individuals)

    def __iter__(self):
        return iter(self.individuals)

    def __getitem__(self, i: int) -> Individual:
        return self.individuals[i]

    # ---- statistics ------------------------------------------------------
    @property
    def evaluated(self) -> List[Individual]:
        return [ind for ind in self.individuals if ind.is_evaluated]

    @property
    def best(self) -> Individual:
        return max(self.evaluated)

    @property
    def fitnesses(self) -> np.ndarray:
        return np.array([ind.fitness for ind in self.evaluated], dtype=float)

    @property
    def depths(self) -> np.ndarray:
        return np.array([ind.n_layers for ind in self.individuals], dtype=float)

    def mean_fitness(self) -> float:
        return float(self.fitnesses.mean())

    def mean_depth(self) -> float:
        return float(self.depths.mean())

    def depth_distribution(self, min_layers: int, max_layers: int) -> np.ndarray:
        """Fraction of the population at each depth, as a fixed-length vector."""
        counts = np.zeros(max_layers - min_layers + 1, dtype=float)
        for ind in self.individuals:
            counts[ind.n_layers - min_layers] += 1.0
        return counts / len(self.individuals)

    def modal_depth(self, min_layers: int, max_layers: int) -> int:
        dist = self.depth_distribution(min_layers, max_layers)
        return int(np.argmax(dist)) + min_layers

    def diversity(self) -> float:
        """Mean pairwise genome distance, sampled for large populations."""
        genomes = [ind.genome for ind in self.individuals]
        if len(genomes) < 2:
            return 0.0
        pairs = [(i, j) for i in range(len(genomes))
                 for j in range(i + 1, len(genomes))]
        if len(pairs) > 400:
            idx = np.linspace(0, len(pairs) - 1, 400).astype(int)
            pairs = [pairs[i] for i in idx]
        return float(np.mean([genomes[i].distance(genomes[j]) for i, j in pairs]))

    def __repr__(self) -> str:
        return ("Population(gen=%d, size=%d, best=%.4f, mean_depth=%.2f)"
                % (self.generation, len(self), self.best.fitness,
                   self.mean_depth()))


# ==========================================================================
# 4. History
# ==========================================================================

class GenerationRecord:
    """Summary of one generation."""

    __slots__ = ("generation", "best_fitness", "mean_fitness", "std_fitness",
                 "best_depth", "mean_depth", "modal_depth", "depth_distribution",
                 "diversity", "best_genome")

    def __init__(self, generation: int, population: Population,
                 min_layers: int, max_layers: int) -> None:
        self.generation = int(generation)
        best = population.best
        self.best_fitness = best.fitness
        self.mean_fitness = population.mean_fitness()
        self.std_fitness = float(population.fitnesses.std(ddof=1)) \
            if len(population.evaluated) > 1 else 0.0
        self.best_depth = best.n_layers
        self.mean_depth = population.mean_depth()
        self.modal_depth = population.modal_depth(min_layers, max_layers)
        self.depth_distribution = population.depth_distribution(min_layers,
                                                                max_layers)
        self.diversity = population.diversity()
        self.best_genome = best.genome.copy()

    def as_dict(self) -> Dict[str, Any]:
        return {"generation": self.generation, "best_fitness": self.best_fitness,
                "mean_fitness": self.mean_fitness, "std_fitness": self.std_fitness,
                "best_depth": float(self.best_depth),
                "mean_depth": self.mean_depth,
                "modal_depth": float(self.modal_depth),
                "diversity": self.diversity}

    def __repr__(self) -> str:
        return ("GenerationRecord(gen=%d, best=%.4f, mean_depth=%.2f, modal=%d)"
                % (self.generation, self.best_fitness, self.mean_depth,
                   self.modal_depth))


class EvolutionHistory:
    """The full record of a run, shaped for `analysis.py` and plotting."""

    def __init__(self, records: List[GenerationRecord],
                 evo: EvolutionParameters) -> None:
        self.records = list(records)
        self.evo = evo

    def __len__(self) -> int:
        return len(self.records)

    def series(self, key: str) -> np.ndarray:
        return np.array([r.as_dict()[key] for r in self.records], dtype=float)

    @property
    def generations(self) -> np.ndarray:
        return self.series("generation")

    def depth_matrix(self) -> np.ndarray:
        """Shape (n_generations, n_depths): the depth distribution over time."""
        return np.vstack([r.depth_distribution for r in self.records])

    def depth_axis(self) -> np.ndarray:
        return np.arange(self.evo.min_layers, self.evo.max_layers + 1)

    @property
    def final(self) -> GenerationRecord:
        return self.records[-1]

    def converged_depth(self, tail: int = 5) -> int:
        """Modal depth over the last `tail` generations - the answer."""
        window = self.records[-max(1, min(tail, len(self.records))):]
        summed = np.sum([r.depth_distribution for r in window], axis=0)
        return int(np.argmax(summed)) + self.evo.min_layers

    def summary(self) -> Dict[str, Any]:
        return {"generations": len(self.records),
                "converged_depth": self.converged_depth(),
                "final_best_fitness": self.final.best_fitness,
                "final_mean_fitness": self.final.mean_fitness,
                "final_mean_depth": self.final.mean_depth,
                "initial_mean_depth": self.records[0].mean_depth,
                "best_genome": self.final.best_genome.as_dict()}

    def __repr__(self) -> str:
        return ("EvolutionHistory(%d generations, converged on n=%d)"
                % (len(self.records), self.converged_depth()))


# ==========================================================================
# 5. Engine
# ==========================================================================

class EvolutionEngine:
    """Genetic algorithm over surveillance-stack genomes.

    Configured by `ParameterSet.evolution`; builds its own `Simulation` and
    `FitnessEvaluator` so a caller needs only the parameter set.
    """

    def __init__(self, params: ParameterSet,
                 simulation: Optional[Simulation] = None,
                 evaluator: Optional[FitnessEvaluator] = None) -> None:
        self.params = params.clone().validate()
        self.evo: EvolutionParameters = self.params.evolution
        self.simulation = simulation or Simulation(self.params)
        self.evaluator = evaluator or FitnessEvaluator(self.params.fitness)
        self._cache: Dict[Tuple, FitnessReport] = {}
        self._lookups = 0
        self._hits = 0

    # ---- evaluation ------------------------------------------------------
    def evaluate(self, genome: Genome) -> FitnessReport:
        """Fitness of one genome, cached by rounded key."""
        key = genome.key()
        self._lookups += 1
        if key in self._cache:
            self._hits += 1
            return self._cache[key]
        expressed = genome.express(self.params)
        result = self.simulation.evaluate(
            genome.n_layers, expressed, self.evo.n_replicates_per_evaluation)
        report = self.evaluator.evaluate(result)
        self._cache[key] = report
        return report

    def evaluate_population(self, population: Population) -> Population:
        for ind in population:
            if not ind.is_evaluated:
                ind.report = self.evaluate(ind.genome)
        return population

    def cache_stats(self) -> Dict[str, float]:
        rate = self._hits / self._lookups if self._lookups else 0.0
        return {"lookups": float(self._lookups), "hits": float(self._hits),
                "hit_rate": rate, "size": float(len(self._cache))}

    # ---- population operations -------------------------------------------
    def initialise(self, rng: np.random.Generator) -> Population:
        return Population([Individual(Genome.random(self.evo, rng), None, 0)
                           for _ in range(self.evo.population_size)], 0)

    def tournament(self, population: Population,
                   rng: np.random.Generator) -> Individual:
        """Rank-based selection (frozen decision D12): sign-agnostic."""
        pool = population.evaluated
        k = min(self.evo.tournament_size, len(pool))
        idx = rng.choice(len(pool), size=k, replace=False)
        return max(pool[i] for i in idx)

    def reproduce(self, population: Population,
                  rng: np.random.Generator) -> Population:
        """Elitism, then tournament selection with crossover and mutation."""
        elites = sorted(population.evaluated, reverse=True)[:self.evo.elitism]
        # frozen decision D13: elites carry their cached report forward
        children = [Individual(e.genome.copy(), e.report, population.generation + 1)
                    for e in elites]
        while len(children) < self.evo.population_size:
            parent = self.tournament(population, rng)
            if rng.random() < self.evo.crossover_rate:
                other = self.tournament(population, rng)
                genome = parent.genome.crossover(other.genome, self.evo, rng)
            else:
                genome = parent.genome.copy()
            genome = genome.mutate(self.evo, rng)
            children.append(Individual(genome, None, population.generation + 1))
        return Population(children, population.generation + 1)

    # ---- the run ---------------------------------------------------------
    def run(self, generations: Optional[int] = None,
            rng: Optional[np.random.Generator] = None,
            callback: Optional[Callable[[GenerationRecord], None]] = None
            ) -> EvolutionHistory:
        """Evolve for `generations` and return the full history."""
        n_gen = int(generations if generations is not None else self.evo.generations)
        rng = rng or np.random.default_rng(self.evo.seed)

        population = self.evaluate_population(self.initialise(rng))
        records = [GenerationRecord(0, population, self.evo.min_layers,
                                    self.evo.max_layers)]
        if callback:
            callback(records[-1])

        for _ in range(n_gen):
            population = self.evaluate_population(self.reproduce(population, rng))
            record = GenerationRecord(population.generation, population,
                                      self.evo.min_layers, self.evo.max_layers)
            records.append(record)
            if callback:
                callback(record)

        return EvolutionHistory(records, self.evo)

    def __repr__(self) -> str:
        return ("EvolutionEngine(pop=%d, gens=%d, reps=%d, depths=%d-%d)"
                % (self.evo.population_size, self.evo.generations,
                   self.evo.n_replicates_per_evaluation,
                   self.evo.min_layers, self.evo.max_layers))


# ==========================================================================
# 6. Self-test / demonstration
# ==========================================================================

def _demo_params() -> ParameterSet:
    """Small but not trivial: a run that finishes in about a minute."""
    p = ParameterSet.preset("fast")
    p.cells = p.cells.copy_with(n_cells=300, carrying_capacity=300.0)
    p.evolution = p.evolution.copy_with(
        population_size=24, generations=12, elitism=2, tournament_size=3,
        n_replicates_per_evaluation=4, layer_mutation_rate=0.25)
    return p.validate()


class _SelfTest:
    """Executable verification of the evolutionary machinery."""

    def __init__(self) -> None:
        self.params = ParameterSet.preset("fast")
        self.params.cells = self.params.cells.copy_with(
            n_cells=200, carrying_capacity=200.0)
        self.params.evolution = self.params.evolution.copy_with(
            population_size=12, generations=4, elitism=2, tournament_size=3,
            n_replicates_per_evaluation=2)
        self.params.validate()
        self.evo = self.params.evolution
        self.failures: List[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    def run(self) -> bool:
        rng = np.random.default_rng(0)
        evo = self.evo

        # 1. random genomes respect every bound
        specs = {s.name: s for s in evo.layer_genes()}
        for _ in range(200):
            g = Genome.random(evo, rng)
            self.check(evo.min_layers <= g.n_layers <= evo.max_layers,
                       "random depth out of range")
            for name in TEMPLATE_NAMES:
                for gene, value in g.templates[name].items():
                    s = specs[gene]
                    self.check(s.lower <= value <= s.upper,
                               "gene %s out of bounds" % gene)

        # 2. the initial distribution really is biased toward DEEP stacks,
        #    so a shallow result cannot be an artefact of initialisation
        depths = np.array([Genome.random(evo, rng).n_layers for _ in range(3000)])
        self.check(depths.mean() > 2.5,
                   "initial mean depth must exceed 2.5, got %.2f" % depths.mean())
        self.check((depths >= 5).mean() > 0.15,
                   "at least 15 %% of the initial population must be deep")

        # 3. mutation stays in bounds and does move genes
        g = Genome.wild_type(evo, 4)
        moved = False
        for _ in range(300):
            m = g.mutate(evo, rng)
            self.check(evo.min_layers <= m.n_layers <= evo.max_layers,
                       "mutated depth out of range")
            for name in TEMPLATE_NAMES:
                for gene, value in m.templates[name].items():
                    s = specs[gene]
                    self.check(s.lower <= value <= s.upper,
                               "mutated gene %s out of bounds" % gene)
            if m.key() != g.key():
                moved = True
        self.check(moved, "mutation never changed anything")

        # 4. depth mutates UP as often as it mutates DOWN (no built-in bias)
        base = Genome.wild_type(evo, 4)
        ups = downs = 0
        for _ in range(4000):
            n = base.mutate(evo, rng).n_layers
            ups += n > 4
            downs += n < 4
        self.check(abs(ups - downs) < 0.25 * max(1, ups + downs),
                   "depth mutation is biased (%d up vs %d down)" % (ups, downs))

        # 5. crossover produces a valid genome from either parent's genes
        a, b = Genome.random(evo, rng), Genome.random(evo, rng)
        c = a.crossover(b, evo, rng)
        self.check(c.n_layers in (a.n_layers, b.n_layers),
                   "crossover invented a new depth")
        for name in TEMPLATE_NAMES:
            for gene, value in c.templates[name].items():
                self.check(value in (a.templates[name][gene],
                                     b.templates[name][gene]),
                           "crossover invented a new allele")

        # 6. expression yields a valid ParameterSet, and multipliers bite
        wt = Genome.wild_type(evo, 2)
        expressed = wt.express(self.params)
        expressed.validate()
        self.check(abs(expressed.immune.ctl_template.base_kill_probability
                       - self.params.immune.ctl_template.base_kill_probability)
                   < 1e-9, "the wild-type genome must be neutral")
        strong = Genome(2, {"ctl": dict(wt.templates["ctl"], kill_scale=1.5),
                            "nk": dict(wt.templates["nk"])})
        self.check(strong.express(self.params).immune.ctl_template
                   .base_kill_probability
                   > expressed.immune.ctl_template.base_kill_probability,
                   "a kill_scale multiplier must raise kill probability")

        # 7. extreme multipliers are clipped rather than raising
        wild = Genome(2, {name: {s.name: s.upper for s in evo.layer_genes()}
                          for name in TEMPLATE_NAMES})
        p_wild = wild.express(self.params)
        p_wild.validate()
        self.check(p_wild.immune.ctl_template.base_kill_probability <= 1.0,
                   "kill probability must be clipped to <= 1")
        self.check(p_wild.immune.nk_template.false_positive_rate <= 1.0,
                   "false-positive rate must be clipped to <= 1")

        # 8. genome identity and caching
        engine = EvolutionEngine(self.params)
        g1 = Genome.wild_type(evo, 2)
        g2 = Genome.wild_type(evo, 2)
        self.check(g1 == g2 and hash(g1) == hash(g2),
                   "identical genomes must compare and hash equal")
        r1 = engine.evaluate(g1)
        r2 = engine.evaluate(g2)
        self.check(r1 is r2, "an identical genome must hit the cache")
        self.check(engine.cache_stats()["hits"] == 1.0, "cache stats are wrong")
        r3 = engine.evaluate(Genome.wild_type(evo, 5))
        self.check(r3 is not r1, "a different depth must miss the cache")

        # 9. tournament selection favours higher fitness
        pop = engine.evaluate_population(engine.initialise(rng))
        picks = [engine.tournament(pop, rng).fitness for _ in range(400)]
        self.check(float(np.mean(picks)) > pop.mean_fitness(),
                   "tournament selection must beat the population mean")

        # 10. elitism preserves the best individual and its cached report
        best_before = pop.best
        children = engine.reproduce(pop, rng)
        self.check(len(children) == evo.population_size,
                   "reproduction changed the population size")
        elite = children[0]
        self.check(elite.genome == best_before.genome,
                   "the top elite must be carried forward unchanged")
        self.check(elite.report is best_before.report,
                   "an elite must keep its cached report (decision D13)")

        # 11. population statistics
        dist = pop.depth_distribution(evo.min_layers, evo.max_layers)
        self.check(abs(dist.sum() - 1.0) < 1e-12,
                   "depth distribution must sum to 1")
        self.check(len(dist) == evo.max_layers - evo.min_layers + 1,
                   "depth distribution has the wrong length")
        self.check(pop.diversity() > 0.0, "a random population must be diverse")

        # 12. a short run is reproducible and the best-fitness curve is monotone
        h1 = EvolutionEngine(self.params).run(3, np.random.default_rng(4))
        h2 = EvolutionEngine(self.params).run(3, np.random.default_rng(4))
        self.check(np.allclose(h1.series("best_fitness"),
                               h2.series("best_fitness")),
                   "identical seeds must give identical runs")
        best = h1.series("best_fitness")
        self.check(all(b >= a - 1e-12 for a, b in zip(best, best[1:])),
                   "elitism must make best-of-generation monotone: %s" % best)

        # 13. selection moves the population away from deep stacks
        h = EvolutionEngine(self.params).run(5, np.random.default_rng(6))
        self.check(h.final.mean_depth < h.records[0].mean_depth,
                   "selection must reduce mean depth from its deep start "
                   "(%.2f -> %.2f)" % (h.records[0].mean_depth,
                                       h.final.mean_depth))
        self.check(len(h) == 6, "history length must be generations + 1")
        self.check(h.depth_matrix().shape
                   == (6, evo.max_layers - evo.min_layers + 1),
                   "depth matrix has the wrong shape")

        # 14. unevaluated individuals refuse to report fitness
        try:
            Individual(Genome.wild_type(evo, 2)).fitness
            self.failures.append("an unevaluated individual returned a fitness")
        except EvolutionError:
            pass

        return not self.failures


def _print_history(history: EvolutionHistory) -> None:
    header = ("  gen   best_fit   mean_fit   best_n  mean_n  modal_n  diversity"
              "   depth histogram (n=1..8)")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in history.records:
        bars = "".join("%3d" % round(100 * v) for v in r.depth_distribution)
        print("  %3d   %+.4f   %+.4f %7d %7.2f %8d %10.2f   %s"
              % (r.generation, r.best_fitness, r.mean_fitness, r.best_depth,
                 r.mean_depth, r.modal_depth, r.diversity, bars))


def main() -> int:
    print("=" * 78)
    print("evolution.py  --  can selection FIND the optimal stack depth?")
    print("=" * 78)

    params = _demo_params()
    engine = EvolutionEngine(params)
    print("\n%r" % engine)
    print("  initial depth prior : %s"
          % ["%.2f" % x for x in params.evolution.layer_prior()])
    print("  (weighted toward DEEP stacks on purpose - see module docstring)")

    print("\nEvolving...")
    history = engine.run(rng=np.random.default_rng(params.evolution.seed))

    print("\nDepth histogram is the percentage of the population at each depth:\n")
    _print_history(history)

    s = history.summary()
    print("\n  initial mean depth : %.2f" % s["initial_mean_depth"])
    print("  final mean depth   : %.2f" % s["final_mean_depth"])
    print("  CONVERGED DEPTH    : n = %d" % s["converged_depth"])
    print("  final best fitness : %+.4f" % s["final_best_fitness"])
    stats = engine.cache_stats()
    print("  cache              : %d entries, %.0f%% hit rate"
          % (stats["size"], 100 * stats["hit_rate"]))

    tester = _SelfTest()
    ok = tester.run()
    print("\nSelf-test: %s" % ("PASSED" if ok else "FAILED"))
    for failure in tester.failures:
        print("  ! %s" % failure)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())