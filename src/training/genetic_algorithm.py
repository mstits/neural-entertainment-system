"""
Genetic algorithm over neural network weights.

Each "genome" is a PolicyNetwork's state_dict. Operations:
- Selection: tournament (pick K random, keep the best)
- Elitism: top N genomes survive unchanged to the next generation
- Crossover: per-parameter weighted average of two parents
- Mutation: Gaussian noise added to each weight with some probability

This is simpler than NEAT (no topology evolution) but works well when paired
with gradient-based updates on the best genomes. The GA handles exploration,
gradient descent handles exploitation.

Starting point: Uber's "Deep Neuroevolution" paper showed this approach beats
Nature-DQN on many Atari games.
"""

from __future__ import annotations

import copy
import logging
import random
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

from src.models.policy_network import PolicyNetwork
from src.training.genome_names import GenomeNamer


log = logging.getLogger(__name__)


@dataclass
class Genome:
    """One individual in the population.

    `name` is a human-memorable label assigned when the Genome is
    created ("Brutus", "Scout", …). Elites keep the same name across
    generations since they're the same underlying network object; new
    children from crossover/mutation get fresh names. Viewers can
    follow specific genomes across the stream — especially the elite,
    which often stays named for dozens of generations."""
    genome_id: int
    state_dict: dict
    fitness: float = -float("inf")
    generation: int = 0
    parent_ids: tuple[int, ...] = field(default_factory=tuple)
    name: str = ""


class GeneticAlgorithm:
    """
    Evolves a population of PolicyNetwork weights.

    Typical usage:
        ga = GeneticAlgorithm(population_size=16, network_factory=...)
        ga.initialize()
        for generation in range(num_generations):
            # Evaluate fitness on each genome via the emulation pool
            for genome in ga.population:
                genome.fitness = evaluate(genome)
            ga.evolve()
    """

    def __init__(
        self,
        population_size: int,
        network_factory,  # callable returning a fresh PolicyNetwork
        mutation_rate: float = 0.2,
        mutation_std: float = 0.05,
        elite_fraction: float = 0.2,
        tournament_size: int = 5,
        # Stale-best diversity injection (MarI/O-style): if best fitness
        # has not improved for this many consecutive generations, wipe
        # `restart_fraction` of the post-evolve population (from the
        # bottom up, never elites) and replace them with freshly
        # initialised networks. 0 disables the mechanism.
        stale_gens_before_restart: int = 0,
        restart_fraction: float = 0.5,
        fitness_improvement_epsilon: float = 1e-6,
        # Per-layer adaptive mutation scaling. When True, the mutation
        # noise applied to each parameter tensor is scaled by that
        # tensor's running standard deviation, so a layer with weights
        # ~ N(0, 0.002) and one with weights ~ N(0, 0.1) both receive
        # mutation pressure proportional to their natural scale. Without
        # this, a fixed `mutation_std=0.001` over-perturbs the actor
        # head (init std ~0.002 → 0.5σ noise per mutation event) while
        # barely touching the trunk (init std ~0.1 → 0.01σ). Default
        # False = previous fixed-noise behaviour. NEAT, Deep Neuro-
        # evolution, and CMA-ES all do some form of per-parameter
        # scaling; this is the simplest version (per-tensor).
        adaptive_mutation_scale: bool = False,
        # Pure-PPO mode: skip mutation and crossover entirely; every
        # generation clones the post-PPO elite's weights into every
        # population slot. The "GA" becomes a no-op sync layer — all
        # workers run the same policy each generation, the PPO update
        # is the only source of weight change, and the existing
        # multi-worker rollout infrastructure provides the parallel
        # environments PPO expects. Matches uvipen/yumouwei's published
        # recipe end-to-end. Default False = original GA+PPO hybrid.
        pure_ppo_mode: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        self.population_size = population_size
        self.network_factory = network_factory
        self.mutation_rate = mutation_rate
        self.mutation_std = mutation_std
        self.elite_fraction = elite_fraction
        self.tournament_size = tournament_size
        self.adaptive_mutation_scale = bool(adaptive_mutation_scale)
        self.pure_ppo_mode = bool(pure_ppo_mode)
        self.stale_gens_before_restart = int(stale_gens_before_restart)
        self.restart_fraction = float(restart_fraction)
        self.fitness_improvement_epsilon = float(fitness_improvement_epsilon)

        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)

        self.population: list[Genome] = []
        self.generation = 0
        self._next_genome_id = 0
        self._best_fitness_seen: float = -float("inf")
        self._gens_since_improvement: int = 0
        # Deterministic when seeded so --seed N reproduces the same
        # genome-name mapping across runs.
        self._namer = GenomeNamer(seed=seed)

    def _new_genome_id(self) -> int:
        gid = self._next_genome_id
        self._next_genome_id += 1
        return gid

    def _fresh_name(self) -> str:
        """Issue a new unique name for a fresh genome."""
        return self._namer.next_name()

    def initialize(self) -> None:
        """Create the initial population of randomly-initialized networks."""
        self.population = []
        for _ in range(self.population_size):
            net = self.network_factory()
            self.population.append(Genome(
                genome_id=self._new_genome_id(),
                state_dict=copy.deepcopy(net.state_dict()),
                generation=0,
                name=self._fresh_name(),
            ))

    def evolve(self) -> None:
        """
        Run one generation of evolution. Assumes fitness has been set on every
        genome in self.population.
        """
        if not self.population:
            raise RuntimeError("Population is empty. Call initialize() first.")

        # Sort descending by fitness
        self.population.sort(key=lambda g: g.fitness, reverse=True)

        # Stale-best bookkeeping — done on the CURRENT (just-evaluated)
        # population, before we bred the next one. Updated here so a
        # restart is triggered off freshly-scored fitness, not from
        # children that have no fitness yet.
        current_best = self.population[0].fitness
        if current_best > self._best_fitness_seen + self.fitness_improvement_epsilon:
            self._best_fitness_seen = current_best
            self._gens_since_improvement = 0
        else:
            self._gens_since_improvement += 1

        # Pure-PPO mode: no mutation, no crossover, no stale restart.
        # Clone the post-PPO elite's state_dict into every population
        # slot so every worker next generation runs the same policy.
        # The PPO update happened upstream (in the trainer's
        # `_reinforce_update`) before evolve() was called; this just
        # broadcasts those updated weights to the whole "population".
        if self.pure_ppo_mode:
            best = self.population[0]
            new_population = []
            for _ in range(self.population_size):
                new_population.append(Genome(
                    genome_id=self._new_genome_id(),
                    state_dict={k: v.clone() for k, v in best.state_dict.items()},
                    generation=self.generation + 1,
                    parent_ids=(best.genome_id,),
                    # Preserve the elite's name — pure PPO is "one
                    # policy persists across generations", so showing
                    # the same name makes the GUI semantics match.
                    name=best.name,
                    # Every clone holds an identical state_dict, so
                    # every slot's "true" fitness == best.fitness.
                    # Keeping the invariant intact across the whole
                    # population (not just slot 0) means any future
                    # consumer that sorts by fitness before the next
                    # eval sees a consistent score.
                    fitness=best.fitness,
                ))
            self.population = new_population
            self.generation += 1
            return

        # Elitism: top N survive
        num_elite = max(1, int(self.elite_fraction * self.population_size))
        elite = self.population[:num_elite]

        # Fill the rest via tournament selection + crossover + mutation
        new_population = list(elite)  # elites carry over unchanged

        while len(new_population) < self.population_size:
            parent_a = self._tournament_select()
            # Exclude parent_a so b can't be the same genome instance.
            # See `_tournament_select` for why this matters when several
            # population slots share state — without it, crossover
            # collapses to "child = parent_a" and mutation is the only
            # source of new variation.
            parent_b = self._tournament_select(exclude=parent_a)
            child_state = self._crossover(parent_a.state_dict, parent_b.state_dict)
            child_state = self._mutate(child_state)
            new_population.append(Genome(
                genome_id=self._new_genome_id(),
                state_dict=child_state,
                generation=self.generation + 1,
                parent_ids=(parent_a.genome_id, parent_b.genome_id),
                name=self._fresh_name(),
            ))

        # Stale-best restart: the best-seen fitness has been stuck for
        # `stale_gens_before_restart` generations, so replace the
        # bottom-ranked non-elite children with freshly-initialised
        # networks to inject diversity. Elites are preserved so the
        # current best solution isn't lost.
        if (
            self.stale_gens_before_restart > 0
            and self._gens_since_improvement >= self.stale_gens_before_restart
        ):
            n_restart = int(self.restart_fraction * self.population_size)
            n_restart = min(n_restart, self.population_size - num_elite)
            if n_restart > 0:
                log.info(
                    "GA stale-best restart: best fitness %.3f stuck for %d gens; "
                    "replacing %d bottom genomes with fresh random weights.",
                    self._best_fitness_seen,
                    self._gens_since_improvement,
                    n_restart,
                )
                for i in range(n_restart):
                    net = self.network_factory()
                    new_population[-(i + 1)] = Genome(
                        genome_id=self._new_genome_id(),
                        state_dict=copy.deepcopy(net.state_dict()),
                        generation=self.generation + 1,
                        name=self._fresh_name(),
                    )
                # Reset the staleness counter so we don't restart every
                # subsequent gen until fitness happens to climb.
                self._gens_since_improvement = 0

        self.population = new_population
        self.generation += 1

    def _tournament_select(self, exclude: Optional[Genome] = None) -> Genome:
        """Pick K random genomes, return the fittest. K is clamped to the
        current population size so tiny populations still work.

        `exclude` lets the caller pass a parent already chosen for
        crossover so the second pick returns a different genome —
        important when several population slots hold IDENTICAL state
        dicts (the `preserve_elite_diversity=False` path clones `best`
        into the top-N slots). Picking the same clone twice would
        otherwise make crossover return parent_a unchanged (the per-
        parameter coin-flip is meaningless when both parents agree on
        every weight), injecting zero diversity.
        """
        k = min(self.tournament_size, len(self.population))
        candidates = random.sample(self.population, k)
        if exclude is not None:
            non_excluded = [g for g in candidates if g is not exclude]
            if non_excluded:
                candidates = non_excluded
        return max(candidates, key=lambda g: g.fitness)

    def _crossover(self, parent_a: dict, parent_b: dict) -> dict:
        """Uniform crossover: per-parameter coin flip between parents."""
        child = {}
        for key in parent_a:
            tensor = parent_a[key]
            # `torch.rand_like` requires a float dtype. PolicyNetwork has
            # only float weights today, but BatchNorm-style integer
            # buffers (e.g. `num_batches_tracked`) sneak in as soon as
            # someone adds a normalisation layer. Build the mask from a
            # float tensor of matching shape so the call doesn't crash
            # in that scenario; integer state survives unchanged from
            # parent_a (deterministic — identical between parents anyway
            # since they were both seeded from the same architecture).
            if tensor.is_floating_point():
                # Parents may disagree on keys when one was modified in
                # _reinforce_update (which writes back the CURRENT
                # PolicyNetwork's full state_dict — including any keys
                # added since the checkpoint was saved, e.g. value_head
                # added with PPO+GAE on 2026-04-21) and the other was
                # loaded from a pre-add checkpoint. Fall back to
                # parent_a's value when parent_b is missing the key so
                # population evolution continues cleanly. The diverged
                # key will reconcile: every elite promoted through
                # REINFORCE carries forward the full state_dict, so
                # within a few generations all genomes have it.
                b_val = parent_b.get(key, tensor)
                # If parent_b's tensor diverges in shape (e.g., one parent
                # was built with bias=True after the other was saved
                # without it), torch.where would crash. Fall back to
                # parent_a's tensor — same logic as the missing-key path
                # above. Reconciles within a few generations as the elite
                # propagates the new shape.
                if b_val.shape != tensor.shape:
                    b_val = tensor
                mask = torch.rand_like(tensor) < 0.5
                child[key] = torch.where(mask, tensor, b_val)
            else:
                child[key] = tensor.clone()
        return child

    def _mutate(self, state_dict: dict) -> dict:
        """Add Gaussian noise to a fraction of weights.

        The previous implementation chose mutation per-tensor: with
        probability `mutation_rate` an ENTIRE layer's weights got
        Gaussian noise added; otherwise the whole layer carried over
        unchanged. That's coarse — at `mutation_std=0.05` it's either
        a hammer to a whole conv kernel or nothing at all.

        Per-element mutation gives finer-grained exploration: each
        weight is independently perturbed with probability
        `mutation_rate`, with the same standard deviation. Average
        wall-clock cost is unchanged (same Gaussian draw count); the
        gradient of evolutionary search is just smoother.
        """
        mutated = {}
        for key, tensor in state_dict.items():
            if not tensor.is_floating_point():
                # Integer buffers (BN counters etc.) don't accept noise.
                mutated[key] = tensor.clone()
                continue
            mask = (torch.rand_like(tensor) < self.mutation_rate).to(tensor.dtype)
            if self.adaptive_mutation_scale:
                # Scale noise by this tensor's natural std so the policy
                # head (orthogonal init gain=0.01) and the trunk (gain=√2)
                # both receive mutation noise proportional to their
                # weight magnitude. Numerics: clamp the std lower bound
                # so an all-zero tensor (e.g. freshly-init bias=0) gets
                # SOME noise instead of zero — without that, mutation
                # becomes a no-op for that tensor forever.
                with torch.no_grad():
                    scale = tensor.std().clamp(min=1e-3)
                noise = torch.randn_like(tensor) * self.mutation_std * scale * mask
            else:
                noise = torch.randn_like(tensor) * self.mutation_std * mask
            mutated[key] = tensor + noise
        return mutated

    def best_genome(self) -> Genome:
        """Return the fittest genome in the current population."""
        return max(self.population, key=lambda g: g.fitness)

    def save_checkpoint(
        self, path: str, extra_state: Optional[dict] = None,
    ) -> None:
        """Pickle the entire population to disk.

        `extra_state` (optional) merges trainer-owned resume state --
        RNG streams, the shared Adam's state_dict, the RND module's
        state_dict -- into the payload under `trainer_state`. F4
        (2026-12-17): without it a GA resume silently reseeded every
        stochastic stream (python/numpy/torch -- `_capture_rng_state`'s
        whole raison d'être) and dropped the optimizer moments and the
        RND novelty memory, so "resume" restarted the learning state
        while the population weights carried on. The vanilla path's
        CheckpointManager.save_iter has persisted all three since its
        own fix; the GA save is now held to the same contract."""
        payload = {
            "generation": self.generation,
            # Format marker (2026-12-17 audit): lets a future loader
            # refuse a payload it can't fully interpret instead of
            # loading it partially. `load_checkpoint` tolerates its
            # absence (legacy checkpoints).
            "format_version": 1,
            "population": [
                {
                    "genome_id": g.genome_id,
                    "state_dict": g.state_dict,
                    "fitness": g.fitness,
                    "generation": g.generation,
                    "parent_ids": g.parent_ids,
                    "name": g.name,
                }
                for g in self.population
            ],
            "next_genome_id": self._next_genome_id,
            # Persist the namer counter so cycle suffixes ("Brutus-2",
            # "Brutus-3", ...) don't collide on resume after the pool
            # of unique base names has been exhausted. Without this,
            # a long-running session that loops the name pool produces
            # duplicate names across checkpoint boundaries.
            "namer_used_count": getattr(self._namer, "_used_count", 0),
            # Stale-restart counters — without these the restart heuristic
            # would re-trigger on the very next generation after resume
            # because best_fitness_seen reset to -inf and any "improvement"
            # arrives within the first eval, but gens_since_improvement
            # also reset to 0, which means stale_gens_before_restart can
            # be over-counted when the source run was already deep in a
            # plateau.
            "best_fitness_seen": float(self._best_fitness_seen)
                if self._best_fitness_seen != float("-inf") else None,
            "gens_since_improvement": int(self._gens_since_improvement),
        }
        if extra_state:
            payload["trainer_state"] = dict(extra_state)
        torch.save(payload, path)

    def load_checkpoint(self, path: str) -> dict:
        """Restore population from disk.

        Returns the full checkpoint payload dict so the caller (the
        trainer's GA resume block) can consume trainer-owned extras
        (`trainer_state`: RNG streams / optimizer / RND) that this
        class deliberately does not interpret. Pre-2026-12-17 callers
        that ignored the return value are unaffected."""
        # weights_only=False required because the checkpoint stores a dict
        # with nested state_dicts; torch>=2.6 defaults it to True and rejects.
        data = torch.load(path, map_location="cpu", weights_only=False)
        # Format-version gate (2026-12-17 audit): absent = legacy
        # unversioned checkpoint, accepted as always; present and newer
        # than this loader supports → ValueError naming the file and the
        # supported version, BEFORE any GA state is mutated.
        fmt = data.get("format_version")
        if fmt is not None and int(fmt) > 1:
            raise ValueError(
                f"checkpoint {path} was written with format_version "
                f"{int(fmt)}; this loader supports version 1 and older "
                f"unversioned payloads"
            )
        self.generation = data["generation"]
        self._next_genome_id = data["next_genome_id"]
        # Restore the namer's progress through the cycle counter (see
        # save_checkpoint). Older checkpoints without this key just
        # restart at zero, which is the prior behavior.
        self._namer._used_count = int(data.get("namer_used_count", 0))
        # Restore stale-restart counters (see save_checkpoint).
        bfs = data.get("best_fitness_seen")
        self._best_fitness_seen = float(bfs) if bfs is not None else float("-inf")
        self._gens_since_improvement = int(data.get("gens_since_improvement", 0))
        self.population = [
            Genome(
                genome_id=g["genome_id"],
                state_dict=g["state_dict"],
                fitness=g["fitness"],
                generation=g["generation"],
                parent_ids=tuple(g["parent_ids"]),
                # Back-compat: checkpoints from before names existed have
                # no `name` key. Synthesise a fresh one so the rest of the
                # pipeline never has to handle empty-string names.
                name=g.get("name") or self._namer.next_name(),
            )
            for g in data["population"]
        ]
        return data
