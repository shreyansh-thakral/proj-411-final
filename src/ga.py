"""Method 2: Genetic algorithm (PyGAD) over the schedule *shape* s (report Sec. 4.2).

Each individual s (30 genes) is mapped to a feasible schedule d = t s that uses
exactly the organ-at-risk budget c (Eq. 14) with every daily dose <= D_MAX
(model.rescale_capped), so no constraints or penalties are given to PyGAD.
Fitness = -Y(d) because PyGAD maximizes.
"""
import time

import numpy as np
import pygad

from . import model
from .params import N, TumourCase

# GA settings (report Sec. 4.2; starting values, not tuned). Verified against PyGAD 3.9.2:
# random mutation with mutation_by_replacement=False ADDS U(-0.1, 0.1) to 3 of 30 genes.
GA_SETTINGS = dict(
    sol_per_pop=100,
    num_parents_mating=50,
    parent_selection_type="tournament",
    K_tournament=3,
    crossover_type="uniform",
    mutation_type="random",
    mutation_percent_genes=10,
    random_mutation_min_val=-0.1,
    random_mutation_max_val=0.1,
    mutation_by_replacement=False,
    keep_elitism=2,
    init_range_low=0.0,
    init_range_high=1.0,
)


def shape_to_dose(s):
    """Clip negative genes to 0, then rescale to the budget with the daily cap
    (zero shape -> zero dose)."""
    return model.rescale_capped(np.maximum(np.asarray(s, dtype=float), 0.0))


def run_ga(case: TumourCase, seed: int, num_generations: int = 300):
    """Run one GA. Returns a dict with the best schedule and per-generation history."""
    calls = [0]

    def fitness_func(ga_instance, solution, solution_idx):
        calls[0] += 1
        return -model.Y(shape_to_dose(solution), case)

    hist = {"gen": [], "best_Y": [], "mean_Y": [], "calls": []}

    def on_fitness(ga, fitness):
        """Logs one evaluated population (gen 0 = initial). Returns None, so fitness is unchanged."""
        hist["gen"].append(len(hist["gen"]))
        hist["best_Y"].append(float(-np.max(fitness)))
        hist["mean_Y"].append(float(-np.mean(fitness)))
        hist["calls"].append(calls[0])

    ga = pygad.GA(
        num_generations=num_generations, num_genes=N, fitness_func=fitness_func,
        on_fitness=on_fitness, random_seed=seed, suppress_warnings=True,
        **GA_SETTINGS,
    )
    t0 = time.perf_counter()
    ga.run()
    elapsed = time.perf_counter() - t0
    on_fitness(ga, ga.last_generation_fitness)   # PyGAD does not call it for the final population

    s_best, _, _ = ga.best_solution(pop_fitness=ga.last_generation_fitness)
    d = shape_to_dose(s_best)
    return {
        "method": "GA", "case": case.name, "seed": seed,
        "d": d.tolist(), "Y": float(model.Y(d, case)),
        "oar_bed": float(model.oar_bed(d)), "min_d": float(d.min()),
        "fitness_calls": calls[0], "time_s": elapsed,
        "history": hist,
    }
