"""
evolution.py — Module 3: NSGA-II Evolutionary Search (DEAP + Pymoo).

Orchestrates the multi-objective genetic algorithm:
  • Custom crossover / mutation operators for tuple-valued genes
  • Generational NSGA-II loop using Pymoo's non-dominated sorting
    and crowding distance for environmental selection
  • Pareto-front extraction and compromise-solution selector
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader

from deap import base, tools

# Pymoo utilities for non-dominated sorting & crowding distance
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.operators.survival.rank_and_crowding import RankAndCrowding

from genome import setup_deap_toolbox, get_quantizable_layers
from fitness import evaluate_individual, _evaluate_accuracy


# ──────────────────────────────────────────────────────────────────────
# Custom Genetic Operators (tuple-gene aware)
# ──────────────────────────────────────────────────────────────────────

def cx_two_point_tuple(
    ind1: list,
    ind2: list,
) -> tuple[list, list]:
    """
    Two-point crossover that respects tuple gene structure.

    DEAP's built-in ``cxTwoPoint`` works on lists of any type, so tuple
    genes are swapped atomically.  This thin wrapper just adds a guard
    for minimum-length individuals.
    """
    size = min(len(ind1), len(ind2))
    if size < 2:
        return ind1, ind2

    pt1 = random.randint(1, size - 1)
    pt2 = random.randint(1, size - 1)
    if pt1 > pt2:
        pt1, pt2 = pt2, pt1

    ind1[pt1:pt2], ind2[pt1:pt2] = ind2[pt1:pt2], ind1[pt1:pt2]
    return ind1, ind2


# ──────────────────────────────────────────────────────────────────────
# Pymoo-based Non-Dominated Sorting Helper
# ──────────────────────────────────────────────────────────────────────

def _pymoo_nondominated_sort(
    fitness_array: np.ndarray,
) -> list[list[int]]:
    """
    Apply Pymoo's efficient non-dominated sorting.

    Parameters
    ----------
    fitness_array : ndarray of shape (n_individuals, n_objectives)

    Returns
    -------
    List of fronts, each front being a list of individual indices.
    """
    nds = NonDominatedSorting()
    fronts = nds.do(fitness_array, return_rank=False)
    return [list(f) for f in fronts]


def _crowding_distance(
    fitness_array: np.ndarray,
    front_indices: list[int],
) -> np.ndarray:
    """
    Calculate crowding distance for individuals in a single front.

    Returns
    -------
    ndarray of shape (len(front_indices),) with crowding distances.
    """
    front_fit = fitness_array[front_indices]
    n_points, n_obj = front_fit.shape
    distances = np.zeros(n_points)

    for m in range(n_obj):
        sorted_idx = np.argsort(front_fit[:, m])
        distances[sorted_idx[0]] = np.inf
        distances[sorted_idx[-1]] = np.inf

        f_max = front_fit[sorted_idx[-1], m]
        f_min = front_fit[sorted_idx[0], m]
        denom = f_max - f_min if (f_max - f_min) > 1e-12 else 1e-12

        for i in range(1, n_points - 1):
            distances[sorted_idx[i]] += (
                front_fit[sorted_idx[i + 1], m]
                - front_fit[sorted_idx[i - 1], m]
            ) / denom

    return distances


# ──────────────────────────────────────────────────────────────────────
# Environmental Selection (NSGA-II style)
# ──────────────────────────────────────────────────────────────────────

def _nsga2_select(
    population: list,
    k: int,
) -> list:
    """
    Select *k* individuals from *population* using non-dominated
    sorting + crowding distance (NSGA-II environmental selection).
    """
    fitness_array = np.array(
        [ind.fitness.values for ind in population]
    )
    fronts = _pymoo_nondominated_sort(fitness_array)

    selected: list = []
    for front_indices in fronts:
        if len(selected) + len(front_indices) <= k:
            selected.extend([population[i] for i in front_indices])
        else:
            # Partial front: pick by crowding distance (descending).
            remaining = k - len(selected)
            cd = _crowding_distance(fitness_array, front_indices)
            best_in_front = np.argsort(-cd)[:remaining]
            selected.extend(
                [population[front_indices[i]] for i in best_in_front]
            )
            break

    return selected


# ──────────────────────────────────────────────────────────────────────
# Main NSGA-II Loop
# ──────────────────────────────────────────────────────────────────────

def run_nsga2(
    fp32_model: nn.Module,
    calib_loader: DataLoader,
    val_loader: DataLoader,
    layer_info: list[tuple[str, str]],
    pop_size: int = 50,
    n_gen: int = 20,
    cx_prob: float = 0.7,
    mut_prob: float = 0.3,
    verbose: bool = True,
    device: str = "cpu",
    gen_callback=None,
) -> list:
    """
    Run the NSGA-II evolutionary search for optimal mixed-precision configs.

    Parameters
    ----------
    fp32_model : nn.Module
        The pre-trained FP32 model.
    calib_loader, val_loader : DataLoader
        Calibration and validation data.
    layer_info : list[(name, type_str)]
        Quantizable layers extracted from the model.
    pop_size : int
        Population size (default 50).
    n_gen : int
        Number of generations (default 20).

    Returns
    -------
    pareto_front : list of DEAP individuals
        Non-dominated solutions from the final population.
    """
    import copy as _copy
    from deap import creator

    num_layers = len(layer_info)
    toolbox = setup_deap_toolbox(num_layers)

    # Override mate with our tuple-aware crossover
    toolbox.register("mate", cx_two_point_tuple)

    # Compute FP32 baseline accuracy once (use GPU if available).
    fp32_accuracy = _evaluate_accuracy(fp32_model, val_loader, device=device)
    if verbose:
        print(f"[NSGA-II] FP32 baseline accuracy: {fp32_accuracy:.4f}")

    # Register the fitness evaluator (all metrics are REAL measurements)
    if not hasattr(creator, "FitnessMulti"):
        creator.create(
            "FitnessMulti",
            base.Fitness,
            # Heavily penalize size and latency to push toward 4-bit unless accuracy demands 8-bit
            weights=(-1.0, -15.0, -15.0),
        )
    toolbox.register(
        "evaluate",
        evaluate_individual,
        fp32_model=fp32_model,
        fp32_accuracy=fp32_accuracy,
        calib_loader=calib_loader,
        val_loader=val_loader,
        layer_info=layer_info,
    )

    # ── Initialise population ──
    population = toolbox.population(n=pop_size)

    # Evaluate initial population
    if verbose:
        print(f"[NSGA-II] Evaluating initial population ({pop_size} individuals)...")
    for ind in population:
        ind.fitness.values = toolbox.evaluate(ind)

    # ── Generational loop ──
    for gen in range(1, n_gen + 1):
        # Reproduction: create offspring via crossover + mutation
        offspring = []
        parents = list(population)
        random.shuffle(parents)
        for i in range(0, len(parents) - 1, 2):
            p1 = _copy.deepcopy(parents[i])
            p2 = _copy.deepcopy(parents[i + 1])
            if random.random() < cx_prob:
                p1, p2 = toolbox.mate(p1, p2)
                del p1.fitness.values
                del p2.fitness.values
            if random.random() < mut_prob:
                (p1,) = toolbox.mutate(p1)
                del p1.fitness.values
            if random.random() < mut_prob:
                (p2,) = toolbox.mutate(p2)
                del p2.fitness.values
            offspring.extend([p1, p2])

        # Evaluate offspring that need it
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)

        # Environmental selection (μ+λ): combine parents + offspring,
        # then select pop_size survivors via non-dominated sorting.
        combined = population + offspring
        population = _nsga2_select(combined, pop_size)

        if verbose:
            # Report first-front statistics
            fits = np.array([ind.fitness.values for ind in population])
            fronts = _pymoo_nondominated_sort(fits)
            first_front_size = len(fronts[0]) if fronts else 0
            avg_fit = fits.mean(axis=0)
            print(
                f"  Gen {gen:>3d}/{n_gen} | "
                f"Front-0 size: {first_front_size:>3d} | "
                f"Avg objectives: "
                f"AccLoss={avg_fit[0]:.4f}  "
                f"Size={avg_fit[1]:.4f} MB  "
                f"Lat={avg_fit[2]:.4f} ms"
            )

        if gen_callback is not None:
            fits = np.array([ind.fitness.values for ind in population])
            fronts_cb = _pymoo_nondominated_sort(fits)
            front0_size = len(fronts_cb[0]) if fronts_cb else 0
            avg_f = fits.mean(axis=0)
            best_genomes = [list(population[i]) for i in fronts_cb[0]] if fronts_cb else []
            gen_callback({
                "gen": gen,
                "front0_size": front0_size,
                "avg_acc_loss": float(avg_f[0]),
                "avg_size_mb": float(avg_f[1]),
                "avg_latency_ms": float(avg_f[2]),
                "best_genomes": best_genomes,
                "pop_size": len(population),
                "n_offspring": len(offspring),
                "n_evaluated": len(invalid),
            })

    # ── Extract final Pareto front ──
    fits = np.array([ind.fitness.values for ind in population])
    fronts = _pymoo_nondominated_sort(fits)
    pareto_front = [population[i] for i in fronts[0]]

    if verbose:
        print(f"\n[NSGA-II] Search complete. Pareto front size: {len(pareto_front)}")
        print("  Idx | AccLoss   | Size (MB) | Latency (ms) | Config")
        print("  " + "-" * 70)
        for idx, ind in enumerate(pareto_front):
            f = ind.fitness.values
            config_str = str([(g[0], g[1][:3]) for g in ind])
            print(
                f"  {idx:>3d} | {f[0]:>9.5f} | {f[1]:>9.5f} | {f[2]:>12.4f} | "
                f"{config_str}"
            )

    return pareto_front


# ──────────────────────────────────────────────────────────────────────
# Pareto-Front Compromise Selector
# ──────────────────────────────────────────────────────────────────────

def select_best_compromise(
    pareto_front: list,
) -> Any:
    """
    Pick the Pareto-front individual closest to the ideal point.

    The ideal point is the component-wise minimum across all front
    members.  Distances are computed after min-max normalisation so
    that each objective contributes equally.

    Returns
    -------
    The selected DEAP individual.
    """
    fits = np.array([ind.fitness.values for ind in pareto_front])

    # Normalise each objective to [0, 1]
    f_min = fits.min(axis=0)
    f_max = fits.max(axis=0)
    ranges = f_max - f_min
    ranges[ranges < 1e-12] = 1.0  # avoid division by zero
    normalised = (fits - f_min) / ranges

    # Ideal point in normalised space is the origin
    dists = np.linalg.norm(normalised, axis=1)
    best_idx = int(np.argmin(dists))

    chosen = pareto_front[best_idx]
    f = chosen.fitness.values
    print(
        f"\n[Selection] Chosen compromise (index {best_idx}): "
        f"AccLoss={f[0]:.5f}, Size={f[1]:.5f} MB, Latency={f[2]:.4f} ms"
    )
    return chosen
