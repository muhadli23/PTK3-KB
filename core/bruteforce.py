"""Pencarian eksak Brute Force pada seluruh 8! = 40.320 permutasi urutan target."""

from dataclasses import dataclass
import itertools
import time
from typing import List, Tuple
import numpy as np

from core.evaluator import SequenceEvaluation, TacticalEvaluator


@dataclass
class BruteForceResult:
    """Hasil enumerasi penuh seluruh 40.320 permutasi 8 zona target."""

    total_permutations: int
    best_sequence: Tuple[int, ...]
    best_fitness: float
    best_evaluation: SequenceEvaluation
    worst_sequence: Tuple[int, ...]
    worst_fitness: float
    mean_fitness: float
    std_fitness: float
    median_fitness: float
    top_sequences: List[Tuple[Tuple[int, ...], float]]
    all_fitnesses: np.ndarray
    execution_time_ms: float


def run_brute_force(evaluator: TacticalEvaluator, top_k: int = 5) -> BruteForceResult:
    """Mengevaluasi seluruh 8! = 40.320 kemungkinan urutan target secara eksak."""
    t0 = time.perf_counter()
    n = evaluator.num_zones
    c_start = evaluator.cost_start
    e_start = evaluator.eff_start
    c_mat = evaluator.cost_mat
    e_mat = evaluator.eff_mat
    compute_fit = evaluator.compute_fitness_from_totals

    total = 40320 if n == 8 else int(np.prod(range(1, n + 1)))
    all_fitnesses = np.empty(total, dtype=float)

    best_fit = -float("inf")
    best_seq: Tuple[int, ...] = ()
    worst_fit = float("inf")
    worst_seq: Tuple[int, ...] = ()
    top_list: List[Tuple[Tuple[int, ...], float]] = []

    for idx, perm in enumerate(itertools.permutations(range(n))):
        p0, p1, p2, p3, p4, p5, p6, p7 = perm
        total_cost = (
            c_start[p0]
            + c_mat[p0, p1]
            + c_mat[p1, p2]
            + c_mat[p2, p3]
            + c_mat[p3, p4]
            + c_mat[p4, p5]
            + c_mat[p5, p6]
            + c_mat[p6, p7]
        )
        avg_eff = (
            e_start[p0]
            + e_mat[p0, p1]
            + e_mat[p1, p2]
            + e_mat[p2, p3]
            + e_mat[p3, p4]
            + e_mat[p4, p5]
            + e_mat[p5, p6]
            + e_mat[p6, p7]
        ) * 0.125

        fit, _ = compute_fit(float(total_cost), float(avg_eff))
        all_fitnesses[idx] = fit

        if fit > best_fit:
            best_fit = fit
            best_seq = perm
        if fit < worst_fit:
            worst_fit = fit
            worst_seq = perm

        if len(top_list) < top_k or fit > top_list[-1][1]:
            top_list.append((perm, fit))
            top_list.sort(key=lambda item: item[1], reverse=True)
            if len(top_list) > top_k:
                top_list.pop()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    best_eval = evaluator.evaluate_detailed(best_seq)

    return BruteForceResult(
        total_permutations=total,
        best_sequence=best_seq,
        best_fitness=best_fit,
        best_evaluation=best_eval,
        worst_sequence=worst_seq,
        worst_fitness=worst_fit,
        mean_fitness=float(np.mean(all_fitnesses)),
        std_fitness=float(np.std(all_fitnesses)),
        median_fitness=float(np.median(all_fitnesses)),
        top_sequences=top_list,
        all_fitnesses=all_fitnesses,
        execution_time_ms=elapsed_ms,
    )
