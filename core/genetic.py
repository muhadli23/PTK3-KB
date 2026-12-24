"""Implementasi Genetic Algorithm untuk optimasi urutan 8 zona target pukulan."""

from dataclasses import dataclass
import random
import time
from typing import List, Tuple

from config import GAConfig
from core.evaluator import SequenceEvaluation, TacticalEvaluator


@dataclass
class GAResult:
    """Hasil satu kali eksekusi Genetic Algorithm."""

    config: GAConfig
    seed: int
    best_sequence: Tuple[int, ...]
    best_fitness: float
    best_evaluation: SequenceEvaluation
    history_best: List[float]
    history_mean: List[float]
    convergence_gen: int
    total_evaluations: int
    execution_time_ms: float


def order_crossover_ox1(
    parent1: List[int], parent2: List[int], rng: random.Random
) -> Tuple[List[int], List[int]]:
    """Order Crossover (OX1) khusus representasi permutasi tanpa duplikasi."""
    size = len(parent1)
    cut1, cut2 = sorted(rng.sample(range(size), 2))

    def build_child(p_a: List[int], p_b: List[int]) -> List[int]:
        child = [-1] * size
        segment = p_a[cut1 : cut2 + 1]
        child[cut1 : cut2 + 1] = segment
        in_segment = set(segment)

        # Isi gen tersisa mengikuti urutan relatif pada p_b mulai setelah cut2
        fill_values = [g for g in (p_b[cut2 + 1 :] + p_b[: cut2 + 1]) if g not in in_segment]
        pos = (cut2 + 1) % size
        for val in fill_values:
            child[pos] = val
            pos = (pos + 1) % size
        return child

    return build_child(parent1, parent2), build_child(parent2, parent1)


def swap_mutation(chrom: List[int], rng: random.Random) -> List[int]:
    """Mutasi pertukaran dua posisi gen acak pada kromosom permutasi."""
    mutated = chrom.copy()
    i, j = rng.sample(range(len(mutated)), 2)
    mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated


def tournament_select(
    population: List[List[int]],
    fitnesses: List[float],
    tournament_size: int,
    rng: random.Random,
) -> List[int]:
    """Seleksi turnamen mengambil individu terbaik dari k kandidat acak."""
    indices = rng.sample(range(len(population)), tournament_size)
    best_idx = max(indices, key=lambda idx: fitnesses[idx])
    return population[best_idx].copy()


def run_genetic_algorithm(
    evaluator: TacticalEvaluator, config: GAConfig, seed: int
) -> GAResult:
    """Menjalankan Genetic Algorithm untuk mencari permutasi 8 target paling optimal."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    n_genes = evaluator.num_zones
    base_genes = list(range(n_genes))

    # Inisialisasi populasi permutasi acak
    population: List[List[int]] = []
    for _ in range(config.pop_size):
        chrom = base_genes.copy()
        rng.shuffle(chrom)
        population.append(chrom)

    fitnesses = [evaluator.evaluate_fast(c) for c in population]
    total_evals = len(population)

    best_idx = max(range(len(population)), key=lambda i: fitnesses[i])
    best_chrom = population[best_idx].copy()
    best_fit = fitnesses[best_idx]
    convergence_gen = 0

    history_best: List[float] = [best_fit]
    history_mean: List[float] = [sum(fitnesses) / len(fitnesses)]

    for gen in range(1, config.generations + 1):
        # Elitism: pertahankan individu terbaik ke generasi berikutnya
        ranked_indices = sorted(
            range(len(population)), key=lambda i: fitnesses[i], reverse=True
        )
        next_pop: List[List[int]] = [
            population[i].copy() for i in ranked_indices[: config.elitism]
        ]

        while len(next_pop) < config.pop_size:
            p1 = tournament_select(population, fitnesses, config.tournament_size, rng)
            p2 = tournament_select(population, fitnesses, config.tournament_size, rng)

            if rng.random() < config.crossover_rate:
                c1, c2 = order_crossover_ox1(p1, p2, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            if rng.random() < config.mutation_rate:
                c1 = swap_mutation(c1, rng)
            if rng.random() < config.mutation_rate:
                c2 = swap_mutation(c2, rng)

            next_pop.append(c1)
            if len(next_pop) < config.pop_size:
                next_pop.append(c2)

        population = next_pop
        fitnesses = [evaluator.evaluate_fast(c) for c in population]
        total_evals += len(population)

        gen_best_idx = max(range(len(population)), key=lambda i: fitnesses[i])
        gen_best_fit = fitnesses[gen_best_idx]
        if gen_best_fit > best_fit + 1e-12:
            best_fit = gen_best_fit
            best_chrom = population[gen_best_idx].copy()
            convergence_gen = gen

        history_best.append(best_fit)
        history_mean.append(sum(fitnesses) / len(fitnesses))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    best_eval = evaluator.evaluate_detailed(best_chrom)

    return GAResult(
        config=config,
        seed=seed,
        best_sequence=tuple(best_chrom),
        best_fitness=best_fit,
        best_evaluation=best_eval,
        history_best=history_best,
        history_mean=history_mean,
        convergence_gen=convergence_gen,
        total_evaluations=total_evals,
        execution_time_ms=elapsed_ms,
    )
