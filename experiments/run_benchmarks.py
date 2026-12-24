"""Skrip benchmark lengkap untuk seluruh suite pengujian sesuai panduan Tugas Besar."""

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from config import AppConfig, load_config
from core.astar import AStarResult, astar_search
from core.bruteforce import BruteForceResult, run_brute_force
from core.court import BadmintonCourt
from core.evaluator import TacticalEvaluator
from core.fuzzy import BadmintonFuzzySystem, FuzzyResult
from core.genetic import GAResult, run_genetic_algorithm
from viz.plots import (
    plot_astar_metrics,
    plot_astar_paths,
    plot_fuzzy_behavior_proof,
    plot_fuzzy_memberships,
    plot_fuzzy_surface,
    plot_ga_convergence,
    plot_ga_vs_bruteforce,
)


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_all_benchmarks(
    config_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    verbose: bool = True,
) -> Dict:
    """Menjalankan seluruh suite pengujian (A* 20x, Fuzzy, Bukti Fuzzy, GA 4x5, Brute Force)."""
    cfg: AppConfig = load_config(config_path)
    out_path = Path(output_dir or cfg.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    court = BadmintonCourt(cfg)
    fuzzy = BadmintonFuzzySystem()
    evaluator = TacticalEvaluator(court, fuzzy, cfg)

    # =========================================================================
    # 1. PENGUJIAN A* (6 Pasangan Titik, rata-rata >= 10x eksekusi sesuai V.1)
    # =========================================================================
    repeats = max(10, cfg.astar_repeats)
    astar_entries: List[Tuple[str, AStarResult]] = []
    astar_rows: List[Dict] = []

    for pair in cfg.astar_test_pairs:
        times_ms: List[float] = []
        first_res: Optional[AStarResult] = None
        for _ in range(repeats):
            res = astar_search(court, pair["start"], pair["goal"], allow_diagonal=True)
            times_ms.append(res.execution_time_ms)
            if first_res is None:
                first_res = res

        assert first_res is not None
        mean_t = float(np.mean(times_ms))
        std_t = float(np.std(times_ms))
        avg_res = AStarResult(
            start=first_res.start,
            goal=first_res.goal,
            path=first_res.path,
            path_length=first_res.path_length,
            total_cost=first_res.total_cost,
            nodes_expanded=first_res.nodes_expanded,
            execution_time_ms=mean_t,
            found=first_res.found,
        )
        astar_entries.append((pair["name"], avg_res))
        astar_rows.append(
            {
                "test_name": pair["name"],
                "start": str(pair["start"]),
                "goal": str(pair["goal"]),
                "found": first_res.found,
                "path_length": first_res.path_length,
                "total_cost": round(first_res.total_cost, 4),
                "nodes_expanded": first_res.nodes_expanded,
                "repeats": repeats,
                "mean_time_ms": round(mean_t, 4),
                "std_time_ms": round(std_t, 4),
                "description": pair["desc"],
            }
        )

    _write_csv(out_path / "astar_results.csv", list(astar_rows[0].keys()), astar_rows)
    plot_astar_paths(court, astar_entries, out_path / "astar_paths.png")
    plot_astar_metrics(astar_entries, out_path / "astar_metrics.png", repeats=repeats)

    # =========================================================================
    # 2. PENGUJIAN LOGIKA FUZZY (9 Kombinasi Input termasuk Nilai Batas)
    # =========================================================================
    fuzzy_entries: List[Tuple[str, FuzzyResult]] = []
    fuzzy_rows: List[Dict] = []
    for case in cfg.fuzzy_test_cases:
        res = fuzzy.evaluate(case["distance"], case["readiness"])
        fuzzy_entries.append((case["name"], res))
        fired_str = "; ".join(
            f"({d},{r})->{o}:{a:.2f}" for d, r, o, a in res.fired_rules
        )
        fuzzy_rows.append(
            {
                "test_name": case["name"],
                "distance": case["distance"],
                "readiness": case["readiness"],
                "mu_dekat": round(res.dist_memberships["Dekat"], 3),
                "mu_sedang_d": round(res.dist_memberships["Sedang"], 3),
                "mu_jauh": round(res.dist_memberships["Jauh"], 3),
                "mu_rendah_r": round(res.ready_memberships["Rendah"], 3),
                "mu_sedang_r": round(res.ready_memberships["Sedang"], 3),
                "mu_tinggi_r": round(res.ready_memberships["Tinggi"], 3),
                "effectiveness_score": round(res.effectiveness, 4),
                "category": res.category,
                "fired_rules": fired_str,
            }
        )

    _write_csv(out_path / "fuzzy_results.csv", list(fuzzy_rows[0].keys()), fuzzy_rows)
    plot_fuzzy_memberships(fuzzy, out_path / "fuzzy_membership.png")
    plot_fuzzy_surface(fuzzy, fuzzy_entries, out_path / "fuzzy_surface.png")

    # =========================================================================
    # 3. BUKTI PERUBAHAN PERILAKU SISTEM AKIBAT MASUKAN FUZZY (IV.C)
    # =========================================================================
    fuzzy_behavior_rows: List[Dict] = []
    for scen in cfg.fuzzy_behavior_scenarios:
        ev_s = TacticalEvaluator(
            court, fuzzy, cfg, readiness_offset=float(scen["readiness_offset"])
        )
        bf_s = run_brute_force(ev_s, top_k=1)
        ga_s = run_genetic_algorithm(ev_s, cfg.ga_test_configs[0], seed=cfg.ga_seeds[0])
        fuzzy_behavior_rows.append(
            {
                "scenario_id": scen["id"],
                "scenario_label": scen["label"],
                "readiness_offset": scen["readiness_offset"],
                "bf_sequence": " -> ".join(bf_s.best_evaluation.zone_codes),
                "bf_fitness": round(bf_s.best_fitness, 4),
                "bf_avg_effectiveness": round(bf_s.best_evaluation.avg_effectiveness, 4),
                "bf_total_cost": round(bf_s.best_evaluation.total_movement_cost, 4),
                "ga_sequence": " -> ".join(ga_s.best_evaluation.zone_codes),
                "ga_fitness": round(ga_s.best_fitness, 4),
                "description": scen["desc"],
            }
        )

    _write_csv(
        out_path / "fuzzy_behavior_proof.csv",
        list(fuzzy_behavior_rows[0].keys()),
        fuzzy_behavior_rows,
    )
    plot_fuzzy_behavior_proof(fuzzy_behavior_rows, out_path / "fuzzy_behavior_proof.png")

    # =========================================================================
    # 4. PENGUJIAN BRUTE FORCE (Seluruh 8! = 40.320 Permutasi)
    # =========================================================================
    bf_result: BruteForceResult = run_brute_force(evaluator, top_k=5)

    # =========================================================================
    # 5. PENGUJIAN GENETIC ALGORITHM (4 Konfigurasi x 5 Seed = 20 Run)
    # =========================================================================
    ga_grouped: Dict[str, List[GAResult]] = {}
    ga_detail_rows: List[Dict] = []
    ga_summary_rows: List[Dict] = []
    best_overall_ga: Optional[GAResult] = None

    for ga_cfg in cfg.ga_test_configs:
        runs: List[GAResult] = []
        for seed in cfg.ga_seeds:
            ga_res = run_genetic_algorithm(evaluator, ga_cfg, seed)
            runs.append(ga_res)
            if best_overall_ga is None or ga_res.best_fitness > best_overall_ga.best_fitness:
                best_overall_ga = ga_res

            gap_pct = (
                (bf_result.best_fitness - ga_res.best_fitness) / bf_result.best_fitness
            ) * 100.0
            is_optimal = abs(bf_result.best_fitness - ga_res.best_fitness) < 1e-9

            ga_detail_rows.append(
                {
                    "config": ga_cfg.name,
                    "pop_size": ga_cfg.pop_size,
                    "generations": ga_cfg.generations,
                    "crossover_rate": ga_cfg.crossover_rate,
                    "mutation_rate": ga_cfg.mutation_rate,
                    "seed": seed,
                    "best_sequence": " -> ".join(ga_res.best_evaluation.zone_codes),
                    "best_fitness": round(ga_res.best_fitness, 4),
                    "avg_effectiveness": round(ga_res.best_evaluation.avg_effectiveness, 4),
                    "total_movement_cost": round(ga_res.best_evaluation.total_movement_cost, 4),
                    "gap_to_bf_pct": round(gap_pct, 4),
                    "reached_global_opt": is_optimal,
                    "convergence_gen": ga_res.convergence_gen,
                    "evaluations": ga_res.total_evaluations,
                    "execution_time_ms": round(ga_res.execution_time_ms, 3),
                }
            )

        ga_grouped[ga_cfg.name] = runs
        fits = [r.best_fitness for r in runs]
        times = [r.execution_time_ms for r in runs]
        conv_gens = [r.convergence_gen for r in runs]
        opt_hits = sum(1 for f in fits if abs(bf_result.best_fitness - f) < 1e-9)
        mean_fit = float(np.mean(fits))
        mean_time = float(np.mean(times))
        mean_gap = ((bf_result.best_fitness - mean_fit) / bf_result.best_fitness) * 100.0

        ga_summary_rows.append(
            {
                "method": ga_cfg.name,
                "label": ga_cfg.label,
                "best_fitness": round(float(np.max(fits)), 4),
                "mean_fitness": round(mean_fit, 4),
                "std_fitness": round(float(np.std(fits)), 4),
                "mean_gap_to_bf_pct": round(mean_gap, 4),
                "optimal_hit_rate_pct": round(100.0 * opt_hits / len(runs), 1),
                "mean_convergence_gen": round(float(np.mean(conv_gens)), 1),
                "mean_time_ms": round(mean_time, 3),
                "speedup_vs_bf": round(bf_result.execution_time_ms / max(mean_time, 1e-6), 2),
            }
        )

    ga_summary_rows.append(
        {
            "method": "Brute_Force",
            "label": f"Brute Force Eksak ({bf_result.total_permutations:,} permutasi)",
            "best_fitness": round(bf_result.best_fitness, 4),
            "mean_fitness": round(bf_result.best_fitness, 4),
            "std_fitness": 0.0,
            "mean_gap_to_bf_pct": 0.0,
            "optimal_hit_rate_pct": 100.0,
            "mean_convergence_gen": 0.0,
            "mean_time_ms": round(bf_result.execution_time_ms, 3),
            "speedup_vs_bf": 1.0,
        }
    )

    _write_csv(out_path / "ga_runs_detail.csv", list(ga_detail_rows[0].keys()), ga_detail_rows)
    _write_csv(
        out_path / "bruteforce_comparison.csv",
        list(ga_summary_rows[0].keys()),
        ga_summary_rows,
    )

    rally_rows = []
    for step in bf_result.best_evaluation.steps:
        rally_rows.append(
            {
                "step": step.step_index,
                "target_code": step.zone.code,
                "target_name": step.zone.name,
                "agent_from": str(step.agent_from),
                "agent_to": str(step.agent_to),
                "astar_steps": step.astar.path_length,
                "astar_cost": round(step.astar.total_cost, 4),
                "opp_from": str(step.opponent_from),
                "opp_to": str(step.opponent_to),
                "opp_distance": round(step.opponent_distance, 3),
                "opp_readiness": round(step.opponent_readiness, 2),
                "fuzzy_effectiveness": round(step.fuzzy.effectiveness, 3),
                "fuzzy_category": step.fuzzy.category,
            }
        )
    _write_csv(out_path / "optimal_rally_steps.csv", list(rally_rows[0].keys()), rally_rows)

    plot_ga_convergence(ga_grouped, bf_result, out_path / "ga_convergence.png")
    plot_ga_vs_bruteforce(ga_grouped, bf_result, out_path / "ga_vs_bruteforce.png")

    summary_payload = {
        "config_source": cfg.source_path,
        "astar_repeats": repeats,
        "court_summary": court.terrain_summary(),
        "fuzzy_behavior_proof": fuzzy_behavior_rows,
        "bruteforce": {
            "total_permutations": bf_result.total_permutations,
            "best_sequence": bf_result.best_evaluation.zone_codes,
            "best_fitness": round(bf_result.best_fitness, 4),
            "avg_effectiveness": round(bf_result.best_evaluation.avg_effectiveness, 4),
            "total_movement_cost": round(bf_result.best_evaluation.total_movement_cost, 4),
            "worst_fitness": round(bf_result.worst_fitness, 4),
            "mean_fitness": round(bf_result.mean_fitness, 4),
            "std_fitness": round(bf_result.std_fitness, 4),
            "median_fitness": round(bf_result.median_fitness, 4),
            "execution_time_ms": round(bf_result.execution_time_ms, 3),
            "top_5": [
                {
                    "sequence": [court.zone_by_id[z].code for z in seq],
                    "fitness": round(fit, 4),
                }
                for seq, fit in bf_result.top_sequences
            ],
        },
        "ga_summary": ga_summary_rows,
    }
    with (out_path / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    if verbose:
        _print_console_report(
            astar_rows,
            fuzzy_rows,
            fuzzy_behavior_rows,
            ga_summary_rows,
            bf_result,
            rally_rows,
            out_path,
            repeats,
        )

    assert best_overall_ga is not None
    return {
        "cfg": cfg,
        "court": court,
        "fuzzy": fuzzy,
        "evaluator": evaluator,
        "bf_result": bf_result,
        "best_ga": best_overall_ga,
        "ga_grouped": ga_grouped,
        "summary": summary_payload,
    }


def _print_console_report(
    astar_rows: List[Dict],
    fuzzy_rows: List[Dict],
    fuzzy_behavior_rows: List[Dict],
    ga_summary_rows: List[Dict],
    bf_result: BruteForceResult,
    rally_rows: List[Dict],
    out_path: Path,
    repeats: int,
) -> None:
    sep = "=" * 82
    print(f"\n{sep}")
    print("  BADMINTON SINGLES TACTICAL AGENT - LAPORAN PENGUJIAN LENGKAP")
    print(sep)

    print(f"\n[1] PENGUJIAN ALGORITMA A* (6 Pasangan Titik, rata-rata {repeats}x eksekusi)")
    print(f"{'Uji':<38} {'Len':>4} {'Cost':>7} {'Nodes':>6} {'Mean(ms)':>10} {'Std(ms)':>9}")
    print("-" * 78)
    for r in astar_rows:
        print(
            f"{r['test_name']:<38} {r['path_length']:>4} {r['total_cost']:>7.2f} "
            f"{r['nodes_expanded']:>6} {r['mean_time_ms']:>10.4f} {r['std_time_ms']:>9.4f}"
        )

    print("\n[2] PENGUJIAN LOGIKA FUZZY MAMDANI (9 Kombinasi Input termasuk Nilai Batas)")
    print(f"{'Kasus Uji':<34} {'Jarak':>6} {'Siap':>6} {'Efektif':>9} {'Kategori':>10}")
    print("-" * 70)
    for r in fuzzy_rows:
        print(
            f"{r['test_name']:<34} {r['distance']:>6.1f} {r['readiness']:>6.1f} "
            f"{r['effectiveness_score']:>9.2f} {r['category']:>10}"
        )

    print("\n[3] BUKTI PENGARUH KELUARAN FUZZY TERHADAP URUTAN TARGET OPTIMAL")
    print(f"{'Skenario Masukan Fuzzy':<30} {'Fit':>7} {'Eff':>6} {'Cost':>6}  Urutan Optimal")
    print("-" * 82)
    for r in fuzzy_behavior_rows:
        print(
            f"{r['scenario_label']:<30} {r['bf_fitness']:>7.2f} "
            f"{r['bf_avg_effectiveness']:>6.2f} {r['bf_total_cost']:>6.2f}  {r['bf_sequence']}"
        )

    print("\n[4] PENGUJIAN GENETIC ALGORITHM (4 Konfigurasi x 5 Seed) vs BRUTE FORCE")
    print(f"{'Metode':<14} {'Best':>8} {'Mean':>8} {'Std':>7} {'Gap(%)':>8} {'Opt%':>7} {'Time(ms)':>10} {'Speedup':>8}")
    print("-" * 78)
    for r in ga_summary_rows:
        print(
            f"{r['method']:<14} {r['best_fitness']:>8.3f} {r['mean_fitness']:>8.3f} "
            f"{r['std_fitness']:>7.3f} {r['mean_gap_to_bf_pct']:>8.3f} "
            f"{r['optimal_hit_rate_pct']:>6.1f}% {r['mean_time_ms']:>10.2f} {r['speedup_vs_bf']:>7.2f}x"
        )

    print("\n[5] RINCIAN URUTAN OPTIMAL GLOBAL (BRUTE FORCE - 40.320 PERMUTASI)")
    seq_str = " -> ".join(bf_result.best_evaluation.zone_codes)
    print(f"    Urutan Terbaik   : {seq_str}")
    print(f"    Fitness Global   : {bf_result.best_fitness:.4f} (Min={bf_result.worst_fitness:.2f}, Mean={bf_result.mean_fitness:.2f})")
    print(f"    Rata2 Efektivitas: {bf_result.best_evaluation.avg_effectiveness:.2f} / 100")
    print(f"    Total Biaya A*   : {bf_result.best_evaluation.total_movement_cost:.2f}")
    print(f"\n{'Step':>4} {'Target':<22} {'A*Cost':>7} {'Dist':>6} {'Ready':>6} {'Fuzzy':>7} {'Kat':>8}")
    print("-" * 68)
    for r in rally_rows:
        tgt = f"{r['target_code']} {r['target_name']}"
        print(
            f"{r['step']:>4} {tgt:<22} {r['astar_cost']:>7.2f} {r['opp_distance']:>6.2f} "
            f"{r['opp_readiness']:>6.1f} {r['fuzzy_effectiveness']:>7.2f} {r['fuzzy_category']:>8}"
        )

    print(f"\nSeluruh grafik PNG dan tabel CSV tersimpan di: {out_path.resolve()}\n")


if __name__ == "__main__":
    run_all_benchmarks()
