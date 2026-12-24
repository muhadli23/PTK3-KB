"""Unit test verifikasi inti untuk A*, Logika Fuzzy Mamdani, GA, Brute Force, dan config.json."""

import unittest

from config import load_config
from core.astar import astar_search
from core.bruteforce import run_brute_force
from core.court import BadmintonCourt
from core.evaluator import TacticalEvaluator
from core.fuzzy import BadmintonFuzzySystem
from core.genetic import run_genetic_algorithm


class TestBadmintonTacticalAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.court = BadmintonCourt(cls.cfg)
        cls.fuzzy = BadmintonFuzzySystem()
        cls.evaluator = TacticalEvaluator(cls.court, cls.fuzzy, cls.cfg)

    def test_external_config_and_grid_dimensions(self) -> None:
        self.assertEqual(self.court.cols, 15)
        self.assertEqual(self.court.rows, 30)
        self.assertEqual(len(self.court.zones), 8)
        self.assertGreaterEqual(self.cfg.astar_repeats, 10)
        for x in range(self.court.cols):
            self.assertFalse(self.court.is_walkable(x, 14))
            self.assertFalse(self.court.is_walkable(x, 15))

    def test_astar_all_pairs_found_and_valid(self) -> None:
        for pair in self.cfg.astar_test_pairs:
            res = astar_search(self.court, pair["start"], pair["goal"])
            self.assertTrue(res.found, f"Jalur gagal ditemukan untuk {pair['name']}")
            self.assertEqual(res.path[0], pair["start"])
            self.assertEqual(res.path[-1], pair["goal"])
            self.assertEqual(res.path_length, len(res.path) - 1)
            self.assertGreater(res.total_cost, 0.0)
            for px, py in res.path:
                self.assertTrue(self.court.is_walkable(px, py))

    def test_fuzzy_boundaries_and_monotonicity(self) -> None:
        worst = self.fuzzy.evaluate(0.0, 100.0)
        best = self.fuzzy.evaluate(15.0, 0.0)
        mid = self.fuzzy.evaluate(7.5, 50.0)
        self.assertEqual(worst.category, "Rendah")
        self.assertEqual(mid.category, "Sedang")
        self.assertEqual(best.category, "Tinggi")
        self.assertLess(worst.effectiveness, mid.effectiveness)
        self.assertLess(mid.effectiveness, best.effectiveness)

    def test_fuzzy_input_changes_optimal_sequence(self) -> None:
        """Membuktikan syarat IV.C: dua kondisi masukan Fuzzy berbeda menghasilkan urutan berbeda."""
        ev_lelah = TacticalEvaluator(self.court, self.fuzzy, self.cfg, readiness_offset=-25.0)
        ev_bugar = TacticalEvaluator(self.court, self.fuzzy, self.cfg, readiness_offset=25.0)
        bf_lelah = run_brute_force(ev_lelah, top_k=1)
        bf_bugar = run_brute_force(ev_bugar, top_k=1)
        self.assertNotEqual(bf_lelah.best_sequence, bf_bugar.best_sequence)
        self.assertGreater(bf_lelah.best_fitness, bf_bugar.best_fitness)

    def test_dynamic_obstacle_toggle_and_reset(self) -> None:
        temp_court = BadmintonCourt(self.cfg)
        # Sel awal tidak boleh ditutup
        ok_start, _ = temp_court.toggle_obstacle(*temp_court.agent_start)
        self.assertFalse(ok_start)
        # Tambah lalu hapus rintangan baru di sel aman (7, 20)
        ok_add, _ = temp_court.toggle_obstacle(7, 20)
        self.assertTrue(ok_add)
        self.assertFalse(temp_court.is_walkable(7, 20))
        ok_rem, _ = temp_court.toggle_obstacle(7, 20)
        self.assertTrue(ok_rem)
        self.assertTrue(temp_court.is_walkable(7, 20))

    def test_ga_valid_permutation_and_fast_matches_detailed(self) -> None:
        ga_res = run_genetic_algorithm(
            self.evaluator, self.cfg.ga_test_configs[0], seed=self.cfg.ga_seeds[0]
        )
        self.assertEqual(sorted(ga_res.best_sequence), list(range(8)))
        fast_fit = self.evaluator.evaluate_fast(ga_res.best_sequence)
        self.assertAlmostEqual(fast_fit, ga_res.best_fitness, places=9)
        self.assertAlmostEqual(
            ga_res.best_evaluation.fitness, ga_res.best_fitness, places=9
        )

    def test_bruteforce_dominates_or_equals_ga(self) -> None:
        bf = run_brute_force(self.evaluator)
        self.assertEqual(bf.total_permutations, 40320)
        ga_res = run_genetic_algorithm(
            self.evaluator, self.cfg.ga_test_configs[0], seed=self.cfg.ga_seeds[0]
        )
        self.assertGreaterEqual(bf.best_fitness + 1e-9, ga_res.best_fitness)


if __name__ == "__main__":
    unittest.main()
