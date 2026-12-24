"""Sistem Inferensi Logika Fuzzy (Mamdani) untuk efektivitas target pukulan."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


def trimf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Fungsi keanggotaan segitiga (triangular)."""
    x_arr = np.asarray(x, dtype=float)
    y = np.zeros_like(x_arr, dtype=float)

    if b > a:
        mask = (x_arr > a) & (x_arr < b)
        y[mask] = (x_arr[mask] - a) / (b - a)
    if c > b:
        mask = (x_arr > b) & (x_arr < c)
        y[mask] = (c - x_arr[mask]) / (c - b)
    y[x_arr == b] = 1.0
    return np.clip(y, 0.0, 1.0)


def trapmf(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Fungsi keanggotaan trapesium (trapezoidal)."""
    x_arr = np.asarray(x, dtype=float)
    y = np.zeros_like(x_arr, dtype=float)

    if b > a:
        mask = (x_arr > a) & (x_arr < b)
        y[mask] = (x_arr[mask] - a) / (b - a)
    if d > c:
        mask = (x_arr > c) & (x_arr < d)
        y[mask] = (d - x_arr[mask]) / (d - c)
    y[(x_arr >= b) & (x_arr <= c)] = 1.0
    return np.clip(y, 0.0, 1.0)


@dataclass
class FuzzyResult:
    """Hasil evaluasi Mamdani Fuzzy beserta rincian keanggotaan dan aturan aktif."""

    distance: float
    readiness: float
    effectiveness: float
    category: str
    dist_memberships: Dict[str, float]
    ready_memberships: Dict[str, float]
    fired_rules: List[Tuple[str, str, str, float]]
    aggregated_curve: np.ndarray


class BadmintonFuzzySystem:
    """
    Sistem Fuzzy Mamdani untuk menilai efektivitas target pukulan badminton.

    Input 1 : Jarak lawan terhadap target (0..15 satuan grid) -> Dekat, Sedang, Jauh
    Input 2 : Tingkat kesiapan lawan (0..100 %)               -> Rendah, Sedang, Tinggi
    Output  : Efektivitas target pukulan (0..100)             -> Rendah, Sedang, Tinggi
    """

    def __init__(self, resolution: int = 1001) -> None:
        self.dist_universe = np.linspace(0.0, 15.0, resolution)
        self.ready_universe = np.linspace(0.0, 100.0, resolution)
        self.eff_universe = np.linspace(0.0, 100.0, resolution)

        # Parameter himpunan fuzzy input 1: Jarak (0..15)
        self.dist_sets = {
            "Dekat": ("trap", (0.0, 0.0, 2.5, 6.5)),
            "Sedang": ("tri", (3.5, 7.5, 11.5)),
            "Jauh": ("trap", (8.5, 12.5, 15.0, 15.0)),
        }

        # Parameter himpunan fuzzy input 2: Kesiapan Lawan (0..100)
        self.ready_sets = {
            "Rendah": ("trap", (0.0, 0.0, 20.0, 45.0)),
            "Sedang": ("tri", (25.0, 50.0, 75.0)),
            "Tinggi": ("trap", (55.0, 80.0, 100.0, 100.0)),
        }

        # Parameter himpunan fuzzy output: Efektivitas Pukulan (0..100) - 3 himpunan
        self.eff_sets = {
            "Rendah": ("trap", (0.0, 0.0, 20.0, 45.0)),
            "Sedang": ("tri", (25.0, 50.0, 75.0)),
            "Tinggi": ("trap", (55.0, 80.0, 100.0, 100.0)),
        }

        # Precompute kurva output di semesta pembicaraan untuk defuzzifikasi cepat
        self.eff_curves: Dict[str, np.ndarray] = {
            name: self._eval_mf(self.eff_universe, kind, params)
            for name, (kind, params) in self.eff_sets.items()
        }

        # 9 Aturan Fuzzy Mamdani: (Jarak, Kesiapan) -> Efektivitas
        self.rules: List[Tuple[str, str, str]] = [
            ("Dekat", "Rendah", "Sedang"),
            ("Dekat", "Sedang", "Rendah"),
            ("Dekat", "Tinggi", "Rendah"),
            ("Sedang", "Rendah", "Tinggi"),
            ("Sedang", "Sedang", "Sedang"),
            ("Sedang", "Tinggi", "Rendah"),
            ("Jauh", "Rendah", "Tinggi"),
            ("Jauh", "Sedang", "Tinggi"),
            ("Jauh", "Tinggi", "Sedang"),
        ]

    @staticmethod
    def _eval_mf(x: np.ndarray, kind: str, params: Tuple[float, ...]) -> np.ndarray:
        if kind == "trap":
            return trapmf(x, *params)
        return trimf(x, *params)

    def fuzzify_distance(self, distance: float) -> Dict[str, float]:
        d = float(np.clip(distance, 0.0, 15.0))
        x = np.array([d])
        return {
            name: float(self._eval_mf(x, kind, params)[0])
            for name, (kind, params) in self.dist_sets.items()
        }

    def fuzzify_readiness(self, readiness: float) -> Dict[str, float]:
        r = float(np.clip(readiness, 0.0, 100.0))
        x = np.array([r])
        return {
            name: float(self._eval_mf(x, kind, params)[0])
            for name, (kind, params) in self.ready_sets.items()
        }

    def get_membership_curves(self) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        """Mengembalikan kurva fungsi keanggotaan untuk plotting Matplotlib."""
        return {
            "distance": {
                name: (self.dist_universe, self._eval_mf(self.dist_universe, kind, params))
                for name, (kind, params) in self.dist_sets.items()
            },
            "readiness": {
                name: (self.ready_universe, self._eval_mf(self.ready_universe, kind, params))
                for name, (kind, params) in self.ready_sets.items()
            },
            "effectiveness": {
                name: (self.eff_universe, curve)
                for name, curve in self.eff_curves.items()
            },
        }

    @staticmethod
    def categorize_effectiveness(score: float) -> str:
        if score < 37.5:
            return "Rendah"
        if score < 62.5:
            return "Sedang"
        return "Tinggi"

    def evaluate(self, distance: float, readiness: float) -> FuzzyResult:
        """Menjalankan fuzzifikasi, inferensi Mamdani (min-max), dan defuzzifikasi centroid."""
        d_clamped = float(np.clip(distance, 0.0, 15.0))
        r_clamped = float(np.clip(readiness, 0.0, 100.0))

        mu_dist = self.fuzzify_distance(d_clamped)
        mu_ready = self.fuzzify_readiness(r_clamped)

        aggregated = np.zeros_like(self.eff_universe)
        fired_rules: List[Tuple[str, str, str, float]] = []

        for d_label, r_label, out_label in self.rules:
            alpha = min(mu_dist[d_label], mu_ready[r_label])
            if alpha > 0.0:
                fired_rules.append((d_label, r_label, out_label, alpha))
                clipped = np.minimum(alpha, self.eff_curves[out_label])
                aggregated = np.maximum(aggregated, clipped)

        area = float(np.sum(aggregated))
        if area <= 1e-12:
            crisp = 50.0
        else:
            crisp = float(np.sum(aggregated * self.eff_universe) / area)

        return FuzzyResult(
            distance=d_clamped,
            readiness=r_clamped,
            effectiveness=crisp,
            category=self.categorize_effectiveness(crisp),
            dist_memberships=mu_dist,
            ready_memberships=mu_ready,
            fired_rules=fired_rules,
            aggregated_curve=aggregated,
        )
