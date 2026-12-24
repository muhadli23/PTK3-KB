"""Evaluator taktis yang mengintegrasikan A* Pathfinding dan Logika Fuzzy Mamdani."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from config import AppConfig, DEFAULT_CFG
from core.astar import AStarResult, astar_search
from core.court import BadmintonCourt, TargetZone
from core.fuzzy import BadmintonFuzzySystem, FuzzyResult


@dataclass
class ShotStepDetail:
    """Rincian satu langkah pukulan dalam urutan reli 8 zona."""

    step_index: int
    prev_zone_id: Optional[int]
    zone: TargetZone
    agent_from: Tuple[int, int]
    agent_to: Tuple[int, int]
    opponent_from: Tuple[int, int]
    opponent_to: Tuple[int, int]
    astar: AStarResult
    opponent_distance: float
    opponent_readiness: float
    fuzzy: FuzzyResult


@dataclass
class SequenceEvaluation:
    """Hasil evaluasi lengkap sebuah urutan permutasi 8 zona target."""

    sequence: Tuple[int, ...]
    zone_codes: List[str]
    fitness: float
    avg_effectiveness: float
    total_movement_cost: float
    movement_score: float
    total_path_steps: int
    steps: List[ShotStepDetail]


class TacticalEvaluator:
    """
    Menghubungkan A* dan Logika Fuzzy untuk menilai urutan kunjungan 8 zona target.

    Mendukung parameter `readiness_offset` untuk menggeser kondisi kesiapan lawan
    (masukan Fuzzy) sehingga pengguna dapat membuktikan bahwa perubahan masukan Fuzzy
    mengubah urutan optimal yang dipilih oleh GA dan Brute Force.
    """

    def __init__(
        self,
        court: BadmintonCourt,
        fuzzy: BadmintonFuzzySystem,
        cfg: Optional[AppConfig] = None,
        readiness_offset: Optional[float] = None,
    ) -> None:
        self.court = court
        self.fuzzy = fuzzy
        self.cfg = cfg or court.cfg or DEFAULT_CFG
        self.readiness_offset = (
            self.cfg.default_readiness_offset
            if readiness_offset is None
            else float(readiness_offset)
        )
        self.num_zones = len(court.zones)

        self._start_transitions: Dict[int, ShotStepDetail] = {}
        self._pair_transitions: Dict[Tuple[int, int], ShotStepDetail] = {}

        # Array cepat untuk evaluasi fitness GA dan Brute Force
        self.cost_start = np.zeros(self.num_zones, dtype=float)
        self.eff_start = np.zeros(self.num_zones, dtype=float)
        self.cost_mat = np.zeros((self.num_zones, self.num_zones), dtype=float)
        self.eff_mat = np.zeros((self.num_zones, self.num_zones), dtype=float)

        self.rebuild()

    def _build_transition(
        self, prev_zone: Optional[TargetZone], next_zone: TargetZone
    ) -> ShotStepDetail:
        if prev_zone is None:
            agent_from = self.court.agent_start
            opp_from = self.court.opponent_start
        else:
            agent_from = prev_zone.agent_pos
            opp_from = prev_zone.target_pos

        agent_to = next_zone.agent_pos
        opp_to = next_zone.target_pos

        astar_res = astar_search(self.court, agent_from, agent_to, allow_diagonal=True)
        if not astar_res.found:
            raise RuntimeError(
                f"Jalur A* tidak ditemukan dari {agent_from} ke {agent_to}."
            )

        opp_dist = math.hypot(opp_to[0] - opp_from[0], opp_to[1] - opp_from[1])

        if prev_zone is None:
            raw_ready = self.cfg.initial_opponent_readiness + self.readiness_offset
        else:
            raw_ready = (
                prev_zone.opp_readiness_base
                + self.cfg.readiness_cost_slope
                * (astar_res.total_cost - self.cfg.astar_cost_reference)
                + self.readiness_offset
            )
        opp_ready = float(np.clip(raw_ready, 0.0, 100.0))

        fuzzy_res = self.fuzzy.evaluate(opp_dist, opp_ready)

        return ShotStepDetail(
            step_index=0,
            prev_zone_id=None if prev_zone is None else prev_zone.id,
            zone=next_zone,
            agent_from=agent_from,
            agent_to=agent_to,
            opponent_from=opp_from,
            opponent_to=opp_to,
            astar=astar_res,
            opponent_distance=opp_dist,
            opponent_readiness=opp_ready,
            fuzzy=fuzzy_res,
        )

    def rebuild(self, readiness_offset: Optional[float] = None) -> None:
        """Menghitung ulang seluruh matriks A* dan Fuzzy setelah perubahan peta/masukan."""
        if readiness_offset is not None:
            self.readiness_offset = float(np.clip(readiness_offset, -45.0, 45.0))

        self._start_transitions.clear()
        self._pair_transitions.clear()

        zones = self.court.zones
        for z in zones:
            detail = self._build_transition(None, z)
            self._start_transitions[z.id] = detail
            self.cost_start[z.id] = detail.astar.total_cost
            self.eff_start[z.id] = detail.fuzzy.effectiveness

        for z_prev in zones:
            for z_next in zones:
                if z_prev.id == z_next.id:
                    continue
                detail = self._build_transition(z_prev, z_next)
                self._pair_transitions[(z_prev.id, z_next.id)] = detail
                self.cost_mat[z_prev.id, z_next.id] = detail.astar.total_cost
                self.eff_mat[z_prev.id, z_next.id] = detail.fuzzy.effectiveness

    def compute_fitness_from_totals(
        self, total_cost: float, avg_effectiveness: float
    ) -> Tuple[float, float]:
        """Menghitung skor efisiensi gerak dan nilai fitness gabungan (0..100)."""
        norm_cost = (total_cost - self.cfg.cost_norm_min) / (
            self.cfg.cost_norm_max - self.cfg.cost_norm_min
        )
        if norm_cost < 0.0:
            norm_cost = 0.0
        elif norm_cost > 1.0:
            norm_cost = 1.0
        move_score = 100.0 * (1.0 - norm_cost)
        fitness = (
            self.cfg.fitness_w_effectiveness * avg_effectiveness
            + self.cfg.fitness_w_movement * move_score
        )
        return fitness, move_score

    def evaluate_fast(self, sequence: Sequence[int]) -> float:
        """Evaluasi fitness cepat untuk satu permutasi 8 zona target."""
        c_start = self.cost_start
        e_start = self.eff_start
        c_mat = self.cost_mat
        e_mat = self.eff_mat

        first = sequence[0]
        total_cost = float(c_start[first])
        total_eff = float(e_start[first])

        prev = first
        for curr in sequence[1:]:
            total_cost += float(c_mat[prev, curr])
            total_eff += float(e_mat[prev, curr])
            prev = curr

        avg_eff = total_eff / self.num_zones
        fitness, _ = self.compute_fitness_from_totals(total_cost, avg_eff)
        return fitness

    def evaluate_detailed(self, sequence: Sequence[int]) -> SequenceEvaluation:
        """Evaluasi lengkap sebuah urutan beserta rincian jalur A* dan Fuzzy tiap langkah."""
        seq_tuple = tuple(sequence)
        steps: List[ShotStepDetail] = []
        total_cost = 0.0
        total_eff = 0.0
        total_path_steps = 0

        for idx, z_id in enumerate(seq_tuple):
            base = (
                self._start_transitions[z_id]
                if idx == 0
                else self._pair_transitions[(seq_tuple[idx - 1], z_id)]
            )
            step = ShotStepDetail(
                step_index=idx + 1,
                prev_zone_id=base.prev_zone_id,
                zone=base.zone,
                agent_from=base.agent_from,
                agent_to=base.agent_to,
                opponent_from=base.opponent_from,
                opponent_to=base.opponent_to,
                astar=base.astar,
                opponent_distance=base.opponent_distance,
                opponent_readiness=base.opponent_readiness,
                fuzzy=base.fuzzy,
            )
            steps.append(step)
            total_cost += step.astar.total_cost
            total_eff += step.fuzzy.effectiveness
            total_path_steps += step.astar.path_length

        avg_eff = total_eff / self.num_zones
        fitness, move_score = self.compute_fitness_from_totals(total_cost, avg_eff)

        return SequenceEvaluation(
            sequence=seq_tuple,
            zone_codes=[self.court.zone_by_id[z].code for z in seq_tuple],
            fitness=fitness,
            avg_effectiveness=avg_eff,
            total_movement_cost=total_cost,
            movement_score=move_score,
            total_path_steps=total_path_steps,
            steps=steps,
        )
