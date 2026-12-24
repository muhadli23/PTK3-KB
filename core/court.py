"""Model lingkungan grid 15x30 untuk lapangan badminton tunggal."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from config import AppConfig, COST_IMPASSABLE, DEFAULT_CFG


@dataclass(frozen=True)
class TargetZone:
    """Representasi satu zona target pukulan di lapangan lawan."""

    id: int
    code: str
    name: str
    target_pos: Tuple[int, int]   # (x, y) pada lapangan lawan
    agent_pos: Tuple[int, int]    # (x, y) posisi eksekusi/recovery agen
    opp_readiness_base: float     # Kesiapan dasar lawan setelah dipaksa ke zona ini


class BadmintonCourt:
    """Lingkungan lapangan badminton tunggal berbasis grid (default 15x30) dari config.json."""

    def __init__(self, cfg: Optional[AppConfig] = None) -> None:
        self.cfg = cfg or DEFAULT_CFG
        self.cols = self.cfg.grid_cols
        self.rows = self.cfg.grid_rows
        self.net_rows = self.cfg.net_rows
        self.cost_base = self.cfg.cost_base
        self.cost_lunge = self.cfg.cost_lunge
        self.cost_strain = self.cfg.cost_strain
        self.agent_start = self.cfg.agent_start
        self.opponent_start = self.cfg.opponent_start

        self.zones: List[TargetZone] = [TargetZone(**spec) for spec in self.cfg.target_zones_spec]
        self.zone_by_id: Dict[int, TargetZone] = {z.id: z for z in self.zones}
        self._protected_agent_cells: Set[Tuple[int, int]] = {
            self.agent_start,
            *(z.agent_pos for z in self.zones),
        }
        self._obstacles: List[Tuple[int, int]] = list(self.cfg.tactical_obstacles)
        self.cost_grid: np.ndarray = self._build_cost_grid()
        self._validate_layout()

    def _build_cost_grid(self) -> np.ndarray:       # Membangun matriks biaya terrain
        """Membangun matriks biaya terrain (rows x cols, indexed [y, x])."""
        grid = np.full((self.rows, self.cols), self.cost_lunge, dtype=float)

        # Perimeter luar lapangan (out-of-bounds) -> tidak dapat dilewati
        grid[0, :] = COST_IMPASSABLE
        grid[self.rows - 1, :] = COST_IMPASSABLE
        grid[:, 0] = COST_IMPASSABLE
        grid[:, self.cols - 1] = COST_IMPASSABLE

        # Net di tengah lapangan -> rintangan permanen
        for r in self.net_rows:
            grid[r, :] = COST_IMPASSABLE

        net_top = self.net_rows[0]
        net_bot = self.net_rows[-1]

        # Area lapangan lawan (y: 1..net_top-1, x: 1..cols-2)
        grid[1, 1 : self.cols - 1] = self.cost_strain
        grid[1:net_top, 1] = self.cost_strain
        grid[1:net_top, self.cols - 2] = self.cost_strain
        if net_top >= 11 and self.cols >= 11:
            grid[4 : net_top - 3, 4 : self.cols - 4] = self.cost_base

        # Area lapangan agen (y: net_bot+1..rows-2, x: 1..cols-2)
        ag_top = net_bot + 1
        ag_bot = self.rows - 2
        grid[ag_bot, 1 : self.cols - 1] = self.cost_strain
        grid[ag_top : ag_bot + 1, 1] = self.cost_strain
        grid[ag_top : ag_bot + 1, self.cols - 2] = self.cost_strain

        # Zona tengah / base footwork -> biaya rendah (optimal)
        grid[ag_top + 3 : ag_bot - 2, 4 : self.cols - 4] = self.cost_base

        # Rintangan taktis di area agen
        for ox, oy in self._obstacles:
            if self.is_agent_court(ox, oy):
                grid[oy, ox] = COST_IMPASSABLE

        return grid

    def _validate_layout(self) -> None:
        """Memastikan posisi awal dan seluruh posisi zona valid."""
        if not self.is_walkable(*self.agent_start):
            raise ValueError(f"Posisi awal agen {self.agent_start} berada pada rintangan.")
        for z in self.zones:
            if not self.is_walkable(*z.agent_pos):
                raise ValueError(
                    f"Posisi agen untuk {z.code} ({z.agent_pos}) berada pada rintangan."
                )
            if not self.is_opponent_court(*z.target_pos):
                raise ValueError(
                    f"Target {z.code} ({z.target_pos}) di luar area lapangan lawan."
                )

    def is_in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.cols and 0 <= y < self.rows

    def is_opponent_court(self, x: int, y: int) -> bool:
        return 1 <= x <= self.cols - 2 and 1 <= y <= self.net_rows[0] - 1

    def is_agent_court(self, x: int, y: int) -> bool:
        return 1 <= x <= self.cols - 2 and self.net_rows[-1] + 1 <= y <= self.rows - 2

    def get_cost(self, x: int, y: int) -> float:
        if not self.is_in_bounds(x, y):
            return COST_IMPASSABLE
        return float(self.cost_grid[y, x])

    def is_walkable(self, x: int, y: int) -> bool:
        return self.is_in_bounds(x, y) and np.isfinite(self.cost_grid[y, x])

    def get_obstacles(self) -> List[Tuple[int, int]]:
        """Mengembalikan daftar koordinat (x, y) rintangan taktis di area agen."""
        return list(self._obstacles)

    def reset_obstacles(self) -> None:
        """Mengembalikan daftar rintangan taktis ke konfigurasi awal."""
        self._obstacles = list(self.cfg.tactical_obstacles)
        self.cost_grid = self._build_cost_grid()

    def toggle_obstacle(self, x: int, y: int) -> Tuple[bool, str]:      #Menambah atau menghapus rintangan taktis di sel (x, y)
        """
        Menambah atau menghapus rintangan taktis di sel (x, y) pada area agen.
        Mengembalikan (berhasil, pesan_status).
        """
        if not self.is_agent_court(x, y):
            return False, "Klik harus berada di dalam area lapangan agen."
        if (x, y) in self._protected_agent_cells:
            return False, f"Sel {(x, y)} adalah posisi awal/recovery agen."

        if (x, y) in self._obstacles:
            self._obstacles.remove((x, y))
            self.cost_grid = self._build_cost_grid()
            return True, f"Rintangan di {(x, y)} dihapus."

        # Coba tambahkan lalu pastikan semua posisi agen tetap saling terhubung
        self._obstacles.append((x, y))
        self.cost_grid = self._build_cost_grid()
        if not self._all_agent_positions_connected():
            self._obstacles.remove((x, y))
            self.cost_grid = self._build_cost_grid()
            return False, f"Rintangan di {(x, y)} ditolak karena memutus akses zona!"
        return True, f"Rintangan baru ditambahkan di {(x, y)}."

    def _all_agent_positions_connected(self) -> bool:  # Memeriksa apakah semua posisi agen masih saling terhubung
        """Memeriksa lewat BFS sederhana bahwa semua titik recovery tetap dapat dicapai."""
        visited = {self.agent_start}
        queue = [self.agent_start]
        while queue:
            cx, cy = queue.pop(0)
            for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                nx, ny = cx + dx, cy + dy
                if (nx, ny) not in visited and self.is_walkable(nx, ny):
                    visited.add((nx, ny))
                    queue.append((nx, ny))
        return all(pos in visited for pos in self._protected_agent_cells)

    def terrain_summary(self) -> Dict[str, int]:        
        """Statistik jumlah sel tiap kategori terrain di grid."""
        ag_top = self.net_rows[-1] + 1
        ag_bot = self.rows - 1
        agent_sub = self.cost_grid[ag_top:ag_bot, 1 : self.cols - 1]
        return {
            "total_cells": self.cols * self.rows,
            "agent_playable_cells": int(np.isfinite(agent_sub).sum()),
            "agent_base_cells": int((agent_sub == self.cost_base).sum()),
            "agent_lunge_cells": int((agent_sub == self.cost_lunge).sum()),
            "agent_strain_cells": int((agent_sub == self.cost_strain).sum()),
            "agent_tactical_obstacles": len(self._obstacles),
        }
