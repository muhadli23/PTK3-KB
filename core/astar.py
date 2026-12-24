"""Implementasi algoritma pencarian jalur A* (A-Star) pada grid lapangan badminton."""

from dataclasses import dataclass
import heapq
import math
import time
from typing import Dict, List, Optional, Tuple

from core.court import BadmintonCourt

SQRT2 = math.sqrt(2.0)

# 8 arah pergerakan: (dx, dy, base_distance)
DIRECTIONS_8: List[Tuple[int, int, float]] = [
    (0, -1, 1.0),
    (1, 0, 1.0),
    (0, 1, 1.0),
    (-1, 0, 1.0),
    (1, -1, SQRT2),
    (1, 1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
]

DIRECTIONS_4: List[Tuple[int, int, float]] = [
    (0, -1, 1.0),
    (1, 0, 1.0),
    (0, 1, 1.0),
    (-1, 0, 1.0),
]


@dataclass
class AStarResult:
    """Hasil pencarian jalur A* lengkap dengan metrik performa."""

    start: Tuple[int, int]
    goal: Tuple[int, int]
    path: List[Tuple[int, int]]
    path_length: int
    total_cost: float
    nodes_expanded: int
    execution_time_ms: float
    found: bool


def octile_heuristic(a: Tuple[int, int], b: Tuple[int, int], min_cost: float = 1.0) -> float:
    """Heuristik Octile admissible & konsisten untuk gerak 8-arah."""
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return (max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)) * min_cost


def manhattan_heuristic(a: Tuple[int, int], b: Tuple[int, int], min_cost: float = 1.0) -> float:
    """Heuristik Manhattan admissible untuk gerak 4-arah."""
    return (abs(a[0] - b[0]) + abs(a[1] - b[1])) * min_cost


def astar_search(
    court: BadmintonCourt,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    allow_diagonal: bool = True,
) -> AStarResult:
    """Mencari jalur berbiaya minimum dari start ke goal menggunakan A*."""
    t0 = time.perf_counter()

    if not court.is_walkable(*start) or not court.is_walkable(*goal):
        elapsed = (time.perf_counter() - t0) * 1000.0
        return AStarResult(start, goal, [], 0, float("inf"), 0, elapsed, False)

    if start == goal:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return AStarResult(start, goal, [start], 0, 0.0, 1, elapsed, True)

    min_cost = min(court.cost_base, court.cost_lunge, court.cost_strain)
    heuristic_fn = octile_heuristic if allow_diagonal else manhattan_heuristic
    directions = DIRECTIONS_8 if allow_diagonal else DIRECTIONS_4

    open_heap: List[Tuple[float, float, int, Tuple[int, int]]] = []
    counter = 0
    h0 = heuristic_fn(start, goal, min_cost)
    heapq.heappush(open_heap, (h0, h0, counter, start))

    g_score: Dict[Tuple[int, int], float] = {start: 0.0}
    came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    closed_set = set()
    nodes_expanded = 0

    while open_heap:
        _, _, _, current = heapq.heappop(open_heap)
        if current in closed_set:
            continue

        closed_set.add(current)
        nodes_expanded += 1

        if current == goal:
            path: List[Tuple[int, int]] = []
            node: Optional[Tuple[int, int]] = current
            while node is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            elapsed = (time.perf_counter() - t0) * 1000.0
            return AStarResult(
                start=start,
                goal=goal,
                path=path,
                path_length=len(path) - 1,
                total_cost=g_score[goal],
                nodes_expanded=nodes_expanded,
                execution_time_ms=elapsed,
                found=True,
            )

        cx, cy = current
        curr_g = g_score[current]

        for dx, dy, step_mult in directions:
            nx, ny = cx + dx, cy + dy
            if not court.is_walkable(nx, ny):
                continue

            # Mencegah corner-cutting diagonal menembus sudut rintangan
            if dx != 0 and dy != 0:
                if not (court.is_walkable(cx + dx, cy) and court.is_walkable(cx, cy + dy)):
                    continue

            neighbor = (nx, ny)
            if neighbor in closed_set:
                continue

            step_cost = step_mult * court.get_cost(nx, ny)
            tentative_g = curr_g + step_cost

            if tentative_g < g_score.get(neighbor, float("inf")):
                g_score[neighbor] = tentative_g
                came_from[neighbor] = current
                h_val = heuristic_fn(neighbor, goal, min_cost)
                f_val = tentative_g + h_val
                counter += 1
                heapq.heappush(open_heap, (f_val, h_val, counter, neighbor))

    elapsed = (time.perf_counter() - t0) * 1000.0
    return AStarResult(start, goal, [], 0, float("inf"), nodes_expanded, elapsed, False)
