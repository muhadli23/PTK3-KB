"""Loader konfigurasi eksternal (config.json) untuk Badminton Singles Tactical Agent."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
COST_IMPASSABLE = float("inf")


@dataclass(frozen=True)
class GAConfig:
    """Konfigurasi parameter Genetic Algorithm untuk pengujian."""

    name: str
    label: str
    pop_size: int
    generations: int
    crossover_rate: float
    mutation_rate: float
    tournament_size: int = 3
    elitism: int = 2


@dataclass
class AppConfig:
    """Seluruh parameter lingkungan, Fuzzy, GA, dan benchmark yang dimuat dari JSON."""

    grid_cols: int
    grid_rows: int
    net_rows: Tuple[int, ...]
    cost_base: float
    cost_lunge: float
    cost_strain: float
    agent_start: Tuple[int, int]
    opponent_start: Tuple[int, int]
    tactical_obstacles: List[Tuple[int, int]]
    target_zones_spec: List[Dict]

    initial_opponent_readiness: float
    astar_cost_reference: float
    readiness_cost_slope: float
    default_readiness_offset: float
    fitness_w_effectiveness: float
    fitness_w_movement: float
    cost_norm_min: float
    cost_norm_max: float

    astar_repeats: int
    astar_test_pairs: List[Dict]
    fuzzy_test_cases: List[Dict]
    fuzzy_behavior_scenarios: List[Dict]
    ga_seeds: List[int]
    ga_test_configs: List[GAConfig]
    output_dir: str
    source_path: str


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """Memuat seluruh peta dan parameter dari berkas JSON tanpa membongkar kode."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    g = raw["grid"]
    t = raw["tactical"]
    e = raw["experiments"]

    zones = []
    for z in raw["target_zones"]:
        zones.append(
            {
                "id": int(z["id"]),
                "code": str(z["code"]),
                "name": str(z["name"]),
                "target_pos": (int(z["target_pos"][0]), int(z["target_pos"][1])),
                "agent_pos": (int(z["agent_pos"][0]), int(z["agent_pos"][1])),
                "opp_readiness_base": float(z["opp_readiness_base"]),
            }
        )

    astar_pairs = []
    for p in e["astar_test_pairs"]:
        astar_pairs.append(
            {
                "name": str(p["name"]),
                "start": (int(p["start"][0]), int(p["start"][1])),
                "goal": (int(p["goal"][0]), int(p["goal"][1])),
                "desc": str(p["desc"]),
            }
        )

    ga_configs = [GAConfig(**cfg) for cfg in e["ga_configs"]]

    return AppConfig(
        grid_cols=int(g["cols"]),
        grid_rows=int(g["rows"]),
        net_rows=tuple(int(r) for r in g["net_rows"]),
        cost_base=float(g["costs"]["base"]),
        cost_lunge=float(g["costs"]["lunge"]),
        cost_strain=float(g["costs"]["strain"]),
        agent_start=(int(g["agent_start"][0]), int(g["agent_start"][1])),
        opponent_start=(int(g["opponent_start"][0]), int(g["opponent_start"][1])),
        tactical_obstacles=[(int(o[0]), int(o[1])) for o in g["tactical_obstacles"]],
        target_zones_spec=zones,
        initial_opponent_readiness=float(t["initial_opponent_readiness"]),
        astar_cost_reference=float(t["astar_cost_reference"]),
        readiness_cost_slope=float(t["readiness_cost_slope"]),
        default_readiness_offset=float(t.get("default_readiness_offset", 0.0)),
        fitness_w_effectiveness=float(t["fitness_w_effectiveness"]),
        fitness_w_movement=float(t["fitness_w_movement"]),
        cost_norm_min=float(t["cost_norm_min"]),
        cost_norm_max=float(t["cost_norm_max"]),
        astar_repeats=int(e.get("astar_repeats", 20)),
        astar_test_pairs=astar_pairs,
        fuzzy_test_cases=list(e["fuzzy_test_cases"]),
        fuzzy_behavior_scenarios=list(e["fuzzy_behavior_scenarios"]),
        ga_seeds=[int(s) for s in e["ga_seeds"]],
        ga_test_configs=ga_configs,
        output_dir=str(raw.get("output_dir", "outputs")),
        source_path=str(path.resolve()),
    )


# Konstanta default dimuat dari config.json untuk kompatibilitas modul lain
DEFAULT_CFG = load_config()

GRID_COLS = DEFAULT_CFG.grid_cols
GRID_ROWS = DEFAULT_CFG.grid_rows
NET_ROWS = DEFAULT_CFG.net_rows
COST_BASE = DEFAULT_CFG.cost_base
COST_LUNGE = DEFAULT_CFG.cost_lunge
COST_STRAIN = DEFAULT_CFG.cost_strain
AGENT_START = DEFAULT_CFG.agent_start
OPPONENT_START = DEFAULT_CFG.opponent_start
TACTICAL_OBSTACLES = DEFAULT_CFG.tactical_obstacles
TARGET_ZONES_SPEC = DEFAULT_CFG.target_zones_spec

INITIAL_OPPONENT_READINESS = DEFAULT_CFG.initial_opponent_readiness
ASTAR_COST_REFERENCE = DEFAULT_CFG.astar_cost_reference
READINESS_COST_SLOPE = DEFAULT_CFG.readiness_cost_slope
FITNESS_W_EFFECTIVENESS = DEFAULT_CFG.fitness_w_effectiveness
FITNESS_W_MOVEMENT = DEFAULT_CFG.fitness_w_movement
COST_NORM_MIN = DEFAULT_CFG.cost_norm_min
COST_NORM_MAX = DEFAULT_CFG.cost_norm_max

ASTAR_REPEATS = DEFAULT_CFG.astar_repeats
ASTAR_TEST_PAIRS = DEFAULT_CFG.astar_test_pairs
FUZZY_TEST_CASES = DEFAULT_CFG.fuzzy_test_cases
FUZZY_BEHAVIOR_SCENARIOS = DEFAULT_CFG.fuzzy_behavior_scenarios
GA_TEST_CONFIGS = DEFAULT_CFG.ga_test_configs
GA_SEEDS = DEFAULT_CFG.ga_seeds
OUTPUT_DIR = DEFAULT_CFG.output_dir
