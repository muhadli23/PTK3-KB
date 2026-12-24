"""Entry point utama untuk Badminton Singles Tactical Agent."""

import argparse
import os
from pathlib import Path
from typing import Optional

from config import load_config
from core.bruteforce import run_brute_force
from core.court import BadmintonCourt
from core.evaluator import TacticalEvaluator
from core.fuzzy import BadmintonFuzzySystem
from core.genetic import run_genetic_algorithm
from experiments.run_benchmarks import run_all_benchmarks


def launch_simulation(
    config_path: Optional[str] = None,
    readiness_offset: Optional[float] = None,
    preview_path: str = "",
) -> None:
    """Menjalankan optimasi GA & Brute Force lalu membuka simulasi Pygame 2D."""
    if preview_path:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    from viz.pygame_sim import BadmintonSimulationApp

    cfg = load_config(config_path)
    court = BadmintonCourt(cfg)
    fuzzy = BadmintonFuzzySystem()
    evaluator = TacticalEvaluator(court, fuzzy, cfg, readiness_offset=readiness_offset)

    ga_cfg = cfg.ga_test_configs[0]
    ga_seed = cfg.ga_seeds[0]
    bf_res = run_brute_force(evaluator, top_k=1)
    ga_res = run_genetic_algorithm(evaluator, ga_cfg, seed=ga_seed)

    app = BadmintonSimulationApp(
        court=court,
        evaluator=evaluator,
        ga_config=ga_cfg,
        ga_seed=ga_seed,
        ga_eval=ga_res.best_evaluation,
        bf_eval=bf_res.best_evaluation,
        ga_label=f"GA ({ga_cfg.name}, seed={ga_seed})",
    )
    if preview_path:
        app.save_preview_frame(Path(preview_path), step_idx=2, progress=0.55)
    else:
        app.run()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Badminton Singles Tactical Agent (A*, Logika Fuzzy Mamdani, Genetic Algorithm)"
    )
    parser.add_argument(
        "--mode",
        choices=["all", "bench", "sim", "preview"],
        default="all",
        help=(
            "all: jalankan seluruh pengujian (CSV + grafik PNG) lalu buka simulasi Pygame; "
            "bench: hanya jalankan pengujian & ekspor grafik; "
            "sim: langsung buka simulasi Pygame 2D; "
            "preview: simpan tangkapan layar simulasi Pygame secara headless."
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path ke berkas konfigurasi JSON (default: config.json).",
    )
    parser.add_argument(
        "--readiness-offset",
        type=float,
        default=None,
        help="Offset awal tingkat kesiapan lawan (-40 s.d. +40) untuk simulasi Fuzzy.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Direktori penyimpanan grafik PNG dan tabel CSV hasil pengujian.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = args.output_dir or cfg.output_dir

    if args.mode == "bench":
        run_all_benchmarks(config_path=args.config, output_dir=out_dir, verbose=True)
    elif args.mode == "sim":
        launch_simulation(config_path=args.config, readiness_offset=args.readiness_offset)
    elif args.mode == "preview":
        preview_file = str(Path(out_dir) / "pygame_preview.png")
        launch_simulation(
            config_path=args.config,
            readiness_offset=args.readiness_offset,
            preview_path=preview_file,
        )
        print(f"Tangkapan layar simulasi tersimpan di: {Path(preview_file).resolve()}")
    else:
        res = run_all_benchmarks(config_path=args.config, output_dir=out_dir, verbose=True)
        from viz.pygame_sim import BadmintonSimulationApp

        best_ga = res["best_ga"]
        app = BadmintonSimulationApp(
            court=res["court"],
            evaluator=res["evaluator"],
            ga_config=best_ga.config,
            ga_seed=best_ga.seed,
            ga_eval=best_ga.best_evaluation,
            bf_eval=res["bf_result"].best_evaluation,
            ga_label=f"GA Terbaik ({best_ga.config.name}, seed={best_ga.seed})",
        )
        app.run()


if __name__ == "__main__":
    main()
