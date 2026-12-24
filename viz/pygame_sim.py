"""Simulasi 2D interaktif Badminton Singles Tactical Agent menggunakan Pygame."""

import math
from pathlib import Path
from typing import List, Optional, Tuple
import pygame

from config import GAConfig
from core.bruteforce import run_brute_force
from core.court import BadmintonCourt
from core.evaluator import SequenceEvaluation, ShotStepDetail, TacticalEvaluator
from core.genetic import run_genetic_algorithm

# Dimensi jendela dan grid
WINDOW_W = 1050
WINDOW_H = 760
CELL_SIZE = 23
COURT_ORIGIN_X = 36
COURT_ORIGIN_Y = 35
PANEL_X = COURT_ORIGIN_X + 15 * CELL_SIZE + 34  # 415
PANEL_W = WINDOW_W - PANEL_X - 24               # 611

# Palet warna
BG_DARK = (15, 23, 42)
PANEL_BG = (30, 41, 59)
CARD_BG = (22, 33, 52)
BORDER_COL = (51, 65, 85)
TEXT_MAIN = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
ACCENT_CYAN = (56, 189, 248)
ACCENT_GOLD = (250, 204, 21)
ACCENT_GREEN = (34, 197, 94)
ACCENT_RED = (248, 113, 113)
ACCENT_ORANGE = (251, 146, 60)

# Warna lapangan & heatmap biaya terrain
COURT_CLEAN_GREEN = (22, 114, 71)
COURT_OUT_BG = (17, 45, 38)
HEAT_BASE = (27, 138, 90)
HEAT_LUNGE = (154, 132, 42)
HEAT_STRAIN = (156, 59, 64)
OBSTACLE_COL = (30, 41, 59)
OBSTACLE_BORDER = (239, 68, 68)
NET_BG = (226, 232, 240)
WHITE = (255, 255, 255)


def _cell_center(gx: float, gy: float) -> Tuple[float, float]:
    return (
        COURT_ORIGIN_X + (gx + 0.5) * CELL_SIZE,
        COURT_ORIGIN_Y + (gy + 0.5) * CELL_SIZE,
    )


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _interpolate_path(path: List[Tuple[int, int]], t: float) -> Tuple[float, float]:
    """Interpolasi mulus sepanjang daftar koordinat jalur A* pada progres t in [0, 1]."""
    if not path:
        return (7.0, 22.0)
    if len(path) == 1 or t <= 0.0:
        return float(path[0][0]), float(path[0][1])
    if t >= 1.0:
        return float(path[-1][0]), float(path[-1][1])

    scaled = t * (len(path) - 1)
    idx = int(math.floor(scaled))
    frac = scaled - idx
    if idx >= len(path) - 1:
        return float(path[-1][0]), float(path[-1][1])
    x0, y0 = path[idx]
    x1, y1 = path[idx + 1]
    return _lerp(x0, x1, frac), _lerp(y0, y1, frac)


class BadmintonSimulationApp:
    """
    Aplikasi visualisasi 2D interaktif untuk mengamati keputusan A*, Fuzzy, dan GA.

    Mendukung perubahan kondisi langsung saat demo:
    - Tombol [1/2/3] & [+/-]: mengubah profil kesiapan lawan (masukan Fuzzy) & re-optimasi live.
    - Klik kiri pada sel area agen: menambah/menghapus rintangan taktis & re-optimasi live.
    """

    def __init__(
        self,
        court: BadmintonCourt,
        evaluator: TacticalEvaluator,
        ga_config: GAConfig,
        ga_seed: int,
        ga_eval: Optional[SequenceEvaluation] = None,
        bf_eval: Optional[SequenceEvaluation] = None,
        ga_label: str = "Genetic Algorithm",
    ) -> None:
        self.court = court
        self.evaluator = evaluator
        self.ga_config = ga_config
        self.ga_seed = ga_seed
        self.ga_label = ga_label

        if ga_eval is None or bf_eval is None:
            bf_res = run_brute_force(self.evaluator, top_k=1)
            ga_res = run_genetic_algorithm(self.evaluator, self.ga_config, seed=self.ga_seed)
            self.ga_eval = ga_res.best_evaluation
            self.bf_eval = bf_res.best_evaluation
        else:
            self.ga_eval = ga_eval
            self.bf_eval = bf_eval

        self.use_ga = True
        self.show_cost_overlay = True
        self.playing = True
        self.step_idx = 0           # 0..7
        self.step_progress = 0.0    # 0.0..1.0 animasi dalam satu langkah
        self.step_duration = 2.4    # detik per pukulan
        self.status_banner = "Siap. Klik sel area agen (rintangan) atau tekan 1/2/3 (Fuzzy)."

        pygame.init()
        pygame.display.set_caption("Badminton Singles Tactical Agent - A* | Fuzzy | GA")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock = pygame.time.Clock()

        self.font_title = pygame.font.SysFont("segoeui", 20, bold=True)
        self.font_h2 = pygame.font.SysFont("segoeui", 14, bold=True)
        self.font_body = pygame.font.SysFont("segoeui", 13)
        self.font_small = pygame.font.SysFont("segoeui", 11)
        self.font_mono = pygame.font.SysFont("consolas", 12, bold=True)
        self.font_badge = pygame.font.SysFont("segoeui", 10, bold=True)

    @property
    def active_eval(self) -> SequenceEvaluation:
        return self.ga_eval if self.use_ga else self.bf_eval

    @property
    def active_step(self) -> ShotStepDetail:
        return self.active_eval.steps[self.step_idx]

    def _fuzzy_profile_label(self) -> str:
        off = self.evaluator.readiness_offset
        if off <= -15.0:
            tag = "Lawan Lelah"
        elif off >= 15.0:
            tag = "Lawan Bugar"
        else:
            tag = "Normal"
        return f"{tag} ({off:+.0f}%)"

    def _recompute_live(self, note: str) -> None:
        """Menghitung ulang A*, Fuzzy, GA, dan Brute Force secara live setelah perubahan kondisi."""
        self.evaluator.rebuild()
        bf_res = run_brute_force(self.evaluator, top_k=1)
        ga_res = run_genetic_algorithm(self.evaluator, self.ga_config, seed=self.ga_seed)
        self.bf_eval = bf_res.best_evaluation
        self.ga_eval = ga_res.best_evaluation
        self.step_idx = 0
        self.step_progress = 0.0
        seq_str = "->".join(self.active_eval.zone_codes)
        self.status_banner = f"{note} | Urutan: {seq_str}"

    def _handle_court_click(self, mx: int, my: int) -> None:
        gx = (mx - COURT_ORIGIN_X) // CELL_SIZE
        gy = (my - COURT_ORIGIN_Y) // CELL_SIZE
        if not self.court.is_in_bounds(gx, gy):
            return
        ok, msg = self.court.toggle_obstacle(gx, gy)
        if ok:
            self._recompute_live(msg)
        else:
            self.status_banner = msg

    def _draw_court(self) -> None:
        """Menggambar grid lapangan 15x30, terrain cost, rintangan, net, dan garis BWF."""
        court_rect = pygame.Rect(
            COURT_ORIGIN_X - 4,
            COURT_ORIGIN_Y - 4,
            self.court.cols * CELL_SIZE + 8,
            self.court.rows * CELL_SIZE + 8,
        )
        pygame.draw.rect(self.screen, BORDER_COL, court_rect, border_radius=6)

        obstacles = set(self.court.get_obstacles())

        for y in range(self.court.rows):
            for x in range(self.court.cols):
                rect = pygame.Rect(
                    COURT_ORIGIN_X + x * CELL_SIZE,
                    COURT_ORIGIN_Y + y * CELL_SIZE,
                    CELL_SIZE,
                    CELL_SIZE,
                )

                if x == 0 or x == self.court.cols - 1 or y == 0 or y == self.court.rows - 1:
                    color = COURT_OUT_BG
                elif y in self.court.net_rows:
                    color = (51, 65, 85)
                elif (x, y) in obstacles:
                    color = OBSTACLE_COL
                else:
                    cost = self.court.get_cost(x, y)
                    if self.show_cost_overlay and y > self.court.net_rows[-1]:
                        if cost == self.court.cost_base:
                            color = HEAT_BASE
                        elif cost == self.court.cost_lunge:
                            color = HEAT_LUNGE
                        else:
                            color = HEAT_STRAIN
                    else:
                        color = COURT_CLEAN_GREEN

                pygame.draw.rect(self.screen, color, rect)
                grid_border = (26, 74, 54) if y < self.court.net_rows[0] else (45, 62, 74)
                pygame.draw.rect(self.screen, grid_border, rect, 1)

                if (x, y) in obstacles:
                    pygame.draw.rect(self.screen, OBSTACLE_BORDER, rect.inflate(-2, -2), 1)
                    pygame.draw.line(
                        self.screen,
                        OBSTACLE_BORDER,
                        (rect.left + 4, rect.top + 4),
                        (rect.right - 5, rect.bottom - 5),
                        2,
                    )
                    pygame.draw.line(
                        self.screen,
                        OBSTACLE_BORDER,
                        (rect.right - 5, rect.top + 4),
                        (rect.left + 4, rect.bottom - 5),
                        2,
                    )

        # Garis batas lapangan tunggal BWF
        x_left = COURT_ORIGIN_X + 1 * CELL_SIZE
        x_right = COURT_ORIGIN_X + (self.court.cols - 1) * CELL_SIZE
        y_top = COURT_ORIGIN_Y + 1 * CELL_SIZE
        y_bot = COURT_ORIGIN_Y + (self.court.rows - 1) * CELL_SIZE
        x_mid = COURT_ORIGIN_X + (self.court.cols / 2.0) * CELL_SIZE

        pygame.draw.rect(
            self.screen, WHITE, pygame.Rect(x_left, y_top, x_right - x_left, y_bot - y_top), 2
        )
        y_svc_opp = COURT_ORIGIN_Y + (self.court.net_rows[0] - 3) * CELL_SIZE
        y_svc_ag = COURT_ORIGIN_Y + (self.court.net_rows[-1] + 4) * CELL_SIZE
        pygame.draw.line(self.screen, WHITE, (x_left, y_svc_opp), (x_right, y_svc_opp), 1)
        pygame.draw.line(self.screen, WHITE, (x_left, y_svc_ag), (x_right, y_svc_ag), 1)
        pygame.draw.line(self.screen, WHITE, (x_mid, y_top), (x_mid, y_svc_opp), 1)
        pygame.draw.line(self.screen, WHITE, (x_mid, y_svc_ag), (x_mid, y_bot), 1)

        # Net di tengah
        net_rect = pygame.Rect(
            COURT_ORIGIN_X,
            COURT_ORIGIN_Y + self.court.net_rows[0] * CELL_SIZE,
            self.court.cols * CELL_SIZE,
            len(self.court.net_rows) * CELL_SIZE,
        )
        pygame.draw.rect(self.screen, (30, 41, 59), net_rect)
        y_net_mid = net_rect.centery
        pygame.draw.line(
            self.screen,
            NET_BG,
            (COURT_ORIGIN_X, y_net_mid),
            (COURT_ORIGIN_X + self.court.cols * CELL_SIZE, y_net_mid),
            3,
        )
        pygame.draw.circle(self.screen, ACCENT_GOLD, (COURT_ORIGIN_X + 6, y_net_mid), 5)
        pygame.draw.circle(
            self.screen,
            ACCENT_GOLD,
            (COURT_ORIGIN_X + self.court.cols * CELL_SIZE - 6, y_net_mid),
            5,
        )

        opp_lbl = self.font_badge.render("AREA LAWAN (8 ZONA TARGET)", True, (226, 232, 240))
        ag_lbl = self.font_badge.render(
            "AREA AGEN (KLIK SEL = TOGGLE RINTANGAN)", True, (226, 232, 240)
        )
        self.screen.blit(opp_lbl, (COURT_ORIGIN_X + 8, COURT_ORIGIN_Y + 4))
        self.screen.blit(
            ag_lbl,
            (COURT_ORIGIN_X + 8, COURT_ORIGIN_Y + (self.court.rows - 1) * CELL_SIZE + 5),
        )

    def _draw_tactical_overlay(self) -> None:
        """Menggambar 8 zona target, jalur A* aktif, pemain agen, lawan, dan shuttlecock."""
        eval_obj = self.active_eval
        step = self.active_step

        order_map = {z_id: i + 1 for i, z_id in enumerate(eval_obj.sequence)}
        visited_ids = set(eval_obj.sequence[: self.step_idx])

        for zone in self.court.zones:
            cx, cy = _cell_center(*zone.target_pos)
            is_active = zone.id == step.zone.id
            is_visited = zone.id in visited_ids

            radius = 16 if is_active else 13
            if is_active:
                pygame.draw.circle(self.screen, ACCENT_GOLD, (int(cx), int(cy)), radius + 4, 2)
                fill_col = (234, 179, 8)
                txt_col = (15, 23, 42)
            elif is_visited:
                fill_col = (22, 163, 74)
                txt_col = WHITE
            else:
                fill_col = (30, 58, 138)
                txt_col = WHITE

            pygame.draw.circle(self.screen, fill_col, (int(cx), int(cy)), radius)
            pygame.draw.circle(self.screen, WHITE, (int(cx), int(cy)), radius, 1)

            code_surf = self.font_badge.render(zone.code, True, txt_col)
            self.screen.blit(
                code_surf,
                (cx - code_surf.get_width() / 2, cy - code_surf.get_height() / 2),
            )

            order_surf = self.font_badge.render(f"#{order_map[zone.id]}", True, ACCENT_GOLD)
            self.screen.blit(order_surf, (cx + 12, cy - 16))

        path = step.astar.path
        if len(path) >= 2:
            pts = [_cell_center(px, py) for px, py in path]
            for px, py in path:
                hl = pygame.Surface((CELL_SIZE - 2, CELL_SIZE - 2), pygame.SRCALPHA)
                hl.fill((56, 189, 248, 70))
                self.screen.blit(
                    hl,
                    (COURT_ORIGIN_X + px * CELL_SIZE + 1, COURT_ORIGIN_Y + py * CELL_SIZE + 1),
                )
            pygame.draw.lines(self.screen, ACCENT_CYAN, False, pts, 3)
            for pt in pts[1:-1]:
                pygame.draw.circle(self.screen, WHITE, (int(pt[0]), int(pt[1])), 3)

            end_x, end_y = pts[-1]
            pygame.draw.circle(self.screen, ACCENT_CYAN, (int(end_x), int(end_y)), 9, 2)

        t = self.step_progress
        t_shuttle = min(1.0, t / 0.55)
        t_opp = max(0.0, min(1.0, (t - 0.15) / 0.70))
        t_agent = max(0.0, min(1.0, (t - 0.25) / 0.75))

        ag_gx, ag_gy = _interpolate_path(path, t_agent)
        ag_px, ag_py = _cell_center(ag_gx, ag_gy)

        opp_gx = _lerp(step.opponent_from[0], step.opponent_to[0], t_opp)
        opp_gy = _lerp(step.opponent_from[1], step.opponent_to[1], t_opp)
        opp_px, opp_py = _cell_center(opp_gx, opp_gy)

        shot_start = _cell_center(*step.agent_from)
        shot_end = _cell_center(*step.opponent_to)
        pygame.draw.line(self.screen, (250, 204, 21), shot_start, shot_end, 1)

        sh_x = _lerp(shot_start[0], shot_end[0], t_shuttle)
        sh_y = _lerp(shot_start[1], shot_end[1], t_shuttle)
        arc_lift = math.sin(t_shuttle * math.pi) * 14.0

        pygame.draw.circle(self.screen, ACCENT_RED, (int(opp_px), int(opp_py)), 11)
        pygame.draw.circle(self.screen, WHITE, (int(opp_px), int(opp_py)), 11, 2)
        l_surf = self.font_badge.render("L", True, WHITE)
        self.screen.blit(l_surf, (opp_px - l_surf.get_width() / 2, opp_py - l_surf.get_height() / 2))

        pygame.draw.circle(self.screen, (14, 165, 233), (int(ag_px), int(ag_py)), 11)
        pygame.draw.circle(self.screen, WHITE, (int(ag_px), int(ag_py)), 11, 2)
        a_surf = self.font_badge.render("A", True, WHITE)
        self.screen.blit(a_surf, (ag_px - a_surf.get_width() / 2, ag_py - a_surf.get_height() / 2))

        pygame.draw.circle(self.screen, (15, 23, 42), (int(sh_x + 3), int(sh_y + 3)), 5)
        pygame.draw.circle(self.screen, ACCENT_GOLD, (int(sh_x), int(sh_y - arc_lift)), 6)
        pygame.draw.circle(self.screen, WHITE, (int(sh_x), int(sh_y - arc_lift)), 6, 1)

    def _draw_card(self, y: int, h: int, title: str) -> int:
        rect = pygame.Rect(PANEL_X, y, PANEL_W, h)
        pygame.draw.rect(self.screen, PANEL_BG, rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER_COL, rect, 1, border_radius=8)
        t_surf = self.font_h2.render(title, True, ACCENT_CYAN)
        self.screen.blit(t_surf, (PANEL_X + 14, y + 9))
        return y + 31

    def _draw_hud(self) -> None:
        """Menggambar panel informasi taktis dan kontrol interaktif di sisi kanan."""
        eval_obj = self.active_eval
        step = self.active_step

        title = self.font_title.render("BADMINTON SINGLES TACTICAL AGENT", True, TEXT_MAIN)
        self.screen.blit(title, (PANEL_X, 18))
        subtitle = self.font_small.render(
            "Integrasi A* Pathfinding | Logika Fuzzy Mamdani | Genetic Algorithm",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(subtitle, (PANEL_X, 42))

        # Mode & Fuzzy profile pill
        mode_text = (
            f"MODE: {self.ga_label.upper()}" if self.use_ga else "MODE: BRUTE FORCE (GLOBAL OPTIMUM)"
        )
        pill_col = (37, 99, 235) if self.use_ga else (22, 163, 74)
        pill_rect = pygame.Rect(PANEL_X, 62, PANEL_W, 28)
        pygame.draw.rect(self.screen, pill_col, pill_rect, border_radius=6)
        m_surf = self.font_mono.render(mode_text, True, WHITE)
        self.screen.blit(m_surf, (PANEL_X + 12, 69))

        fuzzy_badge = f"FUZZY: {self._fuzzy_profile_label()} | {'PLAY' if self.playing else 'PAUSE'}"
        st_surf = self.font_mono.render(fuzzy_badge, True, ACCENT_GOLD)
        self.screen.blit(st_surf, (PANEL_X + PANEL_W - st_surf.get_width() - 12, 69))

        # Card 1: Urutan 8 Zona & Skor Global
        y_in = self._draw_card(98, 136, "1. Optimasi Urutan 8 Zona Target")
        chip_w = 64
        gap = 8
        for idx, code in enumerate(eval_obj.zone_codes):
            cx = PANEL_X + 14 + idx * (chip_w + gap)
            c_rect = pygame.Rect(cx, y_in, chip_w, 25)
            if idx == self.step_idx:
                c_bg, c_fg = ACCENT_GOLD, BG_DARK
            elif idx < self.step_idx:
                c_bg, c_fg = (22, 101, 52), WHITE
            else:
                c_bg, c_fg = CARD_BG, TEXT_MAIN
            pygame.draw.rect(self.screen, c_bg, c_rect, border_radius=5)
            pygame.draw.rect(self.screen, BORDER_COL, c_rect, 1, border_radius=5)
            lbl = self.font_mono.render(f"{idx+1}.{code}", True, c_fg)
            self.screen.blit(lbl, (cx + (chip_w - lbl.get_width()) // 2, y_in + 6))

        gap_bf = ((self.bf_eval.fitness - eval_obj.fitness) / max(self.bf_eval.fitness, 1e-6)) * 100.0
        lines_1 = [
            f"Fitness Total       : {eval_obj.fitness:.4f} / 100   (Gap vs Brute Force: {gap_bf:.3f}%)",
            f"Rata2 Efektivitas   : {eval_obj.avg_effectiveness:.2f} / 100   (Profil: {self._fuzzy_profile_label()})",
            f"Total Biaya A*      : {eval_obj.total_movement_cost:.2f}  ({eval_obj.total_path_steps} langkah grid, {len(self.court.get_obstacles())} rintangan)",
        ]
        for i, txt in enumerate(lines_1):
            surf = self.font_body.render(txt, True, TEXT_MAIN)
            self.screen.blit(surf, (PANEL_X + 14, y_in + 34 + i * 20))

        # Card 2: Detail Langkah Aktif (A* + Fuzzy)
        y_in2 = self._draw_card(244, 240, f"2. Detail Pukulan Aktif (Langkah {step.step_index} / 8)")
        tgt_line = self.font_h2.render(
            f"Target: {step.zone.code} - {step.zone.name}  @ {step.zone.target_pos}",
            True,
            ACCENT_GOLD,
        )
        self.screen.blit(tgt_line, (PANEL_X + 14, y_in2))

        astar_lines = [
            "[A* Pathfinding - Pergerakan Recovery Agen]",
            f"  Rute Grid      : {step.agent_from}  ->  {step.agent_to}",
            f"  Panjang & Biaya: {step.astar.path_length} langkah | Total Biaya = {step.astar.total_cost:.2f}",
            f"  Simpul & Waktu : {step.astar.nodes_expanded} simpul diperiksa | {step.astar.execution_time_ms:.3f} ms",
        ]
        for i, txt in enumerate(astar_lines):
            col = ACCENT_CYAN if i == 0 else TEXT_MAIN
            surf = self.font_body.render(txt, True, col)
            self.screen.blit(surf, (PANEL_X + 14, y_in2 + 24 + i * 19))

        fz_y = y_in2 + 106
        fz_lines = [
            "[Logika Fuzzy Mamdani - Evaluasi Target Pukulan]",
            f"  Jarak Lawan    : {step.opponent_distance:.2f} grid  ({step.opponent_from} -> {step.opponent_to})",
            f"  Kesiapan Lawan : {step.opponent_readiness:.1f}%  (offset {self.evaluator.readiness_offset:+.0f}%)",
        ]
        for i, txt in enumerate(fz_lines):
            col = ACCENT_ORANGE if i == 0 else TEXT_MAIN
            surf = self.font_body.render(txt, True, col)
            self.screen.blit(surf, (PANEL_X + 14, fz_y + i * 19))

        eff_val = step.fuzzy.effectiveness
        bar_y = fz_y + 60
        bar_w = PANEL_W - 265
        eff_col = ACCENT_RED if eff_val < 37.5 else (ACCENT_GOLD if eff_val < 62.5 else ACCENT_GREEN)
        lbl_eff = self.font_body.render("  Efektivitas    :", True, TEXT_MAIN)
        self.screen.blit(lbl_eff, (PANEL_X + 14, bar_y))

        bar_rect = pygame.Rect(PANEL_X + 122, bar_y + 3, bar_w, 14)
        pygame.draw.rect(self.screen, CARD_BG, bar_rect, border_radius=4)
        fill_rect = pygame.Rect(PANEL_X + 122, bar_y + 3, int(bar_w * eff_val / 100.0), 14)
        pygame.draw.rect(self.screen, eff_col, fill_rect, border_radius=4)
        pygame.draw.rect(self.screen, BORDER_COL, bar_rect, 1, border_radius=4)

        val_surf = self.font_mono.render(f"{eff_val:.1f} ({step.fuzzy.category})", True, eff_col)
        self.screen.blit(val_surf, (PANEL_X + 130 + bar_w, bar_y + 1))

        top_rules = sorted(step.fuzzy.fired_rules, key=lambda r: r[3], reverse=True)[:2]
        rule_txt = "  Rule Aktif     : " + " | ".join(
            f"({d},{r})->{o} [{a:.2f}]" for d, r, o, a in top_rules
        )
        r_surf = self.font_small.render(rule_txt, True, TEXT_MUTED)
        self.screen.blit(r_surf, (PANEL_X + 14, bar_y + 22))

        # Card 3: Legenda Terrain & Simbol
        y_in3 = self._draw_card(494, 88, "3. Legenda Grid 15x30 & Agen")
        legend_items = [
            (HEAT_BASE, f"Base ({self.court.cost_base:.1f})"),
            (HEAT_LUNGE, f"Lunge ({self.court.cost_lunge:.1f})"),
            (HEAT_STRAIN, f"Strain ({self.court.cost_strain:.1f})"),
            (OBSTACLE_BORDER, "Rintangan"),
            ((14, 165, 233), "Agen (A)"),
            (ACCENT_RED, "Lawan (L)"),
            (ACCENT_CYAN, "Jalur A*"),
            (ACCENT_GOLD, "Target / Kok"),
        ]
        for idx, (col, text) in enumerate(legend_items):
            row = idx // 4
            col_i = idx % 4
            lx = PANEL_X + 14 + col_i * 146
            ly = y_in3 + row * 24
            pygame.draw.rect(self.screen, col, pygame.Rect(lx, ly + 2, 13, 13), border_radius=3)
            l_txt = self.font_small.render(text, True, TEXT_MAIN)
            self.screen.blit(l_txt, (lx + 19, ly + 1))

        # Card 4: Kontrol Interaktif & Status Live
        y_in4 = self._draw_card(592, 146, "4. Kontrol Interaktif & Eksperimen Live")
        ctrl_lines = [
            "[1 / 2 / 3] Profil Fuzzy: Lelah (-25%) / Normal (0%) / Bugar (+25%)",
            "[+ / -] Geser Kesiapan Lawan (±5%)    [KLIK AREA AGEN] Toggle Rintangan",
            "[SPACE] Play/Pause   [LEFT/RIGHT] Step   [M] GA <-> Brute Force   [H] Heatmap",
            "[R] Ulang Langkah 1  [C] Reset Peta & Fuzzy ke config.json       [ESC] Keluar",
        ]
        for i, txt in enumerate(ctrl_lines):
            c_surf = self.font_small.render(txt, True, TEXT_MUTED)
            self.screen.blit(c_surf, (PANEL_X + 14, y_in4 + i * 19))

        # Status bar bawah Card 4
        st_rect = pygame.Rect(PANEL_X + 12, y_in4 + 82, PANEL_W - 24, 24)
        pygame.draw.rect(self.screen, CARD_BG, st_rect, border_radius=5)
        pygame.draw.rect(self.screen, BORDER_COL, st_rect, 1, border_radius=5)
        msg = self.status_banner if len(self.status_banner) <= 84 else self.status_banner[:81] + "..."
        sb_surf = self.font_small.render(msg, True, ACCENT_GOLD)
        self.screen.blit(sb_surf, (PANEL_X + 20, y_in4 + 87))

    def render_frame(self) -> None:
        self.screen.fill(BG_DARK)
        self._draw_court()
        self._draw_tactical_overlay()
        self._draw_hud()
        pygame.display.flip()

    def save_preview_frame(self, save_path: Path, step_idx: int = 2, progress: float = 0.55) -> None:
        """Merender satu frame statis dan menyimpannya ke gambar PNG."""
        self.step_idx = max(0, min(7, step_idx))
        self.step_progress = progress
        self.render_frame()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self.screen, str(save_path))
        pygame.quit()

    def run(self) -> None:
        """Loop utama simulasi interaktif Pygame."""
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._handle_court_click(*event.pos)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        self.playing = not self.playing
                    elif event.key == pygame.K_RIGHT:
                        self.playing = False
                        self.step_idx = (self.step_idx + 1) % 8
                        self.step_progress = 1.0
                    elif event.key == pygame.K_LEFT:
                        self.playing = False
                        self.step_idx = (self.step_idx - 1) % 8
                        self.step_progress = 1.0
                    elif event.key == pygame.K_r:
                        self.step_idx = 0
                        self.step_progress = 0.0
                    elif event.key == pygame.K_m:
                        self.use_ga = not self.use_ga
                        self.step_idx = 0
                        self.step_progress = 0.0
                    elif event.key == pygame.K_h:
                        self.show_cost_overlay = not self.show_cost_overlay
                    elif event.key == pygame.K_1:
                        self.evaluator.readiness_offset = -25.0
                        self._recompute_live("Fuzzy: Lawan Lelah (-25%)")
                    elif event.key == pygame.K_2:
                        self.evaluator.readiness_offset = 0.0
                        self._recompute_live("Fuzzy: Kondisi Normal (0%)")
                    elif event.key == pygame.K_3:
                        self.evaluator.readiness_offset = 25.0
                        self._recompute_live("Fuzzy: Lawan Bugar (+25%)")
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS, pygame.K_RIGHTBRACKET):
                        new_off = min(40.0, self.evaluator.readiness_offset + 5.0)
                        self.evaluator.readiness_offset = new_off
                        self._recompute_live(f"Fuzzy offset -> {new_off:+.0f}%")
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_LEFTBRACKET):
                        new_off = max(-40.0, self.evaluator.readiness_offset - 5.0)
                        self.evaluator.readiness_offset = new_off
                        self._recompute_live(f"Fuzzy offset -> {new_off:+.0f}%")
                    elif event.key == pygame.K_c:
                        self.court.reset_obstacles()
                        self.evaluator.readiness_offset = self.court.cfg.default_readiness_offset
                        self._recompute_live("Reset peta & Fuzzy ke config.json")

            if self.playing:
                self.step_progress += dt / self.step_duration
                if self.step_progress >= 1.0:
                    self.step_progress = 0.0
                    self.step_idx = (self.step_idx + 1) % 8

            self.render_frame()

        pygame.quit()
