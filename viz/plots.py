"""Generator grafik evaluasi Matplotlib untuk laporan Tugas Besar."""

from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from core.astar import AStarResult
from core.bruteforce import BruteForceResult
from core.court import BadmintonCourt
from core.fuzzy import BadmintonFuzzySystem, FuzzyResult
from core.genetic import GAResult

# Gaya grafik bersih dan mudah dibaca
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    }
)


def _encode_agent_grid(court: BadmintonCourt) -> np.ndarray:
    """Mengodekan area lapangan agen (y: net..rows-1) ke indeks warna diskret."""
    sub = court.cost_grid[court.net_rows[0] : court.rows, 0 : court.cols]
    code = np.zeros_like(sub, dtype=int)
    # 0 = Rintangan/Net/Out, 1 = Base, 2 = Lunge, 3 = Strain
    code[sub == court.cost_base] = 1
    code[sub == court.cost_lunge] = 2
    code[sub == court.cost_strain] = 3
    code[np.isinf(sub)] = 0
    return code


def plot_astar_paths(
    court: BadmintonCourt,
    astar_entries: List[Tuple[str, AStarResult]],
    save_path: Path,
) -> None:
    """Visualisasi jalur A* pada grid area agen untuk seluruh pasangan titik uji."""
    n = len(astar_entries)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 4.6 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    cmap = ListedColormap(["#2B3440", "#D9F2E6", "#FCE8B2", "#F7C6C7"])
    encoded = _encode_agent_grid(court)

    for idx, (label, res) in enumerate(astar_entries):
        ax = axes_flat[idx]
        ax.imshow(
            encoded,
            cmap=cmap,
            vmin=0,
            vmax=3,
            origin="upper",
            extent=[-0.5, 14.5, 29.5, 13.5],
        )

        # Garis grid tipis
        ax.set_xticks(range(0, 15, 2))
        ax.set_yticks(range(14, 30, 2))
        ax.set_xticks(np.arange(-0.5, 15, 1), minor=True)
        ax.set_yticks(np.arange(13.5, 30, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", linewidth=0.5, alpha=0.7)
        ax.tick_params(which="minor", length=0)

        # Label Net
        ax.text(
            7.0,
            14.5,
            "NET (Rintangan)",
            ha="center",
            va="center",
            color="#FFFFFF",
            fontsize=8,
            fontweight="bold",
        )

        if res.found and res.path:
            xs = [p[0] for p in res.path]
            ys = [p[1] for p in res.path]
            ax.plot(xs, ys, color="#1D4ED8", linewidth=2.4, zorder=4)
            ax.scatter(xs[1:-1], ys[1:-1], color="#2563EB", s=18, zorder=5)
            ax.scatter(
                [res.start[0]],
                [res.start[1]],
                color="#16A34A",
                edgecolor="white",
                s=90,
                zorder=6,
                label="Start",
            )
            ax.scatter(
                [res.goal[0]],
                [res.goal[1]],
                color="#DC2626",
                marker="*",
                edgecolor="white",
                s=160,
                zorder=6,
                label="Goal",
            )

        ax.set_title(
            f"{label}\nPanjang={res.path_length} | Biaya={res.total_cost:.2f} | Node={res.nodes_expanded}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_xlabel("Kolom (x)")
        ax.set_ylabel("Baris (y)")

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    legend_handles = [
        Patch(facecolor="#D9F2E6", edgecolor="#999", label="Base (Biaya 1.0)"),
        Patch(facecolor="#FCE8B2", edgecolor="#999", label="Lunge (Biaya 2.0)"),
        Patch(facecolor="#F7C6C7", edgecolor="#999", label="Strain (Biaya 3.5)"),
        Patch(facecolor="#2B3440", edgecolor="#999", label="Rintangan / Net / Out"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Pengujian Jalur Pergerakan Pemain Menggunakan Algoritma A* (Grid 15x30)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_astar_metrics(
    astar_entries: List[Tuple[str, AStarResult]],
    save_path: Path,
    repeats: int = 20,
) -> None:
    """Grafik batang perbandingan 4 metrik pengujian A* (waktu rata-rata N kali eksekusi)."""
    short_labels = [name.split(":")[0] for name, _ in astar_entries]
    lengths = [res.path_length for _, res in astar_entries]
    costs = [res.total_cost for _, res in astar_entries]
    nodes = [res.nodes_expanded for _, res in astar_entries]
    times = [res.execution_time_ms for _, res in astar_entries]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    specs = [
        (axes[0, 0], lengths, "Panjang Jalur (Jumlah Langkah)", "#2563EB", "{:.0f}"),
        (axes[0, 1], costs, "Total Biaya Pergerakan (g-cost)", "#059669", "{:.2f}"),
        (axes[1, 0], nodes, "Jumlah Simpul Diperiksa (Nodes Expanded)", "#D97706", "{:.0f}"),
        (axes[1, 1], times, f"Rata-rata Waktu Eksekusi (ms, {repeats}x run)", "#7C3AED", "{:.3f}"),
    ]

    for ax, values, title, color, fmt in specs:
        bars = ax.bar(short_labels, values, color=color, alpha=0.88, width=0.58)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ymax = max(values) * 1.18 if values else 1.0
        ax.set_ylim(0, max(ymax, 1e-6))
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + ymax * 0.02,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.suptitle(
        "Evaluasi Kinerja Algoritma A* pada 6 Pasangan Titik Uji",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_fuzzy_memberships(fuzzy: BadmintonFuzzySystem, save_path: Path) -> None:
    """Grafik fungsi keanggotaan Input 1 (Jarak), Input 2 (Kesiapan), dan Output (Efektivitas)."""
    curves = fuzzy.get_membership_curves()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    palette = ["#DC2626", "#D97706", "#16A34A"]
    panel_specs = [
        (axes[0], curves["distance"], "Input 1: Jarak Lawan terhadap Target", "Jarak (satuan grid)"),
        (axes[1], curves["readiness"], "Input 2: Tingkat Kesiapan Lawan", "Kesiapan (%)"),
        (axes[2], curves["effectiveness"], "Output: Efektivitas Target Pukulan", "Efektivitas (0 - 100)"),
    ]

    for ax, mf_dict, title, xlabel in panel_specs:
        for (name, (u, y)), color in zip(mf_dict.items(), palette):
            ax.plot(u, y, label=name, linewidth=2.2, color=color)
            ax.fill_between(u, 0, y, color=color, alpha=0.14)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Derajat Keanggotaan (μ)")
        ax.set_ylim(-0.04, 1.08)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", frameon=True)

    fig.suptitle(
        "Fungsi Keanggotaan Sistem Logika Fuzzy Mamdani (3 Himpunan per Variabel)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_fuzzy_surface(
    fuzzy: BadmintonFuzzySystem,
    fuzzy_entries: List[Tuple[str, FuzzyResult]],
    save_path: Path,
) -> None:
    """Heatmap permukaan inferensi Fuzzy 2D beserta titik uji & skor efektivitasnya."""
    d_grid = np.linspace(0.0, 15.0, 46)
    r_grid = np.linspace(0.0, 100.0, 46)
    Z = np.zeros((len(r_grid), len(d_grid)), dtype=float)
    for i, r_val in enumerate(r_grid):
        for j, d_val in enumerate(d_grid):
            Z[i, j] = fuzzy.evaluate(d_val, r_val).effectiveness

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    im = ax1.imshow(
        Z,
        origin="lower",
        aspect="auto",
        extent=[0.0, 15.0, 0.0, 100.0],
        cmap="RdYlGn",
        vmin=0.0,
        vmax=100.0,
    )
    cbar = fig.colorbar(im, ax=ax1, pad=0.02)
    cbar.set_label("Efektivitas Target Pukulan (0 - 100)")

    # Plot titik uji di atas permukaan
    for name, res in fuzzy_entries:
        code = name.split(" ")[0]
        ax1.scatter(
            res.distance,
            res.readiness,
            color="#111827",
            edgecolor="white",
            s=65,
            zorder=5,
        )
        dx = 0.35 if res.distance < 13.0 else -1.35
        dy = 3.0 if res.readiness < 90.0 else -6.5
        ax1.text(
            res.distance + dx,
            res.readiness + dy,
            code,
            color="#111827",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.82, edgecolor="none"),
        )

    ax1.set_title("Permukaan Inferensi Fuzzy & Lokasi Kasus Uji", fontweight="bold")
    ax1.set_xlabel("Jarak Lawan terhadap Target (satuan grid)")
    ax1.set_ylabel("Tingkat Kesiapan Lawan (%)")

    # Panel kanan: grafik batang hasil 9 kasus uji
    labels = [name.split(" ")[0] for name, _ in fuzzy_entries]
    scores = [res.effectiveness for _, res in fuzzy_entries]
    colors = [
        "#DC2626" if s < 37.5 else ("#D97706" if s < 62.5 else "#16A34A")
        for s in scores
    ]
    bars = ax2.barh(labels[::-1], scores[::-1], color=colors[::-1], alpha=0.9)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Skor Efektivitas Crisp (Centroid)")
    ax2.set_title("Hasil Defuzzifikasi pada 9 Kombinasi Uji", fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    for bar, val in zip(bars, scores[::-1]):
        ax2.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        "Analisis Respons Sistem Logika Fuzzy Mamdani (Termasuk Nilai Batas)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_ga_convergence(
    ga_grouped: Dict[str, List[GAResult]],
    bf_result: BruteForceResult,
    save_path: Path,
) -> None:
    """Kurva konvergensi fitness (mean +/- std dari 5 seed) untuk 4 konfigurasi GA."""
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    colors = ["#2563EB", "#DC2626", "#D97706", "#16A34A"]

    for (cfg_name, runs), color in zip(ga_grouped.items(), colors):
        hist_mat = np.array([r.history_best for r in runs], dtype=float)
        gens = np.arange(hist_mat.shape[1])
        mean_curve = hist_mat.mean(axis=0)
        std_curve = hist_mat.std(axis=0)
        label = runs[0].config.label
        ax.plot(gens, mean_curve, color=color, linewidth=2.2, label=label)
        ax.fill_between(
            gens,
            mean_curve - std_curve,
            np.minimum(mean_curve + std_curve, bf_result.best_fitness),
            color=color,
            alpha=0.14,
        )

    ax.axhline(
        bf_result.best_fitness,
        color="#111827",
        linestyle="--",
        linewidth=1.8,
        label=f"Global Optimum Brute Force ({bf_result.best_fitness:.4f})",
    )

    ax.set_title(
        "Kurva Konvergensi Genetic Algorithm (Rata-rata ± Std pada 5 Seed per Konfigurasi)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Generasi")
    ax.set_ylabel("Best Fitness")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_ga_vs_bruteforce(
    ga_grouped: Dict[str, List[GAResult]],
    bf_result: BruteForceResult,
    save_path: Path,
) -> None:
    """Perbandingan distribusi 40.320 permutasi Brute Force vs kualitas & kecepatan GA."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel 1: Histogram distribusi fitness seluruh 40.320 permutasi
    ax1 = axes[0]
    ax1.hist(
        bf_result.all_fitnesses,
        bins=45,
        color="#93C5FD",
        edgecolor="#1E3A8A",
        alpha=0.8,
        label="40.320 Permutasi",
    )
    ax1.axvline(
        bf_result.mean_fitness,
        color="#D97706",
        linestyle=":",
        linewidth=2.0,
        label=f"Mean BF ({bf_result.mean_fitness:.2f})",
    )
    ax1.axvline(
        bf_result.best_fitness,
        color="#DC2626",
        linestyle="--",
        linewidth=2.0,
        label=f"Optimum BF ({bf_result.best_fitness:.2f})",
    )
    ax1.set_title("Distribusi Fitness 8! = 40.320 Permutasi", fontweight="bold")
    ax1.set_xlabel("Nilai Fitness")
    ax1.set_ylabel("Frekuensi Urutan")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8)

    # Panel 2: Perbandingan Akurasi Fitness (Mean +/- Std) GA vs Brute Force
    ax2 = axes[1]
    cfg_names = list(ga_grouped.keys())
    short_names = [c.replace("Config_", "GA ") for c in cfg_names] + ["Brute\nForce"]
    means = [float(np.mean([r.best_fitness for r in ga_grouped[c]])) for c in cfg_names] + [
        bf_result.best_fitness
    ]
    stds = [float(np.std([r.best_fitness for r in ga_grouped[c]])) for c in cfg_names] + [0.0]
    bar_colors = ["#2563EB", "#EF4444", "#F59E0B", "#10B981", "#111827"]

    bars2 = ax2.bar(
        short_names,
        means,
        yerr=stds,
        capsize=4,
        color=bar_colors,
        alpha=0.9,
        width=0.58,
    )
    ax2.axhline(bf_result.best_fitness, color="#111827", linestyle="--", linewidth=1.2, alpha=0.7)
    ymin = max(0.0, min(means) - 3.2)
    ymax = min(100.0, bf_result.best_fitness + 2.0)
    ax2.set_ylim(ymin, ymax)
    ax2.set_title("Fitness Rata-rata (± Std) GA vs Optimum Global", fontweight="bold")
    ax2.set_ylabel("Nilai Fitness")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    for bar, val, err in zip(bars2, means, stds):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + err + (ymax - ymin) * 0.03,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    # Panel 3: Perbandingan Waktu Eksekusi (ms)
    ax3 = axes[2]
    times = [
        float(np.mean([r.execution_time_ms for r in ga_grouped[c]])) for c in cfg_names
    ] + [bf_result.execution_time_ms]
    bars3 = ax3.bar(short_names, times, color=bar_colors, alpha=0.9, width=0.58)
    ax3.set_title("Perbandingan Waktu Eksekusi (ms)", fontweight="bold")
    ax3.set_ylabel("Waktu Eksekusi (ms)")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.set_axisbelow(True)
    tmax = max(times) * 1.22 if times else 1.0
    ax3.set_ylim(0, tmax)
    for bar, val in zip(bars3, times):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + tmax * 0.02,
            f"{val:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    fig.suptitle(
        "Perbandingan Genetic Algorithm (4 Konfigurasi x 5 Seed) vs Brute Force (40.320 Permutasi)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_fuzzy_behavior_proof(
    scenario_rows: List[Dict],
    save_path: Path,
) -> None:
    """Visualisasi bukti bahwa perubahan masukan Fuzzy mengubah urutan target optimal sistem."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]}
    )

    labels = [r["scenario_label"].replace(" (", "\n(") for r in scenario_rows]
    x = np.arange(len(labels))
    w = 0.25

    fits = [r["bf_fitness"] for r in scenario_rows]
    effs = [r["bf_avg_effectiveness"] for r in scenario_rows]
    costs = [r["bf_total_cost"] for r in scenario_rows]

    b1 = ax1.bar(x - w, fits, width=w, color="#2563EB", label="Fitness Optimal")
    b2 = ax1.bar(x, effs, width=w, color="#16A34A", label="Rata2 Efektivitas Fuzzy")
    b3 = ax1.bar(x + w, costs, width=w, color="#D97706", label="Total Biaya A*")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, max(fits + effs + costs) * 1.22)
    ax1.set_ylabel("Nilai Metrik")
    ax1.set_title("Perubahan Metrik Optimal pada 3 Kondisi Masukan Fuzzy", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=8)

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.2,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    # Panel 2: Perbandingan urutan 8 langkah (Step 1..8) antar skenario
    zone_to_idx = {f"Z{i}": i for i in range(1, 9)}
    colors = ["#16A34A", "#2563EB", "#DC2626"]
    markers = ["o", "s", "^"]
    steps = np.arange(1, 9)

    for row, col, mk in zip(scenario_rows, colors, markers):
        seq_codes = [c.strip() for c in row["bf_sequence"].split("->")]
        y_vals = [zone_to_idx[c] for c in seq_codes]
        ax2.plot(
            steps,
            y_vals,
            marker=mk,
            linewidth=2.2,
            markersize=7.5,
            color=col,
            label=f"{row['scenario_label']}: {'->'.join(seq_codes)}",
        )

    ax2.set_xticks(steps)
    ax2.set_xticklabels([f"Pukulan {i}" for i in steps], fontsize=8.5)
    ax2.set_yticks(range(1, 9))
    ax2.set_yticklabels([f"Z{i}" for i in range(1, 9)], fontsize=9, fontweight="bold")
    ax2.set_ylim(0.4, 9.8)
    ax2.set_ylabel("Zona Target yang Dipilih")
    ax2.set_title("Bukti Perubahan Urutan Kunjungan 8 Target Akibat Masukan Fuzzy", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper center", fontsize=7.8, frameon=True)

    fig.suptitle(
        "Pembuktian Pengaruh Keluaran Logika Fuzzy terhadap Keputusan Urutan Target Agen",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
