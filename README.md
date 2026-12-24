# Badminton Singles Tactical Agent (PTK3-KB)

Sistem agen cerdas terpadu untuk simulasi optimasi strategi permainan badminton tunggal (*singles*) berbasis Python.  
Tugas Besar Praktikum Kecerdasan Buatan — **Rizqimuhadli Sutarno** (`101102400007` | `TK-07-01` | Teknik Komputer, Telkom University Surabaya, 2026).

- **Video Demo (YouTube):** https://youtu.be/J7lEio225C8
- **Repositori GitHub:** https://github.com/muhadli23/PTK3-KB

![Simulasi 2D Badminton Singles Tactical Agent](outputs/pygame_preview.png)

---

## Ringkasan Metode AI

Sistem menggabungkan **tiga modul Kecerdasan Buatan** dalam satu alur *closed-loop* yang tervalidasi secara eksak:

1. **A\* (A-Star Pathfinding)** — Mencari jalur pergerakan *recovery* pemain pada grid lapangan `15 × 30` dengan net, 7 rintangan taktis, dan 3 tingkat biaya terrain (`Base = 1.0`, `Lunge = 2.0`, `Strain = 3.5`) menggunakan gerak 8-arah, pencegahan *corner-cutting*, serta heuristik **Octile × `min_cost`** yang *admissible* dan konsisten.
2. **Logika Fuzzy (Mamdani)** — Mengevaluasi tingkat efektivitas target pukulan berdasarkan 2 masukan (`Jarak Lawan terhadap Target` `[0..15]` dan `Tingkat Kesiapan Lawan` `[0..100%]`, masing-masing 3 himpunan) dan 1 keluaran (`Efektivitas` `[0..100]`, 3 himpunan: `Rendah`, `Sedang`, `Tinggi`) dengan 9 aturan lengkap dan defuzzifikasi *Centroid*.
3. **Genetic Algorithm (GA) vs Brute Force** — Mengoptimasi permutasi urutan kunjungan 8 zona target pukulan (`Z1..Z8`) menggunakan *Tournament Selection (k=3)*, *Order Crossover (OX1)*, *Swap Mutation*, dan *Elitism (2)* dengan fungsi fitness gabungan (`65%` efektivitas Fuzzy + `35%` efisiensi gerak A\*), dibandingkan terhadap **Brute Force** atas seluruh `8! = 40.320` permutasi.

---

## Daftar Pustaka / Dependensi

- **Python** `>= 3.10` (teruji pada Python 3.14)
- **NumPy** (`numpy>=1.26.0`) — matriks grid `15 × 30` & diskretisasi fungsi keanggotaan Fuzzy
- **Matplotlib** (`matplotlib>=3.9.0`) — visualisasi grafik evaluasi pengujian
- **Pygame CE** (`pygame-ce>=2.5.0`) — simulasi 2D interaktif lapangan badminton

Instalasi dependensi:
```bash
pip install -r requirements.txt
```

---

## Cara Menjalankan Program

Seluruh fitur dijalankan dari satu program utama [`main.py`](main.py):

```bash
# 1. Jalankan seluruh suite benchmark (ekspor CSV + 7 grafik PNG) lalu buka simulasi Pygame 2D
python main.py --mode all

# 2. Hanya jalankan benchmark pengujian & simpan hasil ke outputs/
python main.py --mode bench

# 3. Langsung buka simulasi interaktif Pygame 2D
python main.py --mode sim

# 4. Ubah peta/parameter lewat konfigurasi eksternal tanpa membongkar kode
python main.py --mode sim --config config.json --readiness-offset -25

# 5. Jalankan seluruh unit test verifikasi (7 test)
python -m unittest discover -s tests -v
```

---

## Kontrol Interaktif Simulasi Pygame

| Kontrol | Fungsi |
|---|---|
| `1` / `2` / `3` | Ubah kondisi masukan Fuzzy: **Lawan Lelah (-25%)** / **Normal (0%)** / **Lawan Bugar (+25%)** dan re-optimasi urutan GA & Brute Force secara *live* |
| `+` / `-` | Geser offset kesiapan lawan secara bertahap (`±5%`) |
| **Klik Kiri di Area Agen** | Tambah / hapus rintangan taktis pada grid & langsung hitung ulang jalur A\* serta urutan GA |
| `SPACE` | Play / Pause animasi reli |
| `←` / `→` | Pindah langkah pukulan mundur / maju |
| `M` | Beralih tampilan rute antara **Genetic Algorithm** dan **Brute Force (Global Optimum)** |
| `H` | Toggle overlay warna tingkat biaya terrain A\* |
| `R` | Ulang animasi dari langkah 1 |
| `C` | Reset rintangan & masukan Fuzzy ke default `config.json` |
| `ESC` | Keluar dari simulasi |

---

## Ringkasan Hasil Pengujian

- **A\* (6 pasangan titik × 20 run):** Panjang jalur `6–13` langkah, biaya `10.50–21.56`, simpul diperiksa `16–69`, rata-rata waktu `0.77–2.86 ms`.
- **Logika Fuzzy Mamdani (9 kombinasi termasuk nilai batas):** Batas terburuk `(0, 100%) → 17.02 (Rendah)`, tengah `(7.5, 50%) → 50.00 (Sedang)`, batas terbaik `(15, 0%) → 82.97 (Tinggi)`.
- **Bukti Pengaruh Fuzzy terhadap Urutan Optimal:**
  - *Lawan Lelah (-25%)* → `Z8 → Z5 → Z7 → Z6 → Z4 → Z1 → Z3 → Z2` (Fitness `74.56`)
  - *Kondisi Normal (0%)* → `Z4 → Z3 → Z5 → Z6 → Z1 → Z2 → Z8 → Z7` (Fitness `68.68`)
  - *Lawan Bugar (+25%)* → `Z2 → Z1 → Z3 → Z4 → Z6 → Z5 → Z8 → Z7` (Fitness `58.68`)
- **GA (4 konfigurasi × 5 seed) vs Brute Force (`40.320` permutasi):** Konfigurasi terbaik **Config A** (`P=40, G=80, pc=0.80, pm=0.15`) mencapai rata-rata fitness `68.584 ± 0.201` (gap hanya **`0.146%`** dari optimum global `68.684`, `80%` tepat optimum global, **`4.49×` lebih cepat** dari Brute Force).

| Jalur A\* | Pembuktian Pengaruh Fuzzy | GA vs Brute Force |
|---|---|---|
| ![A* Paths](outputs/astar_paths.png) | ![Fuzzy Proof](outputs/fuzzy_behavior_proof.png) | ![GA vs BF](outputs/ga_vs_bruteforce.png) |

---

## Struktur Proyek

```text
PTK3-KB/
├── main.py                      # Entry point utama (--mode all|bench|sim|preview)
├── config.json                  # Konfigurasi eksternal peta, biaya, rintangan, zona, Fuzzy, GA
├── config.py                    # Loader konfigurasi JSON
├── requirements.txt             # Daftar pustaka Python
├── core/
│   ├── court.py                 # Model grid 15x30, terrain cost, rintangan dinamis, 8 zona
│   ├── astar.py                 # Algoritma A* (8 arah, heuristik Octile admissible)
│   ├── fuzzy.py                 # Sistem Fuzzy Mamdani (fuzzifikasi, 9 aturan, centroid)
│   ├── evaluator.py             # Integrasi closed-loop A* + Fuzzy & fungsi fitness
│   ├── genetic.py               # Genetic Algorithm (OX1, Swap Mutation, Tournament, Elitism)
│   └── bruteforce.py            # Enumerasi eksak 8! = 40.320 permutasi
├── viz/
│   ├── pygame_sim.py            # Visualisasi 2D interaktif + kontrol live Fuzzy & rintangan
│   └── plots.py                 # Generator 7 grafik evaluasi Matplotlib
├── experiments/
│   └── run_benchmarks.py        # Runner seluruh pengujian & ekspor CSV/JSON/PNG
├── tests/
│   └── test_core.py             # Unit test verifikasi inti (7/7 lulus)
└── outputs/                     # Hasil grafik PNG, tabel CSV, dan summary.json
```
