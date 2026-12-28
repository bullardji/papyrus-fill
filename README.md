# Papyrus Fill

CPU-only **open-boundary unmapped sheet unrolling (`extend`)**, **M7 and M7-free raw-CT surface reconstruction from `<1%` sparse guides (`reconstruct`)**, **enclosed-gap completion (`repair`)**, and **risk-directed offline depth review** for registered Vesuvius Challenge (`VC3D`) `tifxyz` meshes (`< 580 MB` peak RSS on 150k-vertex windings, `< 290 MB` on local patches).

![Zoomed newly unrolled ancient Greek columns on +10.44 cm² of previously unmapped PHerc0211 papyrus via one CLI command](docs/unmapped-pherc0211-columns.png)

## Why this exists

Unrolling a carbonized Herculaneum scroll requires keeping a traced surface locked to a single papyrus sheet across tens of square centimeters of folds, tears, compressed wraps, and missing regions — **even where neural surface predictions (M7) drop out, and past the edge of any existing segment into completely unmapped papyrus**.

**Papyrus Fill (`v0.5.0`)** solves five core bottlenecks on CPU alone (~2,900 lines of flat Python + a 330-line offline HTML reviewer, zero new neural training, zero GPU):

1. **One-command open-boundary unrolling into unmapped papyrus (`papyrus-fill extend`, auto-subdividing `grow()` in `solver.py`):** Automatically normalizes coarse VC3D meshes (`scale = 0.05`, `pitch = 20` vx/cell → `3×3` fine pitch `6.67` vx/cell with $C^2$ boundary collar extrapolation), marches disconnected edges independently, and fuses M7 ridges with raw-CT multi-layer NCC slopes to unroll directly past existing `tifxyz` boundaries:
   - **Genuinely unmapped `PHerc0211` unrolling (`+10.44 cm²` = `+1,044 mm²`, `+135.7%` beyond the sole public `PHerc0211` segment `crop1711-lines123-v9`):** Running `papyrus-fill extend crop1711-lines123-v9 --up 84 --m7 PHerc0211 --ct PHerc0211 --use-ct` (`0` holds, `0` folds, CPU-only) extends the full `55.6 mm` width by `+15.7 mm` upward, revealing **multiple new lines of ancient Greek letters across both the left and right text columns** confirmed independently by MIT `Reader V4` and `Argus V3` while vanishing in the reversed-depth control (**`3.16×`** forward/reverse ratio on the right column: `6.01%` vs `1.91%`; `2.15×` in `Argus V3`: `17.23%` vs `8.02%`), with continuous horizontal recto fibers and sub-voxel sheet-lock verified across 4 axial XY slices (`Z = 8200 → 6200`) and 4 vertical normal CT cross-sections.
2. **Biharmonic sparse-guide integration (`GuideIntegrator` in `reconstruct.py`):** Standard 2D Poisson slope integration collapses on isolated point guides because $H^1(\mathbb{R}^2)$ does not embed into $C^0$ (single-point Dirichlet constraints have zero 2D capacity and produce logarithmic pin singularities $G(r) \sim \log r$). Minimizing $\|Dh - g\|^2 + \tau \|Lh - D^T g\|^2$ ($\tau = 64$, keeping guide rows of $L$) plus a tight final ridge anchor lifts the energy to $H^2(\mathbb{R}^2) \hookrightarrow C^0(\mathbb{R}^2)$ so every sparse guide anchors its surrounding sheet smoothly — down to **`0.20%` guides (`1` point per `4.5 mm`)**.
3. **M7-free raw-CT multi-layer NCC tracking & M7+CT fusion (`ct_ncc_slopes` + `ct_sheet_anchor` in `solver.py`):** Between adjacent normal rays (`5–6` vx apart), the physical multi-layer papyrus stack in bandpass raw CT shifts rigidly by the local sheet slope `dh/du, dh/dv`. Computing sub-voxel normalized cross-correlation slopes directly on raw CT — paired with a cross-sectional sheet template learned from the known anchor vertices — **removes the hard dependency on M7 predictions completely**:
   - On the 5 weak-M7 `PHerc0211` tasks where `GrowPatch` collapses (`20.44`) and M7-only `Papyrus Fill` scored `55.56`, **100% M7-free pure raw-CT CPU `Papyrus Fill` jumps to `77.94`** (`97.05` and `96.52` with `0.0%` bad on holes; `51.67` and `75.95` on open extensions) — beating GPU `SurfNet S5` (`68.15`) by `+9.8 pts` and matching raw-CT GPU `Recto Local` (`79.04`) with **zero neural networks and zero GPU**.
4. **Quantitative ancient Greek ink recovery on masked holes & sparse guides (`domenicor046/reader-v4` & `ruiconte/argus-v3`):**
   - **Inside a `10.1 × 16.9 mm` hole cut through 3 lines of Greek text on `PHerc0211_lines` (`crop1711-lines123-v9`):** Plate interpolation wipes the text out (`Geom 30.3`, `Reader V4 r = 0.494`, `Dice@0.5 = 0.392`), while **Pure Raw-CT (0 M7, CPU)** restores readable letters (`Geom 69.1`, **`r = 0.824`, `Dice = 0.711`**) and **Hybrid M7+CT (`16 s` CPU)** reaches `Geom 82.0`, **`r = 0.879`, `Dice = 0.762`**.
   - **Whole-surface sparse-guide reconstruction (`PHerc0211_lines`, `157` guides = `0.84%`, CPU only):** Restores all three lines of ancient Greek (`Reader V4 r = 0.9275 / Dice@0.5 = 0.779` vs TPS `0.645 / 0.462`; `Argus V3 r = 0.9261 / Dice@0.5 = 0.845` vs TPS `0.658 / 0.552`).
5. **Risk-directed human-in-the-loop checkpoints (`checkpoints.py`, `review.html`):** Ranks vertices by weak support, coarse-to-fine drift, tile disagreement, and fold/limit flags (`4.8×` error enrichment across 12 held-out surfaces), and applies compact Wendland $C^2$ depth pins (`radius = 10`) in a single-file offline reviewer while keeping all anchors bit-identical.

![Full-width +10.44 cm² unmapped PHerc0211 unrolling above crop1711-lines123 — Flattened CT, Reader V4, Argus V3, and reversed control](docs/unmapped-pherc0211-full.png)

![Raw CT axial XY and vertical normal cross-section sheet-lock verification across +15.7 mm of unmapped PHerc0211](docs/unmapped-pherc0211-axial.png)

---

### Headline results (`v0.5.0`)

#### 0. Unmapped `PHerc0211` unrolling (`+10.44 cm²`) & single-seed radial unrolling (`docs/results/unmapped_pherc0211_v05.json`, `docs/results/single_seed_v05.json`)

- **Unmapped `PHerc0211` (`papyrus-fill extend crop1711-lines123-v9 --up 84 --m7 PHerc0211 --ct PHerc0211 --use-ct`):**
  - Unrolls **`+1,044.4 mm²` (`+10.44 cm²`)** above the original `769.9 mm²` public segment (`+135.7%` more area, `0` holds, `0` folded vertices, `12.4%` weak support, `extended_xyz_sha256 = 3dbae54d9b331e39...`).
  - **Dual MIT ink verification (forward vs. reversed-depth negative control):**
    - Right text column (`cols 175..285`, `+15.7 mm` new): `Reader V4` **`6.01%` fwd vs `1.91%` rev (`3.16×`)**, `Argus V3` **`17.23%` fwd vs `8.02%` rev (`2.15×`)**.
    - Left text column (`cols 10..95`, `+15.7 mm` new): `Reader V4` **`6.02%` fwd vs `4.20%` rev (`1.44×`)**, `Argus V3` `14.71%` fwd vs `13.42%` rev.
    - Full unmapped band (`0–5.2 mm` above Line 1): `Reader V4` **`5.32%` fwd vs `2.38%` rev (`2.24×`)**, `Argus V3` **`13.51%` fwd vs `7.71%` rev (`1.75×`)**. *(Across `5.2–15.7 mm`, a physical delamination crack in the central inter-column margin `cols 100..175` triggers reversed-depth noise `5.58%` fwd vs `7.31%` rev, while both text columns on either side remain forward-face Greek lines.)*
- **Single-seed radial unrolling from ONE `~1.1 mm` (`7×7` coarse) center seed (zero other guides, CPU-only):**
  - Held-out `PHerc0139_w047`: `12.7 × 12.7 mm` (`160 mm²`, `0.75%` seed) → **`85.45`** vs `2.90` plate (`99.5%` cov, `1.56 vx` median, `3.2%` bad, `13.2 s`); `19.0 × 19.0 mm` (`361 mm²`, `0.33%` seed) → **`89.66`** (`99.4%` cov, `1.13 vx` median, `3.1%` bad, `30.5 s`).
  - Held-out `PHerc1447_w060`: `12.7 × 12.7 mm` (`160 mm²`, `0.75%` seed) → **`82.29`** vs `9.48` plate (`98.7%` cov, `2.06 vx` median, `6.5%` bad, `12.0 s`).
  - Honest failure boundary: single seeds crossing wide physical delamination cracks (`PHerc0211_lines` `52.87` vs `5.53` plate) or noisy M7 folds (`PHerc0841_w00` `21.39` vs `3.70` plate) lose half the sheet past the tear — showing why wide-edge extension locks across cracks while zero-mesh whole-scroll unrolling requires multi-seed stopping at tears plus `GuideIntegrator` stitching.

![Recovering ancient Greek letters inside a 10 × 17 mm hole on PHerc0211 using pure raw-CT (0 M7) and hybrid M7+CT](docs/ink-hole-pherc0211.png)

![Ancient Greek ink recovery on held-out PHerc0211 from 0.84% sparse guides — Official Reader V4](docs/ink-pherc0211-lines.png)

#### 1. Weak-M7 `PHerc0211` local benchmark (`n = 5`) — 100% M7-free Pure Raw-CT & Hybrid M7+CT (`docs/results/pherc0211_ct_v04.json`)

Locked `v0.4` solver (`benchmark/frozen_v04.sha256`), unmodified `RectoLocalScrollSolvers` metric:

| Case (`PHerc0211`) | `GrowPatch` (pub.) | `SurfNet S5` (GPU) | `Papyrus M7-only` | **Papyrus Hybrid M7+CT (CPU)** | **Papyrus Pure Raw-CT (0 M7, CPU)** |
|---|---:|---:|---:|---:|---:|
| `1_extension` | 0.78 | 21.1 | 4.93 | **53.64** (`+48.7`) | **51.67** (`+46.7`) |
| `2_extension_sides` | 9.67 | 67.8 | 32.82 | 39.33 | **75.95** (`+43.1`) |
| `3_beside_edge` | 67.84 | 67.2 | 70.64 | **72.76** | 68.51 |
| `4_hole_2.3mm` | 10.34 | 90.0 | 79.45 | 93.88 (`0.0%` bad) | **97.05** (`0.0%` bad, `0.4 s`) |
| `5_hole_1.8mm` | 13.57 | 94.7 | 89.97 | 95.20 (`0.0%` bad) | **96.52** (`0.0%` bad, `2.5 s`) |
| **All 5 `PHerc0211` mean** | **20.44** | **68.15** | **55.56** | **70.96** (`+15.4`) | **77.94** *(vs GPU `Recto Local` `79.04`)* |

#### 2. Whole-surface reconstruction from `<1%` sparse guides — 12 locked held-out surfaces across 5 scrolls (`docs/results/surfaces_v03.json`)

Locked strictly on 3 development windings (`PHerc0139_w031/w037`, `PHerc1447_w058`; mean `79.43` vs `32.56` TPS), then evaluated once on **12 held-out public surfaces spanning 5 scrolls** (`1,059,740` target vertices across **`375.7 cm²`** of papyrus reconstructed from `7,966` sparse guides = **`0.75%`** of vertices):

- **12/12 wins (`+36.0` to `+52.4` pts over upstream TPS on every surface):** Held-out mean **`79.42`** vs **`32.39`** TPS (**`+47.03 pts`**, zero dev-to-eval drop), cutting high-error vertices **5.1×** (`53.7% → 10.5%`), recovering **`234.6 cm²` within `≤ 2` vx vs `63.2 cm²` for TPS (`3.71×`)**, and shrinking the median largest contiguous high-error region **5.7×** (`2,986 → 523`) in `< 580 MB` peak RAM.
- **Per held-out scroll:** `PHerc0139` (`n=7`) **`83.46`** vs `33.58`; `PHerc0211` (`n=1`) **`87.75`** vs `42.80`; `PHerc1447` (`n=2`, First Letters) **`72.75`** vs `30.32`; `PHerc0841` (`n=1`, unseen) **`72.27`** vs `22.90`; `PHerc0343` (`n=1`, unseen First Letters) **`63.36`** vs `27.33`.
- **Risk-directed checkpoints (`+0.35%` of target, 12/12 wins over random):** Top-10% risk vertices concentrate **`4.80×`** more errors (`36.4%` vs `7.6%`; **`29.0×`** on `PHerc0211_lines`). Directed depth pins lift held-out mean **`79.42 → 82.46`** (`248.1 cm²` within `≤ 2` vx) vs `80.84` for identical-budget uniform random pins (**`2.1×`** gain per click).
- **Extreme guide sparsity ablation on `PHerc0139_w031` (`36.8 cm²`, `docs/results/density_ablation_v04.json`):** Down to **`0.20%` guides (`191` points = 1 point per `4.5 mm`)**, upstream TPS collapses to `16.51` (`75.5%` bad, `41,721`-vertex contiguous failure), while `Papyrus Fill` holds **`80.07`** (**`+63.56 pts`** over TPS, `9.4%` bad, `63×` smaller largest bad component).

![Held-out 12-surface multi-scroll benchmark summary](docs/surfaces-summary.png)

![Whole-surface reconstruction from <1% sparse guides across 3 held-out scrolls](docs/surfaces-walkthrough.png)

#### 3. Full 80-case `PHerc0139` local benchmark (`docs/results/upstream85.json`) & 3-scroll irregular outlines

- **All 80 exact upstream `PHerc0139` tasks (`28 fill + 28 extend + 24 context`, replayed via `benchmark/replay.py`):**
  - **All proposals:** **`90.19`** (`3.51%` half-spacing, `4/80` >10% failures, `3.30 s` median CPU, `< 288 MB` RSS) vs published `GrowPatch` **`83.57`** (`+6.62 pts`, 95% site cluster CI `[+3.61, +9.67]`, **`66W / 13L`**) and best published GPU ensembles `GF4Cmedx1TK` / `GF4CmedK` **`87.47`** (`+2.72 pts`).
  - Counting the 5 conservative export holds as `0` gives **`84.66`** (`export_score`).
  - By task: `fill` (`28`) **`92.21`** (`27W/1L` vs `G` `84.24`; **`93.40`** with 1-pass `SurfNet` blend), `extend` (`28`) **`87.58`** (`21W/1T/6L` vs `G` `81.82`), `context` (`24`) **`90.88`** (`18W/6L` vs `G` `84.82`, `0` >10% failures).
- **30 real irregular gap outlines (`PHerc0139`, `PHerc0211`, `PHerc1447`, `benchmark/irregular.py`):** **`92.34`** (`2.08%` half-spacing, `0.91 s` median CPU) vs `87.59` for plate (`22W/8L`) and **`69.45`** (`18.29%`, `24.7 s`) for `VC3D` Ceres inpainting (`29W/1L`).

![Full 80-case PHerc0139 benchmark and 3-scroll irregular outlines](docs/benchmark-summary.png)

---

## Quickstart

Requires Python 3.11+ and CPU only. No GPU, credentials, or local server are needed.

```bash
pip install -e .
```

### 1. Run the 1-command public demo

```bash
papyrus-fill demo --ct --out demo-run
```

Open `demo-run/review.html` directly in any browser (completely offline; zero network requests).

### 2. Extend an existing `tifxyz` segment into unmapped papyrus

```bash
# Unroll +84 coarse rows (+15.7 mm) above an existing VC3D tifxyz using Hybrid M7+CT
papyrus-fill extend path/to/segment.tifxyz --up 84 --m7 PHerc0211 --ct PHerc0211 --use-ct --out ext-up

# Or 100% M7-free pure raw-CT open-edge unrolling (supports --up/--down/--left/--right)
papyrus-fill extend path/to/segment.tifxyz --up 40 --ct PHerc0211 --out ext-ct
```

### 3. Repair holes or masked regions (M7, M7-free raw CT, or Hybrid M7+CT)

```bash
# Fast M7-only hole fill or open-edge extension
papyrus-fill repair path/to/mesh.tifxyz --m7 PHerc1447 --hole 1 --ct PHerc1447 --out run-1
papyrus-fill repair path/to/mesh.tifxyz --m7 PHerc0139 --mask extend_mask.png --out run-ext

# 100% M7-free pure raw-CT solving (zero M7 predictions required!)
papyrus-fill repair path/to/mesh.tifxyz --ct PHerc0211 --hole 1 --out run-ct

# Hybrid M7 + raw-CT fusion (recommended when M7 is sparse or noisy)
papyrus-fill repair path/to/mesh.tifxyz --m7 PHerc0211 --ct PHerc0211 --use-ct --hole 1 --out run-hyb
```

### 4. Reconstruct a whole surface from sparse guide vertices

```bash
# Reconstruct from a sparse tifxyz grid of registered guide points (M7, pure CT, or --use-ct hybrid)
papyrus-fill reconstruct path/to/sparse_guides.tifxyz \
  --m7 PHerc1447 --ct PHerc1447 --max-span 18 --suggest 25 --out rec-1

# Open rec-1/review.html, cycle risk-ranked hot spots, place depth pins, save corrections.json
papyrus-fill reconstruct path/to/sparse_guides.tifxyz \
  --m7 PHerc1447 --ct PHerc1447 --corrections corrections.json --out rec-2
```

`--m7` and `--ct` accept built-in public scan names (`PHerc0139`, `PHerc0211`, `PHerc0343`, `PHerc0841`, `PHerc1447`) or any local/anonymous-HTTPS level-0 Zarr v2 array path. Every command leaves the input `tifxyz` folder untouched, writes to a fresh directory (`draft.tifxyz`, `review.html`, `report.json`), and asserts bit-identical preservation of all anchor/guide vertices.

### Python API

```python
from papyrus_fill.checkpoints import correct, suggest
from papyrus_fill.data import ct_url, m7_url
from papyrus_fill.mesh import Mesh, select
from papyrus_fill.reconstruct import reconstruct
from papyrus_fill.solver import repair
from papyrus_fill.volume import Volume

# 100% M7-free pure raw-CT hole fill or open-edge extension
mesh = Mesh.read("path/to/mesh.tifxyz")
target = select(mesh.valid, hole=1)
ct_vol = Volume(ct_url("PHerc0211"), "~/.cache/papyrus-fill")
result = repair(mesh.points, mesh.valid & ~target, target, evidence=None, ct=ct_vol)

# Whole-surface sparse-guide reconstruction + risk-directed depth checkpoints
sparse = Mesh.read("path/to/sparse_guides.tifxyz")
m7_vol = Volume(m7_url("PHerc1447"), "~/.cache/papyrus-fill")
rec = reconstruct(sparse.points, sparse.valid, m7_vol, pitch=1.0 / sparse.scale[0])
spots = suggest(sparse.valid, rec.solved, rec.risk, limit=25)
revised = correct(rec.points, sparse.valid, rec.solved, [(spots[0][0], spots[0][1], 4.5)])
```

---

## Detailed Benchmarks

### 1. Whole-surface sparse-guide reconstruction (`n = 15`: 3 dev + 12 held-out across 5 scrolls)

Full receipts in [docs/results/surfaces_v03.json](docs/results/surfaces_v03.json) and [docs/results/surfaces_v03.csv](docs/results/surfaces_v03.csv).

| Surface | Split | Guides (`%`) | Target cells | Area (`mm²`) | TPS score | **Papyrus** | **+0.35% Risk** (vs Rand) | Bad `%` (TPS→Pap) | Largest bad (TPS→Pap) | CPU s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0139_w031` | dev | 747 (`0.74%`) | 99,880 | 3,681 | 36.03 | **88.74** | **91.59** (89.75) | 49.2 → **3.3** | 4,464 → **243** | 167.5 |
| `PHerc0139_w037` | dev | 624 (`0.75%`) | 82,621 | 3,035 | 31.41 | **77.91** | **81.89** (79.48) | 54.7 → **9.3** | 3,040 → **1,181** | 134.1 |
| `PHerc1447_w058` | dev | 499 (`0.76%`) | 65,406 | 1,979 | 30.23 | **71.63** | **75.46** (73.88) | 56.8 → **15.8** | 3,192 → **804** | 151.2 |
| `PHerc0139_w047` | eval | 719 (`0.75%`) | 95,678 | 3,536 | 35.50 | **86.52** | **89.58** (87.59) | 50.0 → **4.7** | 2,758 → **267** | 177.1 |
| `PHerc0139_w044` | eval | 737 (`0.75%`) | 98,186 | 3,619 | 33.02 | **85.40** | **88.87** (86.52) | 52.8 → **6.2** | 2,608 → **418** | 180.5 |
| `PHerc0139_w051` | eval | 1,093 (`0.73%`) | 147,774 | 5,451 | 33.81 | **84.19** | **87.01** (85.15) | 51.4 → **7.4** | 3,637 → **442** | 268.8 |
| `PHerc0139_w053` | eval | 1,104 (`0.73%`) | 149,215 | 5,480 | 34.05 | **83.76** | **86.31** (84.60) | 51.3 → **7.4** | 3,215 → **731** | 287.3 |
| `PHerc0139_w043` | eval | 737 (`0.75%`) | 98,186 | 3,604 | 31.67 | **83.22** | **87.01** (84.33) | 54.0 → **7.8** | 4,086 → **384** | 158.6 |
| `PHerc0139_w049` | eval | 790 (`0.74%`) | 105,435 | 3,849 | 34.08 | **82.29** | **86.12** (83.68) | 51.1 → **6.4** | 1,893 → **183** | 199.6 |
| `PHerc0139_w055` | eval | 1,126 (`0.73%`) | 152,361 | 5,488 | 32.94 | **78.81** | **81.63** (79.93) | 53.1 → **10.2** | 4,519 → **923** | 282.3 |
| `PHerc0211_lines` | eval | 157 (`0.84%`) | 18,480 | 638 | 42.80 | **87.75** | **90.01** (88.92) | 40.2 → **6.3** | 1,390 → **379** | 36.9 |
| `PHerc1447_w060` | transfer | 519 (`0.76%`) | 68,002 | 2,053 | 30.33 | **73.65** | **76.12** (75.67) | 56.8 → **14.6** | 3,913 → **803** | 148.6 |
| `PHerc1447_w062` | transfer | 544 (`0.76%`) | 71,445 | 2,100 | 30.31 | **71.84** | **74.92** (74.01) | 56.4 → **15.0** | 4,394 → **1,110** | 156.1 |
| `PHerc0841_w00` | eval | 255 (`0.77%`) | 32,956 | 1,126 | 22.90 | **72.27** | **75.12** (74.25) | 66.5 → **14.9** | 2,414 → **929** | 89.1 |
| `PHerc0343_w047-048` | eval | 185 (`0.83%`) | 22,022 | 628 | 27.33 | **63.36** | **66.86** (65.42) | 60.6 → **24.7** | 1,889 → **605** | 58.1 |
| **Held-out mean (`n=12`)** | **5 scrolls** | **7,966 (`0.75%`)** | **1,059,740** | **37,571** | **32.39** | **79.42** | **82.46** (80.84) | **53.7 → 10.5** | **2,986 → 523** | **167.8** |

### 2. Sparse-guide density ablation (`PHerc0139_w031`, `36.8 cm²`, dev)

| Grid spacing (`step`) | Guides (`%` of winding) | Upstream TPS | **Papyrus Fill** | Gain vs TPS | Largest bad (TPS → Papyrus) |
|---|---:|---:|---:|---:|---|
| `step=12` (~2.2 mm) | `747` (`0.74%`) | `36.03` (`49.2%` bad) | **`88.74`** (`3.3%` bad) | `+52.71` | `4,464 → 243` (`18×`) |
| `step=16` (~3.0 mm) | `423` (`0.43%`) | `25.86` (`61.9%` bad) | **`86.66`** (`4.4%` bad) | `+60.80` | `15,266 → 527` (`29×`) |
| `step=20` (~3.7 mm) | `278` (`0.28%`) | `20.16` (`70.3%` bad) | **`83.44`** (`6.7%` bad) | `+63.28` | `16,539 → 534` (`31×`) |
| **`step=24` (~4.5 mm)** | **`191` (`0.20%`)** | **`16.51`** (`75.5%` bad) | **`80.07`** (`9.4%` bad) | **`+63.56`** | **`41,721 → 662` (`63×`)** |

### 3. Full 80-case `PHerc0139` local benchmark (`fill` + `extend` + `context`, exact upstream replay)

| Method | Compute | **ALL 80** | `fill` (28) | `extend` (28) | `context` (24) | Half-sp err | Fails >10% | Paired Δ on ALL 80 [95% site CI] |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Papyrus Fill` (all proposals)** | **CPU (<288 MB)** | **90.19** | **92.21** | **87.58** | **90.88** | **3.51%** | **4** | — *(export score w/ 5 holds = 0: **84.66**)* |
| `GF4Cmedx1TK` (pub.) | CPU + GPU | 87.47 | 92.42 | 81.89 | 88.22 | 5.27% | 13 | -2.72 [-5.12, -0.13] (50W/30L) |
| `GF4CmedK` (pub.) | CPU + GPU | 87.47 | 92.18 | 82.70 | 87.53 | 5.26% | 9 | -2.72 [-4.48, -0.63] (51W/29L) |
| `GF4Cmedx1T` (pub.) | CPU + GPU | 85.25 | 92.49 | 76.25 | 87.30 | 7.23% | 19 | -4.94 [-8.50, -1.79] (54W/26L) |
| `G` (`GrowPatch`, pub.) | CPU | 83.57 | 84.24 | 81.82 | 84.82 | 6.35% | 19 | -6.62 [-9.67, -3.61] (66W/13L) |
| `RF` (`Recto Local`, pub.) | GPU | 80.02 | 86.47 | 71.30 | 82.67 | 9.64% | 29 | -10.17 [-13.47, -7.04] (70W/10L) |
| `S5` (`SurfNet`, pub.) | GPU | 54.13 | 86.54 | 33.73 | 40.11 | 40.65% | 59 | -36.06 [-41.15, -31.10] (71W/9L) |
| `E` (thin-plate, pub.) | CPU | 31.18 | 48.59 | 24.39 | 18.79 | 61.07% | 75 | -59.01 [-63.50, -54.57] (80W/0L) |

---

## Visual Walkthroughs

### PHerc0139 open-boundary extensions (`320×320` 15.2 mm, 5-cell context strip, and lowest-scoring extend)

![PHerc0139 open-boundary walkthrough](docs/extend-walkthrough.png)

### Offline review UI on a real 616-vertex PHerc1447 enclosed gap

![Offline review interface on a real 616-vertex PHerc1447 enclosed gap](docs/review-ui.png)

### PHerc1447 existing enclosed gaps (unverified qualitative proposals, no reference ground truth)

![PHerc1447 natural gaps](docs/pherc1447-natural-gaps.png)

---

## Known Limitations

- **Automatic export holds cannot certify winding identity:** On the 80-case `PHerc0139` local benchmark, 5 `fill`/`context` proposals triggered conservative holds while 4 `extend` proposals exceeded `10%` error without triggering a hold (because a clean jump onto an adjacent parallel wrap still has strong M7 ridge support). Human inspection in `review.html` or `VC3D` remains essential.
- **Raw-CT I/O overhead when streaming cold CT chunks:** Pure raw-CT and hybrid M7+CT modes sample level-0 CT chunks; on warm local caches compute takes `0.4–16 s`, while cold HTTPS downloads of large CT regions are bandwidth-bound. Where M7 is already dense (`PHerc0139`), fast M7-only mode remains optimal.
- **Not yet a zero-seed whole-scroll auto-tracer:** `extend` starts from an existing traced edge or seed patch, and `reconstruct` requires sparse UV guides (`~0.20%–0.75%` of vertices) and intentionally refuses to extrapolate outside supported Delaunay triangles; single-seed radial growth reaches `1.6–3.6 cm²` (`82–90` score on `PHerc0139`/`PHerc1447`) but splits across wide physical delamination cracks (`PHerc0211`, `PHerc0841`), so multi-winding whole-scroll automation requires multi-seed placement + delamination stopping + `GuideIntegrator` stitching.
- **Unmapped `PHerc0211` text requires expert papyrological reading:** While two independent official ink models (`Reader V4` & `Argus V3`), reversed-depth negative controls (`3.16×` forward/reverse ratio on the right column), continuous horizontal recto CT fibers, and 4 axial XY / 4 vertical normal CT cross-sections confirm new letterforms on the same physical sheet across `+10.44 cm²`, formal paleographic transcription and independent confirmation by scroll unwrappers remain open.

## Verification and Reproducibility

```bash
# Unit tests, linter, and v0.5 locked solver checksums
pip install -e ".[test]"
pytest -q
ruff check src tests
sha256sum -c benchmark/frozen_v05.sha256

# Build wheel cleanly
python -m pip wheel --no-deps .

# Reproduce all 85 local fill/extend/context cases on exact upstream masks
python benchmark/replay.py /path/to/RectoLocalScrollSolvers work/all85 work/upstream85.json --workers 4

# Reproduce all 15 whole-surface sparse-guide reconstructions across 5 scrolls
python benchmark/surfaces.py /path/to/RectoLocalScrollSolvers work/surfaces --stage run --workers 4 --out work/surfaces_v03.json
```

## License and Data Attribution

- Code is licensed under the [MIT License](LICENSE).
- CT volumes and M7 surface predictions are accessed anonymously from the Vesuvius Challenge Open Data bucket (`https://scrollprize.org/data`, CC BY-NC 4.0) and are never redistributed here. Ink verification used official MIT-licensed checkpoints [`domenicor046/reader-v4`](https://huggingface.co/domenicor046/reader-v4) and [`ruiconte/argus-v3`](https://huggingface.co/ruiconte/argus-v3) via `ScrollPrize/villa`. See [NOTICE.md](NOTICE.md) for full attribution.
