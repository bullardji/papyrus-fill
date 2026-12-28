# Papyrus Fill

CPU-only **whole-surface reconstruction from `<1%` sparse guides**, **enclosed-gap completion**, **open-boundary sheet extension**, and **risk-directed offline depth review** for registered Vesuvius Challenge (`VC3D`) `tifxyz` meshes (`< 580 MB` peak RSS on 150k-vertex windings, `< 290 MB` on local patches).

![Whole-surface reconstruction from <1% sparse guides across 3 held-out scrolls](docs/surfaces-walkthrough.png)

## Why this exists

Unrolling a Herculaneum scroll requires keeping a traced mesh locked to a single papyrus sheet across tens of square centimeters of folds, tears, compressed wraps, and missing regions. In practice, annotators face three closely linked geometry bottlenecks:

1. **Whole-surface reconstruction from sparse guide points (`reconstruct`):** Given `<1%` registered guide vertices on a UV grid, thin-plate splines (`TPS`) cut straight through neighboring sheets (`32.4` mean score, `53.7%` half-spacing error across 12 held-out surfaces on 5 scrolls). Standard 2D Poisson slope integration also fails on isolated point guides because $H^1(\mathbb{R}^2)$ does not embed into $C^0$ — point Dirichlet constraints have zero 2D capacity and produce logarithmic pin singularities ($G(r) \sim \log r$) that decouple the sheet on tight folds.
2. **Open-boundary extension & enclosed-hole repair (`repair`):** Existing tools either require a GPU ensemble (`SurfNet` / `RectoLocalScrollSolvers`), struggle on one-sided strips (`SurfNet S5` drops to `33.7` on open extensions), or take tens of seconds per patch (`GrowPatch`, `VC3D` Ceres inpainting).
3. **Human review triage (`review.html` + `checkpoints`):** Automatic checks cannot certify winding identity on fused papyrus; annotators need an offline reviewer that ranks the highest-risk vertices first and applies exact local depth pins without mutating existing anchors.

**Papyrus Fill (`v0.3.0`)** addresses all three on CPU alone in ~2,600 lines of flat Python + a 330-line offline HTML reviewer:
- **`GuideIntegrator` (`reconstruct.py`):** Minimizes $\|Dh - g\|^2 + \tau \|Lh - D^T g\|^2$ (including guide rows of $L$, $\tau = 64$) with a final tight M7 ridge anchor (`r = 2.5` vx). Lifting the slope integrator to $H^2$ (biharmonic $\Delta^2$, whose 2D Green's function $r^2 \log r$ is continuous at $r=0$) eliminates point-pin singularities and anchors an entire neighborhood around every sparse guide.
- **Unified mixed-boundary solver (`solver.py`):** `MixedPoisson` (Dirichlet on anchors, Neumann on open edges) solves enclosed holes and bracketed bridges globally and advances long one-sided cantilevers by receding-horizon marching (`window = 24`, `commit = 8`).
- **Risk-directed depth checkpoints (`checkpoints.py`, `review.html`):** Ranks vertices by weak M7 support, coarse-to-fine drift, overlapping-tile disagreement, and fold/range flags; applies positive-definite compact Wendland $C^2$ normal displacements (`radius = 10`) that preserve all existing guides bit-identically.

---

### Headline results (`v0.3.0`)

#### 1. Whole-surface reconstruction from `<1%` sparse guides — 12 locked held-out surfaces across 5 scrolls (`docs/results/surfaces_v03.json`)

Solver locked (`benchmark/frozen_v03.sha256`) strictly on 3 development surfaces (`PHerc0139_w031`, `PHerc0139_w037`, `PHerc1447_w058`; mean `79.43` vs `32.56` TPS), then evaluated once on **12 held-out public surfaces spanning 5 scrolls** (`1,059,740` target vertices across **`375.7 cm²`** of papyrus reconstructed from `7,966` sparse guides = **`0.75%`** of vertices, `step = 12` cells, unmodified `RectoLocalScrollSolvers` point-to-triangle metric):

- **12/12 wins across all 5 scrolls (`+36.0` to `+52.4` pts over upstream TPS on every surface):**
  - **Held-out mean (`n = 12`):** **`79.42`** vs **`32.39`** for upstream `thin_plate_fill` (**`+47.03 pts`**, zero dev-to-eval drop from `79.43`), cutting high-error vertices **5.1×** (`53.68% → 10.46%`), recovering **`234.6 cm²` (`23,464 mm²`) within `≤ 2` voxels vs `63.2 cm²` for TPS (`3.71×` more crisp papyrus area)**, and shrinking the median largest contiguous high-error component **5.7×** (`2,986 → 523` vertices).
  - **Per held-out scroll:**
    - `PHerc0139` (`n = 7`, `310.3 cm²`): `33.58 →` **`83.46`** (`+49.87`, `+0.35%` risk pins **`86.65`**, `5.12%` bad)
    - `PHerc0211` (`n = 1`, `6.4 cm²`, sparse-M7 scroll): `42.80 →` **`87.75`** (`+44.95`, `+0.35%` risk pins **`90.01`**, `3.86%` bad)
    - `PHerc1447` (`n = 2`, `41.5 cm²`, First Letters scroll): `30.32 →` **`72.75`** (`+42.43`, `+0.35%` risk pins **`75.52`**)
    - `PHerc0841` (`n = 1`, `11.3 cm²`, unseen scroll): `22.90 →` **`72.27`** (`+49.37`, `+0.35%` risk pins **`75.12`**)
    - `PHerc0343` (`n = 1`, `6.3 cm²`, unseen First Letters scroll): `27.33 →` **`63.36`** (`+36.03`, `+0.35%` risk pins **`66.86`**)
- **Risk triage & directed checkpoints (12/12 wins over uniform random checkpoints):**
  - Top-10% highest-risk vertices concentrate **`4.80×`** higher error rate (`36.38%` vs `7.58%`; **`29.0×`** on `PHerc0211_lines`: `48.13%` vs `1.66%`).
  - Applying `+0.35%` risk-directed 1D normal depth checkpoints lifts held-out mean from **`79.42 → 82.46`** (`248.1 cm²` within `≤ 2` vx, `8.08%` bad) vs `80.84` for identical-budget uniform random pins (**`2.1×` more score gain per click**, beating random on **12/12** held-out surfaces).
  - Peak RSS stays under **`580 MB`** even on `152,361`-vertex (`56 cm²`) windings (`0` missing vertices on all 15 surfaces).

![Held-out 12-surface multi-scroll benchmark summary](docs/surfaces-summary.png)

#### 2. Local hole filling, open-edge extension & context — all 85 exact upstream tasks (`docs/results/upstream85.json`)

Replayed end-to-end through the public `repair()` solver on the exact upstream random mask sequence (`benchmark/replay.py`, `RectoLocalScrollSolvers` `54435f43`, unmodified metric):

- **Full 80-case `PHerc0139` benchmark (`28 fill + 28 extend + 24 context`):**
  - **All proposals:** **`90.19`** (`3.51%` half-spacing error, `4/80` >10% failures, `3.30 s` median CPU, `< 288 MB` RSS) vs **`83.57`** for published `GrowPatch` (`+6.62 pts`, 95% site cluster CI `[+3.61, +9.67]`, **`66W / 13L`**, `19` failures) and **`87.47`** for best published GPU ensembles `GF4Cmedx1TK` / `GF4CmedK` (`+2.72 pts`).
  - **Counting the 5 automatic export holds as 0:** **`84.66`** (`export_score`). All 5 holds were on `fill`/`context` cases with `< 9%` error, while 4 `extend` cases exceeded `10%` error without triggering a hold (see Known Limitations).
  - **By task (`PHerc0139`):** `fill` (`n=28`) **`92.21`** (`27W/1L` vs `G` `84.24`; **`93.40`** with 1-pass base `SurfNet` blend), `extend` (`n=28`) **`87.58`** (`21W/1T/6L` vs `G` `81.82`, vs `SurfNet S5` `33.73`), `context` (`n=24`) **`90.88`** (`18W/6L` vs `G` `84.82`, `0` >10% failures).
- **Weak-M7 `PHerc0211` local tasks (`n = 5`):** CPU-only `Papyrus Fill` scores **`54.68`** (`5/5` wins vs `GrowPatch` `20.44`), trailing raw-CT GPU methods (`RF` `79.04`, `S5` `68.15`). On the 2 `fill` cases, initializing 1 unperturbed pass of base `SurfNet` from `Papyrus Fill` reaches **`97.92`** raw / **`93.36`** blend (`0.00%` half-spacing).
- **Real irregular gap outlines across 3 scrolls (`n = 30`, `benchmark/irregular.py`):** **`92.34`** (`2.08%` half-spacing, `0.91 s` median CPU) vs `87.59` for plate (`22W/8L`) and `69.45` (`18.29%` half-spacing, `24.7 s`) for `VC3D` Ceres inpainting (`29W/1L`).

![Full 80-case PHerc0139 benchmark and 3-scroll irregular outlines](docs/benchmark-summary.png)

---

## Quickstart

Requires Python 3.11+ and CPU only. No GPU, credentials, or local server are needed.

```bash
pip install -e .
```

### 1. Run the 1-command public demo

Downloads a verified 1.9 mm incomplete `PHerc0139` example mesh (`examples/hole_1.9mm/sheet.tifxyz` from `RectoLocalScrollSolvers`), samples public M7 predictions on demand, and writes a proposed repair and offline review page:

```bash
papyrus-fill demo --ct --out demo-run
```

Open `demo-run/review.html` directly in any browser (works completely offline; no network requests are made).

### 2. Reconstruct a whole surface from sparse guide vertices

```bash
# Reconstruct from a sparse tifxyz grid of registered guide points
papyrus-fill reconstruct path/to/sparse_guides.tifxyz \
  --m7 PHerc1447 --ct PHerc1447 --max-span 18 --suggest 25 --out rec-1

# Open rec-1/review.html, cycle risk-ranked hot spots, place depth pins, save corrections.json
papyrus-fill reconstruct path/to/sparse_guides.tifxyz \
  --m7 PHerc1447 --ct PHerc1447 --corrections corrections.json --out rec-2
```

### 3. Fill an enclosed hole or extend an open sheet edge

```bash
# List enclosed gaps and check two-cell rim eligibility
papyrus-fill holes path/to/mesh.tifxyz

# Enclosed hole
papyrus-fill repair path/to/mesh.tifxyz \
  --m7 PHerc1447 --hole 1 --ct PHerc1447 --out run-1

# Open-boundary extension or custom mask (single-channel image on mesh grid)
papyrus-fill repair path/to/mesh.tifxyz \
  --m7 PHerc0139 --mask extend_mask.png --ct PHerc0139 --out run-ext

# Re-solve with pins saved from review.html
papyrus-fill repair path/to/mesh.tifxyz \
  --m7 PHerc1447 --hole 1 --ct PHerc1447 --pins pins.json --out run-2
```

`--m7` and `--ct` accept built-in public scan names (`PHerc0139`, `PHerc0211`, `PHerc0343`, `PHerc0841`, `PHerc1447`) or any local/anonymous-HTTPS level-0 Zarr v2 array path. Every command leaves the input `tifxyz` folder untouched, writes to a new output directory (`draft.tifxyz`, `review.html`, `report.json`), and asserts bit-identical preservation of all anchor/guide vertices.

### Python API

```python
from papyrus_fill.checkpoints import correct, suggest
from papyrus_fill.data import m7_url
from papyrus_fill.mesh import Mesh, select
from papyrus_fill.reconstruct import reconstruct
from papyrus_fill.solver import repair
from papyrus_fill.volume import Volume

# Whole-surface sparse-guide reconstruction + risk-directed depth checkpoints
sparse = Mesh.read("path/to/sparse_guides.tifxyz")
vol = Volume(m7_url("PHerc1447"), "~/.cache/papyrus-fill")
rec = reconstruct(sparse.points, sparse.valid, vol, pitch=1.0 / sparse.scale[0])
spots = suggest(sparse.valid, rec.solved, rec.risk, limit=25)
revised = correct(rec.points, sparse.valid, rec.solved, [(spots[0][0], spots[0][1], 4.5)])

# Local hole completion or open-edge extension
mesh = Mesh.read("path/to/mesh.tifxyz")
target = select(mesh.valid, hole=1)
result = repair(mesh.points, mesh.valid & ~target, target, vol)
```

---

## Method

1. **Biharmonic-regularized sparse-guide integration (`reconstruct.py`):**
   - Computes the union of Delaunay triangles among sparse guides with all edges `≤ max_span` (never extrapolates outside supported triangles) and initializes coordinates with blended local thin-plate splines.
   - Solves overlapping tiles (`60×60` coarse cells, subdivided to ~6.5 vx/cell, raised-cosine feathering) along normal rays (`±96` vx).
   - `GuideIntegrator` minimizes $\|D h - g\|^2 + \tau \|L h - D^T g\|^2$ ($\tau = 64$, keeping guide rows of $L$ in the divergence residual) with a final tight M7 ridge anchor (`r = 2.5` vx, `w = 0.04 * mass`). Because $H^2(\mathbb{R}^2) \hookrightarrow C^0(\mathbb{R}^2)$, sparse guide pins smoothly couple their surrounding sheet without the 2D logarithmic singularity of first-order Poisson.
2. **Risk-directed checkpointing (`checkpoints.py`):**
   - Scores every reconstructed vertex by weak M7 ridge support (`0.40`), coarse-to-fine height drift (`0.25`), overlapping-tile disagreement (`0.25`), displacement magnitude (`0.10`), and fold/depth-limit flags (`1.0`).
   - Greedy spatially suppressed ranking (`suggest`) directs annotators to uncertain regions; confirmed 1D normal offsets (`±36` vx) propagate via positive-definite compact Wendland $C^2$ radial bases (`radius = 10` cells) while locking all original guides exactly.
3. **Local enclosed holes & open-boundary extension (`geometry.py`, `solver.py`, `volume.py`):**
   - Minimizes discrete bending energy (`natural_plate`) over `known | target`, streams M7 normal profiles through a `96 MB` tile LRU cache with strip-wise zero-copy ridge detection, and integrates slopes with `MixedPoisson` (one global `±120` vx pass for holes/bridges `overhang ≤ 24`; receding-horizon marching `window = 24 / commit = 8` along `±48` vx for long open cantilevers).

---

## Benchmarks

### 1. Whole-surface reconstruction from `<1%` sparse guides (`n = 15`: 3 dev + 12 held-out across 5 scrolls)

Full per-surface metrics in [docs/results/surfaces_v03.json](docs/results/surfaces_v03.json) and [docs/results/surfaces_v03.csv](docs/results/surfaces_v03.csv).

| Surface | Split | Guides (`%`) | Target cells | Area (`mm²`) | TPS score | **Papyrus v0.3** | **+0.35% Risk** (vs Rand) | Bad `%` (TPS→Pap) | Largest bad (TPS→Pap) | CPU s |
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

### 2. Full 80-case `PHerc0139` local benchmark (`fill` + `extend` + `context`, exact upstream replay)

Exact upstream random masks replayed via `benchmark/replay.py` ([docs/results/upstream85.json](docs/results/upstream85.json)). Published comparator timings are from upstream runs on different hardware/IO setups and are not controlled wall-clock speedups.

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

### 3. Optional 1-pass `SurfNet` blend (`fill`) & 3-scroll irregular outlines (`n = 30`)

- **1-pass base `SurfNet` initialized from `Papyrus Fill` (`benchmark/refine.py`, `fill`):** **`93.40`** (50/50 blend, `28W/0L` vs `G`) on `PHerc0139` (`n=28`), and **`97.92`** raw / **`93.36`** blend (`0.00%` half-spacing) on `PHerc0211` (`n=2`, vs `38.19` for `GF4Cmedx1T`).
- **30 real irregular gap outlines (`PHerc0139`, `PHerc0211`, `PHerc1447`, `benchmark/irregular.py`):** **`92.34`** (`2.08%` half-spacing, `0.91 s` median CPU) vs `87.59` for plate (`22W/8L`) and `69.45` (`18.29%`, `24.7 s`) for `VC3D` Ceres inpainting (`29W/1L`).
- **Development ablation (PufferLib RL pilot vs CPU ridge solver, `n = 18`):** Native PufferLib RL CT-only tracer beat plate on 18/18 cases (`65.50` vs `39.86`), while deterministic CPU ridge integration reached `87.06` and beat RL on every case.

---

## Visual Walkthroughs

### PHerc0139 open-boundary extensions (`320×320` 15.2 mm, 5-cell context strip, and lowest-scoring extend)

![PHerc0139 open-boundary walkthrough](docs/extend-walkthrough.png)

### Offline review UI on a real 616-vertex PHerc1447 enclosed gap

![Offline review interface on a real 616-vertex PHerc1447 enclosed gap](docs/review-ui.png)

### PHerc0211 weak-M7 failure analysis and 1-pass SurfNet recovery

![PHerc0211 walkthrough](docs/pherc0211-walkthrough.png)

### PHerc1447 existing enclosed gaps (unverified qualitative proposals, no reference ground truth)

![PHerc1447 natural gaps](docs/pherc1447-natural-gaps.png)

---

## Known Limitations

- **Depends on aligned M7 surface predictions:** Performance tracks M7 ridge quality. On `PHerc0343_w047-048` (`63.36` on sparse-guide reconstruction) and on the 5 local `PHerc0211` patches (`54.68`, vs `79.04` for raw-CT `Recto Local`), weak or sparse M7 limits CPU-only accuracy. Pair with `review.html` depth pins or a raw-CT neural pass (`SurfNet`) when M7 support is weak.
- **Export holds are not sheet-switch detectors:** On the 80-case `PHerc0139` local benchmark, 5 `fill`/`context` proposals triggered conservative holds while 4 `extend` proposals exceeded `10%` error without triggering a hold. Passing automatic checks and low risk scores never certifies winding identity; human review in `review.html` or `VC3D` is required.
- **Geometry metric, not text decoding:** All reported metrics evaluate 3D surface geometry against held-out public registered surfaces (and simulated 1D normal depth checkpoints for `checkpoints.py`). Additional readable Greek text on previously unmapped scroll areas has not yet been demonstrated.

## Verification and Reproducibility

```bash
# Unit tests, linter, and v0.3 locked solver checksums
pip install -e ".[test]"
pytest -q
ruff check src tests
sha256sum -c benchmark/frozen_v03.sha256

# Build wheel cleanly
python -m pip wheel --no-deps .

# Reproduce all 85 local fill/extend/context cases on exact upstream masks
python benchmark/replay.py /path/to/RectoLocalScrollSolvers work/all85 work/upstream85.json --workers 4

# Reproduce all 15 whole-surface sparse-guide reconstructions across 5 scrolls
python benchmark/surfaces.py /path/to/RectoLocalScrollSolvers work/surfaces --stage run --workers 4 --out work/surfaces_v03.json
```

## License and Data Attribution

- Code is licensed under the [MIT License](LICENSE).
- CT volumes and M7 surface predictions are accessed anonymously from the Vesuvius Challenge Open Data bucket (`https://scrollprize.org/data`, CC BY-NC 4.0) and are never redistributed here. See [NOTICE.md](NOTICE.md) for full attribution.
