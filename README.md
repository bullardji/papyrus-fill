# Papyrus Fill

CPU-only surface completion and offline depth review for enclosed gaps in registered Vesuvius Challenge (`VC3D`) `tifxyz` meshes.

![Offline review interface on a real 616-vertex PHerc1447 enclosed gap](docs/review-ui.png)

## Why this exists

Scroll annotators frequently encounter enclosed holes in registered `tifxyz` meshes where tracing stopped across folds, voids, or blurred regions. Existing options either require a GPU and a multi-view neural ensemble (`SurfNet` / `RectoLocalScrollSolvers`), take tens to hundreds of seconds on CPU (`GrowPatch`, `VC3D` Ceres inpainting), or export an uninspected mesh without telling the annotator where the fill is uncertain.

**Papyrus Fill** solves an enclosed gap directly on CPU in a few seconds using the public M7 surface prediction volume, never modifies the input `tifxyz` folder, and writes a self-contained offline review page (`review.html`) where an annotator can inspect flattened CT fibers, normal cross-sections, and an axial XY slice, place exact depth pins, and re-solve locally while keeping all known vertices bit-identical.

### Summary of results

- **Locked PHerc0139 benchmark (`n = 28`, [RectoLocalScrollSolvers](https://github.com/nestorvfx/RectoLocalScrollSolvers) fill cases):**
  - **CPU-only `Papyrus Fill`:** **92.21** normal-error score, **2.50%** half-spacing error (lowest of any published method), **0** cases >10% error, **4.0 s** median runtime (cached M7 chunks). Beats published `GrowPatch` (**84.24**, 73.0 s, **+7.97 pts**, 27 wins / 1 loss), `SurfNet S5` (**86.54**, 85.1 s GPU), and `Recto Local` (**86.47**, 23.4 s GPU), and matches the strongest published GPU ensemble `GrowPatch + SurfNet TTA` (**92.49**, 28.2 s GPU, -0.28 pts, 95% CI [-2.82, +2.05]).
  - **Secondary GPU test (`Papyrus Fill` + 1 unperturbed pass of base `SurfNet`, no per-case picking):** **93.40** for the 50/50 blend (**2.21%** half-spacing, **28/0** over `GrowPatch`, beating every published method) and **93.02** for the raw 1-pass correction.
- **PHerc0211 weak-M7 test (`n = 2`):**
  - CPU-only `Papyrus Fill` scores **82.85**, behind plain plate interpolation (**91.34**) when M7 ridges are sparse, though far ahead of `GrowPatch` (**11.96**) and `GrowPatch + SurfNet TTA` (**38.19**).
  - Initializing 1 unperturbed pass of base `SurfNet` from `Papyrus Fill` eliminates that collapse: **97.92** (`0.00%` half-spacing) for raw 1-pass correction and **93.36** (`0.00%` half-spacing) for the 50/50 blend.
- **Real irregular gap outlines transferred across three scrolls (`PHerc0139`, `PHerc0211`, `PHerc1447`, `n = 30`):**
  - **92.34** overall (`2.08%` half-spacing, **0.91 s** median CPU) vs **87.59** for plate interpolation (`22/8` wins) and **69.45** for `VC3D` Ceres geometry inpainting (`29/1` wins, **27× faster**, `8.8×` lower half-spacing rate).
- **Review prioritization and safety holds:**
  - The top 10% highest-attention cells concentrate **10.3×** more errors than the remaining 90% on PHerc0139 (`15.93%` vs `1.55%`) and **4.1×** more across the 3-scroll irregular outlines (`13.0%` vs `3.2%`).
  - Automatic holds block mesh export (while still writing `review.html`) when rim ridge support is <15%, >70% of cells have weak support, local normals fold, or depth hits the ±117 voxel search cap.

![Benchmark summary across PHerc0139 and 3-scroll real gap outlines](docs/benchmark-summary.png)

## Quickstart

Requires Python 3.11+ and CPU only. No GPU, credentials, or external viewer server are needed.

```bash
pip install -e .
```

### Run the 1-command public demo

Downloads a verified 1.9 mm incomplete `PHerc0139` example mesh (`examples/hole_1.9mm/sheet.tifxyz` from `RectoLocalScrollSolvers`), samples public M7 predictions on demand, and writes a proposed repair and offline review page:

```bash
papyrus-fill demo --ct --out demo-run
```

Open `demo-run/review.html` directly in any browser (works completely offline; no network requests are made).

### Repair an enclosed gap in a local `tifxyz` mesh

1. List enclosed gaps and verify two-cell rim eligibility:

```bash
papyrus-fill holes path/to/mesh.tifxyz
```

2. Propose a repair and generate an offline review bundle (optionally adding `--ct` for flattened CT fibers, raw CT normal sections, and an axial XY slice):

```bash
papyrus-fill repair path/to/mesh.tifxyz \
  --m7 PHerc1447 \
  --hole 1 \
  --ct PHerc1447 \
  --out run-1
```

`--m7` and `--ct` accept either a built-in public scan name (`PHerc0139`, `PHerc0211`, `PHerc1447`) or a local/anonymous-HTTPS level-0 Zarr v2 array path (for example `/data/m7.zarr/0`). Custom regions can be selected with `--mask mask.png` (add `--replace` only when intentionally redrawing existing vertices).

3. Inspect `run-1/review.html`. Click any location on the priority map or flattened CT view, verify both normal cross-sections, click a section to drop depth pins where needed, export `pins.json`, and re-solve locally into a new output folder:

```bash
papyrus-fill repair path/to/mesh.tifxyz \
  --m7 PHerc1447 \
  --hole 1 \
  --ct PHerc1447 \
  --pins pins.json \
  --out run-2
```

Every run writes to a fresh output directory (`draft.tifxyz`, `review.html`, `report.json`) and asserts bit-identical preservation of all anchor vertices outside the selected mask. If an automatic hold triggers, exit status is `3` and no mesh is written unless `--export-flagged` is passed explicitly.

### Python API

```python
from papyrus_fill.data import m7_url
from papyrus_fill.mesh import Mesh, select
from papyrus_fill.solver import repair
from papyrus_fill.volume import Volume

mesh = Mesh.read("path/to/mesh.tifxyz")
target = select(mesh.valid, hole=1)
known = mesh.valid & ~target
result = repair(mesh.points, known, target, Volume(m7_url("PHerc1447"), "~/.cache/papyrus-fill"))
if not result.export_issues():
    mesh.write_copy("out/draft.tifxyz", result.apply(mesh.points), target)
```

## Method

The entire package is 1,450 lines of Python plus a 324-line self-contained HTML reviewer (`src/papyrus_fill/`):

1. **Clamped biharmonic plate (`geometry.py`):** Solves the exact 13-point biharmonic stencil over unknown cells with the two-cell rim held fixed, ignoring any coordinates under the target mask. Coarse meshes (>5 voxels/cell) are subdivided by integer factors so every original mesh vertex sits on an exact sub-lattice node.
2. **Normal-ray ridge linking (`solver.py`):** Samples 4-point tangent-averaged M7 profiles along `±120` voxels of each plate normal, detects sub-voxel Gaussian-smoothed local maxima, and matches mutually nearest ridges between adjacent grid rays (within 11 voxels).
3. **Coarse-to-fine gradient integration (`solver.py`):** Factors the 4-neighbor Dirichlet graph Laplacian once (`splu`) and iteratively integrates confidence-weighted ridge slopes across decreasing capture bands (`40 → 5` voxels), adding a weak local ridge anchor on the final pass.
4. **Local pin correction & triage (`geometry.py`, `solver.py`):** Optional human depth pins are applied via a screened thin-plate displacement (`screen = 14^-4`) that enforces exact pinned depths while keeping changes local. Attention priority combines weak ridge support, coarse-to-fine drift, and distance from the rim.

## Benchmarks

Evaluation rules, metrics, and frozen source hashes are recorded in [benchmark/protocol.md](benchmark/protocol.md) and [benchmark/frozen.sha256](benchmark/frozen.sha256). Scoring uses the unmodified upstream point-to-triangle normal-error metric from `RectoLocalScrollSolvers` (`54435f43`). Full per-case outputs are included in [docs/results/results.json](docs/results/results.json), [docs/results/cases.csv](docs/results/cases.csv), and [docs/results/outlines_results.json](docs/results/outlines_results.json).

### 1. Locked PHerc0139 fill benchmark (`n = 28`, 12 site clusters)

| Method | Compute | Score (0–100) | Half-spacing err | Cases >10% err | Median s | Paired Δ vs Papyrus [95% cluster CI] |
|---|---|---:|---:|---:|---:|---|
| **Papyrus + 1-pass SurfNet (50/50 blend)** | CPU + GPU | **93.40** | **2.21%** | **0** | 42.7* | +1.19 [+0.23, +2.27] (19W / 9L) |
| Papyrus → 1-pass SurfNet (raw) | CPU + GPU | 93.02 | 2.76% | 0 | 42.7* | +0.81 |
| `GF4Cmedx1T` (published GrowPatch + SurfNet TTA) | CPU + GPU | 92.49 | 2.67% | 0 | 28.2 | +0.28 [-2.05, +2.82] (15W / 13L) |
| **Papyrus Fill (CPU only)** | **CPU** | **92.21** | **2.50%** | **0** | **4.0** | — (export score with 2 holds = 0: 86.28) |
| `GF4Cmed` (published GrowPatch + SurfNet) | CPU + GPU | 90.85 | 3.88% | 2 | 22.2 | -1.36 [-4.12, +1.62] (14W / 14L) |
| `S5` (published SurfNet alone) | GPU | 86.54 | 8.94% | 11 | 85.1 | -5.67 [-8.90, -1.21] (9W / 19L) |
| `RF` (published Recto Local Solver) | GPU | 86.47 | 4.28% | 4 | 23.4 | -5.74 [-9.16, -2.41] (3W / 25L) |
| `G` (published GrowPatch) | CPU | 84.24 | 5.67% | 6 | 73.0 | -7.97 [-12.83, -4.00] (1W / 27L) |
| `RFS` (published Recto + SurfNet) | GPU | 83.52 | 4.98% | 4 | 32.8 | -8.69 [-12.40, -4.89] (3W / 25L) |
| Plate initializer (ours) | CPU | 49.23 | 40.31% | 23 | 0.16 | -42.98 [-49.92, -34.32] (0W / 28L) |
| `E` (published thin-plate) | CPU | 48.59 | 41.04% | 23 | — | -43.62 [-50.44, -34.96] (0W / 28L) |

*\*Secondary `refine.py` wall-clock time includes on-demand remote CT chunk downloads (min `2.1 s`, p25 `14.4 s`, median `42.7 s`, max `338.1 s`). `Papyrus Fill` CPU timings use cached M7 chunks per `protocol.md`.*

**By hole size on PHerc0139 (normal-error score):**

| Hole size (cells) | n | Plate | `VC3D` Ceres† | `G` GrowPatch | `S5` SurfNet | `GF4Cmedx1T` | **Papyrus (CPU)** | **Blend (50/50)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 40×40 (1,600) | 3 | 83.69 | 70.57 (11.7 s) | 79.61 | 95.74 | 96.22 | 94.11 (0.5 s) | 95.43 |
| 80×80 (6,400) | 9 | 67.04 | 48.21 (132.0 s) | 83.17 | 96.09 | 95.83 | 94.70 (1.5 s) | 95.99 |
| 160×160 (25,600) | 9 | 35.54 | — | 84.72 | 85.20 | 90.84 | 90.20 (4.6 s) | **91.54** |
| 250×250 (62,500) | 7 | 29.15 | — | 86.98 | 72.04 | 88.70 | **90.77** (11.0 s) | **91.61** |

*†`VC3D` Ceres inpainting (`InpaintSurface.cpp` at upstream defaults) was timed on all 12 PHerc0139 cases ≤80×80 (`53.80` score vs `94.55` for Papyrus Fill; `116.9 s` vs `1.3 s` median) and both PHerc0211 cases (`69.93` vs `82.85`, `16.6 s` vs `0.5 s`). Larger 160×160 and 250×250 Ceres solves were omitted after 80×80 exceeded 2 minutes per hole.*

Two of the seven 250×250 PHerc0139 drafts (`0139_w058__02_fill_ring_k64_s250__L1`: score 84.57, max offset 145.2 vx; `0139_w059__02_fill_ring_k64_s250__L2`: score 81.43, max offset 135.4 vx) hit the ±117 voxel depth-limit safeguard and were held for review.

### 2. PHerc0211 weak-M7 benchmark (`n = 2`)

| Method | Score (0–100) | Half-spacing err | `4_hole_2.3mm` | `5_hole_1.8mm` | Median s |
|---|---:|---:|---:|---:|---:|
| `RF` (published Recto Local) | 98.73 | 0.09% | 97.83 | 99.63 | 4.3 |
| **Papyrus → 1-pass SurfNet (raw)** | **97.92** | **0.00%** | **98.04** | **97.81** | 5.6 |
| `S5` (published SurfNet) | 97.76 | 0.04% | 97.76 | 97.76 | 19.3 |
| **Papyrus + 1-pass SurfNet (50/50 blend)** | **93.36** | **0.00%** | **91.58** | **95.13** | 5.6 |
| Plate initializer (ours) | 91.34 | 0.69% | 87.13 | 95.55 | 0.01 |
| **Papyrus Fill (CPU only)** | **82.85** | **3.67%** | **76.30** | **89.40** | **0.52** |
| `VC3D` Ceres inpaint (CPU) | 69.93 | 16.46% | 48.98 | 90.88 | 16.6 |
| `GF4Cmedx1T` (published GrowPatch + SurfNet) | 38.19 | 53.42% | 36.58 | 39.80 | — |
| `G` (published GrowPatch) | 11.96 | 87.05% | 10.34 | 13.57 | 11.3 |

### 3. Real irregular gap outlines across three scrolls (`n = 30`)

Ten actual enclosed gap outlines from PHerc1447 meshes ([benchmark/natural.json](benchmark/natural.json)) were transferred onto intact regions of `PHerc0139`, `PHerc0211` (strictly disjoint from the 5 published evaluation windows), and `PHerc1447` (`benchmark/irregular.py`):

| Scroll (`n = 10` each) | Papyrus Fill (CPU) | Plate init (CPU) | `VC3D` Ceres (CPU) | Papyrus half-spacing | Papyrus median s | `VC3D` median s | Top-10% vs rest bad rate |
|---|---:|---:|---:|---:|---:|---:|---|
| `PHerc0139` | **95.88** | 89.33 | 72.38 | 0.93% | 1.08 s | 40.61 s | 4.1% vs 0.3% |
| `PHerc0211` | **93.28** | 88.31 | 74.11 | 0.90% | 0.71 s | 17.14 s | 4.3% vs 0.6% |
| `PHerc1447` | **87.88** | 85.13 | 61.87 | 4.42% | 0.82 s | 32.85 s | 25.5% vs 7.0% |
| **All 30 cases** | **92.34** | **87.59** | **69.45** | **2.08%** | **0.91 s** | **24.68 s** | **13.0% vs 3.2%** |

`Papyrus Fill` beat `VC3D` Ceres on **29 of 30** cases and plate interpolation on **22 of 30** cases, triggering 1 export hold (`PHerc1447_outline_04`, weak support >70%).

### 4. Development ablation: PufferLib RL pilot vs CPU ridge solver (`n = 18`)

Prior to freezing `papyrus-fill`, we trained a native PufferLib RL ridge-following policy on held-out Scroll 1 and multi-scroll CT patches and evaluated it on 18 separate development holes (`PHerc0139` windings `w031` and `w037`, sizes 80/160/250, excluded from the locked comparison set):

| Development method (`n = 18`) | Mean score (0–100) | Half-spacing err |
|---|---:|---:|
| Plate initializer | 39.86 | 49.74% |
| PufferLib RL policy (CT-only) | 65.50 | 25.60% |
| 0.20 PufferLib + 0.80 CPU ridge solver | 84.32 | 6.71% |
| **CPU ridge-gradient solver (`papyrus-fill`)** | **87.06** | **3.92%** |

PufferLib beat plate interpolation on all 18 development cases, confirming that learned local tracing works, but the deterministic ridge-gradient CPU solver beat PufferLib on all 18 cases (and blending RL hurt accuracy), so the CPU ridge solver became the shipped method.

## Visual Walkthroughs

### PHerc0139 held-out cases (median, largest 250×250, and lowest-scoring case)

![PHerc0139 walkthrough](docs/pherc0139-walkthrough.png)

### PHerc0211 held-out cases (weak-M7 failure and 1-pass SurfNet recovery)

![PHerc0211 walkthrough](docs/pherc0211-walkthrough.png)

### PHerc1447 existing enclosed gaps (unverified qualitative proposals)

The two largest real enclosed gaps in our PHerc1447 survey (`1,052` and `616` missing vertices) have no reference ground truth and are shown strictly as qualitative inspection examples:

![PHerc1447 natural gaps](docs/pherc1447-natural-gaps.png)

## Known Limitations

- **M7 surface predictions are required:** When precomputed M7 ridges are sparse or noisy (as in `pherc0211__4_hole_2.3mm`), CPU-only output can drift toward an adjacent sheet. Always inspect the normal cross-sections and flattened CT fibers in `review.html` and pin or run a raw-CT neural corrector (`SurfNet`) when M7 support is weak.
- **Depth search range (`±120` voxels):** Very deep folds that depart more than 117 voxels from the initial biharmonic plate trigger an automatic export hold rather than silently clipping.
- **Enclosed gaps with a two-cell anchor rim only:** `papyrus-fill` repairs interior holes bounded by valid mesh vertices; it does not extrapolate open sheet edges.
- **Triage is not certification:** Passing automatic checks and low attention scores cannot certify winding identity on fused or damaged papyrus. Human review in `review.html` or `VC3D` is required before accepting any fill.

## Verification and Reproducibility

```bash
# Unit tests, linter, and frozen-file integrity check
pip install -e ".[test]"
pytest -q
ruff check src tests
sha256sum -c benchmark/frozen.sha256

# Build wheel / sdist cleanly
pip install build && python -m build

# Reproduce locked 30-case benchmark (requires RectoLocalScrollSolvers checkout at 54435f43)
python benchmark/fixtures.py /path/to/RectoLocalScrollSolvers work/papyrus
python benchmark/predict.py work/papyrus --prefetch
python benchmark/predict.py work/papyrus
python benchmark/score.py /path/to/RectoLocalScrollSolvers work/papyrus papyrus plate
python benchmark/report.py /path/to/RectoLocalScrollSolvers work/papyrus work/out --methods papyrus plate

# Optional secondary 1-pass base SurfNet experiment (requires GPU and pinned surfnet_base.pt)
python benchmark/refine.py /path/to/RectoLocalScrollSolvers work/papyrus surfnet_base.pt --resume
python benchmark/score.py /path/to/RectoLocalScrollSolvers work/papyrus corrected blend

# Optional VC3D Ceres inpainting baseline
bash benchmark/build_inpaint.sh work/vc
python benchmark/geometry_baseline.py work/papyrus work/vc/inpaint

# Reproduce 3-scroll irregular-outline benchmark
python benchmark/irregular.py /path/to/RectoLocalScrollSolvers work/outlines
python benchmark/predict.py work/outlines --prefetch
python benchmark/predict.py work/outlines
python benchmark/score.py /path/to/RectoLocalScrollSolvers work/outlines papyrus plate
```

## License and Data Attribution

- Code in this repository is licensed under the [MIT License](LICENSE).
- CT volumes and M7 surface predictions are accessed anonymously from the Vesuvius Challenge Open Data bucket (`https://scrollprize.org/data`, CC BY-NC 4.0) and are never redistributed here. See [NOTICE.md](NOTICE.md) for full dataset, model, and upstream benchmark attribution.
