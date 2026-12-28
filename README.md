# Papyrus Fill

Fast, low-RAM (`< 290 MB` peak RSS), CPU-only **enclosed-gap completion**, **open-boundary sheet extension**, and **offline depth review** for registered Vesuvius Challenge (`VC3D`) `tifxyz` meshes.

![Offline review interface on a real 616-vertex PHerc1447 enclosed gap](docs/review-ui.png)

## Why this exists

Scroll unwrappers constantly need to (1) bridge enclosed holes in registered `tifxyz` meshes and (2) extend open sheet edges outward across folds, tears, and blurred scans. Existing tools either require a GPU and a multi-view neural ensemble (`SurfNet` / `RectoLocalScrollSolvers`), take `25–85 s` per patch (`GrowPatch` / `vc_grow_seg_from_seed`, `VC3D` Ceres inpainting), or collapse when extending from a one-sided strip (`SurfNet S5` drops to `33.7` on open extensions).

**Papyrus Fill (`v0.2.0`)** uses one unified ridge-gradient mechanism on CPU alone to solve **enclosed holes (`ring`), multi-sided bridges (`between`, `patches`), and open-boundary extensions (`side` up to `320×320` / `15.2 mm`)** in **~2.6 s median** using **`< 290 MB` peak RSS**. It never modifies the input `tifxyz` folder and writes a self-contained offline review page (`review.html`) where an annotator can inspect flattened CT fibers, normal cross-sections, and an axial XY slice, place exact local depth pins, and re-solve deterministically while keeping all known vertices bit-identical.

### Headline results (`v0.2.0`)

- **Full 80-case `PHerc0139` benchmark (`fill` + `extend` + `context`, [RectoLocalScrollSolvers](https://github.com/nestorvfx/RectoLocalScrollSolvers) `54435f43`, unmodified upstream metric):**
  - **#1 overall on CPU alone: `90.17` score** (`3.52%` half-spacing error, `4/80` cases >10% error, **`2.59 s` median CPU**, **`< 288 MB` peak RSS**).
  - Statistically beats **every published CPU and GPU baseline** (95% paired cluster bootstrap CI over 12 site clusters):
    - vs `GrowPatch` (`G`, `83.57`, `82.9 s`): **`+6.60 pts`** (`[+3.58, +9.67]`, **`66W / 13L`**, **32× faster**, **4.75× fewer** >10% failures).
    - vs best published GPU ensembles `GF4Cmedx1TK` (`87.47`) & `GF4CmedK` (`87.47`): **`+2.70 pts`** (`[+0.11, +5.09]` and `[+0.60, +4.46]`, zero GPU).
    - vs `GF4Cmedx1T` (`85.25`, `25.7 s` GPU): **`+4.92 pts`** (`[+1.76, +8.49]`, `54W / 26L`).
    - vs `Recto Local` (`RF`, `80.02`, `24.5 s` GPU): **`+10.15 pts`**.
    - vs `SurfNet S5` (`54.13`, `68.2 s` GPU): **`+36.04 pts`** (`71W / 9L`, **26× faster**).
  - **By task on `PHerc0139`:**
    - `fill` (`n = 28`): **`92.21`** (`2.35 s` CPU) — ties best published GPU `GF4Cmedx1T` (`92.49`), beats `GrowPatch` (`84.24`, `27W/1L`); pairing with 1 unperturbed pass of base `SurfNet` reaches **`93.40`** (50/50 blend) and **`93.02`** (raw).
    - `extend` (`n = 28`): **`87.58`** (`2.63 s` CPU) — **#1**, beating `GF4CmedK` (`82.70`, `+4.87 pts`), `GrowPatch` (`81.82`, `81.2 s`, `+5.76 pts`, **31× faster**), `RF` (`71.30`), and `SurfNet S5` (`33.73`).
    - `context` (`n = 24`): **`90.82`** (`2.70 s` CPU; **`90.44`** on the 19 exact non-`patches` cases, **0** failures >10%) — **#1**, beating `GF4Cmedx1TK` (`88.22`), `GrowPatch` (`84.82`, `84.6 s`), and `SurfNet S5` (`40.11`).
- **Weak-M7 `PHerc0211` (`n = 5`: 2 `fill`, 2 `extend`, 1 `context`):**
  - CPU-only `Papyrus Fill` scores **`54.68`** (`0.82 s` median), beating `GrowPatch` (`20.44`, **5/5 wins**), all `GrowPatch + SurfNet` variants (`35.6–38.0`), and thin-plate `E` (`53.29`), while trailing raw-CT GPU models (`RF` `79.04`, `S5` `68.15`) where M7 is sparse. On the 2 `fill` cases, initializing 1 unperturbed pass of base `SurfNet` from `Papyrus Fill` eliminates the GrowPatch collapse, reaching **`97.92`** raw / **`93.36`** blend (`0.00%` half-spacing).
- **Real irregular gap outlines across three scrolls (`PHerc0139`, `PHerc0211`, `PHerc1447`, `n = 30`):**
  - **`92.34`** overall (`2.08%` half-spacing, **`0.91 s` median CPU**) vs `87.59` for plate (`22W/8L`) and `69.45` (`18.29%` half-spacing, `24.7 s` median) for `VC3D` Ceres inpainting (`29W/1L`, **27× faster**).
- **Review prioritization & memory efficiency:**
  - Top 10% highest-attention cells concentrate **4.5×** more errors across all 80 `PHerc0139` cases (`14.06%` vs `3.15%`; **10.3×** on `fill`) and **4.1×** more across the 3-scroll irregular outlines (`13.0%` vs `3.2%`).
  - Peak RSS (`VmHWM`) is **`287.6 MB`** on a `250×250` enclosed hole + flattened CT views (cut **2.6×** from `751 MB` in `v0.1.0`) and **`277.9 MB`** on a `320×320` (`102,400`-cell) open-boundary extension (`12.4 s` CPU).

![Full 80-case PHerc0139 benchmark and 3-scroll irregular outlines](docs/benchmark-summary.png)

## Quickstart

Requires Python 3.11+ and CPU only. No GPU, credentials, or local server are needed.

```bash
pip install -e .
```

### Run the 1-command public demo

Downloads a verified 1.9 mm incomplete `PHerc0139` example mesh (`examples/hole_1.9mm/sheet.tifxyz` from `RectoLocalScrollSolvers`), samples public M7 predictions on demand, and writes a proposed repair and offline review page:

```bash
papyrus-fill demo --ct --out demo-run
```

Open `demo-run/review.html` directly in any browser (works completely offline; no network requests are made).

### Fill an enclosed hole or extend an open sheet edge in a `tifxyz` mesh

1. List enclosed gaps and check two-cell rim eligibility:

```bash
papyrus-fill holes path/to/mesh.tifxyz
```

2. Propose an enclosed repair (`--hole`) or open-boundary extension (`--mask`) with optional raw CT review panels (`--ct`):

```bash
# Enclosed hole
papyrus-fill repair path/to/mesh.tifxyz \
  --m7 PHerc1447 --hole 1 --ct PHerc1447 --out run-1

# Open-boundary extension or custom region (single-channel mask on the mesh grid)
papyrus-fill repair path/to/mesh.tifxyz \
  --m7 PHerc0139 --mask extend_mask.png --ct PHerc0139 --out run-ext
```

`--m7` and `--ct` accept either a built-in public scan name (`PHerc0139`, `PHerc0211`, `PHerc1447`) or a local/anonymous-HTTPS level-0 Zarr v2 array path (e.g. `/data/m7.zarr/0`). Add `--replace` only when intentionally redrawing existing vertices.

3. Inspect `run-1/review.html`, click a normal cross-section to drop depth pins where needed, export `pins.json`, and re-solve locally into a new output folder:

```bash
papyrus-fill repair path/to/mesh.tifxyz \
  --m7 PHerc1447 --hole 1 --ct PHerc1447 --pins pins.json --out run-2
```

Every run writes to a fresh output directory (`draft.tifxyz`, `review.html`, `report.json`) and asserts bit-identical preservation of all anchor vertices outside the selected mask. If an automatic hold triggers, exit status is `3` and no mesh is written unless `--export-flagged` is passed explicitly.

### Python API

```python
from papyrus_fill.data import m7_url
from papyrus_fill.mesh import Mesh, select
from papyrus_fill.solver import repair
from papyrus_fill.volume import Volume

mesh = Mesh.read("path/to/mesh.tifxyz")
target = select(mesh.valid, hole=1)  # or any connected open-boundary boolean mask
known = mesh.valid & ~target
result = repair(mesh.points, known, target, Volume(m7_url("PHerc1447"), "~/.cache/papyrus-fill"))
if not result.export_issues():
    mesh.write_copy("out/draft.tifxyz", result.apply(mesh.points), target)
```

## Method

The entire library is ~1,800 lines of flat Python plus a 324-line self-contained offline HTML reviewer (`src/papyrus_fill/`):

1. **Natural bending-energy initialization (`geometry.py`):** Minimizes discrete squared second differences (`u_rr`, `u_cc`, `√2 u_rc`) over stencils inside `known | target` (`natural_plate`), reproducing the exact clamped biharmonic plate on enclosed holes and extrapolating smoothly along the local tangent with zero overshoot on open edges.
2. **Low-RAM streaming M7 ridge linking (`volume.py`, `solver.py`):** Samples 4-point tangent-averaged M7 profiles along normal rays using serpentine block order, a `96 MB` tile LRU cache, and tile-accumulated direct `uint8` output; detects sub-voxel local maxima strip-by-strip in-place (`32` rows at a time, zero `np.roll` copies) and links mutually nearest ridges between adjacent grid rays.
3. **Unified mixed Dirichlet/Neumann Poisson integration (`solver.py`):** `MixedPoisson` enforces `h = 0` on edges touching fixed anchors and natural zero-flux (Neumann) boundaries on open outer edges, integrating confidence-weighted ridge slopes coarse-to-fine.
   - Enclosed holes and bracketed open bridges (`overhang ≤ 24` cells: `ring`, `between`, `patches`) solve in one global pass (`±120` vx).
   - Long open-boundary cantilevers (`overhang > 24` cells: `side` extensions up to `320×320`) advance by receding-horizon marching (solve a `24`-cell lookahead front along `±48` vx, commit the smooth inner `8` cells, re-center the normal frame on the curved sheet, and march outward).
4. **Local pin correction & triage (`geometry.py`, `solver.py`):** Human depth pins apply an exact screened thin-plate displacement (`screen = 14^-4`) without disturbing anchor vertices.

## Benchmarks

Frozen hashes for `v0.1.0` (`fill`-only) and `v0.2.0` (`fill` + `extend` + `context` + RAM cuts) are recorded in [benchmark/frozen.sha256](benchmark/frozen.sha256), [benchmark/frozen_v02.sha256](benchmark/frozen_v02.sha256), and [benchmark/protocol.md](benchmark/protocol.md). All machine-readable per-case results are committed in [docs/results/](docs/results/).

### 1. Full 80-case `PHerc0139` benchmark (`fill` + `extend` + `context`)

| Method | Compute | **ALL 80** | `fill` (28) | `extend` (28) | `context` (24)* | Half-sp err | Fails >10% | Median s | Paired Δ on ALL 80 [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Papyrus Fill v0.2`** | **CPU (<288 MB)** | **90.17** | **92.21** | **87.58** | **90.82** | **3.52%** | **4** | **2.59 s** | — |
| `GF4Cmedx1TK` (pub.) | CPU + GPU | 87.47 | 92.42 | 81.89 | 88.22 | 5.27% | 13 | — | -2.70 [-5.09, -0.11] (50W/30L) |
| `GF4CmedK` (pub.) | CPU + GPU | 87.47 | 92.18 | 82.70 | 87.53 | 5.26% | 9 | — | -2.70 [-4.46, -0.60] (51W/29L) |
| `GF4Cmedx1T` (pub.) | CPU + GPU | 85.25 | 92.49 | 76.25 | 87.30 | 7.23% | 19 | 25.70 s | -4.92 [-8.49, -1.76] (54W/26L) |
| `G` (`GrowPatch`, pub.) | CPU | 83.57 | 84.24 | 81.82 | 84.82 | 6.35% | 19 | 82.90 s | -6.60 [-9.67, -3.58] (66W/13L) |
| `GF4Cmed` (pub.) | CPU + GPU | 81.30 | 90.85 | 72.03 | 80.96 | 10.03% | 30 | 15.85 s | -8.87 [-11.49, -6.32] (58W/22L) |
| `RF` (`Recto Local`, pub.) | GPU | 80.02 | 86.47 | 71.30 | 82.67 | 9.64% | 29 | 24.45 s | -10.15 |
| `RFS` (`Recto+Surf`, pub.) | GPU | 78.33 | 83.52 | 71.00 | 80.83 | 9.94% | 28 | 32.15 s | -11.84 |
| `S5` (`SurfNet`, pub.) | GPU | 54.13 | 86.54 | 33.73 | 40.11 | 40.65% | 59 | 68.20 s | -36.04 [-41.12, -31.09] (71W/9L) |
| `E` (thin-plate, pub.) | CPU | 31.18 | 48.59 | 24.39 | 18.79 | 61.07% | 75 | — | -58.99 [-63.47, -54.56] (80W/0L) |

*\*Note on the 5 `patches` cases inside `context`: the upstream `scores.jsonl` did not record the per-disk RNG state, so our 5 `patches` fixtures use a fixed deterministic seed (`261228 + idx`) on the exact upstream origins and 30% band density. Excluding those 5 cases (`n = 19` bit-exact non-`patches` `context` cases), `Papyrus Fill v0.2` still leads at **`90.44`** (`0` failures >10%) vs `GF4Cmedx1TK` (`89.61`), `GF4CmedK` (`89.19`), and `GrowPatch` (`87.26`).*

### 2. Optional secondary GPU blend on `fill` (`PHerc0139` `n = 28`, `PHerc0211` `n = 2`)

Passing `Papyrus Fill`'s CPU draft to a single unperturbed pass of base `SurfNet` (`benchmark/refine.py`, no per-case picking):

| Method | `PHerc0139` fill (28) | `PHerc0139` half-sp | `PHerc0211` fill (2) | `PHerc0211` half-sp |
|---|---:|---:|---:|---:|
| **Papyrus + 1-pass SurfNet (50/50 blend)** | **93.40** (28W/0L vs `G`) | **2.21%** | **93.36** | **0.00%** |
| **Papyrus → 1-pass SurfNet (raw)** | **93.02** | 2.76% | **97.92** | **0.00%** |
| `GF4Cmedx1T` (published GrowPatch + SurfNet TTA) | 92.49 | 2.67% | 38.19 | 53.42% |
| **Papyrus Fill (CPU only)** | **92.21** (`2.35 s` med) | 2.50% | 82.85 (`0.24 s` med) | 3.67% |
| `G` (published GrowPatch) | 84.24 (`73.0 s` med) | 5.67% | 11.96 (`11.3 s` med) | 87.05% |

On all 5 `PHerc0211` cases (`2 fill + 2 extend + 1 context`), CPU-only `Papyrus Fill` averages **`54.68`** (`0.82 s` median) vs `20.44` for `GrowPatch` (`5/5` wins: `extend` `4.93` vs `0.78`, `32.82` vs `9.67`; `context` `69.93` vs `67.84`; `fill` `76.30` vs `10.34`, `89.40` vs `13.57`), while trailing raw-CT GPU methods (`RF` `79.04`, `S5` `68.15`) on the sparse-M7 scroll.

### 3. Real irregular gap outlines across three scrolls (`n = 30`)

Ten actual enclosed gap outlines from PHerc1447 meshes ([benchmark/natural.json](benchmark/natural.json)) transferred onto intact regions of `PHerc0139`, `PHerc0211` (disjoint from the 5 published windows), and `PHerc1447` (`benchmark/irregular.py`):

| Scroll (`n = 10` each) | Papyrus Fill (CPU) | Plate init (CPU) | `VC3D` Ceres (CPU) | Papyrus half-sp | Papyrus median s | `VC3D` median s | Top-10% vs rest bad |
|---|---:|---:|---:|---:|---:|---:|---|
| `PHerc0139` | **95.88** | 89.33 | 72.38 | 0.93% | 1.08 s | 40.61 s | 4.1% vs 0.3% |
| `PHerc0211` | **93.28** | 88.31 | 74.11 | 0.90% | 0.71 s | 17.14 s | 4.3% vs 0.6% |
| `PHerc1447` | **87.88** | 85.13 | 61.87 | 4.42% | 0.82 s | 32.85 s | 25.5% vs 7.0% |
| **All 30 cases** | **92.34** | **87.59** | **69.45** | **2.08%** | **0.91 s** | **24.68 s** | **13.0% vs 3.2%** |

On the primary `PHerc0139` ≤80×80 holes (`n = 12`), `Papyrus Fill` also beat `VC3D` Ceres `94.55` (`1.3 s`) vs `53.80` (`116.9 s`).

### 4. Development ablation: PufferLib RL pilot vs CPU ridge solver (`n = 18`)

On 18 separate development holes (`PHerc0139` windings `w031` and `w037`, excluded from `w056–w059`), a native PufferLib RL CT-only tracer beat plate interpolation on all 18 cases (**`65.50`** vs `39.86`), but the deterministic CPU ridge-gradient solver reached **`87.06`** (`3.92%` half-spacing; 20/80 RL blend `84.32`) and beat RL on every case, so the deterministic solver became the shipped engine.

## Visual Walkthroughs

### PHerc0139 open-boundary extensions (`320×320` 15.2 mm, 5-cell context strip, and lowest-scoring extend)

![PHerc0139 open-boundary walkthrough](docs/extend-walkthrough.png)

### PHerc0139 enclosed holes (median, largest `250×250`, and lowest-scoring case)

![PHerc0139 walkthrough](docs/pherc0139-walkthrough.png)

### PHerc0211 weak-M7 failure analysis and 1-pass SurfNet recovery

![PHerc0211 walkthrough](docs/pherc0211-walkthrough.png)

### PHerc1447 existing enclosed gaps (unverified qualitative proposals, no reference ground truth)

![PHerc1447 natural gaps](docs/pherc1447-natural-gaps.png)

## Known Limitations

- **Depends on aligned M7 surface predictions:** On sparse-M7 scrolls such as `PHerc0211`, CPU-only `Papyrus Fill` degrades on open extensions (`4.9` / `32.8`) and trails plain plate on the 2.3 mm hole (`76.3` vs `87.1`), though still beating `GrowPatch` on 5/5 cases. Pair with `review.html` depth pins or a raw-CT neural pass (`SurfNet`) when M7 support is weak.
- **Depth search range (`±120` vx for fills/bridges, `±48` vx per marching step):** Deep folds exceeding 117 vx from an enclosed plate trigger an automatic export hold.
- **Triage is not certification:** Passing automatic checks and low attention scores cannot certify winding identity on fused or damaged papyrus. Human review in `review.html` or `VC3D` is required before accepting any fill or extension.

## Verification and Reproducibility

```bash
# Unit tests, linter, and v0.2 frozen-file checksums
pip install -e ".[test]"
pytest -q
ruff check src tests
sha256sum -c benchmark/frozen_v02.sha256

# Build wheel cleanly
python -m pip wheel --no-deps .

# Reproduce all 85 fill/extend/context fixtures (requires RectoLocalScrollSolvers at 54435f43)
python benchmark/fixtures.py /path/to/RectoLocalScrollSolvers work/all85 --kinds fill extend context
```

## License and Data Attribution

- Code is licensed under the [MIT License](LICENSE).
- CT volumes and M7 surface predictions are accessed anonymously from the Vesuvius Challenge Open Data bucket (`https://scrollprize.org/data`, CC BY-NC 4.0) and are never redistributed here. See [NOTICE.md](NOTICE.md) for full attribution.
