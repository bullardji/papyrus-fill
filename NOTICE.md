# Third-Party Data and Attribution Notice

`papyrus-fill` itself is licensed under the MIT License (see `LICENSE`).
The package does not redistribute CT scans, surface-prediction volumes, or
third-party model weights.

## Vesuvius Challenge and EduceLab-Scrolls Data

Public CT volumes, registered `tifxyz` meshes, and precomputed M7 surface
prediction arrays referenced by `papyrus-fill` are hosted by the Vesuvius
Challenge Open Data repository (`https://scrollprize.org/data`):

- **CT scans of Herculaneum Papyri** (`PHerc0139`, `PHerc0211`, `PHerc1447`, and
  `Scroll 1` in the exploratory pilot): Vesuvius Challenge / EduceLab-Scrolls,
  licensed under CC BY-NC 4.0. Anyone using covered Vesuvius Challenge data
  must review and accept the official data terms and registration agreement at
  `https://scrollprize.org/data`.
- **M7 surface prediction arrays** (`*-surface-20260413222639-surface-m7-L0-th0.2.zarr/0`):
  produced by the Vesuvius Challenge M7 surface-segmentation team and hosted on
  the public Vesuvius Challenge bucket.

## Upstream Benchmarks, Metrics, and Baselines

- **RectoLocalScrollSolvers / SurfNet**
  (`https://github.com/nestorvfx/RectoLocalScrollSolvers`, pinned commit
  `54435f432b755469c4214105037507f667dd18f9`, MIT License):
  - Supplies the 30 enclosed-hole benchmark definitions (`PHerc0139` and
    `PHerc0211`), the published comparison scores (`thin_plate`, `GrowPatch`,
    `recto_local`, `SurfNet`, and `GrowPatch + SurfNet` variants), and the
    unmodified point-to-triangle normal-error metric used by `benchmark/score.py`.
  - Supplies the public example mesh (`examples/hole_1.9mm/sheet.tifxyz`)
    downloaded on demand by `papyrus-fill demo`.
  - Supplies the `surfnet_base.pt` checkpoint used only in the optional
    secondary GPU comparison (`benchmark/refine.py`).
- **Volume Cartographer (`VC3D`)**
  (`https://github.com/ScrollPrize/villa`, pinned commit
  `c82f1a99488f2143cff24b4feeeb8143bcfa3f22`):
  - Defines the `tifxyz` mesh format written by `papyrus-fill`.
  - Supplies `InpaintSurface.cpp` and `InpaintSurface.hpp`, downloaded and
    compiled unmodified by `benchmark/build_inpaint.sh` for the optional Ceres
    geometry-inpainting baseline.
- **PufferLib** (`https://github.com/PufferAI/PufferLib`):
  - Used in the exploratory reinforcement-learning tracing pilot reported in
    the development-set comparison.
