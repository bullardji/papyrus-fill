"""Create masked RectoLocalScrollSolvers fixtures for inference and separate scoring.

The original benchmark draws both layouts and unselected cases from the same
random stream. Replay *all* draws, even with --only, before selecting a subset.
Reference coordinates and normals are retained only in the fixture, never in
the solver input. See the upstream license and commit in NOTICE.md.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests
import yaml

BENCHMARK_REV = "54435f432b755469c4214105037507f667dd18f9"
BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
V139 = BUCKET + "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0"
V211 = BUCKET + "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0"


def mesh(prefix, directory):
    directory.mkdir(parents=True, exist_ok=True)

    def download(name):
        p = directory / name
        if not p.exists():
            r = requests.get(BUCKET + prefix + "/" + name, timeout=60)
            r.raise_for_status()
            with NamedTemporaryFile(dir=directory, delete=False) as f:
                f.write(r.content)
            Path(f.name).replace(p)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, ("x.tif", "y.tif", "z.tif", "meta.json")))


def layouts(cfg, sf, valid, rng):
    """Reproduce benchmark/bench.py case order at 54435f43, including unused draws."""
    from surfnet.eval.cases import draft_offsets, extent, layout, place_blocks, place_windows

    count = cfg["locations"][sf["set"]]
    big = max(map(extent, cfg["cases"]))
    centers = sf.get("centres") or [
        (r + big // 2, c + big // 2) for r, c in place_blocks(valid, big, count, rng)
    ]
    for ci, spec in enumerate(cfg["cases"]):
        n = extent(spec)
        for li, origin in enumerate(place_windows(valid, n, count, centers, rng)):
            k, s = layout(n, spec, rng)
            r, c = origin
            sl = np.s_[r : r + n, c : c + n]
            k &= valid[sl]
            s &= valid[sl]
            if spec["kind"] == "correct":
                # Spacing scales a discarded offset, never the number of draws.
                draft_offsets(k, s, spec, 13.0, rng)
                continue
            label = (
                f"{sf['name']}__{ci:02d}_{spec['kind']}_{spec['layout']}"
                f"_k{spec['known']}_s{spec['size']}__L{li}"
            )
            yield label, list(origin), sl, k, s


def reference(repo, data, *, only=None, kinds=("fill",), legacy_patches=False):
    sys.path.insert(0, str(repo.resolve()))
    import torch
    from surfnet.common import tifxyz
    from surfnet.data.sheet import CELL_UM
    from surfnet.eval.cases import layout
    from surfnet.infer.correct import _to_model_grid
    from surfnet.infer.surface import normals

    docs = repo / "docs/results"
    records = [
        json.loads(line)["case"] for line in (docs / "scores.jsonl").read_text().splitlines()
    ]
    selected = {
        c["name"]: c for c in records if c["kind"] in kinds and (not only or only in c["name"])
    }
    groups = {
        name: group
        for group, name in (
            line.split()
            for line in (docs / "subset80.txt").read_text().splitlines()
            if line and not line.startswith("#")
        )
    }
    if set(groups) != {c["name"] for c in records} or len(groups) != 80:
        raise ValueError("Expected the upstream 80-case subset at " + BENCHMARK_REV)
    found = set()
    for group, file in (("main", "cases.yaml"), ("ctx", "cases_ctx64.yaml")):
        if not any(groups[key] == group for key in selected):
            continue
        cfg = yaml.safe_load((repo / "benchmark" / file).read_text())
        rng = np.random.default_rng(cfg["seed"])
        for sf in cfg["surfaces"]:
            cache = data / "mesh" / sf["name"]
            mesh(sf["mesh"], cache)
            pos, valid, _ = tifxyz.read(cache)
            p, v, _, _ = _to_model_grid(pos, valid, {}, CELL_UM / sf["pitch_um"])
            n = None
            for name, origin, sl, k, s in layouts(cfg, sf, v, rng):
                if name not in selected or groups[name] != group:
                    continue
                c = selected[name]
                if (
                    origin != c["origin"]
                    or int(s.sum()) != c["target_cells"]
                    or int(k.sum()) != c["known_cells"]
                    or name in found
                ):
                    raise ValueError("Fixture no longer matches " + name)
                found.add(name)
                if legacy_patches and c["case"]["layout"] == "patches":
                    # Recreate the original v0.2 all85 release in its recorded order.
                    names = [a["name"] for a in records if a["surface"] == sf["name"]]
                    seed = 261228 + names.index(name)
                    k, _ = layout(c["extent"], c["case"], np.random.default_rng(seed))
                    k &= v[sl]
                    c = {**c, "known_cells": int(k.sum()), "legacy_seed": seed}
                if n is None:
                    n = normals(torch.as_tensor(p), torch.as_tensor(v), None).numpy()
                yield (
                    c,
                    dict(P=p[sl].astype("f4"), V=v[sl], N=n[sl].astype("f4"), K=k, S=s),
                    V139,
                )
    if found != set(selected):
        raise ValueError(f"Missing upstream fixtures: {sorted(set(selected) - found)}")
    for d in sorted((repo / "benchmark/finetune_pherc0211/cases").iterdir()):
        c = json.loads((d / "case.json").read_text())
        if c["kind"] not in kinds or (only and only not in c["name"]):
            continue
        with np.load(d / "arrays.npz") as a:
            yield c, {k: a[k] for k in ("P", "V", "N", "K", "S")}, V211


def store(d, c, z, url):
    d.mkdir(parents=True, exist_ok=True)
    name = c["name"]
    np.savez_compressed(d / (name + ".npz"), **z)
    (d / (name + ".json")).write_text(json.dumps({**c, "url": url}, indent=2) + "\n")
    print(name, int(z["S"].sum()), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--only")
    parser.add_argument(
        "--kinds", nargs="+", choices=["fill", "extend", "context"], default=["fill"]
    )
    parser.add_argument(
        "--legacy-patches", action="store_true", help="Reproduce the five alternate v0.2 masks"
    )
    args = parser.parse_args()
    for record in reference(
        args.repo,
        args.data,
        only=args.only,
        kinds=tuple(args.kinds),
        legacy_patches=args.legacy_patches,
    ):
        store(args.data / "cases", *record)
