"""Transfer the outline of actual gaps onto intact regions of three reference meshes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from fixtures import mesh, store

from papyrus_fill.data import ct_url
from papyrus_fill.mesh import Mesh, select

NATURAL = json.loads(Path(__file__).with_name("natural.json").read_text())
W139 = [
    "20260219000001-w048_2026021912",
    "20260302000001-w050_2026030220",
    "20260227000000-w052_2026022705",
    "20260206000002-w054_2026020617",
]
W1447 = ["20260928183143-w058", "20260928183144-w060", "20260928183145-w062"]


def source(data, prefix):
    name = prefix.split("/")[0] + "_" + prefix.rsplit("/", 1)[-1]
    folder = data / "transfer_mesh" / name
    mesh(prefix, folder)
    return folder


def outlines(data):
    for it in NATURAL:
        path = source(data, it["mesh"])
        m = Mesh.read(path)
        t = select(m.valid, hole=it["hole"])
        if int(t.sum()) != it["cells"]:
            raise ValueError("The source gap has changed")
        r, c = np.nonzero(t)
        yield t[r.min() : r.max() + 1, c.min() : c.max() + 1]


def get_surface(scroll, seq, repo, data):
    import torch
    from surfnet.common import tifxyz
    from surfnet.data.sheet import CELL_UM
    from surfnet.infer.correct import _to_model_grid
    from surfnet.infer.surface import normals

    pitch = 8.64 if scroll == "PHerc1447" else 9.362
    if scroll == "PHerc0211":
        path = repo / "benchmark/finetune_pherc0211/sheet.tifxyz"
        prefix = "benchmark/finetune_pherc0211/sheet.tifxyz"
    else:
        label = (W139 if scroll == "PHerc0139" else W1447)[seq]
        suffix = (
            "20250728140407-9.362um-t2"
            if scroll == "PHerc0139"
            else "20250521151220-8.64um"
        )
        prefix = f"{scroll}/segments/{label}/mesh/{label[:14]}-on-{suffix}.tifxyz"
        path = source(data, prefix)
    pos, valid, _ = tifxyz.read(path)
    p, v, _, _ = _to_model_grid(pos, valid, {}, CELL_UM / pitch)
    n = normals(torch.as_tensor(p), torch.as_tensor(v), None).numpy()
    avail = v.copy()
    if scroll == "PHerc0211":
        if pos.shape != p.shape:
            raise ValueError("PHerc0211 sheet changed grid")
        # Do not touch any of the five published evaluation windows.
        for f in (path.parent / "cases").glob("*/case.json"):
            case = json.loads(f.read_text())
            r, c = case["origin"]
            h, w = case["extent"]
            avail[r : r + h, c : c + w] = False
    return p, v, n, avail, prefix, pitch


def place(avail, shape, rng):
    h, w = shape
    # Integral image. Choose uniformly among fully observed, unused placements.
    a = np.pad((~avail).astype("i4"), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    free = a[h:, w:] - a[:-h, w:] - a[h:, :-w] + a[:-h, :-w] == 0
    rr, cc = np.nonzero(free)
    if not len(rr):
        raise RuntimeError("No room for a non-overlapping placement")
    j = rng.integers(len(rr))
    r, c = int(rr[j]), int(cc[j])
    avail[r : r + h, c : c + w] = False
    return r, c


def cases(repo, data):
    shapes = list(outlines(data))
    for scroll, count in [("PHerc0139", 4), ("PHerc0211", 1), ("PHerc1447", 3)]:
        rng = np.random.default_rng(261228 + int(scroll[5:]))
        for seq in range(count):
            p, v, n, avail, prefix, pitch = get_surface(scroll, seq, repo, data)
            for i in range(seq, len(shapes), count):
                repeat = (2 if i < 2 else 3) if scroll == "PHerc0211" else 4
                shape = np.rot90(shapes[i], i % 4)
                t = np.pad(np.repeat(np.repeat(shape, repeat, 0), repeat, 1), 12)
                h, w = t.shape
                r, c = place(avail, (h, w), rng)
                sl = np.s_[r : r + h, c : c + w]
                # The working grid is at 47.46 microns. 13 voxels is used as
                # a secondary tolerance only, not a winding-spacing measurement.
                case = {
                    "name": f"{scroll}_outline_{i + 1:02d}",
                    "source": prefix,
                    "origin": [r, c],
                    "outline": i + 1,
                    "repeat": repeat,
                    "pitch_um": pitch,
                    "spacing_vox": 13.0,
                    "target_cells": int(t.sum()),
                    "scroll": scroll,
                }
                z = dict(P=p[sl].astype("f4"), V=v[sl], N=n[sl].astype("f4"), K=~t, S=t)
                if not z["V"].all():
                    raise AssertionError("Invalid reference window")
                yield case, z, ct_url(scroll)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("data", type=Path)
    a = parser.parse_args()
    sys.path.insert(0, str(a.repo.resolve()))
    for rec in cases(a.repo, a.data):
        store(a.data / "cases", *rec)
