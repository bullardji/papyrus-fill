"""Read and write standalone VC3D tifxyz meshes. Never modify an input folder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage as ndi


def validity(points):
    return np.isfinite(points).all(-1) & (points[..., 0] != -1)


def binary_mask(path, shape):
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        m = tifffile.imread(path)
    else:
        with Image.open(path) as im:
            m = np.array(im)
    if m.shape != shape or not np.isfinite(m).all():
        raise ValueError(
            f"Expected a finite single-channel mask of shape {shape}, got {m.shape}"
        )
    return m != 0


@dataclass
class Mesh:
    points: np.ndarray
    scale: list[float]
    valid: np.ndarray

    @classmethod
    def read(cls, directory):
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        scale = np.array(meta.get("scale", []), dtype=float)
        if scale.shape != (2,) or not np.isfinite(scale).all() or scale.min() <= 0:
            raise ValueError("Expected two positive scale values in meta.json")
        raw = [tifffile.imread(d / f"{a}.tif") for a in "xyz"]
        if any(a.ndim != 2 or a.dtype != np.float32 for a in raw):
            raise ValueError("Each axis must be a single-channel float32 TIFF")
        p = np.stack(raw, -1)
        valid = validity(p)
        if (p[valid] < 0).any() or np.any(
            (p[..., 0] == -1) & ~(p == -1).all(-1) & np.isfinite(p).all(-1)
        ):
            raise ValueError(
                "Expected nonnegative volume coordinates or -1 in all three channels"
            )
        if (d / "mask.tif").exists():
            supplied = binary_mask(d / "mask.tif", valid.shape)
            if np.any(supplied != valid):
                raise ValueError(
                    "mask.tif disagrees with the XYZ validity. Resolve it in VC3D before repair"
                )
        return cls(p, scale.tolist(), valid)

    def write_copy(self, directory, points, target):
        """Keep exact input coordinates outside the mask, including outer padding."""
        if points.dtype != np.float32 or points.shape != self.points.shape:
            raise ValueError("Expected input-sized float32 XYZ output")
        if not np.array_equal(points[~target], self.points[~target], equal_nan=True):
            raise ValueError("Refusing to write changes outside the selected region")
        if not np.isfinite(points[target]).all() or (points[target] < 0).any():
            raise ValueError("Proposed geometry includes invalid volume positions")
        valid = self.valid | target
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=False)
        for i, a in enumerate("xyz"):
            tifffile.imwrite(d / f"{a}.tif", points[..., i], metadata=None)
        tifffile.imwrite(d / "mask.tif", valid.astype("u1") * 255, metadata=None)
        xyz = points[valid]
        meta = {
            "type": "seg",
            "format": "tifxyz",
            "uuid": str(uuid4()),
            "scale": self.scale,
            "bbox": [xyz.min(0).tolist(), xyz.max(0).tolist()],
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    def pad(self, *, up=0, down=0, left=0, right=0):
        """Expand the UV grid outward and return (padded_mesh, target_mask)."""
        pads = (up, down, left, right)
        if any(not isinstance(n, int) or n < 0 for n in pads) or sum(pads) == 0:
            raise ValueError(
                "Specify at least one positive extension (--up/--down/--left/--right)"
            )
        h, w = self.valid.shape
        nh, nw = h + up + down, w + left + right
        pts = np.full((nh, nw, 3), -1.0, dtype=np.float32)
        val = np.zeros((nh, nw), dtype=bool)
        pts[up : up + h, left : left + w] = self.points
        val[up : up + h, left : left + w] = self.valid
        target = np.zeros((nh, nw), dtype=bool)
        if up:
            cols = np.any(self.valid, axis=0)
            first = np.argmax(self.valid, axis=0)
            for c in np.flatnonzero(cols & (first <= 24)):
                target[: up + int(first[c]), left + c] = True
        if down:
            cols = np.any(self.valid, axis=0)
            last = np.argmax(self.valid[::-1], axis=0)
            for c in np.flatnonzero(cols & (last <= 24)):
                target[up + h - int(last[c]) :, left + c] = True
        if left:
            rows = np.any(self.valid, axis=1)
            first = np.argmax(self.valid, axis=1)
            for r in np.flatnonzero(rows & (first <= 24)):
                target[up + r, : left + int(first[r])] = True
        if right:
            rows = np.any(self.valid, axis=1)
            last = np.argmax(self.valid[:, ::-1], axis=1)
            for r in np.flatnonzero(rows & (last <= 24)):
                target[up + r, left + w - int(last[r]) :] = True
        target &= ~val
        if not target.any():
            raise ValueError("No valid boundary anchors on the requested side(s)")
        return Mesh(pts, list(self.scale), val), target


def enclosed(valid):
    """4-connected empty components. Open exterior padding is always excluded."""
    return ndi.label(ndi.binary_fill_holes(valid) & ~valid)[0]


def holes(valid):
    labels = enclosed(valid)
    for label, box in enumerate(ndi.find_objects(labels), 1):
        r, c = box
        local = tuple(slice(max(0, a.start - 2), a.stop + 2) for a in box)
        selected = labels[local] == label
        edge = (
            min(r.start, c.start, valid.shape[0] - r.stop, valid.shape[1] - c.stop) < 2
        )
        incomplete = (
            ndi.binary_dilation(selected, iterations=2) & ~(valid[local] | selected)
        ).any()
        yield {
            "hole": label,
            "row": r.start,
            "column": c.start,
            "rows": r.stop - r.start,
            "columns": c.stop - c.start,
            "vertices": int(selected.sum()),
            "two_cell_rim": bool(not edge and not incomplete),
        }


def select(valid, *, hole=None, mask=None, replace=False):
    if hole is not None and mask is not None:
        raise ValueError("Select one hole or one mask")
    if mask is not None:
        t = binary_mask(mask, valid.shape)
        if (t & valid).any() and not replace:
            raise ValueError(
                "Mask selects existing vertices. Use --replace only if this area should be redrawn"
            )
        if ndi.label(t)[1] != 1:
            raise ValueError("Select one connected region per repair")
        return t
    labels = enclosed(valid)
    count = int(labels.max())
    if hole is None:
        if count != 1:
            raise ValueError(
                f"Found {count} holes. Run 'papyrus-fill holes' and select --hole or --mask"
            )
        hole = 1
    if not 1 <= hole <= count:
        raise ValueError(f"No hole {hole} in this mesh")
    return labels == hole
