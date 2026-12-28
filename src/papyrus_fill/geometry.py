"""Local surface coordinates. All points are (x, y, z) in the volume's voxels."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import splu


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-8)


def initial_grid(points, known, target, margin=8):
    """Fill a bounded gap by minimum squared bending with the rim held fixed.

    For a hole with two valid exterior rings, the normal equations have the
    translation-invariant 13-point biharmonic stencil. Only the missing
    vertices enter the sparse system. Input values under the mask are ignored.
    """
    known, target = np.asarray(known, bool), np.asarray(target, bool)
    if points.shape != (*known.shape, 3) or target.shape != known.shape:
        raise ValueError("Expected a [rows, columns, 3] mesh and two aligned masks")
    if not target.any() or (target & known).any():
        raise ValueError("Select a nonempty gap disjoint from the anchors")
    if not np.isfinite(points[known]).all():
        raise ValueError("Anchor coordinates must be finite")
    r, c = np.nonzero(target)
    if (
        r.min() < 2
        or c.min() < 2
        or r.max() >= len(target) - 2
        or c.max() >= target.shape[1] - 2
    ):
        raise ValueError("Gap must have a two-cell rim")
    if (ndi.binary_dilation(target, iterations=2) & ~(known | target)).any():
        raise ValueError("Missing anchors on the two-cell rim")
    sl = np.s_[
        max(0, r.min() - margin) : r.max() + margin + 1,
        max(0, c.min() - margin) : c.max() + margin + 1,
    ]
    k, t = known[sl], target[sl]
    p = np.where(k[..., None], points[sl], 0.0).astype(np.float64)
    p[t] = plate(p, t)
    # Extrapolate exterior padding for derivatives only. It stays invalid.
    valid = t | k
    if not valid.all():
        ix = ndi.distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        p[~valid] = p[tuple(ix[:, ~valid])]
    return sl, p, k, t


def plate(p, t, screen=0.0):
    """Solve a clamped plate on free cells t. Every other cell is fixed."""
    r, c = np.nonzero(t)
    idx = np.full(t.shape, -1, dtype=np.int32)
    row = np.arange(len(r), dtype=np.int32)
    idx[t] = row
    rhs = np.zeros((len(row), p.shape[-1]), dtype="f8")
    rows = []
    cols = []
    vals = []
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            norm = dr**2 + dc**2
            if norm > 4:
                continue
            val = {0: 20 + screen, 1: -8, 2: 2, 4: 1}[norm]
            j = idx[r + dr, c + dc]
            missing = j >= 0
            rows.append(row[missing])
            cols.append(j[missing])
            vals.append(np.full(missing.sum(), val, dtype=float))
            rhs[~missing] -= val * p[r[~missing] + dr, c[~missing] + dc]
    a = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(row),) * 2,
    )
    return splu(a, permc_spec="MMD_AT_PLUS_A").solve(rhs)


def frame(p, sigma=1.8):
    q = ndi.gaussian_filter(p, (sigma, sigma, 0), mode="nearest")
    y, x = np.gradient(q, axis=(0, 1))
    n = unit(np.cross(y, x))
    return n, unit(y), unit(x)


def compose(points, sl, xyz, target):
    out = points.copy()
    out[sl][target] = xyz[target]
    return out


@dataclass
class Patch:
    """Local grid in which the solver moves points along fixed normal rays.

    A sparse input is subdivided by integer factors. Every original node is
    represented exactly, so only originally selected nodes need to be written.
    """

    box: tuple[slice, slice]
    factors: tuple[int, int]
    p: np.ndarray
    n: np.ndarray
    row: np.ndarray
    col: np.ndarray
    known: np.ndarray
    target: np.ndarray

    @property
    def source(self):
        return tuple(slice(None, None, s) for s in self.factors)

    @property
    def fingerprint(self):
        digest = hashlib.sha256()
        digest.update(
            repr(
                (
                    int(self.box[0].start),
                    int(self.box[1].start),
                    self.factors,
                    self.target.shape,
                )
            ).encode()
        )
        digest.update(self.target.tobytes())
        digest.update(self.known.tobytes())
        digest.update(self.p[self.known].astype("<f4").tobytes())
        return digest.hexdigest()

    def surface(self, height):
        return self.p + self.n * height[..., None]

    def apply(self, points, height):
        return compose(
            points,
            self.box,
            self.surface(height)[self.source],
            self.target[self.source],
        )


def grid_pitch(p, k):
    """Actual median voxel spacing in the two parametric directions."""
    pitch = []
    for axis in (0, 1):
        a, b = (np.moveaxis(v, axis, 0) for v in (p, k))
        good = b[1:] & b[:-1]
        if not good.any():
            raise ValueError("Too few adjacent rim anchors")
        step = np.median(np.linalg.norm(a[1:][good] - a[:-1][good], axis=-1))
        if not np.isfinite(step) or not 2 <= step <= 28:
            raise ValueError(
                f"Unsupported grid step {step:.3g} voxels. Expected 2 to 28 at level 0"
            )
        pitch.append(float(step))
    return tuple(pitch)


def prepare(points, known, target):
    """Build a bending-minimising reference from the anchors alone."""
    if not np.issubdtype(points.dtype, np.floating):
        raise ValueError("Use floating-point XYZ")
    r, c = np.nonzero(target)
    if not len(r) or (np.ptp(r) + 1) * (np.ptp(c) + 1) > 150000:
        raise ValueError(
            "Select a nonempty local repair up to 150,000 grid positions including its bounding box"
        )
    sl, p, k, t = initial_grid(points, known, target)
    s = tuple(max(1, round(d / 5.0)) for d in grid_pitch(p, k))
    if max(s) > 1:
        # Keep an 8-12 cell window on the fine lattice. The coarse plate
        # supplies smooth sampling coordinates, never additional observations.
        trim = tuple(
            slice(max(0, a.min() - max(3, 8 // f)), a.max() + max(3, 8 // f) + 1)
            for a, f in zip(np.nonzero(t), s)
        )
        sl = tuple(
            slice(u.start + v.start, min(d, u.start + v.stop))
            for u, v, d in zip(sl, trim, known.shape)
        )
        k, t, p = k[trim], t[trim], p[trim]
        shape = tuple((n - 1) * f + 1 for n, f in zip(t.shape, s))
        if np.prod(shape) > 180000:
            raise ValueError("Subdivided patch too large. Choose a smaller local gap")
        zoom = tuple(a / b for a, b in zip(shape, t.shape))
        # All subcells touching an unknown vertex remain free. A point on a
        # fully known edge stays fixed. Never promote an exterior cell.
        fine_k = ndi.zoom(k.astype("f4"), zoom, order=1) > 0.9999
        fine_t = ndi.zoom(t.astype("f4"), zoom, order=1) > 0.0001
        fine_p = np.stack(
            [ndi.zoom(v, zoom, order=3, mode="nearest") for v in p.transpose(2, 0, 1)],
            axis=-1,
        )
        fine_p[:: s[0], :: s[1]] = p
        p, k, t = fine_p, fine_k, fine_t
    n, y, x = frame(p)
    if not np.isfinite(p).all() or (np.linalg.norm(n[t], axis=-1) < 0.999).any():
        raise ValueError("Degenerate surface frame. Check the gap and its rim")
    return Patch(sl, s, p, n, y, x, k, t)


def adjust_with_pins(patch, h, pins):
    """Add a screened thin-plate displacement with exact, local depth pins.

    Zero on the fixed rim. The screening term localizes the effect of a click
    so a change in one corner need not push the entire fill onto another sheet.
    """
    if not pins:
        return h.copy()
    fixed = np.zeros_like(patch.target)
    delta = np.zeros_like(h, dtype=float)
    for row, col, depth in pins:
        if not (
            isinstance(row, int)
            and isinstance(col, int)
            and 0 <= row < h.shape[0]
            and 0 <= col < h.shape[1]
            and patch.target[row, col]
        ):
            raise ValueError("Pin must lie inside the gap on the review grid")
        if not np.isfinite(depth) or abs(depth) > 116 or fixed[row, col]:
            raise ValueError(
                "Invalid or duplicate pin. Choose one depth within ±116 voxels per point"
            )
        delta[row, col] = depth - h[row, col]
        fixed[row, col] = True
    free = patch.target & ~fixed
    if free.any():
        delta[free] = plate(delta[..., None], free, screen=14.0**-4)[:, 0]
    return h + delta
