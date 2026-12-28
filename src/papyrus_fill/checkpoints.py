"""Choose review locations and propagate confirmed displacements locally."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .geometry import frame
from .reconstruct import _extend

LIMIT = 36
SCHEMA = "papyrus-fill/depth-guides-1"


def fingerprint(p, known, solved):
    """Bind a correction file to one draft, grid size, and guide pattern."""
    h = hashlib.sha256()
    h.update(np.asarray(known.shape, dtype="<i8").tobytes())
    for values in (known, solved):
        h.update(values.astype("u1").tobytes())
    h.update(p[known | solved].astype("<f4").tobytes())
    return h.hexdigest()


def axes(p, valid):
    return frame(_extend(p.astype(float), valid), 0.8)


def suggest(known, solved, risk, limit, *, rng=None, separation=7):
    """Greedy suppression on predicted risk. Uniform random order is a control."""
    if limit < 0 or separation < 1:
        raise ValueError("Expected a nonnegative count and positive separation")
    if not limit:
        return []
    score = ndi.gaussian_filter(np.where(solved, risk, 0.0), 1.8)
    active = solved & (ndi.distance_transform_edt(~known) >= 3)
    pts = np.argwhere(active)
    order = (
        np.argsort(-score[active], kind="stable") if rng is None else rng.permutation(len(pts))
    )
    out = []
    for r, c in pts[order]:
        if not active[r, c]:
            continue
        out.append((int(r), int(c)))
        if len(out) >= limit:
            break
        i, j = max(0, r - separation), max(0, c - separation)
        a, b = (
            min(active.shape[0], r + separation + 1),
            min(active.shape[1], c + separation + 1),
        )
        y, x = np.ogrid[i:a, j:b]
        active[i:a, j:b] &= (y - r) ** 2 + (x - c) ** 2 >= separation**2
    return out


def read_corrections(path, key):
    if path is None:
        return []
    doc = json.loads(Path(path).read_text())
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("draft") != key:
        raise ValueError("Corrections belong to a different surface or solve")
    pins = doc.get("pins")
    if not isinstance(pins, list) or len(pins) > 2000:
        raise ValueError("Expected at most 2000 depth guides")
    for entry in pins:
        if (
            not isinstance(entry, list)
            or len(entry) != 3
            or type(entry[0]) is not int
            or type(entry[1]) is not int
            or type(entry[2]) not in (int, float)
        ):
            raise ValueError("Expected [row, column, normal offset] per guide")
    return pins


def _kernel(target, source, radius):
    """Positive-definite compact Wendland C2 radial basis in the grid plane."""
    mat = target.sparse_distance_matrix(source, radius, output_type="coo_matrix").tocsc()
    r = mat.data / radius
    mat.data = (1.0 - r) ** 4 * (4.0 * r + 1.0)
    return mat


def correct(p, known, solved, pins, *, radius=10):
    """Correct along draft normals. Preserve guides and never cross disconnected regions."""
    if not 1 <= radius <= 40:
        raise ValueError("Correction radius must be 1 to 40 cells")
    q = p.copy()
    if not pins:
        return q
    normal, _, _ = axes(p, known | solved)
    selected = np.zeros_like(solved)
    offsets = np.zeros(solved.shape, float)
    for r, c, d in pins:
        if (
            type(r) is not int
            or type(c) is not int
            or not 0 <= r < p.shape[0]
            or not 0 <= c < p.shape[1]
            or not solved[r, c]
            or selected[r, c]
            or not np.isfinite(d)
            or abs(d) > LIMIT
        ):
            raise ValueError("Depth guides must be distinct solved vertices within ±36 voxels")
        if np.linalg.norm(normal[r, c]) < 0.99:
            raise ValueError("Cannot correct a degenerate surface normal")
        selected[r, c] = True
        offsets[r, c] = d
    labels, _ = ndi.label(known | solved)
    for group in np.unique(labels[selected]):
        region = labels == group
        centers = region & selected
        nearby = (ndi.distance_transform_edt(~centers) < radius) & region
        fixed = centers | (nearby & known)
        # Only guides with non-zero kernel weight participate. Lock the rest
        # by construction and clip the update at their support boundary.
        src = cKDTree(np.argwhere(fixed))
        weights = np.atleast_1d(spsolve(_kernel(src, src, radius), offsets[fixed]))
        free = solved & nearby
        delta = _kernel(cKDTree(np.argwhere(free)), src, radius) @ weights
        if not np.isfinite(delta).all():
            raise ValueError("Unstable guide configuration")
        q[free] += normal[free] * np.clip(delta, -LIMIT, LIMIT)[:, None]
    q[selected] = p[selected] + normal[selected] * offsets[selected, None]
    return q
