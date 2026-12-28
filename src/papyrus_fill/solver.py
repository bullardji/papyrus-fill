"""Fit a displacement field to layer gradients sampled around a mesh gap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import splu

from .geometry import Patch, adjust_with_pins, prepare
from .volume import Volume

DEPTH = 120
BANDS = (40, 40, 20, 20, 12, 12, 8, 8, 5)


def sample(patch: Patch, evidence: Volume) -> np.ndarray:
    """Average four trilinear samples in each tangent plane, at each depth."""
    offsets = [
        (dy * patch.row + dx * patch.col).astype("f4")
        for dy in (-1.25, 1.25)
        for dx in (-1.25, 1.25)
    ]
    volume = evidence.stack(
        patch.p, patch.n, np.arange(-DEPTH, DEPTH + 1), offsets=offsets
    )
    if not np.isfinite(volume).all() or volume.min() < 0 or volume.max() > 255:
        raise ValueError("Expected surface scores from 0 to 255")
    volume[~(patch.known | patch.target)] = 0
    return np.rint(volume).astype("u1")


@dataclass
class Ridges:
    cells: np.ndarray
    depth: np.ndarray
    amplitude: np.ndarray

    @classmethod
    def detect(cls, profiles):
        """Local maxima, centered to sub-voxel precision in a seven-sample window."""
        a = ndi.gaussian_filter1d(profiles.astype("f4") / 255.0, 0.94, axis=2)
        good = (a > 0.13) & (a > np.roll(a, 1, axis=2)) & (a >= np.roll(a, -1, axis=2))
        good[..., :3] = False
        good[..., -3:] = False
        row, col, z = np.nonzero(good)
        if len(z) < 2:
            raise ValueError(
                "Insufficient surface evidence. Check the aligned level-0 surface probability array"
            )
        window = np.arange(-3, 4)
        w = a[row[:, None], col[:, None], z[:, None] + window]
        depth = z + (w @ window) / w.sum(1) - DEPTH
        return cls(row * a.shape[1] + col, depth, np.minimum(a[row, col, z] * 1.4, 1))

    def links(self, shape):
        """Match mutually nearest ridges between adjacent rays on each axis.

        A lexicographic key keeps the ragged set of peaks in a flat array.
        A match must land on the intended ray, within eleven voxels.
        """
        i, z, a = self.cells, self.depth, self.amplitude
        rows, cols = shape
        stride = 1024
        key = i * stride + z

        def nearest(query):
            idx = np.searchsorted(key, query).clip(1, len(key) - 1)
            return np.where(query - key[idx - 1] < key[idx] - query, idx - 1, idx)

        result = []
        for delta, valid in [(cols, i // cols < rows - 1), (1, i % cols < cols - 1)]:
            j = nearest(key + delta * stride)
            reverse = nearest(key - delta * stride)
            d = z[j] - z
            ok = (
                valid
                & (i + delta == i[j])
                & (np.abs(d) < 11)
                & (reverse[j] == np.arange(len(i)))
            )
            result.append(
                (
                    i[ok],
                    a[ok] * a[j[ok]],
                    (z[ok] + 0.5 * d[ok]).astype("f4"),
                    d[ok].astype("f4"),
                )
            )
        return result

    def near(self, h, bias, scale):
        """Weighted mean and mass of peaks close to the proposed sheet."""
        z = self.depth - bias
        weight = self.amplitude * np.exp(-0.5 * ((z - h.flat[self.cells]) / scale) ** 2)

        def scatter(a):
            return np.bincount(self.cells, weights=a, minlength=h.size).reshape(h.shape)

        mass = scatter(weight)
        return scatter(weight * z) / (mass + 1e-7), mass


def estimate_slopes(links, h, bias, band):
    """Estimate two directed gradients, falling back to the current gradient in voids."""
    slopes = []
    flat = h.astype("f4").ravel()
    sigma = min(2.5, 0.72 + band * 0.04)
    for axis, (cell, weight, z, d) in enumerate(links):
        step = h.shape[1] if axis == 0 else 1
        u = flat[cell]
        slope = flat[cell + step] - u
        proximity = (z - u - 0.5 * slope - bias) / band
        agreement = (d - 0.9 * slope) / 2.0
        w = weight * np.exp(-0.5 * (proximity**2 + agreement**2))

        def pool(v, cell=cell):
            m = np.bincount(cell, weights=v, minlength=h.size).reshape(h.shape)
            return ndi.gaussian_filter(m, sigma)

        mass = pool(w)
        grad = pool(w * d) / (mass + 0.001)
        trust = mass / (mass + 0.014)
        slopes.append(grad * trust + (1 - trust) * (np.roll(h, -1, axis) - h))
    return slopes


class Dirichlet:
    """Factor the four-neighbor Laplacian once, with a zero displacement rim."""

    def __init__(self, target):
        r, c = np.nonzero(target)
        row = np.arange(len(r))
        idx = np.full(target.shape, -1)
        idx[target] = row
        mat = sparse.eye(len(row), format="csr") * 4
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            j = idx[r + dr, c + dc]
            mask = j >= 0
            mat -= sparse.csr_matrix(
                (np.ones(mask.sum()), (row[mask], j[mask])), shape=mat.shape
            )
        self.matrix = mat.tocsc()
        self.target = target
        self.factor = splu(self.matrix, permc_spec="MMD_AT_PLUS_A")

    def fit(self, dy, dx, anchor=None):
        """Minimize squared gradient mismatch plus an optional depth penalty."""
        rhs = np.roll(dy, 1, 0) - dy + np.roll(dx, 1, 1) - dx
        factor = self.factor
        if anchor is not None:
            values, mass = anchor
            wt = 0.02 * mass
            rhs += values * wt
            matrix = self.matrix + sparse.diags(wt[self.target], format="csc")
            factor = splu(matrix, permc_spec="MMD_AT_PLUS_A")
        out = np.zeros_like(rhs, dtype=float)
        out[self.target] = factor.solve(rhs[self.target])
        return out


@dataclass
class Result:
    patch: Patch
    height: np.ndarray
    attention: np.ndarray
    support: np.ndarray
    folded: np.ndarray
    bias: float
    rim_fraction: float

    def apply(self, points):
        return self.patch.apply(points, self.height)

    def export_issues(self):
        """Conservative triage. Passing these checks cannot certify winding identity."""
        t = self.patch.target
        issues = []
        if self.rim_fraction < 0.15:
            issues.append("Less than 15% of the rim has a nearby ridge")
        if np.mean(self.support[t] < 0.25) > 0.70:
            issues.append("More than 70% of the proposal has weak surface support")
        if np.any(self.folded[t]):
            issues.append("A local normal reverses orientation")
        if np.max(np.abs(self.height[t])) > 117:
            issues.append("The proposal reaches the depth search limit")
        return issues

    def stats(self):
        t = self.patch.target
        return {
            "filled_vertices": int(t[self.patch.source].sum()),
            "review_shape": list(t.shape),
            "subdivision": list(self.patch.factors),
            "rim_offset_vox": round(self.bias, 4),
            "rim_peak_fraction": round(self.rim_fraction, 5),
            "weak_support_fraction": round(float(np.mean(self.support[t] < 0.25)), 5),
            "near_depth_limit_fraction": round(
                float(np.mean(np.abs(self.height[t]) > 105)), 5
            ),
            "fold_flags": int(self.folded[t].sum()),
            "largest_offset_vox": round(float(np.max(np.abs(self.height[t]))), 4),
            "attention_p90": round(float(np.percentile(self.attention[t], 90)), 4),
        }


def solve(patch: Patch, profiles: np.ndarray, *, pins=()) -> Result:
    """Estimate an enclosed surface from an M7 score stack and optional depth pins."""
    t = patch.target
    if profiles.shape != (*t.shape, 2 * DEPTH + 1) or profiles.dtype != np.uint8:
        raise ValueError("Expected one uint8 depth profile per review grid cell")
    ridges = Ridges.detect(profiles)
    rim = patch.known.flat[ridges.cells] & (np.abs(ridges.depth) < 4)
    rim_fraction = len(np.unique(ridges.cells[rim])) / patch.known.sum()
    if rim.sum() < 6 or not t.flat[ridges.cells].any():
        raise ValueError(
            "No usable evidence over the gap or its rim. Check the surface array and coordinate frame"
        )
    bias = float(np.median(ridges.depth[rim]))
    links = ridges.links(t.shape)
    graph = Dirichlet(t)
    h = np.zeros(t.shape)
    for i, band in enumerate(BANDS):
        slopes = estimate_slopes(links, h, bias, band)
        anchor = ridges.near(h, bias, 4.0) if i == len(BANDS) - 1 else None
        h = 0.16 * h + 0.84 * graph.fit(*slopes, anchor=anchor)
        if i == 5:
            coarse = h
    h = adjust_with_pins(patch, h, pins)
    _, mass = ridges.near(h, bias, 2.5)
    # This is an inspection priority, not a calibrated error probability.
    # Favor weak evidence, unstable offsets, and long unsupported spans.
    support = np.minimum(1.0, ndi.gaussian_filter(mass, 1.5))
    drift = ndi.gaussian_filter(np.abs(h - coarse), 2.0)
    distance = ndi.distance_transform_edt(t)
    dy, dx = np.gradient(patch.surface(h), axis=(0, 1))
    folded = (np.sum(np.cross(dy, dx) * patch.n, -1) <= 0) & t
    attention = (
        0.43 * (1.0 - support)
        + 0.32 * np.tanh(drift / 2)
        + 0.25 * np.tanh(distance / 35)
    )
    attention[folded | (np.abs(h) > 105)] = 1.0
    attention[~t] = 0.0
    return Result(patch, h, attention, support, folded, bias, float(rim_fraction))


def repair(points, known, target, evidence: Volume, *, pins=()) -> Result:
    """High-level API. Only coordinates selected by known are inputs to inference."""
    patch = prepare(points, known, target)
    return solve(patch, sample(patch, evidence), pins=pins)
