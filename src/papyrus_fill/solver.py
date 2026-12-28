"""Fit a displacement field to layer gradients sampled around a mesh gap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import splu

from .geometry import (
    Patch,
    adjust_with_pins,
    frame,
    grid_pitch,
    is_enclosed,
    natural_plate,
    overhang,
    prepare,
    prepare_open,
)
from .volume import Volume

DEPTH = 120
BANDS = (40, 40, 20, 20, 12, 12, 8, 8, 5)
GROW_DEPTH = 48
GROW_BANDS = (28, 20, 12, 8, 5)


def sample(patch: Patch, evidence: Volume, depth: int = DEPTH) -> np.ndarray:
    """Average four trilinear samples in each tangent plane, at each depth."""
    offsets = [
        (dy * patch.row + dx * patch.col).astype("f4")
        for dy in (-1.25, 1.25)
        for dx in (-1.25, 1.25)
    ]
    return evidence.stack(
        patch.p,
        patch.n,
        np.arange(-depth, depth + 1),
        offsets=offsets,
        mask=patch.known | patch.target,
        out_dtype=np.uint8,
    )


@dataclass
class Ridges:
    cells: np.ndarray
    depth: np.ndarray
    amplitude: np.ndarray

    @classmethod
    def detect(cls, profiles, depth=DEPTH, strip=32):
        """Local maxima, centered to sub-voxel precision in a seven-sample window."""
        rows, cols, _ = profiles.shape
        window = np.arange(-3, 4, dtype=np.float32)
        cells_l, depth_l, amp_l = [], [], []
        for r0 in range(0, rows, strip):
            r1 = min(rows, r0 + strip)
            a = profiles[r0:r1].astype(np.float32)
            a /= 255.0
            ndi.gaussian_filter1d(a, 0.94, axis=2, output=a)
            mid = a[..., 3:-3]
            good = (mid > 0.13) & (mid > a[..., 2:-4]) & (mid >= a[..., 4:-2])
            row, col, z = np.nonzero(good)
            if len(z):
                z = z + 3
                w = a[row[:, None], col[:, None], z[:, None] + np.arange(-3, 4)]
                d = z + (w @ window) / w.sum(1) - depth
                cells_l.append((row + r0) * cols + col)
                depth_l.append(d)
                amp_l.append(np.minimum(a[row, col, z] * 1.4, 1.0))
        if not cells_l or sum(len(x) for x in cells_l) < 2:
            raise ValueError(
                "Insufficient surface evidence. Check the aligned level-0 surface probability array"
            )
        return cls(np.concatenate(cells_l), np.concatenate(depth_l), np.concatenate(amp_l))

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


def ct_bandpass(profiles: np.ndarray) -> np.ndarray:
    """Bandpass raw CT along normal rays (sheet scale ~1 to 4.5 voxels)."""
    f = profiles.astype(np.float32)
    return ndi.gaussian_filter1d(f, 1.0, axis=2) - ndi.gaussian_filter1d(f, 4.5, axis=2)


def ct_ncc_slopes(
    ct_band: np.ndarray,
    h: np.ndarray,
    max_shift: int = 5,
    half_win: int = 8,
    smooth: float = 1.0,
):
    """Sub-voxel multi-layer normalized cross-correlation slopes between adjacent CT rays."""
    rows, cols, length = ct_band.shape
    depth = length // 2
    shifts = np.arange(-max_shift, max_shift + 1, dtype=np.int32)
    win = np.arange(-half_win, half_win + 1, dtype=np.int32)
    z0 = np.rint(h).astype(np.int32) + depth
    slopes, confs = [], []
    for axis in (0, 1):
        if axis == 0:
            a, b = ct_band[:-1, :], ct_band[1:, :]
            zc, h_diff = z0[:-1, :], h[1:, :] - h[:-1, :]
        else:
            a, b = ct_band[:, :-1], ct_band[:, 1:]
            zc, h_diff = z0[:, :-1], h[:, 1:] - h[:, :-1]
        rr, cc = a.shape[:2]
        idx_a = np.clip(zc[..., None] + win, 0, length - 1)
        ta = np.take_along_axis(a, idx_a, axis=2)
        ta = ta - ta.mean(axis=2, keepdims=True)
        na = np.sqrt(np.sum(ta * ta, axis=2) + 1e-6)
        base_d = np.rint(h_diff).astype(np.int32)
        ncc = np.empty((len(shifts), rr, cc), dtype=np.float32)
        for k, s in enumerate(shifts):
            idx_b = np.clip(zc[..., None] + (base_d + s)[..., None] + win, 0, length - 1)
            tb = np.take_along_axis(b, idx_b, axis=2)
            tb = tb - tb.mean(axis=2, keepdims=True)
            nb = np.sqrt(np.sum(tb * tb, axis=2) + 1e-6)
            ncc[k] = np.sum(ta * tb, axis=2) / (na * nb)
        best = np.argmax(ncc, axis=0)
        rr_i, cc_i = np.indices((rr, cc))
        peak = ncc[best, rr_i, cc_i]
        bm = np.clip(best - 1, 0, len(shifts) - 1)
        bp = np.clip(best + 1, 0, len(shifts) - 1)
        ym, y0, yp = ncc[bm, rr_i, cc_i], peak, ncc[bp, rr_i, cc_i]
        denom = ym - 2.0 * y0 + yp
        interior = (best > 0) & (best < len(shifts) - 1) & (denom < -1e-5)
        sub = np.where(interior, 0.5 * (ym - yp) / np.where(interior, denom, -1.0), 0.0)
        d = base_d + shifts[best] + np.clip(sub, -0.5, 0.5)
        w = np.clip((peak - 0.20) / 0.80, 0.0, 1.0) ** 2
        slp = np.zeros((rows, cols), dtype=np.float64)
        cf = np.zeros((rows, cols), dtype=np.float64)
        if axis == 0:
            slp[:-1, :], cf[:-1, :] = d, w
        else:
            slp[:, :-1], cf[:, :-1] = d, w
        mass = ndi.gaussian_filter(cf, smooth)
        sm = ndi.gaussian_filter(slp * cf, smooth) / (mass + 1e-3)
        slopes.append(sm)
        confs.append(mass)
    return slopes, confs


def ct_sheet_anchor(
    ct_band: np.ndarray, known: np.ndarray, h: np.ndarray, half_t: int = 4, search: int = 3
):
    """Snap rays near h to the median raw-CT cross-sectional template of known anchors."""
    rows, cols, length = ct_band.shape
    depth = length // 2
    t_win = np.arange(-half_t, half_t + 1, dtype=np.int32)
    tpl = np.median(ct_band[known][:, depth + t_win], axis=0)
    tpl = tpl - tpl.mean()
    tn = float(np.sqrt(np.sum(tpl * tpl) + 1e-6))
    z0 = np.rint(h).astype(np.int32) + depth
    shifts = np.arange(-search, search + 1, dtype=np.int32)
    ncc = np.empty((len(shifts), rows, cols), dtype=np.float32)
    for k, s in enumerate(shifts):
        idx = np.clip(z0[..., None] + s + t_win, 0, length - 1)
        seg = np.take_along_axis(ct_band, idx, axis=2)
        seg = seg - seg.mean(axis=2, keepdims=True)
        sn = np.sqrt(np.sum(seg * seg, axis=2) + 1e-6)
        ncc[k] = np.sum(seg * tpl, axis=2) / (sn * tn)
    best = np.argmax(ncc, axis=0)
    rr_i, cc_i = np.indices((rows, cols))
    peak = ncc[best, rr_i, cc_i]
    bm = np.clip(best - 1, 0, len(shifts) - 1)
    bp = np.clip(best + 1, 0, len(shifts) - 1)
    ym, y0, yp = ncc[bm, rr_i, cc_i], peak, ncc[bp, rr_i, cc_i]
    denom = ym - 2.0 * y0 + yp
    interior = (best > 0) & (best < len(shifts) - 1) & (denom < -1e-5)
    sub = np.where(interior, 0.5 * (ym - yp) / np.where(interior, denom, -1.0), 0.0)
    z_snap = (z0 - depth) + shifts[best] + np.clip(sub, -0.5, 0.5)
    mass = np.clip((peak - 0.35) / 0.65, 0.0, 1.0) ** 2
    return z_snap, mass


def estimate_slopes(links, h, bias, band, *, ct_band=None, ct_weight=0.0):
    """Estimate two directed gradients from M7 ridges, raw-CT NCC, or confidence-weighted fusion."""
    g_ct = m_ct = None
    if ct_band is not None:
        max_shift = 5 if band >= 20 else 3
        g_ct, m_ct = ct_ncc_slopes(ct_band, h, max_shift=max_shift, half_win=8, smooth=1.0)
    if links is None:
        if g_ct is None:
            raise ValueError("Provide M7 ridge links or raw CT profiles")
        out = []
        for axis in (0, 1):
            trust = m_ct[axis] / (m_ct[axis] + 0.04)
            out.append(g_ct[axis] * trust + (1.0 - trust) * (np.roll(h, -1, axis) - h))
        return out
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
        if g_ct is not None and ct_weight > 0.0:
            tot = mass + ct_weight * m_ct[axis]
            grad = (mass * grad + ct_weight * m_ct[axis] * g_ct[axis]) / (tot + 0.001)
            trust = tot / (tot + 0.014)
        else:
            trust = mass / (mass + 0.014)
        slopes.append(grad * trust + (1 - trust) * (np.roll(h, -1, axis) - h))
    return slopes


class MixedPoisson:
    """Factor the four-neighbor Laplacian on `free` with h=0 on `fixed` and Neumann on exterior."""

    def __init__(self, fixed, free):
        self.fixed = fixed
        self.free = free
        valid = fixed | free
        h, w = valid.shape
        n = int(free.sum())
        idx = np.full((h, w), -1, dtype=np.int32)
        idx[free] = np.arange(n, dtype=np.int32)
        self.n = n
        diag = np.zeros(n, dtype=np.float64)
        er, ec, ev = [], [], []
        self.edges = []
        for axis, (dr, dc) in enumerate(((1, 0), (0, 1))):
            u_sl = np.s_[: h - dr, : w - dc]
            v_sl = np.s_[dr:, dc:]
            active = valid[u_sl] & valid[v_sl] & (free[u_sl] | free[v_sl])
            ur, uc = np.nonzero(active)
            u_id = idx[ur, uc]
            v_id = idx[ur + dr, uc + dc]
            self.edges.append((axis, ur, uc, u_id, v_id))
            u_free = u_id >= 0
            v_free = v_id >= 0
            both = u_free & v_free
            np.add.at(diag, u_id[u_free], 1.0)
            np.add.at(diag, v_id[v_free], 1.0)
            if both.any():
                er.extend([u_id[both], v_id[both]])
                ec.extend([v_id[both], u_id[both]])
                ones = -np.ones(int(both.sum()), dtype=np.float64)
                ev.extend([ones, ones])
        mat = sparse.diags(diag, format="csc")
        if er:
            mat = (
                mat
                + sparse.csc_matrix(
                    (np.concatenate(ev), (np.concatenate(er), np.concatenate(ec))),
                    shape=(n, n),
                )
            ).tocsc()
        self.matrix = mat
        self.factor = splu(self.matrix, permc_spec="MMD_AT_PLUS_A")

    def fit(self, dy, dx, anchor=None):
        """Minimize squared gradient mismatch plus an optional depth penalty."""
        rhs = np.zeros(self.n, dtype=np.float64)
        for axis, ur, uc, u_id, v_id in self.edges:
            g = (dy if axis == 0 else dx)[ur, uc]
            u_free = u_id >= 0
            v_free = v_id >= 0
            if u_free.any():
                np.add.at(rhs, u_id[u_free], -g[u_free])
            if v_free.any():
                np.add.at(rhs, v_id[v_free], g[v_free])
        factor = self.factor
        if anchor is not None:
            values, mass = anchor
            wt = 0.02 * mass[self.free]
            rhs += values[self.free] * wt
            # Release base factorization before factoring the final anchored system.
            self.factor = None
            matrix = self.matrix + sparse.diags(wt, format="csc")
            factor = splu(matrix, permc_spec="MMD_AT_PLUS_A")
        out = np.zeros(self.free.shape, dtype=np.float64)
        out[self.free] = factor.solve(rhs)
        return out


Dirichlet = MixedPoisson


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


def solve(
    patch: Patch,
    profiles: np.ndarray | None,
    *,
    ct_profiles: np.ndarray | None = None,
    pins=(),
    depth: int = DEPTH,
    bands=BANDS,
    ct_weight: float = 0.30,
) -> Result:
    """Estimate a surface over `patch.target` from M7 scores, raw CT profiles, or both."""
    t = patch.target
    if profiles is None and ct_profiles is None:
        raise ValueError("Provide M7 score profiles, raw CT profiles, or both")
    for arr in (profiles, ct_profiles):
        if arr is not None and (arr.shape != (*t.shape, 2 * depth + 1) or arr.dtype != np.uint8):
            raise ValueError("Expected one uint8 depth profile per review grid cell")
    ct_b = ct_bandpass(ct_profiles) if ct_profiles is not None else None
    ridges = links = None
    bias = 0.0
    rim_fraction = 1.0
    if profiles is not None:
        try:
            ridges = Ridges.detect(profiles, depth=depth)
            rim = patch.known.flat[ridges.cells] & (np.abs(ridges.depth) < 4)
            rim_fraction = len(np.unique(ridges.cells[rim])) / patch.known.sum()
            if rim.sum() >= 6 and t.flat[ridges.cells].any():
                bias = float(np.median(ridges.depth[rim]))
                links = ridges.links(t.shape)
            elif ct_b is None:
                raise ValueError(
                    "No usable evidence over the gap or its rim. Check the surface array and coordinate frame"
                )
            else:
                ridges = None
        except ValueError:
            if ct_b is None:
                raise
            ridges = None
    graph = MixedPoisson(patch.known, t)
    h = np.zeros(t.shape)
    coarse = h
    for i, band in enumerate(bands):
        slopes = estimate_slopes(
            links, h, bias, band, ct_band=ct_b, ct_weight=ct_weight if links is not None else 1.0
        )
        anchor = None
        if i == len(bands) - 1:
            if ridges is not None:
                anchor = ridges.near(h, bias, 4.0)
            elif ct_b is not None:
                anchor = ct_sheet_anchor(ct_b, patch.known, h)
        h = 0.16 * h + 0.84 * graph.fit(*slopes, anchor=anchor)
        if i == min(5, max(0, len(bands) - 3)):
            coarse = h
    h = adjust_with_pins(patch, h, pins)
    if ridges is not None:
        _, mass = ridges.near(h, bias, 2.5)
    else:
        _, mass = ct_sheet_anchor(ct_b, patch.known, h)
        rim_fraction = float(np.mean(mass[patch.known] > 0.15)) if patch.known.any() else 0.0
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
    attention[folded | (np.abs(h) > depth - 15)] = 1.0
    attention[~t] = 0.0
    return Result(patch, h, attention, support, folded, bias, float(rim_fraction))


def grow(
    points,
    known,
    target,
    evidence: Volume | None,
    *,
    ct: Volume | None = None,
    pins=(),
    window: int = 24,
    commit: int = 8,
    collar: int = 10,
    depth: int = GROW_DEPTH,
    bands=GROW_BANDS,
    ct_weight: float = 1.50,
) -> Result:
    """Extend an open-boundary sheet by receding-horizon M7 and/or raw-CT ridge marching."""
    if evidence is None and ct is None:
        raise ValueError("Provide an M7 volume, a raw CT volume, or both")
    known, target = np.asarray(known, bool), np.asarray(target, bool)
    if not np.issubdtype(points.dtype, np.floating):
        raise ValueError("Use floating-point XYZ")
    if points.shape != (*known.shape, 3) or target.shape != known.shape:
        raise ValueError("Expected a [rows, columns, 3] mesh and two aligned masks")
    if not target.any() or (target & known).any():
        raise ValueError("Select a nonempty target disjoint from the anchors")
    if not known.any() or not np.isfinite(points[known]).all():
        raise ValueError("Anchor coordinates must be finite")
    try:
        factors = tuple(max(1, round(d / 6.5)) for d in grid_pitch(points, known))
    except ValueError:
        factors = (1, 1)
    sl_coarse = None
    if max(factors) > 1:
        col_c = known & (
            ndi.distance_transform_edt(~target)
            <= max(4, (collar + 6) // min(factors) + 2)
        )
        if not col_c.any():
            col_c = known
        rr, cc = np.nonzero(col_c | target)
        sl_coarse = (
            slice(max(0, int(rr.min()) - 2), min(known.shape[0], int(rr.max()) + 3)),
            slice(max(0, int(cc.min()) - 2), min(known.shape[1], int(cc.max()) + 3)),
        )
        k_c, t_c = col_c[sl_coarse], target[sl_coarse]
        p_c = np.where(k_c[..., None], points[sl_coarse], 0.0).astype(np.float64)
        if not k_c.all():
            # Extrapolate a 2-cell coarse collar smoothly so cubic zoom has zero boundary kink.
            ring = ndi.binary_dilation(k_c, iterations=2) & ~k_c
            if ring.any():
                p_c = natural_plate(p_c, k_c, ring)
            v_c = k_c | ring
            if not v_c.all():
                ix = ndi.distance_transform_edt(
                    ~v_c, return_distances=False, return_indices=True
                )
                p_c = p_c[tuple(ix)]
        shape_f = tuple((n - 1) * f + 1 for n, f in zip(k_c.shape, factors))
        zoom = tuple(a / b for a, b in zip(shape_f, k_c.shape))
        p_work = np.stack(
            [ndi.zoom(p_c[..., i], zoom, order=3, mode="nearest") for i in range(3)],
            axis=-1,
        )
        p_work[:: factors[0], :: factors[1]] = p_c
        k_work = ndi.zoom(k_c.astype("f4"), zoom, order=1) > 0.9999
        v_work = ndi.zoom((k_c | t_c).astype("f4"), zoom, order=1) > 0.9999
        t_work = (ndi.zoom(t_c.astype("f4"), zoom, order=1) > 0.0001) & v_work & ~k_work
        t_work[:: factors[0], :: factors[1]] = t_c
    else:
        p_work, k_work, t_work = points, known, target
    if int(t_work.sum()) > 1_000_000:
        raise ValueError("Extension exceeds 1,000,000 fine grid positions")
    P = np.where(k_work[..., None], p_work, 0.0).astype(np.float64)
    active = k_work.copy()
    support_full = np.zeros(k_work.shape, dtype=np.float64)
    drift_full = np.zeros(k_work.shape, dtype=np.float64)
    rim_fracs = []
    biases = []

    comp_labels, ncomp = ndi.label(t_work & ~active)
    for comp_id in range(1, ncomp + 1):
        remaining = comp_labels == comp_id
        while remaining.any():
            dist_a = ndi.distance_transform_edt(~active)
            dmin = float(dist_a[remaining].min())
            front = remaining & (dist_a <= dmin + window)
            commit_mask = (
                front
                if int(remaining.sum()) <= int(front.sum())
                else remaining & (dist_a <= dmin + commit)
            )
            col_mask = active & (ndi.distance_transform_edt(~front) <= collar)
            local_valid = col_mask | front
            if int(local_valid.sum()) > 200_000:
                raise ValueError("Active extension ribbon exceeds 200,000 fine cells")
            rr, cc = np.nonzero(local_valid)
            sl = np.s_[
                max(0, int(rr.min()) - 2) : min(k_work.shape[0], int(rr.max()) + 3),
                max(0, int(cc.min()) - 2) : min(k_work.shape[1], int(cc.max()) + 3),
            ]
            loc_c, loc_f, loc_commit = col_mask[sl], front[sl], commit_mask[sl]
            loc_v = loc_c | loc_f
            loc_p = natural_plate(np.where(loc_c[..., None], P[sl], 0.0), loc_c, loc_f)
            pf = loc_p.copy()
            if not loc_v.all():
                ix = ndi.distance_transform_edt(
                    ~loc_v, return_distances=False, return_indices=True
                )
                pf[~loc_v] = pf[tuple(ix[:, ~loc_v])]
            n, row_d, col_d = frame(pf, sigma=1.8)
            step_patch = Patch(sl, (1, 1), pf, n, row_d, col_d, loc_c, loc_f)
            ct_b = ct_bandpass(sample(step_patch, ct, depth=depth)) if ct is not None else None
            ridges = links = None
            bias = 0.0
            if evidence is not None:
                profiles = sample(step_patch, evidence, depth=depth)
                try:
                    cand = Ridges.detect(profiles, depth=depth)
                    if loc_f.flat[cand.cells].any():
                        ridges = cand
                        rim = loc_c.flat[ridges.cells] & (np.abs(ridges.depth) < 4)
                        rim_fracs.append(
                            len(np.unique(ridges.cells[rim])) / max(1, int(loc_c.sum()))
                        )
                        bias = float(np.median(ridges.depth[rim])) if rim.sum() >= 6 else 0.0
                        biases.append(bias)
                        links = ridges.links(loc_f.shape)
                except ValueError:
                    ridges = None
            if links is not None or ct_b is not None:
                graph = MixedPoisson(loc_c, loc_f)
                h = np.zeros(loc_f.shape, dtype=np.float64)
                coarse = h
                for i, band in enumerate(bands):
                    slopes = estimate_slopes(
                        links,
                        h,
                        bias,
                        band,
                        ct_band=ct_b,
                        ct_weight=ct_weight if links is not None else 1.0,
                    )
                    anchor = None
                    if i == len(bands) - 1:
                        if ridges is not None:
                            anchor = ridges.near(h, bias, 4.0)
                        elif ct_b is not None:
                            anchor = ct_sheet_anchor(ct_b, loc_c, h)
                    h = 0.16 * h + 0.84 * graph.fit(*slopes, anchor=anchor)
                    if i == max(0, len(bands) - 3):
                        coarse = h
                if ridges is not None:
                    _, mass = ridges.near(h, bias, 2.5)
                else:
                    _, mass = ct_sheet_anchor(ct_b, loc_c, h)
                    rim_fracs.append(
                        float(np.mean(mass[loc_c] > 0.15)) if loc_c.any() else 0.0
                    )
                support_full[sl][loc_commit] = np.minimum(
                    1.0, ndi.gaussian_filter(mass, 1.5)
                )[loc_commit]
                drift_full[sl][loc_commit] = ndi.gaussian_filter(np.abs(h - coarse), 2.0)[
                    loc_commit
                ]
                loc_p[loc_f] = loc_p[loc_f] + n[loc_f] * h[loc_f][..., None]
            P[sl][loc_commit] = loc_p[loc_commit]
            active |= commit_mask
            remaining &= ~commit_mask

    if sl_coarse is not None:
        sl = sl_coarse
        k_loc, t_loc = k_work, t_work
        p_loc = P.copy()
        support = support_full
        drift = drift_full
    else:
        col_final = k_work & (ndi.distance_transform_edt(~t_work) <= 12)
        if not col_final.any():
            col_final = k_work
        local_valid = col_final | t_work
        rr, cc = np.nonzero(local_valid)
        sl = np.s_[
            max(0, int(rr.min()) - 2) : min(k_work.shape[0], int(rr.max()) + 3),
            max(0, int(cc.min()) - 2) : min(k_work.shape[1], int(cc.max()) + 3),
        ]
        k_loc, t_loc = col_final[sl], t_work[sl]
        p_loc = P[sl].copy()
        support = support_full[sl]
        drift = drift_full[sl]
    v_loc = k_loc | t_loc
    if not v_loc.all():
        ix = ndi.distance_transform_edt(~v_loc, return_distances=False, return_indices=True)
        p_loc[~v_loc] = p_loc[tuple(ix[:, ~v_loc])]
    n_loc, y_loc, x_loc = frame(p_loc, sigma=1.8)
    patch = Patch(sl, factors, p_loc, n_loc, y_loc, x_loc, k_loc, t_loc)
    h_final = adjust_with_pins(patch, np.zeros(t_loc.shape, dtype=np.float64), pins)
    distance = ndi.distance_transform_edt(~k_loc)
    dy, dx = np.gradient(patch.surface(h_final), axis=(0, 1))
    folded = (np.sum(np.cross(dy, dx) * patch.n, -1) <= 0) & t_loc
    attention = (
        0.43 * (1.0 - support)
        + 0.32 * np.tanh(drift / 2)
        + 0.25 * np.tanh(distance / 80)
    )
    attention[folded] = 1.0
    attention[~t_loc] = 0.0
    rim_fraction = float(rim_fracs[0]) if rim_fracs else 0.0
    bias = float(np.median(biases)) if biases else 0.0
    return Result(patch, h_final, attention, support, folded, bias, rim_fraction)


def repair(
    points, known, target, evidence: Volume | None = None, *, ct: Volume | None = None, pins=()
) -> Result:
    """High-level API. Handles enclosed holes, bridges, and open edges from M7, raw CT, or both."""
    if evidence is None and ct is None:
        raise ValueError("Provide an M7 volume, a raw CT volume, or both")
    if is_enclosed(known, target):
        patch = prepare(points, known, target)
        m7_p = sample(patch, evidence) if evidence is not None else None
        ct_p = sample(patch, ct) if ct is not None else None
        return solve(patch, m7_p, ct_profiles=ct_p, pins=pins)
    if overhang(known, target) <= 24:
        patch = prepare_open(points, known, target)
        m7_p = sample(patch, evidence) if evidence is not None else None
        ct_p = sample(patch, ct) if ct is not None else None
        return solve(patch, m7_p, ct_profiles=ct_p, pins=pins)
    return grow(points, known, target, evidence, ct=ct, pins=pins)
