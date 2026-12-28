"""Estimate a surface from sparse registered XYZ guides on a common UV grid.

A local thin-plate spline supplies coordinates only. Overlapping normal-ray
solves estimate the sheet from M7. The guides are exact constraints. Regions
outside a supported triangle are never extrapolated or auto-approved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.interpolate import RBFInterpolator
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, QhullError

from .geometry import frame
from .solver import Ridges, ct_bandpass, ct_sheet_anchor, estimate_slopes
from .volume import Volume

DEPTH = 96
BANDS = (40, 32, 23, 16, 12, 8, 6)


def domain(known, max_span=18):
    """Union of closed guide triangles with all sides <= max_span grid cells."""
    known = np.asarray(known, bool)
    if known.ndim != 2 or not math.isfinite(max_span) or not 1 <= max_span <= 128:
        raise ValueError("Expected a 2-D guide mask and maximum span of 1 to 128 cells")
    coords = np.argwhere(known)
    if len(coords) < 3:
        raise ValueError("Need at least three non-collinear guides")
    try:
        simplices = Delaunay(coords).simplices
    except QhullError as exc:
        raise ValueError("Guides must span at least two dimensions") from exc
    tri = coords[simplices]
    lengths = np.sum((tri - np.roll(tri, 1, axis=1)) ** 2, axis=2)
    out = np.zeros_like(known)
    for xyz in tri[np.max(lengths, axis=1) <= max_span**2]:
        (r0, c0), (r1, c1) = xyz.min(axis=0), xyz.max(axis=0) + 1
        y, x = np.ogrid[r0:r1, c0:c1]
        # scipy orients simplices counterclockwise in (row, column) coordinates.
        inside = np.ones((r1 - r0, c1 - c0), bool)
        for i in range(3):
            r, c = xyz[i]
            dr, dc = xyz[(i + 1) % 3] - xyz[i]
            inside &= dr * (x - c) >= dc * (y - r)
        out[r0:r1, c0:c1] |= inside
    return out


def _windows(n, width, overlap):
    if n <= width:
        yield slice(0, n), np.ones(n)
        return
    count = 1 + math.ceil((n - width) / (width - overlap))
    starts = np.rint(np.linspace(0, n - width, count)).astype(int)
    for i, a in enumerate(starts):
        weight = np.ones(width)
        if i:
            span = starts[i - 1] + width - a
            weight[:span] *= np.sin(np.pi / 2 * (np.arange(span) + 0.5) / span) ** 2
        if i + 1 < len(starts):
            span = a + width - starts[i + 1]
            weight[-span:] *= np.cos(np.pi / 2 * (np.arange(span) + 0.5) / span) ** 2
        yield slice(a, a + width), weight


def _tiles(shape, width, overlap):
    for i, (r, wr) in enumerate(_windows(shape[0], width, overlap)):
        cols = list(_windows(shape[1], width, overlap))
        for c, wc in cols if i % 2 == 0 else reversed(cols):
            yield (r, c), wr[:, None] * wc[None, :]


def _independent(x):
    return len(x) >= 3 and np.linalg.matrix_rank(x - x[0]) == 2


def initial_surface(points, known, area, max_span):
    """Blend local splines. No coordinates under the target mask are consulted."""
    rc = np.argwhere(known)
    xyz = points[known].astype(float)
    p = np.zeros(points.shape, dtype=float)
    norm = np.zeros(known.shape)
    for sl, weight in _tiles(known.shape, 96, 24):
        if not area[sl].any():
            continue
        a, b = sl
        margin = max_span * 2
        use = (
            (rc[:, 0] >= a.start - margin)
            & (rc[:, 0] < a.stop + margin)
            & (rc[:, 1] >= b.start - margin)
            & (rc[:, 1] < b.stop + margin)
        )
        x = rc[use]
        if not _independent(x):
            continue
        # Bound the coefficient solve on dense input with local neighborhoods.
        fit = RBFInterpolator(
            x, xyz[use], kernel="thin_plate_spline", neighbors=64 if len(x) > 1536 else None
        )
        sites = np.argwhere(area[sl])
        try:
            vals = fit(sites + [a.start, b.start])
        except np.linalg.LinAlgError as exc:
            raise ValueError("Ill-conditioned guide neighborhood. Check guide layout") from exc
        p[sl][area[sl]] += weight[area[sl], None] * vals
        norm[sl][area[sl]] += weight[area[sl]]
    if (norm[area] <= 0).any():
        raise ValueError("A requested region lacks nearby non-collinear guides")
    p[area] /= norm[area, None]
    p[known] = xyz
    return p


@dataclass
class Reconstruction:
    points: np.ndarray
    initial: np.ndarray
    target: np.ndarray
    solved: np.ndarray
    risk: np.ndarray
    support: np.ndarray
    disagreement: np.ndarray
    folded: np.ndarray
    tiles: int

    @property
    def missing(self):
        return self.target & ~self.solved


def _extend(p, valid):
    if valid.all():
        return p
    nearest = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return p[tuple(nearest)]


class GuideIntegrator:
    """Fit heights to measured slopes with a penalty on residual divergence.

    D is the oriented incidence matrix on valid rays, L = D.T @ D. Setting h
    to zero at sparse guides, minimize ||D h - g||² + tau ||L h - D.T g||².
    The second term includes the *guide rows* of L. Dropping these rows would
    just precondition the free Poisson system and leave its answer unchanged.
    Factor once and update the measured slope field g at each scale.
    """

    def __init__(self, fixed, free, tau=64.0):
        valid = fixed | free
        self.free = free
        self.valid = valid
        ids = np.full(valid.shape, -1, dtype=np.int32)
        ids[valid] = np.arange(valid.sum())
        u, v = [], []
        self.edges = []
        rows, cols = valid.shape
        for dr, dc in ((1, 0), (0, 1)):
            tail = np.s_[: rows - dr, : cols - dc]
            head = np.s_[dr:, dc:]
            ok = valid[tail] & valid[head]
            self.edges.append((tail, head, ok))
            u.append(ids[tail][ok])
            v.append(ids[head][ok])
        a, b = np.concatenate(u), np.concatenate(v)
        n = int(valid.sum())
        adj = sparse.csc_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
        adj = adj + adj.T
        laplace = sparse.diags(np.asarray(adj.sum(axis=1)).ravel()) - adj
        select = free[valid]
        self.op = (sparse.eye(n, format="csr")[select] + tau * laplace[select]).tocsr()
        self.normal = (self.op @ laplace[:, select]).tocsc()
        self.factor = splu(self.normal, permc_spec="MMD_AT_PLUS_A")

    def fit(self, dy, dx, anchor=None):
        b = np.zeros(self.valid.shape)
        for (tail, head, ok), slope in zip(self.edges, (dy, dx), strict=True):
            diff = slope[tail] * ok
            b[tail] -= diff
            b[head] += diff
        rhs = self.op @ b[self.valid]
        factor = self.factor
        if anchor is not None:
            values, mass = anchor
            wt = 0.04 * mass[self.free]
            rhs = rhs + wt * values[self.free]
            self.factor = None
            factor = splu(
                self.normal + sparse.diags(wt, format="csc"), permc_spec="MMD_AT_PLUS_A"
            )
        out = np.zeros_like(b)
        out[self.free] = factor.solve(rhs)
        return out


def _fit(profiles, ct_profiles, anchors, free, depth, tau, ct_weight=0.30):
    ct_b = ct_bandpass(ct_profiles) if ct_profiles is not None else None
    ridges = links = None
    bias = 0.0
    if profiles is not None:
        try:
            cand = Ridges.detect(profiles, depth)
            if free.flat[cand.cells].any():
                ridges = cand
                at = ridges.cells
                near = anchors.flat[at] & (np.abs(ridges.depth) < 4.0)
                bias = float(np.median(ridges.depth[near])) if near.sum() >= 3 else 0.0
                links = ridges.links(free.shape)
        except ValueError:
            ridges = None
    if links is None and ct_b is None:
        return None
    graph = GuideIntegrator(anchors, free, tau)
    h = np.zeros(free.shape)
    prior = h
    for i, band in enumerate(BANDS):
        slopes = estimate_slopes(
            links, h, bias, band, ct_band=ct_b, ct_weight=ct_weight if links is not None else 1.0
        )
        anchor = None
        if i == len(BANDS) - 1:
            if ridges is not None:
                anchor = ridges.near(h, bias, 2.5)
            elif ct_b is not None:
                anchor = ct_sheet_anchor(ct_b, anchors, h)
        h = 0.16 * h + 0.84 * graph.fit(*slopes, anchor=anchor)
        if i == len(BANDS) - 3:
            prior = h
    if ridges is not None:
        _, mass = ridges.near(h, bias, 2.5)
    else:
        _, mass = ct_sheet_anchor(ct_b, anchors, h)
    support = np.minimum(1.0, ndi.gaussian_filter(mass, 1.5))
    drift = ndi.gaussian_filter(np.abs(h - prior), 2.0)
    return h, support, drift


def _tile(p, known, area, volume, ct, up, depth, tau, ct_weight):
    """Each solve has its own free outer boundary and only observed guides as pins."""
    if not _independent(np.argwhere(known & area)):
        return None
    zoom = tuple(((n - 1) * up + 1) / n for n in area.shape)
    filled = _extend(p, area)
    fine = np.stack(
        [ndi.zoom(filled[..., i], zoom, order=3, mode="nearest") for i in range(3)], axis=-1
    )
    fine[::up, ::up] = filled
    valid = ndi.zoom(area.astype("f4"), zoom, order=1) > 0.9999
    pins = np.zeros_like(valid)
    pins[::up, ::up] = known & area
    labels, nlab = ndi.label(valid)
    fixed = np.bincount(labels[pins], minlength=nlab + 1)
    valid &= fixed[labels] >= 3
    pins &= valid
    free = valid & ~pins
    if not free.any():
        return None
    n, row_d, col_d = frame(fine)
    steps = np.arange(-depth, depth + 1)
    profiles = (
        volume.stack(fine, n, steps, block=20, mask=valid, out_dtype=np.uint8)
        if volume is not None
        else None
    )
    ct_profiles = None
    if ct is not None:
        offsets = [
            (dy * row_d + dx * col_d).astype("f4")
            for dy in (-1.25, 1.25)
            for dx in (-1.25, 1.25)
        ]
        ct_profiles = ct.stack(
            fine, n, steps, offsets=offsets, block=20, mask=valid, out_dtype=np.uint8
        )
    out = _fit(profiles, ct_profiles, pins, free, depth, tau, ct_weight=ct_weight)
    if out is None:
        return None
    h, support, drift = out
    take = np.s_[::up, ::up]
    delta = n[take] * h[take][..., None]
    return free[take], delta, support[take], drift[take]


def reconstruct(
    points,
    known,
    volume: Volume | None = None,
    *,
    ct: Volume | None = None,
    pitch,
    max_span=18,
    area=None,
    tile=60,
    depth=DEPTH,
    tau=64.0,
    ct_weight=0.30,
):
    """Interpolate scattered guides and integrate M7 and/or raw-CT slopes over bounded triangles.

    pitch is the nominal mesh step in level-0 voxels. area may restrict the
    output but cannot grow it beyond the guide network. Returns a proposal.
    """
    if volume is None and ct is None:
        raise ValueError("Provide an M7 volume, a raw CT volume, or both")
    ref_vol = volume if volume is not None else ct
    points = np.asarray(points)
    known = np.asarray(known, bool)
    if known.ndim != 2 or points.shape != (*known.shape, 3) or points.dtype.kind != "f":
        raise ValueError("Expected a floating XYZ grid and matching guide mask")
    if (
        not np.isfinite(points[known]).all()
        or (points[known] < 0).any()
        or (points[known] >= ref_vol.shape).any()
    ):
        raise ValueError("Guide coordinates must be finite and inside the volume")
    if not np.isfinite(pitch) or not 2 <= pitch <= 28:
        raise ValueError("Expected a mesh pitch of 2 to 28 voxels")
    if not 32 <= tile <= 112 or tile < 2 * max_span or not 24 <= depth <= 120:
        raise ValueError(
            "Use a tile 32 to 112 cells wide and at least twice max_span, and depth 24 to 120"
        )
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("The divergence weight must be finite and nonnegative")
    valid = domain(known, max_span)
    if area is not None:
        if np.shape(area) != known.shape:
            raise ValueError("Area and guide masks must align")
        valid &= np.asarray(area, bool) | known
    target = valid & ~known
    if not target.any():
        raise ValueError("No supported targets. Check guide spacing or increase --max-span")
    p = initial_surface(points, known, valid, max_span)
    up = max(1, round(float(pitch) / 6.5))
    wsum = np.zeros(known.shape)
    shift = np.zeros_like(p)
    second = np.zeros_like(wsum)
    support = np.zeros_like(wsum)
    drift = np.zeros_like(wsum)
    tiles = 0
    for sl, weight in _tiles(known.shape, tile, max(8, int(max_span))):
        if not target[sl].any():
            continue
        result = _tile(p[sl], known[sl], valid[sl], volume, ct, up, depth, tau, ct_weight)
        if result is None:
            continue
        solved, delta, mass, change = result
        w = weight * solved
        shift[sl] += w[..., None] * delta
        second[sl] += w * np.sum(delta**2, axis=-1)
        wsum[sl] += w
        support[sl] += w * mass
        drift[sl] += w * change
        tiles += 1
    solved = target & (wsum > 0)
    wsum[~solved] = 1.0
    shift /= wsum[..., None]
    disagreement = np.sqrt(np.maximum(0.0, second / wsum - np.sum(shift**2, axis=-1)))
    support /= wsum
    drift /= wsum
    q = np.full_like(points, -1.0)
    q[known] = points[known]
    proposal = p + shift
    solved &= (
        np.isfinite(proposal).all(-1)
        & (proposal >= 0).all(-1)
        & (proposal < ref_vol.shape).all(-1)
    )
    q[solved] = proposal[solved]
    dy, dx = np.gradient(_extend(proposal, valid), axis=(0, 1))
    n, _, _ = frame(_extend(p, valid), 0.8)
    folded = (np.sum(np.cross(dy, dx) * n, axis=-1) <= 0) & solved
    risk = (
        0.40 * (1.0 - support)
        + 0.25 * np.tanh(drift / 2.0)
        + 0.25 * np.tanh(disagreement / 3.0)
        + 0.10 * np.minimum(1.0, np.linalg.norm(shift, axis=-1) / depth)
    )
    risk[folded | (np.linalg.norm(shift, axis=-1) > depth - 5) | ~solved] = 1.0
    risk[~target] = 0.0
    p[~(valid | known)] = -1.0
    return Reconstruction(
        q, p.astype(points.dtype), target, solved, risk, support, disagreement, folded, tiles
    )
