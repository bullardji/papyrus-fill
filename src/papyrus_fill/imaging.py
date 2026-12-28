"""Render registered CT along a mesh and intersect its triangles with an axial plane."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .geometry import frame, grid_pitch, unit


def as_png(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + b64encode(stream.getvalue()).decode("ascii")


def rasterize(p, valid, step=None):
    """Bilinear coordinates, roughly one texel per volume voxel in the sheet."""
    if not valid.all():
        ids = ndi.distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        p = p[tuple(ids)]
    if step is None:
        step = tuple(round(x) for x in grid_pitch(p, valid))
    shape = np.array([(d - 1) * s + 1 for d, s in zip(valid.shape, step)])
    if np.prod(shape) > 6_000_000:
        scale = np.sqrt(6_000_000 / np.prod(shape))
        shape = np.maximum(2, np.floor(shape * scale))
    zoom = shape / valid.shape
    xyz = ndi.zoom(p.astype("f4"), (*zoom, 1), order=1)
    keep = ndi.zoom(valid.astype("f4"), zoom, order=1) > 0.9999
    return xyz, keep


def texture(volume, points, valid, step=None):
    """Mean of three CT samples at -1, 0, +1 voxels and local contrast enhancement."""
    if not valid.all():
        ids = ndi.distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        points = points[tuple(ids)]
    n_coarse = frame(points.astype("f4"), 1.5)[0].astype("f4")
    xyz, mask = rasterize(points, valid, step)
    zoom = (xyz.shape[0] / n_coarse.shape[0], xyz.shape[1] / n_coarse.shape[1], 1.0)
    n = unit(ndi.zoom(n_coarse, zoom, order=1))
    steps = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    plans = [item for item in volume.plans(xyz, n, steps, block=64) if mask[item[0]].any()]
    volume.prefetch(plans)
    image = np.zeros(xyz.shape[:2], dtype=np.float32)
    for sl, lo, hi in plans:
        data = volume.region(lo, hi)
        rel = (xyz[sl] - lo).astype("f4")
        normal = n[sl].astype("f4")
        coords = rel[..., None, :] + normal[..., None, :] * steps[:, None]
        image[sl] = ndi.map_coordinates(
            data,
            np.moveaxis(coords, -1, 0),
            order=1,
            mode="nearest",
            output=np.float32,
        ).mean(-1)
    del xyz, n
    ndi.gaussian_filter(image, 0.65, output=image)
    out = image - 0.82 * ndi.gaussian_filter(image, 9.0)
    out[~mask] = np.nan
    return out


def contrast(a, lo=None, hi=None):
    if lo is None or hi is None:
        lo, hi = np.nanpercentile(a, [1.0, 99.0])
    values = np.clip((a - lo) * (255 / max(float(hi - lo), 1e-5)), 0, 255)
    return Image.fromarray(np.where(np.isfinite(a), values, 18).astype("u1"))


def cuts(points, valid, target, z):
    """Intersect valid mesh triangles with z. Return XY edges and a target flag."""
    h, w = valid.shape
    a = np.arange(h * w).reshape(h, w)[:-1, :-1].ravel()
    i = np.concatenate(
        [np.column_stack([a, a + 1, a + w + 1]), np.column_stack([a, a + w + 1, a + w])]
    )
    i = i[valid.ravel()[i].all(1)]
    pts = points.reshape(-1, 3)[i].astype(float)
    dz = pts[..., 2] - z
    active = (dz < 0).any(1) & (dz >= 0).any(1)
    pts, dz = pts[active], dz[active]
    other = np.roll(pts, -1, axis=1)
    crosses = (dz < 0) != (np.roll(dz, -1, axis=1) < 0)
    p = pts[crosses]
    step = other[crosses] - p
    xy = p[:, :2] + step[:, :2] * ((z - p[:, 2:3]) / step[:, 2:3])
    return xy.reshape(-1, 2, 2), target.ravel()[i[active]].any(1)


def axial_window(points, valid, target, margin=40):
    """An axial plane through the median target height in the scan's XYZ frame."""
    z = int(np.rint(np.median(points[target, 2])))
    lines, selected = cuts(points, valid, target, z)
    pts = lines[selected].reshape(-1, 2)
    if not len(pts):
        pts = points[target, :2]
    low, high = pts.min(0), pts.max(0)
    center = (low + high) / 2
    size = np.maximum(np.ceil(high - low + 2 * margin), 144).astype(int)
    return z, np.floor(center - (size - 1) * 0.5).astype(int), size


def axial_ct(volume, z, low, size):
    lo = np.maximum(0, low)
    hi = np.minimum(volume.shape[:2] - 1, low + size - 1)
    if (hi < lo).any() or np.prod(hi - lo + 1) > 12_000_000:
        raise ValueError("XY inspection window is outside the scan or too large")
    raw = volume.region(np.r_[lo, z], np.r_[hi, z])[..., 0].T.astype("f4")
    return contrast(raw), lo


def trace_overlay(
    image,
    origin,
    lines,
    selected,
    *,
    color="#65ffd1",
    factor=2,
    thickness=2,
    context=True,
):
    """Leave the CT in XY orientation, X right and Y down. Pixels centered on integers."""
    out = image.convert("RGB")
    out = out.resize(
        (out.width * factor, out.height * factor), Image.Resampling.BILINEAR
    )
    g = ImageDraw.Draw(out)
    for keep, shade in [(~selected, "#a2bdd8"), (selected, color)]:
        if shade == "#a2bdd8" and not context:
            continue
        paths = (
            np.rint((lines[keep] - origin + 0.5) * factor - 0.5)
            .astype("i4")
            .reshape(-1, 4)
        )
        for line in paths:
            g.line(tuple(map(int, line)), fill=shade, width=thickness)
    return out


def views_grid(volume, points, known, target):
    """Views of any grid with known and target masks. No reference enters these images."""
    valid = known | target
    flat = contrast(texture(volume, points, valid))
    z, low, size = axial_window(points, valid, target)
    xy, origin = axial_ct(volume, z, low, size)
    lines, selected = cuts(points, valid, target, z)
    overlay = trace_overlay(xy, origin, lines, selected)
    return {
        "flat": as_png(flat),
        "xy": as_png(overlay),
        "z": z,
        "x": int(origin[0]),
        "y": int(origin[1]),
    }


def views(volume, points, patch):
    """Views of the actual output grid. No reference surface enters these images."""
    return views_grid(
        volume, points[patch.box], patch.known[patch.source], patch.target[patch.source]
    )
