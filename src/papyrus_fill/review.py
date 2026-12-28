"""Self-contained review files. No scripts, images or data loaded from the network."""

from __future__ import annotations

import json
import zlib
from base64 import b64encode
from pathlib import Path

import numpy as np

from .solver import DEPTH


def read_pins(path, patch):
    if path is None:
        return []
    obj = json.loads(Path(path).read_text())
    if (
        not isinstance(obj, dict)
        or obj.get("schema") != "papyrus-fill/pins-1"
        or obj.get("patch") != patch.fingerprint
    ):
        raise ValueError(
            "Pins belong to another grid. Use the same original mesh and selection"
        )
    raw = obj.get("pins")
    if not isinstance(raw, list) or len(raw) > 500:
        raise ValueError("Expected a list of up to 500 [row, column, depth] pins")
    for pin in raw:
        if not (
            isinstance(pin, list)
            and len(pin) == 3
            and all(type(x) is int for x in pin[:2])
            and type(pin[2]) in (int, float)
        ):
            raise ValueError("Malformed pin. Use the JSON exported by the review page")
        if any(coord % factor for coord, factor in zip(pin[:2], patch.factors)):
            raise ValueError("Pins must align to an output mesh vertex")
    return raw


def extract_ct(result, volume):
    """Aligned CT context ±32 voxels around the proposed depth on each ray."""
    patch = result.patch
    grid = patch.surface(result.height)
    return volume.stack(
        grid,
        patch.n,
        np.arange(-32, 33),
        mask=patch.known | patch.target,
        out_dtype=np.uint8,
    )


def encode(values, fmt):
    blob = np.asarray(values, dtype=fmt).tobytes()
    return b64encode(zlib.compress(blob, level=5)).decode("ascii")


def write_review(
    path,
    result,
    profiles,
    *,
    ct=None,
    views=None,
    pins=(),
    title="Local patch",
    issues=None,
    depth=DEPTH,
):
    patch = result.patch
    # Only embed scalar arrays and plain text. Escape markup even in a
    # user-supplied title, and never expose a filesystem path in the page.
    payload = {
        "title": title,
        "views": views,
        "shape": list(patch.target.shape),
        "origin": [int(s.start) for s in patch.box],
        "factors": list(patch.factors),
        "patch": patch.fingerprint,
        "depth": depth,
        "pins": pins,
        "stats": result.stats(),
        "issues": result.export_issues() if issues is None else issues,
        "m7": encode(profiles, "u1"),
        "ct": encode(ct, "u1") if ct is not None else None,
        "h": encode(result.height, "<f4"),
        "p": encode(patch.p, "<f4"),
        "n": encode(patch.n, "<f4"),
        "risk": encode(np.rint(result.attention * 255), "u1"),
        "region": encode(patch.known.astype("u1") + 2 * patch.target, "u1"),
    }
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    data = json.dumps(
        payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    Path(path).write_text(
        template.replace("/*__REVIEW_DATA__*/null", data), encoding="utf-8"
    )


def write_reconstruct_review(
    path,
    points,
    known,
    res,
    normal,
    profiles,
    *,
    ct=None,
    views=None,
    pins=(),
    spots=(),
    key="",
    title="Sparse surface",
    issues=(),
    depth=32,
):
    """Self-contained review page for sparse-guide surface reconstruction."""
    valid = known | res.solved
    weak = float(np.mean(res.support[res.solved] < 0.25)) if res.solved.any() else 1.0
    payload = {
        "title": title,
        "views": views,
        "shape": list(known.shape),
        "origin": [0, 0],
        "factors": [1, 1],
        "patch": key,
        "schema": "papyrus-fill/depth-guides-1",
        "keyField": "draft",
        "fileName": "corrections.json",
        "pinLimit": 36,
        "maxPins": 2000,
        "depth": depth,
        "pins": pins,
        "spots": [[int(r), int(c)] for r, c in spots],
        "stats": {
            "filled_vertices": int(res.solved.sum()),
            "weak_support_fraction": round(weak, 5),
            "largest_offset_vox": 0.0,
        },
        "issues": list(issues),
        "m7": encode(profiles, "u1"),
        "ct": encode(ct, "u1") if ct is not None else None,
        "h": encode(np.zeros(known.shape, dtype=np.float32), "<f4"),
        "p": encode(np.where(valid[..., None], points, 0.0), "<f4"),
        "n": encode(normal, "<f4"),
        "risk": encode(np.rint(np.clip(res.risk, 0.0, 1.0) * 255), "u1"),
        "region": encode(known.astype("u1") + 2 * res.solved.astype("u1"), "u1"),
    }
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    data = json.dumps(
        payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    Path(path).write_text(
        template.replace("/*__REVIEW_DATA__*/null", data), encoding="utf-8"
    )
