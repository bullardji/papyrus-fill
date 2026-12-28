"""Small synthetic depth ramps and a real local Zarr v2 store. No network."""

from __future__ import annotations

import json

import numpy as np
import pytest
import tifffile
import zarr

from papyrus_fill.geometry import prepare
from papyrus_fill.volume import Volume


@pytest.fixture
def lattice():
    y, x = np.mgrid[-14:15, -16:17]
    q = np.stack([x * 5 + 95, y * 5 + 95, 151 + x * 0.0], -1).astype("f4")
    t = (np.abs(y) < 9) & (np.abs(x) < 10)
    return q, ~t, t


@pytest.fixture
def example(lattice):
    p, k, t = lattice
    patch = prepare(p, k, t)
    y, x = np.indices(patch.target.shape)
    bump = (
        4
        * np.exp(-0.5 * (((y - y.mean()) / 3.3) ** 2 + ((x - x.mean()) / 3.5) ** 2))
        * patch.target
    )
    z = np.arange(-120, 121)
    target = np.exp(-0.5 * ((z - bump[..., None]) / 1.55) ** 2)
    neighbor = np.exp(-0.5 * ((z - bump[..., None] - 15) / 1.4) ** 2)
    m = np.rint((target + neighbor * 0.55) * 248).astype("u1")
    return patch, bump, m


def zarr_array(path, a, chunks):
    kwargs = dict(shape=a.shape, dtype=a.dtype, chunks=chunks, mode="w")
    if int(zarr.__version__.split(".")[0]) >= 3:
        kwargs["zarr_format"] = 2
    v = zarr.open_array(str(path), **kwargs)
    v[:] = a


@pytest.fixture
def workspace(tmp_path, lattice):
    points, k, t = lattice
    folder = tmp_path / "input.tifxyz"
    folder.mkdir()
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(folder / (axis + ".tif"), np.where(k, points[..., i], -1).astype("f4"))
    (folder / "meta.json").write_text(
        json.dumps({"scale": [0.2, 0.2], "uuid": "original", "approved": True})
    )
    z, y, x = np.ogrid[:310, :200, :200]
    center = 151 - 4 * np.exp(-0.5 * (((y - 95) / 16.5) ** 2 + ((x - 95) / 17.5) ** 2))
    signal = np.rint(249 * np.exp(-0.5 * ((z - center) / 1.55) ** 2)).astype("u1")
    arr = tmp_path / "scores.zarr" / "0"
    zarr_array(arr, signal, (64, 64, 64))
    return folder, arr, tmp_path / "out"


@pytest.fixture
def volume(tmp_path):
    z, y, x = np.ogrid[:18, :20, :23]
    a = (x + 2 * y + 3 * z).astype("u1")
    arr = tmp_path / "map"
    zarr_array(arr, a, (8, 9, 11))
    return Volume(arr, tmp_path / "cache")
