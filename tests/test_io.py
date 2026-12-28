import json

import numpy as np
import pytest
import tifffile
from PIL import Image

from papyrus_fill.cli import main
from papyrus_fill.geometry import prepare
from papyrus_fill.mesh import Mesh, binary_mask, select
from papyrus_fill.review import read_pins
from papyrus_fill.solver import repair
from papyrus_fill.volume import Volume


def test_local_repair_and_review(workspace):
    folder, arr, out = workspace
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    f = ["repair", str(folder), "--m7", str(arr), "--ct", str(arr), "--out", str(out)]
    assert main(f) == 0
    orig = Mesh.read(folder)
    mesh = Mesh.read(out / "draft.tifxyz")
    assert mesh.valid.all()
    assert mesh.scale == orig.scale
    assert np.array_equal(orig.points[orig.valid], mesh.points[orig.valid])
    assert abs(mesh.points[14, 16, 2] - 147) < 0.6
    meta = json.loads((out / "draft.tifxyz/meta.json").read_text())
    assert meta["uuid"] != "original" and "approved" not in meta
    assert meta["bbox"] == [mesh.points.min((0, 1)).tolist(), mesh.points.max((0, 1)).tolist()]
    assert before == {p.name: p.read_bytes() for p in folder.iterdir()}
    assert main(f) == 2
    page = (out / "review.html").read_text()
    assert "/*__REVIEW_DATA__*/" not in page
    assert "data:image/png;base64," in page
    assert str(folder) not in page
    report = json.loads((out / "report.json").read_text())
    assert report["review_required"] and not report["holds"]
    payload = {
        "schema": "papyrus-fill/pins-1",
        "patch": report["patch"],
        "pins": [[12, 13, 5.5]],
    }
    pins = out / "pins.json"
    pins.write_text(json.dumps(payload))
    again = out.parent / "pinned"
    assert main([*f[:-1], str(again), "--pins", str(pins)]) == 0
    q = Mesh.read(again / "draft.tifxyz").points
    patch = prepare(orig.points, orig.valid, ~orig.valid)
    assert abs(q[patch.box][12, 13, 2] - 145.5) < 1e-3
    payload["patch"] = "not-this-surface"
    pins.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="another grid"):
        read_pins(pins, patch)


def test_mask_requires_intent(tmp_path, lattice):
    p, k, t = lattice
    path = tmp_path / "mask.png"
    Image.fromarray(t.astype("u1") * 255).save(path)
    valid = np.ones_like(k)
    with pytest.raises(ValueError, match="--replace"):
        select(valid, mask=path)
    assert np.array_equal(select(valid, mask=path, replace=True), t)
    with pytest.raises(ValueError):
        binary_mask(path, (123, 123))


def test_invalid_mesh_mask(workspace):
    d, _, _ = workspace
    m = Mesh.read(d)
    tifffile.imwrite(d / "mask.tif", np.ones(m.valid.shape, "u1"))
    with pytest.raises(ValueError, match="disagrees"):
        Mesh.read(d)


def test_failed_call_leaves_no_partial_output(workspace):
    d, arr, out = workspace
    assert main(["repair", str(d), "--m7", str(arr), "--out", str(out), "--hole", "6"]) == 2
    assert not out.exists()
    assert main(["repair", str(d), "--m7", str(arr), "--out", str(d / "forbidden")]) == 2
    assert not (d / "forbidden").exists()


def test_sparse_support_withholds_mesh(workspace):
    import zarr

    folder, arr, out = workspace
    a = zarr.open_array(str(arr), mode="r+")
    a[145:157, 48:141, 44:145] = 0
    a[150:153, 93:98, 93:98] = 250
    f = ["repair", str(folder), "--m7", str(arr), "--out", str(out)]
    assert main(f) == 3
    assert not list(out.glob("*.tifxyz"))
    assert (out / "review.html").exists()
    assert main([*f[:-1], str(out.parent / "flag"), "--export-flagged"]) == 0
    assert (out.parent / "flag/flagged.tifxyz").exists()


def test_volume_axis_order_and_chunk_seams(volume):
    block = volume.region(np.array([9, 7, 6]), np.array([22, 19, 17]))
    x, y, z = np.ogrid[9:23, 7:20, 6:18]
    assert np.array_equal(block, x + 2 * y + 3 * z)
    pos = np.array([[[9.5, 8.5, 8.0], [12.25, 10.0, 7.1]]])
    n = np.zeros_like(pos)
    n[..., 0] = 1
    q = volume.stack(pos, n, [-1, 0, 1])
    np.testing.assert_allclose(q, (pos @ [1, 2, 3])[..., None] + np.arange(-1, 2), atol=0.0001)
    with pytest.raises(ValueError):
        volume.region(np.array([-1, 0, 0]), np.array([4, 4, 4]))


def test_api_does_not_use_redrawn_cells(workspace):
    d, arr, out = workspace
    m = Mesh.read(d)
    vol = Volume(arr, out)
    args = (m.valid, ~m.valid, vol)
    h = repair(m.points, *args).height
    m.points[~m.valid] = np.nan
    np.testing.assert_array_equal(h, repair(m.points, *args).height)
