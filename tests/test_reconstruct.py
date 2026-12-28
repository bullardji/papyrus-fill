import json

import numpy as np
import pytest
import tifffile
from conftest import zarr_array

from papyrus_fill.checkpoints import correct, fingerprint, read_corrections, suggest
from papyrus_fill.cli import main
from papyrus_fill.mesh import Mesh
from papyrus_fill.reconstruct import domain, reconstruct
from papyrus_fill.volume import Volume


def _curved_scene(tmp_path):
    """Curved sheet with a bump in a 3D Zarr volume and sparse step-8 guides."""
    h, w = 25, 25
    pitch = 8.0
    yy, xx = np.mgrid[:h, :w]
    xs = 24.0 + xx * pitch
    ys = 24.0 + yy * pitch
    zs = 120.0 + 10.0 * np.exp(-((yy - 12.0) ** 2 + (xx - 12.0) ** 2) / (2.0 * 4.5**2))
    gt = np.stack([xs, ys, zs], axis=-1).astype(np.float32)

    # Sparse guides on a step-8 grid (16 guides out of 625 vertices = 2.6%)
    known = np.zeros((h, w), dtype=bool)
    known[::8, ::8] = True
    sparse = np.where(known[..., None], gt, -1.0).astype(np.float32)

    # Build a synthetic M7 Zarr array (Z, Y, X) with a sharp ridge along gt
    nz, ny, nx = 240, 240, 240
    z_grid = np.arange(nz, dtype=np.float32)[:, None, None]
    y_grid = np.arange(ny, dtype=np.float32)[None, :, None]
    x_grid = np.arange(nx, dtype=np.float32)[None, None, :]
    sheet_z = 120.0 + 10.0 * np.exp(
        -(((y_grid - 24.0) / pitch - 12.0) ** 2 + ((x_grid - 24.0) / pitch - 12.0) ** 2)
        / (2.0 * 4.5**2)
    )
    arr = np.rint(240.0 * np.exp(-0.5 * ((z_grid - sheet_z) / 1.4) ** 2)).astype(np.uint8)
    zpath = tmp_path / "m7.zarr"
    zarr_array(zpath, arr, chunks=(64, 64, 64))
    return gt, sparse, known, zpath, pitch


def test_reconstruct_beats_initial_and_preserves_guides(tmp_path):
    gt, sparse, known, zpath, pitch = _curved_scene(tmp_path)
    vol = Volume(zpath, tmp_path / "cache")
    res = reconstruct(sparse, known, vol, pitch=pitch, max_span=12, tile=32, depth=32)

    assert res.solved.all() or np.array_equal(res.solved, res.target)
    assert res.missing.sum() == 0
    assert res.folded.sum() == 0
    assert np.array_equal(res.points[known], sparse[known])

    init_err = np.abs(res.initial[res.solved, 2] - gt[res.solved, 2]).mean()
    rec_err = np.abs(res.points[res.solved, 2] - gt[res.solved, 2]).mean()
    assert rec_err < 0.6
    assert rec_err < init_err * 0.25

    # Hidden non-guide coordinates must never leak
    poisoned = sparse.copy()
    poisoned[~known] = np.nan
    res2 = reconstruct(poisoned, known, vol, pitch=pitch, max_span=12, tile=32, depth=32)
    np.testing.assert_array_equal(res2.points, res.points)


def test_domain_rejects_long_edges_and_collinear():
    known = np.zeros((30, 30), dtype=bool)
    known[0, [0, 10, 20]] = True
    with pytest.raises(ValueError, match="two dimensions"):
        domain(known, max_span=12)

    known = np.zeros((40, 40), dtype=bool)
    known[2, 2] = known[2, 8] = known[8, 2] = known[8, 8] = True
    known[35, 35] = True  # isolated far guide > max_span away
    dom = domain(known, max_span=10)
    assert dom[5, 5]
    assert not dom[25, 25]


def test_checkpoints_suggest_correct_and_validation(tmp_path):
    gt, sparse, known, zpath, pitch = _curved_scene(tmp_path)
    vol = Volume(zpath, tmp_path / "cache")
    res = reconstruct(sparse, known, vol, pitch=pitch, max_span=12, tile=32, depth=32)

    spots = suggest(known, res.solved, res.risk, limit=5, separation=5)
    assert len(spots) == 5
    for i, (r1, c1) in enumerate(spots):
        assert res.solved[r1, c1]
        for r2, c2 in spots[i + 1 :]:
            assert (r1 - r2) ** 2 + (c1 - c2) ** 2 >= 25

    key = fingerprint(res.points, known, res.solved)
    r0, c0 = spots[0]
    corrected = correct(res.points, known, res.solved, [[r0, c0, 4.0]], radius=8)
    assert np.array_equal(corrected[known], res.points[known])
    assert abs(np.linalg.norm(corrected[r0, c0] - res.points[r0, c0]) - 4.0) < 1e-4

    # Invalid pins must fail loudly
    for bad in [[[0, 0, 1.0]], [[r0, c0, 40.0]], [[r0, c0, 1.0], [r0, c0, 2.0]]]:
        with pytest.raises(ValueError):
            correct(res.points, known, res.solved, bad)

    # Schema and draft key mismatch rejected
    pfile = tmp_path / "corr.json"
    pfile.write_text(json.dumps({"schema": "papyrus-fill/depth-guides-1", "draft": "wrong", "pins": []}))
    with pytest.raises(ValueError, match="different surface"):
        read_corrections(pfile, key)


def test_cli_reconstruct_and_corrections_roundtrip(tmp_path):
    gt, sparse, known, zpath, pitch = _curved_scene(tmp_path)
    mesh_dir = tmp_path / "sparse.tifxyz"
    mesh_dir.mkdir()
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(mesh_dir / f"{axis}.tif", sparse[..., i])
    (mesh_dir / "meta.json").write_text(
        json.dumps({"scale": [1.0 / pitch, 1.0 / pitch], "uuid": "sparse-orig"})
    )
    before = {p.name: p.read_bytes() for p in mesh_dir.iterdir()}

    out1 = tmp_path / "run1"
    rc = main(
        [
            "reconstruct",
            str(mesh_dir),
            "--m7",
            str(zpath),
            "--ct",
            str(zpath),
            "--max-span",
            "12",
            "--suggest",
            "6",
            "--cache",
            str(tmp_path / "cache"),
            "--out",
            str(out1),
        ]
    )
    assert rc == 0
    assert before == {p.name: p.read_bytes() for p in mesh_dir.iterdir()}

    draft = Mesh.read(out1 / "draft.tifxyz")
    assert np.array_equal(draft.points[known], sparse[known])
    assert np.abs(draft.points[draft.valid, 2] - gt[draft.valid, 2]).mean() < 0.6

    page = (out1 / "review.html").read_text()
    assert "/*__REVIEW_DATA__*/" not in page
    assert "papyrus-fill/depth-guides-1" in page
    assert "data:image/png;base64," in page

    report = json.loads((out1 / "report.json").read_text())
    assert report["mode"] == "reconstruct"
    assert report["guides"] == int(known.sum())
    assert len(report["suggested_checkpoints"]) == 6

    # Round-trip a depth correction through CLI
    r0, c0 = report["suggested_checkpoints"][0]
    cpath = tmp_path / "corrections.json"
    cpath.write_text(
        json.dumps(
            {
                "schema": "papyrus-fill/depth-guides-1",
                "draft": report["draft"],
                "pins": [[r0, c0, 3.5]],
            }
        )
    )
    out2 = tmp_path / "run2"
    rc2 = main(
        [
            "reconstruct",
            str(mesh_dir),
            "--m7",
            str(zpath),
            "--max-span",
            "12",
            "--corrections",
            str(cpath),
            "--no-review",
            "--cache",
            str(tmp_path / "cache"),
            "--out",
            str(out2),
        ]
    )
    assert rc2 == 0
    draft2 = Mesh.read(out2 / "draft.tifxyz")
    assert np.array_equal(draft2.points[known], sparse[known])
    assert abs(np.linalg.norm(draft2.points[r0, c0] - draft.points[r0, c0]) - 3.5) < 1e-3
