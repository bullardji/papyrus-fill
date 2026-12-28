import numpy as np
import pytest

from papyrus_fill.geometry import adjust_with_pins, prepare
from papyrus_fill.mesh import enclosed, holes, select
from papyrus_fill.solver import solve


def test_smooth_bump_beats_plate(lattice, example):
    points, k, t = lattice
    patch, reference, m = example
    result = solve(patch, m)
    q = result.apply(points)
    assert np.array_equal(q[k], points[k])
    mask = patch.target
    assert np.abs(result.height - reference)[mask].mean() < 0.25
    assert result.height[mask].max() > 3.3
    assert abs(result.bias) < 0.1
    assert result.export_issues() == []
    assert np.all(result.attention[~mask] == 0)
    assert result.stats()["filled_vertices"] == int(t.sum())


@pytest.mark.parametrize("poison", [np.nan, 1e19, -1.0])
def test_hidden_coordinates_do_not_leak(lattice, example, poison):
    points, k, t = lattice
    patch, _, m = example
    points[t] = poison
    alt = prepare(points, k, t)
    assert np.array_equal(alt.p, patch.p)
    assert patch.fingerprint == alt.fingerprint
    assert np.array_equal(solve(alt, m).height, solve(patch, m).height)


def test_interior_only(lattice):
    p, k, t = lattice
    k[:2] = False
    assert np.array_equal(enclosed(k) > 0, t)
    assert np.array_equal(select(k), t)
    k[-4, -4] = False
    assert len(list(holes(k))) == 2
    with pytest.raises(ValueError, match="2 holes"):
        select(k)
    with pytest.raises(ValueError, match="No hole"):
        select(k, hole=3)
    t[:7, 10] = True
    with pytest.raises(ValueError, match="two-cell rim"):
        prepare(p, k & ~t, t)


def test_non_rectangular_gap(lattice):
    p, k, t = lattice
    t[13:19, 9:22] = False
    patch = prepare(p, ~t, t)
    np.testing.assert_allclose(patch.p, p[patch.box], rtol=0, atol=2e-8)
    k = ~t
    k[5, 10] = False
    with pytest.raises(ValueError, match="Missing anchors"):
        prepare(p, k, t)
    with pytest.raises(ValueError, match="disjoint"):
        prepare(p, k | t, t)


def test_coarse_grid_reinsertion(lattice):
    p, k, t = lattice
    p *= 4
    g = prepare(p, k, t)
    assert g.factors == (4, 4)
    assert np.array_equal(g.target[g.source], t[g.box])
    assert np.array_equal(g.p[g.source][k[g.box]], p[g.box][k[g.box]])
    z = adjust_with_pins(g, np.zeros(g.target.shape), [(24, 24, 4.5)])
    assert np.max(np.abs(z[~g.target])) == 0
    out = g.apply(p, z)
    assert np.array_equal(out[k], p[k])
    assert abs(out[g.box][6, 6, 2] - p[g.box][6, 6, 2] + 4.5) < 1e-4


def test_pin_values_and_validation(example):
    patch, _, m = example
    g = solve(patch, m, pins=[(11, 12, -4.5), (18, 19, 3.25)])
    assert np.isclose(g.height[11, 12], -4.5)
    assert np.isclose(g.height[18, 19], 3.25)
    for bad in [[(0, 0, 1)], [(12, 14, 117)], [(12, 14, 0), (12, 14, 2)], [(14, 16, np.nan)]]:
        with pytest.raises(ValueError):
            adjust_with_pins(patch, g.height, bad)


def test_no_evidence_and_rim_only(example):
    patch, _, m = example
    with pytest.raises(ValueError, match="Insufficient"):
        solve(patch, m * 0)
    m[patch.target] = 0
    with pytest.raises(ValueError, match="No usable"):
        solve(patch, m)
    with pytest.raises(ValueError, match="uint8"):
        solve(patch, m.astype("f4"))


def test_export_holds(example):
    patch, _, m = example
    result = solve(patch, m)
    result.support[:] = 0
    result.rim_fraction = 0.03
    result.folded[15, 15] = True
    result.height[15, 15] = 121.0
    assert len(result.export_issues()) == 4


def test_pure_raw_ct_and_hybrid_solve(tmp_path):
    from conftest import zarr_array

    from papyrus_fill.solver import repair
    from papyrus_fill.volume import Volume

    # Multi-layer synthetic raw CT stack (3 bright papyrus wraps separated by 12 vx)
    h, w = 24, 48
    y, x = np.mgrid[:h, :w]
    xs = 30.0 + x * 5.0
    ys = 30.0 + y * 5.0
    zs = 140.0 + 14.0 * np.sin((xs - 30.0) / 70.0)
    gt = np.stack([xs, ys, zs], axis=-1).astype(np.float32)

    nz, ny, nx = 280, 180, 300
    zg = np.arange(nz, dtype=np.float32)[:, None, None]
    xg = np.arange(nx, dtype=np.float32)[None, None, :]
    sheet = 140.0 + 14.0 * np.sin((xg - 30.0) / 70.0)
    ct = np.full((nz, ny, nx), 60.0, dtype=np.float32)
    for shift in (-24.0, -12.0, 0.0, 12.0, 24.0):
        ct += 150.0 * np.exp(-0.5 * ((zg - (sheet + shift)) / 1.8) ** 2)
    ct_arr = np.clip(np.rint(ct), 0, 255).astype(np.uint8)
    ct_path = tmp_path / "ct.zarr"
    zarr_array(ct_path, ct_arr, chunks=(64, 64, 64))

    known = np.zeros((h, w), dtype=bool)
    known[:, :14] = True
    target = ~known
    pts = np.where(known[..., None], gt, -1.0).astype(np.float32)
    ct_vol = Volume(ct_path, tmp_path / "cache")

    # 100% M7-free pure raw-CT open-edge extension
    res = repair(pts, known, target, evidence=None, ct=ct_vol)
    q = res.apply(pts)
    assert np.array_equal(q[known], pts[known])
    err = np.abs(q[target, 2] - gt[target, 2]).mean()
    assert err < 1.2


def test_open_boundary_extension_and_bridges(tmp_path):
    from conftest import zarr_array

    from papyrus_fill.solver import repair
    from papyrus_fill.volume import Volume

    # Curved cylindrical sheet in a synthetic 3D volume (z = 150 + 18 * sin(x / 75))
    h, w = 24, 52
    y, x = np.mgrid[:h, :w]
    xs = 30.0 + x * 5.0
    ys = 30.0 + y * 5.0
    zs = 150.0 + 18.0 * np.sin((xs - 30.0) / 75.0)
    gt = np.stack([xs, ys, zs], axis=-1).astype("f4")

    zz, yy, xx = np.ogrid[:310, :180, :320]
    surf_z = 150.0 + 18.0 * np.sin((xx - 30.0) / 75.0)
    sig = np.broadcast_to(
        np.rint(248.0 * np.exp(-0.5 * ((zz - surf_z) / 1.55) ** 2)).astype("u1"),
        (310, 180, 320),
    )
    arr = tmp_path / "open.zarr" / "0"
    zarr_array(arr, sig, (64, 64, 64))
    vol = Volume(arr, tmp_path / "cache")

    # 1. One-sided cantilever extension (overhang = 34 > 24 -> marching grow)
    k_side = np.zeros((h, w), bool)
    k_side[:, :14] = True
    t_side = np.zeros((h, w), bool)
    t_side[:, 14:48] = True
    pts = np.where(k_side[..., None], gt, -1.0).astype("f4")
    res_side = repair(pts, k_side, t_side, vol)
    q_side = res_side.apply(pts)
    assert np.array_equal(q_side[k_side], gt[k_side])
    assert np.abs(q_side[t_side, 2] - gt[t_side, 2]).mean() < 1.0

    # 2. Two-sided bridge with open top/bottom edges (between, overhang = 0 -> direct MixedPoisson)
    k_bet = np.zeros((h, w), bool)
    k_bet[:, :10] = True
    k_bet[:, 42:] = True
    t_bet = ~k_bet
    pts2 = np.where(k_bet[..., None], gt, -1.0).astype("f4")
    res_bet = repair(pts2, k_bet, t_bet, vol)
    q_bet = res_bet.apply(pts2)
    assert np.array_equal(q_bet[k_bet], gt[k_bet])
    assert np.abs(q_bet[t_bet, 2] - gt[t_bet, 2]).mean() < 0.6


def test_coarse_pitch_grow_and_extend_cli(tmp_path):
    from conftest import zarr_array

    from papyrus_fill.cli import main
    from papyrus_fill.mesh import Mesh
    from papyrus_fill.solver import grow
    from papyrus_fill.volume import Volume

    # Coarse VC3D scale=0.05 (pitch=20 vx/cell) curved sheet
    h, w = 16, 14
    y, x = np.mgrid[:h, :w]
    xs = 30.0 + x * 20.0
    ys = 30.0 + y * 20.0
    zs = 140.0 + 14.0 * np.sin((ys - 30.0) / 90.0)
    gt = np.stack([xs, ys, zs], axis=-1).astype("f4")

    zz, yy, xx = np.ogrid[:280, :360, :320]
    surf_z = 140.0 + 14.0 * np.sin((yy - 30.0) / 90.0)
    sig = np.broadcast_to(
        np.rint(248.0 * np.exp(-0.5 * ((zz - surf_z) / 1.55) ** 2)).astype("u1"),
        (280, 360, 320),
    )
    arr = tmp_path / "coarse.zarr" / "0"
    zarr_array(arr, sig, (64, 64, 64))
    vol = Volume(arr, tmp_path / "cache")

    # 1. Disconnected up + down extension on coarse pitch=20 triggers (3, 3) subdivision
    sub = Mesh(gt[5:11].copy(), [0.05, 0.05], np.ones((6, w), bool))
    padded, target = sub.pad(up=5, down=5)
    assert padded.valid.shape == (h, w)
    assert target[:5].all() and target[11:].all() and not target[5:11].any()
    res = grow(padded.points, padded.valid, target, vol)
    assert res.patch.factors == (3, 3)
    q = res.apply(padded.points)
    assert np.array_equal(q[5:11], gt[5:11])
    assert np.abs(q[target, 2] - gt[target, 2]).mean() < 1.2

    # 2. End-to-end `papyrus-fill extend` CLI writes a valid extended tifxyz + review.html
    in_dir = tmp_path / "in.tifxyz"
    sub.write_copy(in_dir, sub.points, np.zeros_like(sub.valid))
    out_dir = tmp_path / "ext_out"
    rc = main(
        [
            "extend",
            str(in_dir),
            "--up",
            "5",
            "--m7",
            str(arr),
            "--out",
            str(out_dir),
            "--cache",
            str(tmp_path / "cache"),
        ]
    )
    assert rc == 0
    out_mesh = Mesh.read(out_dir / "draft.tifxyz")
    assert out_mesh.valid.shape == (11, w)
    assert out_mesh.valid.all()
    assert np.array_equal(out_mesh.points[5:], gt[5:11])
    assert np.abs(out_mesh.points[:5, :, 2] - gt[:5, :, 2]).mean() < 1.2
    assert (out_dir / "review.html").exists()
    assert (out_dir / "report.json").exists()
