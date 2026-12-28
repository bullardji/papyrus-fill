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
