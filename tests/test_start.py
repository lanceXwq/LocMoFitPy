"""Starting values from the data (as LocMoFit.jl's test/runtests.jl, "starting values from the data"; its derivations/derivations.qmd, Starting values from the data): noise-free points with isotropic precisions, so that the expected values follow from the geometry, also in 2D seen from the side; the two scores against loops over the derivation's formulas; `fit_problem`'s handling of given, frozen and tied values; and the estimate against LocMoFit.jl's on the tutorial data."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from common import direction, minrot, pseudo, rotation, tutorial

import locmofitpy as lm
from locmofitpy import start
from locmofitpy.start import estimate_start
from locmofitpy.unit_models import unit_cap, unit_ring

N_AXIS = direction(0.4, 1.1)
C = np.array([3.0, -2.0, 5.0])
R = rotation(0.4, 1.1)  # turns z to N_AXIS


def axis_of(e, k=""):
    return direction(e[f"theta{k}"], e[f"phi{k}"])


def ring_points():
    return (R @ (40 * unit_ring(np.float64, 120)).T).T + C


def two_rings():
    """Two coaxial rings far apart compared with their radius (r = 35, d = 65 nm), along the coarse candidate axis 30 (29 from 0), and that axis."""
    a = start.hemisphere(start.START_COARSE)[:, 29]
    Ra = minrot(a)
    unit = (Ra @ (35 * unit_ring(np.float64, 60)).T).T
    return np.vstack([unit + (C - 32.5 * a), unit + (C + 32.5 * a)]), a


def scattered():
    """Scattered localizations, two clusters along z, with unequal precisions (40, 3)."""
    locs = np.array(
        [
            [
                10 * pseudo(d, i)
                + (30 * np.sign(pseudo(9, i)) if d == 3 else 0)
                for d in (1, 2, 3)
            ]
            for i in range(1, 41)
        ]
    )
    precs = np.array(
        [[2 + abs(pseudo(d + 20, i)) for d in (1, 2, 3)] for i in range(1, 41)]
    )
    return locs, precs


def test_ring():
    # its center is the mean, its axis the eigenvector with the smallest eigenvalue, its radius every point's distance from the axis
    ring = ring_points()
    e = estimate_start(lm.Ring(), ring, np.full(ring.shape, 2.0))
    assert [e["x"], e["y"], e["z"]] == pytest.approx(C)
    assert e["r"] == pytest.approx(40)
    assert axis_of(e) == pytest.approx(N_AXIS)


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_cap(alpha):
    # each point with its mirror image through the axis: the axis is exact and the apex lies on it; flat, the apex is the center and s² is the true s² less half the summed precision variance (here 3·1²), since the mean squared distance from the apex is 2s²
    U = unit_cap(np.float64, 400)
    U = np.vstack([U, np.column_stack([-U[:, :2], U[:, 2]])])
    local = np.asarray(
        lm.SphericalCap().local_points(U, {"s": 30.0, "alpha": alpha})
    )
    cap = (R @ local.T).T + C
    e = estimate_start(lm.SphericalCap(), cap, np.ones(cap.shape))
    assert axis_of(e) == pytest.approx(N_AXIS)  # κ′ ≥ 0, as the true cap's
    apex = np.array([e["x"], e["y"], e["z"]])
    assert np.linalg.norm(np.cross(apex - C, N_AXIS)) < 1e-9
    if alpha == 0:
        assert apex == pytest.approx(C)
        assert e["s"] == pytest.approx(math.sqrt(30**2 - 3 / 2))
        assert abs(e["alpha"]) < 1e-9


def test_scores():
    # the two scores against loops over the derivation's formulas, on the lower group along one axis
    locs, precs = scattered()
    f = start.site_frame(locs, precs)
    m = np.array([0.2, -0.1, 1.0])
    m /= np.linalg.norm(m)
    t = start.AxisTerms(f, m[:, None])
    s = start.sorted_terms(f, t)
    nlow = int(t.nlow[0])
    low = (np.arange(len(f.c)) < nlow)[:, None]
    G = t.order[:nlow, 0]
    w = np.array([f.rel[i] @ m for i in G])
    rho = np.array(
        [math.sqrt(f.rel[i] @ f.rel[i] - (f.rel[i] @ m) ** 2) for i in G]
    )
    along = np.array([np.sum(f.var[i] * m**2) for i in G])
    across = np.array(
        [(np.sum(f.var[i]) - a) / 2 for i, a in zip(G, along, strict=True)]
    )
    cw = f.c[G]

    def mean_w(x):
        return np.sum(cw * x) / np.sum(cw)

    ring = np.sum(
        cw * ((rho - mean_w(rho)) ** 2 + (w - mean_w(w)) ** 2 - across - along)
    )
    assert start.part_scores(lm.Ring(), s, low)[0] == pytest.approx(ring)
    A = np.sqrt(cw)[:, None] * np.column_stack([np.ones(len(G)), rho**2])
    ab = np.linalg.lstsq(A, np.sqrt(cw) * w, rcond=None)[0]
    cap = np.sum(cw * ((w - ab[0] - ab[1] * rho**2) ** 2 - along))
    assert start.part_scores(lm.SphericalCap(), s, low)[0] == pytest.approx(
        cap
    )


def test_two_rings():
    # along a coarse candidate axis, both groups are circles around it, so its score is the lowest and the search returns it exactly, and each ring's start is exact
    two, a = two_rings()
    e = estimate_start(lm.DoubleRing(), two, np.full(two.shape, 2.0))
    assert axis_of(e, 1) == pytest.approx(a)
    assert [e["x1"], e["y1"], e["z1"]] == pytest.approx(C - 32.5 * a)
    assert e["r1"] == pytest.approx(35) and e["r2"] == pytest.approx(35)
    assert e["z2"] == pytest.approx(65) and abs(e["omega2"]) < 1e-12


def test_fit_problem():
    # given values are kept, held ones not given keep their defaults, a tie's target follows its source, and the rest is estimated
    two, a = two_rings()
    precs = np.full(two.shape, 2.0)
    p, u = lm.fit_problem(
        lm.DoubleRing(),
        two,
        precs,
        params={
            "r1": lm.ParamToFit(50.0),
            "z1": lm.ParamToFit(lm.Fixed()),
            "r2": lm.ParamToFit(lm.Tied("r1")),
        },
    )
    theta = p.parameter_map.full_parameters(u)
    assert theta["r1"] == 50 and theta["r2"] == 50 and theta["z1"] == 0
    assert [theta["x1"], theta["y1"]] == pytest.approx((C - 32.5 * a)[:2])
    assert theta["z2"] == pytest.approx(65)
    assert p.unit_model[0][1][:, 2] == pytest.approx(a)
    # a starting axis given is used
    p, _ = lm.fit_problem(
        lm.DoubleRing(),
        two,
        precs,
        params={"axis1": lm.ParamToFit((0.0, 0.0))},
    )
    assert p.unit_model[0][1][:, 2] == pytest.approx([0, 0, 1])
    # in 2D only the position is estimated
    ring = ring_points()[:, :2]
    p, u = lm.fit_problem(lm.Ring(), ring, np.full(ring.shape, 2.0))
    theta = p.parameter_map.full_parameters(u)
    assert [theta["x"], theta["y"]] == pytest.approx(C[:2])
    assert theta["z"] == 0 and theta["r"] == 50
    assert p.unit_model[0][1][:, 2] == pytest.approx([0, 0, 1])
    # a model without an estimate of its shape starts from its defaults, but with component 1 at the localizations' weighted center: here C, about which the two rings are symmetric; the background's fraction starts at 0.1 and the three components' at 0.3 each, so ω₀ = log(0.1/0.3)
    three = lm.Composite(lm.Ring(), lm.Ring(), lm.Ring())
    p, u = lm.fit_problem(three, two, precs)
    theta = p.parameter_map.full_parameters(u)
    position = ("x1", "y1", "z1")
    assert [theta[k] for k in position] == pytest.approx(C)
    assert theta["omega0"] == pytest.approx(math.log(1 / 3))
    defaults = three.default_parameters()
    assert {
        k: v for k, v in theta.items() if k not in (*position, "omega0")
    } == {k: v for k, v in defaults.items() if k not in position}


SIDE_AXIS = direction(math.pi / 2, 1.1)


# each case a different branch: in 2D without an axis only the position, the same for every model of one or two parts, so once each; a composite of three parts gets only component 1's position, with or without an axis; a cap first in a composite takes SpCapRing's names
@pytest.mark.parametrize(
    "model, D, axis",
    [
        (lm.Ring(), 3, None),
        (lm.Ring(), 2, None),
        (lm.Ring(), 2, SIDE_AXIS),
        (lm.SphericalCap(), 3, None),
        (lm.SphericalCap(), 2, SIDE_AXIS),
        (lm.DoubleRing(), 3, None),
        (lm.DoubleRing(), 2, None),
        (lm.DoubleRing(), 2, SIDE_AXIS),
        (lm.SpCapRing(), 3, None),
        (lm.SpCapRing(), 2, SIDE_AXIS),
        (lm.Composite(lm.Ring(), lm.Ring(), lm.Ring()), 3, None),
        (lm.Composite(lm.Ring(), lm.Ring(), lm.Ring()), 2, None),
    ],
)
def test_start_names(model, D, axis):
    # start_names lists what estimate_start gives, so that fit_problem can skip it when all of them are given; in 2D with an axis in the image plane, everything but the height
    locs, precs = scattered()
    e = estimate_start(model, locs[:, :D], precs[:, :D], axis)
    assert tuple(e) == start.start_names(model, D, axis)


# a 2D side view along an axis in the image plane (LocMoFit.jl's derivations/derivations.qmd, A side view in 2D), on noise-free points with precisions of 10⁻³ nm, whose variances the estimate subtracts and which are negligible here: a ring's center, a cap's apex, sizes and curvature, and the distance between two parts follow exactly from the moments, up to the sampling of the cap (depths at the midpoints of J = 200 equal intervals of [0, 2], each at 8 equally spaced azimuths, so that the mean of cos²φ is exactly 1/2 and the variance of the depths 1/3 − (2/J)²/12, 2.5·10⁻⁵ of it: rel = 10⁻⁴). The shapes are chosen so that site_frame keeps every point (checked), which keeps the sampling symmetric
N_SIDE = direction(math.pi / 2, 1.1)
R_SIDE = rotation(math.pi / 2, 1.1)  # turns z to N_SIDE
J, A = 200, 8
U_CAP = np.array(
    [
        [
            math.cos(2 * math.pi * a / A),
            math.sin(2 * math.pi * a / A),
            (j + 0.5) * 2 / J,
        ]
        for j in range(J)
        for a in range(A)
    ]
)


def side(X):
    return X[:, :2]


def tiny(X):
    return np.full(X.shape, 1e-3)


def kept_all(X):
    return len(start.site_frame(X, tiny(X)).c) == X.shape[0]


def side_cap(alpha, apex):
    local = np.asarray(
        lm.SphericalCap().local_points(U_CAP, {"s": 30.0, "alpha": alpha})
    )
    return side((R_SIDE @ local.T).T + apex)


def test_side_view():
    ring = side((R_SIDE @ (40 * unit_ring(np.float64, 120)).T).T + C)
    e = estimate_start(lm.Ring(), ring, tiny(ring), N_SIDE)
    assert kept_all(ring)
    assert [e["x"], e["y"]] == pytest.approx(C[:2])
    assert e["r"] == pytest.approx(40) and axis_of(e) == pytest.approx(N_SIDE)
    cap = side_cap(2.0, C)
    e = estimate_start(lm.SphericalCap(), cap, tiny(cap), N_SIDE)
    assert kept_all(cap)
    assert [e["x"], e["y"]] == pytest.approx(C[:2], abs=1e-4 * 30)
    assert e["s"] == pytest.approx(30, rel=1e-4)
    assert math.sin(e["alpha"] / 2) == pytest.approx(math.sin(1.0), rel=1e-4)


def test_side_view_two_parts():
    # a cap of κ′ ≥ 0 above a ring with as many points, 100 nm from it along N_SIDE: component 1 the lower group, the cap's apex at the top of its heights
    c1 = C - 50 * N_SIDE
    ring = side((R_SIDE @ (50 * unit_ring(np.float64, J * A)).T).T + c1)
    both = np.vstack([ring, side_cap(1.0, c1 + 100 * N_SIDE)])
    e = estimate_start(lm.SpCapRing(), both, tiny(both), N_SIDE)
    assert kept_all(both)
    assert [e["x1"], e["y1"]] == pytest.approx(c1[:2], abs=1e-4 * 100)
    assert e["r1"] == pytest.approx(50)
    assert e["z2"] == pytest.approx(100, rel=1e-4)
    assert e["s2"] == pytest.approx(30, rel=1e-4)
    assert math.sin(e["alpha2"] / 2) == pytest.approx(math.sin(0.5), rel=1e-4)
    assert abs(e["omega2"]) < 1e-12
    # through fit_problem, with the axis given; and an axis out of the image plane gives only the position
    p, u = lm.fit_problem(
        lm.SpCapRing(),
        both,
        tiny(both),
        params={"axis1": lm.ParamToFit((math.pi / 2, 1.1))},
    )
    theta = p.parameter_map.full_parameters(u)
    assert theta["r1"] == pytest.approx(50)
    assert theta["z2"] == pytest.approx(100, rel=1e-4) and theta["z1"] == 0
    tilted = direction(math.pi / 2 - 0.01, 1.1)
    e = estimate_start(lm.SpCapRing(), both, tiny(both), tilted)
    assert tuple(e) == ("x1", "y1")


def test_geometric_median():
    # of an isosceles triangle with vertices (±1, 0) and (0, 2), all its angles below 120°, the Fermat point, on the axis of symmetry where the base subtends 120°: (0, 1/√3). Weiszfeld's iteration converges linearly, so the error is a fixed multiple of the last step (here half of it): to 10⁻¹¹ with steps down to 10⁻¹² (as LocMoFit.jl's test)
    m = start.geometric_median(
        np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 2.0]]), tol=1e-12
    )
    assert m == pytest.approx([0, 1 / math.sqrt(3)], abs=1e-11)


def test_start_turns_with_the_site():
    # the localizations kept, and so the start, turn and shift with the site: a cap above a ring (test_side_view_two_parts) with errors of up to 8 nm and 60 background localizations within 300 nm, turned by β = 2.3 about the origin and moved 40 µm off it, along the turned axis; the start's shape is the same and its position turned and moved, up to rounding (the median decides only which localizations are kept). As LocMoFit.jl's test
    c1 = C - 50 * N_SIDE
    ring = side((R_SIDE @ (50 * unit_ring(np.float64, J * A)).T).T + c1)
    both = np.vstack([ring, side_cap(1.0, c1 + 100 * N_SIDE)])
    sub = both[::20]
    noise = np.array(
        [[pseudo(d + 30, i) for d in (1, 2)] for i in range(1, len(sub) + 1)]
    )
    background = np.array(
        [[300 * pseudo(d + 40, i) for d in (1, 2)] for i in range(1, 61)]
    )
    noisy = np.vstack([sub + 8 * noise, background + C[:2]])
    beta, t = 2.3, np.array([4e4, -3e4])
    Q = np.array(
        [[math.cos(beta), -math.sin(beta)], [math.sin(beta), math.cos(beta)]]
    )
    moved = noisy @ Q.T + t
    P = np.full(noisy.shape, 5.0)
    e = estimate_start(lm.SpCapRing(), noisy, P, N_SIDE)
    em = estimate_start(
        lm.SpCapRing(), moved, P, np.array([*(Q @ N_SIDE[:2]), 0.0])
    )
    kept = len(start.site_frame(noisy, P).c)
    assert len(start.site_frame(moved, P).c) == kept < len(noisy)
    assert [em["x1"], em["y1"]] == pytest.approx(
        Q @ [e["x1"], e["y1"]] + t, abs=1e-6
    )
    assert math.cos(em["phi1"] - e["phi1"] - beta) == pytest.approx(1)
    assert em["theta1"] == pytest.approx(e["theta1"])
    for k in ("r1", "z2", "s2", "alpha2", "omega2"):
        assert em[k] == pytest.approx(e[k], rel=1e-8, abs=1e-10)


@pytest.mark.parametrize(
    "case, model, D",
    [
        ("ring", lm.Ring(), 3),
        ("ring2D", lm.Ring(), 2),
        ("spcap", lm.SphericalCap(), 3),
        ("double_ring", lm.DoubleRing(), 3),
        ("spcap_ring", lm.SpCapRing(), 3),
    ],
)
def test_julia_parity(case, model, D):
    # the estimate equals LocMoFit.jl's on the tutorial data (tests/data/julia_starts.json): the same steps, in other floating-point order
    ref = json.loads(
        (Path(__file__).parent / "data" / "julia_starts.json").read_text()
    )[case]
    locs, precs, _, _, _ = tutorial(case, D)
    e = estimate_start(model, locs, precs)
    assert tuple(e) == tuple(ref)
    for k, v in ref.items():
        assert e[k] == pytest.approx(v, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(
    "case, data, model, phi",
    [
        ("ring_side", "ring", lm.Ring(), "phi"),
        ("spcap_ring_side", "spcap_ring", lm.SpCapRing(), "phi1"),
    ],
)
def test_julia_parity_side_view(case, data, model, phi):
    # the 2D side-view estimate equals LocMoFit.jl's on the tutorial ring and cap with a ring projected to 2D, along an axis in the image plane at the true azimuth (tests/data/julia_fits.jl)
    ref = json.loads(
        (Path(__file__).parent / "data" / "julia_starts.json").read_text()
    )[case]
    locs, precs, truth, _, _ = tutorial(data, 2)
    axis = np.array([math.cos(truth[phi]), math.sin(truth[phi]), 0.0])
    e = estimate_start(model, locs, precs, axis)
    assert tuple(e) == tuple(ref)
    for k, v in ref.items():
        assert e[k] == pytest.approx(v, rel=1e-9, abs=1e-9)
