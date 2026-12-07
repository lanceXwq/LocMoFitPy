"""`flat_values` and `outlines` (display.py): the names and numbers a result becomes, and the drawn components against their geometry."""

import math

import numpy as np

from locmofitpy import flat_values, outlines


def ring(position, axis, r=50.0, sigma=8.0):
    return {
        "position": np.array(position, float),
        "axis": np.array(axis, float),
        "theta": 0.0,
        "phi": 0.0,
        "r": r,
        "sigma": sigma,
    }


def cap(position, axis, s=40.0, kappa=1 / math.sqrt(2), sigma=6.0):
    return {
        "position": np.array(position, float),
        "axis": np.array(axis, float),
        "theta": 0.0,
        "phi": 0.0,
        "s": s,
        "kappa": kappa,
        "sigma": sigma,
    }


def segment_distance(p, a, b):
    """The distance from point p to the segment from a to b."""
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
    return np.linalg.norm(p - (a + t * (b - a)))


def boundary_distance(p, polygon):
    """The distance from point p to a closed polygon's edges."""
    q = np.vstack([polygon, polygon[:1]])
    return min(
        segment_distance(p, q[i], q[i + 1]) for i in range(len(polygon))
    )


def test_flat_values_one_component():
    result = {
        "components": [ring([1, 2, 3], [0, 0, 1], r=50, sigma=5)],
        "signal_fraction": 0.8,
        "weights": [1.0],
        "loss": 2.5,
        "iterations": 17,
        "retcode": "Success",
    }
    assert flat_values(result) == {
        "x": 1.0,
        "y": 2.0,
        "z": 3.0,
        "theta": 0.0,
        "phi": 0.0,
        "r": 50.0,
        "sigma": 5.0,
        "signal_fraction": 0.8,
        "loss": 2.5,
        "iterations": 17.0,
        "converged": 1.0,
    }


def test_flat_values_composite_without_background():
    result = {
        "components": [
            ring([0, 0, 0], [0, 0, 1]),
            cap([0, 0, 150], [0, 0, 1]),
        ],
        "signal_fraction": None,
        "weights": [0.4, 0.6],
        "loss": 1.0,
        "iterations": 3,
        "retcode": "MaxIters",
    }
    v = flat_values(result)
    assert (
        v["z2"] == 150.0
        and v["r1"] == 50.0
        and v["s2"] == 40.0
        and v["sigma1"] == 8.0
        and v["sigma2"] == 6.0
    )
    assert (v["w1"], v["w2"]) == (0.4, 0.6)
    assert math.isnan(v["signal_fraction"]) and v["converged"] == 0.0
    assert "x" not in v and "r" not in v


def test_ring_seen_from_above_and_from_the_side():
    c, r, sigma = np.array([10.0, -20.0]), 50.0, 8.0
    top = outlines([ring([*c, 5.0], [0, 0, 1], r, sigma)])
    assert [o["kind"] for o in top] == ["line", "polygon"]
    circle = np.array(top[0]["points"])
    assert np.allclose(np.linalg.norm(circle - c, axis=1), r)
    # the band is the circle's projected region widened by sigma: every corner sigma from that region's edge, to within the 32-gon's cos(pi/32)
    band = np.array(top[1]["points"])
    d = [boundary_distance(p, circle[:-1]) for p in band]
    assert (
        min(d) >= sigma * math.cos(math.pi / 32) - 1e-9
        and max(d) <= sigma + 1e-9
    )
    assert not np.allclose(
        band[0], band[-1]
    )  # a polygon is not closed by a repeated corner
    # an axis along y in the image plane: the ring is seen edge-on, a line across the axis at the ring's height
    side = np.array(
        outlines([ring([*c, 0.0], [0, 1, 0], r, sigma)])[0]["points"]
    )
    assert (
        np.allclose(side[:, 1], c[1])
        and np.isclose(side[:, 0].min(), c[0] - r)
        and np.isclose(side[:, 0].max(), c[0] + r)
    )


def test_cap_profile_lies_on_its_sphere():
    # a cap with apex at a and axis n is part of the sphere of radius R = s/kappa' centered R below the apex (from the cap's points: at depth d = s·kappa'·h, rho² = s²h(2 − kappa'²h) = 2Rd − d²)
    apex, n, s, kappa = (
        np.array([30.0, 40.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        40.0,
        0.5,
    )
    out = outlines([cap(apex, n, s, kappa)])
    assert [o["label"] for o in out] == ["cap", "cap's rim", "cap's blur"]
    radius = s / kappa
    center = (apex - radius * n)[:2]
    profile = np.array(out[0]["points"])
    assert np.allclose(np.linalg.norm(profile - center, axis=1), radius)
    # its ends are the rim, 2·s·kappa' below the apex and 2s·sqrt(1 − kappa'²) from the axis; seen from the side the rim is that line
    rim = np.array(out[1]["points"])
    depth, half = 2 * s * kappa, 2 * s * math.sqrt(1 - kappa**2)
    assert np.allclose(rim[:, 1], apex[1] - depth)
    assert np.isclose(rim[:, 0].min(), apex[0] - half) and np.isclose(
        rim[:, 0].max(), apex[0] + half
    )
    assert np.allclose(profile[[0, -1], 1], apex[1] - depth)
