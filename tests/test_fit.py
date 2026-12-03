"""`run_locmofit`, fits of the tutorial data against the truth, and parity with LocMoFit.jl, as in LocMoFit.jl's test/runtests.jl and test/fit.jl."""

import math

import jax.numpy as jnp
import numpy as np
import pytest
from common import (
    CASES,
    JULIA,
    SPACING,
    axes_init,
    case_params,
    direction,
    make_data,
    problem,
    start_params,
    tutorial,
    tutorial_fit,
    without_chart,
)

import locmofitpy as lm
from locmofitpy.transformations import chart_rotation


def test_run_locmofit():
    _, model, theta, starts = CASES[0]
    locs, precs = make_data(model, theta, starts, every=3)
    init = {
        **without_chart(theta),
        "x": 0.0,
        "z": 0.0,
        "r": 30.0,
        "sigma": 1.0,
        **axes_init(model, starts),
    }
    kw = dict(
        params=start_params(init),
        dtype="float64",
        spacing=SPACING,
    )
    r = lm.run_locmofit("Ring", locs, precs, **kw)
    assert r["history"] is None
    assert 0 < r["signal_fraction"] < 1 and r[
        "signal_fraction"
    ] == pytest.approx(1 / (1 + math.exp(r["parameters"]["omega0"])))
    c = r["components"][0]
    assert np.allclose(
        c["axis"],
        np.asarray(
            chart_rotation(
                lm.transformations.rotmat(*starts[0]),
                jnp.asarray(r["parameters"]["vx"]),
                jnp.asarray(r["parameters"]["vy"]),
            )
        )[:, 2],
    )
    assert np.allclose(c["axis"], direction(c["theta"], c["phi"]))
    p0, u0 = lm.fit_problem(lm.Ring(), locs, precs, **kw)
    assert r["loss"] < float(lm.make_loss(p0)(u0))
    assert np.allclose(
        r["model_points"],
        np.asarray(
            lm.Ring().model_points(
                p0.unit_model,
                {k: jnp.asarray(v) for k, v in r["parameters"].items()},
            )
        ),
    )

    h = lm.run_locmofit("Ring", locs, precs, history=True, **kw)
    assert h["parameters"] == r["parameters"]
    assert len(h["history"]["losses"]) == h["iterations"] + 1 > 1

    # a tie holds throughout; a composite can be passed as a model
    _, model, theta, starts = CASES[2]
    locs, precs = make_data(model, theta, starts)
    t = lm.run_locmofit(
        lm.Composite(lm.Ring(), lm.Ring()),
        locs,
        precs,
        params={
            **case_params(model, theta, starts),
            "r2": lm.ParamToFit(lm.Tied("r1")),
        },
        dtype="float64",
        spacing=SPACING,
        max_iter=20,
    )
    assert t["parameters"]["r2"] == t["parameters"]["r1"]

    # params_from on a fit's result (component 2 off component 1's axis): the next fit starts at its structure, without its tie
    q = lm.params_from(t)
    assert all(e.prior is None for e in q.values())
    _assert_same_start(lm.DoubleRing(), locs, precs, q, t["components"])


def _assert_same_start(model, locs, precs, q, fitted):
    """A fit from `q` starts at the components `fitted` (in the world frame); returns its starting parameters and components."""
    p1, u1 = lm.fit_problem(
        model, locs, precs, params=q, dtype="float64", spacing=SPACING
    )
    theta1 = p1.parameter_map.full_parameters(u1)
    start = model.summary(p1.unit_model, theta1)
    for a, b in zip(start, fitted, strict=True):
        assert np.allclose(a["position"], b["position"], rtol=0, atol=1e-9)
        assert np.allclose(a["axis"], b["axis"], rtol=0, atol=1e-12)
        assert a["sigma"] == pytest.approx(b["sigma"])
        for k in ("r", "s", "kappa"):
            if k in b:
                assert a[k] == pytest.approx(b[k])
    return theta1, start


def test_params_from():
    # a result at known parameters, built by fit_problem: the case's cap above a ring, with its axes off their charts' centers, the cap curved the other way (α < 0) and a negative blur (the loss sees only its square)
    _, model, theta, starts = CASES[3]
    locs, precs = make_data(model, theta, starts)
    p, u = problem(model, theta, starts, locs, precs)
    theta_f = {
        **{k: float(v) for k, v in p.parameter_map.full_parameters(u).items()},
        "alpha2": -1.0,
        "sigma2": -3.5,
    }
    f = {"parameters": theta_f, "model": model, "unit_model": p.unit_model}
    fitted = model.summary(p.unit_model, theta_f)
    q = lm.params_from(f)
    # a fit from it starts at the same structure (components, in the world frame, are computed without the quantities) and fractions
    theta1, start = _assert_same_start(model, locs, precs, q, fitted)
    assert start[1]["kappa"] == pytest.approx(math.sin(-1.0 / 2))
    assert [theta1["omega0"], theta1["omega2"]] == pytest.approx(
        [theta_f["omega0"], theta_f["omega2"]]
    )
    # a whole sphere (κ′ = 1) starts just inside the range a starting κ′ may take
    whole = {**f, "parameters": {**theta_f, "alpha2": math.pi}}
    assert lm.params_from(whole)["kappa2"].value == np.nextafter(1.0, 0.0)
    # an entry with a value replaces the fitted one; one with only a prior keeps the fitted value under that prior
    S = lm.LogNormal(3.4, 0.2)
    g = lm.params_from(
        f,
        {
            "s2": lm.ParamToFit(30.0, lm.Fixed()),
            "z2": lm.ParamToFit(S),
            "x2": lm.ParamToFit(lm.Fixed()),
        },
    )
    assert g["s2"].value == 30.0 and isinstance(g["s2"].prior, lm.Fixed)
    assert g["z2"].value == q["z2"].value and g["z2"].prior is S
    assert g["x2"].value == q["x2"].value and isinstance(
        g["x2"].prior, lm.Fixed
    )
    rest = ("s2", "z2", "x2")
    assert {k: v for k, v in g.items() if k not in rest} == {
        k: v for k, v in q.items() if k not in rest
    }
    # unknown names and entries that are not a ParamToFit raise
    with pytest.raises(ValueError):
        lm.params_from(f, {"r": lm.ParamToFit(30.0)})
    with pytest.raises(ValueError):
        lm.params_from(f, {"s2": 30.0})


def test_point_params():
    # the number of points comes from point_params (ceil(2πr/spacing) for a ring, ceil(4πs²/spacing²) for a cap); the starting values from params, held or not
    _, model, theta, starts = CASES[0]
    locs, precs = make_data(model, theta, starts, every=3)

    def npoints(p):
        return tuple(len(points) for points, _ in p.unit_model)

    kw = dict(dtype="float64", spacing=3.0)
    p80, u80 = lm.fit_problem(
        lm.Ring(), locs, precs, params={"r": lm.ParamToFit(80.0)}, **kw
    )
    p50, u50 = lm.fit_problem(
        lm.Ring(),
        locs,
        precs,
        params={"r": lm.ParamToFit(80.0)},
        point_params={"r": 50.0},
        **kw,
    )
    assert npoints(p80) == (math.ceil(2 * math.pi * 80 / 3),)
    assert npoints(p50) == (math.ceil(2 * math.pi * 50 / 3),)
    assert np.array_equal(u50, u80)
    assert p50.parameter_map.full_parameters(u50)["r"] == 80
    pf, uf = lm.fit_problem(
        lm.Ring(),
        locs,
        precs,
        params={"r": lm.ParamToFit(80.0, lm.Fixed())},
        point_params={"r": 50.0},
        **kw,
    )
    assert npoints(pf) == (math.ceil(2 * math.pi * 50 / 3),)
    assert pf.parameter_map.full_parameters(uf)["r"] == 80
    pc, _ = lm.fit_problem(
        lm.SphericalCap(), locs, precs, point_params={"s": 30.0}, **kw
    )
    assert npoints(pc) == (math.ceil(4 * math.pi * 30**2 / 3**2),)
    # with a tie, the target's points follow the source's value
    pd, ud = lm.fit_problem(
        lm.DoubleRing(),
        locs,
        precs,
        params={
            "r1": lm.ParamToFit(70.0),
            "r2": lm.ParamToFit(lm.Tied("r1")),
        },
        point_params={"r1": 40.0},
        **kw,
    )
    assert npoints(pd) == (math.ceil(2 * math.pi * 40 / 3),) * 2
    assert pd.parameter_map.full_parameters(ud)["r1"] == 70


# Fits of the tutorial data (one simulated site per model, 15% background, a 300 nm field of view) from the moved start, in float64. Every error must stay within 4× the scatter of one fit that LocMoFit.jl's accuracy benchmark measured in the same setting (LocMoFit.jl/benchmarks/accuracy/fractions_prior_2026-11-17.txt, and cap_priors_2026-12-02.txt for the cap and the cap with a ring, as LocMoFit.jl's test/fit.jl); an axis's error within its mean plus 4× its scatter, and the ring's share of the cap with a ring within 4× its scatter of the share prior's bias there, +0.0075. And the fit must equal LocMoFit.jl's on the same data, which uses the same algorithm (tests/data/julia_fits.json).


def fit(case, model, D):
    locs, precs, truth, signal, component = tutorial(case, D)
    r = tutorial_fit(model, locs, precs, truth)
    # the true structure in the world frame, as run_locmofit reports a fitted one
    p, u = lm.fit_problem(
        model, locs, precs, params=start_params(truth), dtype="float64"
    )
    t = p.model.summary(
        p.unit_model,
        p.parameter_map.full_parameters(u),
    )
    return r, t, signal, component


def signed_deg(a, b):  # a cap's axis has a sign
    return math.degrees(
        math.acos(
            np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)
        )
    )


def axis_deg(a, b):  # a ring's axis has no sign
    angle = signed_deg(a, b)
    return min(angle, 180 - angle)


def assert_parity(case, r):
    ref = JULIA[case]
    assert r["iterations"] == ref["iterations"]
    assert r["loss"] == pytest.approx(ref["loss"], rel=1e-10)
    for k, v in ref["parameters"].items():
        assert r["parameters"][k] == pytest.approx(v, rel=1e-6, abs=1e-8)


def test_fit_ring():
    r, (t,), signal, _ = fit("ring", "Ring", 3)
    c = r["components"][0]
    assert r["retcode"] == "Success"
    assert np.all(
        np.abs(c["position"] - t["position"])
        < 4 * np.array([1.254, 1.055, 1.351])
    )
    assert abs(c["r"] - t["r"]) < 4 * 0.5464
    assert axis_deg(c["axis"], t["axis"]) < 3.053 + 4 * 1.833
    assert abs(r["signal_fraction"] - np.mean(signal)) < 4 * 0.01412
    assert_parity("ring", r)


def test_fit_ring_2d():
    # the axis is known only up to its mirror image through the xy plane
    r, (t,), signal, _ = fit("ring2D", "Ring", 2)
    c = r["components"][0]
    mirror = t["axis"] * np.array([1, 1, -1])
    assert r["retcode"] == "Success"
    assert np.all(
        np.abs(c["position"][:2] - t["position"][:2])
        < 4 * np.array([1.321, 1.135])
    )
    assert abs(c["r"] - t["r"]) < 4 * 0.7496
    assert (
        min(axis_deg(c["axis"], t["axis"]), axis_deg(c["axis"], mirror))
        < 8.677 + 4 * 4.957
    )
    assert abs(r["signal_fraction"] - np.mean(signal)) < 4 * 0.01643
    assert_parity("ring2D", r)


def test_fit_double_ring():
    r, t, signal, component = fit("double_ring", "DoubleRing", 3)
    c = r["components"]
    assert r["retcode"] == "Success"
    assert np.all(
        np.abs(c[0]["position"] - t[0]["position"])
        < 4 * np.array([0.9888, 1.065, 2.58])
    )
    assert np.all(
        np.abs(c[1]["position"] - t[1]["position"])
        < 4 * np.array([1.221, 1.389, 2.471])
    )
    assert (
        abs(c[0]["r"] - t[0]["r"]) < 4 * 1.001
        and abs(c[1]["r"] - t[1]["r"]) < 4 * 0.6953
    )
    assert axis_deg(c[0]["axis"], t[0]["axis"]) < 3.842 + 4 * 2.583
    assert axis_deg(c[1]["axis"], t[1]["axis"]) < 4.688 + 4 * 2.661
    assert abs(r["signal_fraction"] - np.mean(signal)) < 4 * 0.01138
    assert abs(r["weights"][0] - np.mean(component[signal] == 1)) < 4 * 0.03133
    assert c[0]["sigma"] == abs(r["parameters"]["sigma1"]) and c[1][
        "sigma"
    ] == abs(r["parameters"]["sigma2"])  # each component's own
    assert_parity("double_ring", r)


def test_fit_spherical_cap():
    r, (t,), signal, _ = fit("spcap", "SphericalCap", 3)
    c = r["components"][0]
    assert r["retcode"] == "Success"
    assert np.all(
        np.abs(c["position"] - t["position"])
        < 4 * np.array([3.009, 3.364, 1.739])
    )
    assert abs(c["curvature"] - t["curvature"]) < 4 * 1.995e-4
    assert abs(c["alpha"] - t["alpha"]) < 4 * 0.03406
    assert signed_deg(c["axis"], t["axis"]) < 2.178 + 4 * 1.427
    assert abs(r["signal_fraction"] - np.mean(signal)) < 4 * 0.01509
    assert_parity("spcap", r)


def test_fit_cap_with_ring():
    # the cap's sphere's center is compared, as in the benchmark
    r, t, signal, component = fit("spcap_ring", "SpCapRing", 3)
    c = r["components"]
    center = lambda x: x["position"] - x["radius"] * x["axis"]  # noqa: E731
    assert r["retcode"] == "Success"
    assert np.all(
        np.abs(c[0]["position"] - t[0]["position"])
        < 4 * np.array([1.277, 1.516, 2.291])
    )
    assert abs(c[0]["r"] - t[0]["r"]) < 4 * 0.8032
    assert axis_deg(c[0]["axis"], t[0]["axis"]) < 3.563 + 4 * 1.734
    assert np.all(
        np.abs(center(c[1]) - center(t[1]))
        < 4 * np.array([1.962, 2.153, 9.123])
    )
    assert (
        abs(c[1]["radius"] - t[1]["radius"]) < 4 * 7.121
        and abs(c[1]["alpha"] - t[1]["alpha"]) < 4 * 0.1774
    )
    assert signed_deg(c[1]["axis"], t[1]["axis"]) < 4.091 + 4 * 2.238
    assert abs(r["signal_fraction"] - np.mean(signal)) < 4 * 0.01044
    assert (
        abs(r["weights"][0] - np.mean(component[signal] == 1) - 0.0075)
        < 4 * 0.01216
    )
    assert_parity("spcap_ring", r)


@pytest.mark.parametrize(
    "case, model",
    [
        ("ring", "Ring"),
        ("spcap", "SphericalCap"),
        ("double_ring", "DoubleRing"),
        ("spcap_ring", "SpCapRing"),
    ],
)
def test_fit_from_estimated_start(case, model):
    # with no starting values given, every 3D tutorial fit starts from the data and reaches the optimum the moved-start fit reaches (or a better one), the fit that the tests above check against the truth and against LocMoFit.jl's (tests/data/julia_fits.json): its loss no more than 0.01 per localization above, the threshold LocMoFit.jl's DESIGN.md counts a miss by, while the wrong maxima found on simulated sites lay 0.04–0.7 above (as LocMoFit.jl's test/fit.jl)
    locs, precs, _, _, _ = tutorial(case, 3)
    a = lm.run_locmofit(model, locs, precs, fov_volume=300.0**3)
    assert a["retcode"] == "Success"
    assert a["loss"] < JULIA[case]["loss"] + 0.01


def test_structures():
    # a yeast endocytic site is its two stages written out: a cap above a ring seen from the side in 2D, along an axis in the image plane; stage 1 from the estimate with the cap held as a 40 nm half-sphere and the blurs tied, stage 2 from stage 1's fit with everything free; in both the axis under the Bingham density about the given axis, the cap coaxial, its size under the log-normal (as LocMoFit.jl's test)
    _, model, theta, _ = CASES[3]
    axis = (math.pi / 2, 1.1)
    theta = {
        **theta,
        **dict(vx1=0.0, vy1=0.0, x2=0.0, y2=0.0, z2=120.0, vx2=0.0, vy2=0.0),
    }
    locs, precs = make_data(model, theta, (axis, (0.0, 0.0)), D=2)
    s, kappa = 40 / math.sqrt(2), 1 / math.sqrt(2)
    prior = lm.Bingham(
        lm.Watson(0.0, 0.0, -1e3),
        lm.Watson(*axis, 1 / (2 * math.radians(25) ** 2)),
    )
    coaxial = {
        "x2": lm.ParamToFit(0.0, lm.Fixed()),
        "y2": lm.ParamToFit(0.0, lm.Fixed()),
        "axis2": lm.ParamToFit((0.0, 0.0), lm.Fixed()),
    }

    def by_hand(params):
        return lm.run_locmofit(
            lm.SpCapRing(),
            locs,
            precs,
            params=params,
            point_params={"r1": 50.0, "s2": s},
            dtype="float64",
            spacing=SPACING,
        )

    f1 = by_hand(
        {
            "axis1": lm.ParamToFit(axis, prior),
            **coaxial,
            "s2": lm.ParamToFit(s, lm.Fixed()),
            "kappa2": lm.ParamToFit(kappa, lm.Fixed()),
            "sigma2": lm.ParamToFit(lm.Tied("sigma1")),
        }
    )
    f2 = by_hand(
        lm.params_from(
            f1,
            {
                "axis1": lm.ParamToFit(prior),
                **coaxial,
                "s2": lm.ParamToFit(lm.LogNormal(math.log(s) + 0.2**2, 0.2)),
            },
        )
    )
    site = lm.run_locmofit(
        lm.YeastEndocyticSite(),
        locs,
        precs,
        axis=axis,
        dtype="float64",
        spacing=SPACING,
    )
    assert len(site["stages"]) == 2
    assert site["stages"][0]["parameters"] == f1["parameters"]
    assert (
        site["parameters"]
        == site["stages"][1]["parameters"]
        == f2["parameters"]
    )
    first = site["stages"][0]
    assert first["parameters"]["s2"] == s
    assert first["components"][1]["kappa"] == pytest.approx(kappa)
    assert first["parameters"]["sigma2"] == first["parameters"]["sigma1"]
    assert site["parameters"]["x2"] == site["parameters"]["y2"] == 0
    # its name, case-insensitive; what it refuses: 3D, an axis out of the image plane, params of its own, an axis for a model
    named = lm.run_locmofit(
        "Yeast endocytic site",
        locs,
        precs,
        axis=axis,
        dtype="float64",
        spacing=SPACING,
    )
    assert named["parameters"] == site["parameters"]
    for kwargs in (
        dict(axis=axis, locs3=True),
        dict(axis=(1.0, 0.0)),
        dict(axis=axis, params={"r1": lm.ParamToFit(50.0)}),
    ):
        three = kwargs.pop("locs3", False)
        with pytest.raises(ValueError):
            lm.run_locmofit(
                lm.YeastEndocyticSite(),
                np.hstack([locs, locs[:, :1]]) if three else locs,
                np.hstack([precs, precs[:, :1]]) if three else precs,
                **kwargs,
            )
    with pytest.raises(ValueError):
        lm.run_locmofit(lm.SpCapRing(), locs, precs, axis=axis)
