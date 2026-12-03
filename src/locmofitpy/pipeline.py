"""`run_locmofit`, the entry point that MATLAB and Python call, and `fit_problem` (as LocMoFit.jl's LocMoFit.jl)."""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from .bfgs import bfgs
from .loss import FitStatic, fit_data, loss_value, parameters
from .models import Composite, get_model
from .parameters import ParameterMap, apply_init
from .priors import ParamToFit, Quantity, prior_terms, quantity, specification
from .start import (
    START_IN_PLANE,
    axis_angles,
    axis_vector,
    estimate_start,
    start_names,
)
from .structures import Structure, get_structure
from .transformations import chart_rotation, rotmat


@dataclass(frozen=True)
class Problem:
    """Everything a fit needs besides the free parameters (see `fit_problem`)."""

    model: Any
    parameter_map: ParameterMap
    unit_model: tuple
    ranges: tuple[range, ...]
    locs: jax.Array
    loc_prec: jax.Array
    background: bool
    log_volume: float
    prior_terms: tuple  # each prior that is not flat as (kind, names, family) (priors.prior_terms)
    prior_numbers: tuple  # and its numbers
    dtype: Any


def fit_problem(
    model,
    locs: ArrayLike,
    loc_precisions: ArrayLike,
    *,
    params: Mapping[str, ParamToFit] | None = None,
    spacing: float = 3.0,
    point_params: Mapping[str, float] | None = None,
    dtype: Any = "float64",
    background: bool = True,
    fov_volume: float | None = None,
) -> tuple[Problem, jax.Array]:
    """Everything a fit needs: the `Problem` for `make_loss` and the free parameters `u0` to start from, with the starting values `params` leaves open estimated from the localizations (`start.estimate_start`). The keywords are those of `run_locmofit`."""
    dtype = np.dtype(dtype)
    if dtype == np.float64:
        jax.config.update("jax_enable_x64", True)
    locs_np = np.asarray(locs, dtype=dtype)
    prec_np = np.asarray(loc_precisions, dtype=dtype)
    if prec_np.shape != locs_np.shape:
        raise ValueError(
            f"loc_precisions must match locs shape; got {prec_np.shape} vs {locs_np.shape}"
        )
    if locs_np.ndim != 2 or locs_np.shape[1] not in (2, 3):
        raise ValueError(f"locs must be (N, 2) or (N, 3); got {locs_np.shape}")
    if isinstance(model, str):
        model = get_model(model)

    # the starting axes, as theta, phi (thetak, phik for component k), center the orientation charts; they are not parameters
    axes = model.orientation_names()
    axis_names = {n for pair in axes for n in pair}
    # params in the optimizer's parameters: starting values, held parameters, ties, and priors
    spec = specification(model, background, params, axes)
    init, fixed, tie = dict(spec["init"]), spec["fixed"], spec["tie"]
    # what params leaves open, held and tied parameters excepted, starts from the data (LocMoFit.jl's derivations/derivations.qmd), along the starting axis of component 1 if it is given or held
    theta_a, phi_a = axes[0]
    chart = ("vx1", "vy1") if isinstance(model, Composite) else ("vx", "vy")
    given_axis = (
        theta_a in init or phi_a in init or any(k in fixed for k in chart)
    )
    axis = (
        axis_vector(float(init.get(theta_a, 0.0)), float(init.get(phi_a, 0.0)))
        if given_axis
        else None
    )
    targets = {t for t, _ in tie}

    def isopen(k: str) -> bool:
        return k not in init and k not in fixed and k not in targets

    if any(isopen(k) for k in start_names(model, locs_np.shape[1], axis)):
        estimate = estimate_start(model, locs_np, prec_np, axis)
        init = {**{k: v for k, v in estimate.items() if isopen(k)}, **init}
    starts = tuple(
        (float(init.get(a, 0.0)), float(init.get(b, 0.0))) for a, b in axes
    )

    theta0 = model.default_parameters()
    if background:
        theta0["omega0"] = 0.0
    theta0 = apply_init(
        theta0, {k: v for k, v in init.items() if k not in axis_names}
    )
    # a background fraction not given starts at 0.1, whatever the components' shares: ω₀ = log(f₀/f₁) with f₁ = 0.9w₁ (LocMoFit.jl's derivations/derivations.qmd, @eq-softmax)
    if background and "omega0" not in init:
        lw = np.array([float(w) for w in model.log_weights(theta0)])
        theta0["omega0"] = math.log(1 / 9) + float(np.logaddexp.reduce(lw))
    pmap = ParameterMap(theta0, fixed, tie)
    u0 = pmap.free_parameters(theta0)
    theta0 = pmap.full_parameters(u0)  # with the ties applied
    # the values the points are generated from: point_params in place of the starting values, with the ties applied
    points_from = theta0
    if point_params:
        points_from = apply_init(theta0, dict(point_params))
        pm = ParameterMap(points_from, fixed, tie)
        points_from = pm.full_parameters(pm.free_parameters(points_from))
    unit = model.unit_model(
        points_from, starts, spacing=spacing, dtype=dtype.type
    )

    terms, numbers = prior_terms(spec["priors"], unit)
    sizes = [len(points) for points, _ in unit]
    ends = np.cumsum(sizes)
    ranges = tuple(
        range(int(e - n), int(e)) for e, n in zip(ends, sizes, strict=True)
    )
    V = (
        float(np.prod(locs_np.max(axis=0) - locs_np.min(axis=0)))
        if fov_volume is None
        else float(fov_volume)
    )
    problem = Problem(
        model=model,
        parameter_map=pmap,
        unit_model=unit,
        ranges=ranges,
        locs=jnp.asarray(locs_np),
        loc_prec=jnp.asarray(prec_np),
        background=background,
        log_volume=math.log(V),
        prior_terms=terms,
        prior_numbers=numbers,
        dtype=dtype,
    )
    return problem, jnp.asarray(u0, dtype=dtype)


def run_locmofit(
    model,
    locs: ArrayLike,
    loc_precisions: ArrayLike,
    *,
    params: Mapping[str, ParamToFit] | None = None,
    max_iter: int = 200,
    tol: float = 1e-4,
    spacing: float = 3.0,
    point_params: Mapping[str, float] | None = None,
    dtype: Any = "float64",
    background: bool = True,
    fov_volume: float | None = None,
    history: bool = False,
    axis: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Fit `model` to one site's localizations by maximizing the posterior of LocMoFit.jl's derivations/derivations.qmd: a mixture of the structure and a uniform background, with a prior on every quantity (@eq-full-posterior), by BFGS with a backtracking line search (`bfgs`).

    - `model`: a model (`Ring()`, `Composite(Ring(), SphericalCap())`, …) or a name (`"Ring"`, `"SphericalCap"`, `"DoubleRing"`, `"SpCapRing"`, case-insensitive, or an alias: `"spcap"`, `"npc"`). A biological `Structure`, such as `YeastEndocyticSite()` (or its name, `"yeast endocytic site"`, case-insensitive), is fitted with its own priors and stages instead: in 2D, seen from the side along `axis`, `(theta, phi)` with `theta` = π/2 (in the image plane), pointing from its first component to its second; the first stage from the estimate along the axis, every later one from the previous fit (`params_from`); the other arguments but `params` and `point_params`, which are the structure's, go to every stage, and the result is the last stage's, with `stages`, every stage's result in order. As LocMoFit.jl's `run_locmofit` of a `Structure`.
    - `locs`, `loc_precisions`: (N, D) positions and per-axis precisions (standard deviations), in nm, with D ∈ {2, 3}. A 2D fit uses the first two coordinates of the model.
    - `params`: a dict of `ParamToFit`, the starting value and the prior of each quantity it names, both in the quantity's own terms; an unknown name raises a `ValueError`. A component k of a composite has its number appended to its quantities' names (`x1`, `r1`, `axis2`, …). The quantities and their default priors:
        - `x`, `y`, `z`: the position of the reference point (a ring's center, a cap's apex), in nm; for component k > 1, in component 1's frame. `Flat()`, except the cap's `z2` in `SpCapRing`: `Normal(150, 75)`, the cap along the ring's axis, most probably 150 nm from the ring (yeast LateSites), a weak prior that states the convention that the axis points from the ring to the cap (LocMoFit.jl's DESIGN.md, The cap's priors).
        - `r` (`Ring`), `s` (`SphericalCap`): the size, in nm (a cap's area is 4πs²). `LogNormal(log(50) + 1, 1)`: most probable at 50 nm, median 136 nm, 95% between 19 and 965 nm.
        - `kappa` (`SphericalCap`): the dimensionless curvature κ′ in [−1, 1], from a flat disc at 0 to a whole sphere at ±1 (a starting value inside (−1, 1)). `Normal(1/√2, 0.3)`: the cap opens away from its axis (κ′ > 0, its apex the farthest point along the axis), most probably a half-sphere. The likelihood is unchanged by (n, κ′) → (−n, −κ′) (and, in a composite, z2 → −z2), and a fit never turns the axis over (the chart keeps it within 90° of its start), so where the data hardly determine κ′, as on a 2D side view, this prior decides which way the cap bends: a starting axis given for a cap must point toward its apex (for `SpCapRing`, from the ring to the cap), and the cap must start on that side. Where the data are weak it pulls κ′ toward 1/√2: on simulated 2D sites like yeast LateSites (about 50 localizations on the cap) a true κ′ of 0.45 or 0.95 came out at 0.60 or 0.90 on average, while a flat prior bent 4 of 60 caps the wrong way (LocMoFit.jl's DESIGN.md, The cap's priors). It is fitted as the cap's half-angle `alpha`, with κ′ = sin(`alpha`/2).
        - `axis`: the axis, as `(theta, phi)`, its polar angle and azimuth; for component k > 1, in component 1's frame. `Flat()`, uniform on the sphere; it takes a `Watson` or `Bingham` density. It is fitted as the coordinates `vx`, `vy` of a tangent chart centered on its starting value.
        - `sigma`: the blur, in nm, added in quadrature to the precisions of the model's Gaussians; each component of a composite has its own (`sigma1`, `sigma2`, …), since parts such as a ring and a cap can be spread differently; to share one, tie them (`params={"sigma2": ParamToFit(Tied("sigma1"))}`). `Normal(0, 20)` on each, a half-normal of its magnitude with scale 20 nm (LocMoFit.jl's derivations/derivations.qmd, @eq-halfnormal). On crowded sites a composite fitted with free blurs from a rough start can end in a worse optimum, one component spread wide over most of the localizations; fitting with the blurs tied first and then freeing them from that fit avoids it (LocMoFit.jl's DESIGN.md, A blur per component).
        - `fractions` (with a background or several components): the fractions of the localizations from the background and from each component, as a tuple `(f0, f1, …, fK)` (without a background `(f1, …, fK)`, the components' shares), positive numbers of which only the ratios count. `Dirichlet(2, 5, …, 5)` (`Dirichlet(5)` without a background): as much as 1 background localization and 4 from each component, so that the background and every component keep some of the localizations and no component can be switched off. On the signal fraction π = 1 − f0 it acts as K·4 signal localizations and 1 background one, so that for one component it is the Beta(5, 2) density of π (mode 0.8) and for two pulls π toward 8/9; it moves a component's share w of the signal by K(alpha − 1)(1/K − w)/(n + K(alpha − 1)) for n signal localizations and alpha = 5 (with two components and 100 signal localizations, a share of 0.3 becomes 0.315).
      `Fixed()` holds a quantity at its value and `Tied("r1")` at another quantity's value throughout (LocMoFit.jl's derivations/derivations.qmd, Fixed and tied values). Which priors a fit has is part of what it is compiled for; their numbers are not, so changing them does not recompile. A starting value not given is estimated from the localizations (`start.estimate_start`; LocMoFit.jl's derivations/derivations.qmd, Starting values from the data), unless the quantity is fixed or tied: then, and wherever nothing is estimated, it starts from its default (plus a background fraction of 0.1 with a background). The estimate covers a `Ring`, a `SphericalCap` and a composite of two of them sharing an axis (such as `DoubleRing` and `SpCapRing`): in 3D the position, the axis and the shape, and for a composite the second component's distance along the axis (`z2`) and the shares; in 2D only the position, unless an axis is given in the image plane (its `theta` = π/2, a side view): then the same as in 3D but the height, along the given axis, which points from component 1 to component 2, with a cap bending away from it (κ′ ≥ 0). Any other model gets only the position of component 1, at the weighted center of the localizations. The blur and the background fraction start from their defaults, and an axis not estimated from (0, 0), along z. An axis given for component 1, or held, is used instead of the estimated one, and the shape is estimated along it. To start a fit where another ended, such as the next stage of a staged fit, take `params` from `params_from`.
    - `max_iter`, `tol`: the fit stops when no component of the loss's gradient exceeds `tol`, or after `max_iter` iterations. The default `tol`, 1e-4, leaves the parameters much closer to the optimum than their statistical error (a position within about 0.005 nm for a ring of 100 localizations, whose error is about 0.7 nm).
    - `spacing`: the distance between model points, in nm. The points are generated once, from the starting values.
    - `point_params`: values that replace the starting values only for generating the points (with the ties applied), such as `{"r": 50}`: then the number of points comes from a ring of radius 50 nm, whatever the starting radius. Only the shape parameters that set the number of points matter: a ring's `r` and a cap's `s` (`r1`, `s2`, … in a composite). Unknown names are ignored with a warning. Sites fitted with the same values have the same number of points, so starting values that differ from site to site do not add compilations (DESIGN.md).
    - `dtype`: `"float64"` (default, since 2026-10-29) or `"float32"`. float64 sets `jax_enable_x64`, which is process-global and stays on for the rest of the process (a MATLAB `pyenv` session too). float32 is faster on large models (a cap fit about 1.7×) but can stop early, before the gradient reaches `tol`, with the loss up to about 1e-4 per localization above the optimum (a known issue: DESIGN.md).
    - `background`: whether some localizations are background, uniform over the field of view; their share is f0 of `fractions`.
    - `fov_volume`: the volume (area, in 2D) of the field of view, in nm³ (nm²); default the localizations' bounding box, a little smaller.
    - `history`: also return the loss and the parameters at the start and after every iteration.
    - `axis`: a structure's axis, `(theta, phi)`; only for a structure (a model's axis is given in `params`).

    Returns a dict of NumPy arrays and Python scalars (MATLAB-convertible): `parameters` (all of the optimizer's parameters, by name: `omega0`, `omega2`, … for the fractions, ωₖ = log(fₖ/f₁), `alpha` for a cap's half-angle, κ′ = sin(`alpha`/2), which may come out negative or beyond π, where the shapes repeat (`components` reports the half-angle in [0, π]), `vx`, `vy` for an axis), `signal_fraction` (1 − f0, None without a background), `weights` (the components' shares), `components` (each component in the world frame: `position`, `axis`, `theta`, `phi` and its shape: a ring's `r`; a cap's `s`, `kappa`, `curvature`, `radius`, `alpha`, `area`; and its blur `sigma`), `loss`, `model` and `unit_model` (the model and what it is built from: each component's unit points and chart frame, for `params_from`), `model_points` (M, 3), `iterations`, `retcode` (`"Success"`, `"MaxIters"` or `"Failure"`) and `history` (None, or `{"losses", "parameters"}` with one entry per iteration and the start).
    """
    structure = (
        model
        if isinstance(model, Structure)
        else get_structure(model)
        if isinstance(model, str)
        else None
    )
    options = dict(
        max_iter=max_iter,
        tol=tol,
        spacing=spacing,
        dtype=dtype,
        background=background,
        fov_volume=fov_volume,
        history=history,
    )
    if structure is not None:
        return run_structure(
            structure,
            locs,
            loc_precisions,
            axis=axis,
            params=params,
            point_params=point_params,
            **options,
        )
    if axis is not None:
        raise ValueError(
            "axis is a structure's axis; a model's axis is given in params, as axis or axis1"
        )
    problem, u0 = fit_problem(
        model,
        locs,
        loc_precisions,
        params=params,
        spacing=spacing,
        point_params=point_params,
        dtype=dtype,
        background=background,
        fov_volume=fov_volume,
    )
    data, static = fit_data(problem, pad=True)
    result, points = compiled_fit(static, max_iter, float(tol), history)(
        u0, data
    )
    return fit_result(problem, static, result, points, history)


@functools.cache
def compiled_fit(static: FitStatic, max_iter: int, tol: float, history: bool):
    """The jitted fit for one model structure and array layout: `(u0, data) -> (BFGSResult, model points)`. Sites whose padded sizes agree (`loss.bucket`) reuse it, so a dataset compiles once per model and size class, not once per site."""

    def fit(u0, data):
        result = bfgs(
            lambda u: loss_value(u, data, static),
            u0,
            max_iter=max_iter,
            tol=tol,
            history=history,
        )
        theta = parameters(result.x, data, static)
        return result, static.model.model_points(data.unit_model, theta)

    return jax.jit(fit)


def fit_result(
    problem: Problem, static: FitStatic, result, points, history: bool
) -> dict[str, Any]:
    model, pmap = problem.model, problem.parameter_map
    theta = pmap.full_parameters(result.x)
    lw = np.array([float(w) for w in model.log_weights(theta)])
    weights = np.exp(lw - lw.max())
    iterations = int(result.iterations)
    retcode = (
        "Success"
        if bool(result.converged)
        else "Failure"
        if bool(result.failed)
        else "MaxIters"
    )
    hist = None
    if history:
        thetas = [
            pmap.full_parameters(u)
            for u in np.asarray(result.history_x)[: iterations + 1]
        ]
        hist = {
            "losses": np.asarray(result.history_f)[: iterations + 1],
            "parameters": {
                k: np.array([t[k] for t in thetas]) for k in pmap.names
            },
        }
    points = np.asarray(points)
    real = [
        points[s : s + (len(unit[0]))]
        for (s, _), unit in zip(static.blocks, problem.unit_model, strict=True)
    ]
    return {
        "parameters": theta,
        "signal_fraction": weights.sum()
        / (weights.sum() + math.exp(theta["omega0"] - lw.max()))
        if problem.background
        else None,
        "weights": weights / weights.sum(),
        "components": model.summary(problem.unit_model, theta),
        "loss": float(result.f),
        "model": model,
        "unit_model": problem.unit_model,
        "model_points": np.concatenate(real),
        "iterations": iterations,
        "retcode": retcode,
        "history": hist,
    }


def params_from(
    fit: Mapping[str, Any], params: Mapping[str, ParamToFit] | None = None
) -> dict[str, ParamToFit]:
    """The `params` that start a new fit at the result `fit` of `run_locmofit`, such as the next stage of a staged fit: every quantity of its model as a `ParamToFit` of its fitted value, in the quantity's own terms (a size's magnitude, a cap's `kappa`, an axis as `(theta, phi)`, the fractions as a tuple). Each entry of `params` replaces one: with a value, that value; with only a prior (`ParamToFit(prior)`), the fitted value under that prior. The fit's own priors, held values and ties are not kept, so that every fit states its own: give them again in `params`. A cap fitted at `kappa` = ±1 (the whole sphere) starts just inside that range, since a starting `kappa` must lie in (−1, 1). Raises a `ValueError` for an unknown name or an entry that is not a `ParamToFit`.

    The position and axis of a component k > 1 are given in the frame the new fit builds for component 1 from its axis `axis1`, which is turned about that axis relative to the fitted one's frame, so they differ from the fitted parameters unless the component lies on the axis; a value given for `axis1` in `params` carries them along. The new fit starts at the same structure, but its points can be turned about each axis in the same way, so its loss at the start can differ from the fit's by the sampling of the points (up to about 1e-4 per localization at a spacing of 3 nm). As LocMoFit.jl's `params_from`.
    """
    model, unit, theta = fit["model"], fit["unit_model"], fit["parameters"]
    table = model.quantities("omega0" in theta)
    T = frame_turn(model, unit, theta)
    own = {
        name: ParamToFit(fitted_value(q, theta, unit, T))
        for name, (q, _) in table.items()
    }
    own.update(turned_positions(model, theta, T))
    params = dict(params or {})
    unknown = tuple(k for k in params if k not in own)
    if unknown:
        raise ValueError(
            f"unknown quantities {unknown}; the quantities of this fit are {tuple(own)}"
        )
    for k, p in params.items():
        if not isinstance(p, ParamToFit):
            raise ValueError(f"params[{k!r}] must be a ParamToFit, got {p!r}")
        own[k] = ParamToFit(own[k].value, p.prior) if p.value is None else p
    return own


def frame_turn(model, unit, theta) -> np.ndarray | None:
    """The rotation T from component 1's fitted frame R₁ (the chart's frame turned by its chart coordinates) to the frame a fit started at its axis n builds, rotmat(n): T = rotmat(n)ᵀ·R₁, a turn about n, so that a vector v in component 1's frame is T·v in the new one. None for a simple model, which has no other component."""
    if model.ncomponents() == 1:
        return None
    p1 = model.component_parameters(theta, 1)
    R1 = np.asarray(
        chart_rotation(unit[0][1], p1["vx"], p1["vy"]), dtype=float
    )
    R = rotmat(*axis_angles(R1[:, 2])).T @ R1
    # R keeps z, so it is a turn about z; built from its angle, it keeps z exactly, and a component on the axis stays on it
    psi = math.atan2(R[1, 0], R[0, 0])
    s, c = math.sin(psi), math.cos(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def turned_positions(model, theta, T) -> dict[str, ParamToFit]:
    """The positions of components k > 1 in the new frame of component 1."""
    out = {}
    for k in range(2, model.ncomponents() + 1):
        names = (f"x{k}", f"y{k}", f"z{k}")
        v = T @ np.array([float(theta[n]) for n in names])
        out.update(
            {n: ParamToFit(float(x)) for n, x in zip(names, v, strict=True)}
        )
    return out


def fitted_value(q: Quantity, theta, unit, T):
    """A quantity's fitted value in its own terms, as `ParamToFit` takes it."""
    if q.kind in ("location", "size"):
        return float(quantity(q.kind, q.names, theta))
    if q.kind == "curvature":
        inside = np.nextafter(1.0, 0.0)
        return float(
            np.clip(float(quantity(q.kind, q.names, theta)), -inside, inside)
        )
    if q.kind == "axis":
        # the axis in its chart's frame, turned by the chart's frame R₀ into the world (component 1) or component 1's fitted frame and by T into its new frame (k > 1)
        m = np.asarray(quantity(q.kind, q.names, theta), dtype=float)
        R0 = np.asarray(unit[q.component - 1][1], dtype=float)
        return axis_angles(R0 @ m if q.component == 1 else T @ R0 @ m)
    return tuple(
        float(f)
        for f in np.exp(
            np.asarray(quantity(q.kind, q.names, theta), dtype=float)
        )
    )


def run_structure(
    structure: Structure,
    locs: ArrayLike,
    loc_precisions: ArrayLike,
    *,
    axis,
    params,
    point_params,
    **options,
) -> dict[str, Any]:
    """`run_locmofit` of a structure: its stages, the first from the estimate along `axis`, every later one from the previous fit; the last stage's result with `stages`, every stage's (as LocMoFit.jl's `run_locmofit` of a `Structure`)."""
    name = structure.name
    D = np.shape(locs)[1]
    if D != 2:
        raise ValueError(f"a {name} is fitted in 2D, got D = {D}")
    if axis is None:
        raise ValueError(f"a {name} needs its axis, (theta, phi)")
    if not abs(math.cos(axis[0])) < START_IN_PLANE:
        raise ValueError(
            f"a {name} needs an axis in the image plane (theta = π/2), got theta = {axis[0]}"
        )
    for k, v in (("params", params), ("point_params", point_params)):
        if v is not None:
            raise ValueError(f"a {name} sets its own {k}")
    axis = (float(axis[0]), float(axis[1]))
    given = structure.priors(axis)

    def fit(p):
        return run_locmofit(
            structure.model,
            locs,
            loc_precisions,
            params=p,
            point_params=structure.point_params,
            **options,
        )

    fits = [
        fit(
            {
                **given,
                "axis1": ParamToFit(axis, given["axis1"].prior),
                **structure.stages[0],
            }
        )
    ]
    for stage in structure.stages[1:]:
        fits.append(fit(params_from(fits[-1], {**given, **stage})))
    return {**fits[-1], "stages": fits}
