"""LocMoFit: a geometric model fitted to the localizations of a site, as a SMAPpy plugin.

Part of LocMoFitPy, outside SMAPpy's package: SMAPpy scans this folder (`locmofitpy/smappy_plugin`) once it is one of its plugin roots, which `python -m locmofitpy.smappy_setup` makes it. The fit is LocMoFitPy's `run_locmofit`; this file only maps SMAPpy's table and region onto it and the result back onto region values.

**Updates.** LocMoFitPy, this file with it, comes from the head of its GitHub repository's main branch: before the first fit of each SMAPpy session unless SMAPpy's automatic update check is off (*Preferences > General*); with it off, LocMoFitPy is updated by installing it into SMAPpy's Python again, as at the start. The new version is installed before anything of LocMoFitPy is imported, so the fit runs on it at once. An editable install (a checkout) is never updated here. This file reads only the standard library and SMAPpy until the fit, because what it imports of LocMoFitPy would stay the old version until SMAPpy restarts.

**Compilations.** A fit compiles once per setup and size class in a session (LocMoFitPy's `DESIGN.md`). Those compilations are kept on disk in JAX's persistent compilation cache, in the folder `locmofit_jax_cache` of SMAPpy's configuration folder, so a later session loads them instead of compiling again; a folder already set in JAX_COMPILATION_CACHE_DIR is kept.

**Per region.** `per_region = True`: it runs on the view, once per ROI, or once per cluster, and the fitted values become columns of the region table, so *Filter ROIs*, *Sort ROIs*, histograms and *Regions to column* use them.

**The data.** Positions are `x_nm`, `y_nm` and, with `z_err_nm`, `z_nm` (a 3D fit; otherwise 2D, from the first two coordinates of the model). The precisions are `x_err_nm` and `y_err_nm` where the table has them, else `xy_err_nm` for both. The table is the one the layer shows: blinks on a grouped layer, localizations on an ungrouped one.

**The field of view.** The background is uniform over the field of view, so its volume enters the likelihood. It is what the localizations were cut to: in a run per ROI the ROI, and on the view the ROI drawn on it and, while plugins use the slab, the 3D view's slab. Its area is the ROI's, else the slab's footprint; in 3D times a depth: *depth*, or for 0 the slab's thickness, else the ROI's size, as SMAP's LocMoFit takes its height. With neither (a cluster, or the view uncut), LocMoFitPy's default, the localizations' bounding box.

**Starting values and priors.** Each model starts from LocMoFitPy's own starting values: estimated from the localizations (in 3D the position, the axis and the shape; in 2D the position, and with an axis from the ROI's angle, below, a side view along it: every part's position, size and curvature, `z2` and the shares) or, where it has no estimate, the model's defaults; every quantity has its default prior and is fitted (no values are held or tied). In 2D, in an ROI whose angle has been set (by hand, from its `direction` line, or by a method: the ROI's own frame, `SiteFrame`), the axis starts in the image plane along the frame's −y, 90° clockwise from the ROI's angle in `x_nm`, `y_nm` (counterclockwise on the screen, where y points down): a line drawn along the membrane puts the cell's side there, as SMAP's LocMoFit fits of yeast endocytic sites take it (the ring at +y′, the cap toward −y′). A cap's axis points toward its apex (LocMoFitPy's default priors on a cap's κ′ and on `SpCapRing`'s `z2` state that convention), so for `SpCapRing` the line's side decides where the cap is sought: reverse the line in the ROI manager to turn it over. An ROI's angle says the site is seen from the side, so the axis is also held near the image plane, by the Watson girdle `Watson(0, 0, -1000)` (its tilt out of the plane with SD ≈ 1.3°), as the yeast fits hold it: a 2D projection hardly determines that tilt, and without it the axis turned out of the plane by up to 88° and 9 of the 20 yeast LateSites fits stopped at the iteration limit, against 3 with it (LocMoFitPy's DESIGN.md). Its turn within the plane stays free. Elsewhere (3D, an ROI never turned, a cluster, the view) the axis is estimated in 3D and starts along z in 2D. The model points are generated from the model's default sizes, not from the estimated ones, so that every site has the same number of points and the fits compile once per size class rather than once per estimated size.

**Protocol.** *one fit* fits the model once, as above. *staged (yeast LateSites)* repeats, for a `SpCapRing` in 2D in an ROI whose angle has been set, the staged fits of Pallavi's yeast LateSites (LocMoFit.jl's DESIGN.md, The cap's priors): the ring's position and radius, the cap's apex along the axis (`z2`) and the shares start from LocMoFitPy's side-view estimate along the axis from the ROI's angle (until version 5, from a fixed start: the ring 62.5 nm from the ROI's center on the far side from the cell, the cap's apex 182.5 nm along the axis), the cap coaxial with the ring throughout, the axis held in the image plane and its turn to about 25° (a Bingham density); stage 1 holds the cap as a 40 nm half-sphere and ties the two blurs, stage 2 frees the cap's shape (its size under a log-normal most probable at a 40 nm half-sphere's) and the blurs, from stage 1's fit (`yeast_staged`). Until version 6 a middle stage freed the cap's shape with the blurs still tied; from the estimated start it no longer helped (LocMoFitPy's DESIGN.md). Its values are the last stage's, `iterations` the stages' sum and `converged` the last stage's.

**Values.** Each component in the world frame: its position `x`, `y`, `z`, axis angles `theta`, `phi` (radians) shape (`r`; or `s`, `kappa`, `curvature`, `radius`, `alpha`, `area`) and blur `sigma`, with the component's number appended for a composite (`r1`, `sigma1`, `r2`, `sigma2`); then `signal_fraction`, the components' shares `w1`, `w2`, …, `loss`, `iterations` and `converged`.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import subprocess
import urllib.request
from dataclasses import dataclass
from importlib import metadata
from typing import Any

import numpy as np
from smappy import updates
from smappy.config import config_dir
from smappy.plugins import Context, Plot, Plugin, Result, param, register
from smappy.view3d import Slab

MODELS = ["Ring", "SphericalCap", "DoubleRing", "SpCapRing"]
FIGURE_POINTS = 3000

DISTRIBUTION = "LocMoFitPy"
REPOSITORY = "https://github.com/lanceXwq/LocMoFitPy"
BRANCH = "main"
HEAD = f"https://api.github.com/repos/lanceXwq/LocMoFitPy/commits/{BRANCH}"
MISSING = f"LocMoFit needs LocMoFitPy: install it into SMAPpy's Python from git+{REPOSITORY}"
_asked = False  # whether this session has asked GitHub yet
JAX_CACHE = "locmofit_jax_cache"  # a folder in SMAPpy's configuration folder
PROTOCOLS = ["one fit", "staged (yeast LateSites)"]
# the staged protocol of the yeast LateSites fits (../results/LocMoFit.jl/cap_curvature_prior_2026-12-02/fit.jl, staged), started from LocMoFitPy's side-view estimate: the cap's size as a 40 nm half-sphere's
YEAST_S2 = 40 / math.sqrt(2)  # the cap's s of a half-sphere of radius 40 nm
YEAST_TURN = (
    1 / (2 * math.radians(25) ** 2)
)  # the Watson kappa that holds the axis's turn within the plane to about 25 degrees (SD)
IN_PLANE = -1000.0  # the Watson girdle's kappa on an axis started from the ROI's angle: its tilt out of the image plane has SD 1/sqrt(2000) rad, about 1.3 degrees


def installed_source() -> tuple[bool, str | None, bool]:
    """Whether LocMoFitPy is installed, the commit it was installed from (None when not from git), and whether it is an editable install, from its package metadata without importing it."""
    try:
        text = metadata.distribution(DISTRIBUTION).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return False, None, False
    info = json.loads(text) if text else {}
    commit = info.get("vcs_info", {}).get("commit_id")
    return True, commit, bool(info.get("dir_info", {}).get("editable"))


def newest_commit(timeout: float = 5.0) -> str:
    """The commit at the head of LocMoFitPy's main branch on GitHub."""
    request = urllib.request.Request(
        HEAD,
        headers={
            "Accept": "application/vnd.github.sha",
            "User-Agent": "smappy-locmofit",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode().strip()


def update_locmofitpy(report) -> str:
    """Install the head of LocMoFitPy's main branch when LocMoFitPy is missing or installed from another commit, with SMAPpy's own installer (this Python's pip, else uv's pip aimed at it); what was done, in a sentence. An editable install is left alone."""
    installed, commit, editable = installed_source()
    if editable:
        return "LocMoFitPy is an editable install (a checkout), so it is not updated here: update the checkout with git pull"
    newest = newest_commit()
    if installed and commit == newest:
        return f"LocMoFitPy is up to date ({newest[:7]})"
    from smappy.torch_install import installer

    report(f"installing LocMoFitPy {newest[:7]} from GitHub")
    done = subprocess.run(
        [
            *installer(),
            "--upgrade",
            f"{DISTRIBUTION} @ git+{REPOSITORY}@{newest}",
        ],
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        raise RuntimeError(
            f"installing LocMoFitPy failed:\n{done.stderr or done.stdout}"
        )
    importlib.invalidate_caches()
    return f"LocMoFitPy {newest[:7]} installed"


def use_compilation_cache() -> None:
    """Keep the compiled fits on disk across SMAPpy sessions, in JAX's persistent compilation cache in SMAPpy's configuration folder, unless a cache folder is already set (JAX_COMPILATION_CACHE_DIR). Every compilation is kept, since JAX's default keeps only those over 1 s. Both settings are JAX's and hold for the whole process; JAX reads them at its first compilation, so they must come before any fit. Called after the update, which may upgrade JAX with LocMoFitPy."""
    import jax

    if jax.config.jax_compilation_cache_dir is None:
        jax.config.update(
            "jax_compilation_cache_dir", str(config_dir() / JAX_CACHE)
        )
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)


def site_arrays(locs) -> tuple[np.ndarray, np.ndarray]:
    """The (N, D) positions and per-axis precisions (nm) of a table: 3D when it has `z_nm` and `z_err_nm`."""
    missing = [c for c in ("x_nm", "y_nm") if c not in locs]
    if missing:
        raise ValueError(
            f"the table has no {', '.join(missing)}; it has "
            + ", ".join(sorted(locs.keys()))
        )
    if "x_err_nm" in locs and "y_err_nm" in locs:
        lateral = [locs["x_err_nm"], locs["y_err_nm"]]
    elif "xy_err_nm" in locs:
        lateral = [locs["xy_err_nm"]] * 2
    else:
        raise ValueError(
            "the table has no precision (xy_err_nm, or x_err_nm and y_err_nm); it has "
            + ", ".join(sorted(locs.keys()))
        )
    columns, errors = [locs["x_nm"], locs["y_nm"]], lateral
    if "z_nm" in locs and "z_err_nm" in locs:
        columns.append(locs["z_nm"])
        errors.append(locs["z_err_nm"])
    positions = np.column_stack([np.asarray(c, dtype=float) for c in columns])
    precisions = np.column_stack([np.asarray(c, dtype=float) for c in errors])
    keep = np.all(np.isfinite(positions), axis=1) & np.all(
        np.isfinite(precisions) & (precisions > 0), axis=1
    )
    return positions[keep], precisions[keep]


def region_area(region) -> float:
    """The area of an ROI (nm²): a circle's π r², else the shoelace formula on its outline."""
    if region.kind == "circle":
        return math.pi * region.radius**2
    v = (
        region.vertices()
        if region.kind == "rect"
        else np.asarray(region.points, dtype=float)
    )
    x, y = v[:, 0], v[:, 1]
    return float(
        abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    )


def cut_to(ctx: Context) -> tuple:
    """What the localizations were cut to: the ROI (a `smappy.regions.Region`) and the 3D view's slab (a `smappy.view3d.Slab`), each None when it did not cut them. In a run per ROI, that ROI (the slab cuts only the view); on the view, the ROI drawn on it and, while plugins use the slab, the slab: `ctx.selection.roi` then names the slab, and the drawn ROI is the session's. Neither for a cluster, and neither when the view's axes are not the positions in nm (photons against frame, say, or a scaled axis), since the ROI and the slab are then in other units."""
    if ctx.region is not None:
        return ctx.region, None
    cut = ctx.selection.roi
    session = ctx.session
    if cut is None or (
        session is not None
        and not session.axes(ctx.selection.layer).is_default
    ):
        return None, None
    if isinstance(cut, Slab):
        return (None if session is None else session.roi), cut
    return cut, None


def field_of_view(
    region, slab, positions: np.ndarray, depth: float = 0.0
) -> float | None:
    """The background's field of view: the ROI's area, else the slab's footprint, times in 3D a depth -- `depth` (nm), or for 0 the slab's thickness when the slab cut the localizations, else the ROI's size (a circle's diameter, else the square root of its area), the height SMAP's LocMoFit gives its cylinder. The localizations' own z span is a poor estimate: their axial precision is heavy-tailed, so it overestimates the depth (a median of 419 nm on LocMoFit.jl's benchmark ring sites, whose background fills 300 nm). With both an ROI and a slab, the ROI is taken to lie inside the slab's footprint, as it does while the slab follows the ROI. None when neither cut the localizations (LocMoFitPy then takes their bounding box)."""
    if region is None and slab is None:
        return None
    area = (
        region_area(region)
        if region is not None
        else float(slab.size[0] * slab.size[1])
    )
    if positions.shape[1] == 2:
        return area
    if depth > 0:
        return area * depth
    if slab is not None:
        return area * float(slab.size[2])
    size = 2 * region.radius if region.kind == "circle" else math.sqrt(area)
    return area * size


def site_axis(ctx: Context, dimensions: int) -> tuple[float, float] | None:
    """The starting axis `(theta, phi)` (radians) of a 2D fit in an ROI whose angle has been set: in the image plane, along the ROI's frame's −y, 90° clockwise from its angle in `x_nm`, `y_nm`; the fit holds it near that plane (`IN_PLANE`). None in 3D, outside an ROI of the ROI manager, and in an ROI never turned, whose angle 0 says nothing about the structure."""
    if dimensions != 2 or ctx.frame is None or ctx.region_id is None:
        return None
    project = ctx.rois
    roi = None if project is None else project.rois.get(ctx.region_id)
    if roi is None or not roi.source("angle"):
        return None
    return math.pi / 2, math.radians(ctx.frame.angle - 90.0)


def point_values(model: str) -> dict[str, float]:
    """The sizes the model points are generated from (LocMoFitPy's `point_params`): the model's default radii and scales (`r`, `s`, `r1`, `s2`, …)."""
    from locmofitpy import get_model

    return {
        k: v
        for k, v in get_model(model).default_parameters().items()
        if k.rstrip("0123456789") in ("r", "s")
    }


def flat_values(result: dict) -> dict[str, float]:
    """A fit's result as one number per name: each component in the world frame, then the shared values."""
    components = result["components"]
    out = {}
    for k, c in enumerate(components, start=1):
        suffix = "" if len(components) == 1 else str(k)
        for axis, value in zip("xyz", c["position"], strict=True):
            out[f"{axis}{suffix}"] = float(value)
        for name, value in c.items():
            if name not in ("position", "axis"):
                out[f"{name}{suffix}"] = float(value)
    fraction = result["signal_fraction"]
    out["signal_fraction"] = (
        float("nan") if fraction is None else float(fraction)
    )
    if len(components) > 1:
        out.update(
            {
                f"w{k}": float(w)
                for k, w in enumerate(result["weights"], start=1)
            }
        )
    out["loss"] = float(result["loss"])
    out["iterations"] = float(result["iterations"])
    out["converged"] = float(result["retcode"] == "Success")
    return out


def draw_view(
    ax, positions: np.ndarray, points: np.ndarray, i: int, j: int
) -> None:
    """The localizations (grey) and the fitted model's points (red), along axes i and j."""
    step = max(1, len(positions) // FIGURE_POINTS)
    pstep = max(1, len(points) // FIGURE_POINTS)
    ax.plot(
        positions[::step, i],
        positions[::step, j],
        ".",
        color="0.5",
        markersize=3,
        alpha=0.6,
    )
    ax.plot(
        points[::pstep, i],
        points[::pstep, j],
        ".",
        color="#e0453a",
        markersize=1.5,
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("xyz"[i] + " (nm)")
    ax.set_ylabel("xyz"[j] + " (nm)")


def figure(positions: np.ndarray, points: np.ndarray) -> Plot:
    """xy, and in 3D also xz beside it (SMAPpy hands one axis to a one-panel plot, the figure to more)."""
    if positions.shape[1] == 2:
        return Plot(
            lambda ax: draw_view(ax, positions, points, 0, 1), size=(4.2, 4.0)
        )

    def draw(fig):
        a, b = fig.subplots(1, 2)
        draw_view(a, positions, points, 0, 1)
        draw_view(b, positions, points, 0, 2)

    return Plot(draw, panels=2, size=(8.4, 4.0))


def yeast_staged(
    lmf, positions, precisions, axis, **options
) -> tuple[dict, list[dict]]:
    """The staged protocol of the yeast LateSites fits (LocMoFit.jl's DESIGN.md, The cap's priors; `../results/LocMoFit.jl/cap_curvature_prior_2026-12-02/fit.jl`, staged), for a `SpCapRing` in 2D: the axis `axis` (along the ROI's frame's −y) under a Bingham density that holds it in the image plane and its turn to about 25°, the ring's position and radius, the cap's distance `z2` along the axis and the shares from LocMoFitPy's side-view estimate along it, the cap coaxial with the ring throughout; stage 1 holds the cap as a 40 nm half-sphere and ties the blurs, stage 2 frees the cap's shape (its `s2` under a log-normal with its mode at `YEAST_S2` and spread 0.2) and the blurs, from stage 1's fit, the cap's shape again from the half-sphere. `lmf` is the `locmofitpy` module, `options` go to every `run_locmofit`. The last stage's result and both."""
    P, F = lmf.ParamToFit, lmf.Fixed()
    theta, phi = axis
    axis_prior = lmf.Bingham(
        lmf.Watson(0.0, 0.0, IN_PLANE), lmf.Watson(theta, phi, YEAST_TURN)
    )
    size_prior = lmf.LogNormal(math.log(YEAST_S2) + 0.2**2, 0.2)
    kappa0 = 1 / math.sqrt(2)
    coaxial = {"x2": P(0.0, F), "y2": P(0.0, F), "axis2": P((0.0, 0.0), F)}
    # x1, y1, r1, z2 and the fractions not given: run_locmofit estimates them along the given axis
    first = {
        "axis1": P(axis, axis_prior),
        **coaxial,
        "s2": P(YEAST_S2, F),
        "kappa2": P(kappa0, F),
        "sigma2": P(lmf.Tied("sigma1")),
    }

    def free(fit: dict) -> dict:
        t, ring = fit["parameters"], fit["components"][0]
        signal, shares = fit["signal_fraction"], fit["weights"]
        return {
            "x1": P(float(t["x1"])),
            "y1": P(float(t["y1"])),
            "z1": P(float(t["z1"])),
            "r1": P(abs(float(t["r1"]))),
            "axis1": P((float(ring["theta"]), float(ring["phi"])), axis_prior),
            "z2": P(float(t["z2"])),
            **coaxial,
            "sigma1": P(abs(float(t["sigma1"]))),
            "sigma2": P(abs(float(t["sigma2"]))),
            "fractions": P(
                (
                    1 - signal,
                    signal * float(shares[0]),
                    signal * float(shares[1]),
                )
            ),
            "s2": P(YEAST_S2, size_prior),
            "kappa2": P(kappa0),
        }

    point_params = {"r1": 50.0, "s2": YEAST_S2}
    fits = [
        lmf.run_locmofit(
            "SpCapRing",
            positions,
            precisions,
            params=first,
            point_params=point_params,
            **options,
        )
    ]
    fits.append(
        lmf.run_locmofit(
            "SpCapRing",
            positions,
            precisions,
            params=free(fits[0]),
            point_params=point_params,
            **options,
        )
    )
    return fits[-1], fits


@dataclass
class LocMoFitSettings:
    model: str = param(
        "Ring",
        label="model",
        choices=MODELS,
        help="the geometric model fitted to each site",
    )
    protocol: str = param(
        "one fit",
        label="protocol",
        choices=PROTOCOLS,
        help="staged (yeast LateSites): SpCapRing in 2D in an ROI with an angle, in two stages (the cap held as a half-sphere, then everything free)",
    )
    spacing_nm: float = param(
        3.0,
        label="point spacing",
        unit="nm",
        min=0.1,
        help="the distance between the model's points",
    )
    background: bool = param(
        True,
        label="background",
        help="some localizations are background, uniform over the field of view",
    )
    depth_nm: float = param(
        0.0,
        label="depth",
        unit="nm",
        min=0.0,
        help="the field of view's depth in 3D; 0: the slab's thickness when the slab cuts the localizations, else the ROI's size",
    )
    dtype: str = param(
        "float64",
        label="precision",
        choices=["float64", "float32"],
        advanced=True,
        help="float32 is faster but can stop early",
    )
    max_iter: int = param(
        200,
        label="iterations",
        min=1,
        advanced=True,
        help="the most BFGS iterations",
    )
    tol: float = param(
        1e-4,
        label="tolerance",
        min=0.0,
        advanced=True,
        help="converged when no gradient component exceeds this",
    )


@register("Analysis/Measure/LocMoFit")
class LocMoFit(Plugin):
    """A geometric model (ring, cap, double ring, cap with ring) fitted to the localizations by maximum likelihood, per ROI or cluster."""

    Settings = LocMoFitSettings
    changes_locs = False
    per_region = True
    version = "7"  # 2: LocMoFitPy's priors on every quantity (2026-11-17); 3: the half-normal prior on the blur; 4: a blur per component (both 2026-11-29); 5: the default priors on a cap's κ′ and SpCapRing's z2, and in 2D the axis from the ROI's angle, held near the image plane; the staged yeast LateSites protocol (2026-12-02); 6: in 2D with the ROI's angle, the start estimated along the axis (a side view), also in place of the staged protocol's fixed start (2026-12-03); 7: the staged protocol in two stages, its middle stage dropped (2026-12-03)

    def run(self, ctx: Context, settings: LocMoFitSettings) -> Result:
        global _asked
        if not _asked and updates.automatic():
            _asked = True
            try:
                ctx.report(update_locmofitpy(ctx.report))
            except (OSError, RuntimeError) as error:
                # offline, GitHub slow, or the install failed: fit with what is installed
                ctx.report(f"LocMoFitPy was not updated: {error}")
        if importlib.util.find_spec("locmofitpy") is None:
            raise ValueError(MISSING)
        use_compilation_cache()
        import locmofitpy as lmf

        positions, precisions = site_arrays(ctx.selection.apply(ctx.locs))
        if len(positions) < 10:
            raise ValueError(
                f"{len(positions)} localizations, too few for a fit"
            )
        region, slab = cut_to(ctx)
        ctx.report(
            f"fitting {settings.model} to {len(positions)} localizations"
        )
        axis = site_axis(ctx, positions.shape[1])
        options: dict[str, Any] = dict(
            max_iter=settings.max_iter,
            tol=settings.tol,
            spacing=settings.spacing_nm,
            dtype=settings.dtype,
            background=settings.background,
            fov_volume=field_of_view(
                region, slab, positions, settings.depth_nm
            ),
        )
        staged = settings.protocol != PROTOCOLS[0]
        if staged:
            if settings.model != "SpCapRing" or axis is None:
                raise ValueError(
                    "the staged yeast LateSites protocol fits a SpCapRing in 2D in an ROI whose angle has been set (its direction line along the membrane): choose that model, or the protocol 'one fit'"
                )
            result, stages = yeast_staged(
                lmf, positions, precisions, axis, **options
            )
        else:
            params = None
            if axis is not None:
                composite = isinstance(
                    lmf.get_model(settings.model), lmf.Composite
                )
                params = {
                    ("axis1" if composite else "axis"): lmf.ParamToFit(
                        axis, lmf.Watson(0.0, 0.0, IN_PLANE)
                    )
                }
            result = lmf.run_locmofit(
                settings.model,
                positions,
                precisions,
                params=params,
                point_params=point_values(settings.model),
                **options,
            )
            stages = [result]
        values = flat_values(result)
        values["iterations"] = float(sum(f["iterations"] for f in stages))
        points = np.asarray(result["model_points"])[:, : positions.shape[1]]
        text = (
            f"{settings.model}, {len(positions)} localizations in {positions.shape[1]}D"
            + (
                ""
                if axis is None
                else f", axis started at {math.degrees(axis[1]):.0f}° in the image plane (the ROI's angle − 90°) and held near it"
            )
            + (
                ", staged (yeast LateSites): "
                + ", ".join(
                    f"stage {k} {f['retcode']} after {f['iterations']} iterations"
                    for k, f in enumerate(stages, start=1)
                )
                + "; "
                if staged
                else f": {result['retcode']} after {result['iterations']} iterations; "
            )
            + ", ".join(
                f"{k} {v:.4g}"
                for k, v in values.items()
                if k not in ("loss", "iterations", "converged")
            )
        )
        return Result(
            text=text,
            plot=figure(positions, points),
            values=values,
            data={"result": result},
            settings=settings,
            title=f"LocMoFit: {settings.model}",
        )
