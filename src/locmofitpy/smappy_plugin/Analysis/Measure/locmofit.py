"""LocMoFit: a geometric model fitted to the localizations of a site, as a SMAPpy plugin.

Part of LocMoFitPy, outside SMAPpy's package: SMAPpy scans this folder (`locmofitpy/smappy_plugin`) because LocMoFitPy names it in the entry point group `smappy.plugin_roots`, or, in a SMAPpy that does not read that group, once `python -m locmofitpy.smappy_setup` has added it to the plugin roots. The fit is LocMoFitPy's `run_locmofit`; this file only maps SMAPpy's table and region onto it and the result back onto region values.

**Updates.** LocMoFitPy, this file with it, is brought to its newest release on PyPI before the first fit of each SMAPpy session, unless SMAPpy's automatic update check is off (*Preferences > General*); with it off, LocMoFitPy is updated by `pip install --upgrade LocMoFitPy` in SMAPpy's Python. A copy installed from GitHub (as before the releases) is replaced by the release. The new version is installed before anything of LocMoFitPy is imported, so the fit runs on it at once. An editable install (a checkout) is never updated here. This file reads only the standard library and SMAPpy until the fit, because what it imports of LocMoFitPy would stay the old version until SMAPpy restarts.

**Compilations.** A fit compiles once per setup and size class in a session (LocMoFitPy's `DESIGN.md`). Those compilations are kept on disk in JAX's persistent compilation cache, in the folder `locmofit_jax_cache` of SMAPpy's configuration folder, so a later session loads them instead of compiling again; a folder already set in JAX_COMPILATION_CACHE_DIR is kept.

**Per region.** `per_region = True`: it runs on the view, once per ROI, or once per cluster, and the fitted values become columns of the region table, so *Filter ROIs*, *Sort ROIs*, histograms and *Regions to column* use them.

**The data.** Positions are `x_nm`, `y_nm` and, with `z_err_nm`, `z_nm` (a 3D fit; otherwise 2D, from the first two coordinates of the model). The precisions are `x_err_nm` and `y_err_nm` where the table has them, else `xy_err_nm` for both. The table is the one the layer shows: blinks on a grouped layer, localizations on an ungrouped one.

**The field of view.** The background is uniform over the field of view, so its volume enters the likelihood. It is what the localizations were cut to: in a run per ROI the ROI, and on the view the ROI drawn on it and, while plugins use the slab, the 3D view's slab. Its area is the ROI's, else the slab's footprint; in 3D times a depth: *depth*, or for 0 the slab's thickness, else the ROI's size, as SMAP's LocMoFit takes its height. With neither (a cluster, or the view uncut), LocMoFitPy's default, the localizations' bounding box.

**Starting values and priors.** Each model starts from LocMoFitPy's own starting values: estimated from the localizations (in 3D the position, the axis and the shape; in 2D the position, and with an axis from the ROI's angle, below, a side view along it: every part's position, size and curvature, `z2` and the shares) or, where it has no estimate, the model's defaults; every quantity has its default prior and is fitted (no values are held or tied). In 2D, in an ROI whose angle has been set (by hand, from its `direction` line, or by a method: the ROI's own frame, `SiteFrame`), the axis starts in the image plane along the frame's −y, 90° clockwise from the ROI's angle in `x_nm`, `y_nm` (counterclockwise on the screen, where y points down): a line drawn along the membrane puts the cell's side there, as SMAP's LocMoFit fits of yeast endocytic sites take it (the ring at +y′, the cap toward −y′). A cap's axis points toward its apex (LocMoFitPy's default priors on a cap's κ′ and on `SpCapRing`'s `z2` state that convention), so for `SpCapRing` the line's side decides where the cap is sought: reverse the line in the ROI manager to turn it over. An ROI's angle says the site is seen from the side, so the axis is also held near the image plane, by the Watson girdle `Watson(0, 0, -1000)` (its tilt out of the plane with SD ≈ 1.3°), as the yeast fits hold it: a 2D projection hardly determines that tilt, and without it the axis turned out of the plane by up to 88° and 9 of the 20 yeast LateSites fits stopped at the iteration limit, against 3 with it (LocMoFitPy's DESIGN.md). Its turn within the plane stays free. Elsewhere (3D, an ROI never turned, a cluster, the view) the axis is estimated in 3D and starts along z in 2D. The model points are generated from the model's default sizes, not from the estimated ones, so that every site has the same number of points and the fits compile once per size class rather than once per estimated size.

**Structures.** Besides the geometric models, *model* offers LocMoFitPy's structures named for biology, each a model with its own priors and staged fit (LocMoFitPy's `run_locmofit` of a `Structure`; LocMoFit.jl's DESIGN.md, Structures named for biology). *yeast endocytic site* is a `SpCapRing` in 2D in an ROI whose angle has been set, the line drawn along the membrane: its axis is the ROI's, below, from the ring toward the cap; the ring's position and radius, the cap's apex along the axis (`z2`) and the shares start from LocMoFitPy's side-view estimate along it; the cap stays coaxial with the ring, the axis in the image plane and within about 25° of the ROI's (a Bingham density), the cap's size most probably a 40 nm half-sphere's; stage 1 holds the cap as that half-sphere and ties the two blurs, stage 2 frees everything, from stage 1's fit. A single fit of `SpCapRing` from the same start ends in a worse optimum on some crowded sites. Until version 8 this was the protocol *staged (yeast LateSites)* (from version 5; until version 6 with a middle stage that freed the cap's shape with the blurs still tied, and until version 5 from a fixed start: the ring 62.5 nm from the ROI's center on the far side from the cell, the cap's apex 182.5 nm along the axis). Its values are the last stage's, `iterations` the stages' sum and `converged` the last stage's.

**Values.** Each component in the world frame: its position `x`, `y`, `z`, axis angles `theta`, `phi` (radians) shape (`r`; or `s`, `kappa`, `curvature`, `radius`, `alpha`, `area`) and blur `sigma`, with the component's number appended for a composite (`r1`, `sigma1`, `r2`, `sigma2`); then `signal_fraction`, the components' shares `w1`, `w2`, …, `loss`, `iterations` and `converged`.

**Drawn over the ROI.** The fitted components are returned as overlays, which the ROI manager draws over each ROI, dotted (`outlines`): a ring as its circle, a cap as its profile through its axis and its rim, projected onto the image plane. Seen from the side, a ring and a cap's rim are lines across the axis and the profile is the cap's outline. Around each, the edge of its region widened by its blur |σ| (one standard deviation), so that the blur shows as a band. A picture only; ROIs measured before version 11 have none until measured again.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from importlib import metadata
from typing import Any

import numpy as np
from smappy import updates
from smappy.config import config_dir
from smappy.plugins import Context, Plot, Plugin, Result, param, register
from smappy.view3d import Slab

STRUCTURES = [
    "yeast endocytic site"
]  # LocMoFitPy's structures (list_structures), fitted in their stages
MODELS = ["Ring", "SphericalCap", "DoubleRing", "SpCapRing", *STRUCTURES]
FIGURE_POINTS = 3000

DISTRIBUTION = "LocMoFitPy"
RELEASES = f"https://pypi.org/pypi/{DISTRIBUTION}/json"
MISSING = f"LocMoFit needs LocMoFitPy: install it into SMAPpy's Python (pip install {DISTRIBUTION})"
_asked = False  # whether this session has asked PyPI yet
JAX_CACHE = "locmofit_jax_cache"  # a folder in SMAPpy's configuration folder
IN_PLANE = -1000.0  # the Watson girdle's kappa on an axis started from the ROI's angle: its tilt out of the image plane has SD 1/sqrt(2000) rad, about 1.3 degrees


def installed_source() -> tuple[str | None, bool, bool]:
    """The installed version of LocMoFitPy (None when it is not installed), whether it was installed from a URL rather than from PyPI (a GitHub commit, a checkout or a wheel file), and whether it is an editable install, from its package metadata without importing it."""
    try:
        distribution = metadata.distribution(DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return None, False, False
    text = distribution.read_text("direct_url.json")
    info = json.loads(text) if text else {}
    editable = bool(info.get("dir_info", {}).get("editable"))
    return distribution.version, bool(info), editable


def newest_release(timeout: float = 5.0) -> str | None:
    """The newest release of LocMoFitPy on PyPI; None while there is none."""
    request = urllib.request.Request(
        RELEASES, headers={"User-Agent": "smappy-locmofit"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)["info"]["version"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def update_locmofitpy(report) -> str:
    """Install LocMoFitPy's newest release from PyPI when the installed copy is another version or was not installed from PyPI (an install from GitHub, as before the releases), with SMAPpy's own installer (this Python's pip, else uv's pip aimed at it); what was done, in a sentence. An editable install is left alone."""
    version, from_url, editable = installed_source()
    if editable:
        return "LocMoFitPy is an editable install (a checkout), so it is not updated here: update the checkout with git pull"
    newest = newest_release()
    if newest is None:
        return "LocMoFitPy has no release on PyPI yet, so it is not updated"
    if version == newest and not from_url:
        return f"LocMoFitPy is up to date ({newest})"
    from smappy.torch_install import installer

    # pip and uv both count a copy from a URL as the release of the same version and keep it under --upgrade; only a forced reinstall replaces it, and of LocMoFitPy alone, since its dependencies are the release's
    how = (
        ["--force-reinstall", "--no-deps"]
        if version == newest
        else ["--upgrade"]
    )
    report(f"installing LocMoFitPy {newest} from PyPI")
    done = subprocess.run(
        [*installer(), *how, f"{DISTRIBUTION}=={newest}"],
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        raise RuntimeError(
            f"installing LocMoFitPy failed:\n{done.stderr or done.stdout}"
        )
    importlib.invalidate_caches()
    return f"LocMoFitPy {newest} installed"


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


def outlines(components, n: int = 64) -> list[dict[str, Any]]:
    """The fitted components as lines in the image plane (`x_nm`, `y_nm`), which the ROI manager draws over the ROI (SMAPpy's `Result.overlays`): a ring as its circle, a cap as its profile through its axis (from rim to apex to rim, in the plane of the axis and of the direction across it in the image plane) and its rim; seen from the side, a ring and a rim are lines across the axis. Then each component's blur: the edge of its region in the image plane (the ring's projected circle, the cap's profile closed by its rim) widened by its blur |σ|, one standard deviation (`blurred`). `n` points per circle and per half of a profile."""
    out = []
    for c in components:
        pos, axis = (
            np.asarray(c["position"], float),
            np.asarray(c["axis"], float),
        )
        across = np.array([-axis[1], axis[0], 0.0])
        if (
            np.linalg.norm(across) < 1e-9
        ):  # an axis along z: any direction across it
            across = np.array([1.0, 0.0, 0.0])
        e1 = across / np.linalg.norm(across)
        e2 = np.cross(axis, e1)
        phi = np.linspace(0.0, 2 * math.pi, n + 1)
        if "r" in c:
            ring = pos + c["r"] * (
                np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2)
            )
            out.append(
                {
                    "kind": "line",
                    "points": ring[:, :2].tolist(),
                    "label": "ring",
                }
            )
            out.append(
                {
                    "kind": "line",
                    "points": blurred(ring[:, :2], c["sigma"]).tolist(),
                    "label": "ring's blur",
                }
            )
        elif "kappa" in c:
            # LocMoFitPy's cap (`SphericalCap.local_points`): the point at depth h ∈ [0, 2] lies s·κ′·h below the apex along the axis, s·√(h(2 − κ′²h)) from it
            s, kappa = c["s"], c["kappa"]
            h = np.linspace(0.0, 2.0, n + 1)
            rho = s * np.sqrt(np.maximum(h * (2 - kappa**2 * h), 0.0))
            depth = -s * kappa * h
            half = pos + np.outer(depth, axis)
            profile = np.vstack(
                [(half - np.outer(rho, e1))[::-1], half + np.outer(rho, e1)]
            )
            rim = (
                pos
                + depth[-1] * axis
                + rho[-1]
                * (np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2))
            )
            out.append(
                {
                    "kind": "line",
                    "points": profile[:, :2].tolist(),
                    "label": "cap",
                }
            )
            out.append(
                {
                    "kind": "line",
                    "points": rim[:, :2].tolist(),
                    "label": "cap's rim",
                }
            )
            out.append(
                {
                    "kind": "line",
                    "points": blurred(
                        np.vstack([profile, rim])[:, :2], c["sigma"]
                    ).tolist(),
                    "label": "cap's blur",
                }
            )
    return out


def blurred(points: np.ndarray, sigma: float, n: int = 32) -> np.ndarray:
    """The edge of a convex region in the plane, given by `points` on it, widened by |`sigma`|: the convex hull of the points each surrounded by a circle of that radius (`n` points), closed. A component's region in the image plane is convex (a projected circle; a cap's profile closed by its rim, a circular segment), so this is its sum with a disc of radius |σ|."""
    t = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    disc = abs(sigma) * np.column_stack([np.cos(t), np.sin(t)])
    return convex_hull((points[:, None, :] + disc[None]).reshape(-1, 2))


def convex_hull(points: np.ndarray) -> np.ndarray:
    """The convex hull of points in the plane, counterclockwise and closed (Andrew's monotone chain)."""
    p = np.unique(points, axis=0)

    def chain(seq):
        h: list[np.ndarray] = []
        for q in seq:
            while (
                len(h) >= 2
                and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1])
                - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0])
                <= 0
            ):
                h.pop()
            h.append(q)
        return h

    hull = chain(p)[:-1] + chain(p[::-1])[:-1]
    return np.array(hull + hull[:1])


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


@dataclass
class LocMoFitSettings:
    model: str = param(
        "Ring",
        label="model",
        choices=MODELS,
        help="the geometric model fitted to each site, or a structure (yeast endocytic site: SpCapRing in 2D in an ROI with an angle, in two stages, the cap held as a half-sphere, then everything free)",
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
        500,
        label="iterations",
        min=1,
        advanced=True,
        help="the most BFGS iterations of a fit (of each stage of a structure's)",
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
    version = "11"  # 2: LocMoFitPy's priors on every quantity (2026-11-17); 3: the half-normal prior on the blur; 4: a blur per component (both 2026-11-29); 5: the default priors on a cap's κ′ and SpCapRing's z2, and in 2D the axis from the ROI's angle, held near the image plane; the staged yeast LateSites protocol (2026-12-02); 6: in 2D with the ROI's angle, the start estimated along the axis (a side view), also in place of the staged protocol's fixed start (2026-12-03); 7: the staged protocol in two stages, its middle stage dropped (2026-12-03); 8: at most 500 iterations by default, not 200 (2026-12-03); 9: the staged protocol becomes LocMoFitPy's structure yeast endocytic site, a choice of model (2026-12-03); 10: LocMoFitPy's start selects the localizations around their geometric median, so that a site's fit does not depend on how it is turned in the image (2026-12-04); 11: the fitted components drawn over the ROI in the ROI manager (2026-12-04)

    def run(self, ctx: Context, settings: LocMoFitSettings) -> Result:
        global _asked
        if not _asked and updates.automatic():
            _asked = True
            try:
                ctx.report(update_locmofitpy(ctx.report))
            except (OSError, RuntimeError) as error:
                # offline, PyPI slow, or the install failed: fit with what is installed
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
        staged = settings.model in STRUCTURES
        if staged:
            if axis is None:
                raise ValueError(
                    f"a {settings.model} is fitted in 2D in an ROI whose angle has been set (its line drawn along the membrane)"
                )
            result = lmf.run_locmofit(
                settings.model, positions, precisions, axis=axis, **options
            )
            stages = result["stages"]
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
                ", in stages: "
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
            overlays=outlines(result["components"]),
            data={"result": result},
            settings=settings,
            title=f"LocMoFit: {settings.model}",
        )
