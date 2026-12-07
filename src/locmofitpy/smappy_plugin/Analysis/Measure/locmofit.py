"""LocMoFit: a geometric model fitted to the localizations of a site, as a SMAPpy plugin. Part of LocMoFitPy, outside SMAPpy's package: SMAPpy scans this folder (`locmofitpy/smappy_plugin`) through LocMoFitPy's entry point `smappy.plugin_roots`, or, in SMAPpy 0.7.14 and earlier, once `python -m locmofitpy.smappy_setup` has added it to its plugin roots. The fit is LocMoFitPy's `run_locmofit`; this file maps SMAPpy's table and region onto it and the result back. Design and history: LocMoFitPy's DESIGN.md (The SMAPpy plugin).

**Updates.** Before the first fit of each SMAPpy session, unless SMAPpy's automatic update check is off (*Preferences > General*), LocMoFitPy is brought to its newest release on PyPI (a copy from GitHub is replaced too; an editable install is left alone). It is installed before anything of LocMoFitPy is imported, so this file reads only the standard library, NumPy and SMAPpy until then.

**Compilations** are kept on disk in JAX's persistent compilation cache, in `locmofit_jax_cache` in SMAPpy's configuration folder, unless JAX_COMPILATION_CACHE_DIR names another.

**Per region.** It runs on the view, once per ROI, or once per cluster; the fitted values become columns of the region table.

**The data.** Positions `x_nm`, `y_nm`, and `z_nm` with `z_err_nm` (a 3D fit; otherwise 2D). Precisions `x_err_nm`, `y_err_nm`, else `xy_err_nm` for both. The table is the one the layer shows: blinks on a grouped layer.

**The field of view** (the background's volume): what the localizations were cut to, the ROI, else the drawn ROI and the 3D view's slab; in 3D times *depth*, else the slab's thickness, else the ROI's size. With neither, LocMoFitPy's default, the localizations' bounding box.

**Starting values and priors.** LocMoFitPy's own: estimated from the localizations, every quantity free under its default prior. In 2D, in an ROI whose angle has been set, the axis starts in the image plane at the ROI's angle − 90° (the frame's −y: a line drawn along the membrane puts the cell's side there) and is held near that plane by `Watson(0, 0, IN_PLANE)`; the rest of the start is estimated along it (a side view). The model points come from the model's default sizes, so that every site has the same point count and compiles once per size class.

**Structures.** *model* also offers LocMoFitPy's structures (*yeast endocytic site*: a `SpCapRing` in 2D in an ROI whose angle has been set, fitted in its stages along that axis). Its values are the last stage's, `iterations` the stages' sum.

**Values.** LocMoFitPy's `flat_values`: each component's position, axis angles, shape and blur (numbered for a composite), `signal_fraction`, the shares, `loss`, `iterations`, `converged`.

**Drawn over the ROI.** The ROI manager draws LocMoFitPy's `outlines` over each ROI: a ring's circle, a cap's profile and rim, and each component's blur as a shaded region (a polygon), where SMAPpy draws polygons (releases after 0.7.14); in earlier ones, no blur.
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
from smappy.roi_manager.core import OVERLAY_KINDS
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
    version = "12"  # 12: the blur drawn as a shaded region (2026-12-07); the earlier versions are listed in LocMoFitPy's DESIGN.md (The SMAPpy plugin, versions)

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
        values = lmf.flat_values(result)
        values["iterations"] = float(sum(f["iterations"] for f in stages))
        points = np.asarray(result["model_points"])[:, : positions.shape[1]]
        done = ", ".join(
            f"{f['retcode']} after {f['iterations']} iterations"
            for f in stages
        )
        text = (
            f"{settings.model}, {len(positions)} localizations in {positions.shape[1]}D"
            + ("" if axis is None else ", axis from the ROI's angle")
            + f": {done}"
        )
        return Result(
            text=text,
            plot=figure(positions, points),
            values=values,
            overlays=[
                o
                for o in lmf.outlines(result["components"])
                if o["kind"] in OVERLAY_KINDS
            ],
            data={"result": result},
            settings=settings,
            title=f"LocMoFit: {settings.model}",
        )
