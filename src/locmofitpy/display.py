"""Ways to show a fit's result (`run_locmofit`'s dict): one number per name (`flat_values`), for a table of many sites, and its components as lines and regions in the image plane (`outlines`), to draw over the localizations. NumPy only; nothing here is part of the fit."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def flat_values(result: dict) -> dict[str, float]:
    """A fit's result as one number per name: each component in the world frame (its position `x`, `y`, `z` and every other value but its axis vector, with the component's number appended for a composite: `x1`, `r1`, `sigma2`, …), then `signal_fraction` (NaN without a background), the components' shares `w1`, `w2`, … for a composite, `loss`, `iterations` and `converged` (1.0 when the fit's `retcode` is `Success`, else 0.0)."""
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


def outlines(components, n: int = 64) -> list[dict[str, Any]]:
    """The fitted components (a result's `components`) in the image plane (x, y; nm), each a dict with `kind`, `points` and `label`: a ring as its circle (`"line"`), a cap as its profile through its axis (from rim to apex to rim, in the plane of the axis and of the direction across it in the image plane) and its rim (both `"line"`); seen from the side, a ring and a rim are lines across the axis. Then each component's blur as a region (`"polygon"`): its region in the image plane (the ring's projected circle, the cap's profile closed by its rim) widened by its blur |σ|, one standard deviation (`blurred`). `n` points per circle and per half of a profile. The kinds and keys are those of SMAPpy's `Result.overlays`."""
    out = []
    for c in components:
        pos = np.asarray(c["position"], float)
        axis = np.asarray(c["axis"], float)
        across = np.array([-axis[1], axis[0], 0.0])
        if np.linalg.norm(across) < 1e-9:  # an axis along z
            across = np.array([1.0, 0.0, 0.0])
        e1 = across / np.linalg.norm(across)
        e2 = np.cross(axis, e1)
        phi = np.linspace(0.0, 2 * math.pi, n + 1)
        circle = np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2)
        if "r" in c:
            ring = (pos + c["r"] * circle)[:, :2]
            out.append(line(ring, "ring"))
            out.append(region(blurred(ring, c["sigma"]), "ring's blur"))
        elif "kappa" in c:
            # the cap's points (`SphericalCap.local_points`): at depth h ∈ [0, 2], s·κ′·h below the apex along the axis and s·√(h(2 − κ′²h)) from it
            s, kappa = c["s"], c["kappa"]
            h = np.linspace(0.0, 2.0, n + 1)
            rho = s * np.sqrt(np.maximum(h * (2 - kappa**2 * h), 0.0))
            depth = -s * kappa * h
            half = pos + np.outer(depth, axis)
            profile = np.vstack(
                [(half - np.outer(rho, e1))[::-1], half + np.outer(rho, e1)]
            )[:, :2]
            rim = (pos + depth[-1] * axis + rho[-1] * circle)[:, :2]
            out.append(line(profile, "cap"))
            out.append(line(rim, "cap's rim"))
            out.append(
                region(
                    blurred(np.vstack([profile, rim]), c["sigma"]),
                    "cap's blur",
                )
            )
    return out


def line(points: np.ndarray, label: str) -> dict[str, Any]:
    return {"kind": "line", "points": points.tolist(), "label": label}


def region(points: np.ndarray, label: str) -> dict[str, Any]:
    """A closed region, its corners without the first repeated at the end."""
    return {"kind": "polygon", "points": points[:-1].tolist(), "label": label}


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
