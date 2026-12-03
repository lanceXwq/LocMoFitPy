"""Structures named for biology (as LocMoFit.jl's structures.jl): a geometric model with what is known about it and how to fit it, so that a user names the structure and gets the recommended fit, while the geometric models stay generic. `run_locmofit` fits one in its stages."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .models import SpCapRing
from .priors import Bingham, Fixed, LogNormal, ParamToFit, Tied, Watson


@dataclass(frozen=True)
class Structure:
    """A biological structure: a geometric `model`; `priors(axis)`, the `params` (a dict of `ParamToFit`) that hold in every stage, given the structure's axis `(theta, phi)`; `stages`, a tuple of dicts of `ParamToFit`, what each stage holds, ties or starts at on top of `priors`; and the `point_params` of every stage. `run_locmofit` fits it in its stages: the first from the estimate along the axis, every later one from the previous fit (`params_from`). As LocMoFit.jl's `Structure`."""

    name: str
    model: Any
    priors: Callable[[tuple[float, float]], dict[str, ParamToFit]]
    stages: tuple[Mapping[str, ParamToFit], ...]
    point_params: Mapping[str, float] = field(default_factory=dict)


def YeastEndocyticSite() -> Structure:  # noqa: N802 (the name of the structure, as in LocMoFit.jl)
    """A yeast endocytic site seen from the side in 2D: a `SpCapRing`, the ring at the coat's base and the cap at the invagination's tip on one axis, which `run_locmofit` takes as `axis`, pointing from the ring toward the cap, into the cell (in SMAPpy, perpendicular to the line a biologist draws along the membrane, across the ring: the ROI's angle). Its priors, in every stage: the axis held in the image plane (a Watson girdle with kappa = −1000, a tilt of about 1.3°) and turned at most about 25° from the given one (a Watson density about it, with kappa = 1/(2·(25°)²)), together one Bingham density; the cap coaxial with the ring (`x2`, `y2` and `axis2` held at 0); the cap's size `s2` under `LogNormal(log(40/√2) + 0.2², 0.2)`, most probably a 40 nm half-sphere's; and SpCapRing's own default priors on `z2` and κ′. Its stages: (1) the cap held as a 40 nm half-sphere (`s2` = 40/√2 nm, κ′ = 1/√2) and the two blurs tied, from the estimate along the given axis; (2) everything free. The points are generated for a ring of 50 nm and the half-sphere in both, so that sites share one point count. As LocMoFit.jl's `YeastEndocyticSite()` (its DESIGN.md, Structures named for biology)."""
    s, kappa = 40 / math.sqrt(2), 1 / math.sqrt(2)

    def priors(axis):
        return {
            "axis1": ParamToFit(
                Bingham(
                    Watson(0.0, 0.0, -1e3),
                    Watson(*axis, 1 / (2 * math.radians(25) ** 2)),
                )
            ),
            "x2": ParamToFit(0.0, Fixed()),
            "y2": ParamToFit(0.0, Fixed()),
            "axis2": ParamToFit((0.0, 0.0), Fixed()),
            "s2": ParamToFit(LogNormal(math.log(s) + 0.2**2, 0.2)),
        }

    stages = (
        {
            "s2": ParamToFit(s, Fixed()),
            "kappa2": ParamToFit(kappa, Fixed()),
            "sigma2": ParamToFit(Tied("sigma1")),
        },
        {},
    )
    return Structure(
        "yeast endocytic site",
        SpCapRing(),
        priors,
        stages,
        {"r1": 50.0, "s2": s},
    )


_STRUCTURES = {"yeastendocyticsite": YeastEndocyticSite}
_CANONICAL = ("yeast endocytic site",)


def list_structures() -> tuple[str, ...]:
    """The structures' names."""
    return _CANONICAL


def get_structure(name: str) -> Structure | None:
    """The structure named `name` (case-insensitive, spaces and underscores ignored, so that `"yeast endocytic site"` and `"YeastEndocyticSite"` both name it), or None."""
    key = name.strip().lower().replace(" ", "").replace("_", "")
    return _STRUCTURES[key]() if key in _STRUCTURES else None
