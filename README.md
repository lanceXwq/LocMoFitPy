# LocMoFitPy

[![CI](https://github.com/lanceXwq/LocMoFitPy/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/lanceXwq/LocMoFitPy/actions/workflows/CI.yml?query=branch%3Amain)

> [!WARNING]
> LocMoFitPy is experimental: it is under active development, and its API may change without notice.

## Overview

LocMoFitPy fits a geometric model to the localizations of one site in single-molecule localization microscopy (SMLM) data, in 2D or 3D. The models are a ring, a spherical cap, and composites of them, such as two rings (`DoubleRing`) or a cap above a ring (`SpCapRing`). Each model is a dense set of points; a localization's likelihood is a Gaussian mixture over those points, with each localization's own precision and a fitted blur (one per component of a composite), mixed with a uniform background. The fit maximizes the posterior, with a prior on every fitted quantity, by BFGS on JAX, compiled once per model and size class and reused for every site. Starting values are estimated from the localizations unless given.

LocMoFitPy is the Python port of [LocMoFit.jl](https://github.com/lanceXwq/LocMoFit.jl) and gives the same results; `JULIA_DIFFERENCES.md` lists how the two differ. It ships a plugin for [SMAPpy](https://github.com/ries-lab/SMAPpy) and can be called from MATLAB.

## Installation

Install it from PyPI with pip, into Python 3.12 to 3.15:

```sh
pip install LocMoFitPy
```

On Linux with an NVIDIA GPU, add JAX's CUDA support with the `cuda12` or `cuda13` extra (`pip install "LocMoFitPy[cuda12]"`). The newest code, ahead of the releases, installs from GitHub: `pip install "LocMoFitPy @ git+https://github.com/lanceXwq/LocMoFitPy"`. To develop it, clone the repository and use [pixi](https://pixi.sh): `pixi run -e dev python -m pytest tests -k "not cuda12"` runs the tests.

### In SMAPpy

LocMoFitPy ships the *LocMoFit* plugin for [SMAPpy](https://github.com/ries-lab/SMAPpy). Install LocMoFitPy into SMAPpy's Python, then run `locmofitpy.smappy_setup` once with that Python, which tells SMAPpy where the plugin is. Close SMAPpy first.

If SMAPpy is installed as a uv tool (as SMAPpy's installation guide does it), on macOS or Linux:

```sh
uv tool install --python 3.13 smappy-smlm --with LocMoFitPy
"$(uv tool dir)/smappy-smlm/bin/python" -m locmofitpy.smappy_setup
```

On Windows (PowerShell):

```powershell
uv tool install --python 3.13 smappy-smlm --with LocMoFitPy
& "$(uv tool dir)\smappy-smlm\Scripts\python.exe" -m locmofitpy.smappy_setup
```

The first line works whether SMAPpy is installed already or not, and records LocMoFitPy with SMAPpy, so that SMAPpy's *Help > Check for updates… > Update and restart* keeps it. A plain `uv tool upgrade smappy-smlm`, or `uv tool install smappy-smlm` without `--with LocMoFitPy`, removes it again. The first line also removes a PyTorch that SMAPpy's *Install PyTorch* put there; install it again from SMAPpy if you learn PSFs.

If SMAPpy is installed with pip, in its environment:

```sh
python -m pip install LocMoFitPy
python -m locmofitpy.smappy_setup
```

The plugin is then in SMAPpy's Plugins menu under *Analysis > Measure > LocMoFit*. Before the first fit of each SMAPpy session it installs LocMoFitPy's newest release from PyPI if there is a newer one, unless SMAPpy's automatic update check is off (*Preferences > General*); then update it with `pip install --upgrade LocMoFitPy` in SMAPpy's Python. Once SMAPpy finds plugins shipped in packages by itself (proposed to SMAPpy), `smappy_setup` will no longer be needed.

## Example

Fit a ring to the simulated site in `notebooks/data`, from the repository's root folder:

```python
import numpy as np
from locmofitpy import run_locmofit

d = np.genfromtxt("notebooks/data/ring.csv", delimiter=",", names=True)
locs = np.column_stack([d["x_nm"], d["y_nm"], d["z_nm"]])  # (N, 3) positions, nm
precs = np.column_stack([d["x_err_nm"], d["y_err_nm"], d["z_err_nm"]])  # (N, 3) precisions (standard deviations), nm

fit = run_locmofit("Ring", locs, precs)
fit["components"][0]  # the ring's position, axis, radius and blur
fit["signal_fraction"]  # the share of localizations that are not background
```

The docstring of `run_locmofit` describes its options: the models, starting values, priors, held and tied parameters, 2D data and float32.

## Documentation

- `run_locmofit`'s docstring (`help(run_locmofit)`) — how to call a fit and what it returns.
- `run_locmofit.m` — calling LocMoFitPy from MATLAB.
- `DESIGN.md` — why the code is implemented the way it is, with the measurements behind each choice.
- `JULIA_DIFFERENCES.md` — how LocMoFitPy differs from LocMoFit.jl. The differences from MATLAB LocMoFit are in LocMoFit.jl's `MATLAB_DIFFERENCES.md`.

## License

MIT; see `LICENSE`.
