"""What the transport kernels are given and what they return."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Stencil:
    """The finite-volume operator as non-negative transfer rates.

    Cells are flattened to ``axial * radial_cells + radial``. Cell ``k`` loses
    ``loss[k] * u[k]`` to its neighbours and the outlet and gains
    ``rate[k] * u[k + offset]`` for every ``(offset, rate)`` in ``gains``. Rates
    are zero wherever ``k + offset`` is not a neighbour of ``k``, so the terms
    can run over the flat array, and over stacked fields, without row breaks.

    The mesh is a tensor product, so apart from rounding the radial rates are the
    same in every row and the axial rates the same in every column.
    """

    volumes: np.ndarray
    loss: np.ndarray
    gains: tuple[tuple[int, np.ndarray], ...]
    outlet: slice
    outlet_rates: np.ndarray


@dataclass(slots=True)
class BlockIntegrals:
    """Per-field diagnostics of one block of steps, already weighted by dt."""

    mass_s: np.ndarray
    outlet: np.ndarray
    limiter: np.ndarray
    minimum: float
