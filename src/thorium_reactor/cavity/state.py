"""The state of a cavity on the host: to keep, and to continue from on another mesh."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class State:
    """Arrays of ``(parts, nz, ny, nx)``. A velocity component sits on the upper faces of the cells."""

    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    pressure: np.ndarray
    scalars: np.ndarray
    flux: np.ndarray
    multiplication: float
    #: Whether the power was held and the multiplication factor looked for, or the other way round.
    holding_power: bool
    lid_speed: float
    time_s: float

    def shape(self) -> tuple[int, ...]:
        return self.pressure.shape[1:]


def resample(values: np.ndarray, shape: tuple[int, int, int], face_axis: int | None = None) -> np.ndarray:
    """One array of ``(nz, ny, nx)`` on another mesh of the same box, by linear interpolation along each axis.

    ``face_axis`` is the axis along which the values sit on the upper faces of the cells.
    """
    for axis, count in enumerate(shape):
        old = values.shape[axis]
        if old == count:
            continue
        on_faces = axis == face_axis
        if on_faces:
            # The wall at the low end is a face as well, but is not stored.
            wall = np.zeros_like(np.take(values, [0], axis=axis))
            values = np.concatenate([wall, values], axis=axis)
            position = (np.arange(count) + 1) * old / count
        else:
            position = np.clip((np.arange(count) + 0.5) * old / count - 0.5, 0, old - 1)
        below = (
            np.minimum(position.astype(int), values.shape[axis] - 2)
            if values.shape[axis] > 1
            else 0 * position.astype(int)
        )
        above = np.minimum(below + 1, values.shape[axis] - 1)
        weight = (position - below).astype(values.dtype).reshape([-1 if a == axis else 1 for a in range(3)])
        values = np.take(values, below, axis=axis) * (1 - weight) + np.take(values, above, axis=axis) * weight
    return values
