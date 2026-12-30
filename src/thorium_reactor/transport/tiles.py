"""The transport stencil as one OpenCL kernel that takes whole time steps on tiles.

An array library launches every term of every Runge-Kutta stage separately, some
sixty launches per step, and each one streams its operands from memory. Here a
work group copies a tile of a field and its surroundings into the GPU's local
memory and takes the step there; see ``kernels/transport.cl``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from thorium_reactor.accelerators import BackendUnavailable
from thorium_reactor.opencl_device import OpenCLDevice
from thorium_reactor.transport.stencil import BlockIntegrals, Stencil

_TOTALS = 4
#: Cells one dispatch updates at most, which keeps it well under the time a driver allows.
_DISPATCH_CELLS = 1 << 28


class TileShape(NamedTuple):
    """Cells along the radius and the axis, steps per launch, and work items per tile."""

    width: int
    height: int
    steps: int
    group: int

    def interior(self) -> tuple[int, int]:
        """Cells a tile advances, along the axis and the radius; the rest is halo."""
        return self.height - 6 * self.steps, self.width - 6 * self.steps

    def local_cells(self) -> int:
        """Cells of one local array, which has a spare row at either end."""
        return self.width * (self.height + 2)


#: The first that a device can run is used. Of the sixteen timed on an Arc Pro B70,
#: the first was the fastest up to 600,000 values and within 7% of it up to 10 million.
#: It needs more local memory than an RTX 5060 Ti has; of the shapes that fit there,
#: the second is the fastest on 10 million values and 12% behind on 600,000.
TILE_SHAPES = (
    TileShape(64, 48, 2, 512),
    TileShape(64, 32, 1, 512),
    TileShape(64, 32, 1, 256),
    TileShape(32, 32, 1, 128),
    TileShape(32, 16, 1, 64),
)


def tile_shape(device: OpenCLDevice) -> TileShape:
    limits = device.device
    for shape in TILE_SHAPES:
        local_bytes = 2 * shape.local_cells() * device.real.itemsize
        if shape.group <= limits.max_work_group_size and local_bytes <= limits.local_mem_size:
            return shape
    raise BackendUnavailable(
        f"{device.device_label} allows {limits.max_work_group_size} work items and {limits.local_mem_size:,} bytes of "
        "local memory per work group, which is too little for the transport kernel."
    )


def _tile_grid(shape: TileShape, axial_cells: int, radial_cells: int) -> tuple[int, int]:
    rows, columns = shape.interior()
    return math.ceil(axial_cells / rows), math.ceil(radial_cells / columns)


def tile_kernel_bytes(device: OpenCLDevice, shape: tuple[int, int, int]) -> int:
    """Device memory of a :class:`TileKernel` for ``(fields, axial, radial)``, counted from its arrays."""
    field_count, axial_cells, radial_cells = shape
    axial_tiles, radial_tiles = _tile_grid(tile_shape(device), axial_cells, radial_cells)
    # The state before and after a launch and the source of every field; the
    # losses and volumes that all fields share; the rates along either axis.
    values = axial_cells * radial_cells * (3 * field_count + 2)
    values += 2 * axial_cells + 3 * radial_cells + field_count
    values += _TOTALS * field_count * axial_tiles * radial_tiles
    return values * device.real.itemsize


class TileKernel:
    """Advances independent fields on one device; the interface of the solver's other kernels."""

    def __init__(
        self,
        device: OpenCLDevice,
        stencil: Stencil,
        reaction_vector: np.ndarray,
        source: np.ndarray,
        fields: np.ndarray,
        positivity_floor: float,
    ) -> None:
        self._device = device
        self._shape = field_count, axial_cells, radial_cells = fields.shape
        self._tile = tile = tile_shape(device)
        axial_tiles, radial_tiles = _tile_grid(tile, axial_cells, radial_cells)
        self._tiles_per_field = axial_tiles * radial_tiles
        self._tiles = field_count * self._tiles_per_field
        program = device.program("transport.cl", self._defines(positivity_floor))

        rates = {offset: rate.reshape(axial_cells, radial_cells) for offset, rate in stencil.gains}
        none = np.zeros((axial_cells, radial_cells))
        # The radial rates are the same in every row and the axial ones in every
        # column. With one radial cell the axial neighbours are one element away.
        inner, outer = (none, none) if radial_cells == 1 else (rates.get(-1, none), rates.get(1, none))
        below, above = rates.get(-radial_cells, none), rates.get(radial_cells, none)
        # OpenCL does not keep the buffers of a kernel alive, so all of them stay referenced here.
        self._constants = [
            self._upload(values)
            for values in (
                source,
                stencil.loss,
                stencil.volumes,
                np.concatenate([inner[0], outer[0]]),
                np.concatenate([below[:, 0], above[:, 0]]),
                stencil.outlet_rates,
                reaction_vector,
            )
        ]
        self._states = [self._upload(fields), device.buffer(fields.shape)]
        self._totals = device.buffer((self._tiles, _TOTALS))
        self._dt: float | None = None
        self._outlet_row = stencil.outlet.start // radial_cells
        local_bytes = tile.local_cells() * device.real.itemsize
        self._kernels = []
        for before, after in (self._states, self._states[::-1]):
            kernel = device.cl.Kernel(program, "advance_tiles")
            integers = (axial_cells, radial_cells, axial_tiles, radial_tiles, self._outlet_row)
            arguments = [before, after, *self._constants, *map(np.int32, integers)]
            for position, argument in enumerate(arguments):
                kernel.set_arg(position, argument)
            self._step_arguments = len(arguments)
            kernel.set_arg(self._step_arguments + 2, self._totals)
            for spare in (3, 4):
                kernel.set_arg(self._step_arguments + spare, device.cl.LocalMemory(local_bytes))
            self._kernels.append(kernel)

    def _defines(self, positivity_floor: float) -> Mapping[str, str]:
        device, tile = self._device, self._tile
        defines = {
            "WIDTH": str(tile.width),
            "HEIGHT": str(tile.height),
            "STEPS": str(tile.steps),
            "GROUP": str(tile.group),
            "REAL4": "double4" if device.real == np.float64 else "float4",
        }
        if positivity_floor > 0.0:
            defines["FLOOR"] = device.literal(positivity_floor)
        return defines

    def _upload(self, values: np.ndarray) -> Any:
        buffer = self._device.buffer(values.shape)
        self._write(buffer, values)
        return buffer

    def _write(self, buffer: Any, values: np.ndarray) -> None:
        device = self._device
        device.cl.enqueue_copy(device.queue, buffer, np.ascontiguousarray(values, dtype=device.real))

    def load_kernels(self, dt: float, fields: np.ndarray) -> None:
        """Nothing to do: the kernel was compiled when it was made."""

    def advance(self, dt: float, steps: int) -> BlockIntegrals:
        device, tile = self._device, self._tile
        cl, queue = device.cl, device.queue
        empty = np.zeros((self._tiles, _TOTALS))
        empty[:, 3] = math.inf
        self._write(self._totals, empty)
        if dt != self._dt:
            self._dt = dt
            for kernel in self._kernels:
                kernel.set_arg(self._step_arguments, device.real.type(dt))
        chunk = max(_DISPATCH_CELLS // (tile.width * tile.height * tile.steps), 1)
        left = steps
        taken = 0
        while left:
            size = min(left, tile.steps)
            if size != taken:
                taken = size
                for kernel in self._kernels:
                    kernel.set_arg(self._step_arguments + 1, np.int32(size))
            for first in range(0, self._tiles, chunk):
                count = min(chunk, self._tiles - first)
                cl.enqueue_nd_range_kernel(
                    queue, self._kernels[0], (count * tile.group,), (tile.group,), (first * tile.group,)
                )
            queue.flush()
            self._states.reverse()
            self._kernels.reverse()
            left -= size
        totals = device.read(self._totals, (self._shape[0], self._tiles_per_field, _TOTALS)).astype(np.float64)
        return BlockIntegrals(
            mass_s=totals[..., 0].sum(axis=1) * (dt / 6.0),
            outlet=totals[..., 1].sum(axis=1) * (dt / 6.0),
            limiter=totals[..., 2].sum(axis=1),
            minimum=float(totals[..., 3].min()),
        )

    def store_fields(self, out: np.ndarray) -> None:
        out[...] = self._device.read(self._states[0], self._shape)
