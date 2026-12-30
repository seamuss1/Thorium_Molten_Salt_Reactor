"""A box of cells cut into slabs, one for each OpenCL device.

Every array is laid out with x fastest and z slowest, so a slab is a contiguous
range of planes and what neighbouring slabs exchange is contiguous as well.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from thorium_reactor.accelerators import BackendUnavailable
from thorium_reactor.opencl_device import OpenCLDevice


@dataclass(frozen=True)
class Box:
    """Cells along x, y and z, and their size in metres. One cell along y means two dimensions."""

    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    dz: float

    @property
    def plane(self) -> int:
        return self.nx * self.ny

    @property
    def cells(self) -> int:
        return self.plane * self.nz

    @property
    def flat(self) -> bool:
        return self.ny == 1

    @property
    def volume(self) -> float:
        return self.dx * self.dy * self.dz

    def couplings(self) -> tuple[float, float, float]:
        """One over the square of the cell size, and zero where there is no neighbour."""
        return 1.0 / self.dx**2, 0.0 if self.flat else 1.0 / self.dy**2, 1.0 / self.dz**2

    def halved(self) -> Box:
        ny, dy = (1, self.dy) if self.flat else (self.ny // 2, 2 * self.dy)
        return Box(self.nx // 2, ny, self.nz // 2, 2 * self.dx, dy, 2 * self.dz)

    @property
    def halving(self) -> tuple[int, ...]:
        """Cells along the axes that a coarser box halves."""
        return (self.nx, self.nz) if self.flat else (self.nx, self.ny, self.nz)

    def can_halve(self) -> bool:
        return all(count % 2 == 0 and count >= 8 for count in self.halving)


@dataclass(frozen=True)
class Slab:
    """The planes ``below`` to ``below + nz`` of a box, on one device."""

    device: OpenCLDevice
    below: int
    nz: int
    total: int

    @property
    def low(self) -> bool:
        return self.below == 0

    @property
    def high(self) -> bool:
        return self.below + self.nz == self.total

    def halved(self) -> Slab:
        return Slab(self.device, self.below // 2, self.nz // 2, self.total // 2)


def can_cut(box: Box, count: int) -> bool:
    """Whether ``count`` slabs can have at least eight planes each, in multiples of four."""
    return count == 1 or (box.nz % 4 == 0 and box.nz >= 8 * count)


def cut(box: Box, devices: Sequence[OpenCLDevice]) -> list[Slab]:
    """Slabs as equal in height as they can be while each can be halved twice."""
    step = 4 if len(devices) > 1 else 1
    if not can_cut(box, len(devices)):
        raise BackendUnavailable(f"{box.nz} planes cannot be shared by {len(devices)} devices.")
    edges = [step * round(box.nz / step * number / len(devices)) for number in range(len(devices) + 1)]
    return [Slab(device, low, high - low, box.nz) for device, low, high in zip(devices, edges, edges[1:])]


class Field:
    """Arrays of the same quantity on every slab, with ``pad`` ghost planes at either end.

    ``parts`` arrays of a quantity, such as energy groups, follow one another.
    """

    def __init__(self, box: Box, slabs: Sequence[Slab], *, pad: int, parts: int = 1, dtype: Any = None) -> None:
        self.box, self.slabs, self.pad, self.parts = box, slabs, pad, parts
        self.dtype = np.dtype(dtype or slabs[0].device.real)
        if max(parts * (slab.nz + 2 * pad) * box.plane for slab in slabs) >= 2**32:
            raise BackendUnavailable(f"{box.cells} cells are too many for {len(slabs)} devices: use more devices.")
        self.buffers = [slab.device.buffer((parts, slab.nz + 2 * pad, box.plane), self.dtype) for slab in slabs]
        for slab, buffer in zip(slabs, self.buffers):
            slab.device.cl.enqueue_fill_buffer(slab.device.queue, buffer, self.dtype.type(0), 0, buffer.size)
        self._staging: dict[tuple[int, int, int], list[np.ndarray]] = {}
        # pyopencl waits for a copy when its event is dropped.
        self._arriving: dict[tuple[int, int, int], Any] = {}

    def length(self, slab: Slab) -> int:
        """Elements of one part, ghost planes included."""
        return (slab.nz + 2 * self.pad) * self.box.plane

    def exchange(self, depth: int | None = None) -> None:
        """Copy each slab's outermost planes to its neighbours' ghost planes."""
        exchange([(self, depth or self.pad)])

    def copy(
        self,
        queue: Any,
        number: int,
        host: np.ndarray,
        first: int,
        *,
        to_host: bool,
        host_first: int = 0,
        count: int | None = None,
    ) -> Any:
        """Start to copy planes of slab ``number`` between its device and ``host``, ``(parts, planes, cells)``.

        ``first`` counts from the lowest ghost plane. ``host`` must stay as it is until the event is over.
        """
        plane = self.box.plane * self.dtype.itemsize
        count = host.shape[1] if count is None else count
        target, source = (host, self.buffers[number]) if to_host else (self.buffers[number], host)
        if self.parts == 1 and count == host.shape[1]:
            where: dict[str, Any] = {"src_offset" if to_host else "dst_offset": first * plane}
        else:
            where = {
                "buffer_origin": (0, first, 0),
                "host_origin": (0, host_first, 0),
                "region": (plane, count, self.parts),
                "buffer_pitches": (plane, self.length(self.slabs[number]) * self.dtype.itemsize),
                "host_pitches": (plane, plane * host.shape[1]),
            }
        cl = self.slabs[number].device.cl
        return cl.enqueue_copy(queue, target, source, is_blocking=False, **where)

    def read(self) -> np.ndarray:
        """``(parts, nz, ny, nx)`` of the whole box."""
        pieces = []
        for slab, buffer in zip(self.slabs, self.buffers):
            whole = slab.device.read(buffer, (self.parts, slab.nz + 2 * self.pad, self.box.ny, self.box.nx), self.dtype)
            pieces.append(whole[:, self.pad : self.pad + slab.nz])
        return np.concatenate(pieces, axis=1)

    def slice_y(self, part: int) -> np.ndarray:
        """``(nz, nx)`` of the plane of cells in the middle of y."""
        nx, ny, size = self.box.nx, self.box.ny, self.dtype.itemsize
        pieces = []
        for slab, buffer in zip(self.slabs, self.buffers):
            piece = np.empty((slab.nz, nx), dtype=self.dtype)
            slab.device.cl.enqueue_copy(
                slab.device.queue,
                piece,
                buffer,
                buffer_origin=(0, ny // 2, part * (slab.nz + 2 * self.pad) + self.pad),
                host_origin=(0, 0, 0),
                region=(nx * size, 1, slab.nz),
                buffer_pitches=(nx * size, self.box.plane * size),
                host_pitches=(nx * size, nx * size),
            )
            pieces.append(piece)
        return np.concatenate(pieces)

    def write(self, values: np.ndarray) -> None:
        """Set the cells, but not the ghost planes, from ``(parts, nz, ny, nx)``."""
        self.fill(lambda part: values[part])

    def fill(self, values: Callable[[int], np.ndarray]) -> None:
        """Set the cells from ``values(part)``, one part at a time, so that large boxes need little host memory."""
        plane_bytes = self.box.plane * self.dtype.itemsize
        for part in range(self.parts):
            whole = np.ascontiguousarray(values(part), dtype=self.dtype).reshape(self.box.nz, self.box.plane)
            for slab, buffer in zip(self.slabs, self.buffers):
                first = part * (slab.nz + 2 * self.pad) + self.pad
                planes = whole[slab.below : slab.below + slab.nz]
                slab.device.cl.enqueue_copy(slab.device.queue, buffer, planes, dst_offset=first * plane_bytes)


#: Launches a kernel on so many planes of a slab, given its number, the first plane and the count.
Stage = Callable[[int, int, int], Any]


def run(slabs: Sequence[Slab], stages: Sequence[Stage], fields: Sequence[tuple[Field, int]]) -> None:
    """Run kernels one after another on every slab, then swap the boundary planes of ``fields``.

    Each kernel may look one plane further than it writes. The planes that a neighbour waits
    for are computed first, and travel while the device computes the others.
    """
    depth = max(depth for _, depth in fields)
    reaches = [depth + later for later in reversed(range(len(stages)))]
    if len(slabs) == 1 or any(slab.nz <= 2 * reaches[0] for slab in slabs):
        for stage in stages:
            for number, slab in enumerate(slabs):
                stage(number, 0, slab.nz)
        exchange(fields)
        return
    ready = []
    for number, slab in enumerate(slabs):
        for stage, reach in zip(stages, reaches):
            if not slab.low:
                last = stage(number, 0, reach)
            if not slab.high:
                last = stage(number, slab.nz - reach, reach)
        ready.append(last)
        slab.device.queue.flush()
    for number, slab in enumerate(slabs):
        for stage, reach in zip(stages, reaches):
            first = 0 if slab.low else reach
            stage(number, first, slab.nz - first - (0 if slab.high else reach))
        slab.device.queue.flush()
    exchange(fields, ready)


def exchange(fields: Sequence[tuple[Field, int]], ready: Sequence[Any] | None = None) -> None:
    """Swap boundary planes of several fields at once: all reads first, then all writes.

    The cards have separate contexts, so the planes go through the host. Whatever is launched
    afterwards sees the new planes. Without ``ready`` they follow all that was launched before.
    With it, for each slab the event after which they can be read, they overtake the rest: the
    host waits for each move, as events between two queues cost Intel's driver 0.4 ms each.
    """
    slabs = fields[0][0].slabs
    if len(slabs) == 1:
        return
    moves = []
    for field, depth in fields:
        shape = (field.parts, depth, field.box.plane)
        for below, above in zip(range(len(slabs)), range(1, len(slabs))):
            for source, target, first, ghost in (
                (below, above, field.pad + slabs[below].nz - depth, field.pad - depth),
                (above, below, field.pad, field.pad + slabs[below].nz),
            ):
                key = (source, target, depth)
                pair = field._staging.setdefault(key, [np.empty(shape, field.dtype) for _ in range(2)])
                pair.reverse()  # The other one may still be on its way to the device.
                moves.append((field, source, target, first, ghost, pair[0], key))
    overtaking = ready is not None
    queues = [slab.device.copy_queue if overtaking else slab.device.queue for slab in slabs]
    for event in ready or ():
        event.wait()
    _finish(queues, [field.copy(queues[n], n, host, first, to_host=True) for field, n, _, first, _, host, _ in moves])
    for field, _, target, _, ghost, host, key in moves:
        field._arriving[key] = field.copy(queues[target], target, host, ghost, to_host=False)
    if overtaking:
        _finish(queues, [field._arriving[key] for field, *_, key in moves])


def _finish(queues: Sequence[Any], events: Sequence[Any]) -> None:
    for queue in queues:
        queue.flush()
    for event in events:
        event.wait()


class Launch:
    """A kernel with its arguments bound, ready to be enqueued again and again."""

    def __init__(self, slab: Slab, program: Any, name: str, size: tuple[int, ...], *arguments: Any) -> None:
        self._cl, self._queue, self._size = slab.device.cl, slab.device.queue, size
        self._kernel = self._cl.Kernel(program, name)
        self._kernel.set_args(*arguments)
        # OpenCL does not keep the buffers of a kernel alive.
        self._held = list(arguments)

    def bind(self, changes: Mapping[int, Any]) -> None:
        for position, value in changes.items():
            self._kernel.set_arg(position, value)
            self._held[position] = value

    def __call__(self) -> Any:
        return self._cl.enqueue_nd_range_kernel(self._queue, self._kernel, self._size, None)

    def on(self, first: int, count: int) -> Any:
        """Launch on ``count`` planes from ``first`` on."""
        return self._cl.enqueue_nd_range_kernel(
            self._queue, self._kernel, (*self._size[:-1], count), None, global_work_offset=(0, 0, first)
        )


class Launcher:
    """Runs kernels, setting only the arguments that changed since the same arrays were last used.

    Setting an argument costs about as much as a launch, and a step has hundreds.
    """

    def __init__(self) -> None:
        self._bound: dict[Any, tuple[Any, list[Any]]] = {}

    def __call__(
        self, slab: Slab, program: Any, name: str, size: tuple[int, ...], *arguments: Any, first: int = 0
    ) -> Any:
        """``first`` is where the launch begins along the last axis."""
        buffer = slab.device.cl.Buffer
        key = (name, id(slab), *(id(value) for value in arguments if isinstance(value, buffer)))
        known = self._bound.get(key)
        if known is None:
            kernel = slab.device.cl.Kernel(program, name)
            kernel.set_args(*arguments)
            self._bound[key] = known = (kernel, list(arguments))
        kernel, held = known
        for position, value in enumerate(arguments):
            if value is not held[position] and not isinstance(value, buffer) and value != held[position]:
                kernel.set_arg(position, value)
                held[position] = value
        offset = (*(0 for _ in size[:-1]), first) if first else None
        return slab.device.cl.enqueue_nd_range_kernel(slab.device.queue, kernel, size, None, global_work_offset=offset)


def flush(slabs: Sequence[Slab]) -> None:
    for slab in slabs:
        slab.device.queue.flush()


def reduced(
    slabs: Sequence[Slab], programs: Sequence[Any], columns: Sequence[Any], rows: int, count: int
) -> Callable[[], np.ndarray]:
    """A function that adds up ``rows`` rows of ``count`` quantities on every slab: one row per slab."""
    lanes = min(64, rows)
    parts = [slab.device.buffer((lanes, count), slab.device.wide) for slab in slabs]
    launches = [
        Launch(slab, program, "add_up", (lanes, count), column, np.uint32(rows), np.uint32(count), part)
        for slab, program, column, part in zip(slabs, programs, columns, parts)
    ]

    def add() -> np.ndarray:
        for launch in launches:
            launch()
        flush(slabs)
        return np.stack(
            [
                slab.device.read(part, (lanes, count), slab.device.wide).astype(np.float64).sum(axis=0)
                for slab, part in zip(slabs, parts)
            ]
        )

    return add
