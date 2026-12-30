"""Geometric multigrid on slabs, for the pressure and for the neutron flux.

Both use the same cycle: relax once in red and black, restrict the residual,
solve the coarser problem, interpolate its answer back and relax once more. When
the box has become small, every device solves the rest of it whole, because
exchanging ghost planes would then take longer than the arithmetic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import Any

import numpy as np

from thorium_reactor.cavity.slabs import Box, Field, Launch, Slab, exchange, reduced, run

#: Boxes of at most this many cells are solved whole on every device: 32 a side.
WHOLE_CELLS = 32_768
#: Relaxations of the coarsest level: this many or, as they spread news by a cell each,
#: a quarter of the square of its cells a side.
COARSEST_SWEEPS = 8
#: Boxes that cannot be halved down to this many cells a side are refused.
COARSEST_CELLS = 16


def level_arguments(box: Box, slab: Slab) -> tuple[Any, ...]:
    """``LEVEL_ARGUMENTS`` and the couplings of cavity_multigrid.cl."""
    numbers = (box.nx, box.ny, slab.nz, slab.below, int(slab.low), int(slab.high))
    couplings = slab.device.cl.cltypes.make_float4 if slab.device.real == np.float32 else None
    make = couplings or slab.device.cl.cltypes.make_double4
    return (*map(np.int32, numbers), make(*box.couplings(), 0.0))


def check_halving(box: Box, slabs: int) -> None:
    """Raise ValueError for a box whose coarsest level would be too large to relax away its errors."""
    coarsest, halved = box, 0
    while coarsest.can_halve():
        coarsest, halved = coarsest.halved(), halved + 1
    largest = max(coarsest.halving)
    if largest > COARSEST_CELLS or (slabs > 1 and not halved):
        raise ValueError(
            f"A mesh of {box.nx} x {box.ny} x {box.nz} cells can only be halved to {largest} cells a side. "
            f"Use numbers of cells that can be halved to {COARSEST_CELLS} or fewer, such as 128, 160, 192, 256, 320 or 384."
        )


@dataclass
class _Level:
    box: Box
    slabs: list[Slab]
    answer: Field
    rhs: Field
    #: Whether every device holds the whole of this level.
    whole: bool
    relax: list[list[Launch]] = field(default_factory=list)
    restrict: list[Launch] = field(default_factory=list)
    correct: list[Launch] = field(default_factory=list)
    #: What replaces the very first relaxation, if anything.
    first: list[list[Launch]] = field(default_factory=list)
    #: Where the restriction to a whole level is put before it is shared out.
    gathered: Field | None = None


class Multigrid:
    """V-cycles for one operator. Subclasses bind the kernels of each level."""

    parts = 1

    def __init__(self, box: Box, slabs: Sequence[Slab], programs: Sequence[Any]) -> None:
        self.slabs, self.programs = list(slabs), list(programs)
        self.levels: list[_Level] = []
        self._staging: dict[tuple[int, ...], list[np.ndarray]] = {}
        # pyopencl waits for a copy when its event is dropped.
        self._arriving: dict[int, list[Any]] = {}
        check_halving(box, len(slabs))
        here, cuts, whole = box, list(slabs), len(slabs) == 1
        while True:
            self.levels.append(_Level(here, cuts, self._field(here, cuts), self._field(here, cuts), whole))
            if not here.can_halve():
                break
            here = here.halved()
            if not whole:
                cuts = [slab.halved() for slab in cuts]
                # A slab with an odd number of planes could not be halved once more, and the
                # coarsest level is relaxed many times without exchanging anything.
                odd = any(slab.nz % 2 or slab.below % 2 for slab in cuts)
                whole = odd or here.cells <= WHOLE_CELLS or not here.can_halve()
                if whole:
                    self.levels[-1].gathered = self._field(here, cuts)
            if whole:
                cuts = [Slab(slab.device, 0, here.nz, here.nz) for slab in slabs]
        for level in self.levels:
            self._prepare(level)
        for level, coarse in zip(self.levels, self.levels[1:]):
            self._connect(level, coarse)

    def _field(self, box: Box, slabs: Sequence[Slab]) -> Field:
        return Field(box, slabs, pad=1, parts=self.parts)

    def _prepare(self, level: _Level) -> None:
        raise NotImplementedError

    def _connect(self, level: _Level, coarse: _Level) -> None:
        raise NotImplementedError

    def launches(self, level: _Level, name: str, size: Any, arguments: Any) -> list[Launch]:
        """One launch per device; ``size`` and ``arguments`` are given the slab and its number."""
        return [
            Launch(slab, program, name, size(slab), *arguments(slab, number))
            for number, (slab, program) in enumerate(zip(level.slabs, self.programs))
        ]

    def cycle(self) -> None:
        """One V-cycle on the finest level. The answer's ghost planes are up to date before and after it."""
        self._descend(0)
        for slab in self.slabs:
            slab.device.queue.flush()

    def _descend(self, number: int) -> None:
        level = self.levels[number]
        if number:
            _clear(level.answer)
        if number == len(self.levels) - 1:
            for sweep in range(max(COARSEST_SWEEPS, max(level.box.halving) ** 2 // 4)):
                self._relax(level, level.first if sweep == number == 0 else None)
            return
        coarse = self.levels[number + 1]
        self._relax(level, level.first)
        for launch in level.restrict:
            launch()
        if level.gathered is not None:
            self._gather(level.gathered, coarse.rhs)
        self._descend(number + 1)
        # This corrects the ghost planes as well, so the relaxation can follow at once.
        for launch in level.correct:
            launch()
        self._relax(level)

    @staticmethod
    def _relax(level: _Level, instead: list[list[Launch]] | None = None) -> None:
        """Relax both colours, and leave the ghost planes up to date."""
        colours = instead or level.relax
        if level.whole:
            for launches in colours:
                for launch in launches:
                    launch()
            return
        # The second colour sees the neighbouring slab as it was before the first.
        run(level.slabs, [_on_planes(launches) for launches in colours], [(level.answer, 1)])

    @staticmethod
    def _share(level: _Level, field: Field) -> None:
        if not level.whole:
            exchange([(field, 1)])

    def _gather(self, pieces: Field, whole: Field) -> None:
        """Give every device the whole of a coarse level, put together from the slabs."""
        shape = (whole.parts, whole.box.nz + 2 * whole.pad, whole.box.plane)
        pair = self._staging.setdefault(shape, [np.zeros(shape, whole.dtype) for _ in range(2)])
        pair.reverse()  # The other one may still be on its way to the devices.
        waits = []
        for number, slab in enumerate(pieces.slabs):
            queue, place = slab.device.queue, whole.pad + slab.below
            waits.append(pieces.copy(queue, number, pair[0], pieces.pad, to_host=True, host_first=place, count=slab.nz))
            queue.flush()
        for event in waits:
            event.wait()
        self._arriving[id(whole)] = [
            whole.copy(slab.device.queue, number, pair[0], 0, to_host=False) for number, slab in enumerate(whole.slabs)
        ]


def _on_planes(launches: list[Launch]) -> Any:
    return lambda number, first, count: launches[number].on(first, count)


def _clear(field: Field) -> None:
    for slab, buffer in zip(field.slabs, field.buffers):
        slab.device.cl.enqueue_fill_buffer(slab.device.queue, buffer, field.dtype.type(0), 0, buffer.size)


def _half(level: _Level) -> Any:
    return lambda slab: ((level.box.nx + 1) // 2, level.box.ny, slab.nz)


def _coarse(coarse: _Level, level: _Level) -> Any:
    return lambda slab: (coarse.box.nx, coarse.box.ny, slab.nz // 2)


def _with_ghosts(level: _Level) -> Any:
    return lambda slab: (level.box.nx, level.box.ny, slab.nz + (0 if level.whole else 2))


def _skip(level: _Level, coarse: _Level, number: int) -> np.uint32:
    """Cells of a whole coarse level that lie below the part a slab needs."""
    planes = level.slabs[number].below // 2 if coarse.whole and not level.whole else 0
    return np.uint32(planes * coarse.box.plane)


class PressureSolver(Multigrid):
    """``laplacian(answer) = rhs`` in a closed box."""

    def __init__(self, box: Box, slabs: Sequence[Slab], programs: Sequence[Any]) -> None:
        super().__init__(box, slabs, programs)
        top = self.levels[0]
        self.answer, self.rhs = top.answer, top.rhs
        columns = [slab.device.buffer((box.plane, 2), slab.device.wide) for slab in slabs]
        self._residual = self.launches(
            top,
            "pressure_residual",
            lambda slab: (box.nx, box.ny),
            lambda slab, n: (top.answer.buffers[n], top.rhs.buffers[n], *level_arguments(box, slab), columns[n]),
        )
        self._add_up = reduced(slabs, programs, columns, box.plane, 2)

    def _prepare(self, level: _Level) -> None:
        box = level.box
        level.relax = [
            self.launches(
                level,
                "relax_pressure",
                _half(level),
                lambda slab, n: (
                    level.answer.buffers[n],
                    level.rhs.buffers[n],
                    *level_arguments(box, slab),
                    np.int32(colour),  # noqa: B023
                ),
            )
            for colour in range(2)
        ]

    def _connect(self, level: _Level, coarse: _Level) -> None:
        box, split = level.box, np.int32(not level.box.flat)
        target = level.gathered or coarse.rhs
        level.restrict = self.launches(
            level,
            "restrict_pressure",
            _coarse(coarse, level),
            lambda slab, n: (
                level.answer.buffers[n],
                level.rhs.buffers[n],
                *level_arguments(box, slab),
                split,
                target.buffers[n],
            ),
        )
        level.correct = self.launches(
            level,
            "correct_pressure",
            _with_ghosts(level),
            lambda slab, n: (
                level.answer.buffers[n],
                *level_arguments(box, slab)[:-1],
                split,
                coarse.answer.buffers[n],
                _skip(level, coarse, n),
                np.int32(not level.whole),
            ),
        )

    def residual(self) -> float:
        """The residual relative to the right-hand side, both in the root mean square."""
        for launch in self._residual:
            launch()
        left, size = self._add_up().sum(axis=0)
        return float(np.sqrt(left / size)) if size > 0.0 else 0.0


class FluxSolver(Multigrid):
    """The neutron balance of every group and cell, for a given 1/k and source.

    The coarse levels weaken fission by ``shift``. They misjudge the leakage by more
    than what separates a reactor from criticality, and would otherwise answer a
    defect with the wrong sign.
    """

    def __init__(self, box: Box, slabs: Sequence[Slab], programs: Sequence[Any], *, groups: int, shift: float) -> None:
        self.parts, self._shift = groups, shift
        self._coarse_fission = self._inertia = -1.0
        self._densities: list[Field] = []
        real = slabs[0].device.real
        #: Factors for the flux of each group, which the next cycle applies.
        self.scales = [slab.device.buffer(groups, real) for slab in slabs]
        self._ones = [slab.device.constant(np.ones(groups, dtype=real)) for slab in slabs]
        super().__init__(box, slabs, programs)
        self.density = self._densities[0]
        self.flux, self.rhs = self.levels[0].answer, self.levels[0].rhs
        self._average: list[list[Launch]] = []
        self._gathered: list[Field | None] = []
        for number, (level, coarse) in enumerate(zip(self.levels, self.levels[1:])):
            fine, target = self._densities[number], self._densities[number + 1]
            gathered = None
            if level.gathered is not None:
                gathered = Field(coarse.box, [slab.halved() for slab in level.slabs], pad=1)
            out = gathered or target
            self._gathered.append(gathered)
            self._average.append(
                self.launches(
                    level,
                    "average_density",
                    _coarse(coarse, level),
                    lambda slab, n: (
                        fine.buffers[n],  # noqa: B023
                        *level_arguments(level.box, slab)[:-1],  # noqa: B023
                        np.int32(not level.box.flat),  # noqa: B023
                        out.buffers[n],  # noqa: B023
                    ),
                )
            )

    def _prepare(self, level: _Level) -> None:
        box, density = level.box, Field(level.box, level.slabs, pad=1)
        self._densities.append(density)
        real = self.slabs[0].device.real.type

        def relax(colour: int, scales: Sequence[Any], beyond: Sequence[Any]) -> list[Launch]:
            return self.launches(
                level,
                "relax_flux",
                _half(level),
                lambda slab, n: (
                    level.answer.buffers[n],
                    level.rhs.buffers[n],
                    density.buffers[n],
                    *level_arguments(box, slab),
                    np.int32(box.flat),
                    real(0),
                    real(0),
                    np.int32(colour),
                    scales[n],
                    beyond[n],
                ),
            )

        level.relax = [relax(colour, self._ones, self._ones) for colour in range(2)]
        if len(self._densities) == 1:
            level.first = [relax(0, self.scales, self.scales), relax(1, self._ones, self.scales)]

    def _connect(self, level: _Level, coarse: _Level) -> None:
        box, split = level.box, np.int32(not level.box.flat)
        density = self._densities[self.levels.index(level)]
        target = level.gathered or coarse.rhs
        real = self.slabs[0].device.real.type
        level.restrict = self.launches(
            level,
            "restrict_flux",
            _coarse(coarse, level),
            lambda slab, n: (
                level.answer.buffers[n],
                level.rhs.buffers[n],
                density.buffers[n],
                *level_arguments(box, slab),
                np.int32(box.flat),
                real(0),
                real(0),
                split,
                target.buffers[n],
            ),
        )
        level.correct = self.launches(
            level,
            "correct_flux",
            _with_ghosts(level),
            lambda slab, n: (
                level.answer.buffers[n],
                *level_arguments(box, slab),
                split,
                coarse.answer.buffers[n],
                _skip(level, coarse, n),
                np.uint32(coarse.answer.length(coarse.slabs[n])),
                np.int32(not level.whole),
            ),
        )

    def set_operator(self, *, fission: float, inertia: float) -> None:
        """Take 1/k and one over the time step."""
        real = self.slabs[0].device.real.type
        # The coarse levels only correct, so a small change does not matter to them.
        settled = inertia == self._inertia and abs(fission - self._coarse_fission) < 1.0e-4 * fission
        if not settled:
            self._inertia, self._coarse_fission = inertia, fission
        for number, level in enumerate(self.levels[:1] if settled else self.levels):
            shifted = fission * (1.0 - self._shift) if number else fission
            for launch in (*chain(*level.first, *level.relax), *level.restrict):
                launch.bind({11: real(shifted), 12: real(inertia)})

    def coarsen_density(self) -> None:
        """Carry a new density of the finest level down to the others."""
        self._share(self.levels[0], self.density)
        for number, launches in enumerate(self._average):
            for launch in launches:
                launch()
            gathered, target = self._gathered[number], self._densities[number + 1]
            if gathered is not None:
                self._gather(gathered, target)
            self._share(self.levels[number + 1], target)
