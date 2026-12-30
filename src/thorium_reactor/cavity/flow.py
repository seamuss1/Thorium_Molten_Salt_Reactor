"""The salt's motion, and what it carries: heat, delayed neutron precursors, decay heat."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from thorium_reactor.cavity.multigrid import PressureSolver
from thorium_reactor.cavity.problem import CavityProblem
from thorium_reactor.cavity.slabs import Field, Launcher, Slab, exchange, flush, run
from thorium_reactor.opencl_device import OpenCLDevice

#: Ghost planes: the limited fluxes reach two cells upwind.
PAD = 2
#: Shu and Osher's Runge-Kutta stages: weights of the step's start and of the stage
#: before. The velocity's central differences need three to be stable; two do for the
#: scalars, whose fluxes are limited.
STAGES = ((0.0, 1.0), (0.75, 0.25), (1.0 / 3.0, 2.0 / 3.0))
SCALAR_STAGES = ((0.0, 1.0), (0.5, 0.5))
#: Scalars that one work item advances together.
FUSED = 4
#: The parts of ``Flow.sources``: neutrons and heat born in fission, heat reaching the
#: salt, and decays of precursors, all per cubic metre and second.
NEUTRONS, FISSION_HEAT, HEAT, DELAYED = range(4)
_LANES = 4096


def _bundles(problem: CavityProblem) -> int:
    return -(-problem.scalars // FUSED)


def flow_defines(device: OpenCLDevice, problem: CavityProblem, slab: Slab) -> dict[str, str]:
    box, salt, literal = problem.box, problem.salt, device.literal
    defines = {
        "NX": str(box.nx),
        "NY": str(box.ny),
        "NZ": str(slab.nz),
        "PAD": str(PAD),
        "RDX": f"({literal(1.0 / box.dx)})",
        "RDY": f"({literal(0.0 if box.flat else 1.0 / box.dy)})",
        "RDZ": f"({literal(1.0 / box.dz)})",
        "YSIDE": f"({literal(1.0 if box.flat else -1.0)})",
        "NU": f"({literal(salt.viscosity)})",
        "BUOYANCY": f"({literal(problem.gravity * salt.expansion)})",
        "SCALAR_TABLES": _scalar_tables(device, problem),
        "SCALARS": str(problem.scalars),
        "FUSED": str(FUSED),
        "BUNDLES": str(_bundles(problem)),
    }
    if problem.eddy_constant:
        defines.update(
            LES="1",
            EDDY_CONSTANT=f"({literal(problem.eddy_constant)})",
            EDDY_RATIO=f"({literal(1.0 / problem.turbulent_prandtl)})",
        )
    return defines


def _scalar_tables(device: OpenCLDevice, problem: CavityProblem) -> str:
    """Source array, gain, decay rate and diffusivity of the temperature, the precursors and the decay heat."""
    salt, material = problem.salt, problem.material
    # The cooling rate, which may change, is an argument of the kernel.
    rows = [(HEAT, 1.0 / salt.heat_capacity, 0.0, salt.viscosity / salt.prandtl)]
    rows += [(NEUTRONS, b, rate, salt.viscosity / salt.schmidt) for b, rate in zip(material.beta, material.decay)]
    rows += [(FISSION_HEAT, part, rate, salt.viscosity / salt.schmidt) for part, rate in problem.decay_heat]
    source, *others = zip(*rows)
    tables = [f"constant const uint SOURCE[] = {{{', '.join(map(str, source))}}};"]
    for name, values in zip(("GAIN", "LOSS", "DIFFUSIVITY"), others):
        tables.append(f"constant const REAL {name}[] = {{{', '.join(map(device.literal, values))}}};")
    return " ".join(tables)


@dataclass(frozen=True)
class FlowRecord:
    """The flow in a few numbers. Temperatures are above the reference."""

    #: Largest sum over the directions of speed over cell size: times a step, its Courant number.
    courant_rate: float
    highest_speed: float
    highest_rise_k: float
    lowest_rise_k: float
    mean_square_speed: float
    #: Mean of vertical speed times temperature: what buoyancy works with.
    mean_heat_lift: float
    #: Mean temperature, then precursors and decay heat per cubic metre.
    mean_scalars: np.ndarray


class Flow:
    """Velocities, pressure and the transported scalars on every slab."""

    def __init__(
        self,
        problem: CavityProblem,
        slabs: Sequence[Slab],
        programs: Sequence[Any],
        solver_programs: Sequence[Any],
        *,
        pressure_cycles: int = 2,
    ) -> None:
        self.problem, self.slabs, self._programs = problem, list(slabs), list(programs)
        self.pressure_cycles = pressure_cycles
        self._launch = Launcher()
        box = problem.box

        def fields(count: int, parts: int = 1) -> list[Field]:
            return [Field(box, slabs, pad=PAD, parts=parts) for _ in range(count)]

        # At the start of the step, in a stage, and in the next stage.
        self.velocity, self._stage, self._mean = fields(3), fields(3), fields(3)
        self.pressure, self._eddy = fields(2)
        #: Part 0 is the temperature above the reference.
        self.scalars, self._scalar_stage = fields(2, problem.scalars)
        self._theta_before = fields(1)[0]
        self.sources = fields(1, 4)[0]
        self.solver = PressureSolver(box, slabs, solver_programs)
        self._records = [slab.device.buffer((_LANES, 6 + problem.scalars), slab.device.wide) for slab in slabs]
        self._real = slabs[0].device.real.type
        self.lid_speed = 0.0
        self._decay_weights = [
            slab.device.constant(np.array([rate for _, rate in problem.decay_heat] or [0.0], dtype=slab.device.real))
            for slab in slabs
        ]
        self._precursor_weights = [
            slab.device.constant(problem.material.decay.astype(slab.device.real)) for slab in slabs
        ]

    # -- pieces ----------------------------------------------------------------

    def _run(self, name: str, size: Any, arguments: Any) -> None:
        for n, (slab, program) in enumerate(zip(self.slabs, self._programs)):
            self._launch(slab, program, name, size(slab), *arguments(n))

    def _run_and_share(self, name: str, arguments: Any, fields: Sequence[tuple[Field, int]], times: int = 1) -> None:
        """The same on all cells, ``times`` over, followed by an exchange of what was written."""
        box = self.problem.box

        def stage(n: int, first: int, count: int) -> Any:
            size = (box.nx, box.ny, count * times)
            return self._launch(self.slabs[n], self._programs[n], name, size, *arguments(n), first=first * times)

        run(self.slabs, [stage], fields)

    def _cells(self, slab: Slab) -> tuple[int, int, int]:
        return (self.problem.box.nx, self.problem.box.ny, slab.nz)

    def _at_ends(self, name: str, parts: int, arguments: Any) -> None:
        """Fill ghost planes where a slab ends at a wall."""
        for n, (slab, program) in enumerate(zip(self.slabs, self._programs)):
            if slab.low or slab.high:
                size = (self.problem.box.nx, self.problem.box.ny, parts)
                self._launch(slab, program, name, size, *arguments(n, (np.int32(slab.low), np.int32(slab.high))))

    def _wall_velocity(self, velocity: Sequence[Field]) -> None:
        lid = self._real(self.lid_speed)
        self._at_ends("fill_velocity_ends", 1, lambda n, ends: (*(field.buffers[n] for field in velocity), *ends, lid))

    def _wall_cells(self, field: Field, sign: float = 1.0) -> None:
        self._at_ends("fill_ends", field.parts, lambda n, ends: (field.buffers[n], *ends, self._real(sign)))

    def start(self) -> None:
        """Make ready for a step from velocities, pressure and scalars that were just written."""
        exchange([*((field, PAD) for field in self.velocity), (self.pressure, 1)])
        self._wall_velocity(self.velocity)
        self.scalars.exchange()
        self._wall_cells(self.scalars)
        self._remember_temperature()

    # -- a step ------------------------------------------------------------------

    def move(self, dt: float, dt_before: float) -> None:
        """Advance the velocity by ``dt`` and leave the mean of old and new in place for the scalars."""
        real, problem = self._real, self.problem
        # The lid may have changed its speed since the last step.
        self._wall_velocity(self.velocity)
        if problem.eddy_constant:
            # On the ghost planes as well, which saves an exchange.
            self._run(
                "eddy_viscosity",
                lambda slab: (problem.box.nx, problem.box.ny, slab.nz + 2),
                lambda n: (*(field.buffers[n] for field in self.velocity), self._eddy.buffers[n]),
            )
            self._wall_cells(self._eddy, -1.0)
        now, result = self.velocity, self._stage
        for number, (keep, take) in enumerate(STAGES):
            self._run_and_share(
                "advance_velocity",
                lambda n: (
                    *(field.buffers[n] for field in self.velocity),
                    *(field.buffers[n] for field in now),  # noqa: B023
                    *(field.buffers[n] for field in result),  # noqa: B023
                    self.pressure.buffers[n],
                    self.scalars.buffers[n],
                    self._theta_before.buffers[n],
                    self._eddy.buffers[n],
                    real(keep),  # noqa: B023
                    real(take),  # noqa: B023
                    real(dt),
                    real(0.5 * dt / dt_before),
                    np.int32(self.slabs[n].high),
                ),
                # The divergence, which follows the last stage, needs no more than the flow from below.
                [(field, 1) for field in (result if number < 2 else result[2:])],
            )
            self._wall_velocity(result)
            now, result = result, (self._mean if number == 0 else self._stage)
        # The stages went velocity -> _stage -> _mean -> _stage.
        new = self._stage
        self._run(
            "divergence",
            self._cells,
            lambda n: (
                *(field.buffers[n] for field in new),
                self.solver.rhs.buffers[n],
                real(1.0 / dt),
            ),
        )
        # The pressure changes little from step to step, and by about as much each time.
        for _ in range(self.pressure_cycles):  # Each starts from what the last step left.
            self.solver.cycle()
        self._run_and_share(
            "project",
            lambda n: (
                *(field.buffers[n] for field in new),
                *(field.buffers[n] for field in self.velocity),
                *(field.buffers[n] for field in self._mean),
                self.solver.answer.buffers[n],
                self.pressure.buffers[n],
                real(dt),
                np.int32(self.slabs[n].high),
            ),
            [*((field, PAD) for field in new), (self._mean[2], 1), (self.pressure, 1)],
        )
        self.velocity, self._stage = self._stage, self.velocity
        self._wall_velocity(self.velocity)
        self._wall_velocity(self._mean)

    def carry(self, dt: float, *, growth: float, cooling: float) -> None:
        """Advance the scalars by ``dt`` with the mean velocity that :meth:`move` left.

        ``growth`` is the fission rate at the middle of the step over the one in
        ``sources``, and ``cooling`` the heat sink in watts per cubic metre and kelvin.
        """
        real = self._real
        self._gather_heat(growth)
        bundles = _bundles(self.problem)
        self._remember_temperature()
        # The second stage writes over the start of the step, which a cell needs only of itself.
        for (keep, take), now, result in zip(
            SCALAR_STAGES, (self.scalars, self._scalar_stage), (self._scalar_stage, self.scalars)
        ):
            self._run_and_share(
                "advance_scalars",
                lambda n: (
                    self.scalars.buffers[n],
                    now.buffers[n],  # noqa: B023
                    result.buffers[n],  # noqa: B023
                    *(field.buffers[n] for field in self._mean),
                    self.sources.buffers[n],
                    self._eddy.buffers[n],
                    real(growth),
                    real(cooling / self.problem.salt.heat_capacity),
                    real(keep),  # noqa: B023
                    real(take),  # noqa: B023
                    real(dt),
                ),
                [(result, PAD)],
                bundles,
            )
            self._wall_cells(result)
        flush(self.slabs)

    def _remember_temperature(self) -> None:
        for slab, old, kept in zip(self.slabs, self.scalars.buffers, self._theta_before.buffers):
            slab.device.cl.enqueue_copy(slab.device.queue, kept, old, byte_count=kept.size)

    def _combine(self, source: int, offset: float, first: int, weights: list[Any], count: int, target: int) -> None:
        self._run(
            "combine",
            lambda slab: (slab.nz * self.problem.box.plane,),
            lambda n: (
                self.sources.buffers[n],
                np.uint32(source),
                self._real(offset),
                self.scalars.buffers[n],
                np.uint32(first),
                np.uint32(count),
                weights[n],
                self.sources.buffers[n],
                np.uint32(target),
            ),
        )

    def _gather_heat(self, growth: float) -> None:
        late = self.problem.decay_heat
        prompt = 1.0 - sum(part for part, _ in late)
        first = 1 + len(self.problem.material.beta)
        self._combine(FISSION_HEAT, growth * prompt, first, self._decay_weights, len(late), HEAT)

    def gather_delayed(self) -> None:
        """Decays of all precursors, into ``sources``."""
        self._combine(NEUTRONS, 0.0, 1, self._precursor_weights, len(self.problem.material.beta), DELAYED)

    def record(self) -> FlowRecord:
        """Speeds, temperatures and inventories of the whole box; waits for the devices."""
        self._run(
            "flow_record",
            lambda slab: (_LANES,),
            lambda n: (
                *(field.buffers[n] for field in self.velocity),
                self.scalars.buffers[n],
                self._records[n],
            ),
        )
        flush(self.slabs)
        shape = (_LANES, 6 + self.scalars.parts)
        lanes = np.concatenate(
            [slab.device.read(kept, shape, slab.device.wide) for slab, kept in zip(self.slabs, self._records)]
        ).astype(float)
        means = lanes[:, 4:].sum(axis=0) / self.problem.box.cells
        if not np.all(np.isfinite(means)):
            raise FloatingPointError("The flow is no longer finite. Reduce the time step.")
        return FlowRecord(
            courant_rate=float(lanes[:, 0].max()),
            highest_speed=float(np.sqrt(lanes[:, 1].max())),
            highest_rise_k=float(lanes[:, 2].max()),
            lowest_rise_k=float(lanes[:, 3].min()),
            mean_square_speed=float(means[0]),
            mean_heat_lift=float(means[1]),
            mean_scalars=means[2:],
        )

    def keep_still(self) -> None:
        """Use the present velocity for the scalars from now on, without moving the salt."""
        for mean, velocity in zip(self._mean, self.velocity):
            for slab, target, source in zip(self.slabs, mean.buffers, velocity.buffers):
                slab.device.cl.enqueue_copy(slab.device.queue, target, source)
