"""The coupled problem: salt in motion, neutrons, and what each does to the other."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from thorium_reactor.accelerators import BackendUnavailable
from thorium_reactor.cavity.flow import DELAYED, PAD, Flow, flow_defines
from thorium_reactor.cavity.multigrid import check_halving
from thorium_reactor.cavity.neutrons import NeutronSolver, material_defines
from thorium_reactor.cavity.problem import CavityProblem
from thorium_reactor.cavity.slabs import Launcher, Slab, cut
from thorium_reactor.cavity.state import State, resample
from thorium_reactor.opencl_device import OpenCLDevice


def bytes_needed(problem: CavityProblem, slab: Slab) -> int:
    """What a reactor allocates on the device of a slab, to within a few percent."""
    # Velocities at the start of a step, in a stage and in the mean; pressure, eddy viscosity,
    # the temperature before, four sources, and the scalars twice.
    flow = 16 + 2 * problem.scalars
    # Answers and right-hand sides of the pressure and of each group, and the density; the
    # coarser levels add a seventh, or a third in two dimensions.
    solvers = (3 + 2 * problem.material.groups) * (4 / 3 if problem.box.flat else 8 / 7)
    size = slab.device.real.itemsize * problem.box.plane
    return round(size * (flow * (slab.nz + 2 * PAD) + solvers * (slab.nz + 2)))


def check_fit(problem: CavityProblem, devices: Sequence[OpenCLDevice]) -> None:
    """Raise before anything is computed if a mesh does not suit the solver or the devices."""
    check_halving(problem.box, len(devices))
    for slab in cut(problem.box, devices):
        # The scalars are the largest array.
        largest = problem.scalars * (slab.nz + 2 * PAD) * problem.box.plane * slab.device.real.itemsize
        if largest > slab.device.device.max_mem_alloc_size:
            raise BackendUnavailable(
                f"{problem.box.cells:,} cells need an array of {largest / 2**30:.1f} GiB on each of {len(devices)} "
                f"devices, and the driver of {slab.device.device_label} allows "
                f"{slab.device.device.max_mem_alloc_size / 2**30:.1f} GiB. Use fewer cells or more devices."
            )
        needed, there = bytes_needed(problem, slab), slab.device.device.global_mem_size
        if needed > 0.95 * there:
            raise BackendUnavailable(
                f"{problem.box.cells:,} cells need {needed / 2**30:.1f} GiB on each of {len(devices)} devices, and "
                f"{slab.device.device_label} has {there / 2**30:.1f} GiB. Use fewer cells or more devices."
            )


class CavityReactor:
    """One reactor on one or more devices.

    While ``holding_power`` is true the power is kept and the multiplication factor
    found, which leads to a critical steady state. Afterwards the factor stays as it
    is, in the sense that every fission yields 1/k of its neutrons, and the power
    does what it does.
    """

    def __init__(self, problem: CavityProblem, devices: Sequence[OpenCLDevice], *, pressure_cycles: int = 2) -> None:
        self.problem = problem
        self.slabs = cut(problem.box, devices)
        solver = {"REAL4": "double4" if devices[0].real == np.float64 else "float4"}
        programs = [
            slab.device.program("cavity_multigrid.cl", {**solver, **material_defines(slab.device, problem.material)})
            for slab in self.slabs
        ]
        flows = [slab.device.program("cavity_flow.cl", flow_defines(slab.device, problem, slab)) for slab in self.slabs]
        self.flow = Flow(problem, self.slabs, flows, programs, pressure_cycles=pressure_cycles)
        self.neutrons = NeutronSolver(problem.box, self.slabs, programs, problem.material)
        self._programs = programs
        self._launch = Launcher()
        self.time_s = 0.0
        self.holding_power = True
        self.held_power = problem.power_w
        self.cooling = problem.salt.cooling
        #: Set to False to keep the velocity as it is.
        self.moving = True
        #: Set to False to keep the salt at one density for the neutrons.
        self.feedback = True
        #: What a transient step's last multigrid cycle may still change. A step starts from
        #: the flux of the one before, so what one cycle leaves the next step's removes.
        self.tolerance = 1.0e-4
        #: Solve for the neutrons at every so many steps.
        self.neutron_interval = 1
        self._steps = 0
        self._dt_before: float | None = None
        self._since_flux = 0.0
        #: The power that the last solution started from, and the time it took to change.
        self._power_before = 0.0
        self._between_powers = np.inf
        self.last_cycles = 0
        self.neutrons.start(problem.power_w)

    def find_flux(self, *, dt: float | None = None, tolerance: float = 1.0e-6) -> None:
        """Bring the neutrons into balance with the salt as it is, and note what they give off."""
        self.flow.gather_delayed()
        self._write_density()
        self._power_before = self.neutrons.power_w
        self._between_powers = dt or np.inf
        self._since_flux = 0.0
        held = self.held_power if self.holding_power else None
        self.last_cycles = self.neutrons.solve(
            self.flow.sources, DELAYED, dt=None if self.holding_power else dt, held_power=held, tolerance=tolerance
        )
        self.neutrons.write_sources(self.flow.sources)

    def _write_density(self) -> None:
        expansion = self.problem.salt.expansion if self.feedback else 0.0
        plane = self.problem.box.plane
        for n, (slab, program) in enumerate(zip(self.slabs, self._programs)):
            self._launch(
                slab,
                program,
                "find_density",
                (slab.nz * plane,),
                self.flow.scalars.buffers[n],
                np.uint32(PAD * plane),
                slab.device.real.type(expansion),
                self.neutrons.density.buffers[n],
                np.uint32(plane),
            )

    def step(self, dt: float) -> None:
        if self.moving:
            self.flow.move(dt, self._dt_before or dt)
        elif self._steps == 0:
            self.flow.keep_still()
        growth = 1.0
        if not self.holding_power and self._power_before > 0.0:
            # The fission rate half a step ahead, from how it changed over the last solution.
            ahead = (self._since_flux + 0.5 * dt) / self._between_powers
            growth = 1.0 + ahead * (1.0 - self._power_before / self.neutrons.power_w)
        self.flow.carry(dt, growth=growth, cooling=self.cooling)
        self._dt_before = dt
        self._since_flux += dt
        self._steps += 1
        self.time_s += dt
        if self._steps % self.neutron_interval == 0:
            if self.holding_power:
                self.find_flux()
            else:
                self.find_flux(dt=self._since_flux, tolerance=self.tolerance)

    def state(self) -> State:
        """Everything a run can continue from, on the host."""
        u, v, w = (field.read() for field in self.flow.velocity)
        flux = self.neutrons.flux.read() * self.neutrons.scale[:, None, None, None]
        return State(
            u=u,
            v=v,
            w=w,
            pressure=self.flow.pressure.read(),
            scalars=self.flow.scalars.read(),
            flux=flux.astype(np.float32),
            multiplication=self.neutrons.multiplication,
            holding_power=self.holding_power,
            lid_speed=self.flow.lid_speed,
            time_s=self.time_s,
        )

    def set_state(self, state: State) -> None:
        """Continue from ``state``, which may come from another mesh."""
        box, flow = self.problem.box, self.flow
        shape = (box.nz, box.ny, box.nx)
        flow.velocity[0].fill(lambda part: resample(state.u[part], shape, face_axis=2))
        flow.velocity[1].fill(lambda part: resample(state.v[part], shape, face_axis=1))
        flow.velocity[2].fill(lambda part: resample(state.w[part], shape, face_axis=0))
        flow.pressure.fill(lambda part: resample(state.pressure[part], shape))
        flow.scalars.fill(lambda part: resample(state.scalars[part], shape))
        flow.lid_speed = state.lid_speed
        flow.start()
        self.neutrons.restore(lambda group: resample(state.flux[group], shape), state.multiplication)
        self.time_s, self.holding_power = state.time_s, state.holding_power
        self._steps, self._dt_before = 0, None
        self.find_flux()
