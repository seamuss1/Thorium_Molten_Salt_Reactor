"""Takes a cavity case through its spin-up and its events, and keeps the record."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from thorium_reactor.cavity.flow import DELAYED, FISSION_HEAT
from thorium_reactor.cavity.problem import FLUX_UNIT, CavityProblem
from thorium_reactor.cavity.scenario import CavityCase
from thorium_reactor.cavity.simulation import CavityReactor, check_fit
from thorium_reactor.opencl_device import OpenCLDevice

#: Steps between looks at the flow, which set the length of the next steps.
STEPS_PER_LOOK = 10
#: Explicit diffusion of momentum along three axes stays stable below 1/6.
DIFFUSION_LIMIT = 0.12
#: Decay is explicit as well, and stable below 2.
DECAY_LIMIT = 0.5
#: A step may grow by this much from one look to the next.
STEP_GROWTH = 1.1
#: The last part of the spin-up on the final mesh over which the reactor's mean
#: multiplication factor is taken: the salt is never at rest, and neither is the factor.
CRITICAL_FRACTION = 0.5
#: Further from the mean than this, the last value of that factor is worth a warning.
SETTLED_PCM = 30.0
#: After a step that changes the power by more, the next one is half as long.
POWER_CHANGE = 0.1
FRAME_CELLS = 128
#: A long run that fails leaves behind what it had until so long before.
SECONDS_BETWEEN_WRITES = 60.0


@dataclass
class CavityHistory:
    """What a run leaves behind. Times count from when the power was let go."""

    columns: dict[str, list[float]] = field(default_factory=dict)
    frames: list[dict[str, np.ndarray]] = field(default_factory=list)
    frame_times: list[float] = field(default_factory=list)
    multiplication: float = 1.0
    #: How much the reactivity of the stirred salt varied while that factor was averaged.
    scatter_pcm: float = 0.0
    steps: int = 0
    spin_up_wall_s: float = 0.0
    transient_wall_s: float = 0.0
    neutron_cycles: int = 0

    def add(self, row: dict[str, float]) -> None:
        for name, value in row.items():
            self.columns.setdefault(name, []).append(value)

    def column(self, name: str) -> np.ndarray:
        return np.array(self.columns[name])


class CavityRun:
    def __init__(
        self,
        case: CavityCase,
        devices: Sequence[OpenCLDevice],
        *,
        report: Callable[[str], None] | None = None,
        keep: Callable[[CavityHistory, bool], None] | None = None,
    ) -> None:
        """``report`` is told how the run goes. ``keep`` is given the history to write down: now
        and then, and at last, also after a failure, with True."""
        self.case, self.devices = case, list(devices)
        self.history = CavityHistory()
        self._report = report or (lambda message: None)
        self._keep = keep or (lambda history, last: None)

    def execute(self) -> CavityHistory:
        check_fit(self.case.problem, self.devices)
        started = time.perf_counter()
        reactor = self._spin_up()
        self.history.spin_up_wall_s = time.perf_counter() - started
        started = time.perf_counter()
        try:
            self._transient(reactor)
        finally:
            self.history.transient_wall_s = time.perf_counter() - started
            self._keep(self.history, True)
        return self.history

    # -- before the events ---------------------------------------------------------

    def _spin_up(self) -> CavityReactor:
        """At constant power on finer and finer meshes, the last of which is the case's own."""
        stages = [(stage.cells, stage.duration_s) for stage in self.case.spin_up]
        if not stages or stages[-1][0] != self.case.problem.box.nx:
            raise ValueError("The last stage of the spin-up has to be on the mesh of the case.")
        state = None
        for number, (cells, duration) in enumerate(stages, start=1):
            problem, last = self.case.on_mesh(cells).problem, number == len(stages)
            # Coarse meshes do not have the planes for many slabs, nor the work.
            reactor = CavityReactor(problem, self.devices if last else self.devices[:1])
            if state is None:
                stir(reactor)
            else:
                reactor.set_state(state)
            factors: list[tuple[float, float]] = []
            begun, wall = reactor.time_s, time.perf_counter()
            pace = Pace(reactor, self.case.courant)
            while reactor.time_s - begun < duration * (1.0 - 1.0e-9):
                pace.advance(begun + duration)
                factors.append((reactor.time_s - begun, reactor.neutrons.multiplication))
            seconds = time.perf_counter() - wall
            self._report(
                f"spin-up on {cells} cells: {duration:g} s in {pace.steps} steps, {seconds:.0f} s, "
                f"mean {pace.record.mean_scalars[0]:.1f} K above the reference, "
                f"up to {pace.record.highest_speed:.2f} m/s, {reactor.neutrons.reactivity_pcm:.1f} pcm"
            )
            if not last:
                state = reactor.state()
                # The next mesh needs the memory.
                del reactor, pace
        late = [factor for elapsed, factor in factors if elapsed >= CRITICAL_FRACTION * duration]
        reactor.neutrons.multiplication = float(np.mean(late))
        self.history.multiplication = reactor.neutrons.multiplication
        self.history.scatter_pcm = float(np.std(late)) / reactor.neutrons.multiplication**2 * 1.0e5
        settling = abs(factors[-1][1] - reactor.neutrons.multiplication) / reactor.neutrons.multiplication**2 * 1.0e5
        self._report(
            f"critical at {reactor.neutrons.reactivity_pcm:.1f} pcm, with a scatter of {self.history.scatter_pcm:.1f} pcm"
            + (
                f"; the salt had not settled: the last value is {settling:.0f} pcm off"
                if settling > SETTLED_PCM
                else ""
            )
        )
        return reactor

    # -- the events ----------------------------------------------------------------

    def _transient(self, reactor: CavityReactor) -> None:
        case, history = self.case, self.history
        begun = reactor.time_s
        reactor.holding_power = False
        pace = Pace(reactor, case.courant)
        next_record, next_frame, wall = 0.0, 0.0, time.perf_counter()
        kept = wall

        def controls(now: float) -> None:
            reactor.flow.lid_speed = case.control("lid_speed_m_s", now)
            reactor.cooling = case.problem.salt.cooling * case.control("cooling_fraction", now)

        while True:
            now = reactor.time_s - begun
            finished = now >= case.duration_s * (1.0 - 1.0e-9)
            if now >= next_record - 1.0e-9 or finished:
                controls(now)
                pace.look()
                self._record(reactor, pace, now)
                next_record += case.record_interval_s
            if now >= next_frame - 1.0e-9 or finished:
                history.frames.append(frame(reactor))
                history.frame_times.append(now)
                next_frame += case.frame_interval_s
                spent = time.perf_counter() - wall
                self._report(
                    f"t {now:7.2f} s  power {reactor.neutrons.power_w / case.problem.power_w:7.4f}  "
                    f"mean {pace.record.mean_scalars[0]:6.1f} K  {pace.steps} steps  {spent:.0f} s"
                )
            history.steps, history.neutron_cycles = pace.steps, pace.cycles
            if time.perf_counter() - kept > SECONDS_BETWEEN_WRITES and not finished:
                self._keep(history, False)
                kept = time.perf_counter()
            if finished:
                break
            pace.advance(begun + min(case.duration_s, next_record, next_frame), controls, begun)

    def _record(self, reactor: CavityReactor, pace: Pace, now: float) -> None:
        problem, flow = self.case.problem, pace.record
        salt, volume = problem.salt, problem.box.cells * problem.box.volume
        families = 1 + len(problem.material.beta)
        late = [
            part * rate for part, rate in zip(flow.mean_scalars[families:], (rate for _, rate in problem.decay_heat))
        ]
        prompt = 1.0 - sum(part for part, _ in problem.decay_heat)
        self.history.add(
            {
                "time_s": now,
                "fission_power_w": reactor.neutrons.power_w,
                "decay_heat_w": sum(late) * volume,
                "heat_to_salt_w": prompt * reactor.neutrons.power_w + sum(late) * volume,
                "heat_removed_w": reactor.cooling * flow.mean_scalars[0] * volume,
                "mean_temperature_k": salt.reference_k + flow.mean_scalars[0],
                "highest_temperature_k": salt.reference_k + flow.highest_rise_k,
                "lowest_temperature_k": salt.reference_k + flow.lowest_rise_k,
                "highest_speed_m_s": flow.highest_speed,
                "rms_speed_m_s": float(np.sqrt(flow.mean_square_speed)),
                "delayed_neutron_decays_per_m3_s": FLUX_UNIT
                * float(problem.material.decay @ flow.mean_scalars[1:families]),
                "lid_speed_m_s": reactor.flow.lid_speed,
                "cooling_fraction": reactor.cooling / salt.cooling,
                "time_step_s": pace.taken,
                "courant_number": pace.largest_courant(),
                "neutron_cycles_per_step": pace.cycles / max(pace.steps, 1),
            }
        )


class Pace:
    """Steps a reactor with the longest step that the flow allows."""

    def __init__(self, reactor: CavityReactor, courant: float) -> None:
        self.reactor, self.courant = reactor, courant
        self.steps = self.cycles = 0
        self.dt = 0.0
        #: The last step taken, which may be shorter to land on a time that was asked for.
        self.taken = 0.0
        self._largest = 0.0
        self._since = 0
        self.look()

    def look(self) -> None:
        self.record = self.reactor.flow.record()
        self._largest = max(self._largest, self.record.courant_rate * self.taken)
        problem, record = self.reactor.problem, self.record
        box, salt = problem.box, problem.salt
        steepest = sum(box.couplings()) / 3.0
        spreading = salt.viscosity * max(1.0, 1.0 / salt.prandtl, 1.0 / salt.schmidt)
        rates = (
            *problem.material.decay,
            *(rate for _, rate in problem.decay_heat),
            self.reactor.cooling / salt.heat_capacity,
        )
        limit = min(DIFFUSION_LIMIT / (spreading * steepest), DECAY_LIMIT / max(rates))
        # Until the next look buoyancy speeds the salt up, also from rest, driven by the spread of
        # its temperature or at least by what the power would bring about. In cells per second:
        moving = max(record.courant_rate, abs(self.reactor.flow.lid_speed) / box.dx)
        design = problem.power_w / (salt.cooling * box.cells * box.volume)
        spread = max(record.highest_rise_k - record.lowest_rise_k, design)
        gaining = problem.gravity * salt.expansion * spread * STEPS_PER_LOOK / box.dz
        # The longest step for which step * (moving + gaining * step) is the Courant number.
        limit = min(limit, 2.0 * self.courant / (moving + np.sqrt(moving**2 + 4.0 * gaining * self.courant)))
        self.dt = min(limit, STEP_GROWTH * self.dt) if self.dt else limit
        self._since = 0

    def largest_courant(self) -> float:
        """The largest Courant number seen since this was last asked for."""
        largest, self._largest = self._largest, 0.0
        return largest

    def advance(self, until: float, controls: Callable[[float], None] | None = None, begun: float = 0.0) -> None:
        """A few steps, but not past ``until``. ``controls`` is told the middle of each step."""
        if self._since >= STEPS_PER_LOOK:
            self.look()
        remaining = until - self.reactor.time_s
        # Land on the end without a sliver of a step.
        dt = remaining / max(1, int(np.ceil(remaining / self.dt - 1.0e-6)))
        if controls is not None:
            controls(self.reactor.time_s - begun + 0.5 * dt)
        power = self.reactor.neutrons.power_w
        self.reactor.step(dt)
        self.taken = dt
        if abs(self.reactor.neutrons.power_w / power - 1.0) > POWER_CHANGE:
            self.dt *= 0.5
        self.steps += 1
        self._since += 1
        self.cycles += self.reactor.last_cycles


def stir(reactor: CavityReactor) -> None:
    """Start from still salt with well-mixed inventories in balance with the power.

    Slow families are nearly uniform in stirred salt, and fast ones find their place
    within seconds, so nothing has to wait for hours of build-up.
    """
    problem, box = reactor.problem, reactor.problem.box
    density = problem.power_w / (box.cells * box.volume)
    material = problem.material
    reactor.flow.lid_speed = problem.lid_speed
    reactor.find_flux()
    neutrons = float(reactor.flow.sources.read()[0].mean())
    levels = [density / problem.salt.cooling]
    levels += [part * neutrons / rate for part, rate in zip(material.beta, material.decay)]
    levels += [part * density / rate for part, rate in problem.decay_heat]
    scalars = np.array(levels)[:, None, None, None] * np.ones((1, box.nz, box.ny, box.nx))
    # Without a seed, a symmetric start would stay symmetric for a long time.
    wave = [np.sin(np.pi * mode * (np.arange(n) + 0.5) / n) for mode, n in ((3, box.nz), (5, box.ny), (4, box.nx))]
    scalars[0] *= 1.0 + 0.01 * wave[0][:, None, None] * wave[1][None, :, None] * wave[2][None, None, :]
    reactor.flow.scalars.write(scalars)
    reactor.flow.start()
    reactor.find_flux()


def frame(reactor: CavityReactor) -> dict[str, np.ndarray]:
    """The vertical plane along the lid's motion through the middle, as ``(z, x)``, coarse enough to keep many."""
    box, flow = reactor.problem.box, reactor.flow
    step = max(1, box.nx // FRAME_CELLS)

    def coarse(plane: np.ndarray) -> np.ndarray:
        rows, columns = box.nz // step * step, box.nx // step * step
        blocks = plane[:rows, :columns].reshape(rows // step, step, columns // step, step)
        return blocks.mean(axis=(1, 3)).astype(np.float32)

    return {
        "temperature_k": coarse(flow.scalars.slice_y(0)) + np.float32(reactor.problem.salt.reference_k),
        "speed_x_m_s": coarse(flow.velocity[0].slice_y(0)),
        "speed_z_m_s": coarse(flow.velocity[2].slice_y(0)),
        "fission_heat_w_m3": coarse(flow.sources.slice_y(FISSION_HEAT)),
        "delayed_neutrons_per_m3_s": coarse(flow.sources.slice_y(DELAYED)) * np.float32(FLUX_UNIT),
    }


def _integral(values: np.ndarray, times: np.ndarray) -> float:
    """By the trapezoidal rule. ``np.trapezoid`` only exists from NumPy 2.0 on."""
    return float(np.sum((values[1:] + values[:-1]) * np.diff(times)) / 2.0)


def closure(history: CavityHistory, problem: CavityProblem) -> float:
    """Heat produced less heat removed less heat stored over the events, relative to heat produced.

    Integrated over the recorded rows, so it includes the error of the trapezoidal rule: some
    1e-5 with ten rows a second, more with fewer or where the power jumps.
    """
    times = history.column("time_s")
    volume = problem.box.cells * problem.box.volume
    produced = _integral(history.column("heat_to_salt_w"), times)
    removed = _integral(history.column("heat_removed_w"), times)
    warmth = history.column("mean_temperature_k")
    stored = (warmth[-1] - warmth[0]) * problem.salt.heat_capacity * volume
    return float((produced - removed - stored) / produced)
