"""Single terms of the coupled cavity, each in a setting where leaving it out or turning it round shows.

The benchmark is two-dimensional and laminar, so it says nothing about the third axis or the eddies.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from test_cavity import SCENARIO, _problem, _reactor, needs_opencl

from thorium_reactor.cavity import flow, multigrid, run
from thorium_reactor.cavity.problem import CavityProblem
from thorium_reactor.cavity.run import CavityHistory, CavityRun, closure, frame, stir
from thorium_reactor.cavity.scenario import Event, SpinUp, load_cavity_case
from thorium_reactor.cavity.simulation import CavityReactor
from thorium_reactor.cavity.slabs import Box, exchange
from thorium_reactor.opencl_device import OpenCLDevice

pytestmark = needs_opencl
Velocity = dict[str, np.ndarray]
#: Where each axis stands in an array of one cell-centred quantity.
PLACE = {"x": 2, "y": 1, "z": 0}


def _swirl(cells: int, size: float = 2.0) -> Velocity:
    """A velocity on the upper faces, free of divergence, with no symmetry between the axes: a discrete curl."""
    rng, waves = np.random.default_rng(3), np.sin(np.pi * np.outer([1, 2, 3], np.arange(cells + 1) / cells))
    x, y, z = (0.05 * np.einsum("abc,ak,bj,ci->kji", rng.normal(size=(3, 3, 3)), waves, waves, waves) for _ in range(3))
    u = np.diff(z, axis=1)[:-1] - np.diff(y, axis=0)[:, :-1]
    v = np.diff(x, axis=0)[:, :, :-1] - np.diff(z, axis=2)[:-1]
    w = np.diff(y, axis=2)[:, :-1] - np.diff(x, axis=1)[:, :, :-1]
    return {"x": u[:, :, 1:] * cells / size, "y": v[:, 1:] * cells / size, "z": w[1:] * cells / size}


def _still(problem: CavityProblem, slabs: int = 1) -> CavityReactor:
    """No lid, and nothing born of fissions."""
    reactor = _reactor(problem, slabs)
    reactor.flow.lid_speed = 0.0
    return reactor


def _set_flow(reactor: CavityReactor, velocity: Velocity, scalars: np.ndarray | None = None) -> None:
    flow = reactor.flow
    for field, name in zip(flow.velocity, "xyz"):
        field.write(velocity[name][None])
    flow.scalars.write(np.zeros(flow.scalars.read().shape) if scalars is None else scalars)
    flow.start()


def _velocity(reactor: CavityReactor) -> Velocity:
    return {name: field.read()[0].astype(float) for field, name in zip(reactor.flow.velocity, "xyz")}


# -- flow and what it carries --------------------------------------------------------


@pytest.mark.parametrize(("order", "slabs"), [("yxz", 1), ("xzy", 2), ("zyx", 2)])
def test_no_axis_is_special_without_a_lid_and_weight(order, slabs):
    """The same swirl with its axes renamed ends up as the same swirl with its axes renamed."""
    cells = 16
    problem = dataclasses.replace(_problem(cells), gravity=0.0, eddy_constant=0.5)
    turn = [PLACE[order["xyz".index(axis)]] for axis in "zyx"]
    blocks = 1.0 + np.random.default_rng(1).random((problem.scalars, 2, 2, 2))
    scalars = blocks.repeat(cells // 2, 1).repeat(cells // 2, 2).repeat(cells // 2, 3)
    turned_scalars = np.transpose(scalars, [0, *(1 + place for place in turn)])

    def turned(velocity: Velocity) -> Velocity:
        return {new: np.transpose(velocity[old], turn) for new, old in zip("xyz", order)}

    ends = []
    for velocity, carried in ((_swirl(cells), scalars), (turned(_swirl(cells)), turned_scalars)):
        reactor = _still(problem, slabs)
        _set_flow(reactor, velocity, carried)
        for _ in range(4):
            reactor.flow.move(0.02, 0.02)
            reactor.flow.carry(0.02, growth=1.0, cooling=0.0)
        ends.append((_velocity(reactor), reactor.flow.scalars.read()))
    (plain, carried), (got, got_carried) = ends
    largest = max(np.abs(part).max() for part in plain.values())
    for name, part in turned(plain).items():
        assert np.abs(got[name] - part).max() < 2.0e-3 * largest
    np.testing.assert_allclose(got_carried, np.transpose(carried, [0, *(1 + place for place in turn)]), rtol=2.0e-3)


def _vreman(velocity: Velocity, box: Box, constant: float) -> np.ndarray:
    """Vreman's formula in the inner cells, written out with numpy."""
    sizes = np.array([box.dx, box.dy, box.dz])
    centred = [0.5 * (field + np.roll(field, 1, axis=2 - axis)) for axis, field in enumerate(velocity.values())]
    gradient = np.array([[np.gradient(part, sizes[n], axis=2 - n) for part in centred] for n in range(3)])
    for axis, field in enumerate(velocity.values()):
        gradient[axis, axis] = (field - np.roll(field, 1, axis=2 - axis)) / sizes[axis]
    b = np.einsum("m,ma...,mc...->ac...", sizes**2, gradient, gradient)
    second = b[0, 0] * b[1, 1] + b[0, 0] * b[2, 2] + b[1, 1] * b[2, 2] - b[0, 1] ** 2 - b[0, 2] ** 2 - b[1, 2] ** 2
    return constant * np.sqrt(np.maximum(second, 0.0) / np.sum(gradient**2, axis=(0, 1)))


@pytest.mark.parametrize("flat", [True, False])
def test_the_eddy_viscosity_is_vremans_and_vanishes_at_walls(flat):
    """On cells of three different sides, and in a flow that varies along all axes: otherwise faults cancel."""
    problem = _problem(16, flat=flat)
    velocity = _swirl(16)
    if flat:
        velocity = {name: part[:, 8:9] * (name != "y") for name, part in velocity.items()}
    else:
        problem = dataclasses.replace(problem, box=Box(16, 16, 16, 0.125, 0.09, 0.16))
    reactor = _still(problem)
    _set_flow(reactor, velocity)
    reactor.flow.move(1.0e-6, 1.0e-6)
    eddy, slab = reactor.flow._eddy, reactor.flow.slabs[0]
    got = eddy.read()[0]
    assert got.max() > 0.1 * problem.salt.viscosity
    if not flat:
        inside = (slice(1, -1),) * 3
        expected = _vreman(velocity, problem.box, problem.eddy_constant)
        np.testing.assert_allclose(got[inside], expected[inside], rtol=2.0e-3, atol=1.0e-7)
    # Beyond a wall stands the opposite of what is inside, so that nothing is left on it.
    whole = slab.device.read(eddy.buffers[0], (slab.nz + 4, problem.box.ny, problem.box.nx), np.float32)
    np.testing.assert_array_equal(whole[1], -whole[2])
    np.testing.assert_array_equal(whole[-2], -whole[-3])


def _dissipated(velocity: Velocity, eddies: np.ndarray, size: float) -> float:
    """What eddies take from the sum of the squared velocities per second: twice 2 nu S:S, from each difference."""
    total = 0.0
    for name, part in velocity.items():
        stretch = np.diff(part, axis=PLACE[name], prepend=0.0) / size
        total += float((4.0 * eddies * stretch**2).sum())
    for a, b in ("xy", "xz", "yz"):
        along, across = PLACE[a], PLACE[b]
        # On the edges between four cells. Those on a wall have no eddies.
        edge = [slice(None)] * 3
        edge[along] = edge[across] = slice(None, -1)
        shear = (np.diff(velocity[a], axis=across) / size)[
            tuple(edge[n] if n == along else slice(None) for n in range(3))
        ]
        shear = (
            shear
            + (np.diff(velocity[b], axis=along) / size)[
                tuple(edge[n] if n == across else slice(None) for n in range(3))
            ]
        )
        around = eddies
        for axis in (along, across):
            low, high = (np.take(around, np.arange(around.shape[axis] - 1) + n, axis=axis) for n in (0, 1))
            around = 0.5 * (low + high)
        total += float((2.0 * around * shear**2).sum())
    return total


def test_eddies_take_as_much_energy_as_their_stress_does():
    dt, velocity = 2.0e-4, _swirl(16)
    problem = dataclasses.replace(_problem(16), eddy_constant=1.0, gravity=0.0)
    energies = []
    for constant in (1.0, 0.0):
        reactor = _still(dataclasses.replace(problem, eddy_constant=constant))
        _set_flow(reactor, velocity)
        reactor.flow.move(dt, dt)
        energies.append(sum((part**2).sum() for part in _velocity(reactor).values()))
        if constant:
            eddies = reactor.flow._eddy.read()[0].astype(float)
    assert (energies[1] - energies[0]) / dt == pytest.approx(_dissipated(velocity, eddies, problem.box.dx), rel=1.0e-2)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_heat_mixes_with_the_eddies_over_the_turbulent_prandtl_number(axis):
    """In still salt with a given eddy viscosity a cosine only fades, at a rate that is known exactly."""
    cells, eddies, dt = 16, 1.0e-2, 0.5
    problem = _problem(cells, decay_heat=(), turbulent_prandtl=0.5)
    reactor = _still(problem)
    flow = reactor.flow
    wave = np.cos(np.pi * (np.arange(cells) + 0.5) / cells).reshape([-1 if n == axis else 1 for n in range(3)])
    scalars = np.zeros(flow.scalars.read().shape)
    scalars[0] = wave
    flow.scalars.write(scalars)
    flow.start()
    flow._eddy.write(np.full((1, cells, cells, cells), eddies))
    flow._wall_cells(flow._eddy, -1.0)
    flow.carry(dt, growth=1.0, cooling=0.0)
    diffusivity = eddies / problem.turbulent_prandtl + problem.salt.viscosity / problem.salt.prandtl
    fading = diffusivity * 2.0 * (1.0 - np.cos(np.pi / cells)) / problem.box.dx**2 * dt
    np.testing.assert_allclose(flow.scalars.read()[0], (1.0 - fading + 0.5 * fading**2) * scalars[0], atol=2.0e-6)
    assert fading > 0.01


def test_the_limited_flux_is_of_third_order_where_nothing_needs_a_limit():
    """The face value is (-far + 5 upwind + 2 downwind) / 6, put through the same two stages here."""
    cells, speed, dt = 16, 0.1, 1.0e-2
    problem = _problem(cells, flat=True, decay_heat=(), eddy_constant=0.0)
    spread_out = dataclasses.replace(problem.salt, prandtl=1.0e12, schmidt=1.0e12)
    reactor = _still(dataclasses.replace(problem, salt=spread_out))
    flow = reactor.flow
    along = np.full((1, cells, 1, cells), speed)
    along[..., -1] = 0.0
    for mean, values in zip(flow._mean, (along, 0.0 * along, 0.0 * along)):
        mean.write(values)
    flow._wall_velocity(flow._mean)
    start = np.exp(3.0 * np.arange(cells) / cells)
    flow.scalars.write(np.ones(flow.scalars.read().shape) * start)
    flow.start()
    flow.carry(dt, growth=1.0, cooling=0.0)

    def rate(q: np.ndarray) -> np.ndarray:
        """Of cells 2 to ``cells - 2``; near the walls the fluxes are others."""
        faces = (-q[:-2] + 5.0 * q[1:-1] + 2.0 * q[2:]) / 6.0
        return np.pad(-speed * np.diff(faces) / problem.box.dx, (2, 1))

    half = start + dt * rate(start)
    expected = 0.5 * (start + half + dt * rate(half))
    inner = slice(4, cells - 3)
    np.testing.assert_allclose((flow.scalars.read()[0, 5, 0] - start)[inner], (expected - start)[inner], rtol=2.0e-3)


def test_weight_turns_the_salt_as_fast_as_its_temperature_varies():
    """The curl of the velocity, which no pressure can change, grows by g beta dT/dx: with the temperature at
    the middle of the step, taken from the present one and the one before."""
    dt, cells = 1.0e-2, 16
    problem = _problem(cells, eddy_constant=0.0)
    reactor = _still(problem)
    flow = reactor.flow
    wave = np.cos(np.pi * (np.arange(cells) + 0.5) / cells)
    scalars = np.zeros(flow.scalars.read().shape)
    scalars[0] = 10.0 * wave
    flow.scalars.write(scalars)
    flow.start()
    scalars[0] *= 1.2
    flow.scalars.write(scalars)  # What was remembered as the temperature before is a fifth lower.
    flow.move(dt, dt)
    velocity = _velocity(reactor)
    curl = (np.diff(velocity["z"], axis=2)[:-1] - np.diff(velocity["x"], axis=0)[:, :, :-1]) / problem.box.dx
    middle = 10.0 * (1.2 + 0.5 * 0.2) * np.diff(wave) / problem.box.dx
    expected = problem.gravity * problem.salt.expansion * middle * dt
    np.testing.assert_allclose(curl[4:-4, 4:-4], np.broadcast_to(expected, curl[4:-4, 4:-4].shape), rtol=5.0e-3)


def test_a_new_lid_speed_counts_from_the_first_stage_on():
    ends = []
    for known_before in (True, False):
        flow = _still(_problem(8)).flow
        flow.lid_speed = 0.5
        if known_before:
            flow.start()
        flow.move(0.05, 0.05)
        ends.append(flow.velocity[0].read())
    np.testing.assert_array_equal(*ends)
    assert np.abs(ends[0]).max() > 0.0


def test_pressure_and_flow_do_not_depend_on_the_slabs(monkeypatch):
    """With the coarse levels shared as well, as they are from 128 cells a side on."""
    monkeypatch.setattr(multigrid, "WHOLE_CELLS", 0)
    ends = []
    for slabs in (1, 2):
        reactor = _still(_problem(32), slabs)
        _set_flow(reactor, _swirl(32))
        for _ in range(6):
            reactor.flow.move(0.02, 0.02)
        pressure = reactor.flow.pressure.read()[0].astype(float)
        ends.append((_velocity(reactor), pressure - pressure.mean()))
    (one, pressure), (two, other) = ends
    largest = max(np.abs(part).max() for part in one.values())
    for name, part in one.items():
        assert np.abs(two[name] - part).max() < 5.0e-4 * largest
    assert np.abs(other - pressure).max() < 1.0e-2 * np.abs(pressure).max()


def _one_after_another(slabs, stages, fields) -> None:
    for stage in stages:
        for number, slab in enumerate(slabs):
            stage(number, 0, slab.nz)
    exchange(fields)


@pytest.mark.parametrize("slabs", [2, 3])
def test_exchanging_planes_while_the_rest_is_computed_changes_no_bit(slabs, monkeypatch):
    monkeypatch.setattr(multigrid, "WHOLE_CELLS", 512)
    states = []
    for overlapping in (True, False):
        if not overlapping:
            monkeypatch.setattr(multigrid, "run", _one_after_another)
            monkeypatch.setattr(flow, "run", _one_after_another)
        reactor = CavityReactor(_problem(8 * slabs), [OpenCLDevice() for _ in range(slabs)])
        stir(reactor)
        for _ in range(10):
            reactor.step(0.02)
        states.append((reactor.state(), reactor.neutrons.power_w))
    (one, power), (other, same_power) = states
    assert power == same_power and one.multiplication == other.multiplication
    for name in ("u", "v", "w", "pressure", "scalars", "flux"):
        np.testing.assert_array_equal(getattr(one, name), getattr(other, name))


# -- neutrons ------------------------------------------------------------------------


def test_the_flux_answers_a_density_that_varies():
    """Thinner salt absorbs, scatters and fissions less, and lets neutrons further: against a dense solution."""
    problem = _problem(8, flat=True)
    material, n, h = problem.material, 8, problem.box.dx
    x = (np.arange(n) + 0.5) / n
    rise = 900.0 * x[None, :] * x[:, None] ** 2
    density = (1.0 - problem.salt.expansion * rise).ravel()
    cells, number = n * n, np.arange(n * n).reshape(n, n)
    losses = np.zeros((material.groups * cells,) * 2)
    for g, d in enumerate(material.diffusion):
        own = np.diag(material.removal[g] * density)
        for low, high in ((number[:, :-1], number[:, 1:]), (number[:-1], number[1:])):
            a, b = low.ravel(), high.ravel()
            between = d * 2.0 / (density[a] + density[b]) / h**2
            for row, column, sign in ((a, a, 1.0), (b, b, 1.0), (a, b, -1.0), (b, a, -1.0)):
                np.add.at(own, (row, column), sign * between)
        for edge in (number[:, 0], number[:, -1], number[0], number[-1]):
            own[edge, edge] += 1.0 / (h * density[edge] / (2.0 * d) + 2.0) / h
        here = slice(g * cells, (g + 1) * cells)
        losses[here, here] = own
        for f in range(g):
            losses[here, slice(f * cells, (f + 1) * cells)] = -np.diag(material.scatter[f, g] * density)
    births = np.hstack([np.diag(produced * density) for produced in material.production])
    spectrum = np.kron(material.prompt[:, None], np.eye(cells))
    exact = float(np.max(np.linalg.eigvals(births @ np.linalg.solve(losses, spectrum)).real))
    reactor = _reactor(problem)
    scalars = np.zeros(reactor.flow.scalars.read().shape)
    scalars[0] = rise[:, None, :]
    reactor.flow.scalars.write(scalars)
    reactor.flow.start()
    reactor.find_flux(tolerance=1.0e-7)
    assert reactor.neutrons.multiplication == pytest.approx(exact, rel=1.0e-6)


@pytest.mark.slow
def test_the_power_depends_on_the_step_only_in_second_order():
    """A step of reactivity: without the extrapolation of the fission rate the error is of first order."""
    powers = []
    for dt in (0.04, 0.02):
        reactor = CavityReactor(_problem(8), [OpenCLDevice()])
        stir(reactor)
        for _ in range(3):
            reactor.find_flux(tolerance=1.0e-7)
        reactor.holding_power = reactor.moving = False
        reactor.tolerance = 1.0e-7
        reactor.neutrons.multiplication = 1.0 / (1.0 / reactor.neutrons.multiplication + 200.0e-5)
        for _ in range(2):
            reactor.find_flux(dt=dt, tolerance=1.0e-7)
        for _ in range(round(0.4 / dt)):
            reactor.step(dt)
        powers.append(reactor.neutrons.power_w)
    assert powers[0] == pytest.approx(powers[1], rel=1.0e-3)
    assert abs(powers[1] / 2.0e9 - 1.0) > 0.1


# -- runs, records and states ----------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("slabs", [1, 2])
def test_a_run_answers_a_lid_that_coasts_down(slabs, monkeypatch):
    """In thick salt that weighs nothing, so that nothing else keeps it moving."""
    case = load_cavity_case(SCENARIO).on_mesh(16)
    thick = dataclasses.replace(case.problem.salt, viscosity=0.1)
    case = dataclasses.replace(case, problem=dataclasses.replace(case.problem, salt=thick, gravity=0.0))
    trip = Event(0.5, "lid_speed_m_s", 0.0, time_constant_s=1.0)
    case = dataclasses.replace(
        case, spin_up=(SpinUp(8, 10.0), SpinUp(16, 4.0)), events=(trip,), duration_s=4.0, frame_interval_s=2.0
    )
    monkeypatch.setattr(run, "SECONDS_BETWEEN_WRITES", 0.0)
    rows: list[int] = []
    factors: list[tuple[float, float]] = []
    step = CavityReactor.step

    def noting(reactor: CavityReactor, dt: float) -> None:
        step(reactor, dt)
        if reactor.holding_power and reactor.problem.box.nx == 16:
            factors.append((reactor.time_s, reactor.neutrons.multiplication))

    monkeypatch.setattr(CavityReactor, "step", noting)

    def keep(history: CavityHistory, last: bool) -> None:
        rows.append(len(history.columns["time_s"]))

    history = CavityRun(case, [OpenCLDevice() for _ in range(slabs)], keep=keep).execute()
    assert len(rows) > 5 and rows[0] < 5
    assert history.column("lid_speed_m_s")[-1] == pytest.approx(0.5 * np.exp(-3.5), rel=1.0e-3)
    assert history.column("rms_speed_m_s")[-1] < 0.5 * history.column("rms_speed_m_s")[0]
    assert abs(closure(history, case.problem)) < 2.0e-3
    assert history.column("fission_power_w")[0] == pytest.approx(case.problem.power_w, rel=1.0e-3)
    # Critical is what the salt was on average over the second half of the last spin-up, from 12 to 14 s.
    early, late = (np.mean([k for time, k in factors if (time > 12.0) == second]) for second in (False, True))
    assert abs(history.multiplication - late) < 0.05 * abs(early - late)


def test_the_heat_balance_counts_what_the_salt_keeps():
    """Of 3 MW produced 1 MW is removed. The salt has to warm up by the rest, or it is missing."""
    problem = _problem(8)
    capacity = problem.salt.heat_capacity * problem.box.cells * problem.box.volume
    for warming, missing in ((2.0e6 / capacity, 0.0), (0.0, 2.0 / 3.0)):
        history = CavityHistory()
        for time in (0.0, 1.0, 3.0):
            history.add(
                {
                    "time_s": time,
                    "heat_to_salt_w": 3.0e6,
                    "heat_removed_w": 1.0e6,
                    "mean_temperature_k": 1000.0 + warming * time,
                }
            )
        assert closure(history, problem) == pytest.approx(missing, abs=1.0e-6)


@pytest.mark.parametrize("slabs", [1, 2])
def test_a_record_and_a_frame_are_of_the_whole_box(slabs):
    reactor = CavityReactor(_problem(16), [OpenCLDevice() for _ in range(slabs)])
    stir(reactor)
    for _ in range(5):
        reactor.step(0.02)
    state, record, picture = reactor.state(), reactor.flow.record(), frame(reactor)
    np.testing.assert_allclose(record.mean_scalars, state.scalars.mean(axis=(1, 2, 3)), rtol=1.0e-5)
    squares = state.u[0] ** 2 + state.v[0] ** 2 + state.w[0] ** 2
    assert record.highest_speed == pytest.approx(np.sqrt(squares.max()), rel=1.0e-5)
    assert record.mean_square_speed == pytest.approx(squares.mean(), rel=1.0e-5)
    np.testing.assert_allclose(picture["temperature_k"], 900.0 + state.scalars[0][:, 8], rtol=1.0e-5)
    np.testing.assert_allclose(picture["speed_x_m_s"], state.u[0][:, 8], atol=1.0e-7)
    np.testing.assert_allclose(picture["speed_z_m_s"], state.w[0][:, 8], atol=1.0e-7)
    decays = np.tensordot(reactor.problem.material.decay, state.scalars[1:9], axes=1)[:, 8]
    np.testing.assert_allclose(picture["delayed_neutrons_per_m3_s"], 1.0e18 * decays, rtol=1.0e-2)


def test_a_state_moves_to_another_number_of_devices():
    problem = _problem(16)
    first, second = (CavityReactor(problem, [OpenCLDevice() for _ in range(count)]) for count in (1, 2))
    stir(first)
    for _ in range(20):
        first.step(0.02)
    second.set_state(first.state())
    for name in ("u", "v", "w", "pressure", "scalars"):
        np.testing.assert_array_equal(getattr(second.state(), name), getattr(first.state(), name))
    for _ in range(5):
        first.step(0.02)
        second.step(0.02)
    one, other = first.state(), second.state()
    for name in "uvw":
        assert np.abs(getattr(one, name) - getattr(other, name)).max() < 1.0e-4


def test_a_flow_or_a_flux_that_is_no_number_stops_the_run():
    reactor = CavityReactor(_problem(8), [OpenCLDevice()])
    stir(reactor)
    for field in (reactor.flow.velocity[1], reactor.neutrons.flux):
        values = field.read()
        values[0, 3, 3, 3] = np.nan
        field.write(values)
    with pytest.raises(FloatingPointError, match="flow"):
        reactor.flow.record()
    with pytest.raises(FloatingPointError, match="flux"):
        reactor.neutrons.solve(reactor.flow.sources, 3, dt=0.01, tolerance=1.0e-4)


def test_a_state_on_a_finer_mesh_keeps_its_faces():
    def linear(cells: int, axis: str) -> np.ndarray:
        places = 0.01 * (np.arange(cells) + 1.0) / cells
        return np.broadcast_to(places.reshape([-1 if n == PLACE[axis] else 1 for n in range(3)]), (1, *(cells,) * 3))

    coarse, fine = (CavityReactor(_problem(cells), [OpenCLDevice()]) for cells in (8, 16))
    stir(coarse)
    faces = {name: linear(8, axis) for name, axis in zip("uvw", "xyz")}
    fine.set_state(dataclasses.replace(coarse.state(), **faces))
    for part, axis in zip(_velocity(fine).values(), "xyz"):
        np.testing.assert_allclose(part, linear(16, axis)[0], rtol=1.0e-6)
