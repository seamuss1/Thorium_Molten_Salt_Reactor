"""The coupled 3D cavity: against exact and published solutions, and against itself on several slabs."""

from __future__ import annotations

import csv
import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
from conftest import usable_opencl

from thorium_reactor.accelerators import BackendUnavailable
from thorium_reactor.cavity import multigrid, results
from thorium_reactor.cavity.multigrid import check_halving
from thorium_reactor.cavity.problem import CavityProblem
from thorium_reactor.cavity.results import on_other_mesh, run_cavity_case
from thorium_reactor.cavity.run import CavityRun, Pace, closure, stir
from thorium_reactor.cavity.scenario import CavityCase, Event, SpinUp, load_cavity_case
from thorium_reactor.cavity.simulation import CavityReactor
from thorium_reactor.cavity.slabs import Box, Field, cut, exchange
from thorium_reactor.cavity.state import resample
from thorium_reactor.config import ConfigError
from thorium_reactor.opencl_device import OpenCLDevice

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "configs/cavity/loss_of_flow_and_heat_sink.yaml"
needs_opencl = pytest.mark.skipif(not usable_opencl(), reason="needs an OpenCL device with float64")


def _problem(cells: int, *, flat: bool = False, **changes) -> CavityProblem:
    problem = load_cavity_case(SCENARIO).on_mesh(cells).problem
    if flat:
        size = 2.0 / cells
        problem = dataclasses.replace(problem, box=Box(cells, 1, cells, size, 1.0, size), power_w=1.0e9)
    return dataclasses.replace(problem, **changes)


def _syrup(problem: CavityProblem) -> CavityProblem:
    """The benchmark's own viscosity, with which a lid moves the whole box within seconds."""
    return dataclasses.replace(problem, salt=dataclasses.replace(problem.salt, viscosity=2.5e-2))


def _reactor(problem: CavityProblem, slabs: int = 1) -> CavityReactor:
    reactor = CavityReactor(problem, [OpenCLDevice() for _ in range(slabs)])
    reactor.flow.start()
    return reactor


def _balance_precursors(reactor: CavityReactor) -> None:
    """Precursors as they are where the salt does not move."""
    material, scalars = reactor.problem.material, reactor.flow.scalars.read()
    births = reactor.flow.sources.read()[0]
    for number, (part, rate) in enumerate(zip(material.beta, material.decay), start=1):
        scalars[number] = part * births / rate
    reactor.flow.scalars.write(scalars)
    reactor.flow.start()


def _critical(problem: CavityProblem, slabs: int = 1) -> CavityReactor:
    reactor = _reactor(problem, slabs)
    for _ in range(4):
        reactor.find_flux(tolerance=1.0e-7)
        _balance_precursors(reactor)
    return reactor


def _operators(problem: CavityProblem) -> tuple[np.ndarray, np.ndarray]:
    """Losses, and neutrons born per flux, of a flat box as dense matrices, written independently of the kernels."""
    material, n, h = problem.material, problem.box.nx, problem.box.dx
    line, groups = np.eye(n), material.groups
    losses = np.zeros((groups * n * n, groups * n * n))
    for g, d in enumerate(material.diffusion):
        along = (np.diag(np.full(n, 2.0)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)) * d / h**2
        # Half a cell of diffusion, then nothing comes back: J = flux / 2 at the wall.
        along[0, 0] = along[-1, -1] = d / h**2 + 1.0 / (h / (2.0 * d) + 2.0) / h
        here = slice(g * n * n, (g + 1) * n * n)
        losses[here, here] = np.kron(line, along) + np.kron(along, line) + material.removal[g] * np.eye(n * n)
        for f in range(g):
            losses[here, slice(f * n * n, (f + 1) * n * n)] = -material.scatter[f, g] * np.eye(n * n)
    return losses, np.kron(material.production[None, :], np.eye(n * n))


def _spread(spectrum: np.ndarray, cells: int) -> np.ndarray:
    return np.kron(spectrum[:, None], np.eye(cells))


# -- neutrons ------------------------------------------------------------------------


@needs_opencl
@pytest.mark.parametrize("cells", [8, *(pytest.param(cells, marks=pytest.mark.slow) for cells in (12, 16))])
def test_the_multiplication_factor_is_that_of_the_same_equations_solved_densely(cells):
    problem = _problem(cells, flat=True)
    material = problem.material
    losses, births = _operators(problem)
    spectrum = material.prompt + material.beta.sum() * material.delayed
    exact = float(np.max(np.linalg.eigvals(births @ np.linalg.solve(losses, _spread(spectrum, cells**2))).real))
    reactor = _critical(problem)
    assert reactor.neutrons.multiplication == pytest.approx(exact, rel=3.0e-7)
    assert reactor.neutrons.power_w == pytest.approx(problem.power_w, rel=1.0e-6)


@needs_opencl
def test_still_salt_has_the_published_reactivity():
    """Step 0.2 of the CNRS benchmark: 465.6 pcm from Moltres, which solves the same diffusion equations.

    S. M. Park and M. Munk, Annals of Nuclear Energy 173 (2022) 109111, table 3. The first solution knows
    no delayed neutrons, and the next one starts from its factor, at which the prompt balance is singular.
    """
    assert _critical(_problem(128, flat=True)).neutrons.reactivity_pcm == pytest.approx(465.6, abs=1.5)


@needs_opencl
def test_going_prompt_critical_within_a_step_is_an_error():
    reactor = _critical(_problem(8, flat=True, lid_speed=0.0))
    reactor.holding_power = False
    reactor.neutrons.multiplication *= 1.0 - 0.012  # Fissions now yield 1.2% more, and beta is 0.7%.
    with pytest.raises(FloatingPointError, match="prompt critical"):
        reactor.step(0.05)


@needs_opencl
def test_a_state_taken_while_the_power_runs_free_continues_as_it_was():
    problem = _problem(16)
    reactor = CavityReactor(problem, [OpenCLDevice()])
    stir(reactor)
    reactor.holding_power, reactor.cooling = False, 0.0
    for _ in range(40):
        reactor.step(0.05)
    other = CavityReactor(problem, [OpenCLDevice()])
    other.set_state(reactor.state())
    other.cooling = 0.0
    assert other.neutrons.multiplication == reactor.neutrons.multiplication
    for each in (reactor, other):
        each.step(0.05)
    assert reactor.neutrons.power_w < 0.9 * problem.power_w
    assert other.neutrons.power_w == pytest.approx(reactor.neutrons.power_w, rel=2.0e-3)


@pytest.mark.slow
@needs_opencl
def test_leakage_from_a_cube_converges_with_the_square_of_the_cell_size():
    factors = []
    for cells in (8, 16, 32):
        reactor = _reactor(_problem(cells))
        reactor.find_flux(tolerance=1.0e-7)
        factors.append(reactor.neutrons.multiplication)
    assert (factors[1] - factors[0]) / (factors[2] - factors[1]) == pytest.approx(4.0, abs=0.3)


@needs_opencl
@pytest.mark.parametrize("reactivity", [pytest.param(300.0e-5, marks=pytest.mark.slow), -200.0e-5])
def test_the_power_follows_a_step_of_reactivity_as_the_exact_solution_does(reactivity):
    """Still salt at one density: linear equations, which a matrix exponential solves exactly."""
    problem = _problem(8, flat=True, lid_speed=0.0)
    material, cells = problem.material, problem.box.cells
    reactor = _critical(problem)
    reactor.moving = reactor.feedback = False
    reactor.holding_power = False
    factor = reactor.neutrons.multiplication
    reactor.neutrons.multiplication = 1.0 / (1.0 / factor + reactivity)

    losses, births = _operators(problem)
    families, groups = len(material.beta), material.groups
    yield_ = 1.0 / reactor.neutrons.multiplication
    speeds = np.repeat(1.0 / material.inverse_speed, cells)[:, None]
    rates = np.zeros(((groups + families) * cells,) * 2)
    fluxes = slice(0, groups * cells)
    rates[fluxes, fluxes] = speeds * (yield_ * _spread(material.prompt, cells) @ births - losses)
    for number, (part, rate) in enumerate(zip(material.beta, material.decay)):
        family = slice((groups + number) * cells, (groups + number + 1) * cells)
        rates[fluxes, family] = speeds * yield_ * rate * _spread(material.delayed, cells)
        rates[family, fluxes] = part * births
        rates[family, family] = -rate * np.eye(cells)
    start = np.concatenate(
        [
            (reactor.neutrons.flux.read() * reactor.neutrons.scale[:, None, None, None]).ravel(),
            reactor.flow.scalars.read()[1 : 1 + families].ravel(),
        ]
    )
    # The prompt neutrons answer at once; the first step has to start from their answer.
    for _ in range(2):
        reactor.find_flux(dt=0.01)
    heat = np.repeat(material.fission, cells)
    onward, state = scipy.linalg.expm(rates * 0.5), start
    for _ in range(4):
        state = onward @ state
        for _ in range(50):
            reactor.step(0.01)
        exact = float(heat @ state[fluxes]) / float(heat @ start[fluxes])
        assert reactor.neutrons.power_w / problem.power_w == pytest.approx(exact, rel=1.0e-3)
    assert abs(exact - 1.0) > 0.2


@needs_opencl
def test_prompt_neutrons_take_their_time():
    """Steps of 10 microseconds, in which the power is still on its way to where the precursors hold it."""
    problem, dt = _problem(8, flat=True, lid_speed=0.0), 1.0e-5
    material, cells = problem.material, problem.box.cells
    reactor = _critical(problem)
    reactor.holding_power = False
    reactor.neutrons.multiplication = 1.0 / (1.0 / reactor.neutrons.multiplication - 200.0e-5)
    losses, births = _operators(problem)
    inertia, yield_ = np.repeat(material.inverse_speed, cells) / dt, 1.0 / reactor.neutrons.multiplication
    decays = np.tensordot(material.decay, reactor.flow.scalars.read()[1:9], axes=1).ravel()
    step = np.diag(inertia) + losses - yield_ * _spread(material.prompt, cells) @ births
    flux = (reactor.neutrons.flux.read() * reactor.neutrons.scale[:, None, None, None]).ravel().astype(float)
    heat, start = np.repeat(material.fission, cells), flux
    for _ in range(3):
        flux = np.linalg.solve(step, inertia * flux + yield_ * _spread(material.delayed, cells) @ decays)
        reactor.find_flux(dt=dt, tolerance=1.0e-7)
    expected = float(heat @ flux) / float(heat @ start)
    assert reactor.neutrons.power_w / problem.power_w == pytest.approx(expected, rel=1.0e-5)
    assert 0.8 < expected < 0.99


# -- flow and what it carries --------------------------------------------------------


@needs_opencl
@pytest.mark.parametrize("flat", [True, False])
def test_the_flow_stays_free_of_divergence_and_within_the_lid(flat):
    problem = _syrup(_problem(16, flat=flat))
    reactor = _reactor(problem)
    flow = reactor.flow
    flow.lid_speed = 0.5
    flow.start()
    for _ in range(60):
        flow.move(0.05, 0.05)
    u, v, w = (field.read()[0] for field in flow.velocity)
    box = problem.box
    leaving = np.diff(u, axis=2, prepend=0.0) / box.dx + np.diff(w, axis=0, prepend=0.0) / box.dz
    if not flat:
        leaving += np.diff(v, axis=1, prepend=0.0) / box.dy
    assert np.abs(leaving).max() < 2.0e-3 * 0.5 / box.dx
    assert u[:, :, -1].any() == w[-1].any() == False  # noqa: E712 - nothing passes a wall
    assert 0.1 < np.abs(u).max() < 0.5


@needs_opencl
def test_carried_quantities_are_conserved_and_make_no_new_extremes():
    problem = _problem(16, decay_heat=((0.02, 1.0e-30),) * 3)
    still = dataclasses.replace(problem.material, decay=np.full(8, 1.0e-30))
    reactor = _reactor(_syrup(dataclasses.replace(problem, material=still)))
    flow = reactor.flow
    flow.lid_speed = 0.5
    scalars = np.zeros(flow.scalars.read().shape)
    scalars[:, 4:10, 3:9, 5:12] = 1.0
    flow.scalars.write(scalars)
    flow.start()
    for _ in range(100):
        flow.move(0.05, 0.05)
        flow.carry(0.05, growth=1.0, cooling=0.0)
    after = flow.scalars.read()
    np.testing.assert_allclose(after.sum(axis=(1, 2, 3)), scalars.sum(axis=(1, 2, 3)), rtol=2.0e-6)
    assert after.min() > -1.0e-6 and after.max() < 1.0 + 1.0e-6
    # It did move: a third of what was inside the block has left it.
    assert after[1, 4:10, 3:9, 5:12].sum() < 0.67 * scalars[1].sum()
    # Nothing but heat is told apart by the flow: all the others went the same way.
    np.testing.assert_allclose(after[2:], np.broadcast_to(after[1], after[2:].shape), atol=1.0e-6)


# -- the reactor as a whole ------------------------------------------------------------


@needs_opencl
@pytest.mark.parametrize("slabs", [2, pytest.param(3, marks=pytest.mark.slow)])
def test_several_slabs_give_the_result_of_one(slabs):
    problem = _problem(24 if slabs == 3 else 16)
    one, several = (CavityReactor(problem, [OpenCLDevice() for _ in range(count)]) for count in (1, slabs))
    for reactor in (one, several):
        stir(reactor)
        for _ in range(12):
            reactor.step(0.02)
        reactor.holding_power = False
        reactor.cooling *= 0.5
        for _ in range(12):
            reactor.step(0.02)
    expected, got = one.state(), several.state()
    assert got.multiplication == pytest.approx(expected.multiplication, rel=1.0e-6)
    assert several.neutrons.power_w == pytest.approx(one.neutrons.power_w, rel=2.0e-5)
    np.testing.assert_allclose(got.scalars, expected.scalars, rtol=2.0e-3)
    np.testing.assert_allclose(got.flux, expected.flux, rtol=1.0e-3)
    for name in "uvw":
        np.testing.assert_allclose(getattr(got, name), getattr(expected, name), atol=2.0e-3)


@pytest.mark.slow
@needs_opencl
def test_every_level_of_an_uneven_split_keeps_all_planes(monkeypatch):
    """Slabs of 12, 8 and 12 planes: on the second level the middle one has 4, on the third 2, then 1."""
    monkeypatch.setattr(multigrid, "WHOLE_CELLS", 0)
    problem = _problem(32)
    one, several = (CavityReactor(problem, [OpenCLDevice() for _ in range(count)]) for count in (1, 3))
    assert [slab.nz for slab in several.slabs] == [12, 8, 12]
    levels = several.neutrons.solver.levels
    assert [level.whole for level in levels] == [False, False, True, True]
    for reactor in (one, several):
        stir(reactor)
        reactor.step(0.02)
    assert several.neutrons.multiplication == pytest.approx(one.neutrons.multiplication, rel=1.0e-7)


@needs_opencl
def test_a_run_accounts_for_its_heat_and_answers_its_events():
    case = load_cavity_case(SCENARIO).on_mesh(16)
    lost = Event(1.0, "cooling_fraction", 0.0, ramp_s=1.0)
    case = dataclasses.replace(
        case, spin_up=(SpinUp(8, 20.0), SpinUp(16, 10.0)), events=(lost,), duration_s=12.0, frame_interval_s=4.0
    )
    kept = []
    history = CavityRun(
        case, [OpenCLDevice()], keep=lambda history, last: kept.append((len(history.frames), last))
    ).execute()
    times, power = history.column("time_s"), history.column("fission_power_w")
    np.testing.assert_allclose(times, np.arange(len(times)) * case.record_interval_s, atol=1.0e-6)
    assert history.frame_times == pytest.approx([0.0, 4.0, 8.0, 12.0]) and kept == [(4, True)]
    assert abs(closure(history, case.problem)) < 2.0e-3
    # The reactor has been running for long enough to have all of its decay heat.
    late = sum(part for part, _ in case.problem.decay_heat)
    assert history.column("decay_heat_w")[0] == pytest.approx(late * case.problem.power_w, rel=1.0e-3)
    # Without a heat sink the salt heats up and shuts the reactor down.
    assert power[-1] < 0.35 * power[0]
    assert history.column("mean_temperature_k")[-1] > history.column("mean_temperature_k")[0] + 60.0
    assert history.column("heat_removed_w")[-1] == 0.0
    assert history.column("courant_number").max() < 1.2 * case.courant


# -- slabs, states and cases ------------------------------------------------------------


@needs_opencl
def test_ghost_planes_hold_the_neighbours_cells():
    box = Box(6, 4, 16, 1.0, 1.0, 1.0)
    slabs = cut(box, [OpenCLDevice() for _ in range(2)])
    fields = [Field(box, slabs, pad=2, parts=parts) for parts in (1, 3)]
    values = [np.random.default_rng(parts).random((parts, 16, 4, 6), dtype=np.float32) for parts in (1, 3)]
    for field, value in zip(fields, values):
        field.write(value)
    for _ in range(3):  # Often enough to use both staging arrays.
        exchange([(fields[0], 1), (fields[1], 2)])
    for field, value, depth in zip(fields, values, (1, 2)):
        np.testing.assert_array_equal(field.read(), value)
        low, high = (
            slab.device.read(buffer, (field.parts, slab.nz + 4, 4, 6), np.float32)
            for slab, buffer in zip(slabs, field.buffers)
        )
        cutting = slabs[0].nz
        np.testing.assert_array_equal(low[:, 2 + cutting : 2 + cutting + depth], value[:, cutting : cutting + depth])
        np.testing.assert_array_equal(high[:, 2 - depth : 2], value[:, cutting - depth : cutting])
    np.testing.assert_array_equal(fields[1].slice_y(2), values[1][2, :, 2, :])


def _brief(case: CavityCase) -> CavityCase:
    """With one short spin-up, as the salt need not be well stirred to test what becomes of files."""
    return dataclasses.replace(case, spin_up=(SpinUp(case.problem.box.nx, 6.0),))


@needs_opencl
def test_a_file_that_is_in_use_costs_only_that_file(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    shutil.copytree(SCENARIO.parent, tmp_path / "configs/cavity")
    monkeypatch.setattr(results, "on_other_mesh", lambda case, cells: _brief(case.on_mesh(cells)))
    write = results.atomic_write_text

    def refusing(path: Path, contents: str) -> None:
        if path.name == "cavity_history.csv":
            raise PermissionError("in use")
        write(path, contents)

    monkeypatch.setattr(results, "atomic_write_text", refusing)
    messages: list[str] = []
    bundle, summary = run_cavity_case(tmp_path, SCENARIO.stem, cells=8, duration_s=1.0, report=messages.append)
    written = {path.name for path in bundle.root.iterdir()}
    assert {"cavity_history_final.csv", "cavity_frames.npz", "cavity_summary.json", "cavity_run.json"} <= written
    assert any("in use" in message for message in messages)
    assert 0.1 < summary["largest_courant_number"] < 0.75
    rows = list(csv.DictReader((bundle.root / "cavity_history_final.csv").read_text(encoding="utf-8").splitlines()))
    for quantity, sign in (("highest_temperature_k", 1.0), ("lowest_fission_power_w", -1.0)):
        column = quantity.removeprefix("lowest_")
        row = max(rows, key=lambda row: sign * float(row[column]))
        assert summary[quantity]["value"] == pytest.approx(float(row[column]), rel=1.0e-6)
        assert summary[quantity]["time_s"] == pytest.approx(float(row["time_s"]), abs=1.0e-6)
    frames = np.load(bundle.root / "cavity_frames.npz")
    for axis in ("x_m", "z_m"):
        np.testing.assert_allclose(frames[axis], (np.arange(8) + 0.5) * 0.25, rtol=1.0e-6)


@needs_opencl
def test_a_box_without_a_moving_lid_finds_its_own_steps():
    reactor = CavityReactor(_problem(16, lid_speed=0.0), [OpenCLDevice()])
    stir(reactor)
    pace = Pace(reactor, 0.6)
    for _ in range(60):
        pace.advance(1.0e9)
        assert pace.record.courant_rate * pace.dt < 1.0
    assert pace.record.highest_speed > 0.05


@needs_opencl
def test_a_failure_leaves_behind_what_the_run_had(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "on_other_mesh", lambda case, cells: _brief(case.on_mesh(cells)))
    (tmp_path / "configs").mkdir()
    shutil.copytree(SCENARIO.parent, tmp_path / "configs/cavity")
    step = CavityReactor.step

    def failing(reactor: CavityReactor, dt: float) -> None:
        if not reactor.holding_power and reactor.time_s > 7.45:
            raise FloatingPointError("The flow is no longer finite.")
        step(reactor, dt)

    monkeypatch.setattr(CavityReactor, "step", failing)
    with pytest.raises(FloatingPointError):
        run_cavity_case(tmp_path, SCENARIO.stem, run_id="failed", cells=8, duration_s=5.0)
    bundle = tmp_path / "results" / SCENARIO.stem / "failed"
    # The spin-up takes 6 s and the events got 1.5 s far.
    assert len((bundle / "cavity_history.csv").read_text(encoding="utf-8").splitlines()) == 1 + 16
    np.testing.assert_allclose(np.load(bundle / "cavity_frames.npz")["time_s"], [0.0, 1.0])
    assert not (bundle / "cavity_summary.json").exists()


@needs_opencl
def test_a_mesh_that_cannot_fit_is_refused_before_the_spin_up(tmp_path):
    (tmp_path / "configs").mkdir()
    shutil.copytree(SCENARIO.parent, tmp_path / "configs/cavity")
    with pytest.raises(BackendUnavailable, match="GiB on each of 1 devices"):
        run_cavity_case(tmp_path, SCENARIO.stem, cells=2048, devices=1)
    assert not (tmp_path / "results").exists()


@needs_opencl
def test_a_box_that_cannot_be_shared_is_refused():
    with pytest.raises(BackendUnavailable, match="cannot be shared"):
        cut(Box(8, 8, 8, 1.0, 1.0, 1.0), [OpenCLDevice() for _ in range(2)])


def test_a_field_moves_to_another_mesh_without_distortion():
    def linear(count: int, face_axis: int | None) -> np.ndarray:
        places = [(np.arange(count) + (1.0 if axis == face_axis else 0.5)) / count for axis in range(3)]
        z, y, x = np.meshgrid(*places, indexing="ij")
        # A velocity through the low wall is zero there, though no value is stored on it.
        return 2.0 * (z, y, x)[face_axis] if face_axis is not None else 1.0 + 2.0 * x + 3.0 * y - z

    inside = (slice(1, -1),) * 3  # Beyond the outermost centres there is nothing to interpolate to.
    for face_axis in (None, 0, 1, 2):
        fine = resample(linear(8, face_axis), (16, 16, 16), face_axis)
        np.testing.assert_allclose(fine[inside], linear(16, face_axis)[inside], rtol=1.0e-12)
    np.testing.assert_allclose(resample(linear(8, 0), (16, 16, 16), 0), linear(16, 0), rtol=1.0e-12)


@pytest.mark.parametrize(("cells", "good"), [(60, True), (240, True), (136, False), (250, False), (33, False)])
def test_meshes_that_cannot_be_halved_far_enough_are_refused(cells, good):
    box = _problem(cells).box
    if good:
        check_halving(box, 1)
    else:
        with pytest.raises(ValueError, match="can only be halved"):
            check_halving(box, 1)


def test_events_move_the_controls():
    case = dataclasses.replace(
        load_cavity_case(SCENARIO),
        events=(
            Event(1.0, "lid_speed_m_s", 0.0, time_constant_s=2.0),
            Event(2.0, "cooling_fraction", 0.2, ramp_s=4.0),
            Event(10.0, "cooling_fraction", 1.5),
        ),
    )
    assert case.control("lid_speed_m_s", 0.5) == case.problem.lid_speed
    assert case.control("lid_speed_m_s", 3.0) == pytest.approx(case.problem.lid_speed * np.exp(-1.0))
    assert [case.control("cooling_fraction", time) for time in (1.0, 4.0, 9.0, 10.5)] == pytest.approx(
        [1.0, 0.6, 0.2, 1.5]
    )


def test_an_event_starts_from_where_the_one_before_had_come():
    """A second event during a decay takes over from the value reached, which then stays fixed."""
    case = dataclasses.replace(
        load_cavity_case(SCENARIO),
        events=(
            Event(0.0, "cooling_fraction", 0.0, time_constant_s=10.0),
            Event(10.0, "cooling_fraction", 1.0, ramp_s=10.0),
        ),
    )
    reached = np.exp(-1.0)
    assert case.control("cooling_fraction", 10.0) == pytest.approx(reached)
    assert case.control("cooling_fraction", 15.0) == pytest.approx((reached + 1.0) / 2.0)
    assert case.control("cooling_fraction", 25.0) == 1.0


def test_events_count_by_their_time_and_not_by_their_place(tmp_path):
    text = SCENARIO.read_text(encoding="utf-8")
    head, events = text.split("events:\n")
    entries = [line for line in events.splitlines() if line.strip().startswith("- ")]
    path = tmp_path / SCENARIO.name
    path.write_text(head + "events:\n" + "\n".join(reversed(entries)) + "\n", encoding="utf-8")
    shutil.copy(SCENARIO.parent / "msfr_groups.yaml", tmp_path)
    case, turned = load_cavity_case(SCENARIO), load_cavity_case(path)
    for time in (0.0, 7.0, 50.0, 91.0, 150.0):
        for control in ("lid_speed_m_s", "cooling_fraction"):
            assert turned.control(control, time) == case.control(control, time)
    assert case.control("cooling_fraction", 150.0) == 1.5


def test_a_coarse_mesh_stirs_the_salt_for_as_long_as_the_case_does():
    case = load_cavity_case(SCENARIO)
    assert on_other_mesh(case, 48).spin_up == (SpinUp(48, 100.0),)
    assert on_other_mesh(case, 320).spin_up == (SpinUp(64, 100.0), SpinUp(128, 20.0), SpinUp(320, 6.0))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("courant: 0.6", "courant: 3.0", "courant"),
        ("record_interval_s: 0.1", "record_interval_s: 0.0", "must be positive"),
        ("{cells: 256, duration_s: 6.0}", "{cells: 192, duration_s: 6.0}", "cells of the box"),
        ("name: loss", "name: gain", "differs"),
        ("turbulence_model: vreman", "turbulence_model: rans", "neither none nor vreman"),
        ("ramp_s: 5.0", "ramps: 5.0", "An event has"),
        ("  density_kg_m3: 2000.0\n", "", "density_kg_m3"),
        ("size_m: [2.0, 2.0, 2.0]", "size_m: [2.0, 2.0]", "three values"),
    ],
)
def test_a_case_with_a_mistake_is_refused(tmp_path, old, new, message):
    text = SCENARIO.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / SCENARIO.name
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    (tmp_path / "msfr_groups.yaml").write_text((SCENARIO.parent / "msfr_groups.yaml").read_text(encoding="utf-8"))
    with pytest.raises(ConfigError, match=message):
        load_cavity_case(path)


def test_an_unknown_case_names_the_known_ones():
    with pytest.raises(ConfigError, match="loss_of_flow_and_heat_sink"):
        load_cavity_case(SCENARIO.with_name("nothing.yaml"))
