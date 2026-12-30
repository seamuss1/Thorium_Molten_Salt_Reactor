"""The cavity solver on the CNRS benchmark for molten salt fast reactors, against published results.

M. Tiberga et al., Annals of Nuclear Energy 142 (2020) 107428, https://doi.org/10.1016/j.anucene.2020.107428:
a square of 2 m a side, stirred by its lid. Reactivities are compared as changes from the step before,
which is how the benchmark reports them: the absolute value of its first step depends on the transport
approximation and spreads over more than 200 pcm between the published codes. The meshes here are
coarse, 32 cells a side, so that all of it takes minutes.
"""

from __future__ import annotations

import dataclasses
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from conftest import usable_opencl

from thorium_reactor.cavity.problem import CavityProblem
from thorium_reactor.cavity.scenario import load_cavity_case
from thorium_reactor.cavity.simulation import CavityReactor
from thorium_reactor.cavity.slabs import Box
from thorium_reactor.cavity.state import State
from thorium_reactor.opencl_device import OpenCLDevice

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not usable_opencl(), reason="needs an OpenCL device with float64")]
SCENARIO = Path(__file__).resolve().parents[1] / "configs/cavity/loss_of_flow_and_heat_sink.yaml"
CELLS = 32
SIZE = 2.0 / CELLS
#: The viscous limit of the step at the benchmark's viscosity.
STEP_S = 0.2 * SIZE**2 / 2.5e-2
#: The nine points of the published profiles, without the walls.
POINTS = np.arange(0.25, 2.0, 0.25)


def _problem(lid_speed: float) -> CavityProblem:
    problem = load_cavity_case(SCENARIO).problem
    salt = dataclasses.replace(problem.salt, viscosity=2.5e-2, prandtl=3.075e5, schmidt=2.0e8)
    return dataclasses.replace(
        problem,
        box=Box(CELLS, 1, CELLS, SIZE, 1.0, SIZE),
        salt=salt,
        power_w=1.0e9,
        lid_speed=lid_speed,
        eddy_constant=0.0,
        decay_heat=(),
    )


def _start(lid_speed: float) -> CavityReactor:
    reactor = CavityReactor(_problem(lid_speed), [OpenCLDevice()])
    reactor.flow.lid_speed = lid_speed
    reactor.flow.start()
    reactor.neutron_interval = 4
    return reactor


def _put_precursors_where_they_are_born(reactor: CavityReactor) -> None:
    material, scalars = reactor.problem.material, reactor.flow.scalars.read()
    births = reactor.flow.sources.read()[0]
    for number, (part, rate) in enumerate(zip(material.beta, material.decay), start=1):
        scalars[number] = part * births / rate
    reactor.flow.scalars.write(scalars)
    reactor.flow.start()


@cache
def _at_rest() -> float:
    """Step 0.2: the reactivity of salt at rest and at 900 K."""
    reactor = _start(0.0)
    for _ in range(4):
        reactor.find_flux(tolerance=1.0e-7)
        _put_precursors_where_they_are_born(reactor)
    return reactor.neutrons.reactivity_pcm


@cache
def _stirred_only() -> State:
    """Step 0.1: the flow that the lid drives without any heat."""
    reactor = _start(0.5)
    for _ in range(round(25.0 / STEP_S)):
        reactor.flow.move(STEP_S, STEP_S)
    return reactor.state()


def _with_that_flow(*, feedback: bool) -> CavityReactor:
    """Steps 1.1 and 1.2: the flow of step 0.1 carries precursors and heat, but feels nothing."""
    reactor = _start(0.5)
    reactor.feedback = feedback
    flow, state = reactor.flow, _stirred_only()
    for field, values in zip(flow.velocity, (state.u, state.v, state.w)):
        field.write(values)
    reactor.find_flux()
    _put_precursors_where_they_are_born(reactor)
    reactor.moving = False
    for _ in range(round(150.0 / 0.04)):
        reactor.step(0.04)
    return reactor


@cache
def _coupled(lid_speed: float) -> State:
    """Steps 1.3 and 1.4: everything at once, at 1 GW."""
    reactor = _start(lid_speed)
    reactor.find_flux()
    _put_precursors_where_they_are_born(reactor)
    for _ in range(round(100.0 / STEP_S)):
        reactor.step(STEP_S)
    return reactor.state()


def _pcm(multiplication: float) -> float:
    return (1.0 - 1.0 / multiplication) * 1.0e5


def _difference(got: np.ndarray, published: list[float]) -> float:
    """How the benchmark measures discrepancies: root of the squares over the root of the reference's."""
    return float(np.linalg.norm(got - np.array(published)) / np.linalg.norm(published))


def _along_x(values: np.ndarray, *, faces: bool = False) -> np.ndarray:
    """A field at the published points of the horizontal line through the middle."""
    row = 0.5 * (values[0, CELLS // 2 - 1, 0] + values[0, CELLS // 2, 0])
    places = np.arange(CELLS + 1) * SIZE if faces else (np.arange(CELLS) + 0.5) * SIZE
    return np.interp(POINTS, places, np.concatenate([[0.0], row]) if faces else row)


def test_the_lid_drives_the_published_flow():
    state = _stirred_only()
    # Step 0.1, code of CNRS.
    along = [-1.924e-2, -5.372e-2, -8.369e-2, -1.025e-1, -1.043e-1, -7.972e-2, -3.080e-2]
    down = [-3.517e-2, -6.242e-2, -8.720e-2, -1.025e-1, -8.766e-2, -1.147e-2, 1.717e-1]
    assert _difference(_along_x(state.u, faces=True), along) < 0.012
    column = state.u[0, :, 0, CELLS // 2 - 1]
    assert _difference(np.interp(POINTS, (np.arange(CELLS) + 0.5) * SIZE, column), down) < 0.012


def test_drifting_precursors_cost_the_published_reactivity():
    # Step 1.1: from -62.0 to -63.0 pcm for the codes that solve diffusion or SP1.
    reactor = _with_that_flow(feedback=False)
    assert reactor.neutrons.reactivity_pcm - _at_rest() == pytest.approx(-62.5, abs=1.0)


def test_heating_costs_the_published_reactivity():
    # Step 1.2: from -1145.2 to -1161.0 pcm after step 1.1, and -1122.0 with transport in S6.
    reactor = _with_that_flow(feedback=True)
    assert reactor.neutrons.reactivity_pcm - _at_rest() == pytest.approx(-1145.0 - 62.5, abs=8.0)


@pytest.mark.parametrize(("lid_speed", "published"), [(0.0, -1215.1), (0.5, -1199.8)])
def test_the_coupled_steady_states_have_the_published_reactivity(lid_speed, published):
    # Steps 1.3 and 1.4, code of PSI, which solves the same equations. The others lie within 15 pcm but S6.
    state = _coupled(lid_speed)
    assert _pcm(state.multiplication) - _at_rest() == pytest.approx(published, abs=13.0)
    # What is produced is removed.
    assert state.scalars[0].mean() * 4.0 * 1.0e6 == pytest.approx(1.0e9, rel=1.0e-4)


def test_buoyancy_alone_drives_a_symmetric_flow():
    state = _coupled(0.0)
    # Step 1.3, vertical velocity on the horizontal middle line, code of CNRS.
    published = [-0.1777, 1.721e-2, 0.1376, 0.1649, 0.1376, 1.721e-2, -0.1777]
    middle = state.w[0, CELLS // 2 - 1, 0]
    got = np.interp(POINTS, (np.arange(CELLS) + 0.5) * SIZE, middle)
    assert _difference(got, published) < 0.025
    np.testing.assert_allclose(middle, middle[::-1], atol=2.0e-3)


@pytest.mark.parametrize(("frequency", "gain", "phase"), [(0.1, 0.51, -58.5), (0.8, 0.065, -89.0)])
def test_the_power_answers_an_oscillating_heat_sink_as_published(frequency, gain, phase):
    # Step 2.1, read off figure 11 of the paper.
    reactor = CavityReactor(_problem(0.5), [OpenCLDevice()])
    reactor.set_state(_coupled(0.5))
    begun, reactor.holding_power = reactor.time_s, False
    pulse, periods = 2.0 * np.pi * frequency, max(3, round(12.0 * frequency))
    steps = round(periods / frequency / STEP_S)
    power, times = np.empty(steps), np.empty(steps)
    for step in range(steps):
        middle = reactor.time_s - begun + 0.5 * STEP_S
        reactor.cooling = 1.0e6 * (1.0 + 0.1 * np.sin(pulse * middle))
        reactor.step(STEP_S)
        power[step], times[step] = reactor.neutrons.power_w, reactor.time_s - begun
    last = times > times[-1] - 1.0 / frequency
    waves = np.stack([np.sin(pulse * times), np.cos(pulse * times), np.ones(steps), times - times.mean()], axis=1)
    sine, cosine, mean, _ = np.linalg.lstsq(waves[last], power[last], rcond=None)[0]
    assert np.hypot(sine, cosine) / mean / 0.1 == pytest.approx(gain, rel=0.03)
    assert np.degrees(np.arctan2(cosine, sine)) == pytest.approx(phase, abs=3.0)
