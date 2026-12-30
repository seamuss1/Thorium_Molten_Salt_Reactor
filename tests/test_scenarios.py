"""Transient scenarios: controls that move over time, daily schedules, and the shipped library."""

from __future__ import annotations

import copy
import json
import math
import random
from functools import cache, partial
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import yaml
from conftest import build_minimal_summary

import thorium_reactor.transient as transient_module
from thorium_reactor.chemistry import build_chemistry_assumptions
from thorium_reactor.config import ConfigError, load_case_config
from thorium_reactor.ensemble_kernel import nominal_controls
from thorium_reactor.history import history_grid
from thorium_reactor.neutronics.workflows import run_case
from thorium_reactor.paths import create_result_bundle
from thorium_reactor.sensitivity import scale_events
from thorium_reactor.time_grid import (
    EVENT_ALIASES,
    NOMINAL_CONTROLS,
    apply_events,
    control_changes,
    expand_events,
    repeat_schedule,
    transient_intervals,
)
from thorium_reactor.transient import (
    _build_transient_baseline,
    _integrate_transient,
    _resolve_model_parameters,
    _resolve_scenario,
    build_depletion_assumptions,
)
from thorium_reactor.transient_sweep import build_transient_sweep_payload

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES = REPO_ROOT / "configs" / "cases"
#: Scenarios each case had before the library, in order. The first is the default.
ORIGINAL = {
    "tmsr_lf1_core": ["mild_reactivity_insertion"],
    "immersed_pool_reference": ["load_follow_step", "partial_heat_sink_loss"],
    "flagship_grid_msr": ["flagship_grid_stress", "flagship_load_follow_recovery"],
}
COMMON = ["unprotected_loss_of_flow", "unprotected_loss_of_heat_sink", "overcooling", "station_blackout"]
COMMON += ["loss_of_xenon_removal"]


class Documented(NamedTuple):
    """What docs/transient-scenarios.md reports of a run without uncertainties."""

    peak_fuel_c: float
    #: The lowest or highest on the way, whichever the document names.
    power: float | None
    final_power: float
    lowest_fuel_c: float | None = None


DOCUMENTED = {
    ("tmsr_lf1_core", "unprotected_loss_of_flow"): Documented(892.8, 0.23, 0.46),
    ("tmsr_lf1_core", "unprotected_loss_of_heat_sink"): Documented(853.9, 0.19, 0.31),
    ("tmsr_lf1_core", "control_rod_withdrawal"): Documented(752.0, 1.53, 1.49),
    ("tmsr_lf1_core", "overcooling"): Documented(700.0, 1.03, 1.02, 697.2),
    ("tmsr_lf1_core", "station_blackout"): Documented(893.0, 0.06, 0.12),
    ("tmsr_lf1_core", "loss_of_xenon_removal"): Documented(700.0, None, 0.47, 648.4),
    ("immersed_pool_reference", "unprotected_loss_of_flow"): Documented(812.6, 0.46, 0.46),
    ("immersed_pool_reference", "unprotected_loss_of_heat_sink"): Documented(839.3, 0.17, 0.31),
    ("immersed_pool_reference", "fuel_addition"): Documented(702.4, 1.13, 1.12),
    ("immersed_pool_reference", "overcooling"): Documented(690.0, 1.07, 1.06, 683.4),
    ("immersed_pool_reference", "station_blackout"): Documented(904.4, 0.05, 0.12),
    ("immersed_pool_reference", "loss_of_xenon_removal"): Documented(690.0, None, 0.48, 640.8),
    ("flagship_grid_msr", "unprotected_loss_of_flow"): Documented(790.0, 0.18, 0.19),
    ("flagship_grid_msr", "unprotected_loss_of_heat_sink"): Documented(816.8, 0.19, 0.27),
    ("flagship_grid_msr", "reactivity_ramp"): Documented(706.5, 1.07, 1.06),
    ("flagship_grid_msr", "overcooling"): Documented(700.0, 1.16, 1.14, 687.0),
    ("flagship_grid_msr", "station_blackout"): Documented(838.1, 0.08, 0.10),
    ("flagship_grid_msr", "loss_of_xenon_removal"): Documented(700.0, None, 0.42, 642.8),
    ("flagship_grid_msr", "xenon_removal_outage_and_recovery"): Documented(700.0, 0.48, 1.00),
    ("flagship_grid_msr", "three_day_load_following"): Documented(700.6, 0.50, 1.00),
}
HOUR_S = 3600.0
XENON_S = 47_782.0
#: ``(control, time, level)`` worked out by hand from the size, shape and speed
#: that the document gives for each scenario. The last time is the end of the run.
LEVELS = {
    ("tmsr_lf1_core", "unprotected_loss_of_flow"): [("flow_fraction", 15, 0.6), ("flow_fraction", 1800, 0.2)],
    ("tmsr_lf1_core", "unprotected_loss_of_heat_sink"): [
        ("heat_sink_fraction", 10.5, 0.5),
        ("heat_sink_fraction", 1800, 0.0),
    ],
    ("tmsr_lf1_core", "control_rod_withdrawal"): [("reactivity_pcm", 9, 0.0), ("reactivity_pcm", 900, 479.0)],
    ("tmsr_lf1_core", "overcooling"): [("sink_temp_offset_c", 15, -10.0), ("sink_temp_offset_c", 1000, -20.0)],
    ("tmsr_lf1_core", "station_blackout"): [
        ("flow_fraction", 15, 0.6),
        ("heat_sink_fraction", 10.5, 0.5),
        ("flow_fraction", 3600, 0.2),
        ("heat_sink_fraction", 3600, 0.0),
    ],
    ("immersed_pool_reference", "unprotected_loss_of_flow"): [
        ("flow_fraction", 15, 0.6),
        ("flow_fraction", 1800, 0.2 + 0.8 / 359),
    ],
    ("immersed_pool_reference", "unprotected_loss_of_heat_sink"): [
        ("heat_sink_fraction", 11, math.exp(-1)),
        ("heat_sink_fraction", 1800, 0.0),
    ],
    ("immersed_pool_reference", "fuel_addition"): [
        ("reactivity_pcm", 40, 120 * (1 - math.exp(-1))),
        ("reactivity_pcm", 900, 120.0),
    ],
    ("immersed_pool_reference", "overcooling"): [
        ("sink_temp_offset_c", 25, -25.0),
        ("sink_temp_offset_c", 1000, -50.0),
    ],
    ("immersed_pool_reference", "station_blackout"): [
        ("flow_fraction", 15, 0.6),
        ("heat_sink_fraction", 11, math.exp(-1)),
        ("flow_fraction", 3600, 0.2),
        ("heat_sink_fraction", 3600, 0.0),
    ],
    ("flagship_grid_msr", "unprotected_loss_of_flow"): [
        ("flow_fraction", 30, 0.1 + 0.9 * math.exp(-1)),
        ("flow_fraction", 1800, 0.1),
    ],
    ("flagship_grid_msr", "unprotected_loss_of_heat_sink"): [
        ("heat_sink_fraction", 15, 0.55),
        ("heat_sink_fraction", 1800, 0.1),
    ],
    ("flagship_grid_msr", "reactivity_ramp"): [("reactivity_pcm", 25, 25.0), ("reactivity_pcm", 900, 50.0)],
    ("flagship_grid_msr", "overcooling"): [
        ("sink_temp_offset_c", 11, -100 * (1 - math.exp(-1))),
        ("sink_temp_offset_c", 1000, -100.0),
    ],
    ("flagship_grid_msr", "station_blackout"): [
        ("flow_fraction", 30, 0.1 + 0.9 * math.exp(-1)),
        ("heat_sink_fraction", 15, 0.55),
        ("flow_fraction", 3600, 0.1),
        ("heat_sink_fraction", 3600, 0.1),
    ],
    ("flagship_grid_msr", "xenon_removal_outage_and_recovery"): [
        ("reactivity_pcm", HOUR_S + XENON_S, -540 * (1 - math.exp(-1))),
        ("reactivity_pcm", 26 * HOUR_S, -540 * (1 - math.exp(-24 * HOUR_S / XENON_S)) * math.exp(-1)),
        ("reactivity_pcm", 48 * HOUR_S, 0.0),
    ],
    ("flagship_grid_msr", "three_day_load_following"): [
        ("heat_sink_fraction", 14.5 * HOUR_S, 0.75),
        ("reactivity_pcm", 14.5 * HOUR_S, -116.0),
        ("heat_sink_fraction", 68 * HOUR_S, 0.5),
        ("reactivity_pcm", 68 * HOUR_S, -232.0),
        ("heat_sink_fraction", 72 * HOUR_S, 1.0),
        ("reactivity_pcm", 72 * HOUR_S, 0.0),
    ],
    **{
        (name, "loss_of_xenon_removal"): [
            ("reactivity_pcm", HOUR_S + XENON_S, -540 * (1 - math.exp(-1))),
            ("reactivity_pcm", 40 * HOUR_S, -540 * (1 - math.exp(-39 * HOUR_S / XENON_S))),
        ]
        for name in ORIGINAL
    },
}
SHAPES = {
    "ramp_s": lambda elapsed, scale: max(1.0 - elapsed / scale, 0.0),
    "exponential_time_constant_s": lambda elapsed, scale: math.exp(-elapsed / scale),
    "coastdown_time_constant_s": lambda elapsed, scale: 1.0 / (1.0 + elapsed / scale),
}


def _case(name: str = "immersed_pool_reference"):
    return load_case_config(CASES / name / "case.yaml")


def _integrate(config, scenario: dict, summary: dict | None = None) -> tuple[list[dict], dict]:
    return _integrate_transient(
        baseline=_build_transient_baseline(config, summary or build_minimal_summary()),
        scenario=scenario,
        model_parameters=_resolve_model_parameters(config.data["transient"]),
        depletion=build_depletion_assumptions(config),
        chemistry=build_chemistry_assumptions(config),
    )


def _levels(events: list[dict], control: str, duration: float, step: float) -> list[tuple[float, float, float]]:
    """``(start, end, value)`` of one control over every step of a run."""
    controls = {**NOMINAL_CONTROLS, "gas_stripping_efficiency": 0.9}
    levels = []
    for start, end, dt in transient_intervals(duration, step, events):
        apply_events(controls, events, start)
        if dt > 0.0:
            levels.append((start, end, controls[control]))
    return levels


# -- plain events -------------------------------------------------------------


def _reference_intervals(duration, step, events):
    """The grid as it was first written: every candidate checked against its neighbors."""
    anchors = sorted({0.0, duration} | {e["time_s"] for e in events if 0 <= e["time_s"] <= duration})
    boundaries = set(anchors)
    for i in range(1, math.ceil(duration / step)):
        time = i * step
        if time < duration and not any(
            abs(time - anchor) <= 4 * max(math.ulp(time), math.ulp(anchor)) for anchor in anchors
        ):
            boundaries.add(time)
    times = sorted(boundaries)
    return [(0.0, 0.0, 0.0), *((start, end, end - start) for start, end in pairwise(times))]


def _reference_apply(controls, events, time):
    for event in events:
        if event["time_s"] <= time:
            for key, value in event.items():
                if EVENT_ALIASES.get(key, key) in controls:
                    controls[EVENT_ALIASES.get(key, key)] = float(value)


@pytest.mark.parametrize("count", [0, 3, 33, 80])
@pytest.mark.parametrize("ordered", [True, False])
def test_long_event_lists_resolve_like_short_ones(count: int, ordered: bool) -> None:
    """Beyond a few events an index replaces the scan. Ties, aliases and disorder must not matter."""
    keys = ["reactivity_step_pcm", "reactivity_pcm", "flow_fraction", "sink_temp_offset_c", "note"]
    rng = random.Random(count)
    for step in (0.1, 0.3, 1.0 / 3.0, 1.0):
        duration = rng.choice([step * 40, rng.uniform(5.0, 20.0)])
        times = [0.0, duration, step * 7, math.nextafter(step * 7, math.inf), rng.uniform(0.0, duration), duration + 1]
        events = [
            {
                "time_s": rng.choice(times),
                **{key: "x" if key == "note" else rng.random() for key in rng.sample(keys, 2)},
            }
            for _ in range(count)
        ]
        if ordered:
            events.sort(key=lambda event: event["time_s"])
        intervals = list(transient_intervals(duration, step, events))
        assert intervals == _reference_intervals(duration, step, events)
        ours, reference = ({"reactivity_pcm": 0.0, "flow_fraction": 1.0, "sink_temp_offset_c": 0.0} for _ in range(2))
        for start, end, _ in intervals:
            for time in (start, end):
                apply_events(ours, events, time)
                _reference_apply(reference, events, time)
                assert ours == reference


def test_interleaved_long_event_lists_do_not_mix() -> None:
    first = [{"time_s": float(i), "flow_fraction": 0.01 * i} for i in range(50)]
    second = [{"time_s": float(i), "flow_fraction": 1.0 - 0.01 * i} for i in range(50)]
    for time in (3.0, 20.0, 49.0):
        for events in (first, second, first):
            controls = {"flow_fraction": 9.0}
            apply_events(controls, events, time)
            assert controls["flow_fraction"] == events[int(time)]["flow_fraction"]


@pytest.mark.parametrize("name", ORIGINAL)
def test_scenarios_without_moves_resolve_to_their_declared_events(name: str) -> None:
    transient = _case(name).data["transient"]
    for scenario in ORIGINAL[name]:
        declared = next(item for item in transient["scenarios"] if item["name"] == scenario)
        assert _resolve_scenario(transient, scenario) == {
            "name": scenario,
            "duration_s": declared["duration_s"],
            "time_step_s": declared["time_step_s"],
            "events": declared["events"],
        }


def test_plain_event_lists_are_not_rebuilt() -> None:
    events = [{"time_s": 1.0, "flow_fraction": 0.5}, {"time_s": 1.0, "flow_fraction": 0.6}]
    assert expand_events(events, 10.0, 1.0) is events


def test_every_nominal_control_has_one_value() -> None:
    assert nominal_controls({"gas_stripping_efficiency": 0.7}) == {**NOMINAL_CONTROLS, "gas_stripping_efficiency": 0.7}


# -- moves --------------------------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("start_s", [2.0, 2.13])
def test_each_step_holds_the_mean_of_the_control(shape: str, start_s: float) -> None:
    scale, duration, step = 3.7, 12.0, 0.5
    events = [{"time_s": start_s, shape: scale, "flow_fraction": 0.2}]
    expanded = expand_events(events, duration, step)

    # The integrators build their grid from the expanded events and get the same one back.
    own_grid = list(transient_intervals(duration, step, expanded))
    assert {start_s, *(event["time_s"] for event in expanded)} <= {end for _, end, _ in own_grid}
    assert own_grid == list(transient_intervals(duration, step, [*events, {"time_s": expanded[-1]["time_s"]}]))
    levels = _levels(expanded, "flow_fraction", duration, step)
    assert len(levels) == len(own_grid) - 1
    for begin, end, held in levels:
        # Composite Simpson, 200 panels: far below the tolerance on these smooth pieces.
        nodes = [begin + (end - begin) * k / 200 for k in range(201)]
        curve = [
            1.0 if t < start_s or end <= start_s else 0.2 + 0.8 * SHAPES[shape](max(t - start_s, 0.0), scale)
            for t in nodes
        ]
        mean = (curve[0] + curve[-1] + 4 * sum(curve[1:-1:2]) + 2 * sum(curve[2:-1:2])) / 600
        assert held == pytest.approx(mean, abs=1.0e-9)


def test_a_finished_move_reaches_its_target_exactly() -> None:
    for shape, scale, end in (("ramp_s", 3.3, 5.3), ("exponential_time_constant_s", 0.4, 10.0)):
        levels = _levels(
            expand_events([{"time_s": 2.0, shape: scale, "flow_fraction": 0.3}], 20.0, 1.0), "flow_fraction", 20.0, 1.0
        )
        assert [value for start, _, value in levels if start >= end] == [0.3] * len([1 for s, *_ in levels if s >= end])
        assert all(value > 0.3 for start, _, value in levels if start < end)
    coastdown = expand_events([{"time_s": 2.0, "coastdown_time_constant_s": 0.4, "flow_fraction": 0.3}], 20.0, 1.0)
    assert _levels(coastdown, "flow_fraction", 20.0, 1.0)[-1][2] > 0.3


@pytest.mark.parametrize("shape", SHAPES)
def test_a_move_converges_at_second_order_and_the_model_at_first(shape: str) -> None:
    config = _case("flagship_grid_msr")
    # The ramp starts and ends on the coarsest grid; a cut step would blur the ratios.
    events = [{"time_s": 2.4, shape: 5.6, "flow_fraction": 0.4, "reactivity_step_pcm": 80.0}]
    fine, times = 0.05, [0.8 * k for k in range(4, 25)]

    def fuel(move_step: float, model_step: float) -> list[float]:
        expanded = expand_events(events, 20.0, move_step)
        history, _ = _integrate(config, {"duration_s": 20.0, "time_step_s": model_step, "events": expanded})
        rows = {round(row["time_s"], 6): row["fuel_temp_c"] for row in history}
        return [rows[round(time, 6)] for time in times]

    def errors(run) -> list[float]:
        exact = fuel(fine, fine)
        return [max(abs(a - b) for a, b in zip(run(step), exact)) for step in (0.8, 0.4, 0.2)]

    # The model on one fine grid, the move resolved at 0.8, 0.4 and 0.2 s. The reference
    # holds means over 0.05 s itself, so an error of order 2 shows as step**2 - 0.05**2.
    for (coarse, half), (step, other) in zip(pairwise(errors(lambda step: fuel(step, fine))), [(0.8, 0.4), (0.4, 0.2)]):
        assert coarse / half == pytest.approx((step**2 - fine**2) / (other**2 - fine**2), rel=0.02)
    # Both resolved at the same step: the explicit Euler update takes over.
    for coarse, half in pairwise(errors(lambda step: fuel(step, step))):
        assert 1.8 < coarse / half < 2.6


def test_a_long_run_records_a_selection_and_loses_no_peak(monkeypatch) -> None:
    config = _case()
    events = [{"time_s": 1000.0, "reactivity_step_pcm": 60.0}, {"time_s": 1003.0, "reactivity_step_pcm": 0.0}]
    scenario = {"duration_s": 4000.0, "time_step_s": 1.0, "events": events}

    selected, metrics = _integrate(config, scenario)
    monkeypatch.setattr(transient_module, "history_grid", partial(history_grid, limit=10**6))
    full, full_metrics = _integrate(config, scenario)

    assert len(full) == metrics["step_count"] == 4001 > len(selected) == metrics["history_points"]
    assert selected[-1] == full[-1]
    by_time = {row["time_s"]: row for row in full}
    assert all(row == by_time[row["time_s"]] for row in selected)
    assert {**metrics, "history_points": 4001} == full_metrics


# -- overlap ------------------------------------------------------------------


def test_a_later_step_ends_a_move() -> None:
    events = [
        {"time_s": 0.0, "ramp_s": 10.0, "flow_fraction": 0.0, "heat_sink_fraction": 0.0},
        {"time_s": 4.5, "flow_fraction": 0.8},
    ]
    expanded = expand_events(events, 12.0, 1.0)
    flow = _levels(expanded, "flow_fraction", 12.0, 1.0)

    assert flow[4] == (4.0, 4.5, pytest.approx(0.575))
    assert all(value == 0.8 for start, _, value in flow if start >= 4.5)
    # The other control of the interrupted event goes on to its own end.
    sink = _levels(expanded, "heat_sink_fraction", 12.0, 1.0)
    assert sink[5] == (4.5, 5.0, pytest.approx(0.525))
    assert sink[-1][2] == 0.0


def test_a_later_move_starts_from_the_level_reached() -> None:
    events = [
        {"time_s": 0.0, "exponential_time_constant_s": 5.0, "reactivity_step_pcm": -100.0},
        # Another spelling of the same control.
        {"time_s": 5.0, "ramp_s": 5.0, "reactivity_pcm": 0.0},
    ]
    levels = _levels(expand_events(events, 12.0, 1.0), "reactivity_pcm", 12.0, 1.0)

    reached = -100.0 * (1.0 - math.exp(-1.0))
    assert [value for _, _, value in levels[5:]] == pytest.approx(
        [reached * f for f in (0.9, 0.7, 0.5, 0.3, 0.1, 0, 0)]
    )


def test_a_move_that_interrupts_a_coastdown_starts_from_its_level() -> None:
    events = [
        {"time_s": 0.0, "coastdown_time_constant_s": 5.0, "flow_fraction": 0.0},
        {"time_s": 5.0, "ramp_s": 5.0, "flow_fraction": 0.0},
    ]
    levels = _levels(expand_events(events, 12.0, 1.0), "flow_fraction", 12.0, 1.0)
    assert [value for _, _, value in levels[5:]] == pytest.approx([0.45, 0.35, 0.25, 0.15, 0.05, 0.0, 0.0])


def test_a_step_at_the_very_end_of_a_ramp_wins() -> None:
    events = [{"time_s": 0.0, "ramp_s": 5.0, "flow_fraction": 0.5}, {"time_s": 5.0, "flow_fraction": 0.9}]
    levels = _levels(expand_events(events, 8.0, 1.0), "flow_fraction", 8.0, 1.0)
    assert [value for _, _, value in levels[5:]] == [0.9] * 3


def test_a_ramp_that_ends_with_the_run_reaches_its_target() -> None:
    expanded = expand_events([{"time_s": 2.0, "ramp_s": 8.0, "reactivity_step_pcm": 100.0}], 10.0, 1.0)
    assert expanded[-1] == {"time_s": 10.0, "reactivity_step_pcm": 100.0}


@pytest.mark.parametrize("severity", [None, 0.4, 3.0])
def test_ramps_as_arrays_are_the_same_events(severity: float | None) -> None:
    """The kernels read the arrays and the Python reference the dictionaries."""
    nominal = nominal_controls({"gas_stripping_efficiency": 0.6})
    events = [
        {"time_s": 0.0, "gas_stripping_efficiency": 0.9, "note": "start"},
        {"time_s": 2.0, "coastdown_time_constant_s": 3.0, "flow_fraction": 0.2, "reactivity_step_pcm": 40.0},
        {"time_s": 7.5, "flow_fraction": 0.9, "note": "restart"},
        {"time_s": 9.0, "ramp_s": 4.0, "reactivity_pcm": -10.0, "gas_stripping_efficiency": 0.1},
    ]
    ramped = expand_events(events, 20.0, 1.0)
    if severity is not None:
        ramped = scale_events(ramped, severity, nominal)
    listed = list(ramped)
    assert np.unique(ramped.times).tolist() == sorted({event["time_s"] for event in listed})
    expected = control_changes(listed)
    assert set(ramped.changes) == set(expected)
    for control, (times, values) in expected.items():
        np.testing.assert_array_equal(ramped.changes[control][0], times)
        np.testing.assert_array_equal(ramped.changes[control][1], values)


def test_consecutive_ramps_join_without_a_step() -> None:
    """The way a worth curve is written: each ramp begins where the one before ended."""
    events = [{"time_s": 2.0 * k, "ramp_s": 2.0, "reactivity_step_pcm": 10.0 * (k + 1)} for k in range(3)]
    levels = _levels(expand_events(events, 8.0, 1.0), "reactivity_pcm", 8.0, 1.0)
    assert [value for _, _, value in levels] == pytest.approx([2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 30.0, 30.0])


@pytest.mark.parametrize("step_first", [True, False])
def test_the_later_of_two_events_at_one_time_wins(step_first: bool) -> None:
    step, move = {"time_s": 2.0, "flow_fraction": 0.6}, {"time_s": 2.0, "ramp_s": 4.0, "flow_fraction": 0.2}
    events = [step, move] if step_first else [move, step]
    levels = _levels(expand_events(events, 8.0, 1.0), "flow_fraction", 8.0, 1.0)

    assert [value for _, _, value in levels[:2]] == [1.0, 1.0]
    after = [0.55, 0.45, 0.35, 0.25, 0.2, 0.2] if step_first else [0.6] * 6
    assert [value for _, _, value in levels[2:]] == pytest.approx(after)


def test_a_move_of_gas_stripping_needs_a_known_start() -> None:
    move = {"time_s": 5.0, "ramp_s": 2.0, "gas_stripping_efficiency": 0.0}
    with pytest.raises(ValueError, match="gas_stripping_efficiency needs an earlier event"):
        expand_events([move], 10.0, 1.0)
    levels = _levels(
        expand_events([{"time_s": 0.0, "gas_stripping_efficiency": 0.8}, move], 10.0, 1.0),
        "gas_stripping_efficiency",
        10.0,
        1.0,
    )
    assert [value for _, _, value in levels[4:8]] == pytest.approx([0.8, 0.6, 0.2, 0.0])


# -- schedules ----------------------------------------------------------------


def test_an_event_of_the_schedule_wins_a_tie() -> None:
    tie = {"time_s": 5.0, "flow_fraction": 0.4}
    schedule = {"period_s": 10.0, "cycles": 1, "events": [{"time_s": 5.0, "flow_fraction": 0.7}]}
    scenario = {"name": "tie", "duration_s": 10.0, "time_step_s": 1.0, "events": [tie], "schedule": schedule}
    resolved = _resolve_scenario({"scenarios": [scenario]}, "tie")
    assert _levels(resolved["events"], "flow_fraction", 10.0, 1.0)[-1][2] == 0.7


def test_a_schedule_repeats_its_pattern() -> None:
    scenario = {
        "name": "days",
        "duration_s": 40.0,
        "time_step_s": 1.0,
        "events": [{"time_s": 27.0, "heat_sink_fraction": 0.9}, {"time_s": 33.0, "flow_fraction": 0.7}],
        "schedule": {
            "start_s": 3.0,
            "period_s": 10.0,
            "cycles": 3,
            "events": [
                {"time_s": 2.0, "ramp_s": 4.0, "heat_sink_fraction": 0.6},
                {"time_s": 8.0, "ramp_s": 2.0, "heat_sink_fraction": 1.0},
            ],
        },
    }
    resolved = _resolve_scenario({"scenarios": [scenario]}, "days")
    assert set(resolved) == {"name", "duration_s", "time_step_s", "events", "declared_events"}
    assert len(resolved["declared_events"]) == 2 + 3 * 2
    sink = [value for _, _, value in _levels(resolved["events"], "heat_sink_fraction", 40.0, 1.0)]

    down, up = [0.95, 0.85, 0.75, 0.65], [0.7, 0.9]
    assert sink[:5] == [1.0] * 5
    for cycle in (5, 15):
        assert sink[cycle : cycle + 10] == pytest.approx([*down, 0.6, 0.6, *up, 1.0, 1.0])
    # A single event breaks into the third cycle until the schedule's next one.
    assert sink[25:31] == pytest.approx([0.95, 0.85, 0.9, 0.9, 0.9, 0.9])
    assert sink[31:] == pytest.approx([0.925, 0.975, *[1.0] * 7])
    assert _levels(resolved["events"], "flow_fraction", 40.0, 1.0)[-1][2] == 0.7


def test_reference_and_vector_sweeps_agree_on_a_moving_scenario() -> None:
    config = _case()
    config.data["transient"]["scenarios"] = [
        {
            "name": "moving",
            "duration_s": 60.0,
            "time_step_s": 1.0,
            "basis": "Assumption: made up for this test.",
            "events": [
                {"time_s": 2.0, "coastdown_time_constant_s": 5.0, "flow_fraction": 0.3},
                {"time_s": 4.5, "ramp_s": 7.0, "heat_sink_fraction": 0.4, "reactivity_step_pcm": 40.0},
            ],
            "schedule": {
                "start_s": 20.0,
                "period_s": 20.0,
                "cycles": 2,
                "events": [{"time_s": 1.0, "exponential_time_constant_s": 2.0, "sink_temp_offset_c": -20.0}],
            },
        }
    ]
    reference, vector = (
        build_transient_sweep_payload(config, build_minimal_summary(), samples=32, backend=backend, dtype="float64")
        for backend in ("python", "numpy")
    )
    assert reference["scenario"] == vector["scenario"]
    assert reference["scenario"]["basis"] == "Assumption: made up for this test."
    for ours, theirs in zip(vector["history"], reference["history"], strict=True):
        # The reference rounds delayed sources to 1e-6, which 180 pcm of worth magnifies.
        assert ours == pytest.approx(theirs, rel=1.0e-9, abs=2.0e-4)


# -- validation ---------------------------------------------------------------


def _load_with(tmp_path: Path, scenario: dict):
    document = yaml.safe_load((CASES / "immersed_pool_reference" / "case.yaml").read_text(encoding="utf-8"))
    document["transient"]["scenarios"].append({"name": "new", "duration_s": 100.0, "time_step_s": 1.0, **scenario})
    path = tmp_path / "immersed_pool_reference" / "case.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return load_case_config(path)


def _schedule(**changes) -> dict:
    schedule = {"period_s": 50.0, "cycles": 2, "events": [{"time_s": 40.0, "ramp_s": 10.0, "flow_fraction": 0.5}]}
    return {"schedule": {**schedule, **changes}}


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        ({"events": [{"time_s": 1.0, "ramp_s": 0.0, "flow_fraction": 0.5}]}, "ramp_s must be positive"),
        ({"events": [{"time_s": 1.0, "ramp_s": "slow", "flow_fraction": 0.5}]}, "must be numeric"),
        ({"events": [{"time_s": 91.0, "ramp_s": 10.0, "flow_fraction": 0.5}]}, "ramp_s must end by duration_s"),
        (
            {"events": [{"time_s": 1.0, "exponential_time_constant_s": -2.0, "flow_fraction": 0.5}]},
            "exponential_time_constant_s must be positive",
        ),
        (
            {"events": [{"time_s": 1.0, "ramp_s": 1.0, "coastdown_time_constant_s": 1.0, "flow_fraction": 0.5}]},
            "only one of ramp_s, coastdown_time_constant_s",
        ),
        ({"events": [{"time_s": 1.0, "ramp_s": 1.0}]}, "needs a control to move"),
        ({"events": [{"time_s": 1.0, "flow_fractoin": 0.5}]}, "flow_fractoin is not an event key"),
        ({"events": [{"time_s": 1.0, "sink_temp_offset_c": "cold"}]}, "must be numeric"),
        ({"events": [{"time_s": 1.0, "flow_fraction": -0.1}]}, "non-negative"),
        ({"events": [{"time_s": 1.0, "heat_sink_fraction": -0.1}]}, "non-negative"),
        ({"events": [{"time_s": 1.0, "gas_stripping_efficiency": 1.1}]}, "gas_stripping_efficiency"),
        (
            {"events": [{"time_s": 1.0, "ramp_s": 1.0, "gas_stripping_efficiency": 0.0}]},
            "ramps gas_stripping_efficiency without an earlier event",
        ),
        ({"schedules": []}, "unknown keys: schedules"),
        ({"basis": " "}, "basis must be a nonempty string"),
        ({"schedule": [1]}, "schedule must be a mapping"),
        (_schedule(cycles=3), "schedule must end by duration_s"),
        (_schedule(start_s=1.0), "schedule must end by duration_s"),
        (_schedule(start_s=-1.0), "start_s must be non-negative"),
        (_schedule(cycles=0), "positive integer"),
        (_schedule(cycles=1.5), "must be an integer"),
        (_schedule(period_s=0.0), "period_s must be positive"),
        (_schedule(period_s=None), "must be numeric"),
        (_schedule(repeat=2), "unknown keys: repeat"),
        (_schedule(events=[]), "events must not be empty"),
        (_schedule(period_s=45.0), "ramp_s must end by period_s"),
        (_schedule(events=[{"time_s": 50.0, "flow_fraction": 0.5}]), "events must start before period_s"),
    ],
)
def test_bad_scenarios_are_rejected(tmp_path: Path, scenario: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        _load_with(tmp_path, scenario)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (_schedule(), "transient.schedule must be part of a scenario"),
        (
            {"events": [{"time_s": 1.0, "ramp_s": 1.0, "gas_stripping_efficiency": 0.0}]},
            "ramps gas_stripping_efficiency without an earlier event",
        ),
    ],
)
def test_bad_settings_outside_a_scenario_are_rejected(tmp_path: Path, changes: dict, message: str) -> None:
    document = yaml.safe_load((CASES / "immersed_pool_reference" / "case.yaml").read_text(encoding="utf-8"))
    document["transient"].update(changes)
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_case_config(path)


@pytest.mark.parametrize(
    "scenario",
    [
        _schedule(),
        # Three periods of a tenth end within roundoff of the run.
        {
            "duration_s": 0.3,
            "time_step_s": 0.05,
            **_schedule(period_s=0.1, cycles=3, events=[{"time_s": 0.0, "flow_fraction": 0.5}]),
        },
        {"events": [{"time_s": 0.1, "ramp_s": 0.2, "flow_fraction": 0.5}], "duration_s": 0.3, "time_step_s": 0.1},
        # The schedule sets the level that the ramp starts from.
        {
            "events": [{"time_s": 60.0, "ramp_s": 5.0, "gas_stripping_efficiency": 0.0}],
            **_schedule(events=[{"time_s": 1.0, "gas_stripping_efficiency": 0.5}]),
        },
    ],
)
def test_good_scenarios_are_accepted(tmp_path: Path, scenario: dict) -> None:
    config = _load_with(tmp_path, scenario)
    assert _resolve_scenario(config.data["transient"], "new")["events"]


# -- the library --------------------------------------------------------------


@pytest.mark.parametrize("name", ORIGINAL)
def test_the_library_follows_the_original_scenarios(name: str) -> None:
    transient = _case(name).data["transient"]
    names = [scenario["name"] for scenario in transient["scenarios"]]
    documented = (REPO_ROOT / "docs" / "transient-scenarios.md").read_text(encoding="utf-8")
    fastest_s = transient["power_response_time_s"]

    assert names[: len(ORIGINAL[name])] == ORIGINAL[name]
    assert _resolve_scenario(transient, None)["name"] == ORIGINAL[name][0]
    assert set(COMMON) <= set(names)
    library = transient["scenarios"][len(ORIGINAL[name]) :]
    assert {(name, scenario["name"]) for scenario in library} == {key for key in DOCUMENTED if key[0] == name}
    for scenario in library:
        assert scenario["basis"].startswith(("Source: ", "Assumption: "))
        assert f"`{scenario['name']}`" in documented
        assert scenario["time_step_s"] <= 0.6 * fastest_s


@pytest.mark.parametrize(("name", "scenario"), DOCUMENTED)
def test_library_scenarios_resolve_and_start(name: str, scenario: str) -> None:
    """The first 300 steps from each scenario's first event on, at its own time step."""
    config = _case(name)
    resolved = _resolve_scenario(config.data["transient"], scenario)
    first = resolved["events"][0]["time_s"]
    step = resolved["time_step_s"]
    duration = 300 * step
    window = [
        {**event, "time_s": event["time_s"] - first}
        for event in resolved["events"]
        if event["time_s"] <= first + duration
    ]
    history, metrics = _integrate(config, {"duration_s": duration, "time_step_s": step, "events": window})

    assert history[-1]["power_fraction"] != 1.0
    assert min(row["power_fraction"] for row in history) >= 0.02
    assert metrics["peak_power_fraction"] < config.data["transient"].get("max_power_fraction", 3.0)
    assert all(500.0 < row["fuel_temp_c"] < 1000.0 for row in history)


@pytest.fixture(scope="module")
def steady_summary(tmp_path_factory):
    """The steady-state summary the documented peaks start from, one run per case."""
    root = tmp_path_factory.mktemp("steady")

    @cache
    def summarize(name: str) -> dict:
        return run_case(
            _case(name), create_result_bundle(root, name, "steady"), solver_enabled=False, repo_root=REPO_ROOT
        )

    return lambda name: copy.deepcopy(summarize(name))


@pytest.mark.slow
@pytest.mark.parametrize(("name", "scenario"), DOCUMENTED)
def test_library_scenarios_reach_the_documented_peaks(name: str, scenario: str, steady_summary) -> None:
    config = _case(name)
    resolved = _resolve_scenario(config.data["transient"], scenario)
    history, metrics = _integrate(config, resolved, steady_summary(name))
    documented = DOCUMENTED[name, scenario]
    powers = [row["power_fraction"] for row in history]
    assert metrics["peak_fuel_temperature_c"] == pytest.approx(documented.peak_fuel_c, abs=0.06)
    assert powers[-1] == pytest.approx(documented.final_power, abs=0.0055)
    if documented.power is not None:
        extreme = max(powers) if documented.power > 1.0 else min(powers)
        assert extreme == pytest.approx(documented.power, abs=0.0055)
    if documented.lowest_fuel_c is not None:
        assert min(row["fuel_temp_c"] for row in history) == pytest.approx(documented.lowest_fuel_c, abs=0.06)


@pytest.mark.parametrize(("name", "scenario"), DOCUMENTED)
def test_library_scenarios_move_the_controls_as_documented(name: str, scenario: str) -> None:
    """Sizes, speeds and recoveries, without integrating anything."""
    resolved = _resolve_scenario(_case(name).data["transient"], scenario)
    changes = control_changes(resolved["events"])
    if "xenon" in scenario:
        # On the way there the model's own stripping stops as well.
        assert changes.pop("gas_stripping_efficiency")[1][0] == 0.0
    expected = LEVELS[name, scenario]
    assert set(changes) == {control for control, _, _ in expected}
    assert expected[-1][1] == resolved["duration_s"]
    for control, time, level in expected:
        times, values = changes[control]
        held = np.concatenate([[NOMINAL_CONTROLS[control]], values])[np.searchsorted(times, time, side="right")]
        # What is held is the mean over a step, which may be a twentieth of the ramp.
        assert held == pytest.approx(level, abs=0.026 * np.ptp([NOMINAL_CONTROLS[control], *values])), (control, time)


@pytest.mark.parametrize("writer", ["transient", "sweep"])
def test_bundles_hold_the_declared_events(tmp_path: Path, writer: str) -> None:
    """Not the one event per time step that a ramp resolves into."""
    schedule = {"period_s": 40.0, "cycles": 2, "events": [{"time_s": 1.0, "ramp_s": 30.0, "flow_fraction": 0.6}]}
    events = [{"time_s": 3.0, "ramp_s": 20.0, "heat_sink_fraction": 0.8}]
    scenario = {"name": "moving", "duration_s": 80.0, "time_step_s": 0.5, "events": events, "schedule": schedule}
    config = _case()
    config.data["transient"]["scenarios"] = [scenario]
    assert len(_resolve_scenario(config.data["transient"], "moving")["events"]) > 80

    if writer == "transient":
        bundle = create_result_bundle(tmp_path, config.name, "declared")
        transient_module.run_transient_case(config, bundle, build_minimal_summary(), scenario_name="moving")
        payload = json.loads((bundle.root / "transient.json").read_text(encoding="utf-8"))
    else:
        payload = build_transient_sweep_payload(config, build_minimal_summary(), samples=32, backend="numpy")
        json.dumps(payload, allow_nan=False)
    declared = sorted([*events, *repeat_schedule(schedule)], key=lambda event: event["time_s"])
    assert payload["scenario"]["events"] == declared
    assert "declared_events" not in payload["scenario"]
    assert payload["metrics"]["event_count"] == len(declared)


def test_a_scenario_without_ramps_is_recorded_as_it_is() -> None:
    plain = _resolve_scenario(_case("flagship_grid_msr").data["transient"], "flagship_grid_stress")
    assert transient_module.scenario_record(plain) == plain
