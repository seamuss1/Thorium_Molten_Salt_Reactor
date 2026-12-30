"""Which steps of a long transient are recorded, and that no backend loses anything else."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from conftest import build_minimal_summary, usable_opencl

import thorium_reactor.history as history
import thorium_reactor.transient_sweep as transient_sweep
from thorium_reactor.config import load_case_config
from thorium_reactor.history import MAX_HISTORY_RECORDS, history_grid
from thorium_reactor.time_grid import expand_events

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKENDS = [
    "python",
    "numpy",
    pytest.param("opencl", marks=pytest.mark.skipif(not usable_opencl(), reason="needs OpenCL with float64")),
]


def _scenario(duration: float, step: float, events: list[dict]) -> dict:
    expanded = expand_events(events, duration, step)
    return {"duration_s": duration, "time_step_s": step, "events": expanded, "declared_events": events}


def _gaps_from(grid: history.HistoryGrid, step: int, count: int) -> list[int]:
    """Distances from ``step`` to the records that follow it."""
    recorded = grid.recorded.tolist()
    at = recorded.index(step)
    return [later - step for later in recorded[at + 1 : at + 1 + count]]


def test_a_run_within_the_limit_records_every_step() -> None:
    grid = history_grid(_scenario(3_600.0, 1.0, []))
    assert len(grid.times_s) == MAX_HISTORY_RECORDS
    assert grid.recorded.tolist() == list(range(MAX_HISTORY_RECORDS))
    assert grid.recorded_times_s() == [float(second) for second in range(3_601)]


def test_a_longer_run_records_evenly_and_keeps_both_ends() -> None:
    grid = history_grid(_scenario(259_200.0, 1.0, []))
    assert len(grid.times_s) == 259_201
    assert grid.recorded[0] == 0
    assert grid.recorded[-1] == 259_200
    # The ensemble settles at the start, which is a transient of its own.
    assert _gaps_from(grid, 0, 7) == [1, 2, 4, 8, 16, 32, 64]
    assert set(np.diff(grid.recorded[grid.recorded >= 72])) == {72}
    assert len(grid.recorded) == 3_601 + 7

    one_more = history_grid(_scenario(3_601.0, 1.0, []))
    assert set(np.diff(one_more.recorded)) <= {1, 2}
    assert one_more.recorded[-1] == 3_601


def test_records_crowd_after_an_abrupt_event_only() -> None:
    abrupt = {"time_s": 50_000.0, "reactivity_step_pcm": 40.0}
    grid = history_grid(_scenario(100_000.0, 1.0, [abrupt]))
    spacing = 28
    around = [step for step in grid.recorded.tolist() if 50_000 <= step <= 50_000 + spacing]
    # The last step before the event shows, then gaps that double.
    assert {50_000, 50_001, 50_002, 50_004, 50_008, 50_016} <= set(around)
    assert max(later - earlier for earlier, later in pairwise(grid.recorded.tolist())) == spacing

    ramp = {"time_s": 50_000.0, "ramp_s": 10_000.0, "reactivity_step_pcm": 40.0}
    ramped = history_grid(_scenario(100_000.0, 1.0, [ramp]))
    # Its corners count, and the ten thousand steps between them do not.
    for corner in (0, 50_000, 60_000):
        assert _gaps_from(ramped, corner, 4)[:2] == [1, 2]
    assert len(ramped.recorded) <= 100_000 // spacing + 2 + 3 * 7


def test_a_control_without_a_known_start_counts_as_abrupt() -> None:
    grid = history_grid(_scenario(100_000.0, 1.0, [{"time_s": 7.0, "gas_stripping_efficiency": 0.5}]))
    assert {7, 8, 9, 11, 15} <= set(grid.recorded.tolist())


def _sweep(backend: str, **options):
    config = load_case_config(REPO_ROOT / "configs" / "cases" / "immersed_pool_reference" / "case.yaml")
    config.data["transient"]["scenarios"] = [
        {
            "name": "spike",
            "duration_s": 60.0,
            "time_step_s": 0.5,
            "events": [
                {"time_s": 11.25, "reactivity_step_pcm": 90.0},
                {"time_s": 12.0, "reactivity_step_pcm": 0.0},
                {"time_s": 30.0, "ramp_s": 10.0, "flow_fraction": 0.6},
            ],
        }
    ]
    return transient_sweep.build_transient_sweep_payload(
        config, build_minimal_summary(), scenario_name="spike", samples=32, backend=backend, dtype="float64", **options
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_thinning_drops_rows_and_nothing_else(monkeypatch, backend: str) -> None:
    """What is recorded, the extremes and the health checks equal those of a full record."""
    full = _sweep(backend)
    monkeypatch.setattr(transient_sweep, "history_grid", lambda scenario: history.history_grid(scenario, limit=13))
    thin = _sweep(backend)

    steps = full["metrics"]["step_count"]
    assert steps == thin["metrics"]["step_count"] == len(full["history"]) == 122
    assert 13 < len(thin["history"]) == thin["metrics"]["history_points"] < 60
    rows = {row["time_s"]: row for row in full["history"]}
    for row in thin["history"]:
        assert row == pytest.approx(rows[row["time_s"]], rel=1.0e-12)
    assert thin["history"][-1]["time_s"] == 60.0
    for name in ("peak_power_fraction_max", "peak_fuel_temperature_c_max", "peak_corrosion_index_max"):
        assert thin["metrics"][name] == pytest.approx(full["metrics"][name], rel=1.0e-12)
    # The spike falls between two evenly spaced records.
    assert thin["metrics"]["peak_power_fraction_p95"] == full["metrics"]["peak_power_fraction_p95"]
    for name, value in full["numerical_checks"]["trajectory"].items():
        if name != "steps_observed":
            assert thin["numerical_checks"]["trajectory"][name] == pytest.approx(value, rel=1.0e-12), name


def test_extremes_between_records_are_seen(monkeypatch) -> None:
    """With only the first and last steps recorded, the peak can only come from the screening."""
    full = _sweep("numpy")
    ends = history.HistoryGrid(np.arange(122.0), np.array([0, 121]))
    monkeypatch.setattr(transient_sweep, "history_grid", lambda scenario: ends)
    for backend in ("python", "numpy", *(["opencl"] if usable_opencl() else [])):
        thin = _sweep(backend)
        assert len(thin["history"]) == 2
        assert thin["metrics"]["peak_power_fraction_max"] == pytest.approx(
            full["metrics"]["peak_power_fraction_max"], rel=1.0e-9
        )
