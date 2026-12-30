"""The transient model is written four times. These tests hold the copies together.

The others compare against the array kernel: the OpenCL kernel in
test_trajectory_engine.py, and here the Python reference of the sweep and the
single run behind ``transient``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import build_minimal_summary

from thorium_reactor.chemistry import build_chemistry_assumptions
from thorium_reactor.config import load_case_config
from thorium_reactor.transient import (
    _build_transient_baseline,
    _integrate_transient,
    _resolve_model_parameters,
    _resolve_scenario,
    build_depletion_assumptions,
)
from thorium_reactor.transient_sweep import _resolve_uncertainty_model, build_transient_sweep_payload

REPO_ROOT = Path(__file__).resolve().parents[1]
#: Per control a value inside its limits and one beyond them.
VALUES = {
    "reactivity_step_pcm": (70.0, 900.0),
    "flow_fraction": (0.7, 3.0),
    "heat_sink_fraction": (0.6, 0.0),
    "cleanup_multiplier": (0.4, 3.0),
    "sink_temp_offset_c": (-15.0, 40.0),
    "redox_setpoint_shift_ev": (-0.04, 0.3),
    "impurity_ingress_multiplier": (2.0, 40.0),
    "gas_stripping_efficiency": (0.2, 1.0),
}
#: Largest honest difference per quantity, with some room. Histories hold six
#: decimals, and the reference and the single run also round delayed sources to
#: them at every step, which up to 180 pcm of worth carry into power and temperature.
TOLERANCES = {
    "power_fraction": 2.1e-6,
    "fuel_temp_c": 5.0e-4,
    "total_reactivity_pcm": 1.5e-3,
    "core_delayed_neutron_source_fraction": 2.1e-6,
    "corrosion_index": 2.1e-6,
}


def _config(control: str, value: float):
    config = load_case_config(REPO_ROOT / "configs" / "cases" / "flagship_grid_msr" / "case.yaml")
    events = [{"time_s": 1_800.0, control: value}, {"time_s": 9_900.0, "flow_fraction": 0.9}]
    scenario = {"name": "one", "duration_s": 18_000.0, "time_step_s": 600.0, "events": events}
    config.data["transient"]["scenarios"] = [scenario]
    return config


def _sweep(config, backend: str) -> list[dict[str, Any]]:
    summary = build_minimal_summary()
    return build_transient_sweep_payload(config, summary, samples=32, backend=backend, dtype="float64")["history"]


def _assert_close(found: dict[str, Any], expected: dict[str, Any], suffixes: dict[str, str]) -> None:
    for quantity, tolerance in TOLERANCES.items():
        for ours, theirs in suffixes.items():
            value = found[quantity + ours]
            assert value == pytest.approx(expected[quantity + theirs], abs=tolerance), (quantity, found["time_s"])


@pytest.mark.parametrize(("control", "value"), [(control, value) for control in VALUES for value in VALUES[control]])
def test_every_control_does_the_same_in_every_implementation(control: str, value: float) -> None:
    config = _config(control, value)
    arrays, reference = _sweep(config, "numpy"), _sweep(config, "python")
    for ours, theirs in zip(arrays, reference, strict=True):
        _assert_close(ours, theirs, {"_p05": "_p05", "_p50": "_p50", "_p95": "_p95"})

    # Without uncertainties every trajectory of a sweep is the single run.
    transient = config.data["transient"]
    transient["ensemble"] = {"uncertainties": dict.fromkeys(_resolve_uncertainty_model(transient), 0.0)}
    single, _ = _integrate_transient(
        baseline=_build_transient_baseline(config, build_minimal_summary()),
        scenario=_resolve_scenario(transient, "one"),
        model_parameters=_resolve_model_parameters(transient),
        depletion=build_depletion_assumptions(config),
        chemistry=build_chemistry_assumptions(config),
    )
    for one, many in zip(single, _sweep(config, "numpy"), strict=True):
        _assert_close(one, many, {"": "_p50"})
