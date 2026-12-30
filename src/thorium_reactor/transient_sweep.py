from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from thorium_reactor.accelerators import (
    DEFAULT_DTYPE,
    ENSEMBLE_BACKENDS,
    ENSEMBLE_GPU_BACKENDS,
    BackendSelection,
    BackendUnavailable,
    backend_for_device_request,
    backend_report_for_selection,
    check_memory_budget,
    create_array_backend,
    resolve_runtime_backend,
    select_ensemble_devices,
)
from thorium_reactor.capabilities import BALANCE_OF_PLANT, THERMAL_NETWORK, validate_case_capability
from thorium_reactor.chemistry import build_chemistry_assumptions
from thorium_reactor.ensemble_kernel import (
    RECORDED_FIELDS,
    SCREENED_FIELDS,
    EnsembleModel,
    EnsembleTrace,
    ShardInventory,
    integrate_ensemble,
    split_samples,
)
from thorium_reactor.ensemble_sampling import iter_normal_blocks
from thorium_reactor.history import HistoryGrid, history_grid
from thorium_reactor.literature_models import build_property_uncertainty_summary
from thorium_reactor.opencl_device import OpenCLDevice
from thorium_reactor.precursors import (
    LOOP_SEGMENT_PRECURSOR_TRANSPORT_MODEL,
    build_initial_precursor_state,
    normalize_loop_segments,
    precursor_group_summary,
    precursor_loop_segment_summary,
    step_precursor_state,
    summarize_precursor_state,
)
from thorium_reactor.time_grid import apply_events, transient_intervals
from thorium_reactor.trajectory_engine import (
    MEMORY_HEADROOM,
    integrate_sweep,
    sweep_block_steps,
    sweep_bytes,
)
from thorium_reactor.transient import (
    _build_transient_baseline,
    _precursor_cleanup_rate_s,
    _resolve_model_parameters,
    _resolve_scenario,
    _round_float,
    build_depletion_assumptions,
    scenario_record,
)

DEFAULT_TRANSIENT_SWEEP_MODEL = "reduced_order_transient_proxy_ensemble"
DEFAULT_TRANSIENT_SWEEP_SAMPLES = 65_536
MIN_TRANSIENT_SWEEP_SAMPLES = 32
#: Largest ensemble a browser-launched sweep may request. Well above the point
#: where GPU offload pays off (see accelerators.GPU_EFFICIENT_SAMPLE_FLOOR), and
#: about 3 GiB of device state in float32, so it fits the smallest cards.
MAX_TRANSIENT_SWEEP_SAMPLES = 4_194_304


class NumericalHealthError(RuntimeError):
    """Raised when the integrated ensemble fails its own numerical checks."""

    def __init__(self, checks: dict[str, Any], *, analysis: str = "Transient sweep") -> None:
        failures = ", ".join(checks.get("failures", [])) or "unknown"
        super().__init__(f"{analysis} numerical checks failed: {failures}.")
        self.checks = checks


def check_sweep_memory(device: OpenCLDevice, model: EnsembleModel, *, samples: int) -> dict[str, Any]:
    """Refuse a sweep that cannot fit on a card, and record what it will use."""
    steps = sweep_block_steps(device, model, samples=samples)
    return {
        "estimated_state_bytes": sweep_bytes(device, model, samples=samples, block_steps=steps),
        "device_total_bytes": device.device_total_memory_bytes(),
        "headroom_fraction": MEMORY_HEADROOM,
        "status": "ok",
    }


def run_transient_sweep_case(
    config: Any,
    bundle,
    summary: dict[str, Any],
    *,
    scenario_name: str | None = None,
    samples: int = DEFAULT_TRANSIENT_SWEEP_SAMPLES,
    seed: int = 42,
    backend: str = "auto",
    dtype: str = DEFAULT_DTYPE,
    devices: int | str = "auto",
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = build_transient_sweep_payload(
        config,
        summary,
        scenario_name=scenario_name,
        samples=samples,
        seed=seed,
        backend=backend,
        dtype=dtype,
        devices=devices,
        provenance=provenance,
    )

    transient_path = bundle.write_json("transient_sweep.json", payload)
    summary["transient_sweep"] = transient_sweep_summary(payload, history_path=_bundle_relative_path(transient_path))
    summary.setdefault("metrics", {})
    summary["metrics"]["transient_sweep_peak_power_fraction_p95"] = payload["metrics"]["peak_power_fraction_p95"]
    summary["metrics"]["transient_sweep_peak_fuel_temperature_c_p95"] = payload["metrics"][
        "peak_fuel_temperature_c_p95"
    ]
    summary["metrics"]["transient_sweep_final_reactivity_pcm_p50"] = payload["metrics"][
        "final_total_reactivity_pcm_p50"
    ]
    return payload


@dataclass(frozen=True)
class EnsembleInputs:
    """Everything an ensemble of one case needs except the scenario."""

    transient_config: dict[str, Any]
    baseline: dict[str, Any]
    model_parameters: dict[str, Any]
    depletion: dict[str, Any]
    chemistry: dict[str, Any]
    property_uncertainty: dict[str, Any]
    uncertainty_model: dict[str, float]

    def model(self, scenario: dict[str, Any]) -> EnsembleModel:
        return EnsembleModel(
            baseline=self.baseline,
            scenario=scenario,
            parameters=self.model_parameters,
            depletion=self.depletion,
            chemistry=self.chemistry,
            groups=list(self.model_parameters["delayed_neutron_precursor_groups"]),
            loop_segments=_effective_loop_segments(self.model_parameters, self.baseline),
        )


def resolve_ensemble_inputs(config: Any, summary: dict[str, Any]) -> EnsembleInputs:
    validate_case_capability(config, BALANCE_OF_PLANT)
    validate_case_capability(config, THERMAL_NETWORK)

    transient_config = config.data.get("transient", {})
    if not isinstance(transient_config, dict):
        transient_config = {}
    baseline = _build_transient_baseline(config, summary)
    property_uncertainty = build_property_uncertainty_summary(
        config,
        primary_delta_t_c=float(baseline.get("steady_state_delta_t_c", 0.0)),
    )
    return EnsembleInputs(
        transient_config=transient_config,
        baseline=baseline,
        model_parameters=_resolve_model_parameters(transient_config),
        depletion=build_depletion_assumptions(config),
        chemistry=build_chemistry_assumptions(config),
        property_uncertainty=property_uncertainty,
        uncertainty_model=_resolve_uncertainty_model(transient_config, property_uncertainty=property_uncertainty),
    )


def build_transient_sweep_payload(
    config: Any,
    summary: dict[str, Any],
    *,
    scenario_name: str | None = None,
    samples: int = DEFAULT_TRANSIENT_SWEEP_SAMPLES,
    seed: int = 42,
    backend: str = "auto",
    dtype: str = DEFAULT_DTYPE,
    devices: int | str = "auto",
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    inputs = resolve_ensemble_inputs(config, summary)
    scenario = _resolve_scenario(inputs.transient_config, scenario_name)
    baseline, model_parameters = inputs.baseline, inputs.model_parameters
    depletion, chemistry = inputs.depletion, inputs.chemistry
    property_uncertainty, uncertainty_model = inputs.property_uncertainty, inputs.uncertainty_model
    sample_count = max(int(samples), MIN_TRANSIENT_SWEEP_SAMPLES)
    ensemble_definition = _build_ensemble_definition(
        uncertainty_model,
        scenario=scenario,
        seed=int(seed),
        requested_samples=sample_count,
    )
    requested_backend = _resolve_requested_backend(backend)

    (
        history,
        metrics,
        backend_label,
        backend_report,
        runtime_performance,
        numerical_checks,
    ) = _integrate_transient_ensemble(
        baseline=baseline,
        scenario=scenario,
        model_parameters=model_parameters,
        depletion=depletion,
        chemistry=chemistry,
        samples=sample_count,
        seed=int(seed),
        uncertainty_model=uncertainty_model,
        backend_name=requested_backend,
        dtype=dtype,
        devices=devices,
    )

    if numerical_checks.get("status") != "ok":
        # The ensemble did not pass its own checks. Callers must not be able to
        # publish a bundle that quietly records "failed" next to its metrics.
        raise NumericalHealthError(numerical_checks)

    payload = {
        "case": config.name,
        "model": DEFAULT_TRANSIENT_SWEEP_MODEL,
        "backend": backend_label,
        "requested_backend": requested_backend,
        "dtype": backend_report.get("details", {}).get("dtype") if backend_report.get("details") else dtype,
        "samples": sample_count,
        "seed": int(seed),
        "scenario": scenario_record(scenario),
        "baseline": baseline,
        "depletion": depletion,
        "chemistry": chemistry,
        "property_uncertainty": property_uncertainty,
        "model_parameters": model_parameters,
        "uncertainty_model": uncertainty_model,
        "ensemble_definition": ensemble_definition,
        "metrics": metrics,
        "history": history,
        "backend_report": backend_report,
        "runtime_performance": runtime_performance,
        "numerical_checks": numerical_checks,
    }
    if provenance:
        payload["provenance"] = _sweep_provenance(provenance, payload)
    return payload


def _sweep_provenance(provenance: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Bundle provenance plus what this sweep executed on.

    ``runtime`` describes the process when the bundle was created, before torch
    was imported, so it says ``host-cpu`` even for a sweep that ran on a GPU.
    """
    report = payload["backend_report"]
    return {
        **json.loads(json.dumps(provenance)),
        "execution": {
            "backend": payload["backend"],
            "dtype": payload["dtype"],
            "devices": report["devices"],
        },
    }


def _resolve_requested_backend(backend: str) -> str:
    """Normalize a ``--backend`` request into a concrete accelerator request."""
    return (backend or "auto").strip().lower()


def _effective_loop_segments(
    model_parameters: dict[str, Any], baseline: dict[str, Any]
) -> list[dict[str, float | str]]:
    """The loop segments the vectorized integrator will actually allocate.

    Honours the configured precursor transport model, as the reference
    integrator does. The two-region model is algebraically the single-segment
    case of the segmented model -- same steady state, same implicit step -- so
    collapsing the segment list reproduces it exactly.
    """
    transport_model = str(model_parameters["precursor_transport_model"])
    if transport_model == LOOP_SEGMENT_PRECURSOR_TRANSPORT_MODEL:
        return normalize_loop_segments(baseline.get("precursor_loop_segments"))
    return normalize_loop_segments(None)


def _bundle_relative_path(path: Any) -> str:
    """Path recorded in the bundle, relative to the repository root.

    Absolute host paths leak the machine layout into summary.json and report.md
    and break the moment a bundle is copied or read from inside a container.
    """
    resolved = Path(path)
    for parent in resolved.parents:
        if parent.parent.name == "results" or parent.name == "results":
            try:
                return resolved.relative_to(parent.parent.parent).as_posix()
            except ValueError:
                break
    return resolved.name


def transient_sweep_summary(payload: dict[str, Any], *, history_path: str) -> dict[str, Any]:
    metrics = payload["metrics"]
    property_uncertainty = payload["property_uncertainty"]
    return {
        "status": "completed",
        "model": DEFAULT_TRANSIENT_SWEEP_MODEL,
        "backend": payload["backend"],
        "requested_backend": payload.get("requested_backend"),
        "device": _device_label(payload.get("backend_report") or {}),
        "dtype": payload.get("dtype"),
        "samples": payload["samples"],
        "seed": payload["seed"],
        "scenario_name": payload["scenario"]["name"],
        "duration_s": metrics["duration_s"],
        "time_step_s": metrics["time_step_s"],
        "event_count": metrics["event_count"],
        "step_count": metrics["step_count"],
        "history_points": metrics["history_points"],
        "history_path": history_path,
        "peak_power_fraction_p95": metrics["peak_power_fraction_p95"],
        "peak_power_fraction_max": metrics["peak_power_fraction_max"],
        "peak_fuel_temperature_c_p95": metrics["peak_fuel_temperature_c_p95"],
        "peak_fuel_temperature_c_max": metrics["peak_fuel_temperature_c_max"],
        "final_power_fraction_p50": metrics["final_power_fraction_p50"],
        "final_power_fraction_p95": metrics["final_power_fraction_p95"],
        "final_total_reactivity_pcm_p50": metrics["final_total_reactivity_pcm_p50"],
        "final_total_reactivity_pcm_p95": metrics["final_total_reactivity_pcm_p95"],
        "final_core_delayed_neutron_source_fraction_p50": metrics["final_core_delayed_neutron_source_fraction_p50"],
        "minimum_core_delayed_neutron_source_fraction_p05": metrics["minimum_core_delayed_neutron_source_fraction_p05"],
        "peak_corrosion_index_p95": metrics["peak_corrosion_index_p95"],
        "core_outlet_temperature_uncertainty_95_c": property_uncertainty["core_outlet_temperature_uncertainty_95_c"],
        "backend_report": payload["backend_report"],
        "runtime_performance": payload["runtime_performance"],
        "numerical_checks": payload["numerical_checks"],
        "ensemble_definition": payload.get("ensemble_definition", {}),
    }


def _device_label(backend_report: Mapping[str, Any]) -> str | None:
    """What the sweep ran on, as shown in reports, manifests and the browser."""
    name = (backend_report.get("details") or {}).get("device")
    count = len(backend_report.get("devices") or [])
    return f"{count} x {name}" if name and count > 1 else name


def _build_ensemble_definition(
    uncertainty_model: dict[str, float],
    *,
    scenario: dict[str, Any],
    seed: int,
    requested_samples: int,
) -> dict[str, Any]:
    parameter_metadata = {
        "event_reactivity_sigma_fraction": (
            "fraction",
            "normal multiplier on event reactivity amplitudes",
            "configured event reactivity stress spread",
        ),
        "flow_sigma_fraction": (
            "fraction",
            "normal multiplier on flow fractions",
            "property and flow-model screening uncertainty",
        ),
        "heat_sink_sigma_fraction": (
            "fraction",
            "normal multiplier on heat-sink fractions",
            "heat-transfer screening uncertainty",
        ),
        "cleanup_sigma_fraction": (
            "fraction",
            "normal multiplier on cleanup rates",
            "cleanup process screening uncertainty",
        ),
        "temperature_feedback_sigma_fraction": (
            "fraction",
            "normal multiplier on feedback coefficients",
            "reactivity-feedback sensitivity screen",
        ),
        "precursor_worth_sigma_fraction": (
            "fraction",
            "normal multiplier on precursor worth",
            "flowing-fuel precursor worth sensitivity",
        ),
        "xenon_worth_sigma_fraction": (
            "fraction",
            "normal multiplier on xenon worth",
            "poison-worth sensitivity screen",
        ),
        "sink_offset_sigma_c": ("C", "normal additive sink-temperature offset", "heat-sink scenario spread"),
        "redox_setpoint_sigma_ev": (
            "eV",
            "normal additive redox setpoint offset",
            "chemistry-control sensitivity screen",
        ),
        "impurity_ingress_sigma_fraction": (
            "fraction",
            "normal multiplier on impurity ingress",
            "chemistry ingress stress spread",
        ),
        "gas_stripping_sigma_fraction": (
            "fraction",
            "normal multiplier on gas stripping efficiency",
            "offgas/removal sensitivity screen",
        ),
    }
    varied_parameters = []
    for parameter, sigma in sorted(uncertainty_model.items()):
        units, distribution, basis = parameter_metadata.get(
            parameter,
            ("dimensionless", "independent normal perturbation", "configured screening spread"),
        )
        varied_parameters.append(
            {
                "parameter": parameter,
                "units": units,
                "distribution": distribution,
                "bounds": "clipped where required by physical fractional limits",
                "sigma": sigma,
                "physical_basis": basis,
            }
        )
    return {
        "ensemble_meaning": "stress_test_envelope",
        "uq_vs_stress_test": "stress-test/scenario envelope unless every distribution is source-backed and calibrated",
        "scenario_name": scenario.get("name"),
        "event_count": len(scenario_record(scenario).get("events", [])),
        "seed": seed,
        "requested_samples": requested_samples,
        "sampler": "pseudo_random_independent_normal",
        "correlation_assumptions": "independent perturbations; no cross-parameter covariance is modeled",
        "percentile_definitions": "p05/p50/p95 are empirical sample percentiles at each recorded time step",
        "varied_parameters": varied_parameters,
    }


def _resolve_uncertainty_model(
    transient_config: dict[str, Any],
    *,
    property_uncertainty: dict[str, Any] | None = None,
) -> dict[str, float]:
    ensemble = transient_config.get("ensemble", {})
    if not isinstance(ensemble, dict):
        ensemble = {}
    uncertainties = ensemble.get("uncertainties", {})
    if not isinstance(uncertainties, dict):
        uncertainties = {}
    property_uncertainty = property_uncertainty or {}
    flow_sigma = float(property_uncertainty.get("flow_uncertainty_95_fraction", 0.08)) / 1.96
    heat_transfer_sigma = float(property_uncertainty.get("heat_transfer_uncertainty_95_fraction", 0.09)) / 1.96
    return {
        "event_reactivity_sigma_fraction": float(uncertainties.get("event_reactivity_sigma_fraction", 0.12)),
        "flow_sigma_fraction": float(uncertainties.get("flow_sigma_fraction", max(0.08, flow_sigma))),
        "heat_sink_sigma_fraction": float(
            uncertainties.get("heat_sink_sigma_fraction", max(0.09, heat_transfer_sigma))
        ),
        "cleanup_sigma_fraction": float(uncertainties.get("cleanup_sigma_fraction", 0.12)),
        "temperature_feedback_sigma_fraction": float(uncertainties.get("temperature_feedback_sigma_fraction", 0.06)),
        "precursor_worth_sigma_fraction": float(uncertainties.get("precursor_worth_sigma_fraction", 0.08)),
        "xenon_worth_sigma_fraction": float(uncertainties.get("xenon_worth_sigma_fraction", 0.10)),
        "sink_offset_sigma_c": float(uncertainties.get("sink_offset_sigma_c", 4.0)),
        "redox_setpoint_sigma_ev": float(uncertainties.get("redox_setpoint_sigma_ev", 0.003)),
        "impurity_ingress_sigma_fraction": float(uncertainties.get("impurity_ingress_sigma_fraction", 0.18)),
        "gas_stripping_sigma_fraction": float(uncertainties.get("gas_stripping_sigma_fraction", 0.05)),
    }


def resolve_ensemble_backend(
    requested: str, *, devices: int | str, samples: int, steps: int, dtype: str, seed: int
) -> BackendSelection:
    """Pick the backend for an ensemble, recording what was asked for and why this one runs.

    ``steps`` are all the time steps that a backend without kernels of its own
    would launch one by one.
    """
    name = backend_for_device_request(requested, devices, dtype=dtype, seed=seed, candidates=ENSEMBLE_GPU_BACKENDS)
    selection = resolve_runtime_backend(name, samples=samples, steps=steps, dtype=dtype, seed=seed)
    if name == requested:
        return selection
    return replace(selection, requested=requested, reason=f"{devices} devices requested, which needs GPUs")


def _integrate_transient_ensemble(
    *,
    baseline: dict[str, Any],
    scenario: dict[str, Any],
    model_parameters: dict[str, Any],
    depletion: dict[str, Any],
    chemistry: dict[str, Any],
    samples: int,
    seed: int,
    uncertainty_model: dict[str, float],
    backend_name: str,
    dtype: str,
    devices: int | str = "auto",
) -> tuple[list[dict[str, Any]], dict[str, Any], str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    steps = round(float(scenario["duration_s"]) / float(scenario["time_step_s"]))
    selection = resolve_ensemble_backend(
        backend_name, devices=devices, samples=samples, steps=steps, dtype=dtype, seed=seed
    )
    if selection.selected == "python":
        reference_backend = create_array_backend("python", dtype=selection.dtype, seed=seed)
        return _integrate_transient_ensemble_reference(
            baseline=baseline,
            scenario=scenario,
            model_parameters=model_parameters,
            depletion=depletion,
            chemistry=chemistry,
            samples=samples,
            seed=seed,
            uncertainty_model=uncertainty_model,
            backend_report={
                **backend_report_for_selection(selection, seed=seed, backend=reference_backend),
                "devices": [{"index": 0, "name": reference_backend.device_label, "samples": samples}],
            },
        )
    if selection.selected not in ENSEMBLE_BACKENDS:
        raise BackendUnavailable(f"Backend {selection.selected} cannot run the vectorized transient sweep.")
    vector_backend = create_array_backend(selection.selected, dtype=selection.dtype, seed=seed)
    backends = select_ensemble_devices(
        vector_backend,
        samples=samples,
        trajectory_steps=samples * steps,
        devices=devices,
        dtype=selection.dtype,
        seed=seed,
    )
    # Refuse an ensemble that cannot fit before spending minutes discovering it.
    # Budget the segment count the integrator will actually allocate: the
    # two-region model collapses to a single segment regardless of how many the
    # case configures, so using the configured count would reject a run that fits.
    shares = split_samples(samples, len(backends))
    model = EnsembleModel(
        baseline=baseline,
        scenario=scenario,
        parameters=model_parameters,
        depletion=depletion,
        chemistry=chemistry,
        groups=list(model_parameters["delayed_neutron_precursor_groups"]),
        loop_segments=_effective_loop_segments(model_parameters, baseline),
    )
    budgets = [
        check_sweep_memory(backend, model, samples=share)
        if isinstance(backend, OpenCLDevice)
        else check_memory_budget(
            backend,
            samples=share,
            dtype=selection.dtype,
            groups=len(model.groups),
            loop_segments=len(model.loop_segments),
        )
        for backend, share in zip(backends, shares)
    ]
    return _integrate_transient_ensemble_vectorized(
        backends=backends,
        # Describe the instance we actually run on, rather than building a
        # second device context purely to write the report.
        backend_report={
            **backend_report_for_selection(selection, seed=seed, backend=vector_backend),
            "memory_budget": budgets[0],
            "devices": [
                {"index": backend.device_index, "name": backend.device_label, "samples": share}
                for backend, share in zip(backends, shares)
            ],
        },
        baseline=baseline,
        model=model,
        samples=samples,
        seed=seed,
        uncertainty_model=uncertainty_model,
    )


def _integrate_transient_ensemble_reference(
    *,
    baseline: dict[str, Any],
    scenario: dict[str, Any],
    model_parameters: dict[str, Any],
    depletion: dict[str, Any],
    chemistry: dict[str, Any],
    samples: int,
    seed: int,
    uncertainty_model: dict[str, float],
    backend_report: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    setup_start = time.perf_counter()
    backend = "python"
    perturbations = _build_perturbations(samples, seed, uncertainty_model)

    requested_dt = float(scenario["time_step_s"])
    duration_s = float(scenario["duration_s"])

    controls = {
        "reactivity_pcm": 0.0,
        "flow_fraction": 1.0,
        "heat_sink_fraction": 1.0,
        "cleanup_multiplier": 1.0,
        "sink_temp_offset_c": 0.0,
        "redox_setpoint_shift_ev": 0.0,
        "impurity_ingress_multiplier": 1.0,
        "gas_stripping_efficiency": float(chemistry["gas_stripping_efficiency"]),
    }

    power_fraction = [1.0 for _ in range(samples)]
    steady_fuel_temp_c = float(baseline["hot_leg_temp_c"])
    steady_graphite_temp_c = float(baseline["average_primary_temp_c"])
    steady_coolant_temp_c = float(baseline["average_primary_temp_c"])

    fuel_temp_c = [steady_fuel_temp_c for _ in range(samples)]
    graphite_temp_c = [steady_graphite_temp_c for _ in range(samples)]
    coolant_temp_c = [steady_coolant_temp_c for _ in range(samples)]
    xenon_fraction = [1.0 for _ in range(samples)]
    fissile_inventory_fraction = [float(depletion["initial_fissile_inventory_fraction"]) for _ in range(samples)]
    protactinium_inventory_fraction = [0.0 for _ in range(samples)]

    chemistry_baseline = baseline.get("chemistry", {})
    steady_redox_state_ev = float(chemistry_baseline.get("redox_state_ev", chemistry["initial_redox_state_ev"]))
    target_redox_state_ev = float(chemistry_baseline.get("target_redox_state_ev", chemistry["target_redox_state_ev"]))
    redox_state_ev = [steady_redox_state_ev for _ in range(samples)]
    impurity_fraction = [float(chemistry_baseline.get("impurity_fraction", 0.0)) for _ in range(samples)]
    corrosion_index = [float(chemistry_baseline.get("corrosion_index", 1.0)) for _ in range(samples)]

    temperature_feedback_scale = perturbations["temperature_feedback_scale"]
    precursor_worth_scale = perturbations["precursor_worth_scale"]
    xenon_worth_scale = perturbations["xenon_worth_scale"]
    event_reactivity_scale = perturbations["event_reactivity_scale"]
    flow_scale = perturbations["flow_scale"]
    heat_sink_scale = perturbations["heat_sink_scale"]
    cleanup_scale = perturbations["cleanup_scale"]
    sink_temp_bias_c = perturbations["sink_temp_bias_c"]
    redox_bias_ev = perturbations["redox_bias_ev"]
    impurity_ingress_scale = perturbations["impurity_ingress_scale"]
    gas_stripping_scale = perturbations["gas_stripping_scale"]

    precursor_groups = model_parameters["delayed_neutron_precursor_groups"]
    precursor_states: list[dict[str, Any]] = []
    initial_precursor_summaries: list[dict[str, float]] = []
    for index in range(samples):
        initial_flow_fraction = _clip_value(flow_scale[index], 0.05, 1.5)
        initial_cleanup_rate_s = _precursor_cleanup_rate_s(
            baseline=baseline,
            depletion=depletion,
            cleanup_multiplier=_clip_value(cleanup_scale[index], 0.0, 2.5),
        )
        state = build_initial_precursor_state(
            groups=precursor_groups,
            core_residence_time_s=float(baseline["core_residence_time_s"]) / initial_flow_fraction,
            loop_residence_time_s=float(baseline["loop_residence_time_s"]) / initial_flow_fraction,
            cleanup_rate_s=initial_cleanup_rate_s,
            transport_model=str(model_parameters["precursor_transport_model"]),
            loop_segments=baseline.get("precursor_loop_segments"),
        )
        precursor_states.append(state)
        initial_precursor_summaries.append(
            summarize_precursor_state(state, precursor_groups, steady_state=state["steady_state"])
        )
    baseline["initial_core_precursor_fraction"] = _round_float(
        sum(item["core_precursor_fraction"] for item in initial_precursor_summaries) / samples
    )
    baseline["initial_core_delayed_neutron_source_absolute_fraction"] = _round_float(
        sum(item["core_delayed_neutron_source_absolute_fraction"] for item in initial_precursor_summaries) / samples
    )
    baseline["initial_precursor_transport_loss_fraction"] = _round_float(
        sum(item["precursor_transport_loss_fraction"] for item in initial_precursor_summaries) / samples
    )
    baseline["delayed_neutron_precursor_groups"] = precursor_group_summary(
        precursor_states[0],
        precursor_groups,
    )
    baseline["precursor_loop_segment_summary"] = precursor_loop_segment_summary(
        precursor_states[0],
        precursor_groups,
    )
    core_delayed_neutron_source_fraction = [
        float(item["core_delayed_neutron_source_fraction"]) for item in initial_precursor_summaries
    ]

    fuel_temp_feedback_pcm_per_c = [
        float(model_parameters["fuel_temperature_feedback_pcm_per_c"]) * scale for scale in temperature_feedback_scale
    ]
    graphite_temp_feedback_pcm_per_c = [
        float(model_parameters["graphite_temperature_feedback_pcm_per_c"]) * scale
        for scale in temperature_feedback_scale
    ]
    coolant_temp_feedback_pcm_per_c = [
        float(model_parameters["coolant_temperature_feedback_pcm_per_c"]) * scale
        for scale in temperature_feedback_scale
    ]
    precursor_worth_pcm = [float(model_parameters["precursor_worth_pcm"]) * scale for scale in precursor_worth_scale]
    xenon_worth_pcm_per_fraction = [
        float(model_parameters["xenon_worth_pcm_per_fraction"]) * scale for scale in xenon_worth_scale
    ]

    history: list[dict[str, Any]] = []
    peak_power_fraction_max = 1.0
    peak_fuel_temperature_c_max = steady_fuel_temp_c
    peak_corrosion_index_max = float(chemistry_baseline.get("corrosion_index", 1.0))
    trajectory_health = _new_trajectory_health()

    # Timed from here so this matches the vectorized path, which also excludes
    # perturbation build and precursor initialization from elapsed_s.
    setup_elapsed_s = time.perf_counter() - setup_start
    grid = history_grid(scenario)
    recorded = set(grid.recorded.tolist())
    integrate_start = time.perf_counter()
    for step, (start_s, time_s, dt) in enumerate(transient_intervals(duration_s, requested_dt, scenario["events"])):
        dt_days = dt / 86400.0
        apply_events(controls, scenario["events"], start_s)

        effective_flow_fraction = [_clip_value(controls["flow_fraction"] * scale, 0.05, 1.5) for scale in flow_scale]
        effective_heat_sink_fraction = [
            _clip_value(controls["heat_sink_fraction"] * scale, 0.0, 1.5) for scale in heat_sink_scale
        ]
        cleanup_multiplier = [_clip_value(controls["cleanup_multiplier"] * scale, 0.0, 2.5) for scale in cleanup_scale]
        cleanup_rate_s = [
            float(baseline["cleanup_removal_efficiency"]) * multiplier / max(float(baseline["cleanup_turnover_s"]), 1.0)
            + float(depletion["volatile_removal_efficiency"]) / max(float(baseline["cleanup_turnover_s"]) * 6.0, 1.0)
            for multiplier in cleanup_multiplier
        ]
        gas_stripping_efficiency = [
            _clip_value(controls["gas_stripping_efficiency"] * scale, 0.0, 1.0) for scale in gas_stripping_scale
        ]

        if dt > 0.0:
            thermal_load_ratio = [
                power_fraction[index]
                / max(effective_flow_fraction[index] * max(effective_heat_sink_fraction[index], 0.15), 0.05)
                for index in range(samples)
            ]
            fuel_target_c = [
                steady_fuel_temp_c
                + (thermal_load_ratio[index] - 1.0) * float(baseline["steady_state_delta_t_c"]) * 0.7
                + (controls["sink_temp_offset_c"] + sink_temp_bias_c[index]) * 0.25
                for index in range(samples)
            ]
            graphite_target_c = [
                steady_graphite_temp_c + (fuel_temp_c[index] - steady_fuel_temp_c) * 0.7 for index in range(samples)
            ]
            coolant_target_c = [
                steady_coolant_temp_c
                + (thermal_load_ratio[index] - 1.0) * float(baseline["steady_state_delta_t_c"]) * 0.45
                + (controls["sink_temp_offset_c"] + sink_temp_bias_c[index]) * 0.55
                for index in range(samples)
            ]

            fuel_temp_c = _first_order_step_array(
                fuel_temp_c,
                fuel_target_c,
                dt,
                float(model_parameters["fuel_temperature_response_time_s"]),
            )
            graphite_temp_c = _first_order_step_array(
                graphite_temp_c,
                graphite_target_c,
                dt,
                float(model_parameters["graphite_temperature_response_time_s"]),
            )
            coolant_temp_c = _first_order_step_array(
                coolant_temp_c,
                coolant_target_c,
                dt,
                float(model_parameters["coolant_temperature_response_time_s"]),
            )

            precursor_summaries: list[dict[str, float]] = []
            for index in range(samples):
                precursor_states[index] = step_precursor_state(
                    state=precursor_states[index],
                    groups=precursor_groups,
                    power_fraction=power_fraction[index],
                    flow_fraction=effective_flow_fraction[index],
                    dt_s=dt,
                    core_residence_time_s=float(baseline["core_residence_time_s"]),
                    loop_residence_time_s=float(baseline["loop_residence_time_s"]),
                    cleanup_rate_s=cleanup_rate_s[index],
                    transport_model=str(model_parameters["precursor_transport_model"]),
                    loop_segments=baseline.get("precursor_loop_segments"),
                )
                precursor_summaries.append(
                    summarize_precursor_state(
                        precursor_states[index],
                        precursor_groups,
                        steady_state=precursor_states[index]["steady_state"],
                    )
                )
            core_delayed_neutron_source_fraction = [
                float(item["core_delayed_neutron_source_fraction"]) for item in precursor_summaries
            ]

            xenon_target = [max(value, 0.0) for value in power_fraction]
            xenon_fraction = _first_order_step_array(
                xenon_fraction,
                xenon_target,
                dt,
                float(model_parameters["xenon_response_time_s"]),
            )
            xenon_fraction = [
                max(
                    xenon_fraction[index]
                    - cleanup_rate_s[index] * float(depletion["xenon_removal_fraction"]) * xenon_fraction[index] * dt,
                    0.0,
                )
                for index in range(samples)
            ]

            breeding_gain_fraction_per_day = float(depletion["breeding_gain_fraction_per_day"])
            fissile_burn_fraction_per_day_full_power = float(depletion["fissile_burn_fraction_per_day_full_power"])
            minor_actinide_sink_fraction_per_day = float(depletion["minor_actinide_sink_fraction_per_day"])
            protactinium_holdup_days = max(float(depletion["protactinium_holdup_days"]), 0.05)
            protactinium_target_fraction = [
                breeding_gain_fraction_per_day * protactinium_holdup_days * value for value in power_fraction
            ]
            protactinium_inventory_fraction = _first_order_step_array(
                protactinium_inventory_fraction,
                protactinium_target_fraction,
                dt,
                protactinium_holdup_days * 86400.0,
            )
            fissile_inventory_fraction = [
                _clip_value(
                    fissile_inventory_fraction[index]
                    + (
                        breeding_gain_fraction_per_day * max(1.0 - protactinium_inventory_fraction[index], 0.0)
                        - fissile_burn_fraction_per_day_full_power * power_fraction[index]
                        - minor_actinide_sink_fraction_per_day
                    )
                    * dt_days,
                    0.2,
                    1.5,
                )
                for index in range(samples)
            ]

            redox_target_ev = [
                target_redox_state_ev
                + controls["redox_setpoint_shift_ev"]
                + redox_bias_ev[index]
                + impurity_fraction[index] * 0.03
                for index in range(samples)
            ]
            redox_state_ev = _first_order_step_array(
                redox_state_ev,
                redox_target_ev,
                dt,
                max(float(chemistry["redox_control_time_days"]) * 86400.0, dt),
            )
            impurity_ingress_fraction_per_day = [
                float(chemistry["oxidant_ingress_fraction_per_day"])
                * _clip_value(controls["impurity_ingress_multiplier"] * scale, 0.0, 4.0)
                for scale in impurity_ingress_scale
            ]
            impurity_capture_rate_per_day = [
                (float(chemistry["impurity_capture_efficiency"]) + gas_stripping_efficiency[index])
                / max(float(baseline["fuel_cycle"].get("cleanup_turnover_days", 14.0)), 0.25)
                for index in range(samples)
            ]
            impurity_fraction = [
                _clip_value(
                    impurity_fraction[index]
                    + (
                        impurity_ingress_fraction_per_day[index]
                        - impurity_capture_rate_per_day[index] * impurity_fraction[index]
                    )
                    * dt_days,
                    0.0,
                    0.05,
                )
                for index in range(samples)
            ]
            corrosion_index = [
                max(
                    0.1,
                    1.0
                    + max(redox_state_ev[index] - target_redox_state_ev, 0.0)
                    * float(chemistry["corrosion_acceleration_per_ev"])
                    + impurity_fraction[index] * 400.0,
                )
                for index in range(samples)
            ]

        temperature_feedback_pcm = [
            fuel_temp_feedback_pcm_per_c[index] * (fuel_temp_c[index] - steady_fuel_temp_c)
            + graphite_temp_feedback_pcm_per_c[index] * (graphite_temp_c[index] - steady_graphite_temp_c)
            + coolant_temp_feedback_pcm_per_c[index] * (coolant_temp_c[index] - steady_coolant_temp_c)
            for index in range(samples)
        ]
        precursor_feedback_pcm = [
            precursor_worth_pcm[index] * (core_delayed_neutron_source_fraction[index] - 1.0) for index in range(samples)
        ]
        xenon_feedback_pcm = [
            xenon_worth_pcm_per_fraction[index] * (xenon_fraction[index] - 1.0) for index in range(samples)
        ]
        depletion_feedback_pcm = [
            float(model_parameters["depletion_reactivity_worth_pcm_per_fraction"])
            * (fissile_inventory_fraction[index] - 1.0)
            + float(model_parameters["protactinium_penalty_pcm_per_fraction"]) * protactinium_inventory_fraction[index]
            for index in range(samples)
        ]
        chemistry_feedback_pcm = [
            float(model_parameters["chemistry_redox_worth_pcm_per_ev"])
            * (redox_state_ev[index] - steady_redox_state_ev)
            + float(model_parameters["chemistry_impurity_worth_pcm_per_fraction"]) * impurity_fraction[index]
            for index in range(samples)
        ]
        control_reactivity_pcm = [
            controls["reactivity_pcm"] * event_reactivity_scale[index] for index in range(samples)
        ]
        total_reactivity_pcm = [
            control_reactivity_pcm[index]
            + temperature_feedback_pcm[index]
            + precursor_feedback_pcm[index]
            + xenon_feedback_pcm[index]
            + depletion_feedback_pcm[index]
            + chemistry_feedback_pcm[index]
            for index in range(samples)
        ]
        power_target = [
            _clip_value(
                1.0
                + (total_reactivity_pcm[index] / max(float(model_parameters["reactivity_to_power_scale_pcm"]), 1.0)),
                0.02,
                float(model_parameters["max_power_fraction"]),
            )
            for index in range(samples)
        ]
        power_fraction = _first_order_step_array(
            power_fraction,
            power_target,
            dt,
            float(model_parameters["power_response_time_s"]),
        )

        prior_reactivity = controls["reactivity_pcm"]
        apply_events(controls, scenario["events"], time_s)
        total_reactivity_pcm = [
            value + (controls["reactivity_pcm"] - prior_reactivity) * scale
            for value, scale in zip(total_reactivity_pcm, event_reactivity_scale)
        ]

        if step in recorded:
            power_band = _percentile_band(power_fraction)
            fuel_band = _percentile_band(fuel_temp_c)
            reactivity_band = _percentile_band(total_reactivity_pcm)
            corrosion_band = _percentile_band(corrosion_index)
            core_delayed_source_band = _percentile_band(core_delayed_neutron_source_fraction)
            history.append(
                {
                    "time_s": time_s,
                    "power_fraction_p05": _round_float(power_band[0]),
                    "power_fraction_p50": _round_float(power_band[1]),
                    "power_fraction_p95": _round_float(power_band[2]),
                    "fuel_temp_c_p05": _round_float(fuel_band[0]),
                    "fuel_temp_c_p50": _round_float(fuel_band[1]),
                    "fuel_temp_c_p95": _round_float(fuel_band[2]),
                    "total_reactivity_pcm_p05": _round_float(reactivity_band[0]),
                    "total_reactivity_pcm_p50": _round_float(reactivity_band[1]),
                    "total_reactivity_pcm_p95": _round_float(reactivity_band[2]),
                    "core_delayed_neutron_source_fraction_p05": _round_float(core_delayed_source_band[0]),
                    "core_delayed_neutron_source_fraction_p50": _round_float(core_delayed_source_band[1]),
                    "core_delayed_neutron_source_fraction_p95": _round_float(core_delayed_source_band[2]),
                    "corrosion_index_p05": _round_float(corrosion_band[0]),
                    "corrosion_index_p50": _round_float(corrosion_band[1]),
                    "corrosion_index_p95": _round_float(corrosion_band[2]),
                }
            )
            _observe_trajectory_history(trajectory_health, step=step, time_s=time_s, history_row=history[-1])

        peak_power_fraction_max = max(peak_power_fraction_max, max(power_fraction))
        peak_fuel_temperature_c_max = max(peak_fuel_temperature_c_max, max(fuel_temp_c))
        peak_corrosion_index_max = max(peak_corrosion_index_max, max(corrosion_index))
        _observe_trajectory_extrema(
            trajectory_health,
            power_min=min(power_fraction),
            power_max=max(power_fraction),
            temp_min=min(min(fuel_temp_c), min(graphite_temp_c), min(coolant_temp_c)),
            temp_max=max(max(fuel_temp_c), max(graphite_temp_c), max(coolant_temp_c)),
            fissile_min=min(fissile_inventory_fraction),
            protactinium_min=min(protactinium_inventory_fraction),
            corrosion_min=min(corrosion_index),
        )

    metrics = {
        "duration_s": duration_s,
        "time_step_s": requested_dt,
        "step_count": len(grid.times_s),
        "history_points": len(history),
        "event_count": len(scenario_record(scenario)["events"]),
        "samples": int(samples),
        "backend": backend,
        "peak_power_fraction_p95": _round_float(max(item["power_fraction_p95"] for item in history)),
        "peak_power_fraction_max": _round_float(peak_power_fraction_max),
        "final_power_fraction_p50": history[-1]["power_fraction_p50"],
        "final_power_fraction_p95": history[-1]["power_fraction_p95"],
        "peak_fuel_temperature_c_p95": _round_float(max(item["fuel_temp_c_p95"] for item in history)),
        "peak_fuel_temperature_c_max": _round_float(peak_fuel_temperature_c_max),
        "final_total_reactivity_pcm_p50": history[-1]["total_reactivity_pcm_p50"],
        "final_total_reactivity_pcm_p95": history[-1]["total_reactivity_pcm_p95"],
        "final_core_delayed_neutron_source_fraction_p50": history[-1]["core_delayed_neutron_source_fraction_p50"],
        "minimum_core_delayed_neutron_source_fraction_p05": _round_float(
            min(item["core_delayed_neutron_source_fraction_p05"] for item in history)
        ),
        "peak_corrosion_index_p95": _round_float(max(item["corrosion_index_p95"] for item in history)),
        "peak_corrosion_index_max": _round_float(peak_corrosion_index_max),
    }
    elapsed_s = time.perf_counter() - integrate_start
    runtime_performance = {
        "elapsed_s": _round_float(elapsed_s),
        "setup_s": _round_float(setup_elapsed_s),
        "sample_steps_per_s": _round_float(samples * len(grid.times_s) / max(elapsed_s, 1.0e-12)),
        "backend_memory_allocated_bytes": None,
        "backend_peak_memory_allocated_bytes": None,
    }
    numerical_checks = _reference_numerical_checks(
        metrics=metrics,
        trajectory_health=trajectory_health,
        precursor_states=precursor_states,
    )
    metrics["numerical_health"] = numerical_checks["status"]
    metrics["runtime_elapsed_s"] = runtime_performance["elapsed_s"]
    metrics["sample_steps_per_s"] = runtime_performance["sample_steps_per_s"]
    return history, metrics, backend, backend_report, runtime_performance, numerical_checks


def _integrate_transient_ensemble_vectorized(
    *,
    backends: list[Any],
    backend_report: dict[str, Any],
    baseline: dict[str, Any],
    model: EnsembleModel,
    samples: int,
    seed: int,
    uncertainty_model: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, Any], str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    for backend in backends:
        backend.reset_peak_memory_stats()
    integrate = integrate_sweep if isinstance(backends[0], OpenCLDevice) else integrate_ensemble
    grid = history_grid(model.scenario)
    trace = integrate(
        backends,
        model,
        _iter_vector_perturbations(samples, seed, uncertainty_model),
        samples=samples,
        recorded=None if len(grid.recorded) == len(grid.times_s) else grid.recorded,
    )
    _annotate_precursor_baseline(
        baseline,
        groups=model.groups,
        loop_segments=model.loop_segments,
        inventory=trace.inventory,
        samples=samples,
    )

    # The kernel carries deviations; the references go back on in float64.
    offsets = {
        "fuel": model.steady_fuel_temp_c,
        "graphite": model.steady_primary_temp_c,
        "coolant": model.steady_primary_temp_c,
        "fissile": model.initial_fissile_fraction,
    }
    bands = {name: trace.bands[:, index] + offsets.get(name, 0.0) for index, name in enumerate(RECORDED_FIELDS)}
    extrema = {
        name: values + offsets.get(name, 0.0)
        for names, block in ((RECORDED_FIELDS, trace.recorded_extrema), (SCREENED_FIELDS, trace.screened_extrema))
        for name, values in zip(names, block.swapaxes(0, 1))
    }
    history, trajectory_health = _vector_history(grid, bands)
    _observe_trajectory_extrema(
        trajectory_health,
        power_min=float(extrema["power"][:, 0].min()),
        power_max=float(extrema["power"][:, 1].max()),
        temp_min=float(np.min([extrema[name][:, 0].min() for name in ("fuel", "graphite", "coolant")])),
        temp_max=float(np.max([extrema[name][:, 1].max() for name in ("fuel", "graphite", "coolant")])),
        fissile_min=float(extrema["fissile"][:, 0].min()),
        protactinium_min=float(extrema["protactinium"][:, 0].min()),
        corrosion_min=float(extrema["corrosion"][:, 0].min()),
    )

    peaks = {name: float(extrema[name][:, 1].max()) for name in ("power", "fuel", "corrosion")}
    metrics = {
        "duration_s": float(model.scenario["duration_s"]),
        "time_step_s": float(model.scenario["time_step_s"]),
        "step_count": trace.steps,
        "history_points": len(history),
        "event_count": len(scenario_record(model.scenario)["events"]),
        "samples": int(samples),
        "backend": backends[0].name,
        "peak_power_fraction_p95": _round_float(max(item["power_fraction_p95"] for item in history)),
        "peak_power_fraction_max": _round_float(float(np.maximum(peaks["power"], 1.0))),
        "final_power_fraction_p50": history[-1]["power_fraction_p50"],
        "final_power_fraction_p95": history[-1]["power_fraction_p95"],
        "peak_fuel_temperature_c_p95": _round_float(max(item["fuel_temp_c_p95"] for item in history)),
        "peak_fuel_temperature_c_max": _round_float(float(np.maximum(peaks["fuel"], model.steady_fuel_temp_c))),
        "final_total_reactivity_pcm_p50": history[-1]["total_reactivity_pcm_p50"],
        "final_total_reactivity_pcm_p95": history[-1]["total_reactivity_pcm_p95"],
        "final_core_delayed_neutron_source_fraction_p50": history[-1]["core_delayed_neutron_source_fraction_p50"],
        "minimum_core_delayed_neutron_source_fraction_p05": _round_float(
            min(item["core_delayed_neutron_source_fraction_p05"] for item in history)
        ),
        "peak_corrosion_index_p95": _round_float(max(item["corrosion_index_p95"] for item in history)),
        "peak_corrosion_index_max": _round_float(float(np.maximum(peaks["corrosion"], model.initial_corrosion_index))),
    }
    runtime_performance = _vector_runtime_performance(trace, backends, samples=samples)
    checks = {
        "finite_metrics": all(
            math.isfinite(float(value)) for value in metrics.values() if isinstance(value, (int, float))
        ),
        "precursor_inventory_non_negative": trace.minimum_precursor_inventory >= -PRECURSOR_NON_NEGATIVE_TOLERANCE,
        "fissile_inventory_non_negative": trajectory_health["fissile_inventory_min"] >= 0.0,
        "protactinium_inventory_non_negative": trajectory_health["protactinium_inventory_min"] >= 0.0,
    }
    numerical_checks = _finalize_numerical_checks(checks, trajectory_health)
    metrics["numerical_health"] = numerical_checks["status"]
    metrics["runtime_elapsed_s"] = runtime_performance["elapsed_s"]
    metrics["sample_steps_per_s"] = runtime_performance["sample_steps_per_s"]
    return history, metrics, backends[0].name, backend_report, runtime_performance, numerical_checks


def _vector_runtime_performance(trace: EnsembleTrace, backends: list[Any], *, samples: int) -> dict[str, Any]:
    allocated = [backend.memory_allocated_bytes() for backend in backends]
    peak = [backend.max_memory_allocated_bytes() for backend in backends]
    return {
        "elapsed_s": _round_float(trace.integrate_s),
        "sampling_s": _round_float(trace.sampling_s),
        "setup_s": _round_float(trace.setup_s),
        "sample_steps_per_s": _round_float(samples * trace.steps / max(trace.integrate_s, 1.0e-12)),
        "device_count": len(trace.shard_samples),
        # Reads that stalled the host on a device. Grows with the number of
        # step blocks, never with the number of steps.
        "host_transfers": trace.host_transfers,
        # Per device: each one has its own budget to stay inside.
        "backend_memory_allocated_bytes": max((value for value in allocated if value is not None), default=None),
        # Peak is what a VRAM budget has to cover; current allocation
        # understates it by roughly 2x once transients are freed.
        "backend_peak_memory_allocated_bytes": max((value for value in peak if value is not None), default=None),
    }


#: History columns and the kernel field each one reports.
HISTORY_FIELDS = (
    ("power_fraction", "power"),
    ("fuel_temp_c", "fuel"),
    ("total_reactivity_pcm", "reactivity"),
    ("core_delayed_neutron_source_fraction", "delayed_source"),
    ("corrosion_index", "corrosion"),
)


def _vector_history(grid: HistoryGrid, bands: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    history = []
    health = _new_trajectory_health()
    for record, (step, time_s) in enumerate(zip(grid.recorded.tolist(), grid.recorded_times_s())):
        row: dict[str, Any] = {"time_s": time_s}
        for column, name in HISTORY_FIELDS:
            for suffix, value in zip(("p05", "p50", "p95"), bands[name][record]):
                row[f"{column}_{suffix}"] = _round_float(value)
        history.append(row)
        _observe_trajectory_history(health, step=step, time_s=time_s, history_row=row)
    return history, health


def _iter_vector_perturbations(samples: int, seed: int, uncertainty_model: dict[str, float]) -> Any:
    """The ensemble of :func:`_iter_perturbation_arrays`, as arrays.

    Same specification table, same random stream, same order: a vector run and
    a reference run with one seed integrate the same trajectories.
    """
    normals = iter_normal_blocks(seed, block_size=samples, blocks=len(PERTURBATION_SPECS))
    for (name, sigma_key, mean, lower, upper), values in zip(PERTURBATION_SPECS, normals):
        values = mean + values * uncertainty_model[sigma_key]
        yield name, np.clip(values, lower, upper) if math.isfinite(lower) or math.isfinite(upper) else values


def _annotate_precursor_baseline(
    baseline: dict[str, Any],
    *,
    groups: Sequence[Mapping[str, Any]],
    loop_segments: Sequence[Mapping[str, Any]],
    inventory: ShardInventory,
    samples: int,
) -> None:
    """Record the ensemble-mean steady precursor inventories in the baseline."""
    decay = np.array([float(group["decay_constant_s"]) for group in groups])
    nominal_production = max(sum(float(group["relative_yield_fraction"]) for group in groups), 1.0e-12)
    core_mean = inventory.core_by_group / samples
    segment_mean = inventory.segment_by_group / samples
    loop_mean = segment_mean.sum(axis=0)
    core_source = float(core_mean @ decay) / nominal_production
    baseline["initial_core_precursor_fraction"] = _round_float(inventory.core_fraction_sum / samples)
    baseline["initial_core_delayed_neutron_source_absolute_fraction"] = _round_float(core_source)
    # These inventories are initialized at steady state, so production balances
    # all decays plus cleanup. The complement includes removed precursors.
    baseline["initial_precursor_transport_loss_fraction"] = _round_float(1.0 - core_source)
    baseline["delayed_neutron_precursor_groups"] = [
        {
            "name": str(group["name"]),
            "decay_constant_s": _round_float(float(group["decay_constant_s"])),
            "yield_fraction": _round_float(float(group["yield_fraction"])),
            "relative_yield_fraction": _round_float(float(group["relative_yield_fraction"])),
            "core_inventory": _round_float(core),
            "loop_inventory": _round_float(loop),
            "core_inventory_fraction": _round_float(core / max(core + loop, 1.0e-12)),
        }
        for group, core, loop in zip(groups, core_mean.tolist(), loop_mean.tolist())
    ]
    segment_inventory = segment_mean.sum(axis=1)
    segment_source = segment_mean @ decay
    baseline["precursor_loop_segment_summary"] = [
        {
            "id": str(segment["id"]),
            "residence_fraction": _round_float(float(segment["residence_fraction"])),
            "cleanup_weight": _round_float(float(segment["cleanup_weight"])),
            "inventory": _round_float(held),
            "inventory_fraction": _round_float(held / max(float(segment_inventory.sum()), 1.0e-12)),
            "delayed_neutron_source": _round_float(source),
            "delayed_neutron_source_fraction": _round_float(source / max(float(segment_source.sum()), 1.0e-12)),
        }
        for segment, held, source in zip(loop_segments, segment_inventory.tolist(), segment_source.tolist())
    ]


#: Shared non-negativity tolerance. The vectorized path may run in float32 and
#: the reference in float64, but "did an inventory go negative" must mean the
#: same thing on both, or a parity comparison of the checks is meaningless.
PRECURSOR_NON_NEGATIVE_TOLERANCE = 1.0e-7
POWER_FRACTION_CEILING = 10.0
TEMPERATURE_CEILING_C = 2500.0


def _new_trajectory_health() -> dict[str, Any]:
    return {
        "power_fraction_min": math.inf,
        "power_fraction_max": -math.inf,
        "temperature_min_c": math.inf,
        "temperature_max_c": -math.inf,
        "fissile_inventory_min": math.inf,
        "protactinium_inventory_min": math.inf,
        "corrosion_index_min": math.inf,
        "non_finite_steps": [],
        "steps_observed": 0,
    }


def _observe_trajectory_history(
    health: dict[str, Any], *, step: int, time_s: float, history_row: dict[str, Any]
) -> None:
    """Screen every recorded step for a non-finite percentile band.

    The band values already crossed to the host this step, so this costs no
    extra synchronization. Per-sample extrema are tracked separately, on device.
    """
    health["steps_observed"] += 1
    if len(health["non_finite_steps"]) < 8 and not all(
        math.isfinite(float(value)) for value in history_row.values() if isinstance(value, (int, float))
    ):
        health["non_finite_steps"].append({"step": step, "time_s": time_s})


def _observe_trajectory_extrema(
    health: dict[str, Any],
    *,
    power_min: float,
    power_max: float,
    temp_min: float,
    temp_max: float,
    fissile_min: float,
    protactinium_min: float,
    corrosion_min: float,
) -> None:
    health["power_fraction_min"] = min(health["power_fraction_min"], power_min)
    health["power_fraction_max"] = max(health["power_fraction_max"], power_max)
    health["temperature_min_c"] = min(health["temperature_min_c"], temp_min)
    health["temperature_max_c"] = max(health["temperature_max_c"], temp_max)
    health["fissile_inventory_min"] = min(health["fissile_inventory_min"], fissile_min)
    health["protactinium_inventory_min"] = min(health["protactinium_inventory_min"], protactinium_min)
    health["corrosion_index_min"] = min(health["corrosion_index_min"], corrosion_min)


def _trajectory_checks(health: dict[str, Any]) -> dict[str, bool]:
    observed = health["steps_observed"] > 0
    return {
        "history_finite_at_every_step": not health["non_finite_steps"],
        "power_fraction_bounded_over_trajectory": observed
        and health["power_fraction_min"] >= 0.0
        and health["power_fraction_max"] <= POWER_FRACTION_CEILING,
        "temperatures_bounded_over_trajectory": observed
        and health["temperature_min_c"] > 0.0
        and health["temperature_max_c"] < TEMPERATURE_CEILING_C,
        "corrosion_index_positive_over_trajectory": observed and health["corrosion_index_min"] > 0.0,
    }


def _finalize_numerical_checks(
    checks: dict[str, bool], health: dict[str, Any], *, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    resolved = {**checks, **_trajectory_checks(health)}
    return {
        "status": "ok" if all(resolved.values()) else "failed",
        "checks": resolved,
        "failures": [key for key, value in resolved.items() if not value],
        "trajectory": {
            key: (None if value in (math.inf, -math.inf) else _round_float(value))
            if isinstance(value, float)
            else value
            for key, value in health.items()
        },
        **(extra or {}),
    }


def _reference_numerical_checks(
    *,
    metrics: dict[str, Any],
    trajectory_health: dict[str, Any],
    precursor_states: list[dict[str, Any]],
) -> dict[str, Any]:
    precursor_min = min(
        [
            *(float(value) for state in precursor_states for value in state["core_inventories"]),
            *(
                float(value)
                for state in precursor_states
                for group in state["loop_segment_inventories"]
                for value in group
            ),
        ]
    )
    checks = {
        "finite_metrics": all(
            math.isfinite(float(value)) for value in metrics.values() if isinstance(value, (int, float))
        ),
        "precursor_inventory_non_negative": precursor_min >= -PRECURSOR_NON_NEGATIVE_TOLERANCE,
        "fissile_inventory_non_negative": trajectory_health["fissile_inventory_min"] >= 0.0,
        "protactinium_inventory_non_negative": trajectory_health["protactinium_inventory_min"] >= 0.0,
    }
    return _finalize_numerical_checks(checks, trajectory_health)


#: The ensemble parameters, in the exact order they consume the RNG stream.
#: Both the reference path and the vector path walk this list, so the two
#: always draw the identical ensemble for a given seed. Order is load-bearing:
#: changing it changes every result.
PERTURBATION_SPECS: tuple[tuple[str, str, float, float, float], ...] = (
    ("event_reactivity_scale", "event_reactivity_sigma_fraction", 1.0, 0.55, 1.55),
    ("flow_scale", "flow_sigma_fraction", 1.0, 0.65, 1.45),
    ("heat_sink_scale", "heat_sink_sigma_fraction", 1.0, 0.6, 1.45),
    ("cleanup_scale", "cleanup_sigma_fraction", 1.0, 0.6, 1.6),
    ("temperature_feedback_scale", "temperature_feedback_sigma_fraction", 1.0, 0.8, 1.2),
    ("precursor_worth_scale", "precursor_worth_sigma_fraction", 1.0, 0.75, 1.25),
    ("xenon_worth_scale", "xenon_worth_sigma_fraction", 1.0, 0.7, 1.3),
    ("sink_temp_bias_c", "sink_offset_sigma_c", 0.0, -math.inf, math.inf),
    ("redox_bias_ev", "redox_setpoint_sigma_ev", 0.0, -math.inf, math.inf),
    ("impurity_ingress_scale", "impurity_ingress_sigma_fraction", 1.0, 0.5, 1.8),
    ("gas_stripping_scale", "gas_stripping_sigma_fraction", 1.0, 0.85, 1.15),
)


def _iter_perturbation_arrays(samples: int, seed: int, uncertainty_model: dict[str, float]) -> Any:
    """Yield ``(name, values)`` one parameter at a time, in RNG order.

    Streaming keeps only one parameter's worth of samples alive at a time
    instead of all eleven, which matters at large ensembles.
    """
    rng = random.Random(seed)
    for name, sigma_key, mean, lower, upper in PERTURBATION_SPECS:
        sigma = uncertainty_model[sigma_key]
        yield name, [_clip_value(float(rng.gauss(mean, sigma)), lower, upper) for _ in range(samples)]


def _build_perturbations(samples: int, seed: int, uncertainty_model: dict[str, float]) -> dict[str, list[float]]:
    return dict(_iter_perturbation_arrays(samples, seed, uncertainty_model))


def _first_order_step_array(
    current_value: list[float], target_value: list[float], dt: float, time_constant_s: float
) -> list[float]:
    tau = max(time_constant_s, dt)
    fraction = dt / tau
    return [
        current_value[index] + (target_value[index] - current_value[index]) * fraction
        for index in range(len(current_value))
    ]


def _clip_value(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


def _percentile_band(values: list[float]) -> tuple[float, float, float]:
    ordered = sorted(float(value) for value in values)
    return (
        _percentile(ordered, 0.05),
        _percentile(ordered, 0.50),
        _percentile(ordered, 0.95),
    )


def _percentile(ordered: list[float], quantile: float) -> float:
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    position = quantile * (len(ordered) - 1)
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return ordered[lower_index]
    fraction = position - lower_index
    return ordered[lower_index] + (ordered[upper_index] - ordered[lower_index]) * fraction
