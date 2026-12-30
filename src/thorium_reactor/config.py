from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from thorium_reactor.modeling import (
    CORE_MODEL_KINDS,
    FUEL_CYCLE_REPRESENTATIONS,
    MODEL_MATERIAL_REPRESENTATIONS,
)
from thorium_reactor.precursors import SUPPORTED_PRECURSOR_TRANSPORT_MODELS
from thorium_reactor.time_grid import EVENT_ALIASES, NOMINAL_CONTROLS, SHAPE_KEYS, event_shape, repeat_schedule

REQUIRED_CASE_KEYS = (
    "reactor",
    "materials",
    "geometry",
    "simulation",
    "reporting",
    "validation_targets",
)

SUPPORTED_PROPERTY_UNITS: dict[str, set[str]] = {
    "density": {"g/cm3", "kg/m3"},
    "cp": {"j/kg-k", "kj/kg-k"},
    "thermal_conductivity": {"w/m-k"},
    "dynamic_viscosity": {"pa-s"},
}
PROPERTY_MODEL_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "constant": ("value",),
    "linear": ("reference_value", "reference_temperature_c", "slope_per_c"),
    "arrhenius": ("pre_exponential", "activation_temperature_k"),
}
SUPPORTED_BOUNDARY_TYPES = {"reflective", "vacuum", "periodic", "transmission", "white"}
SUPPORTED_SOURCE_TYPES = {"point"}
SUPPORTED_REACTOR_MODES = {"historic_benchmark", "modern_test_reactor", "aspirational_breeder", "commercial_grid"}
SUPPORTED_PROPERTY_PROVIDERS = {
    "legacy_correlation",
    "evaluated_table",
    "thermochemical_equilibrium",
    "msd_tp",
    "msd_tp_redlich_kister",
}
SUPPORTED_DETERMINISTIC_NEUTRONICS_METHODS = {
    "diffusion",
    "diffusion_variant_a",
    "diffusion_variant_b",
    "sp3",
    "transport",
}
_TRANSIENT_CONTROLS = {*NOMINAL_CONTROLS, "gas_stripping_efficiency"}
_SCENARIO_KEYS = {"name", "duration_s", "time_step_s", "events", "schedule", "basis"}


class ConfigError(ValueError):
    """Raised when a case configuration is invalid."""


@dataclass(slots=True)
class CaseConfig:
    name: str
    path: Path
    data: dict[str, Any]

    @property
    def reactor(self) -> dict[str, Any]:
        return self.data["reactor"]

    @property
    def materials(self) -> dict[str, Any]:
        return self.data["materials"]

    @property
    def geometry(self) -> dict[str, Any]:
        return self.data["geometry"]

    @property
    def simulation(self) -> dict[str, Any]:
        return self.data["simulation"]

    @property
    def reporting(self) -> dict[str, Any]:
        return self.data["reporting"]

    @property
    def economics(self) -> dict[str, Any]:
        return self.data.get("economics", {})

    @property
    def project_schedule(self) -> dict[str, Any]:
        return self.data.get("project_schedule", {})

    @property
    def flow(self) -> dict[str, Any]:
        return self.data.get("flow", {})

    @property
    def model_representation(self) -> dict[str, Any]:
        return self.data.get("model_representation", {})

    @property
    def validation_targets(self) -> dict[str, Any]:
        return self.data["validation_targets"]

    @property
    def benchmark_file(self) -> Path | None:
        return resolve_benchmark_path(self.path.parents[3], self.data)


def load_case_config(path: Path) -> CaseConfig:
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, Mapping):
        raise ConfigError(f"Case config {path} must be a mapping.")

    missing = [key for key in REQUIRED_CASE_KEYS if key not in raw]
    if missing:
        raise ConfigError(f"Case config {path} is missing required keys: {', '.join(missing)}")
    _validate_case_schema(path, raw)

    name = raw.get("name") or path.parent.name
    return CaseConfig(name=name, path=path, data=dict(raw))


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_benchmark_path(repo_root: Path, data: Mapping[str, Any]) -> Path | None:
    reactor = data.get("reactor")
    if not isinstance(reactor, Mapping):
        return None
    raw_path = reactor.get("benchmark")
    if not raw_path:
        return None
    return (repo_root / str(raw_path)).resolve()


def _validate_case_schema(path: Path, raw: Mapping[str, Any]) -> None:
    _validate_finite_numbers(path, raw)
    _validate_material_properties(path, raw.get("materials"))
    _validate_reactor_settings(path, raw.get("reactor"))
    _validate_geometry_settings(path, raw.get("geometry"))
    _validate_simulation_settings(path, raw.get("simulation"))
    _validate_optional_transient_settings(path, raw.get("transient"))
    _validate_optional_depletion_settings(path, raw.get("depletion"))
    _validate_optional_transport_solver_settings(path, raw.get("transport_solver"))
    _validate_optional_depletion_solver_settings(path, raw.get("depletion_solver"))
    _validate_optional_uncertainty_sweep_settings(path, raw.get("uncertainty_sweep"))
    _validate_optional_chemistry_settings(path, raw.get("chemistry"))
    _validate_optional_properties_settings(path, raw.get("properties"))
    _validate_optional_property_uncertainty_settings(path, raw.get("property_uncertainty"))
    _validate_optional_tritium_settings(path, raw.get("tritium"))
    _validate_optional_graphite_lifetime_settings(path, raw.get("graphite_lifetime"))
    _validate_optional_loop_segments(path, raw.get("loop_segments"))
    _validate_validation_targets_settings(path, raw.get("validation_targets"))
    _validate_optional_flow_settings(path, raw.get("flow"))
    _validate_optional_model_representation(path, raw.get("model_representation"))
    _validate_optional_physics_core_settings(path, raw.get("physics_core"))
    _validate_optional_economics_settings(path, raw.get("economics"))
    _validate_optional_project_schedule_settings(path, raw.get("project_schedule"))
    reactor = raw.get("reactor", {})
    if isinstance(reactor, Mapping) and reactor.get("mode") == "commercial_grid":
        if raw.get("economics") is None:
            raise ConfigError(f"Case config {path} reactor.mode 'commercial_grid' requires economics.")
        if raw.get("project_schedule") is None:
            raise ConfigError(f"Case config {path} reactor.mode 'commercial_grid' requires project_schedule.")


def _validate_reactor_settings(path: Path, reactor: Any) -> None:
    if not isinstance(reactor, Mapping):
        raise ConfigError(f"Case config {path} has invalid 'reactor'; expected a mapping.")
    mode = reactor.get("mode")
    if mode is not None and mode not in SUPPORTED_REACTOR_MODES:
        supported = ", ".join(sorted(SUPPORTED_REACTOR_MODES))
        raise ConfigError(f"Case config {path} reactor.mode '{mode}' is unsupported. Supported values: {supported}.")
    if mode == "commercial_grid":
        characteristics = reactor.get("characteristics")
        if not isinstance(characteristics, Mapping):
            raise ConfigError(f"Case config {path} reactor.mode 'commercial_grid' requires reactor.characteristics.")
        for field_name in ("net_electric_power_mwe", "thermal_power_mwth", "module_count"):
            if field_name not in characteristics:
                raise ConfigError(
                    f"Case config {path} reactor.characteristics.{field_name} is required for commercial_grid cases."
                )
        _require_number(
            path, "reactor.characteristics.net_electric_power_mwe", characteristics["net_electric_power_mwe"]
        )
        _require_number(path, "reactor.characteristics.thermal_power_mwth", characteristics["thermal_power_mwth"])
        _require_positive_int(path, "reactor.characteristics.module_count", characteristics["module_count"])


def _validate_material_properties(path: Path, materials: Any) -> None:
    if not isinstance(materials, Mapping):
        raise ConfigError(f"Case config {path} has invalid 'materials'; expected a mapping.")
    for material_name, material_spec in materials.items():
        if not isinstance(material_spec, Mapping):
            raise ConfigError(f"Case config {path} material '{material_name}' must be a mapping.")
        for quantity, supported_units in SUPPORTED_PROPERTY_UNITS.items():
            property_spec = material_spec.get(quantity)
            if property_spec is None:
                continue
            if not isinstance(property_spec, Mapping):
                raise ConfigError(
                    f"Case config {path} material '{material_name}' property '{quantity}' must be a mapping."
                )
            units = property_spec.get("units")
            if units not in supported_units:
                supported = ", ".join(sorted(supported_units))
                raise ConfigError(
                    f"Case config {path} material '{material_name}' property '{quantity}' has unsupported units "
                    f"'{units}'. Supported units: {supported}."
                )
            provider = str(property_spec.get("provider", "legacy_correlation"))
            if provider not in SUPPORTED_PROPERTY_PROVIDERS:
                supported = ", ".join(sorted(SUPPORTED_PROPERTY_PROVIDERS))
                raise ConfigError(
                    f"Case config {path} material '{material_name}' property '{quantity}' has unsupported provider "
                    f"'{provider}'. Supported values: {supported}."
                )
            if provider == "evaluated_table":
                temperatures = property_spec.get("temperatures_c")
                values = property_spec.get("values")
                if "table_path" not in property_spec and (
                    not isinstance(temperatures, list)
                    or not isinstance(values, list)
                    or len(temperatures) != len(values)
                    or len(temperatures) < 2
                ):
                    raise ConfigError(
                        f"Case config {path} material '{material_name}' property '{quantity}' must provide either "
                        "table_path or matching temperatures_c and values arrays with at least two points."
                    )
                continue
            if provider == "thermochemical_equilibrium":
                if not any(field in property_spec for field in ("fallback_value", "reference_value", "value")):
                    raise ConfigError(
                        f"Case config {path} material '{material_name}' property '{quantity}' must declare "
                        "fallback_value, reference_value, or value for thermochemical_equilibrium mode."
                    )
                continue
            if provider in {"msd_tp", "msd_tp_redlich_kister"}:
                if not str(property_spec.get("formula", "")).strip():
                    raise ConfigError(
                        f"Case config {path} material '{material_name}' property '{quantity}' using {provider} "
                        "must declare formula."
                    )
                if "-" in str(property_spec.get("formula", "")) and "composition" not in property_spec:
                    raise ConfigError(
                        f"Case config {path} material '{material_name}' property '{quantity}' using {provider} "
                        "must declare composition for mixtures."
                    )
                if provider == "msd_tp_redlich_kister" and quantity not in {"density", "dynamic_viscosity"}:
                    raise ConfigError(
                        f"Case config {path} material '{material_name}' property '{quantity}' cannot use "
                        "msd_tp_redlich_kister; only density and dynamic_viscosity are supported."
                    )
                continue

            model = str(property_spec.get("model", "constant"))
            required_fields = PROPERTY_MODEL_REQUIRED_FIELDS.get(model)
            if required_fields is None:
                supported_models = ", ".join(sorted(PROPERTY_MODEL_REQUIRED_FIELDS))
                raise ConfigError(
                    f"Case config {path} material '{material_name}' property '{quantity}' has unsupported model "
                    f"'{model}'. Supported models: {supported_models}."
                )
            missing_fields = [field for field in required_fields if field not in property_spec]
            if missing_fields:
                raise ConfigError(
                    f"Case config {path} material '{material_name}' property '{quantity}' is missing required "
                    f"fields for model '{model}': {', '.join(missing_fields)}."
                )


def _validate_geometry_settings(path: Path, geometry: Any) -> None:
    if not isinstance(geometry, Mapping):
        raise ConfigError(f"Case config {path} has invalid 'geometry'; expected a mapping.")
    boundary = geometry.get("boundary", "reflective")
    if boundary not in SUPPORTED_BOUNDARY_TYPES:
        supported = ", ".join(sorted(SUPPORTED_BOUNDARY_TYPES))
        raise ConfigError(
            f"Case config {path} geometry.boundary '{boundary}' is unsupported. Supported values: {supported}."
        )
    axial_boundary = geometry.get("axial_boundary")
    if axial_boundary is not None and axial_boundary not in SUPPORTED_BOUNDARY_TYPES:
        supported = ", ".join(sorted(SUPPORTED_BOUNDARY_TYPES))
        raise ConfigError(
            f"Case config {path} geometry.axial_boundary '{axial_boundary}' is unsupported. Supported values: {supported}."
        )


def _validate_simulation_settings(path: Path, simulation: Any) -> None:
    if not isinstance(simulation, Mapping):
        raise ConfigError(f"Case config {path} has invalid 'simulation'; expected a mapping.")
    _require_positive_int(path, "simulation.particles", simulation.get("particles"))
    batches = _require_positive_int(path, "simulation.batches", simulation.get("batches"))
    inactive = _require_non_negative_int(path, "simulation.inactive", simulation.get("inactive", 0))
    if inactive >= batches:
        raise ConfigError(
            f"Case config {path} must keep simulation.inactive ({inactive}) below simulation.batches ({batches})."
        )
    source = simulation.get("source", {"type": "point", "parameters": [0.0, 0.0, 0.0]})
    if not isinstance(source, Mapping):
        raise ConfigError(f"Case config {path} simulation.source must be a mapping.")
    source_type = source.get("type", "point")
    if source_type not in SUPPORTED_SOURCE_TYPES:
        supported = ", ".join(sorted(SUPPORTED_SOURCE_TYPES))
        raise ConfigError(
            f"Case config {path} simulation.source.type '{source_type}' is unsupported. Supported values: {supported}."
        )
    if source_type == "point":
        parameters = source.get("parameters", [])
        if not isinstance(parameters, list) or len(parameters) != 3:
            raise ConfigError(
                f"Case config {path} simulation.source.parameters must contain exactly three coordinates for a point source."
            )
    tallies = simulation.get("tallies", [])
    if tallies is None:
        tallies = []
    if not isinstance(tallies, list):
        raise ConfigError(f"Case config {path} simulation.tallies must be a list when provided.")
    for index, tally in enumerate(tallies, start=1):
        if not isinstance(tally, Mapping):
            raise ConfigError(f"Case config {path} simulation.tallies[{index}] must be a mapping.")
        if not tally.get("cell"):
            raise ConfigError(f"Case config {path} simulation.tallies[{index}] must declare a target cell.")
        scores = tally.get("scores")
        if not isinstance(scores, list) or not scores:
            raise ConfigError(f"Case config {path} simulation.tallies[{index}] must declare at least one score.")


def _require_positive_int(path: Path, field_name: str, value: Any) -> int:
    parsed = _coerce_int(path, field_name, value)
    if parsed <= 0:
        raise ConfigError(f"Case config {path} field '{field_name}' must be a positive integer.")
    return parsed


def _require_non_negative_int(path: Path, field_name: str, value: Any) -> int:
    parsed = _coerce_int(path, field_name, value)
    if parsed < 0:
        raise ConfigError(f"Case config {path} field '{field_name}' must be a non-negative integer.")
    return parsed


def _coerce_int(path: Path, field_name: str, value: Any) -> int:
    if isinstance(value, bool) or value is None:
        raise ConfigError(f"Case config {path} field '{field_name}' must be an integer.")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ConfigError(f"Case config {path} field '{field_name}' must be an integer.")


def _validate_optional_transient_settings(path: Path, transient: Any) -> None:
    if transient is None:
        return
    if not isinstance(transient, Mapping):
        raise ConfigError(f"Case config {path} optional 'transient' section must be a mapping.")
    _validate_transient_timing(path, transient, "transient")
    if "schedule" in transient:
        raise ConfigError(f"Case config {path} transient.schedule must be part of a scenario in transient.scenarios.")
    _validate_transient_events(
        path, transient.get("events", []), "transient.events", transient.get("duration_s", 120.0)
    )
    _require_known_ramp_starts(path, {"events": transient.get("events", [])}, "transient.events")
    for field_name in (
        "duration_s",
        "time_step_s",
        "power_response_time_s",
        "fuel_temperature_response_time_s",
        "graphite_temperature_response_time_s",
        "coolant_temperature_response_time_s",
        "precursor_inventory_response_time_s",
        "precursor_transport_response_time_s",
        "xenon_response_time_s",
        "reactivity_to_power_scale_pcm",
        "fuel_temperature_feedback_pcm_per_c",
        "graphite_temperature_feedback_pcm_per_c",
        "coolant_temperature_feedback_pcm_per_c",
        "precursor_worth_pcm",
        "xenon_worth_pcm_per_fraction",
        "max_power_fraction",
    ):
        if field_name in transient:
            value = _require_number(path, f"transient.{field_name}", transient[field_name])
            if (
                field_name.endswith("response_time_s")
                or field_name in {"reactivity_to_power_scale_pcm", "max_power_fraction"}
            ) and value <= 0:
                raise ConfigError(f"Case config {path} transient.{field_name} must be positive.")
    precursor_groups = transient.get("delayed_neutron_precursor_groups")
    precursor_transport_model = transient.get("precursor_transport_model")
    if precursor_transport_model is not None and precursor_transport_model not in SUPPORTED_PRECURSOR_TRANSPORT_MODELS:
        supported = ", ".join(sorted(SUPPORTED_PRECURSOR_TRANSPORT_MODELS))
        raise ConfigError(
            f"Case config {path} transient.precursor_transport_model '{precursor_transport_model}' is unsupported. "
            f"Supported values: {supported}."
        )
    if precursor_groups is not None:
        if not isinstance(precursor_groups, list):
            raise ConfigError(f"Case config {path} transient.delayed_neutron_precursor_groups must be a list.")
        if not precursor_groups:
            raise ConfigError(
                f"Case config {path} transient.delayed_neutron_precursor_groups must contain at least one group."
            )
        total_yield = 0.0
        for index, group in enumerate(precursor_groups, start=1):
            if not isinstance(group, Mapping):
                raise ConfigError(
                    f"Case config {path} transient.delayed_neutron_precursor_groups[{index}] must be a mapping."
                )
            decay_constant = _require_number(
                path,
                f"transient.delayed_neutron_precursor_groups[{index}].decay_constant_s",
                group.get("decay_constant_s"),
            )
            if decay_constant <= 0.0:
                raise ConfigError(
                    f"Case config {path} field "
                    f"'transient.delayed_neutron_precursor_groups[{index}].decay_constant_s' must be positive."
                )
            yield_fraction = _require_number(
                path,
                f"transient.delayed_neutron_precursor_groups[{index}].yield_fraction",
                group.get("yield_fraction"),
            )
            if yield_fraction < 0.0:
                raise ConfigError(
                    f"Case config {path} field "
                    f"'transient.delayed_neutron_precursor_groups[{index}].yield_fraction' must be non-negative."
                )
            total_yield += yield_fraction
        if total_yield <= 0.0:
            raise ConfigError(
                f"Case config {path} transient.delayed_neutron_precursor_groups total yield_fraction must be positive."
            )
    scenarios = transient.get("scenarios")
    if scenarios is not None:
        if not isinstance(scenarios, list):
            raise ConfigError(f"Case config {path} transient.scenarios must be a list.")
        names: set[str] = set()
        for index, scenario in enumerate(scenarios, start=1):
            if not isinstance(scenario, Mapping):
                raise ConfigError(f"Case config {path} transient.scenarios[{index}] must be a mapping.")
            name = scenario.get("name")
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ConfigError(f"Case config {path} transient.scenarios[{index}].name must be nonempty and unique.")
            names.add(name)
            _reject_unknown_keys(path, scenario, f"transient.scenarios[{index}]", _SCENARIO_KEYS)
            basis = scenario.get("basis", "none given")
            if not isinstance(basis, str) or not basis.strip():
                raise ConfigError(f"Case config {path} transient.scenarios[{index}].basis must be a nonempty string.")
            timing = {**transient, **scenario}
            _validate_transient_timing(path, timing, f"transient.scenarios[{index}]")
            duration = timing.get("duration_s", 120.0)
            _validate_transient_events(
                path, scenario.get("events", []), f"transient.scenarios[{index}].events", duration
            )
            if "schedule" in scenario:
                _validate_transient_schedule(
                    path, scenario["schedule"], f"transient.scenarios[{index}].schedule", duration
                )
            _require_known_ramp_starts(path, scenario, f"transient.scenarios[{index}]")


def validate_transient_scenario(transient: Mapping[str, Any], name: str | None) -> None:
    """An explicit scenario selection must never become an implicit hold experiment."""
    if name is None:
        return
    scenarios = transient.get("scenarios") or []
    available = (
        [str(item["name"]) for item in scenarios]
        if scenarios
        else [str(transient.get("default_name", "steady_state_hold"))]
    )
    if name not in available:
        raise ConfigError(f"Unknown transient scenario {name!r}. Available scenarios: {', '.join(available)}.")


def _validate_transient_timing(path: Path, settings: Mapping[str, Any], prefix: str) -> None:
    duration = _require_number(path, f"{prefix}.duration_s", settings.get("duration_s", 120.0))
    step = _require_number(path, f"{prefix}.time_step_s", settings.get("time_step_s", 1.0))
    if step < 0.05:
        raise ConfigError(
            f"Case config {path} {prefix}.time_step_s must be at least 0.05 seconds (the supported minimum)."
        )
    if duration <= 0:
        raise ConfigError(f"Case config {path} {prefix}.duration_s must be positive.")


def _validate_transient_events(path: Path, events: Any, prefix: str, end: float, *, limit: str = "duration_s") -> None:
    """Check a list of events that has to fit into ``[0, end]``, a span the case calls ``limit``."""
    if not isinstance(events, list):
        raise ConfigError(f"Case config {path} {prefix} must be a list.")
    for index, event in enumerate(events, start=1):
        field = f"{prefix}[{index}]"
        if not isinstance(event, Mapping):
            raise ConfigError(f"Case config {path} {field} must be a mapping.")
        time = _require_number(path, f"{field}.time_s", event.get("time_s", 0.0))
        if not 0 <= time <= end:
            raise ConfigError(f"Case config {path} {field}.time_s must be within [0, {limit}].")
        moved = [key for key in event if key != "time_s" and key not in SHAPE_KEYS]
        for key in moved:
            control = EVENT_ALIASES.get(key, key)
            if control not in _TRANSIENT_CONTROLS:
                supported = ", ".join(sorted({*_TRANSIENT_CONTROLS, *EVENT_ALIASES, *SHAPE_KEYS}))
                raise ConfigError(f"Case config {path} {field}.{key} is not an event key. Supported keys: {supported}.")
            value = _require_number(path, f"{field}.{key}", event[key])
            if control.endswith(("_fraction", "_multiplier")) and value < 0:
                raise ConfigError(f"Case config {path} {field}.{key} must be non-negative.")
            if control == "gas_stripping_efficiency" and not 0 <= value <= 1:
                raise ConfigError(f"Case config {path} {field}.{key} must be within [0, 1].")
        shapes = [key for key in SHAPE_KEYS if key in event]
        if len(shapes) > 1:
            raise ConfigError(f"Case config {path} {field} must have only one of {', '.join(shapes)}.")
        for key in shapes:
            if _require_number(path, f"{field}.{key}", event[key]) <= 0:
                raise ConfigError(f"Case config {path} {field}.{key} must be positive.")
            if not moved:
                raise ConfigError(f"Case config {path} {field}.{key} needs a control to move.")
        # The slack absorbs the rounding of the sum, as in 0.1 + 0.2 > 0.3.
        if "ramp_s" in event and time + event["ramp_s"] > end * (1 + 1e-12):
            raise ConfigError(f"Case config {path} {field}.ramp_s must end by {limit}.")


def _validate_transient_schedule(path: Path, schedule: Any, prefix: str, duration: float) -> None:
    if not isinstance(schedule, Mapping):
        raise ConfigError(f"Case config {path} {prefix} must be a mapping.")
    _reject_unknown_keys(path, schedule, prefix, {"start_s", "period_s", "cycles", "events"})
    start = _require_number(path, f"{prefix}.start_s", schedule.get("start_s", 0.0))
    period = _require_number(path, f"{prefix}.period_s", schedule.get("period_s"))
    cycles = _require_positive_int(path, f"{prefix}.cycles", schedule.get("cycles"))
    if start < 0:
        raise ConfigError(f"Case config {path} {prefix}.start_s must be non-negative.")
    if period <= 0:
        raise ConfigError(f"Case config {path} {prefix}.period_s must be positive.")
    if start + cycles * period > duration * (1 + 1e-12):
        raise ConfigError(f"Case config {path} {prefix} must end by duration_s.")
    events = schedule.get("events")
    if not events:
        raise ConfigError(f"Case config {path} {prefix}.events must not be empty.")
    # Each event, and each ramp, has to fit into one period: cycles must not overlap.
    _validate_transient_events(path, events, f"{prefix}.events", period, limit="period_s")
    if any(event.get("time_s", 0.0) >= period for event in events):
        raise ConfigError(f"Case config {path} {prefix}.events must start before period_s.")


def _require_known_ramp_starts(path: Path, scenario: Mapping[str, Any], prefix: str) -> None:
    """Only ``gas_stripping_efficiency`` can fail: its nominal value is not known to a scenario."""
    events = [
        *(scenario.get("events") or []),
        *(repeat_schedule(scenario["schedule"]) if "schedule" in scenario else []),
    ]
    known = set(NOMINAL_CONTROLS)
    for event in sorted(events, key=lambda item: item.get("time_s", 0.0)):
        controls = {EVENT_ALIASES.get(key, key) for key in event if key != "time_s" and key not in SHAPE_KEYS}
        if event_shape(event) and controls - known:
            raise ConfigError(
                f"Case config {path} {prefix} ramps {', '.join(controls - known)} without an earlier event that sets "
                "the value to start from."
            )
        known |= controls


def _reject_unknown_keys(path: Path, mapping: Mapping[str, Any], prefix: str, known: set[str]) -> None:
    unknown = sorted(str(key) for key in mapping.keys() - known)
    if unknown:
        raise ConfigError(
            f"Case config {path} {prefix} has unknown keys: {', '.join(unknown)}. "
            f"Supported keys: {', '.join(sorted(known))}."
        )


def _validate_finite_numbers(path: Path, value: Any, field: str = "case") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ConfigError(f"Case config {path} field '{field}' must be finite.")
    if isinstance(value, Mapping):
        for key, child in value.items():
            _validate_finite_numbers(path, child, f"{field}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _validate_finite_numbers(path, child, f"{field}[{index}]")


def _validate_optional_depletion_settings(path: Path, depletion: Any) -> None:
    if depletion is None:
        return
    if not isinstance(depletion, Mapping):
        raise ConfigError(f"Case config {path} optional 'depletion' section must be a mapping.")
    for field_name in (
        "volatile_removal_efficiency",
        "xenon_removal_fraction",
        "protactinium_holdup_days",
        "initial_fissile_inventory_fraction",
        "fissile_burn_fraction_per_day_full_power",
        "breeding_gain_fraction_per_day",
        "minor_actinide_sink_fraction_per_day",
    ):
        if field_name in depletion:
            _require_number(path, f"depletion.{field_name}", depletion[field_name])
    native_matrix = depletion.get("native_matrix")
    if native_matrix is not None:
        _validate_depletion_solver_mapping(path, native_matrix, "depletion.native_matrix")


def _validate_optional_transport_solver_settings(path: Path, transport_solver: Any) -> None:
    if transport_solver is None:
        return
    if not isinstance(transport_solver, Mapping):
        raise ConfigError(f"Case config {path} optional 'transport_solver' section must be a mapping.")
    mesh = transport_solver.get("mesh", "rz_structured")
    if mesh != "rz_structured":
        raise ConfigError(
            f"Case config {path} transport_solver.mesh '{mesh}' is unsupported. Supported value: rz_structured."
        )
    for field_name in ("radial_cells", "axial_cells"):
        if field_name in transport_solver:
            _require_positive_int(path, f"transport_solver.{field_name}", transport_solver[field_name])
    if "polynomial_order" in transport_solver:
        polynomial_order = _require_non_negative_int(
            path, "transport_solver.polynomial_order", transport_solver["polynomial_order"]
        )
        if polynomial_order != 0:
            raise ConfigError(
                f"Case config {path} transport_solver.polynomial_order must be 0 for cell-average finite-volume transport (higher-order DG is not implemented)."
            )
    for field_name in (
        "duration_s",
        "time_step_s",
        "cfl",
        "velocity_z_m_s",
        "flow_fraction",
        "diffusion_coefficient_m2_s",
        "cleanup_rate_s",
        "positivity_floor",
        "balance_tolerance",
    ):
        if field_name in transport_solver:
            value = _require_number(path, f"transport_solver.{field_name}", transport_solver[field_name])
            if field_name in {"duration_s", "time_step_s", "cfl", "balance_tolerance"} and value <= 0.0:
                raise ConfigError(f"Case config {path} field 'transport_solver.{field_name}' must be positive.")
            if field_name == "cfl" and value > 1:
                raise ConfigError(f"Case config {path} transport_solver.cfl must be at most 1.")
            if (
                field_name in {"flow_fraction", "diffusion_coefficient_m2_s", "cleanup_rate_s", "positivity_floor"}
                and value < 0.0
            ):
                raise ConfigError(f"Case config {path} field 'transport_solver.{field_name}' must be non-negative.")
    custom_group_sets = transport_solver.get("custom_group_sets")
    if custom_group_sets is not None:
        if not isinstance(custom_group_sets, list):
            raise ConfigError(f"Case config {path} transport_solver.custom_group_sets must be a list.")
        for index, group_set in enumerate(custom_group_sets, start=1):
            if not isinstance(group_set, Mapping):
                raise ConfigError(f"Case config {path} transport_solver.custom_group_sets[{index}] must be a mapping.")
            groups = group_set.get("groups")
            if not isinstance(groups, list) or not groups:
                raise ConfigError(
                    f"Case config {path} transport_solver.custom_group_sets[{index}].groups must be a non-empty list."
                )
            _validate_transport_groups(path, groups, f"transport_solver.custom_group_sets[{index}].groups")


def _validate_optional_depletion_solver_settings(path: Path, depletion_solver: Any) -> None:
    if depletion_solver is None:
        return
    _validate_depletion_solver_mapping(path, depletion_solver, "depletion_solver")


def _validate_depletion_solver_mapping(path: Path, depletion_solver: Any, prefix: str) -> None:
    if not isinstance(depletion_solver, Mapping):
        raise ConfigError(f"Case config {path} optional '{prefix}' section must be a mapping.")
    if "steps" in depletion_solver:
        _require_positive_int(path, f"{prefix}.steps", depletion_solver["steps"])
    for field_name in ("time_step_s", "time_step_days", "matrix_timestep_days"):
        if field_name in depletion_solver:
            value = _require_number(path, f"{prefix}.{field_name}", depletion_solver[field_name])
            if value <= 0.0:
                raise ConfigError(f"Case config {path} field '{prefix}.{field_name}' must be positive.")
    for mapping_name in ("reaction_rates_per_s", "removal_rates_per_s", "feed_atoms_per_s"):
        if mapping_name in depletion_solver and not isinstance(depletion_solver[mapping_name], Mapping):
            raise ConfigError(f"Case config {path} {prefix}.{mapping_name} must be a mapping.")
    for text_name in ("chain_path", "chain_format"):
        if text_name in depletion_solver and not str(depletion_solver[text_name]).strip():
            raise ConfigError(f"Case config {path} {prefix}.{text_name} must not be empty.")
    zones = depletion_solver.get("zones")
    if zones is not None:
        if not isinstance(zones, list) or not zones:
            raise ConfigError(f"Case config {path} {prefix}.zones must be a non-empty list.")
        for index, zone in enumerate(zones, start=1):
            if isinstance(zone, Mapping):
                if not str(zone.get("name", "")).strip():
                    raise ConfigError(f"Case config {path} {prefix}.zones[{index}].name must not be empty.")
            elif not str(zone).strip():
                raise ConfigError(f"Case config {path} {prefix}.zones[{index}] must not be empty.")


def _validate_transport_groups(path: Path, groups: Any, field_prefix: str) -> None:
    total_yield = 0.0
    for index, group in enumerate(groups, start=1):
        if not isinstance(group, Mapping):
            raise ConfigError(f"Case config {path} {field_prefix}[{index}] must be a mapping.")
        decay_constant = _require_number(
            path, f"{field_prefix}[{index}].decay_constant_s", group.get("decay_constant_s")
        )
        if decay_constant <= 0.0:
            raise ConfigError(f"Case config {path} field '{field_prefix}[{index}].decay_constant_s' must be positive.")
        yield_fraction = _require_number(path, f"{field_prefix}[{index}].yield_fraction", group.get("yield_fraction"))
        if yield_fraction < 0.0:
            raise ConfigError(
                f"Case config {path} field '{field_prefix}[{index}].yield_fraction' must be non-negative."
            )
        total_yield += yield_fraction
    if total_yield <= 0.0:
        raise ConfigError(f"Case config {path} {field_prefix} total yield_fraction must be positive.")


def _validate_optional_chemistry_settings(path: Path, chemistry: Any) -> None:
    if chemistry is None:
        return
    if not isinstance(chemistry, Mapping):
        raise ConfigError(f"Case config {path} optional 'chemistry' section must be a mapping.")
    for field_name in (
        "target_redox_state_ev",
        "initial_redox_state_ev",
        "redox_control_time_days",
        "oxidant_ingress_fraction_per_day",
        "impurity_capture_efficiency",
        "gas_stripping_efficiency",
        "noble_metal_plateout_fraction",
        "corrosion_acceleration_per_ev",
        "tritium_release_fraction",
    ):
        if field_name in chemistry:
            _require_number(path, f"chemistry.{field_name}", chemistry[field_name])


def _validate_optional_properties_settings(path: Path, properties: Any) -> None:
    if properties is None:
        return
    if not isinstance(properties, Mapping):
        raise ConfigError(f"Case config {path} optional 'properties' section must be a mapping.")
    provider = properties.get("provider")
    if provider is not None and provider not in SUPPORTED_PROPERTY_PROVIDERS:
        supported = ", ".join(sorted(SUPPORTED_PROPERTY_PROVIDERS))
        raise ConfigError(
            f"Case config {path} properties.provider '{provider}' is unsupported. Supported values: {supported}."
        )


def _validate_optional_uncertainty_sweep_settings(path: Path, uncertainty_sweep: Any) -> None:
    if uncertainty_sweep is None:
        return
    if not isinstance(uncertainty_sweep, Mapping):
        raise ConfigError(f"Case config {path} optional 'uncertainty_sweep' section must be a mapping.")
    if "samples" in uncertainty_sweep:
        _require_positive_int(path, "uncertainty_sweep.samples", uncertainty_sweep["samples"])
    if "seed" in uncertainty_sweep:
        _require_non_negative_int(path, "uncertainty_sweep.seed", uncertainty_sweep["seed"])
    if "max_parallel" in uncertainty_sweep:
        _require_positive_int(path, "uncertainty_sweep.max_parallel", uncertainty_sweep["max_parallel"])
    sampler = uncertainty_sweep.get("sampler")
    if sampler is not None and sampler != "sobol":
        raise ConfigError(f"Case config {path} uncertainty_sweep.sampler '{sampler}' is unsupported.")
    for list_name in ("observable_ids", "enabled_parameter_ids"):
        values = uncertainty_sweep.get(list_name)
        if values is None:
            continue
        if not isinstance(values, list) or not all(str(item).strip() for item in values):
            raise ConfigError(f"Case config {path} uncertainty_sweep.{list_name} must be a list of non-empty strings.")


def _validate_optional_property_uncertainty_settings(path: Path, property_uncertainty: Any) -> None:
    if property_uncertainty is None:
        return
    if not isinstance(property_uncertainty, Mapping):
        raise ConfigError(f"Case config {path} optional 'property_uncertainty' section must be a mapping.")
    if property_uncertainty.get("heat_transfer_model", "legacy_rss_screen") not in (
        "legacy_rss_screen",
        "dittus_boelter_fixed_mass_flux",
    ):
        raise ConfigError(f"Case config {path} property_uncertainty.heat_transfer_model is unsupported.")
    for field_name in (
        "confidence_level",
        "density_uncertainty_95_fraction",
        "cp_uncertainty_95_fraction",
        "thermal_conductivity_uncertainty_95_fraction",
        "dynamic_viscosity_uncertainty_95_fraction",
        "core_outlet_temperature_uncertainty_95_c",
    ):
        if field_name in property_uncertainty:
            _require_number(path, f"property_uncertainty.{field_name}", property_uncertainty[field_name])


def _validate_optional_tritium_settings(path: Path, tritium: Any) -> None:
    if tritium is None:
        return
    if not isinstance(tritium, Mapping):
        raise ConfigError(f"Case config {path} optional 'tritium' section must be a mapping.")
    for field_name in (
        "lithium6_atom_fraction",
        "reference_lithium6_atom_fraction",
        "reference_power_mwth",
        "gas_stripping_efficiency",
        "reference_gas_stripping_efficiency",
        "unmitigated_environment_fraction",
        "mitigated_environment_fraction",
        "spray_gas_removal_fraction",
        "screening_operation_years",
        "graphite_saturation_years",
        "graphite_saturation_release_penalty",
        "graphite_retention_fraction",
    ):
        if field_name in tritium:
            _require_number(path, f"tritium.{field_name}", tritium[field_name])


def _validate_optional_graphite_lifetime_settings(path: Path, graphite_lifetime: Any) -> None:
    if graphite_lifetime is None:
        return
    if not isinstance(graphite_lifetime, Mapping):
        raise ConfigError(f"Case config {path} optional 'graphite_lifetime' section must be a mapping.")
    for field_name in (
        "target_fuel_volume_fraction",
        "core_zoning_flattening_credit",
        "hexagonal_prism_assembly_credit",
        "fast_flux_peaking_factor",
        "nominal_max_fast_flux_n_cm2_s",
        "fast_fluence_limit_n_cm2",
        "capacity_factor",
        "target_lifespan_years",
        "reference_power_density_mw_m3",
        "reference_fast_flux_n_cm2_s",
    ):
        if field_name in graphite_lifetime:
            _require_number(path, f"graphite_lifetime.{field_name}", graphite_lifetime[field_name])


def _validate_optional_loop_segments(path: Path, loop_segments: Any) -> None:
    if loop_segments is None:
        return
    if not isinstance(loop_segments, list):
        raise ConfigError(f"Case config {path} optional 'loop_segments' section must be a list.")
    for index, segment in enumerate(loop_segments, start=1):
        if not isinstance(segment, Mapping):
            raise ConfigError(f"Case config {path} loop_segments[{index}] must be a mapping.")
        if not segment.get("id"):
            raise ConfigError(f"Case config {path} loop_segments[{index}] must define an id.")
        for field_name in (
            "residence_fraction",
            "volume_fraction",
            "cleanup_weight",
            "cleanup_fraction",
        ):
            if field_name in segment:
                _require_number(path, f"loop_segments[{index}].{field_name}", segment[field_name])


def _validate_validation_targets_settings(path: Path, validation_targets: Any) -> None:
    if not isinstance(validation_targets, Mapping):
        raise ConfigError(f"Case config {path} has invalid 'validation_targets'; expected a mapping.")
    for name, target in validation_targets.items():
        if not isinstance(target, Mapping):
            raise ConfigError(f"Case config {path} validation_targets.{name} must be a mapping.")
        benchmark_target_ids = target.get("benchmark_target_ids")
        if benchmark_target_ids is not None and not isinstance(benchmark_target_ids, list):
            raise ConfigError(f"Case config {path} validation_targets.{name}.benchmark_target_ids must be a list.")
        if isinstance(benchmark_target_ids, list):
            for index, value in enumerate(benchmark_target_ids, start=1):
                if not str(value).strip():
                    raise ConfigError(
                        f"Case config {path} validation_targets.{name}.benchmark_target_ids[{index}] must be a non-empty string."
                    )


def _validate_optional_flow_settings(path: Path, flow: Any) -> None:
    if flow is None:
        return
    if not isinstance(flow, Mapping):
        raise ConfigError(f"Case config {path} optional 'flow' section must be a mapping.")
    core_model = flow.get("core_model")
    if core_model is None:
        return
    if not isinstance(core_model, Mapping):
        raise ConfigError(f"Case config {path} flow.core_model must be a mapping.")
    kind = str(core_model.get("kind", "channelized_from_geometry"))
    if kind not in CORE_MODEL_KINDS:
        supported = ", ".join(sorted(CORE_MODEL_KINDS))
        raise ConfigError(
            f"Case config {path} flow.core_model.kind '{kind}' is unsupported. Supported values: {supported}."
        )
    if kind == "channelized_from_geometry":
        for field_name in ("active_variants", "stagnant_variants"):
            if field_name in core_model and not isinstance(core_model[field_name], list):
                raise ConfigError(f"Case config {path} flow.core_model.{field_name} must be a list.")
        family_split_weights = core_model.get("family_split_weights")
        if family_split_weights is not None and not isinstance(family_split_weights, Mapping):
            raise ConfigError(f"Case config {path} flow.core_model.family_split_weights must be a mapping.")
        if isinstance(family_split_weights, Mapping):
            for key, value in family_split_weights.items():
                _require_number(path, f"flow.core_model.family_split_weights.{key}", value)
        return
    for field_name in ("effective_flow_area_cm2", "active_salt_volume_cm3", "hydraulic_diameter_cm"):
        _require_number(path, f"flow.core_model.{field_name}", core_model.get(field_name))


def _validate_optional_model_representation(path: Path, model_representation: Any) -> None:
    if model_representation is None:
        return
    if not isinstance(model_representation, Mapping):
        raise ConfigError(f"Case config {path} optional 'model_representation' section must be a mapping.")
    materials = model_representation.get("materials")
    if materials is not None and materials not in MODEL_MATERIAL_REPRESENTATIONS:
        supported = ", ".join(sorted(MODEL_MATERIAL_REPRESENTATIONS))
        raise ConfigError(
            f"Case config {path} model_representation.materials '{materials}' is unsupported. Supported values: {supported}."
        )
    fuel_cycle = model_representation.get("fuel_cycle")
    if fuel_cycle is not None and fuel_cycle not in FUEL_CYCLE_REPRESENTATIONS:
        supported = ", ".join(sorted(FUEL_CYCLE_REPRESENTATIONS))
        raise ConfigError(
            f"Case config {path} model_representation.fuel_cycle '{fuel_cycle}' is unsupported. Supported values: {supported}."
        )


def _validate_optional_physics_core_settings(path: Path, physics_core: Any) -> None:
    if physics_core is None:
        return
    if not isinstance(physics_core, Mapping):
        raise ConfigError(f"Case config {path} optional 'physics_core' section must be a mapping.")
    neutronics = physics_core.get("neutronics")
    if neutronics is not None:
        if not isinstance(neutronics, Mapping):
            raise ConfigError(f"Case config {path} physics_core.neutronics must be a mapping.")
        if "group_count" in neutronics:
            _require_positive_int(path, "physics_core.neutronics.group_count", neutronics["group_count"])
        methods = neutronics.get("deterministic_methods")
        if methods is not None:
            if not isinstance(methods, list) or not methods:
                raise ConfigError(
                    f"Case config {path} physics_core.neutronics.deterministic_methods must be a non-empty list."
                )
            for index, method in enumerate(methods, start=1):
                if method not in SUPPORTED_DETERMINISTIC_NEUTRONICS_METHODS:
                    supported = ", ".join(sorted(SUPPORTED_DETERMINISTIC_NEUTRONICS_METHODS))
                    raise ConfigError(
                        f"Case config {path} physics_core.neutronics.deterministic_methods[{index}] '{method}' "
                        f"is unsupported. Supported values: {supported}."
                    )
        temperature_grid = neutronics.get("temperature_grid_c")
        calibration = neutronics.get("calibration")
        if calibration is not None:
            if (
                not isinstance(calibration, Mapping)
                or not calibration.get("reference_id")
                or not calibration.get("scope")
            ):
                raise ConfigError(f"Case config {path} frozen calibration requires reference_id and scope.")
            if _require_number(path, "physics_core.neutronics.calibration.factor", calibration.get("factor")) <= 0:
                raise ConfigError(f"Case config {path} calibration.factor must be positive.")
        if temperature_grid is not None:
            if not isinstance(temperature_grid, list) or len(temperature_grid) < 2:
                raise ConfigError(
                    f"Case config {path} physics_core.neutronics.temperature_grid_c must contain at least two points."
                )
            for index, value in enumerate(temperature_grid, start=1):
                _require_number(path, f"physics_core.neutronics.temperature_grid_c[{index}]", value)
    thermal_hydraulics = physics_core.get("thermal_hydraulics")
    if thermal_hydraulics is not None:
        if not isinstance(thermal_hydraulics, Mapping):
            raise ConfigError(f"Case config {path} physics_core.thermal_hydraulics must be a mapping.")
        if "axial_nodes" in thermal_hydraulics:
            _require_positive_int(
                path, "physics_core.thermal_hydraulics.axial_nodes", thermal_hydraulics["axial_nodes"]
            )
    precursor_transport = physics_core.get("precursor_transport")
    if precursor_transport is not None:
        if not isinstance(precursor_transport, Mapping):
            raise ConfigError(f"Case config {path} physics_core.precursor_transport must be a mapping.")
        if "loop_cells" in precursor_transport:
            _require_positive_int(
                path, "physics_core.precursor_transport.loop_cells", precursor_transport["loop_cells"]
            )
        if "loop_length_m" in precursor_transport:
            if (
                _require_number(
                    path, "physics_core.precursor_transport.loop_length_m", precursor_transport["loop_length_m"]
                )
                <= 0
            ):
                raise ConfigError(f"Case config {path} precursor_transport.loop_length_m must be positive.")
        if "diffusion_coefficient_m2_s" in precursor_transport:
            value = _require_number(
                path,
                "physics_core.precursor_transport.diffusion_coefficient_m2_s",
                precursor_transport["diffusion_coefficient_m2_s"],
            )
            if value < 0.0:
                raise ConfigError(
                    f"Case config {path} physics_core.precursor_transport.diffusion_coefficient_m2_s must be non-negative."
                )
            if value > 0 and "loop_length_m" not in precursor_transport:
                raise ConfigError(
                    f"Case config {path} nonzero precursor diffusion requires loop_length_m for physical geometry."
                )
        decay_heat_groups = precursor_transport.get("decay_heat_groups")
        if decay_heat_groups is not None:
            _validate_decay_heat_groups(path, decay_heat_groups)


def _validate_decay_heat_groups(path: Path, groups: Any) -> None:
    field_prefix = "physics_core.precursor_transport.decay_heat_groups"
    if not isinstance(groups, list):
        raise ConfigError(f"Case config {path} {field_prefix} must be a list.")
    if not groups:
        raise ConfigError(f"Case config {path} {field_prefix} must contain at least one group.")
    total_yield = 0.0
    for index, group in enumerate(groups, start=1):
        if not isinstance(group, Mapping):
            raise ConfigError(f"Case config {path} {field_prefix}[{index}] must be a mapping.")
        decay_constant = _require_number(
            path, f"{field_prefix}[{index}].decay_constant_s", group.get("decay_constant_s")
        )
        if decay_constant <= 0.0:
            raise ConfigError(f"Case config {path} field '{field_prefix}[{index}].decay_constant_s' must be positive.")
        yield_fraction = _require_number(path, f"{field_prefix}[{index}].yield_fraction", group.get("yield_fraction"))
        if yield_fraction < 0.0:
            raise ConfigError(
                f"Case config {path} field '{field_prefix}[{index}].yield_fraction' must be non-negative."
            )
        total_yield += yield_fraction
    if total_yield <= 0.0:
        raise ConfigError(f"Case config {path} {field_prefix} total yield_fraction must be positive.")


def _require_number(path: Path, field_name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Case config {path} field '{field_name}' must be numeric.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ConfigError(f"Case config {path} field '{field_name}' must be finite.")
    return parsed


def _validate_optional_economics_settings(path: Path, economics: Any) -> None:
    if economics is None:
        return
    if not isinstance(economics, Mapping):
        raise ConfigError(f"Case config {path} optional 'economics' section must be a mapping.")
    if not str(economics.get("cost_basis", "")).strip():
        raise ConfigError(f"Case config {path} economics.cost_basis must be a non-empty string.")
    if not str(economics.get("default_scenario", "")).strip():
        raise ConfigError(f"Case config {path} economics.default_scenario must be a non-empty string.")
    scenarios = economics.get("scenarios")
    if not isinstance(scenarios, Mapping) or not scenarios:
        raise ConfigError(f"Case config {path} economics.scenarios must define at least one scenario.")
    default_scenario = str(economics["default_scenario"])
    if default_scenario not in scenarios:
        raise ConfigError(
            f"Case config {path} economics.default_scenario '{default_scenario}' is not present in economics.scenarios."
        )
    for scenario_name, scenario in scenarios.items():
        if not isinstance(scenario, Mapping):
            raise ConfigError(f"Case config {path} economics.scenarios.{scenario_name} must be a mapping.")
        for field_name in (
            "overnight_cost_uplift",
            "construction_duration_multiplier",
            "real_wacc",
            "analysis_life_years",
            "tax_credit_fraction",
        ):
            if field_name in scenario:
                value = _require_number(path, f"economics.scenarios.{scenario_name}.{field_name}", scenario[field_name])
                if field_name != "tax_credit_fraction" and value <= 0.0:
                    raise ConfigError(
                        f"Case config {path} economics.scenarios.{scenario_name}.{field_name} must be positive."
                    )
                if field_name == "tax_credit_fraction" and value < 0.0:
                    raise ConfigError(
                        f"Case config {path} economics.scenarios.{scenario_name}.tax_credit_fraction must be non-negative."
                    )


def _validate_optional_project_schedule_settings(path: Path, project_schedule: Any) -> None:
    if project_schedule is None:
        return
    if not isinstance(project_schedule, Mapping):
        raise ConfigError(f"Case config {path} optional 'project_schedule' section must be a mapping.")
    project_start = project_schedule.get("project_start")
    if project_start is not None:
        try:
            date.fromisoformat(str(project_start))
        except ValueError as exc:
            raise ConfigError(f"Case config {path} project_schedule.project_start must be YYYY-MM-DD.") from exc
    phases = project_schedule.get("phases")
    if not isinstance(phases, list) or not phases:
        raise ConfigError(f"Case config {path} project_schedule.phases must define at least one phase.")
    phase_ids: set[str] = set()
    for index, phase in enumerate(phases, start=1):
        if not isinstance(phase, Mapping):
            raise ConfigError(f"Case config {path} project_schedule.phases[{index}] must be a mapping.")
        phase_id = str(phase.get("id", "")).strip()
        if not phase_id:
            raise ConfigError(f"Case config {path} project_schedule.phases[{index}].id must be non-empty.")
        if phase_id in phase_ids:
            raise ConfigError(f"Case config {path} project_schedule phase id '{phase_id}' is duplicated.")
        phase_ids.add(phase_id)
        if "duration_months" in phase:
            _require_positive_int(path, f"project_schedule.phases[{index}].duration_months", phase["duration_months"])
        elif phase.get("duration_source") != "construction_months":
            raise ConfigError(
                f"Case config {path} project_schedule.phases[{index}] requires duration_months or "
                "duration_source: construction_months."
            )
        depends_on = phase.get("depends_on", [])
        if depends_on is None:
            continue
        if not isinstance(depends_on, list):
            raise ConfigError(f"Case config {path} project_schedule.phases[{index}].depends_on must be a list.")
        for dependency in depends_on:
            if not str(dependency).strip():
                raise ConfigError(
                    f"Case config {path} project_schedule.phases[{index}].depends_on entries must be non-empty strings."
                )
