"""Maps of an outcome's distribution over the severity of a scenario's events.

One scenario answers what happens if the pump coasts down to 10% flow. A map
answers it for every flow and every loss of heat sink at once: each point of the
grid is the scenario with those values put into its events, run through the same
sampled uncertainties as ``transient-sweep``. That shows where the margin ends,
and how steeply, instead of whether one chosen point is inside it.

Every point uses the same draw, so neighbouring points differ because of the
scenario and not because of sampling noise.
"""

from __future__ import annotations

import copy
import itertools
import math
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from thorium_reactor.accelerators import (
    DEFAULT_DTYPE,
    ENSEMBLE_BACKENDS,
    ArrayBackend,
    BackendUnavailable,
    backend_report_for_selection,
    check_memory_budget,
    create_array_backend,
    select_ensemble_devices,
)
from thorium_reactor.config import _validate_optional_transient_settings
from thorium_reactor.ensemble_kernel import EnsembleModel, EnsembleShard, nominal_controls, run_concurrently
from thorium_reactor.opencl_device import OpenCLDevice
from thorium_reactor.sensitivity import (
    MIN_TAIL_SAMPLES,
    OUTCOMES,
    PARAMETERS,
    _scramble,
    _significant,
    outcome_offsets,
    perturbation_table,
    scale_events,
    sensitivity_checks,
)
from thorium_reactor.time_grid import EVENT_ALIASES
from thorium_reactor.trajectory_engine import (
    MEMORY_HEADROOM,
    VariantEngine,
    interpolated_quantiles,
    neighbouring_ranks,
    sobol_directions,
    state_values,
)
from thorium_reactor.transient import _resolve_scenario, _round_float, scenario_record
from thorium_reactor.transient_sweep import (
    NumericalHealthError,
    _bundle_relative_path,
    _device_label,
    _sweep_provenance,
    resolve_ensemble_backend,
    resolve_ensemble_inputs,
)

SCENARIO_MAP_MODEL = "scenario_map_over_event_values"
DEFAULT_MAP_SAMPLES = 65_536
MIN_MAP_SAMPLES = 256
MAX_MAP_SAMPLES = 1 << 24
MAX_MAP_POINTS = 65_536
#: Axis that scales every event's departure from nominal instead of setting one value.
SEVERITY_AXIS = "severity"
QUANTILES = (0.05, 0.50, 0.95, 0.99, 0.999, 0.9999)
#: Points whose outcomes a device holds before it takes their statistics.
_POINTS_PER_BATCH = 64


@dataclass(frozen=True)
class MapAxis:
    """An event key and the values the map gives it."""

    key: str
    values: tuple[float, ...]

    @classmethod
    def parse(cls, text: str) -> MapAxis:
        """``key=start:stop:count`` or ``key=v1,v2,...``."""
        key, separator, spec = text.partition("=")
        try:
            if ":" in spec:
                start, stop, count = spec.split(":")
                if int(count) > MAX_MAP_POINTS:
                    raise ValueError(f"A map may have at most {MAX_MAP_POINTS:,} points.")
                values = np.linspace(float(start), float(stop), int(count)).tolist()
            else:
                values = [float(value) for value in spec.split(",")]
        except ValueError as error:
            if "at most" in str(error):
                raise
            values = []
        if not key.strip() or not separator or not values or not all(map(math.isfinite, values)):
            raise ValueError(f"{text!r} is not of the form key=start:stop:count or key=value,value,...")
        if len(set(values)) != len(values):
            raise ValueError(f"{text!r} repeats a value.")
        if key.strip() == SEVERITY_AXIS and min(values) < 0.0:
            raise ValueError(f"{text!r} has a negative severity, which would turn the scenario into its opposite.")
        return cls(key.strip(), tuple(values))

    @property
    def control(self) -> str:
        """What the axis sets, by its canonical name."""
        return EVENT_ALIASES.get(self.key, self.key)


def _varied_config(
    transient_config: Mapping[str, Any], name: str, point: Mapping[str, float], nominal: Mapping[str, float]
) -> dict[str, Any]:
    """The transient settings with only this scenario, its declared events moved to ``point``."""
    declared = copy.deepcopy(next(item for item in transient_config["scenarios"] if str(item["name"]) == name))
    config = {**transient_config, "scenarios": [declared]}
    events = [*(declared.get("events") or []), *(declared.get("schedule") or {}).get("events", [])]
    for key, value in point.items():
        if key == SEVERITY_AXIS:
            if not events:
                raise ValueError(f"{name!r} has no events whose severity could vary.")
            continue
        control = EVENT_ALIASES.get(key, key)
        # A control may go by either of its names, even within one scenario.
        holders = [
            (event, spelled) for event in events for spelled in event if EVENT_ALIASES.get(spelled, spelled) == control
        ]
        if not holders or key == "time_s":
            available = sorted({key for event in events for key in event} - {"time_s"})
            raise ValueError(f"No event of {name!r} sets {key!r}. Its events set: {', '.join(available) or 'nothing'}.")
        reference = nominal.get(control)
        farthest = 0.0
        if reference is not None:
            farthest = max((float(event[spelled]) - reference for event, spelled in holders), key=abs)
        for event, spelled in holders:
            if reference is None or farthest == 0.0:
                event[spelled] = value
            else:
                event[spelled] = reference + (value - reference) * ((float(event[spelled]) - reference) / farthest)
    _validate_optional_transient_settings(Path(name), config)
    return config


def varied_scenario(
    transient_config: Mapping[str, Any], name: str, point: Mapping[str, float], nominal: Mapping[str, float]
) -> dict[str, Any]:
    """The scenario with its events moved to ``point``.

    The event that takes a control farthest from nominal gets the point's value
    and the others of that control keep their proportion to it, so that a
    recovery stays a recovery. Shape keys such as ``ramp_s`` just take the value.
    A severity then scales what the other axis has set.
    """
    scenario = _resolve_scenario(_varied_config(transient_config, name, point, nominal), name)
    if SEVERITY_AXIS in point:
        scenario = {**scenario, "events": scale_events(scenario["events"], point[SEVERITY_AXIS], nominal)}
    return scenario


def map_quantiles(samples: int) -> tuple[float, ...]:
    return tuple(q for q in QUANTILES if samples * min(q, 1.0 - q) >= MIN_TAIL_SAMPLES)


class _KernelMapper:
    """One card with the per-trajectory kernels."""

    def __init__(
        self, device: OpenCLDevice, sigmas: Mapping[str, float], *, seed: int, samples: int, model: EnsembleModel
    ) -> None:
        self.backend = device
        row_bytes = len(OUTCOMES) * samples * device.real.itemsize
        room = min(device.device.max_mem_alloc_size, 0.5 * device.device_total_memory_bytes())
        self.batch = min(max(int(room // row_bytes), 1), _POINTS_PER_BATCH)
        needed = VariantEngine.bytes_needed(
            device,
            samples=samples,
            variants=self.batch,
            states=state_values(model),
            quantiles=2 * len(map_quantiles(samples)),
        )
        if needed > MEMORY_HEADROOM * device.device_total_memory_bytes():
            raise BackendUnavailable(
                f"A map with {samples:,} samples per point needs about {needed / 2**30:.1f} GiB, more than "
                f"{device.device_label} can hold. Reduce --samples."
            )
        directions, shifts = sobol_directions(len(PARAMETERS), _scramble(seed, 0), bits=samples.bit_length() - 1)
        self._engine = VariantEngine(
            device,
            samples=samples,
            variants=self.batch,
            distribution=perturbation_table(sigmas),
            directions=directions,
            shifts=shifts,
        )

    def run(
        self,
        models: Iterable[EnsembleModel],
        positions: np.ndarray,
        limits: np.ndarray,
        cancelled: threading.Event | None,
    ) -> dict[str, np.ndarray]:
        return self._engine.run(models, positions, limits, cancelled=cancelled)


class _ArrayMapper:
    """An array backend, one point at a time. The reference for the kernels, and for hosts without a GPU."""

    batch = 1

    def __init__(
        self, backend: ArrayBackend, sigmas: Mapping[str, float], *, seed: int, samples: int, model: EnsembleModel
    ) -> None:
        from thorium_reactor.sensitivity import sample_perturbations

        check_memory_budget(
            backend,
            samples=samples,
            dtype=backend.dtype_name,
            groups=len(model.groups),
            loop_segments=len(model.loop_segments),
        )
        self.backend = backend
        self._samples = samples
        self._design = {
            name: backend.asarray(values)
            for name, values in sample_perturbations(sigmas, seed=seed, samples=samples).items()
        }

    def run(
        self,
        models: Iterable[EnsembleModel],
        positions: np.ndarray,
        limits: np.ndarray,
        cancelled: threading.Event | None,
    ) -> dict[str, np.ndarray]:
        backend, samples = self.backend, self._samples
        (model,) = models
        shard = EnsembleShard(backend, model, self._design, samples=samples, total_samples=samples)
        reduced = shard.reduce_trajectories(
            model.plan(), [(outcome.field, outcome.reduction) for outcome in OUTCOMES], cancelled=cancelled
        )
        inventory = shard.minimum_precursor_inventory()
        ranks = [0, *neighbouring_ranks(positions, samples), samples - 1]
        ranked, *values = backend.to_host([backend.order_statistics(reduced, ranks), *reduced])
        return {
            "mean": np.array([[column.mean() for column in values]]),
            "exceeding": np.array([[np.count_nonzero(column > limit) for column, limit in zip(values, limits)]], float),
            "quantiles": interpolated_quantiles(positions, ranked[:, 1:-1])[None],
            "limits": ranked[:, [0, -1]][None],
            "inventory": np.array([inventory]),
        }


def _run_points(
    mappers: Sequence[Any],
    model_at: Callable[[int], EnsembleModel],
    count: int,
    positions: np.ndarray,
    limits: np.ndarray,
) -> dict[str, np.ndarray]:
    """Statistics of every point, handed out in batches to whichever device is free.

    A point's model is only built when its device is ready to queue it. With a
    ramp that lasts the whole run it takes megabytes, and a map has thousands.
    """
    size = min(mapper.batch for mapper in mappers)
    if len(mappers) > 1:
        # Enough batches that no device waits long for the last one.
        size = min(size, math.ceil(count / (4 * len(mappers))))
    batches: Iterator[int] = iter(range(0, count, size))
    lock = threading.Lock()
    results: dict[int, dict[str, np.ndarray]] = {}

    def work(number: int, cancelled: threading.Event | None) -> None:
        while cancelled is None or not cancelled.is_set():
            with lock:
                start = next(batches, None)
            if start is None:
                return
            models = map(model_at, range(start, min(start + size, count)))
            results[start] = mappers[number].run(models, positions, limits, cancelled)

    if len(mappers) == 1:
        work(0, None)
    else:
        run_concurrently([partial(work, number) for number in range(len(mappers))], name="scenario-map")
    ordered = [results[start] for start in sorted(results)]
    return {name: np.concatenate([result[name] for result in ordered]) for name in ordered[0]}


def _limits_array(limits: Mapping[str, float], offsets: np.ndarray) -> np.ndarray:
    names = [outcome.name for outcome in OUTCOMES]
    unknown = sorted(set(limits) - set(names))
    if unknown:
        raise ValueError(f"Unknown outcome {unknown[0]!r} in a limit. Choose from {', '.join(names)}.")
    if not all(map(math.isfinite, limits.values())):
        raise ValueError("A limit must be a finite number.")
    return np.array([limits.get(name, math.nan) for name in names]) - offsets


def build_scenario_map(
    config: Any,
    summary: dict[str, Any],
    *,
    axes: Sequence[MapAxis],
    scenario: str | None = None,
    samples: int = DEFAULT_MAP_SAMPLES,
    limits: Mapping[str, float] | None = None,
    seed: int = 42,
    backend: str = "auto",
    dtype: str = DEFAULT_DTYPE,
    devices: int | str = "auto",
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not 1 <= len(axes) <= 2 or len({axis.control for axis in axes}) != len(axes):
        raise ValueError("A map needs one or two different axes.")
    if not MIN_MAP_SAMPLES <= samples <= MAX_MAP_SAMPLES or samples & (samples - 1):
        raise ValueError(
            f"Samples must be a power of two from {MIN_MAP_SAMPLES} to {MAX_MAP_SAMPLES:,}, not {samples}."
        )
    if int(seed) < 0:
        raise ValueError("The seed must not be negative.")
    count = math.prod(len(axis.values) for axis in axes)
    if count > MAX_MAP_POINTS:
        raise ValueError(f"A map may have at most {MAX_MAP_POINTS:,} points, not {count:,}.")
    points = [
        dict(zip([axis.key for axis in axes], values)) for values in itertools.product(*(axis.values for axis in axes))
    ]
    inputs = resolve_ensemble_inputs(config, summary)
    if not inputs.transient_config.get("scenarios"):
        raise ValueError(f"{config.name} declares no transient scenario to vary.")
    base = _resolve_scenario(inputs.transient_config, scenario)
    nominal = nominal_controls(inputs.chemistry)
    for point in points:
        # Refuse a value that no event can take before any point has run.
        _varied_config(inputs.transient_config, base["name"], point, nominal)
    model = inputs.model(base)

    def model_at(number: int) -> EnsembleModel:
        return inputs.model(varied_scenario(inputs.transient_config, base["name"], points[number], nominal))

    offsets = outcome_offsets(model)
    thresholds = _limits_array(limits or {}, offsets)

    requested = backend.strip().lower()
    total = samples * count
    # No axis changes the length of a run or its steps.
    steps = count * round(float(base["duration_s"]) / float(base["time_step_s"]))
    selection = resolve_ensemble_backend(requested, devices=devices, samples=total, steps=steps, dtype=dtype, seed=seed)
    if selection.selected not in ENSEMBLE_BACKENDS:
        raise BackendUnavailable(f"Backend {selection.selected} cannot run a scenario map.")
    primary = create_array_backend(selection.selected, dtype=selection.dtype, seed=seed)
    if not isinstance(primary, OpenCLDevice) and devices == "auto":
        # The array backends launch every step from Python, which threads cannot share.
        devices = 1
    backends = select_ensemble_devices(
        primary, samples=total, trajectory_steps=samples * steps, devices=devices, dtype=selection.dtype, seed=seed
    )[:count]
    for device in backends:
        device.reset_peak_memory_stats()
    started = time.perf_counter()
    kind = _KernelMapper if isinstance(primary, OpenCLDevice) else _ArrayMapper
    mappers = [kind(device, inputs.uncertainty_model, seed=seed, samples=samples, model=model) for device in backends]
    quantiles = map_quantiles(samples)
    positions = np.clip(np.array(quantiles) * (samples + 1 / 3) - 2 / 3, 0, samples - 1)
    found = _run_points(mappers, model_at, count, positions, thresholds)
    elapsed = time.perf_counter() - started

    lowest, highest = found["limits"][..., 0] + offsets, found["limits"][..., 1] + offsets
    checks = sensitivity_checks(lowest, highest, others=[found["mean"]], inventory=float(np.min(found["inventory"])))
    if checks["status"] != "ok":
        raise NumericalHealthError(checks, analysis="Scenario map")
    shape = [len(axis.values) for axis in axes]

    def grid(values: np.ndarray) -> list[Any]:
        return np.vectorize(_significant, otypes=[float])(values, 8).reshape(shape).tolist()

    outcomes: dict[str, Any] = {}
    for row, outcome in enumerate(OUTCOMES):
        entry: dict[str, Any] = {
            "units": outcome.units,
            "adverse_level": "p5" if outcome.adverse_tail == "low" else "p95",
            "mean": grid(found["mean"][:, row] + offsets[row]),
            "quantiles": {
                f"p{100.0 * quantile:g}": grid(found["quantiles"][:, row, column] + offsets[row])
                for column, quantile in enumerate(quantiles)
            },
            "minimum": grid(lowest[:, row]),
            "maximum": grid(highest[:, row]),
        }
        if limits and outcome.name in limits:
            entry["limit"] = float(limits[outcome.name])
            entry["probability_above_limit"] = grid(found["exceeding"][:, row] / samples)
        outcomes[outcome.name] = entry
    peaks = [device.max_memory_allocated_bytes() for device in backends]
    payload = {
        "case": config.name,
        "model": SCENARIO_MAP_MODEL,
        "backend": selection.selected,
        "requested_backend": requested,
        "dtype": selection.dtype,
        "seed": int(seed),
        "scenario": scenario_record(base),
        "axes": [{"key": axis.key, "values": [_significant(value, 12) for value in axis.values]} for axis in axes],
        "points": count,
        "samples_per_point": samples,
        "trajectories": total,
        "sampler": "scrambled_sobol_sequence, the same draw at every point",
        "uncertainty_model": inputs.uncertainty_model,
        "outcomes": outcomes,
        "backend_report": {
            **backend_report_for_selection(selection, seed=seed, backend=primary),
            "devices": [{"index": device.device_index, "name": device.device_label} for device in backends],
        },
        "runtime_performance": {
            "elapsed_s": _round_float(elapsed),
            "trajectory_steps_per_s": _round_float(samples * steps / max(elapsed, 1.0e-12)),
            "device_count": len(backends),
            "backend_peak_memory_allocated_bytes": max((peak for peak in peaks if peak is not None), default=None),
        },
        "numerical_checks": checks,
    }
    if provenance:
        payload["provenance"] = _sweep_provenance(provenance, payload)
    return payload


def scenario_map_summary(payload: Mapping[str, Any], *, history_path: str) -> dict[str, Any]:
    """Where each outcome is mildest and worst, for ``summary.json`` and the report."""
    axes = payload["axes"]
    shape = [len(axis["values"]) for axis in axes]

    def place(flat: int) -> dict[str, float]:
        return {axis["key"]: axis["values"][index] for axis, index in zip(axes, np.unravel_index(flat, shape))}

    outcomes = {}
    for outcome in OUTCOMES:
        entry = payload["outcomes"][outcome.name]
        level = entry["adverse_level"]
        values = np.array(entry["quantiles"][level]).ravel()
        low = outcome.adverse_tail == "low"
        worst, mildest = (values.argmin(), values.argmax()) if low else (values.argmax(), values.argmin())
        outcomes[outcome.name] = {
            "units": entry["units"],
            "level": level,
            "mildest": float(values[mildest]),
            "mildest_at": place(int(mildest)),
            "worst": float(values[worst]),
            "worst_at": place(int(worst)),
        }
        if "limit" in entry:
            # What counts is the side of the limit on which the outcome is adverse.
            above = np.array(entry["probability_above_limit"])
            chances = 1.0 - above if low else above
            outcomes[outcome.name] |= {
                "limit": entry["limit"],
                # The count is of values strictly above, so the other side includes the limit itself.
                "adverse_side": "at_or_below" if low else "above",
                "points_beyond_limit_5_percent": int(np.count_nonzero(chances > 0.05)),
                "highest_probability_beyond_limit": _significant(float(chances.max()), 8),
            }
    return {
        "status": "completed",
        "model": payload["model"],
        "backend": payload["backend"],
        "device": _device_label(payload["backend_report"]),
        "dtype": payload["dtype"],
        "scenario_name": payload["scenario"]["name"],
        "axes": [
            {"key": axis["key"], "from": min(axis["values"]), "to": max(axis["values"]), "count": len(axis["values"])}
            for axis in axes
        ],
        "points": payload["points"],
        "samples_per_point": payload["samples_per_point"],
        "trajectories": payload["trajectories"],
        "outcomes": outcomes,
        "history_path": history_path,
        "runtime_performance": payload["runtime_performance"],
        "numerical_checks": payload["numerical_checks"],
    }


def run_scenario_map_case(config: Any, bundle: Any, summary: dict[str, Any], **options: Any) -> dict[str, Any]:
    payload = build_scenario_map(config, summary, **options)
    path = bundle.write_json("scenario_map.json", payload)
    summary["scenario_map"] = scenario_map_summary(payload, history_path=_bundle_relative_path(path))
    return payload
