"""Variance-based global sensitivity of the transient ensemble.

The sweep says how far the outcomes of a scenario spread; this says which of the
sampled uncertainties spread them, and how far out the tails reach.

For independent inputs the variance of an outcome splits into shares. The
*first-order* index of an input is the share it explains by itself; its *total*
index adds every interaction it takes part in (Sobol 1993, Saltelli et al. 2010).
Estimating both takes ``d + 2`` trajectories per base sample for ``d`` inputs:
two independent designs A and B, and A with one column at a time taken from B.

The base samples are a scrambled Sobol sequence. It converges faster than
pseudo-random sampling but carries no error estimate of its own, so the whole
analysis is repeated with independent scrambles and the spread of the repeats
gives the confidence intervals. Repeats are also the unit of work: each runs
entirely on one device, so the results do not depend on how many share the work.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import numpy as np

from thorium_reactor.accelerators import (
    DEFAULT_DTYPE,
    ENSEMBLE_BACKENDS,
    ENSEMBLE_GPU_BACKENDS,
    MULTI_DEVICE_KERNEL_WORK,
    MULTI_DEVICE_SAMPLE_FLOOR,
    ArrayBackend,
    BackendUnavailable,
    backend_report_for_selection,
    create_array_backend,
    estimate_state_bytes,
    select_ensemble_devices,
)
from thorium_reactor.ensemble_kernel import EnsembleModel, EnsembleShard, nominal_controls, run_concurrently
from thorium_reactor.opencl_device import OpenCLDevice
from thorium_reactor.time_grid import EVENT_ALIASES, RampedEvents
from thorium_reactor.trajectory_engine import (
    MEMORY_HEADROOM,
    ReplicateEngine,
    interpolated_quantiles,
    neighbouring_ranks,
    sobol_directions,
    state_values,
)
from thorium_reactor.transient import _resolve_scenario, _round_float, scenario_record
from thorium_reactor.transient_sweep import (
    PERTURBATION_SPECS,
    POWER_FRACTION_CEILING,
    PRECURSOR_NON_NEGATIVE_TOLERANCE,
    TEMPERATURE_CEILING_C,
    NumericalHealthError,
    _bundle_relative_path,
    _device_label,
    _sweep_provenance,
    resolve_ensemble_backend,
    resolve_ensemble_inputs,
)

SENSITIVITY_MODEL = "variance_based_sobol_indices"
DEFAULT_BASE_SAMPLES = 4_096
DEFAULT_REPLICATES = 8
#: The smallest design that still resolves the 5% and 95% levels.
MIN_BASE_SAMPLES = 128
MAX_BASE_SAMPLES = 1 << 26
QUANTILES = (1.0e-5, 1.0e-4, 0.001, 0.01, 0.05, 0.50, 0.95, 0.99, 0.999, 0.9999, 0.99999)
#: Samples that must lie beyond a tail quantile before it is reported.
MIN_TAIL_SAMPLES = 10
#: Resolution of SciPy's Sobol sequence. Points sit on multiples of this, zero
#: included, so half a cell is added to keep the normal quantiles finite.
_SOBOL_CELL = 2.0**-30

PARAMETERS = tuple(name for name, *_ in PERTURBATION_SPECS)


class Outcome(NamedTuple):
    """One number per trajectory."""

    name: str
    units: str
    field: str
    reduction: str
    #: The end of the distribution a summary should show.
    adverse_tail: str = "high"


OUTCOMES = (
    Outcome("peak_power_fraction", "fraction", "power", "max"),
    Outcome("peak_fuel_temperature_c", "C", "fuel", "max"),
    Outcome("peak_graphite_temperature_c", "C", "graphite", "max"),
    Outcome("peak_corrosion_index", "index", "corrosion", "max"),
    Outcome("minimum_core_delayed_neutron_source_fraction", "fraction", "delayed_source", "min", "low"),
    Outcome("final_power_fraction", "fraction", "power", "last"),
    Outcome("final_total_reactivity_pcm", "pcm", "reactivity", "last"),
)


def scale_events(
    events: Sequence[Mapping[str, Any]], severity: float, nominal: Mapping[str, float]
) -> Sequence[Mapping[str, Any]]:
    """Events whose controls depart ``severity`` times as far from nominal."""

    def level(control: str, value: Any) -> Any:
        value = nominal[control] + severity * (value - nominal[control])
        if control.endswith(("_fraction", "_multiplier", "_efficiency")):
            value = np.maximum(value, 0.0)
        return np.minimum(value, 1.0) if control.endswith("_efficiency") else value

    def scaled(event: Mapping[str, Any]) -> dict[str, Any]:
        controls = {key: EVENT_ALIASES.get(key, key) for key in event}
        return {
            key: float(level(controls[key], float(value))) if controls[key] in nominal else value
            for key, value in event.items()
        }

    if severity == 1.0:
        return events
    if isinstance(events, RampedEvents):
        changes = {control: (times, level(control, values)) for control, (times, values) in events.changes.items()}
        return RampedEvents(events.times, changes, lambda: [scaled(event) for event in events])
    return [scaled(event) for event in events]


def _scramble(seed: int, replicate: int) -> np.random.Generator:
    return np.random.default_rng([seed, replicate])


def _sobol_normals(seed: int, replicate: int, samples: int, *, dimensions: int) -> np.ndarray:
    # Imported here because the command line loads this module for every command.
    from scipy.special import ndtri
    from scipy.stats import qmc

    points = qmc.Sobol(d=dimensions, scramble=True, seed=_scramble(seed, replicate)).random_base2(
        samples.bit_length() - 1
    )
    return ndtri(points.T + _SOBOL_CELL / 2.0)


def base_design(seed: int, replicate: int, base_samples: int) -> np.ndarray:
    """Standard normals of shape ``(2, parameters, base_samples)``: designs A and B."""
    normals = _sobol_normals(seed, replicate, base_samples, dimensions=2 * len(PARAMETERS))
    return normals.reshape(2, len(PARAMETERS), base_samples)


def perturbation_table(sigmas: Mapping[str, float]) -> np.ndarray:
    """Mean, sigma, lower and upper bound of every parameter, one row each."""
    return np.array(
        [[mean, sigmas[sigma_key], lower, upper] for _, sigma_key, mean, lower, upper in PERTURBATION_SPECS]
    )


def sample_perturbations(sigmas: Mapping[str, float], *, seed: int, samples: int) -> dict[str, np.ndarray]:
    """One Sobol ensemble of every parameter, as the kernels draw it on the device."""
    normals = _sobol_normals(seed, 0, samples, dimensions=len(PARAMETERS))
    return {
        name: np.clip(mean + column * sigma, lower, upper)
        for name, column, (mean, sigma, lower, upper) in zip(PARAMETERS, normals, perturbation_table(sigmas))
    }


def build_design(
    backend: ArrayBackend, uncertainty_model: Mapping[str, float], *, seed: int, replicate: int, base_samples: int
) -> dict[str, Any]:
    """Every perturbation for the trajectories ``[A, B, A with B's column 1, ...]``."""
    blocks = len(PARAMETERS) + 2
    normals = base_design(seed, replicate, base_samples)
    design = {}
    for index, (name, sigma_key, mean, lower, upper) in enumerate(PERTURBATION_SPECS):
        first, second = (
            backend.asarray(np.clip(mean + normals[half, index] * uncertainty_model[sigma_key], lower, upper))
            for half in (0, 1)
        )
        values = backend.tile(first, blocks)
        for block in (1, index + 2):
            values[block * base_samples : (block + 1) * base_samples] = second
        design[name] = values
    return design


@dataclass(frozen=True)
class ReplicateResult:
    """One replicate's statistics, each with one row per outcome, as float64.

    ``first_order`` and ``total_effect`` are variances, not yet divided by the
    variance of the outcome.
    """

    mean: np.ndarray
    variance: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    quantiles: np.ndarray
    first_order: np.ndarray
    total_effect: np.ndarray
    minimum_precursor_inventory: float


def available_quantiles(base_samples: int) -> tuple[float, ...]:
    """Quantiles that ``2 * base_samples`` independent trajectories can resolve."""
    return tuple(
        quantile for quantile in QUANTILES if 2 * base_samples * min(quantile, 1.0 - quantile) >= MIN_TAIL_SAMPLES
    )


def quantile_positions(base_samples: int) -> np.ndarray:
    """Fractional ranks of the available quantiles among ``2 * base_samples`` values.

    These are the median-unbiased ranks (Hyndman and Fan's type 8). The usual
    ``q * (n - 1)`` pulls a tail quantile towards the centre, and averaging
    replicates would narrow the confidence interval around that bias.
    """
    count = 2 * base_samples
    return np.clip(np.array(available_quantiles(base_samples)) * (count + 1 / 3) - 2 / 3, 0, count - 1)


def moments_from_sums(center: np.ndarray, sums: np.ndarray, *, base_samples: int) -> dict[str, np.ndarray]:
    """Mean, variance and Sobol numerators from sums taken about a rounded ``center``.

    Columns of ``sums``: the sums over A and over B, their joint sum of squares,
    then per input with ``d = f(A with column i from B) - f(A)`` the sums of
    ``d``, ``f(B) d`` and ``d * d``. First order is Saltelli's 2010 estimator on
    centred outcomes, total effect is Jansen's. Taking the exact mean out here
    matters: in float32 the rounding of the centre can exceed the spread.
    """
    offset = (sums[:, 0] + sums[:, 1]) / (2 * base_samples)
    change, product, square = np.moveaxis(sums[:, 3:].reshape(len(sums), len(PARAMETERS), 3), -1, 0)
    return {
        "mean": center + offset,
        "variance": np.maximum(sums[:, 2] / (2 * base_samples) - offset**2, 0.0),
        "first_order": (product - offset[:, None] * change) / base_samples,
        "total_effect": square / (2 * base_samples),
    }


def analyze_outcomes(backend: ArrayBackend, outcomes: Sequence[Any], *, base_samples: int) -> dict[str, np.ndarray]:
    """Moments, quantiles and Sobol numerators of trajectories laid out by :func:`build_design`.

    Distributions use A and B only: the mixed designs repeat their rows.
    """
    independent = 2 * base_samples
    positions = quantile_positions(base_samples)
    ranked = backend.order_statistics(
        [values[:independent] for values in outcomes],
        [0, *neighbouring_ranks(positions, independent), independent - 1],
    )
    parts = []
    for values in outcomes:
        center = backend.sum(values[:independent]) / independent
        centred = (values - center).reshape(len(PARAMETERS) + 2, base_samples)
        first, second = centred[0], centred[1]
        change = centred[2:] - first
        parts.extend(
            [
                backend.sum(first).reshape(1),
                backend.sum(second).reshape(1),
                backend.sum(centred[:2] * centred[:2]).reshape(1),
                backend.sum(change, axis=1),
                backend.sum(second * change, axis=1),
                backend.sum(change * change, axis=1),
                center.reshape(1),
            ]
        )
    host_ranked, *host = backend.to_host([ranked, *parts])
    rows = [host[start : start + 7] for start in range(0, len(host), 7)]
    sums = np.stack([np.concatenate([*row[:3], np.stack(row[3:6], axis=1).ravel()]) for row in rows])
    return {
        "minimum": host_ranked[:, 0],
        "maximum": host_ranked[:, -1],
        "quantiles": interpolated_quantiles(positions, host_ranked[:, 1:-1]),
        **moments_from_sums(np.concatenate([row[6] for row in rows]), sums, base_samples=base_samples),
    }


def outcome_offsets(model: EnsembleModel) -> np.ndarray:
    """What the kernels leave out of the fields they carry as deviations, per outcome."""
    held_back = {"fuel": model.steady_fuel_temp_c, "graphite": model.steady_primary_temp_c}
    return np.array([held_back.get(outcome.field, 0.0) for outcome in OUTCOMES])


def _with_offsets(model: EnsembleModel, statistics: dict[str, np.ndarray], *, inventory: float) -> ReplicateResult:
    """Add back what the kernels leave out of fields they carry as deviations."""
    offsets = outcome_offsets(model)
    for name in ("mean", "minimum", "maximum"):
        statistics[name] = statistics[name] + offsets
    statistics["quantiles"] = statistics["quantiles"] + offsets[:, None]
    return ReplicateResult(minimum_precursor_inventory=inventory, **statistics)


class _ArrayWorker:
    """One array backend. Keeps its last design, which consecutive scenarios share."""

    def __init__(self, backend: ArrayBackend, uncertainty_model: Mapping[str, float], *, seed: int, base_samples: int):
        self.backend = backend
        self._uncertainty_model = uncertainty_model
        self._seed = seed
        self._base_samples = base_samples
        self._design: tuple[int, dict[str, Any]] | None = None

    def _shard(self, model: EnsembleModel, replicate: int) -> EnsembleShard:
        if self._design is None or self._design[0] != replicate:
            self._design = None
            self._design = (
                replicate,
                build_design(
                    self.backend,
                    self._uncertainty_model,
                    seed=self._seed,
                    replicate=replicate,
                    base_samples=self._base_samples,
                ),
            )
        trajectories = self._base_samples * (len(PARAMETERS) + 2)
        return EnsembleShard(self.backend, model, self._design[1], samples=trajectories, total_samples=trajectories)

    def run(
        self,
        model: EnsembleModel,
        replicate: int,
        *,
        plan: Sequence[Any] | None = None,
        cancelled: threading.Event | None = None,
    ) -> ReplicateResult:
        shard = self._shard(model, replicate)
        reduced = shard.reduce_trajectories(
            model.plan() if plan is None else plan,
            [(outcome.field, outcome.reduction) for outcome in OUTCOMES],
            cancelled=cancelled,
        )
        inventory = shard.minimum_precursor_inventory()
        # The state is several times the size of what the estimators need.
        del shard
        return _with_offsets(
            model, analyze_outcomes(self.backend, reduced, base_samples=self._base_samples), inventory=inventory
        )

    def load_kernels(self, model: EnsembleModel, replicate: int) -> None:
        """Run every kernel once at full size; see :meth:`EnsembleShard.load_kernels`."""
        moving = next(step for step in model.plan() if step.dt > 0.0)
        with_event = moving._replace(closing_reactivity_pcm=moving.controls.reactivity_pcm + 1.0)
        self.run(model, replicate, plan=[moving, with_event])


class _KernelWorker:
    """One card running whole trajectories in OpenCL kernels, design and statistics included."""

    def __init__(
        self, device: OpenCLDevice, uncertainty_model: Mapping[str, float], *, seed: int, base_samples: int
    ) -> None:
        self.backend = device
        self._seed = seed
        self._base_samples = base_samples
        self._engine = ReplicateEngine(
            device,
            base_samples=base_samples,
            distribution=perturbation_table(uncertainty_model),
        )
        self._replicate: int | None = None

    def run(self, model: EnsembleModel, replicate: int, *, cancelled: threading.Event | None = None) -> ReplicateResult:
        if self._replicate != replicate:
            directions, shifts = sobol_directions(
                2 * len(PARAMETERS), _scramble(self._seed, replicate), bits=self._base_samples.bit_length() - 1
            )
            self._engine.set_design(directions, shifts)
            self._replicate = replicate
        inventory = self._engine.integrate(model, cancelled=cancelled)
        found = self._engine.statistics(quantile_positions(self._base_samples))
        return _with_offsets(
            model,
            {
                "minimum": np.where(np.isnan(found["limits"][:, 1]), np.nan, found["limits"][:, 0]),
                "maximum": found["limits"][:, 1],
                "quantiles": found["quantiles"],
                **moments_from_sums(found["center"], found["sums"], base_samples=self._base_samples),
            },
            inventory=inventory,
        )

    def load_kernels(self, model: EnsembleModel, replicate: int) -> None:
        """Nothing to do: the crash this avoids is in the SYCL runtime, not in OpenCL drivers."""


class _JobBoard:
    """Hands out ``(replicate, model)`` jobs so that a worker rarely changes its design."""

    def __init__(self, *, models: int, replicates: int) -> None:
        self._waiting = {replicate: deque(range(models)) for replicate in range(replicates)}
        self._claimed: set[int] = set()
        self._lock = threading.Lock()

    def next_job(self, current: int) -> tuple[int, int] | None:
        with self._lock:
            open_replicates = [replicate for replicate, models in self._waiting.items() if models]
            if not open_replicates:
                return None
            # The replicate in hand, else an untouched one, else help with the longest.
            untouched = [replicate for replicate in open_replicates if replicate not in self._claimed]
            if current in open_replicates:
                chosen = current
            elif untouched:
                chosen = untouched[0]
            else:
                chosen = max(open_replicates, key=lambda replicate: len(self._waiting[replicate]))
            self._claimed.add(chosen)
            return chosen, self._waiting[chosen].popleft()


def _run_jobs(workers: Sequence[Any], models: Sequence[EnsembleModel], replicates: int) -> list[list[ReplicateResult]]:
    """``result[model][replicate]``, with each job run whole by whichever device is free."""
    board = _JobBoard(models=len(models), replicates=replicates)
    results: dict[tuple[int, int], ReplicateResult] = {}

    def work(number: int, cancelled: threading.Event | None) -> None:
        current = number
        while cancelled is None or not cancelled.is_set():
            job = board.next_job(current)
            if job is None:
                return
            current, index = job
            results[index, current] = workers[number].run(models[index], current, cancelled=cancelled)

    if len(workers) == 1:
        work(0, None)
    else:
        for number, worker in enumerate(workers):
            worker.load_kernels(models[0], number % replicates)
        run_concurrently([partial(work, number) for number in range(len(workers))], name="sensitivity")
    return [[results[index, replicate] for replicate in range(replicates)] for index in range(len(models))]


def _interval(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean over replicates and the half-width of its 95% confidence interval."""
    from scipy.special import stdtrit

    count = values.shape[0]
    half_width = stdtrit(count - 1, 0.975) * values.std(axis=0, ddof=1) / math.sqrt(count)
    return values.mean(axis=0), half_width


def _index_interval(shares: np.ndarray, variance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ratio of the replicates' mean share to their mean variance, with its half-width.

    A mean of per-replicate ratios is biased, and one replicate that happens to
    see no variation at all would dominate it. The width is the delta method's.
    """
    scale = variance.mean()
    index = shares.mean(axis=0) / scale
    _, half_width = _interval((shares - index * variance[:, None]) / scale)
    return index, half_width


def _significant(value: float, digits: int = 6) -> float:
    return float(f"{value:.{digits}g}")


def _estimate(value: float, half_width: float) -> dict[str, float]:
    return {"estimate": _round_float(float(value)), "ci95": _round_float(float(half_width))}


def summarize_replicates(results: Sequence[ReplicateResult], *, base_samples: int, dtype: str) -> dict[str, Any]:
    """Combine independent replicates into estimates with confidence intervals."""
    stacked = {
        name: np.stack([getattr(result, name) for result in results])
        for name in ("mean", "variance", "minimum", "maximum", "quantiles", "first_order", "total_effect")
    }
    quantiles = available_quantiles(base_samples)
    mean, mean_half = _interval(stacked["mean"])
    levels, levels_half = _interval(stacked["quantiles"])
    outcomes: dict[str, Any] = {}
    for row, outcome in enumerate(OUTCOMES):
        variance = stacked["variance"][:, row]
        scale = max(abs(float(mean[row])), 1.0)
        entry: dict[str, Any] = {
            "units": outcome.units,
            "mean": _estimate(mean[row], mean_half[row]),
            "standard_deviation": _significant(math.sqrt(float(variance.mean()))),
            "minimum": _round_float(float(stacked["minimum"][:, row].min())),
            "maximum": _round_float(float(stacked["maximum"][:, row].max())),
            "quantiles": {
                f"p{100.0 * quantile:g}": _estimate(levels[row, column], levels_half[row, column])
                for column, quantile in enumerate(quantiles)
            },
        }
        if variance.mean() <= (float(np.finfo(dtype).eps) * scale) ** 2:
            # Whatever spread there is could be rounding, so there is nothing to attribute.
            entry["status"] = "constant"
        else:
            first, first_half = _index_interval(stacked["first_order"][:, row], variance)
            total, total_half = _index_interval(stacked["total_effect"][:, row], variance)
            entry["status"] = "resolved"
            entry["first_order"] = {
                name: _estimate(first[index], first_half[index]) for index, name in enumerate(PARAMETERS)
            }
            entry["total_effect"] = {
                name: _estimate(total[index], total_half[index]) for index, name in enumerate(PARAMETERS)
            }
            entry["interaction_share"] = _round_float(1.0 - float(first.sum()))
            entry["ranking"] = [PARAMETERS[index] for index in np.argsort(-total, kind="stable")]
        outcomes[outcome.name] = entry
    return outcomes


def sensitivity_checks(
    lowest: np.ndarray, highest: np.ndarray, *, others: Sequence[np.ndarray], inventory: float
) -> dict[str, Any]:
    """Health of outcomes given their extremes, whose last axis follows OUTCOMES."""
    column = {outcome.name: index for index, outcome in enumerate(OUTCOMES)}
    peaks = highest[..., [column["peak_fuel_temperature_c"], column["peak_graphite_temperature_c"]]]
    checks = {
        "finite_outcomes": all(bool(np.all(np.isfinite(values))) for values in (lowest, highest, *others)),
        "precursor_inventory_non_negative": bool(inventory >= -PRECURSOR_NON_NEGATIVE_TOLERANCE),
        "power_within_bounds": bool(
            lowest[..., column["final_power_fraction"]].min() >= 0.0
            and highest[..., column["peak_power_fraction"]].max() <= POWER_FRACTION_CEILING
        ),
        "temperature_within_bounds": bool(peaks.max() <= TEMPERATURE_CEILING_C),
    }
    failures = [name for name, passed in checks.items() if not passed]
    return {"status": "failed" if failures else "ok", "checks": checks, "failures": failures}


def _numerical_checks(results: Sequence[ReplicateResult]) -> dict[str, Any]:
    return sensitivity_checks(
        np.stack([result.minimum for result in results]),
        np.stack([result.maximum for result in results]),
        others=[
            values
            for result in results
            for values in (result.mean, result.variance, result.first_order, result.total_effect)
        ],
        inventory=float(np.min([result.minimum_precursor_inventory for result in results])),
    )


def _bytes_needed(backend: Any, *, base_samples: int, dtype: str, model: EnsembleModel) -> int:
    if isinstance(backend, OpenCLDevice):
        return ReplicateEngine.bytes_needed(backend, base_samples=base_samples, states=state_values(model))
    return estimate_state_bytes(
        samples=base_samples * (len(PARAMETERS) + 2),
        dtype=dtype,
        groups=len(model.groups),
        loop_segments=len(model.loop_segments),
    )


def _fits(backend: Any, *, base_samples: int, dtype: str, model: EnsembleModel) -> bool:
    total = getattr(backend, "device_total_memory_bytes", lambda: None)()
    if total is None:
        return True
    if isinstance(backend, OpenCLDevice):
        largest = ReplicateEngine.largest_buffer_bytes(backend, base_samples=base_samples)
        if largest > backend.device.max_mem_alloc_size:
            return False
    return _bytes_needed(backend, base_samples=base_samples, dtype=dtype, model=model) <= total * MEMORY_HEADROOM


def resolve_base_samples(requested: int | str, *, backend: Any, dtype: str, model: EnsembleModel) -> int:
    """Validate a request, or find the largest design one device can hold for ``"max"``."""
    if requested == "max":
        if getattr(backend, "device_total_memory_bytes", lambda: None)() is None:
            raise BackendUnavailable(f"--base-samples max sizes the design to a GPU, but {backend.name} is not one.")
        count = MAX_BASE_SAMPLES
        while count > MIN_BASE_SAMPLES and not _fits(backend, base_samples=count, dtype=dtype, model=model):
            count //= 2
        return count
    count = int(requested)
    if not MIN_BASE_SAMPLES <= count <= MAX_BASE_SAMPLES or count & (count - 1):
        raise ValueError(
            f"Base samples must be a power of two from {MIN_BASE_SAMPLES} to {MAX_BASE_SAMPLES:,}, not {requested}."
        )
    if not _fits(backend, base_samples=count, dtype=dtype, model=model):
        needed = _bytes_needed(backend, base_samples=count, dtype=dtype, model=model)
        raise BackendUnavailable(
            f"A design of {count:,} base samples needs about {needed / 2**30:.1f} GiB, more than one "
            f"{backend.device_label} can hold. Reduce --base-samples, or use 'max' for the largest that fits."
        )
    return count


def resolve_scenarios(transient_config: dict[str, Any], scenario: str | None) -> list[dict[str, Any]]:
    """The named scenario, the default one, or every one the case declares for ``"all"``."""
    if scenario != "all":
        return [_resolve_scenario(transient_config, scenario)]
    declared = transient_config.get("scenarios") or []
    if not declared:
        return [_resolve_scenario(transient_config, None)]
    return [_resolve_scenario(transient_config, str(item["name"])) for item in declared]


def build_sensitivity_payload(
    config: Any,
    summary: dict[str, Any],
    *,
    scenario: str | None = None,
    severities: Sequence[float] = (1.0,),
    base_samples: int | str = DEFAULT_BASE_SAMPLES,
    replicates: int = DEFAULT_REPLICATES,
    seed: int = 42,
    backend: str = "auto",
    dtype: str = DEFAULT_DTYPE,
    devices: int | str = "auto",
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if replicates < 2:
        raise ValueError("At least two replicates are needed for a confidence interval.")
    if int(seed) < 0:
        raise ValueError("The seed must not be negative.")
    if not severities or any(not math.isfinite(level) or level <= 0.0 for level in severities):
        raise ValueError("Severities must be positive numbers.")
    inputs = resolve_ensemble_inputs(config, summary)
    nominal = nominal_controls(inputs.chemistry)
    levels = list(dict.fromkeys(float(level) for level in severities))
    cases = [
        (resolved, level)
        for resolved in resolve_scenarios(inputs.transient_config, scenario)
        # Without events there is nothing to scale, so every severity is the same run.
        for level in (levels if resolved["events"] else [1.0])
    ]
    models = [
        inputs.model({**resolved, "events": scale_events(resolved["events"], level, nominal)})
        for resolved, level in cases
    ]
    blocks = len(PARAMETERS) + 2

    requested_backend = backend.strip().lower()
    # "max" only means something on a GPU, and any size this large selects one.
    trajectories = MULTI_DEVICE_SAMPLE_FLOOR if base_samples == "max" else blocks * int(base_samples)
    steps = replicates * sum(round(float(case["duration_s"]) / float(case["time_step_s"])) for case, _ in cases)
    selection = resolve_ensemble_backend(
        requested_backend,
        devices=devices,
        samples=trajectories,
        steps=steps,
        dtype=dtype,
        seed=seed,
    )
    if selection.selected not in ENSEMBLE_BACKENDS:
        raise BackendUnavailable(f"Backend {selection.selected} cannot run a sensitivity analysis.")
    if base_samples == "max" and selection.selected not in ENSEMBLE_GPU_BACKENDS:
        raise BackendUnavailable(
            f"--base-samples max sizes the design to a GPU, but {selection.selected} is not one ({selection.reason})."
        )
    primary = create_array_backend(selection.selected, dtype=selection.dtype, seed=seed)
    count = resolve_base_samples(base_samples, backend=primary, dtype=selection.dtype, model=models[0])
    trajectories = blocks * count
    jobs = replicates * len(cases)
    long = isinstance(primary, OpenCLDevice) and trajectories * steps >= 2 * MULTI_DEVICE_KERNEL_WORK[selection.dtype]
    if devices == "auto" and trajectories < MULTI_DEVICE_SAMPLE_FLOOR and not long:
        # The host's share of the work dominates, and threads only take turns at it.
        devices = 1
    backends = select_ensemble_devices(
        primary,
        samples=trajectories * jobs,
        trajectory_steps=trajectories * steps,
        devices=devices,
        dtype=selection.dtype,
        seed=seed,
    )[:jobs]

    for device in backends:
        device.reset_peak_memory_stats()
    started = time.perf_counter()
    worker = _KernelWorker if isinstance(primary, OpenCLDevice) else _ArrayWorker
    workers = [worker(device, inputs.uncertainty_model, seed=seed, base_samples=count) for device in backends]
    results = _run_jobs(workers, models, replicates)
    elapsed = time.perf_counter() - started

    checks = _numerical_checks([result for group in results for result in group])
    if checks["status"] != "ok":
        raise NumericalHealthError(checks, analysis="Sensitivity analysis")
    steps = sum(len(model.plan()) for model in models)
    peaks = [device.max_memory_allocated_bytes() for device in backends]
    payload = {
        "case": config.name,
        "model": SENSITIVITY_MODEL,
        "backend": selection.selected,
        "requested_backend": requested_backend,
        "dtype": selection.dtype,
        "seed": int(seed),
        "design": {
            "sampler": "scrambled_sobol_sequence",
            "base_samples": count,
            "requested_base_samples": base_samples,
            "replicates": replicates,
            "trajectories_per_replicate": trajectories,
            "trajectories": trajectories * jobs,
            "first_order_estimator": "saltelli_2010",
            "total_effect_estimator": "jansen_1999",
            "index_definition": "ratio of replicate means",
            "quantile_definition": "median-unbiased rank q*(n+1/3)-2/3, averaged over replicates",
            "confidence_interval": "95% Student t over independent scrambles",
            "distribution_samples_per_replicate": 2 * count,
        },
        "uncertainty_model": inputs.uncertainty_model,
        "parameters": [
            {
                "name": name,
                "sigma": inputs.uncertainty_model[sigma_key],
                "mean": mean,
                "lower_bound": lower if math.isfinite(lower) else None,
                "upper_bound": upper if math.isfinite(upper) else None,
            }
            for name, sigma_key, mean, lower, upper in PERTURBATION_SPECS
        ],
        "cases": [
            {
                "scenario": resolved["name"],
                "severity": severity,
                # As the case declares it: the events before the severity is applied.
                "definition": scenario_record(resolved),
                "outcomes": summarize_replicates(group, base_samples=count, dtype=selection.dtype),
            }
            for (resolved, severity), group in zip(cases, results)
        ],
        "backend_report": {
            **backend_report_for_selection(selection, seed=seed, backend=primary),
            "memory_budget": {
                "estimated_state_bytes": _bytes_needed(
                    primary, base_samples=count, dtype=selection.dtype, model=models[0]
                ),
                "device_total_bytes": getattr(primary, "device_total_memory_bytes", lambda: None)(),
                "headroom_fraction": MEMORY_HEADROOM,
                "status": "ok",
            },
            "devices": [{"index": device.device_index, "name": device.device_label} for device in backends],
        },
        "runtime_performance": {
            "elapsed_s": _round_float(elapsed),
            "trajectory_steps_per_s": _round_float(trajectories * replicates * steps / max(elapsed, 1.0e-12)),
            "device_count": len(backends),
            "backend_peak_memory_allocated_bytes": max((peak for peak in peaks if peak is not None), default=None),
        },
        "numerical_checks": checks,
    }
    if provenance:
        payload["provenance"] = _sweep_provenance(provenance, payload)
    return payload


def _adverse_tail(outcome: Outcome, quantiles: Mapping[str, Any]) -> dict[str, Any]:
    """The usual 5% level and the farthest resolved one, on the side that matters."""
    levels = list(quantiles)
    usual, farthest = ("p5", levels[0]) if outcome.adverse_tail == "low" else ("p95", levels[-1])
    return {
        "level": usual,
        "value": quantiles[usual]["estimate"],
        "farthest_level": farthest,
        "farthest_value": quantiles[farthest]["estimate"],
    }


def sensitivity_summary(payload: Mapping[str, Any], *, history_path: str) -> dict[str, Any]:
    """What ``summary.json`` and the report show: each outcome's tail and main drivers."""
    return {
        "status": "completed",
        "model": payload["model"],
        "backend": payload["backend"],
        "device": _device_label(payload["backend_report"]),
        "dtype": payload["dtype"],
        "seed": payload["seed"],
        "design": payload["design"],
        "history_path": history_path,
        "cases": [
            {
                "scenario": case["scenario"],
                "severity": case["severity"],
                "outcomes": {
                    outcome.name: {
                        "status": result["status"],
                        "units": result["units"],
                        "mean": result["mean"]["estimate"],
                        "adverse_tail": _adverse_tail(outcome, result["quantiles"]),
                        "drivers": [
                            {"parameter": driver, "total_effect": result["total_effect"][driver]}
                            for driver in result.get("ranking", [])[:3]
                        ],
                    }
                    for outcome in OUTCOMES
                    for result in (case["outcomes"][outcome.name],)
                },
            }
            for case in payload["cases"]
        ],
        "runtime_performance": payload["runtime_performance"],
        "numerical_checks": payload["numerical_checks"],
    }


def run_sensitivity_case(config: Any, bundle: Any, summary: dict[str, Any], **options: Any) -> dict[str, Any]:
    payload = build_sensitivity_payload(config, summary, **options)
    path = bundle.write_json("transient_sensitivity.json", payload)
    summary["transient_sensitivity"] = sensitivity_summary(payload, history_path=_bundle_relative_path(path))
    return payload
