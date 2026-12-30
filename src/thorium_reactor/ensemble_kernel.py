"""Vectorized integrator for the transient ensemble, on one device or several.

Same model and time discretization as the pure-Python reference in
``transient_sweep``, arranged for throughput:

* Controls only change at scenario events, so everything derived from them and
  from the sampled perturbations is computed once per control interval.
* Temperatures, fissile inventory and the redox potential are carried as
  deviations from fixed reference values, and the references are added back on
  the host in float64. In float32 the daily-rate burnup increments would
  otherwise vanish against an inventory of 1.
* Nothing is read back inside the step loop. Each step leaves its order
  statistics and extrema on the device, and a block of steps is copied at once.
* An ensemble can be split across devices. Trajectories are independent, so the
  devices never talk to each other; only the percentiles span the whole
  ensemble, and :func:`merge_order_statistics` recovers those exactly.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from thorium_reactor.accelerators import ArrayBackend
from thorium_reactor.time_grid import apply_events, transient_intervals

QUANTILES = (0.05, 0.50, 0.95)
#: Fields whose percentile bands are recorded at every step.
RECORDED_FIELDS = ("power", "fuel", "reactivity", "corrosion", "delayed_source")
#: Fields that are only screened for their extrema.
SCREENED_FIELDS = ("graphite", "coolant", "fissile", "protactinium")
#: Steps launched between host reads. Large enough that the read is negligible,
#: small enough to bound the device queue and the host memory of a long run.
STEPS_PER_TRANSFER = 64
#: Half-width of a shard's order-statistic window, in standard deviations of the
#: rank that a global quantile takes within that shard.
WINDOW_SIGMAS = 10.0
_PENDING_BLOCKS = 4


class ShardMergeError(RuntimeError):
    """A global percentile fell outside the windows the shards reported.

    The windows are :data:`WINDOW_SIGMAS` wide, so chance does not explain it:
    a device computed something wrong, and nothing here can tell which one.
    """

    def __init__(self, quantile: float) -> None:
        super().__init__(
            f"The devices sharing this ensemble disagree about its p{quantile * 100:.0f} by more than sampling can "
            "explain, so at least one of them computed wrong values. Run each device alone to find it "
            "(--devices 1 with ZE_AFFINITY_MASK=0, then 1)."
        )


class ControlState(NamedTuple):
    """Scenario controls in force over one interval."""

    reactivity_pcm: float
    flow_fraction: float
    heat_sink_fraction: float
    cleanup_multiplier: float
    sink_temp_offset_c: float
    redox_setpoint_shift_ev: float
    impurity_ingress_multiplier: float
    gas_stripping_efficiency: float


def nominal_controls(chemistry: Mapping[str, Any]) -> dict[str, float]:
    """Controls in force before any event."""
    return {
        "reactivity_pcm": 0.0,
        "flow_fraction": 1.0,
        "heat_sink_fraction": 1.0,
        "cleanup_multiplier": 1.0,
        "sink_temp_offset_c": 0.0,
        "redox_setpoint_shift_ev": 0.0,
        "impurity_ingress_multiplier": 1.0,
        "gas_stripping_efficiency": float(chemistry["gas_stripping_efficiency"]),
    }


class PlannedStep(NamedTuple):
    time_s: float
    dt: float
    controls: ControlState
    #: Control reactivity at the end of the step, after any event that falls there.
    closing_reactivity_pcm: float


@dataclass(frozen=True)
class EnsembleModel:
    """Host-side description of the model; identical for every shard."""

    baseline: Mapping[str, Any]
    scenario: Mapping[str, Any]
    parameters: Mapping[str, Any]
    depletion: Mapping[str, Any]
    chemistry: Mapping[str, Any]
    groups: Sequence[Mapping[str, Any]]
    loop_segments: Sequence[Mapping[str, Any]]

    @property
    def steady_fuel_temp_c(self) -> float:
        return float(self.baseline["hot_leg_temp_c"])

    @property
    def steady_primary_temp_c(self) -> float:
        return float(self.baseline["average_primary_temp_c"])

    @property
    def _chemistry_baseline(self) -> Mapping[str, Any]:
        return self.baseline.get("chemistry", {})

    @property
    def steady_redox_state_ev(self) -> float:
        return float(self._chemistry_baseline.get("redox_state_ev", self.chemistry["initial_redox_state_ev"]))

    @property
    def target_redox_state_ev(self) -> float:
        return float(self._chemistry_baseline.get("target_redox_state_ev", self.chemistry["target_redox_state_ev"]))

    @property
    def initial_impurity_fraction(self) -> float:
        return float(self._chemistry_baseline.get("impurity_fraction", 0.0))

    @property
    def initial_corrosion_index(self) -> float:
        return float(self._chemistry_baseline.get("corrosion_index", 1.0))

    @property
    def initial_fissile_fraction(self) -> float:
        return float(self.depletion["initial_fissile_inventory_fraction"])

    @property
    def volatile_removal_rate_s(self) -> float:
        turnover_s = float(self.baseline["cleanup_turnover_s"])
        return float(self.depletion["volatile_removal_efficiency"]) / max(turnover_s * 6.0, 1.0)

    @property
    def cleanup_rate_per_multiplier_s(self) -> float:
        return float(self.baseline["cleanup_removal_efficiency"]) / max(float(self.baseline["cleanup_turnover_s"]), 1.0)

    def plan(self) -> list[PlannedStep]:
        """Resolve the time grid and the controls of every step on the host."""
        events = self.scenario["events"]
        nominal_dt = float(self.scenario["time_step_s"])
        controls = nominal_controls(self.chemistry)
        steps = []
        for start_s, time_s, dt in transient_intervals(float(self.scenario["duration_s"]), nominal_dt, events):
            apply_events(controls, events, start_s)
            in_force = ControlState(**controls)
            apply_events(controls, events, time_s)
            # Differences of i * step carry roundoff. Treating those as distinct
            # step sizes would rebuild the interval coefficients at every step.
            if math.isclose(dt, nominal_dt, rel_tol=1.0e-9):
                dt = nominal_dt
            steps.append(PlannedStep(time_s, dt, in_force, controls["reactivity_pcm"]))
        return steps


class _State(NamedTuple):
    power: Any
    fuel: Any
    graphite: Any
    coolant: Any
    xenon: Any
    protactinium: Any
    fissile: Any
    redox: Any
    impurity: Any
    corrosion: Any
    core: Any
    segments: tuple[Any, ...]


class _Coefficients(NamedTuple):
    """Per-sample coefficients that hold while the controls and dt hold."""

    fuel_gain: Any
    fuel_bias: Any
    coolant_gain: Any
    coolant_bias: Any
    segment_exchange: tuple[Any, ...]
    segment_inverse_diagonal: tuple[Any, ...]
    segment_core_response: tuple[Any, ...]
    core_inverse_diagonal: Any
    core_source: Any
    xenon_retention: Any
    redox_drive: Any
    impurity_ingress: Any
    impurity_loss: Any


@dataclass(frozen=True)
class RankWindow:
    """The contiguous ranks one shard reports for one quantile."""

    start: int
    stop: int

    @classmethod
    def around(cls, quantile: float, *, shard_samples: int, total_samples: int) -> RankWindow:
        center = quantile * (shard_samples - 1)
        half_width = 0
        if shard_samples < total_samples:
            # Samples are exchangeable, so the number of a shard's samples below
            # a global quantile is hypergeometric whatever the field looks like.
            share = shard_samples / total_samples
            variance = total_samples * quantile * (1.0 - quantile) * share * (1.0 - share)
            half_width = math.ceil(WINDOW_SIGMAS * math.sqrt(variance)) + 2
        return cls(
            start=max(math.floor(center) - half_width, 0),
            stop=min(math.ceil(center) + half_width + 1, shard_samples),
        )


def merge_order_statistics(
    values: Sequence[np.ndarray],
    windows: Sequence[RankWindow],
    shard_samples: Sequence[int],
    quantile: float,
) -> np.ndarray:
    """Exact linear-interpolated quantile of an ensemble split across shards.

    ``values[k]`` holds shard ``k``'s order statistics for the ranks in
    ``windows[k]`` along its last axis. The pooled windows give the global rank
    directly, provided nothing outside a window belongs inside the answer. That
    is checked rather than assumed: a shard's excluded lower ranks must not lie
    above the result, nor its excluded upper ranks below it.
    """
    total = sum(shard_samples)
    position = quantile * (total - 1)
    skipped = sum(window.start for window in windows)
    lower_index = math.floor(position) - skipped
    upper_index = math.ceil(position) - skipped
    pooled = values[0] if len(values) == 1 else np.sort(np.concatenate(values, axis=-1), axis=-1, kind="stable")
    if lower_index < 0 or upper_index >= pooled.shape[-1]:
        raise ShardMergeError(quantile)
    lower = pooled[..., lower_index]
    upper = pooled[..., upper_index]
    for shard_values, window, samples in zip(values, windows, shard_samples):
        # Written so that NaN passes: a non-finite ensemble has to reach the
        # numerical health checks, which name the failure properly.
        if window.start > 0 and np.any(shard_values[..., 0] > lower):
            raise ShardMergeError(quantile)
        if window.stop < samples and np.any(shard_values[..., -1] < upper):
            raise ShardMergeError(quantile)
    return lower + (upper - lower) * (position - math.floor(position))


@dataclass
class ShardInventory:
    """Ensemble sums of the steady precursor state, as host float64 values."""

    core_by_group: np.ndarray
    segment_by_group: np.ndarray
    core_fraction_sum: float

    def __add__(self, other: ShardInventory) -> ShardInventory:
        return ShardInventory(
            self.core_by_group + other.core_by_group,
            self.segment_by_group + other.segment_by_group,
            self.core_fraction_sum + other.core_fraction_sum,
        )


def _core_exchange_rate_s(baseline: Mapping[str, Any], flow_fraction: Any) -> Any:
    return flow_fraction / max(float(baseline["core_residence_time_s"]), 1.0e-12)


def _segment_exchange_rates_s(
    baseline: Mapping[str, Any], loop_segments: Sequence[Mapping[str, Any]], flow_fraction: Any
) -> list[Any]:
    loop_residence_s = float(baseline["loop_residence_time_s"])
    return [
        flow_fraction / max(float(segment["residence_fraction"]) * loop_residence_s, 1.0e-12)
        for segment in loop_segments
    ]


def _decay_column(backend: ArrayBackend, groups: Sequence[Mapping[str, Any]]) -> Any:
    return backend.asarray([[max(float(group["decay_constant_s"]), 1.0e-12)] for group in groups])


def _source_column(backend: ArrayBackend, groups: Sequence[Mapping[str, Any]]) -> Any:
    """Decay constants as configured. Only the loop solve needs the floor above."""
    return backend.asarray([[float(group["decay_constant_s"])] for group in groups])


def _yield_column(backend: ArrayBackend, groups: Sequence[Mapping[str, Any]]) -> Any:
    return backend.asarray([[float(group["relative_yield_fraction"])] for group in groups])


def steady_precursors(
    backend: ArrayBackend,
    *,
    baseline: Mapping[str, Any],
    groups: Sequence[Mapping[str, Any]],
    loop_segments: Sequence[Mapping[str, Any]],
    flow_fraction: Any,
    cleanup_rate_s: Any,
) -> tuple[Any, tuple[Any, ...]]:
    """Steady core and per-segment inventories at nominal power, each ``(groups, samples)``."""
    decay = _decay_column(backend, groups)
    core_rate_s = _core_exchange_rate_s(baseline, flow_fraction)
    inflow = core_rate_s
    ratios = []
    for segment, rate_s in zip(loop_segments, _segment_exchange_rates_s(baseline, loop_segments, flow_fraction)):
        diagonal = decay + (rate_s + cleanup_rate_s * float(segment["cleanup_weight"]))
        ratios.append(inflow / backend.maximum(diagonal, 1.0e-18))
        inflow = rate_s * ratios[-1]
    core = backend.maximum(_yield_column(backend, groups) / backend.maximum(decay + core_rate_s - inflow, 1.0e-18), 0.0)
    return core, tuple(core * ratio for ratio in ratios)


def sum_inventories(backend: ArrayBackend, core: Any, segments: Sequence[Any]) -> ShardInventory:
    core_total = backend.sum(core, axis=0)
    loop_total = backend.sum(segments[0], axis=0)
    for segment in segments[1:]:
        loop_total = loop_total + backend.sum(segment, axis=0)
    core_fraction = backend.sum(core_total / backend.maximum(core_total + loop_total, 1.0e-12))
    core_sum, fraction_sum, *segment_sums = backend.to_host(
        [backend.sum(core, axis=1), core_fraction, *(backend.sum(segment, axis=1) for segment in segments)]
    )
    return ShardInventory(core_sum, np.stack(segment_sums), float(fraction_sum))


@dataclass
class _Block:
    #: Order statistics of the recorded steps, ``(steps, RECORDED_FIELDS, ranks)``.
    ranked: np.ndarray
    #: ``(steps, SCREENED_FIELDS, [min, max])`` of every step.
    screened: np.ndarray
    #: ``(steps, RECORDED_FIELDS, [min, max])`` of the steps that are not recorded.
    unrecorded: np.ndarray


class EnsembleShard:
    """One device's slice of the ensemble."""

    def __init__(
        self,
        backend: ArrayBackend,
        model: EnsembleModel,
        perturbations: Mapping[str, Any],
        *,
        samples: int,
        total_samples: int,
    ) -> None:
        self.backend = backend
        self.model = model
        self.samples = samples
        self.windows = tuple(
            RankWindow.around(quantile, shard_samples=samples, total_samples=total_samples) for quantile in QUANTILES
        )
        self._ranks = (0, *(rank for window in self.windows for rank in range(window.start, window.stop)), samples - 1)
        self._perturbations = perturbations
        self._coefficients: _Coefficients | None = None
        self._coefficient_key: tuple[ControlState, float] | None = None
        self._control_reactivity: tuple[float, Any] | None = None

        parameters = model.parameters
        self._decay_column = _decay_column(backend, model.groups)
        self._yield_column = _yield_column(backend, model.groups)
        core, segments = steady_precursors(
            backend,
            baseline=model.baseline,
            groups=model.groups,
            loop_segments=model.loop_segments,
            flow_fraction=backend.clip(perturbations["flow_scale"], 0.05, 1.5),
            cleanup_rate_s=self._cleanup_rate_s(1.0),
        )
        source_column = _source_column(backend, model.groups)
        steady_source = backend.maximum(backend.sum(core * source_column, axis=0), 1.0e-12)
        self._source_weights = source_column / steady_source

        feedback_scale = perturbations["temperature_feedback_scale"]
        self._fuel_feedback = float(parameters["fuel_temperature_feedback_pcm_per_c"]) * feedback_scale
        self._graphite_feedback = float(parameters["graphite_temperature_feedback_pcm_per_c"]) * feedback_scale
        self._coolant_feedback = float(parameters["coolant_temperature_feedback_pcm_per_c"]) * feedback_scale
        self._precursor_worth = float(parameters["precursor_worth_pcm"]) * perturbations["precursor_worth_scale"]
        self._xenon_worth = float(parameters["xenon_worth_pcm_per_fraction"]) * perturbations["xenon_worth_scale"]
        self._depletion_worth = float(parameters["depletion_reactivity_worth_pcm_per_fraction"])
        self._protactinium_worth = float(parameters["protactinium_penalty_pcm_per_fraction"])
        self._redox_worth = float(parameters["chemistry_redox_worth_pcm_per_ev"])
        self._impurity_worth = float(parameters["chemistry_impurity_worth_pcm_per_fraction"])
        # Everything in the reactivity sum that does not change during the run.
        self._reactivity_offset = (
            self._depletion_worth * (model.initial_fissile_fraction - 1.0)
            + self._redox_worth * (model.target_redox_state_ev - model.steady_redox_state_ev)
            - self._precursor_worth
            - self._xenon_worth
        )

        def uniform(value: float) -> Any:
            return backend.full((samples,), value)

        self._state = _State(
            power=uniform(1.0),
            fuel=uniform(0.0),
            graphite=uniform(0.0),
            coolant=uniform(0.0),
            xenon=uniform(1.0),
            protactinium=uniform(0.0),
            fissile=uniform(0.0),
            redox=uniform(model.steady_redox_state_ev - model.target_redox_state_ev),
            impurity=uniform(model.initial_impurity_fraction),
            corrosion=uniform(model.initial_corrosion_index),
            core=core,
            segments=segments,
        )

    def inventory(self) -> ShardInventory:
        return sum_inventories(self.backend, self._state.core, self._state.segments)

    # -- control intervals --------------------------------------------------

    def _cleanup_rate_s(self, multiplier: float) -> Any:
        scaled = self.backend.clip(multiplier * self._perturbations["cleanup_scale"], 0.0, 2.5)
        return scaled * self.model.cleanup_rate_per_multiplier_s + self.model.volatile_removal_rate_s

    def _coefficients_for(self, controls: ControlState, dt: float) -> _Coefficients:
        if self._coefficients is None or self._coefficient_key != (controls, dt):
            # Release the previous interval first; the two would otherwise be
            # the largest allocation of the run.
            self._coefficients = None
            self._coefficients = self._build_coefficients(controls, dt)
            self._coefficient_key = (controls, dt)
        return self._coefficients

    def _build_coefficients(self, controls: ControlState, dt: float) -> _Coefficients:
        backend, model, sampled = self.backend, self.model, self._perturbations
        dt_days = dt / 86400.0
        flow_fraction = backend.clip(controls.flow_fraction * sampled["flow_scale"], 0.05, 1.5)
        heat_sink = backend.clip(controls.heat_sink_fraction * sampled["heat_sink_scale"], 0.0, 1.5)
        cleanup_rate_s = self._cleanup_rate_s(controls.cleanup_multiplier)
        gas_stripping = backend.clip(controls.gas_stripping_efficiency * sampled["gas_stripping_scale"], 0.0, 1.0)

        delta_t_c = float(model.baseline["steady_state_delta_t_c"])
        load_per_power = 1.0 / backend.maximum(flow_fraction * backend.maximum(heat_sink, 0.15), 0.05)
        sink_bias_c = controls.sink_temp_offset_c + sampled["sink_temp_bias_c"]

        core_rate_s = _core_exchange_rate_s(model.baseline, flow_fraction)
        exchange, inverse_diagonal, core_response = [], [], []
        inflow = dt * core_rate_s
        segment_rates_s = _segment_exchange_rates_s(model.baseline, model.loop_segments, flow_fraction)
        for segment, rate_s in zip(model.loop_segments, segment_rates_s):
            loss_rate_s = rate_s + cleanup_rate_s * float(segment["cleanup_weight"])
            diagonal = self._decay_column * dt + (1.0 + dt * loss_rate_s)
            inverse_diagonal.append(1.0 / backend.maximum(diagonal, 1.0e-18))
            core_response.append(inflow * inverse_diagonal[-1])
            exchange.append(dt * rate_s)
            inflow = exchange[-1] * core_response[-1]
        core_diagonal = self._decay_column * dt + (1.0 + dt * core_rate_s) - inflow

        capture_per_day = (float(model.chemistry["impurity_capture_efficiency"]) + gas_stripping) / max(
            float(model.baseline["fuel_cycle"].get("cleanup_turnover_days", 14.0)), 0.25
        )
        ingress_per_day = float(model.chemistry["oxidant_ingress_fraction_per_day"]) * backend.clip(
            controls.impurity_ingress_multiplier * sampled["impurity_ingress_scale"], 0.0, 4.0
        )
        return _Coefficients(
            fuel_gain=load_per_power * (delta_t_c * 0.7),
            fuel_bias=sink_bias_c * 0.25 - delta_t_c * 0.7,
            coolant_gain=load_per_power * (delta_t_c * 0.45),
            coolant_bias=sink_bias_c * 0.55 - delta_t_c * 0.45,
            segment_exchange=tuple(exchange),
            segment_inverse_diagonal=tuple(inverse_diagonal),
            segment_core_response=tuple(core_response),
            core_inverse_diagonal=1.0 / backend.maximum(core_diagonal, 1.0e-18),
            core_source=self._yield_column * dt,
            xenon_retention=backend.maximum(
                1.0 - cleanup_rate_s * (float(model.depletion["xenon_removal_fraction"]) * dt), 0.0
            ),
            redox_drive=controls.redox_setpoint_shift_ev + sampled["redox_bias_ev"],
            impurity_ingress=ingress_per_day * dt_days,
            impurity_loss=capture_per_day * -dt_days,
        )

    # -- time stepping ------------------------------------------------------

    def _advance(self, state: _State, dt: float, c: _Coefficients) -> _State:
        """Advance every state but power, which closes on the new reactivity.

        Precursor inventories, power, xenon and impurities start non-negative
        and are only ever combined with non-negative coefficients, so they need
        no clamping here; the final inventories are still checked.
        """
        backend, model, parameters = self.backend, self.model, self.model.parameters

        def relax(current: Any, target: Any, time_constant_s: float) -> Any:
            return backend.lerp(current, target, dt / max(time_constant_s, dt))

        power = state.power
        fuel = relax(
            state.fuel,
            backend.add_product(c.fuel_bias, c.fuel_gain, power),
            float(parameters["fuel_temperature_response_time_s"]),
        )
        graphite = relax(state.graphite, state.fuel * 0.7, float(parameters["graphite_temperature_response_time_s"]))
        coolant = relax(
            state.coolant,
            backend.add_product(c.coolant_bias, c.coolant_gain, power),
            float(parameters["coolant_temperature_response_time_s"]),
        )

        # Implicit Euler around the loop: eliminate the segments in flow order,
        # each as constant + response * core, then close on the core balance.
        constants: list[Any] = []
        for index, inverse_diagonal in enumerate(c.segment_inverse_diagonal):
            inventory = state.segments[index]
            if index:
                inventory = backend.add_product(inventory, c.segment_exchange[index - 1], constants[-1])
            constants.append(inventory * inverse_diagonal)
        core = backend.add_product(state.core, c.core_source, power)
        core = backend.add_product(core, c.segment_exchange[-1], constants[-1]) * c.core_inverse_diagonal
        segments = tuple(
            backend.add_product(constant, response, core)
            for constant, response in zip(constants, c.segment_core_response)
        )

        xenon = relax(state.xenon, power, float(parameters["xenon_response_time_s"])) * c.xenon_retention

        depletion = model.depletion
        breeding_per_day = float(depletion["breeding_gain_fraction_per_day"])
        holdup_days = max(float(depletion["protactinium_holdup_days"]), 0.05)
        dt_days = dt / 86400.0
        protactinium = relax(state.protactinium, power * (breeding_per_day * holdup_days), holdup_days * 86400.0)
        bred = backend.maximum(1.0 - protactinium, 0.0)
        fissile = backend.add_scaled(state.fissile, bred, breeding_per_day * dt_days)
        fissile = backend.add_scaled(
            fissile, power, -float(depletion["fissile_burn_fraction_per_day_full_power"]) * dt_days
        )
        fissile = backend.clip(
            fissile - float(depletion["minor_actinide_sink_fraction_per_day"]) * dt_days,
            0.2 - model.initial_fissile_fraction,
            1.5 - model.initial_fissile_fraction,
        )

        chemistry = model.chemistry
        redox = relax(
            state.redox,
            backend.add_scaled(c.redox_drive, state.impurity, 0.03),
            float(chemistry["redox_control_time_days"]) * 86400.0,
        )
        # Ingress and capture nearly cancel. Folding the loss into one factor of
        # almost 1 would round it the same way at every step in float32.
        impurity_change = backend.add_product(c.impurity_ingress, state.impurity, c.impurity_loss)
        impurity = backend.clip(state.impurity + impurity_change, 0.0, 0.05)
        corrosion = backend.maximum(
            backend.add_scaled(
                impurity * 400.0 + 1.0, backend.maximum(redox, 0.0), float(chemistry["corrosion_acceleration_per_ev"])
            ),
            0.1,
        )
        return _State(
            power, fuel, graphite, coolant, xenon, protactinium, fissile, redox, impurity, corrosion, core, segments
        )

    def _reactivity(self, state: _State, control_reactivity: Any) -> tuple[Any, Any]:
        backend = self.backend
        delayed_source = backend.sum(state.core * self._source_weights, axis=0)
        total = backend.add_product(control_reactivity, self._fuel_feedback, state.fuel)
        total = backend.add_product(total, self._graphite_feedback, state.graphite)
        total = backend.add_product(total, self._coolant_feedback, state.coolant)
        total = backend.add_product(total, self._precursor_worth, delayed_source)
        total = backend.add_product(total, self._xenon_worth, state.xenon)
        total = backend.add_scaled(total, state.fissile, self._depletion_worth)
        total = backend.add_scaled(total, state.protactinium, self._protactinium_worth)
        total = backend.add_scaled(total, state.redox, self._redox_worth)
        total = backend.add_scaled(total, state.impurity, self._impurity_worth)
        return total, delayed_source

    def _control_reactivity_for(self, control_pcm: float) -> Any:
        if self._control_reactivity is None or self._control_reactivity[0] != control_pcm:
            sampled = self._perturbations["event_reactivity_scale"]
            self._control_reactivity = (
                control_pcm,
                self.backend.add_scaled(self._reactivity_offset, sampled, control_pcm),
            )
        return self._control_reactivity[1]

    def _step(self, state: _State, step: PlannedStep) -> tuple[_State, Any, Any]:
        """One step: the new state, its total reactivity and its delayed source."""
        backend, parameters = self.backend, self.model.parameters
        if step.dt > 0.0:
            state = self._advance(state, step.dt, self._coefficients_for(step.controls, step.dt))
        reactivity, delayed_source = self._reactivity(state, self._control_reactivity_for(step.controls.reactivity_pcm))
        power_per_pcm = 1.0 / max(float(parameters["reactivity_to_power_scale_pcm"]), 1.0)
        power_target = backend.clip(reactivity * power_per_pcm + 1.0, 0.02, float(parameters["max_power_fraction"]))
        power = backend.lerp(
            state.power, power_target, step.dt / max(float(parameters["power_response_time_s"]), step.dt)
        )
        if step.closing_reactivity_pcm != step.controls.reactivity_pcm:
            reactivity = backend.add_scaled(
                reactivity,
                self._perturbations["event_reactivity_scale"],
                step.closing_reactivity_pcm - step.controls.reactivity_pcm,
            )
        return state._replace(power=power), reactivity, delayed_source

    def _take(self, state: _State, step: PlannedStep, *, record: bool = True) -> tuple[_State, Any, Any]:
        """One step: the new state, and statistics on the device.

        Those are the order statistics of the recorded fields, or only their
        extrema if the step is not recorded, and the extrema of the others.
        """
        state, reactivity, delayed_source = self._step(state, step)
        fields = (state.power, state.fuel, reactivity, state.corrosion, delayed_source)
        ranked = self.backend.order_statistics(fields, self._ranks) if record else self.backend.extrema(fields)
        screened = self.backend.extrema((state.graphite, state.coolant, state.fissile, state.protactinium))
        return state, ranked, screened

    def load_kernels(self, plan: Sequence[PlannedStep]) -> None:
        """Take one step and discard it, so that every kernel has been used once.

        Must be called for all shards from one thread before any of them runs in
        its own. SYCL runtimes before intel/llvm#19747 and #20124 unpack a GPU
        kernel on first use through state shared between threads; two shards
        reaching the same new kernel together then fail with a zstd error such as
        "Data corruption detected".
        """
        step = next((step for step in plan if step.dt > 0.0), plan[0])
        # An event at the end of the step takes the one branch most steps skip.
        with_event = step._replace(closing_reactivity_pcm=step.controls.reactivity_pcm + 1.0)
        _, ranked, screened = self._take(self._state, with_event)
        self.backend.to_host([ranked, screened])

    def run(self, plan: Sequence[PlannedStep], recorded: Collection[int] | None = None) -> Iterator[_Block]:
        """Integrate the plan, yielding host statistics one block at a time.

        ``recorded`` holds the indices of the steps to record, all by default.
        """
        ranked: list[Any] = []
        unrecorded: list[Any] = []
        screened: list[Any] = []
        for number, step in enumerate(plan):
            record = recorded is None or number in recorded
            self._state, statistics, step_screened = self._take(self._state, step, record=record)
            (ranked if record else unrecorded).append(statistics)
            screened.append(step_screened)
            if len(screened) == STEPS_PER_TRANSFER or number == len(plan) - 1:
                host = self.backend.to_host([*ranked, *unrecorded, *screened])
                middle = len(ranked) + len(unrecorded)
                yield _Block(
                    _stacked(host[: len(ranked)], (len(RECORDED_FIELDS), len(self._ranks))),
                    np.stack(host[middle:]),
                    _stacked(host[len(ranked) : middle], (len(RECORDED_FIELDS), 2)),
                )
                ranked, unrecorded, screened = [], [], []

    def reduce_trajectories(
        self,
        plan: Sequence[PlannedStep],
        reductions: Sequence[tuple[str, str]],
        *,
        cancelled: threading.Event | None = None,
    ) -> list[Any]:
        """Integrate the plan, reducing every trajectory to one value per ``(field, how)``.

        ``how`` is ``"max"`` or ``"min"`` over all steps, or ``"last"``. Fields
        are those of the state plus ``reactivity`` and ``delayed_source``, in
        the kernel's own units: temperatures are deviations from steady state.
        """
        combine = {"max": self.backend.maximum, "min": self.backend.minimum, "last": lambda _, new: new}
        reduced: list[Any] = []
        for number, step in enumerate(plan, start=1):
            self._state, reactivity, delayed_source = self._step(self._state, step)
            derived = {"reactivity": reactivity, "delayed_source": delayed_source}
            values = [derived[name] if name in derived else getattr(self._state, name) for name, _ in reductions]
            reduced = (
                [combine[how](old, new) for (_, how), old, new in zip(reductions, reduced, values)]
                if reduced
                else values
            )
            if number % STEPS_PER_TRANSFER == 0:
                # Nothing to read, but the device queue has to stay bounded.
                self.backend.synchronize()
                if cancelled is not None and cancelled.is_set():
                    raise CampaignCancelled
        return reduced

    def minimum_precursor_inventory(self) -> float:
        backend = self.backend
        minima = backend.to_host([backend.amin(self._state.core), *map(backend.amin, self._state.segments)])
        # np.min, unlike min(), propagates NaN whatever its position.
        return float(np.min([float(value) for value in minima]))


@dataclass
class EnsembleTrace:
    """Whole-ensemble statistics of a finished run, as host float64 arrays."""

    #: Steps integrated, recorded or not.
    steps: int
    #: ``(recorded steps, RECORDED_FIELDS, QUANTILES)``
    bands: np.ndarray
    #: ``(any number of rows, RECORDED_FIELDS, [min, max])``, covering every step between them
    recorded_extrema: np.ndarray
    #: ``(any number of rows, SCREENED_FIELDS, [min, max])``, covering every step between them
    screened_extrema: np.ndarray
    inventory: ShardInventory
    minimum_precursor_inventory: float
    shard_samples: list[int]
    integrate_s: float
    setup_s: float
    sampling_s: float
    host_transfers: int


def split_samples(samples: int, shards: int) -> list[int]:
    share, remainder = divmod(samples, shards)
    return [share + (1 if index < remainder else 0) for index in range(shards)]


def integrate_ensemble(
    backends: Sequence[ArrayBackend],
    model: EnsembleModel,
    sampled: Iterable[tuple[str, np.ndarray]],
    *,
    samples: int,
    recorded: np.ndarray | None = None,
) -> EnsembleTrace:
    """Integrate ``samples`` trajectories across ``backends``.

    ``recorded`` holds the indices of the steps whose percentiles are kept, all
    of them by default. Extremes always cover every step.

    ``sampled`` yields each perturbation for the whole ensemble and every shard
    takes a contiguous slice, so the ensemble is the same however many devices
    share it. Results then agree as far as the device treats every element
    alike. GPUs do; torch on a CPU rounds the last few elements of a vector
    differently, and float32 inventory sums depend on how they are grouped.
    """
    setup_start = time.perf_counter()
    transfers_before = sum(backend.host_transfers for backend in backends)
    shares = split_samples(samples, len(backends))
    bounds = np.cumsum([0, *shares])
    perturbations: list[dict[str, Any]] = [{} for _ in backends]
    sampling_s = 0.0
    mark = time.perf_counter()
    for name, values in sampled:
        sampling_s += time.perf_counter() - mark
        for index, backend in enumerate(backends):
            perturbations[index][name] = backend.asarray(values[bounds[index] : bounds[index + 1]])
        mark = time.perf_counter()
    shards = [
        EnsembleShard(backend, model, sampled_values, samples=share, total_samples=samples)
        for backend, sampled_values, share in zip(backends, perturbations, shares)
    ]
    inventory = shards[0].inventory()
    for shard in shards[1:]:
        inventory = inventory + shard.inventory()
    plan = model.plan()
    setup_s = time.perf_counter() - setup_start - sampling_s

    integrate_start = time.perf_counter()
    bands, extrema, screened = [], [], []
    for blocks in _lockstep(shards, plan, None if recorded is None else set(recorded.tolist())):
        block_bands, block_extrema, block_screened = _merge_block(shards, blocks)
        bands.append(block_bands)
        extrema.append(block_extrema)
        screened.append(block_screened)
    minimum_inventory = float(np.min([shard.minimum_precursor_inventory() for shard in shards]))
    integrate_s = time.perf_counter() - integrate_start
    return EnsembleTrace(
        steps=len(plan),
        bands=np.concatenate(bands),
        recorded_extrema=np.concatenate(extrema),
        screened_extrema=np.concatenate(screened),
        inventory=inventory,
        minimum_precursor_inventory=minimum_inventory,
        shard_samples=shares,
        integrate_s=integrate_s,
        setup_s=setup_s,
        sampling_s=sampling_s,
        host_transfers=sum(backend.host_transfers for backend in backends) - transfers_before,
    )


def _stacked(arrays: Sequence[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    return np.stack(arrays) if arrays else np.empty((0, *shape))


def _lockstep(
    shards: Sequence[EnsembleShard], plan: Sequence[PlannedStep], recorded: Collection[int] | None
) -> Iterator[list[_Block]]:
    """Yield the same block of steps from every shard, integrating them concurrently."""
    if len(shards) == 1:
        for block in shards[0].run(plan, recorded):
            yield [block]
        return

    for shard in shards:
        shard.load_kernels(plan)
    stop = threading.Event()
    # Bounded, so a slow merge holds the devices back instead of filling host memory.
    queues: list[queue.Queue[Any]] = [queue.Queue(maxsize=_PENDING_BLOCKS) for _ in shards]

    def put(target: queue.Queue[Any], item: Any) -> bool:
        while not stop.is_set():
            try:
                target.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def drive(shard: EnsembleShard, target: queue.Queue[Any]) -> None:
        try:
            for block in shard.run(plan, recorded):
                if not put(target, block):
                    return
            put(target, None)
        except BaseException as error:  # handed to the consumer, which re-raises it
            put(target, error)

    with ThreadPoolExecutor(max_workers=len(shards), thread_name_prefix="ensemble-shard") as pool:
        try:
            for shard, target in zip(shards, queues):
                pool.submit(drive, shard, target)
            while True:
                blocks = [target.get() for target in queues]
                for block in blocks:
                    if isinstance(block, BaseException):
                        raise block
                if blocks[0] is None:
                    return
                yield blocks
        finally:
            stop.set()


def _merge_block(
    shards: Sequence[EnsembleShard], blocks: Sequence[_Block]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shard_samples = [shard.samples for shard in shards]
    bands = []
    # Rank 0 leads each shard's row, then the three windows, then the last rank.
    offsets = [1] * len(shards)
    for number, quantile in enumerate(QUANTILES):
        windows = [shard.windows[number] for shard in shards]
        slices = []
        for index, window in enumerate(windows):
            width = window.stop - window.start
            slices.append(blocks[index].ranked[:, :, offsets[index] : offsets[index] + width])
            offsets[index] += width
        bands.append(merge_order_statistics(slices, windows, shard_samples, quantile))
    # Sorting puts NaN last, so only the maximum sees it; np.minimum and
    # np.maximum propagate it, and a NaN maximum invalidates the minimum too.
    lowest = np.min(np.stack([block.ranked[:, :, 0] for block in blocks]), axis=0)
    highest = np.max(np.stack([block.ranked[:, :, -1] for block in blocks]), axis=0)
    lowest = np.where(np.isnan(highest), highest, lowest)
    extrema = np.stack([lowest, highest], axis=-1)
    unrecorded = _merge_extrema([block.unrecorded for block in blocks])
    return (
        np.stack(bands, axis=-1),
        np.concatenate([extrema, unrecorded]),
        _merge_extrema([block.screened for block in blocks]),
    )


def _merge_extrema(parts: Sequence[np.ndarray]) -> np.ndarray:
    return np.stack(
        [np.min([part[..., 0] for part in parts], axis=0), np.max([part[..., 1] for part in parts], axis=0)], axis=-1
    )


class CampaignCancelled(RuntimeError):
    """Another device failed or the user interrupted the run."""


def run_concurrently(tasks: Sequence[Callable[[threading.Event], None]], *, name: str) -> None:
    """Run one task per device until all end, one fails, or the user interrupts.

    Each gets an event that is set as soon as any of that happens, so that the
    cards come free quickly instead of finishing work nobody will use.
    """
    cancelled = threading.Event()

    def guarded(task: Callable[[threading.Event], None]) -> None:
        try:
            task(cancelled)
        except CampaignCancelled:
            pass
        except BaseException:
            cancelled.set()
            raise

    with ThreadPoolExecutor(max_workers=len(tasks), thread_name_prefix=name) as pool:
        try:
            futures = [pool.submit(guarded, task) for task in tasks]
            while wait(futures, timeout=0.2).not_done:
                pass
        finally:
            cancelled.set()
    for future in futures:
        future.result()
