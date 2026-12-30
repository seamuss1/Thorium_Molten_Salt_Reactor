"""Host side of the per-trajectory kernels in ``kernels/trajectory.cl``."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from typing import Any

import numpy as np

from thorium_reactor.accelerators import BackendUnavailable
from thorium_reactor.ensemble_kernel import (
    QUANTILES,
    RECORDED_FIELDS,
    CampaignCancelled,
    ControlState,
    EnsembleModel,
    EnsembleTrace,
    PlannedStep,
    ShardInventory,
    nominal_controls,
    split_samples,
)
from thorium_reactor.opencl_device import OpenCLDevice
from thorium_reactor.time_grid import control_changes, step_ends

#: Sampled perturbations, in PERTURBATION_SPECS order.
PARAMETERS = 11
#: Values reduce_trajectories() keeps per trajectory.
OUTCOME_COUNT = 7
#: Steps one row of the interval table may cover. It bounds how finely a run can
#: be cut into dispatches; rebuilding the coefficients costs about one step.
MAX_INTERVAL_STEPS = 64
#: Trajectories advanced together: several times what a large card runs at once.
TILE = 1 << 18
#: Steps a sweep records before it takes their percentiles, and trajectory-steps
#: in one such block, which keeps its dispatch short on a slow card.
MAX_BLOCK_STEPS = 256
MAX_BLOCK_WORK = 1 << 28
#: Largest slice of a sweep that shares one set of buffers. Intel's driver does
#: not allocate more than 4 GiB at once.
MAX_SHARD_SAMPLES = 1 << 23
#: Share of a card's memory a run may plan for.
MEMORY_HEADROOM = 0.8
_BIN_BITS = 12
BINS = 1 << _BIN_BITS
#: Neighbouring bins added up when several buffers have to agree on a rank.
_COARSE = 1 << (_BIN_BITS // 2)
_SLOTS = 6
_NO_BRACKET = 0xFFFFFFFF
_SOBOL_BITS = 30
_SUMS = 3 + 3 * PARAMETERS
_SUM_LANES = 8192
#: Trajectories per strip of the recorded steps, and work items per row of them.
LANES = 1024
#: Work items per row where there are only a few long rows.
_WIDE_LANES = 1 << 16
#: Recorded per step and screened per run; see record_trajectories().
_RECORDED = len(RECORDED_FIELDS)
_RUN_EXTREMES = 12


def model_defines(device: OpenCLDevice, model: EnsembleModel) -> dict[str, str]:
    """The model as compile-time constants, folded on the host in float64."""
    baseline, parameters = model.baseline, model.parameters
    depletion, chemistry = model.depletion, model.chemistry
    holdup_days = max(float(depletion["protactinium_holdup_days"]), 0.05)
    breeding = float(depletion["breeding_gain_fraction_per_day"])
    loop_s = float(baseline["loop_residence_time_s"])
    scalars = {
        "CLEANUP_RATE_PER_MULTIPLIER": model.cleanup_rate_per_multiplier_s,
        "VOLATILE_REMOVAL_RATE": model.volatile_removal_rate_s,
        "CORE_RATE": 1.0 / max(float(baseline["core_residence_time_s"]), 1.0e-12),
        "INITIAL_REDOX": model.steady_redox_state_ev - model.target_redox_state_ev,
        "INITIAL_IMPURITY": model.initial_impurity_fraction,
        "INITIAL_CORROSION": model.initial_corrosion_index,
        "DELTA_T_C": float(baseline["steady_state_delta_t_c"]),
        "XENON_REMOVAL": float(depletion["xenon_removal_fraction"]),
        "INGRESS_PER_DAY": float(chemistry["oxidant_ingress_fraction_per_day"]),
        "IMPURITY_CAPTURE": float(chemistry["impurity_capture_efficiency"]),
        "CLEANUP_TURNOVERS_PER_DAY": 1.0 / max(float(baseline["fuel_cycle"].get("cleanup_turnover_days", 14.0)), 0.25),
        "FUEL_RESPONSE_S": float(parameters["fuel_temperature_response_time_s"]),
        "GRAPHITE_RESPONSE_S": float(parameters["graphite_temperature_response_time_s"]),
        "COOLANT_RESPONSE_S": float(parameters["coolant_temperature_response_time_s"]),
        "XENON_RESPONSE_S": float(parameters["xenon_response_time_s"]),
        "POWER_RESPONSE_S": float(parameters["power_response_time_s"]),
        "REDOX_RESPONSE_S": float(chemistry["redox_control_time_days"]) * 86400.0,
        "PROTACTINIUM_RESPONSE_S": holdup_days * 86400.0,
        "PROTACTINIUM_PER_POWER": breeding * holdup_days,
        "BREEDING_PER_DAY": breeding,
        "BURN_PER_DAY": float(depletion["fissile_burn_fraction_per_day_full_power"]),
        "ACTINIDE_SINK_PER_DAY": float(depletion["minor_actinide_sink_fraction_per_day"]),
        "FISSILE_LOW": 0.2 - model.initial_fissile_fraction,
        "FISSILE_HIGH": 1.5 - model.initial_fissile_fraction,
        "CORROSION_PER_EV": float(chemistry["corrosion_acceleration_per_ev"]),
        "REACTIVITY_CONSTANT": float(parameters["depletion_reactivity_worth_pcm_per_fraction"])
        * (model.initial_fissile_fraction - 1.0)
        + float(parameters["chemistry_redox_worth_pcm_per_ev"])
        * (model.target_redox_state_ev - model.steady_redox_state_ev),
        "PRECURSOR_WORTH_PCM": float(parameters["precursor_worth_pcm"]),
        "XENON_WORTH_PCM": float(parameters["xenon_worth_pcm_per_fraction"]),
        "FUEL_FEEDBACK": float(parameters["fuel_temperature_feedback_pcm_per_c"]),
        "GRAPHITE_FEEDBACK": float(parameters["graphite_temperature_feedback_pcm_per_c"]),
        "COOLANT_FEEDBACK": float(parameters["coolant_temperature_feedback_pcm_per_c"]),
        "DEPLETION_WORTH": float(parameters["depletion_reactivity_worth_pcm_per_fraction"]),
        "PROTACTINIUM_WORTH": float(parameters["protactinium_penalty_pcm_per_fraction"]),
        "REDOX_WORTH": float(parameters["chemistry_redox_worth_pcm_per_ev"]),
        "IMPURITY_WORTH": float(parameters["chemistry_impurity_worth_pcm_per_fraction"]),
        "POWER_PER_PCM": 1.0 / max(float(parameters["reactivity_to_power_scale_pcm"]), 1.0),
        "MAX_POWER": float(parameters["max_power_fraction"]),
    }
    tables = {
        "DECAY": [max(float(group["decay_constant_s"]), 1.0e-12) for group in model.groups],
        "SOURCE_DECAY": [float(group["decay_constant_s"]) for group in model.groups],
        "YIELD": [float(group["relative_yield_fraction"]) for group in model.groups],
        "SEGMENT_RATE": [
            1.0 / max(float(segment["residence_fraction"]) * loop_s, 1.0e-12) for segment in model.loop_segments
        ],
        "CLEANUP_WEIGHT": [float(segment["cleanup_weight"]) for segment in model.loop_segments],
    }
    defines = {"LANES": str(LANES), "GROUPS": str(len(model.groups)), "SEGMENTS": str(len(model.loop_segments))}
    defines.update({name: f"({device.literal(value)})" for name, value in scalars.items()})
    defines["MODEL_TABLES"] = " ".join(
        f"constant const REAL {name}[] = {{{', '.join(map(device.literal, values))}}};"
        for name, values in tables.items()
    )
    return defines


def _trajectory_kernels(device: OpenCLDevice, model: EnsembleModel) -> Any:
    # A float64 trajectory does not fit in the usual registers of an Arc Pro B70:
    # with twice as many it runs 1.2 to 1.6 times as fast. In float32 the threads
    # this costs matter more.
    return device.kernels("trajectory.cl", model_defines(device, model), many_registers=device.real == np.float64)


def interval_table(plan: Sequence[PlannedStep], *, longest: int = MAX_INTERVAL_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """Runs of steps with the same controls and dt, as kernel columns and step counts."""
    rows: list[list[float]] = []
    counts: list[int] = []
    previous: tuple[Any, float] | None = None
    for step in plan:
        controls = step.controls
        closes = step.closing_reactivity_pcm != controls.reactivity_pcm
        if previous != (controls, step.dt) or counts[-1] == longest:
            rows.append([step.dt, *controls, controls.reactivity_pcm])
            counts.append(0)
        counts[-1] += 1
        rows[-1][-1] = step.closing_reactivity_pcm
        # The closing value belongs to one step, so that step has to end its row.
        previous = None if closes else (controls, step.dt)
    return np.array(rows), np.array(counts, dtype=np.int32)


def scenario_intervals(
    model: EnsembleModel, *, longest: int = MAX_INTERVAL_STEPS, stops: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """``interval_table(model.plan())`` without a Python object for every step.

    An interval also ends with each step in ``stops``, given in rising order.
    """
    duration, nominal_dt = float(model.scenario["duration_s"]), float(model.scenario["time_step_s"])
    events = model.scenario["events"]
    ends = step_ends(duration, nominal_dt, events)
    starts = np.concatenate([[0.0], ends[:-1]])
    dt = ends - starts
    # Differences of i * step carry roundoff; see EnsembleModel.plan().
    dt[np.isclose(dt, nominal_dt, rtol=1.0e-9, atol=0.0)] = nominal_dt
    nominal, changes = nominal_controls(model.chemistry), control_changes(events)

    def in_force(control: str, times: np.ndarray) -> np.ndarray:
        if control not in changes:
            return np.full(len(times), nominal[control])
        moments, values = changes[control]
        return np.concatenate([[nominal[control]], values])[np.searchsorted(moments, times, side="right")]

    state = np.stack([in_force(control, starts) for control in ControlState._fields])
    # Events at the end of a step already show in that step's reactivity.
    reactivity = state[ControlState._fields.index("reactivity_pcm")]
    closing = in_force("reactivity_pcm", ends)

    fresh = np.ones(len(ends), dtype=bool)
    fresh[1:] = (dt[1:] != dt[:-1]) | (state[:, 1:] != state[:, :-1]).any(axis=0) | (closing != reactivity)[:-1]
    if stops is not None:
        after = np.asarray(stops) + 1
        fresh[after[after < len(ends)]] = True
    # No interval is longer than ``longest``: count steps from the start of each run.
    begins = np.flatnonzero(fresh)
    position = np.arange(len(ends)) - np.repeat(begins, np.diff(begins, append=len(ends)))
    begins = np.flatnonzero(position % longest == 0)
    counts = np.diff(begins, append=len(ends))
    rows = np.column_stack([dt[begins], state[:, begins].T, closing[begins + counts - 1]])
    return rows, counts.astype(np.int32)


def interval_changes(rows: np.ndarray) -> np.ndarray:
    """Per interval, a bit for each control that differs from the interval before.

    The last column's bit says that the reactivity at the end of the interval
    differs from the one during it.
    """
    changed = np.ones(rows.shape, dtype=bool)
    changed[1:] = rows[1:] != rows[:-1]
    changed[:, -1] = rows[:, -1] != rows[:, 1 + ControlState._fields.index("reactivity_pcm")]
    return (changed @ (1 << np.arange(rows.shape[1]))).astype(np.int32)


def state_values(model: EnsembleModel) -> int:
    return 9 + len(model.groups) * (1 + len(model.loop_segments))


class _RecordingPlan:
    """The intervals of a sweep and what it records of each, on one device."""

    def __init__(self, device: OpenCLDevice, model: EnsembleModel, recorded: np.ndarray | None, *, block: int) -> None:
        longest = min(block, MAX_INTERVAL_STEPS)
        rows, self.counts = scenario_intervals(model, longest=longest, stops=recorded)
        if recorded is None:
            self.records = self.counts
        else:
            ends = np.cumsum(self.counts) - 1
            self.records = np.isin(ends, recorded).astype(np.int32)
        rows = rows.astype(device.real)
        self.intervals = device.constant(rows)
        self.changes = device.constant(interval_changes(rows))
        self.steps = device.constant(self.counts)
        self.recorded = device.constant(self.records)


# -- exact order statistics ----------------------------------------------------


def _key_types(device: OpenCLDevice) -> tuple[type, int, type]:
    return (np.uint64, 63, np.float64) if device.real == np.float64 else (np.uint32, 31, np.float32)


def _values_of(keys: np.ndarray, device: OpenCLDevice) -> np.ndarray:
    """The floats that the kernels' ordered() maps to ``keys``."""
    key_type, sign, real = _key_types(device)
    keys = keys.astype(key_type)
    sign_bit = key_type(1) << key_type(sign)
    bits = np.where(keys & sign_bit, keys ^ sign_bit, ~keys)
    values = bits.astype(key_type).view(real).astype(np.float64)
    return np.where(keys == ~key_type(0), np.nan, values)


class RowCounter:
    """Counts the rows of one device buffer for :func:`select_ranks`.

    ``interleaved`` buffers hold strips of ``LANES`` columns, each with all its
    rows; the others hold one row after another.
    """

    def __init__(
        self, device: OpenCLDevice, program: Any, values: Any, *, columns: int, interleaved: bool = False
    ) -> None:
        self.device = device
        self._program = program
        self._values = values
        self.columns = columns
        self._interleaved = interleaved
        self._group = min(LANES, 1 << (int(device.device.max_work_group_size).bit_length() - 1))
        # Enough lanes to fill a card from one long row, and no more than there are values.
        wide = min(max(1 << (columns // 8).bit_length(), self._group), _WIDE_LANES)
        self._lanes = LANES if interleaved else wide
        self._key_type = _key_types(device)[0]

    def _upload(self, values: np.ndarray, dtype: Any) -> Any:
        return self.device.constant(values.astype(dtype))

    def _layout(self, rows: int) -> tuple[Any, ...]:
        pitch, stride = (LANES, LANES * rows) if self._interleaved else (self.columns, self._lanes)
        return self._values, np.uint32(self.columns), np.uint32(pitch), np.uint32(stride)

    def ranges(self, rows: int) -> np.ndarray:
        """``(rows, 2)`` smallest and largest keys."""
        device = self.device
        shape = (rows, self._lanes // self._group, 2)
        buffer = device.buffer(shape, self._key_type)
        local = device.cl.LocalMemory(2 * self._group * np.dtype(self._key_type).itemsize)
        self._program.row_range(device.queue, (self._lanes, rows), (self._group, 1), *self._layout(rows), buffer, local)
        partial = device.read(buffer, shape, self._key_type)
        device.release(buffer)
        return np.stack([partial[..., 0].min(axis=1), partial[..., 1].max(axis=1)], axis=1).astype(np.uint64)

    def _counts(self, histograms: int, launch: Callable[[Any], Any]) -> Any:
        device = self.device
        buffer = device.buffer((histograms, BINS), np.uint32)
        device.cl.enqueue_fill_buffer(device.queue, buffer, np.uint32(0), 0, buffer.size)
        launch(buffer)
        device.queue.flush()
        return buffer

    def count_all(self, bases: np.ndarray, shifts: np.ndarray) -> Any:
        """A device buffer with one histogram per row."""
        device, rows = self.device, len(bases)
        return self._counts(
            rows,
            lambda counts: self._program.count_rows(
                device.queue,
                (self._lanes, rows),
                (self._group, 1),
                *self._layout(rows),
                self._upload(bases, self._key_type),
                self._upload(shifts, np.uint32),
                counts,
                device.cl.LocalMemory(4 * BINS),
            ),
        )

    def count_brackets(self, bases: np.ndarray, shifts: np.ndarray, *, work_rows: np.ndarray, rows: int) -> Any:
        """A device buffer with a histogram per bracket in use, in row-major order.

        Entry ``i`` of ``work_rows`` is the row that brackets ``bases[i]`` belong to.
        """
        device = self.device
        per_row = (shifts != _NO_BRACKET).sum(axis=1)
        return self._counts(
            int(per_row.sum()),
            lambda counts: self._program.count_brackets(
                device.queue,
                (self._lanes, len(bases)),
                (self._group, 1),
                *self._layout(rows),
                self._upload(work_rows, np.uint32),
                self._upload(bases, self._key_type),
                self._upload(shifts, np.uint32),
                self._upload(np.cumsum(per_row) - per_row, np.uint32),
                counts,
            ),
        )

    def coarse_counts(self, counts: Any, coarse: Any) -> None:
        self._program.coarse_counts(self.device.queue, (coarse.size // 4,), None, counts, coarse)

    def pick_stretches(self, stretches: np.ndarray, counts: Any, picked: Any) -> None:
        self._program.pick_stretches(
            self.device.queue, (picked.size // 4,), None, counts, self._upload(stretches, np.uint32), picked
        )

    def locate(self, counts: Any, histograms: np.ndarray, ranks: np.ndarray) -> np.ndarray:
        """``(targets, 2)``: the bin holding each rank and the count before that bin."""
        device = self.device
        found = device.buffer((len(ranks), 2), np.uint32)
        self._program.locate_ranks(
            device.queue,
            (len(ranks),),
            None,
            counts,
            self._upload(histograms, np.uint32),
            self._upload(ranks, np.uint32),
            found,
        )
        result = device.read(found, (len(ranks), 2), np.uint32).astype(np.int64)
        device.release(found)
        return result


def _total(
    counters: Sequence[RowCounter],
    counts: list[Any],
    shape: tuple[int, int],
    launch: Callable[[RowCounter, Any, Any], Any],
) -> np.ndarray:
    """Running sums, along each row, of what ``launch`` writes for the counts of all shards."""
    parts = [counter.device.buffer(shape, np.uint32) for counter in counters]
    for counter, buffer, part in zip(counters, counts, parts):
        launch(counter, buffer, part)
        counter.device.queue.flush()
    total = np.zeros(shape, dtype=np.uint32)
    for counter, part in zip(counters, parts):
        total += counter.device.read(part, shape, np.uint32)
        counter.device.release(part)
    return np.cumsum(total, axis=1, dtype=np.uint32)


def _find(sums: np.ndarray, ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row of running sums, the entry that holds the rank and the sum before it."""
    entry = np.argmax(sums > ranks[:, None], axis=1)
    rows = np.arange(len(ranks))
    return entry, np.where(entry > 0, sums[rows, entry - 1], 0)


def _locate(counters: Sequence[RowCounter], counts: list[Any], histograms: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    """Add up the counts of all shards and find each target rank in them."""
    if len(counts) == 1:
        found = counters[0].locate(counts[0], histograms, ranks)
    else:
        stretches = BINS // _COARSE
        coarse = _total(counters, counts, (counts[0].size // (4 * BINS), stretches), RowCounter.coarse_counts)
        stretch, before = _find(coarse[histograms], ranks)
        wanted = histograms * stretches + stretch
        fine = _total(
            counters, counts, (len(ranks), _COARSE), lambda counter, *buffers: counter.pick_stretches(wanted, *buffers)
        )
        entry, before_entry = _find(fine, ranks - before)
        found = np.stack([stretch * _COARSE + entry, before + before_entry], axis=1)
    for counter, buffer in zip(counters, counts):
        counter.device.release(buffer)
    return found


def _shifts_for(spans: np.ndarray) -> np.ndarray:
    """Smallest shift that brings each span below BINS."""
    shifts = np.zeros(spans.shape, dtype=np.uint64)
    while np.any(wide := (spans >> shifts) >= BINS):
        shifts += wide.astype(np.uint64)
    return shifts


def select_ranks(
    counters: Sequence[RowCounter],
    ranks: Sequence[int],
    *,
    rows: int,
    run: Callable[[Callable[[RowCounter], np.ndarray]], list[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact order statistics of rows that may be spread over several buffers.

    Returns ``(rows, len(ranks))`` values and ``(rows, 2)`` extremes, as float64.
    ``run`` applies a function to every counter, concurrently where that helps.
    """
    device = counters[0].device
    limits = np.stack(run(lambda counter: counter.ranges(rows)))
    low, high = limits[..., 0].min(axis=0), limits[..., 1].max(axis=0)
    wanted = np.asarray(ranks, dtype=np.int64)
    repeats = math.ceil(len(wanted) / _SLOTS)

    targets = len(wanted)
    shift = _shifts_for(high - low)
    found = _locate(
        counters,
        run(lambda counter: counter.count_all(low, shift)),
        np.repeat(np.arange(rows), targets),
        np.tile(wanted, rows),
    ).reshape(rows, targets, 2)
    # Per rank: the bracket [base, base + 2**width) that holds it, and how many
    # values of the row lie below that bracket.
    base = low[:, None] + (found[..., 0].astype(np.uint64) << shift[:, None])
    below = found[..., 1]
    width = np.repeat(shift[:, None], targets, axis=1)

    while np.any(active := width > 0):
        shift = np.where(width > _BIN_BITS, width - np.minimum(width, _BIN_BITS), 0).astype(np.uint64)
        # Ranks that share a bracket share its histogram. Each work row takes _SLOTS ranks.
        fresh = active.copy()
        for column in range(targets):
            for earlier in range(column - column % _SLOTS, column):
                fresh[:, column] &= base[:, earlier] != base[:, column]
        padded = repeats * _SLOTS
        flags = np.zeros((rows, padded), dtype=bool)
        flags[:, :targets] = fresh
        flags = flags.reshape(-1, _SLOTS)
        bases = np.zeros((rows, padded), dtype=np.uint64)
        shifts = np.full((rows, padded), _NO_BRACKET, dtype=np.uint64)
        bases[:, :targets] = np.where(fresh, base, 0)
        shifts[:, :targets] = np.where(fresh, shift, _NO_BRACKET)
        # Close the gaps, so that a work row's histograms are its first slots.
        order = np.argsort(~flags, axis=1, kind="stable")
        bases = np.take_along_axis(bases.reshape(-1, _SLOTS), order, axis=1)
        shifts = np.take_along_axis(shifts.reshape(-1, _SLOTS), order, axis=1)
        histogram = (np.cumsum(flags.ravel()) - 1).reshape(rows, padded)[:, :targets]
        # Finished rows need no further look.
        busy = np.flatnonzero(flags.any(axis=1))
        bases, shifts = bases[busy], shifts[busy]
        for column in range(targets):
            for earlier in range(column - column % _SLOTS, column):
                shared = base[:, earlier] == base[:, column]
                histogram[:, column] = np.where(shared & fresh[:, earlier], histogram[:, earlier], histogram[:, column])
        found = _locate(
            counters,
            run(lambda counter: counter.count_brackets(bases, shifts, work_rows=busy // repeats, rows=rows)),  # noqa: B023
            histogram[active],
            (wanted - below)[active],
        )
        base[active] += found[:, 0].astype(np.uint64) << shift[active]
        below[active] += found[:, 1]
        width = shift
    return _values_of(base, device), _values_of(np.stack([low, high], axis=1), device)


def interpolated_quantiles(positions: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Quantiles at fractional ``positions`` from the values at their floor and ceiling."""
    pairs = selected.reshape(selected.shape[0], len(positions), 2)
    return pairs[..., 0] + (pairs[..., 1] - pairs[..., 0]) * (positions - np.floor(positions))


def neighbouring_ranks(positions: np.ndarray, samples: int) -> list[int]:
    lower = np.floor(positions).astype(int)
    return np.column_stack([lower, np.minimum(lower + 1, samples - 1)]).ravel().tolist()


# -- the sweep -------------------------------------------------------------------


class _SweepShard:
    """Part of a sweep's ensemble, with its state, on one device."""

    def __init__(
        self,
        device: OpenCLDevice,
        model: EnsembleModel,
        perturbations: np.ndarray,
        *,
        plan: _RecordingPlan,
        block_steps: int,
    ) -> None:
        self.device = device
        self.samples = perturbations.shape[1]
        self._model = model
        self._plan = plan
        self._program = _trajectory_kernels(device, model)
        self._statistics = device.kernels("statistics.cl", statistics_defines(device))
        self._design = device.constant(perturbations.astype(device.real))
        self._states = device.buffer((state_values(model), self.samples))
        self._sources = device.buffer(self.samples)
        self._extremes = device.buffer((_RUN_EXTREMES, self.samples))
        self._records = device.buffer((block_steps * _RECORDED, _padded(self.samples)))
        self._throttle = device.throttled()
        self._program.start_trajectories(
            device.queue,
            (self.samples,),
            None,
            self._design,
            np.uint32(self.samples),
            self._states,
            self._sources,
            self._extremes,
        )
        self.counter = RowCounter(device, self._statistics, self._records, columns=self.samples, interleaved=True)

    def inventory(self) -> ShardInventory:
        device, groups, segments = self.device, len(self._model.groups), len(self._model.loop_segments)
        shape = (groups * (1 + segments) + 1, min(_SUM_LANES, self.samples))
        buffer = device.buffer(shape, device.wide)
        self._program.inventory_sums(device.queue, (shape[1],), None, self._states, np.uint32(self.samples), buffer)
        sums = device.read(buffer, shape, device.wide).astype(np.float64).sum(axis=1)
        device.release(buffer)
        held = sums[:-1].reshape(1 + segments, groups)
        return ShardInventory(held[0], held[1:], float(sums[-1]))

    def record(self, first: int, last: int, cancelled: threading.Event) -> None:
        """Advance every trajectory by intervals ``first`` to ``last`` and keep the recorded steps."""
        device, plan, throttle = self.device, self._plan, self._throttle
        kernel = self._program.record_trajectories
        rows = np.uint32(plan.records[first:last].sum() * _RECORDED)
        held = 0
        while first < last:
            if cancelled.is_set():
                raise CampaignCancelled
            allowance = throttle.budget(smallest=float(self.samples * MAX_INTERVAL_STEPS))
            end, work = first, 0.0
            while end < last and (end == first or work + plan.counts[end] * self.samples <= allowance):
                work += float(plan.counts[end] * self.samples)
                end += 1
            throttle.launch(
                lambda: kernel(
                    device.queue,
                    (self.samples,),
                    None,
                    self._design,
                    np.uint32(self.samples),
                    plan.intervals,
                    plan.steps,
                    plan.changes,
                    plan.recorded,
                    np.int32(first),  # noqa: B023
                    np.int32(end),  # noqa: B023
                    self._states,
                    self._sources,
                    self._extremes,
                    self._records,
                    rows,
                    np.uint32(held * _RECORDED),  # noqa: B023
                ),
                units=work,
            )
            held += int(plan.records[first:end].sum())
            first = end

    def finish(self) -> tuple[np.ndarray, float]:
        """Run-wide extremes, one ``[low, high]`` row per entry, and the lowest inventory."""
        device = self.device
        lowest = device.buffer(self.samples)
        self._program.lowest_inventories(
            device.queue, (self.samples,), None, self._states, np.uint32(self.samples), lowest
        )
        rows = RowCounter(device, self._statistics, self._extremes, columns=self.samples).ranges(_RUN_EXTREMES)
        inventory = RowCounter(device, self._statistics, lowest, columns=self.samples).ranges(1)
        device.release(lowest)
        values, inventory_values = _values_of(rows, device), _values_of(inventory, device)
        # NaN sorts last, so it only shows in the largest value.
        values = np.where(np.isnan(values[:, 1:]), np.nan, values)
        return values, float("nan") if np.isnan(inventory_values[0, 1]) else float(inventory_values[0, 0])

    def release(self) -> None:
        self.device.release(self._states, self._sources, self._extremes, self._records)


def statistics_defines(device: OpenCLDevice) -> dict[str, str]:
    return {"PARAMETERS": str(PARAMETERS), "REAL_BITS": str(8 * device.real.itemsize), "COARSE": f"{_COARSE}u"}


def _padded(samples: int) -> int:
    """Columns of the buffer that records ``samples`` trajectories: whole strips of LANES."""
    return math.ceil(samples / LANES) * LANES


def _shard_sizes(samples: int) -> list[int]:
    return split_samples(samples, math.ceil(samples / MAX_SHARD_SAMPLES))


def _sweep_bytes(device: OpenCLDevice, model: EnsembleModel, samples: int) -> tuple[int, int]:
    """What a device holding ``samples`` needs at any rate, and on top for each step of a block."""
    width, sizes = device.real.itemsize, _shard_sizes(samples)
    fixed = samples * (PARAMETERS + state_values(model) + 1 + _RUN_EXTREMES + 1) * width
    # Counts for every rank, and what _total() reads of them.
    histograms = 4 * (BINS + _COARSE) * 2 * len(QUANTILES) * len(sizes)
    return fixed, _RECORDED * (sum(map(_padded, sizes)) * width + histograms)


def sweep_block_steps(device: OpenCLDevice, model: EnsembleModel, *, samples: int) -> int:
    """Steps recorded at a time by a device holding ``samples``, or raise if none fit."""
    width, largest_shard = device.real.itemsize, max(_shard_sizes(samples))
    fixed, per_step = _sweep_bytes(device, model, samples)
    budget = MEMORY_HEADROOM * device.device_total_memory_bytes()
    largest_buffer = int(device.device.max_mem_alloc_size)
    scenario = model.scenario
    steps = min(
        int((budget - fixed) / per_step),
        largest_buffer // (_padded(largest_shard) * _RECORDED * width),
        max(MAX_BLOCK_WORK // largest_shard, 1),
        MAX_BLOCK_STEPS,
        len(step_ends(float(scenario["duration_s"]), float(scenario["time_step_s"]), scenario["events"])),
    )
    if steps < 1 or state_values(model) * largest_shard * width > largest_buffer:
        raise BackendUnavailable(
            f"Ensemble of {samples:,} samples needs about {(fixed + per_step) / 2**30:.1f} GiB of device memory, "
            f"which exceeds {MEMORY_HEADROOM:.0%} of the {device.device_total_memory_bytes() / 2**30:.1f} GiB on "
            f"{device.device_label}. Reduce --samples or use --dtype float32."
        )
    return steps


def sweep_bytes(device: OpenCLDevice, model: EnsembleModel, *, samples: int, block_steps: int) -> int:
    fixed, per_step = _sweep_bytes(device, model, samples)
    return fixed + block_steps * per_step


class DeviceCrew:
    """One thread per card, each working through that card's own shards.

    When one fails, or the user interrupts, ``cancelled`` is set so that the
    others stop instead of finishing work nobody will use.
    """

    def __init__(self, by_device: Sequence[Sequence[Any]]) -> None:
        self.cancelled = threading.Event()
        self._by_device = by_device
        self._pool = ThreadPoolExecutor(max_workers=len(by_device), thread_name_prefix="opencl-sweep")

    def __enter__(self) -> DeviceCrew:
        return self

    def __exit__(self, failure: Any, *details: Any) -> None:
        if failure is not None:
            self.cancelled.set()
        self._pool.shutdown()

    def map(self, task: Callable[[Any], Any]) -> list[Any]:
        """``task`` of every shard, in order."""

        def work(shards: Sequence[Any]) -> list[Any]:
            try:
                return [task(shard) for shard in shards]
            except CampaignCancelled:
                raise
            except BaseException:
                self.cancelled.set()
                raise

        futures = [self._pool.submit(work, shards) for shards in self._by_device]
        # Windows only delivers Ctrl-C between waits.
        while wait(futures, timeout=0.2).not_done:
            pass
        # A card that stopped because another failed is not the news.
        for problem in sorted(filter(None, (future.exception() for future in futures)), key=_is_cancellation):
            raise problem
        return [result for future in futures for result in future.result()]


def _is_cancellation(problem: BaseException) -> bool:
    return isinstance(problem, CampaignCancelled)


def _itself(shard: _SweepShard) -> _SweepShard:
    return shard


def _counter_of(shard: _SweepShard) -> RowCounter:
    return shard.counter


def _blocks(records: np.ndarray, block_steps: int) -> Iterator[tuple[int, int]]:
    """Consecutive ranges of intervals that record at most ``block_steps`` steps each."""
    first, held = 0, 0
    for number, steps in enumerate(records):
        if held + steps > block_steps:
            yield first, number
            first, held = number, 0
        held += int(steps)
    yield first, len(records)


def integrate_sweep(
    devices: Sequence[OpenCLDevice],
    model: EnsembleModel,
    sampled: Iterable[tuple[str, np.ndarray]],
    *,
    samples: int,
    recorded: np.ndarray | None = None,
) -> EnsembleTrace:
    """:func:`~thorium_reactor.ensemble_kernel.integrate_ensemble` with the per-trajectory kernels."""
    setup_start = time.perf_counter()
    perturbations = np.empty((PARAMETERS, samples), dtype=devices[0].real)
    for row, (_, values) in zip(perturbations, sampled, strict=True):
        row[:] = values
    sampling_s = time.perf_counter() - setup_start

    shares = split_samples(samples, len(devices))
    block_steps = min(sweep_block_steps(device, model, samples=share) for device, share in zip(devices, shares))
    reads_before = sum(device.host_transfers for device in devices)
    shards: list[_SweepShard] = []
    start = 0
    for device, share in zip(devices, shares):
        plan = _RecordingPlan(device, model, recorded, block=block_steps)
        for size in _shard_sizes(share):
            shards.append(
                _SweepShard(device, model, perturbations[:, start : start + size], plan=plan, block_steps=block_steps)
            )
            start += size
    by_device = [[shard for shard in shards if shard.device is device] for device in devices]
    positions = np.array(QUANTILES) * (samples - 1)
    ranks = neighbouring_ranks(positions, samples)

    with DeviceCrew(by_device) as crew:

        def every(task: Callable[[Any], Any], pick: Callable[[_SweepShard], Any]) -> list[Any]:
            return crew.map(lambda shard: task(pick(shard)))

        inventories = every(lambda shard: shard.inventory(), _itself)
        inventory = inventories[0]
        for other in inventories[1:]:
            inventory = inventory + other
        setup_s = time.perf_counter() - setup_start - sampling_s

        integrate_start = time.perf_counter()
        bands = []
        for first, last in _blocks(plan.records, block_steps):
            every(lambda shard: shard.record(first, last, crew.cancelled), _itself)  # noqa: B023
            rows = int(plan.records[first:last].sum()) * _RECORDED
            selected, _ = select_ranks(
                [shard.counter for shard in shards],
                ranks,
                rows=rows,
                run=lambda task: every(task, _counter_of),
            )
            bands.append(interpolated_quantiles(positions, selected).reshape(-1, _RECORDED, len(QUANTILES)))
        finished = every(lambda shard: shard.finish(), _itself)
        for shard in shards:
            shard.release()
        integrate_s = time.perf_counter() - integrate_start

    extremes = np.stack([values for values, _ in finished])
    low, high = extremes[..., 0].min(axis=0), extremes[..., 1].max(axis=0)
    # Rows of RUN_EXTREMES: six minima, five maxima, and the minimum protactinium.
    unscreened = [np.nan, np.nan]
    overall = [[low[0], high[6]], [low[1], high[7]], unscreened, [low[4], high[10]], unscreened]
    screened = [[low[2], high[8]], [low[3], high[9]], [low[5], unscreened[1]], [low[11], unscreened[1]]]
    return EnsembleTrace(
        steps=int(plan.counts.sum()),
        bands=np.concatenate(bands),
        recorded_extrema=np.array([overall]),
        screened_extrema=np.array([screened]),
        inventory=inventory,
        minimum_precursor_inventory=float(np.min([value for _, value in finished])),
        shard_samples=shares,
        integrate_s=integrate_s,
        setup_s=setup_s,
        sampling_s=sampling_s,
        host_transfers=sum(device.host_transfers for device in devices) - reads_before,
    )


# -- sensitivity replicates ------------------------------------------------------


def sobol_directions(dimensions: int, scramble: np.random.Generator, *, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Direction numbers and shifts of SciPy's scrambled Sobol sequence.

    Point ``i`` is the shift XORed with the direction numbers at the set bits of
    ``i ^ (i >> 1)``, so the points at powers of two reveal them one at a time.
    """
    from scipy.stats import qmc

    engine = qmc.Sobol(d=dimensions, scramble=True, seed=scramble, bits=_SOBOL_BITS)

    def next_cells() -> np.ndarray:
        return np.rint(engine.random(1)[0] * 2.0**_SOBOL_BITS).astype(np.uint32)

    shift = next_cells()
    directions = np.zeros((dimensions, _SOBOL_BITS), dtype=np.uint32)
    drawn = 1
    for bit in range(bits):
        engine.fast_forward((1 << bit) - drawn)
        directions[:, bit] = next_cells() ^ shift
        if bit:
            directions[:, bit] ^= directions[:, bit - 1]
        drawn = (1 << bit) + 1
    return directions, shift


class _OutcomeIntegrator:
    """Reduces whole trajectories to outcomes, a tile at a time, on one device."""

    def __init__(self, device: OpenCLDevice, *, trajectories: int) -> None:
        self.device = device
        self.trajectories = trajectories
        self._tile = min(TILE, trajectories)
        self._sources = device.buffer(self._tile)
        self._lowest = device.buffer(self._tile)
        self._states: Any = None
        self._compiled: tuple[Any, Any] | None = None
        # Kept from run to run, and with it the measured speed of this card.
        self._throttle = device.throttled()
        self._forget_lowest()

    @staticmethod
    def bytes_needed(device: OpenCLDevice, *, trajectories: int, states: int) -> int:
        return min(TILE, trajectories) * (states + 2) * device.real.itemsize

    def run(
        self,
        model: EnsembleModel,
        design: Any,
        *,
        rows: int,
        outcomes: Sequence[Any],
        cancelled: threading.Event | None = None,
    ) -> None:
        """Queue the work that fills ``outcomes``, without waiting for the last of it."""
        device, throttle = self.device, self._throttle
        kernel = self._kernel(model)
        values = state_values(model)
        if self._states is None or self._states.size < values * self._tile * device.real.itemsize:
            if self._states is not None:
                device.release(self._states)
            self._states = device.buffer((values, self._tile))
        table, counts = scenario_intervals(model)
        table = table.astype(device.real)
        intervals, steps, changes = map(device.constant, (table, counts, interval_changes(table)))
        for first in range(0, self.trajectories, self._tile):
            size = min(self._tile, self.trajectories - first)
            begin = 0
            while begin < len(counts):
                if cancelled is not None and cancelled.is_set():
                    raise CampaignCancelled
                allowance = throttle.budget(smallest=float(size * MAX_INTERVAL_STEPS))
                end, work = begin, 0.0
                while end < len(counts) and (end == begin or work + counts[end] * size <= allowance):
                    work += float(counts[end] * size)
                    end += 1
                arguments = (np.int32(begin), np.int32(end), np.int32(len(counts)))
                throttle.launch(
                    lambda: kernel(
                        device.queue,
                        (size,),  # noqa: B023
                        None,
                        design,
                        np.uint32(rows),
                        np.uint32(first),  # noqa: B023
                        intervals,
                        steps,
                        changes,
                        *arguments,  # noqa: B023
                        self._states,
                        self._sources,
                        *outcomes,
                        self._lowest,
                    ),
                    units=work,
                )
                begin = end

    def _kernel(self, model: EnsembleModel) -> Any:
        """The kernel of this model. The scenario is not compiled in, so runs that differ only there share it."""
        parts = replace(model, scenario={})
        if self._compiled is None or self._compiled[0] != parts:
            self._compiled = parts, _trajectory_kernels(self.device, model).reduce_trajectories
        return self._compiled[1]

    def lowest_inventory(self) -> float:
        """The lowest precursor inventory at the end of any run since the last call."""
        self._throttle.finish()
        lowest = float(np.min(self.device.read(self._lowest, self._tile)))
        self._forget_lowest()
        return lowest

    def _forget_lowest(self) -> None:
        device = self.device
        device.cl.enqueue_fill_buffer(device.queue, self._lowest, device.real.type(np.inf), 0, self._lowest.size)

    def release(self) -> None:
        self.device.release(self._sources, self._lowest)
        if self._states is not None:
            self.device.release(self._states)


def _make_design(
    device: OpenCLDevice, program: Any, design: Any, directions: np.ndarray, shifts: np.ndarray, distribution: Any
) -> None:
    rows = design.size // (len(shifts) * device.real.itemsize)
    program.sobol_design(
        device.queue,
        (rows, len(shifts)),
        None,
        design,
        device.constant(directions),
        device.constant(shifts),
        distribution,
    )


class ReplicateEngine:
    """Runs whole sensitivity replicates on one device, keeping the last design."""

    def __init__(self, device: OpenCLDevice, *, base_samples: int, distribution: np.ndarray) -> None:
        """``distribution`` holds mean, sigma, lower and upper bound per parameter."""
        self.device = device
        self.base_samples = base_samples
        self.trajectories = base_samples * (PARAMETERS + 2)
        self._statistics = device.kernels("statistics.cl", statistics_defines(device))
        self._distribution = device.constant(distribution.astype(device.wide))
        self._design = device.buffer((2 * PARAMETERS, base_samples))
        self._outcomes = [device.buffer(self.trajectories) for _ in range(OUTCOME_COUNT)]
        self._integrator = _OutcomeIntegrator(device, trajectories=self.trajectories)

    @staticmethod
    def largest_buffer_bytes(device: OpenCLDevice, *, base_samples: int) -> int:
        return base_samples * max(2 * PARAMETERS, PARAMETERS + 2) * device.real.itemsize

    @staticmethod
    def bytes_needed(device: OpenCLDevice, *, base_samples: int, states: int) -> int:
        trajectories = base_samples * (PARAMETERS + 2)
        values = 2 * PARAMETERS * base_samples + OUTCOME_COUNT * trajectories
        # Partial sums and histograms add a few mebibytes at any size.
        integrator = _OutcomeIntegrator.bytes_needed(device, trajectories=trajectories, states=states)
        return values * device.real.itemsize + integrator + (8 << 20)

    def set_design(self, directions: np.ndarray, shifts: np.ndarray) -> None:
        _make_design(self.device, self._statistics, self._design, directions, shifts, self._distribution)

    def integrate(self, model: EnsembleModel, *, cancelled: threading.Event | None = None) -> float:
        """Fill the outcome buffers and return the lowest precursor inventory."""
        self._integrator.run(model, self._design, rows=self.base_samples, outcomes=self._outcomes, cancelled=cancelled)
        return self._integrator.lowest_inventory()

    def statistics(self, positions: np.ndarray) -> dict[str, np.ndarray]:
        """Sums, quantiles and extremes of every outcome, as float64.

        ``positions`` are fractional ranks among the trajectories of designs A
        and B, which are the only independent ones.
        """
        device, count = self.device, self.base_samples
        lanes = min(_SUM_LANES, count)
        buffer = device.buffer((_SUMS, lanes), device.wide)
        centers, sums, selected, limits = [], [], [], []
        for outcome in self._outcomes:
            center = float(np.mean(device.read(outcome, min(count, 4096)), dtype=np.float64))
            center = float(device.real.type(center))
            self._statistics.outcome_sums(
                device.queue, (lanes,), None, outcome, np.uint32(count), device.real.type(center), buffer
            )
            centers.append(center)
            sums.append(device.read(buffer, (_SUMS, lanes), device.wide).astype(np.float64).sum(axis=1))
            counter = RowCounter(device, self._statistics, outcome, columns=2 * count)
            values, extremes = select_ranks(
                [counter],
                neighbouring_ranks(positions, 2 * count),
                rows=1,
                run=lambda task: [task(counter)],  # noqa: B023
            )
            selected.append(values[0])
            limits.append(extremes[0])
        device.release(buffer)
        return {
            "center": np.array(centers),
            "sums": np.stack(sums),
            "quantiles": interpolated_quantiles(positions, np.stack(selected)),
            "limits": np.stack(limits),
        }

    def release(self) -> None:
        self.device.release(self._design, *self._outcomes)
        self._integrator.release()


class VariantEngine:
    """Runs one ensemble through many variants of a scenario on one device.

    All variants see the same sampled uncertainties, so that differences between
    them come from the scenario and not from the draw.
    """

    def __init__(
        self,
        device: OpenCLDevice,
        *,
        samples: int,
        variants: int,
        distribution: np.ndarray,
        directions: np.ndarray,
        shifts: np.ndarray,
    ) -> None:
        """``variants`` is how many are held at a time, ``samples`` a power of two."""
        self.device = device
        self.samples = samples
        self.variants = variants
        self._statistics = device.kernels("statistics.cl", statistics_defines(device))
        self._design = device.buffer((PARAMETERS, samples))
        _make_design(
            device,
            self._statistics,
            self._design,
            directions,
            shifts,
            device.constant(distribution.astype(device.wide)),
        )
        self._outcomes = device.buffer((variants * OUTCOME_COUNT, samples))
        width = samples * device.real.itemsize
        self._rows = [self._outcomes.get_sub_region(row * width, width) for row in range(variants * OUTCOME_COUNT)]
        self._integrator = _OutcomeIntegrator(device, trajectories=samples)

    @staticmethod
    def bytes_needed(device: OpenCLDevice, *, samples: int, variants: int, states: int, quantiles: int) -> int:
        rows = variants * OUTCOME_COUNT
        integrator = _OutcomeIntegrator.bytes_needed(device, trajectories=samples, states=states)
        histograms = 4 * BINS * rows * quantiles
        partial_sums = 2 * _SUM_LANES * rows * device.wide.itemsize
        return (PARAMETERS + rows) * samples * device.real.itemsize + integrator + max(histograms, partial_sums)

    def run(
        self,
        models: Iterable[EnsembleModel],
        positions: np.ndarray,
        limits: np.ndarray,
        *,
        cancelled: threading.Event | None = None,
    ) -> dict[str, np.ndarray]:
        """Statistics with leading axes ``(variant, outcome)``, as float64.

        ``limits`` holds one threshold per outcome, NaN for none; ``exceeding``
        counts the trajectories above it.
        """
        device, count = self.device, 0
        for number, model in enumerate(models):
            count = number + 1
            self._integrator.run(
                model,
                self._design,
                rows=self.samples,
                outcomes=self._rows[number * OUTCOME_COUNT : (number + 1) * OUTCOME_COUNT],
                cancelled=cancelled,
            )
        inventory = self._integrator.lowest_inventory()
        rows = count * OUTCOME_COUNT
        counter = RowCounter(device, self._statistics, self._outcomes, columns=self.samples)
        selected, extremes = select_ranks(
            [counter], neighbouring_ranks(positions, self.samples), rows=rows, run=lambda task: [task(counter)]
        )
        lanes = min(_SUM_LANES, self.samples)
        partial = device.buffer((rows, lanes, 2), device.wide)
        self._statistics.row_sums(
            device.queue,
            (lanes, rows),
            None,
            self._outcomes,
            np.uint32(self.samples),
            device.constant(np.tile(limits, count).astype(device.real)),
            partial,
        )
        sums = device.read(partial, (rows, lanes, 2), device.wide).astype(np.float64).sum(axis=1)
        device.release(partial)
        shape = (count, OUTCOME_COUNT)
        return {
            "mean": (sums[:, 0] / self.samples).reshape(shape),
            "exceeding": sums[:, 1].reshape(shape),
            "quantiles": interpolated_quantiles(positions, selected).reshape(*shape, len(positions)),
            "limits": extremes.reshape(*shape, 2),
            "inventory": np.array([inventory]),
        }

    def release(self) -> None:
        for row in self._rows:
            row.release()
        self.device.release(self._design, self._outcomes)
        self._integrator.release()
