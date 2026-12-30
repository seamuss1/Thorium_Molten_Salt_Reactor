"""Shared transient boundaries; events are right-continuous controls.

A scenario may also move a control over time. :func:`expand_events` turns such
an event into plain ones, one per time step, when the scenario is resolved, so
integrators only ever see steps.
"""

import math
import threading
from bisect import bisect_right
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

#: Event keys whose control goes by another name.
EVENT_ALIASES = {"reactivity_step_pcm": "reactivity_pcm", "secondary_sink_temp_offset_c": "sink_temp_offset_c"}

#: Controls in force before any event. ``gas_stripping_efficiency`` is the one
#: control missing here: its nominal value belongs to the chemistry of the case.
NOMINAL_CONTROLS = {
    "reactivity_pcm": 0.0,
    "flow_fraction": 1.0,
    "heat_sink_fraction": 1.0,
    "cleanup_multiplier": 1.0,
    "sink_temp_offset_c": 0.0,
    "redox_setpoint_shift_ev": 0.0,
    "impurity_ingress_multiplier": 1.0,
}
CONTROLS = frozenset((*NOMINAL_CONTROLS, "gas_stripping_efficiency"))

#: Event keys that move the event's controls over time. An event has at most one.
SHAPE_KEYS = ("ramp_s", "exponential_time_constant_s", "coastdown_time_constant_s")
#: An exponential approach ends here, with 2e-9 of the change left.
EXPONENTIAL_END_TIME_CONSTANTS = 20.0

#: Longer event lists are indexed instead of scanned at every step.
_SCANNED_EVENTS = 32


def step_ends(duration: float, step: float, events: Sequence[Mapping]) -> np.ndarray:
    """The end of every time step, after an initial zero-length one at zero."""
    if not math.isfinite(duration) or duration < 0 or not math.isfinite(step) or step <= 0:
        raise ValueError("Transient duration must be finite/non-negative and step finite/positive.")
    declared = _event_times(events)
    if not np.isfinite(declared).all():
        raise ValueError("Event times must be finite.")
    # Declared event/end times take priority over roundoff in i * step. Keep
    # distinct declared events intact, even when deliberately very close.
    anchors = np.unique(np.concatenate([[0.0, duration], declared[(declared >= 0) & (declared <= duration)]]))
    regular = np.arange(1, math.ceil(duration / step)) * step
    regular = regular[regular < duration]
    following = np.searchsorted(anchors, regular)
    distinct = np.ones(len(regular), dtype=bool)
    for anchor in (anchors[following - 1], anchors[following]) if len(regular) else ():
        distinct &= np.abs(regular - anchor) > 4 * np.maximum(np.spacing(regular), np.spacing(anchor))
    return np.sort(np.concatenate([anchors, regular[distinct]]))


def transient_intervals(
    duration: float, step: float, events: Sequence[Mapping]
) -> Iterator[tuple[float, float, float]]:
    """Yield (start, end, dt), including an initial zero-length observation."""
    previous = 0.0
    for end in step_ends(duration, step, events).tolist():
        yield previous, end, end - previous
        previous = end


class RampedEvents(Sequence):
    """The plain events that a scenario with ramps resolves into.

    There is one for nearly every time step, so they are kept as arrays: the
    ``times`` of all events, and the ``changes`` of each control. Dictionaries are
    only made, by ``build``, for code that reads the events one by one.
    """

    def __init__(
        self,
        times: np.ndarray,
        changes: dict[str, tuple[np.ndarray, np.ndarray]],
        build: Callable[[], list[dict[str, Any]]],
    ) -> None:
        self.times = times
        self.changes = changes
        self._build = build

    @cached_property
    def _events(self) -> list[dict[str, Any]]:
        return self._build()

    def __len__(self) -> int:
        return len(self._events)

    def __bool__(self) -> bool:
        return len(self.times) > 0

    def __getitem__(self, index: Any) -> Any:
        return self._events[index]


def _event_times(events: Sequence[Mapping]) -> np.ndarray:
    if isinstance(events, RampedEvents):
        return events.times
    return np.array([float(event["time_s"]) for event in events], dtype=float)


def control_changes(events: Sequence[Mapping]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per control, the times at which it changes and its value from each on."""
    if isinstance(events, RampedEvents):
        return events.changes
    declared: dict[str, tuple[list[int], list[Any]]] = {}
    for position, event in enumerate(events):
        for key, value in event.items():
            if (control := EVENT_ALIASES.get(key, key)) in CONTROLS:
                positions, values = declared.setdefault(control, ([], []))
                positions.append(position)
                values.append(value)
    moments = _event_times(events)
    changes = {}
    for control, (positions, values) in declared.items():
        place, level = np.array(positions), np.array(values, dtype=float)
        times = moments[place]
        # The last event in the list wins, not the last one in time.
        order = np.argsort(times, kind="stable")
        order = order[place[order] == np.maximum.accumulate(place[order])]
        changes[control] = (times[order], level[order])
    return changes


class _LastIndexed(threading.local):
    """The event list this thread applied last. Holding it keeps its identity unique."""

    events: Sequence[Mapping] | None = None
    length = 0
    changes: Mapping[str, tuple[list[float], list[Any]]] = {}


_last_indexed = _LastIndexed()


def apply_events(controls: dict, events: Sequence[Mapping], time: float) -> None:
    """Bring ``controls`` to their values at ``time``.

    A long list is indexed when a thread first meets it, so it must not be
    edited in place between the steps of a run.
    """
    if len(events) > _SCANNED_EVENTS:
        if _last_indexed.events is not events or _last_indexed.length != len(events):
            _last_indexed.changes = {
                control: (times.tolist(), values.tolist())
                for control, (times, values) in control_changes(events).items()
            }
            _last_indexed.events, _last_indexed.length = events, len(events)
        for control, (times, values) in _last_indexed.changes.items():
            count = bisect_right(times, time)
            if count and control in controls:
                controls[control] = float(values[count - 1])
        return
    for event in events:
        if float(event["time_s"]) <= time:
            for key, value in event.items():
                target = EVENT_ALIASES.get(key, key)
                if target in controls:
                    controls[target] = float(value)


@dataclass
class _Ramp:
    """One control on its way from ``start`` to ``target``."""

    key: str
    start_s: float
    start: float
    target: float
    shape: str
    scale_s: float
    #: When a later event on the same control took over.
    superseded_s: float = math.inf

    @property
    def end_s(self) -> float:
        if self.shape == "ramp_s":
            return self.start_s + self.scale_s
        if self.shape == "exponential_time_constant_s":
            return self.start_s + EXPONENTIAL_END_TIME_CONSTANTS * self.scale_s
        return math.inf

    def value(self, time: float) -> float:
        if time >= self.end_s:
            return self.target
        elapsed = (time - self.start_s) / self.scale_s
        if self.shape == "ramp_s":
            remaining = 1.0 - elapsed
        elif self.shape == "exponential_time_constant_s":
            remaining = math.exp(-elapsed)
        else:
            remaining = 1.0 / (1.0 + elapsed)
        return self.target + (self.start - self.target) * remaining

    def means(self, begins: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Exact means over intervals inside the ramp."""
        elapsed, width = (begins - self.start_s) / self.scale_s, (ends - begins) / self.scale_s
        if self.shape == "ramp_s":
            remaining = 1.0 - elapsed - 0.5 * width
        elif self.shape == "exponential_time_constant_s":
            remaining = np.exp(-elapsed) * -np.expm1(-width) / width
        else:
            remaining = np.log1p(width / (1.0 + elapsed)) / width
        return self.target + (self.start - self.target) * remaining


def event_shape(event: Mapping) -> str | None:
    """The key that makes this event move its controls over time, if it has one."""
    return next((key for key in SHAPE_KEYS if key in event), None)


def repeat_schedule(schedule: Mapping) -> list[dict[str, Any]]:
    """The events of every cycle of a schedule, at their times in the scenario."""
    begin, period = float(schedule.get("start_s", 0.0)), float(schedule["period_s"])
    return [
        {**event, "time_s": begin + cycle * period + float(event.get("time_s", 0.0))}
        for cycle in range(int(schedule["cycles"]))
        for event in schedule["events"]
    ]


def expand_events(events: list[dict[str, Any]], duration: float, step: float) -> Sequence[dict[str, Any]]:
    """Replace events that move controls over time by plain ones, one per step.

    ``events`` must be in time order. Each step gets the mean of the control
    over that step. A ramp starts from the value its control has at that moment.
    A later event on the same control, plain or not, ends the ramp there and
    starts from the value it had reached; at equal times the later one in the
    list wins. Other controls of the same event go on. Without any ramp the list
    is returned as it is.
    """
    if not any(map(event_shape, events)):
        return events
    ramps = _resolve_ramps(events)
    ends = [{"time_s": ramp.end_s} for ramp in ramps if ramp.end_s <= min(ramp.superseded_s, duration)]
    edges = step_ends(duration, step, [*events, *ends])
    starts = edges[:-1]
    moves: list[tuple[str, np.ndarray, np.ndarray]] = []
    for ramp in ramps:
        first, last = np.searchsorted(starts, [ramp.start_s, min(ramp.end_s, ramp.superseded_s)])
        times, values = starts[first:last], ramp.means(starts[first:last], edges[first + 1 : last + 1])
        if ramp.end_s < ramp.superseded_s and ramp.end_s <= duration:
            times, values = np.append(times, ramp.end_s), np.append(values, ramp.target)
        moves.append((ramp.key, times, values))
    plain = [event for event in events if event_shape(event) is None]

    def build() -> list[dict[str, Any]]:
        steps: dict[float, dict[str, Any]] = {}
        for key, times, values in moves:
            for time, value in zip(times.tolist(), values.tolist()):
                steps.setdefault(time, {"time_s": time})[key] = value
        # The sort is stable. A plain event that ties with a ramp on the same control
        # either came first in the list or has already ended that ramp.
        return sorted([*plain, *steps.values()], key=lambda event: event["time_s"])

    moments = np.concatenate([_event_times(plain), *(times for _, times, _ in moves)])
    parts: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        control: [change] for control, change in control_changes(plain).items()
    }
    for key, times, values in moves:
        if (control := EVENT_ALIASES.get(key, key)) in CONTROLS:
            parts.setdefault(control, []).append((times, values))
    changes = {}
    for control, pieces in parts.items():
        times, values = (np.concatenate(columns) for columns in zip(*pieces))
        order = np.argsort(times, kind="stable")
        changes[control] = (times[order], values[order])
    return RampedEvents(moments, changes, build)


def _resolve_ramps(events: Sequence[Mapping]) -> list[_Ramp]:
    levels = dict(NOMINAL_CONTROLS)
    active: dict[str, _Ramp] = {}
    ramps = []
    for event in events:
        time, shape = float(event["time_s"]), event_shape(event)
        for key, value in event.items():
            if key == "time_s" or key in SHAPE_KEYS:
                continue
            control = EVENT_ALIASES.get(key, key)
            if control in active:
                ramp = active.pop(control)
                ramp.superseded_s = time
                levels[control] = ramp.value(time)
            if shape is None:
                levels[control] = value
                continue
            if control not in levels:
                raise ValueError(f"A ramp of {control} needs an earlier event that sets the value it starts from.")
            ramps.append(_Ramp(key, time, float(levels[control]), float(value), shape, float(event[shape])))
            active[control] = ramps[-1]
    return ramps
