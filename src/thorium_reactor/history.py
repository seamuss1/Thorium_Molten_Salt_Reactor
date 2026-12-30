"""Which steps of a transient go into its recorded history.

A run of three days in steps of a second has 259,201 of them. Recording every
one takes far longer than integrating them and fills a file nobody can plot, so
long runs record a selection. Integration, extremes and health checks still cover
every step.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from thorium_reactor.time_grid import NOMINAL_CONTROLS, control_changes, event_shape, step_ends

#: Runs of up to this many steps record all of them. Longer ones record about as
#: many at an even spacing, and more after an abrupt change.
MAX_HISTORY_RECORDS = 3_601
#: Share of a control's range in the scenario that makes a single event abrupt.
#: Ramps arrive as many events of a small share each.
_ABRUPT_SHARE = 0.05


class HistoryGrid(NamedTuple):
    #: End of every step, the first of them at zero.
    times_s: np.ndarray
    #: Indices into ``times_s`` of the steps to record, in order.
    recorded: np.ndarray

    def recorded_times_s(self) -> list[float]:
        return self.times_s[self.recorded].tolist()


def history_grid(scenario: Mapping[str, Any], *, limit: int = MAX_HISTORY_RECORDS) -> HistoryGrid:
    """The steps of a resolved scenario and which of them to record.

    After an abrupt change the gaps between records double from a single step up
    to the even spacing, so that a spike it causes is not missed.
    """
    times = step_ends(float(scenario["duration_s"]), float(scenario["time_step_s"]), scenario["events"])
    count = len(times)
    if count <= limit:
        return HistoryGrid(times, np.arange(count))
    spacing = math.ceil((count - 1) / (limit - 1))
    chosen = {*range(0, count, spacing), count - 1}
    gaps = [0, *(1 << power for power in range(spacing.bit_length()))]
    for time_s in _abrupt_changes(scenario):
        # The step that ends with the event is the last one before its effect.
        before = int(np.searchsorted(times, time_s, side="right")) - 1
        chosen.update(before + gap for gap in gaps if 0 <= before + gap < count)
    return HistoryGrid(times, np.array(sorted(chosen)))


def _abrupt_changes(scenario: Mapping[str, Any]) -> list[float]:
    """Where the response starts anew: at the beginning, where a ramp begins or ends, and where a control jumps.

    A jump is a change by a good part of the control's range in the scenario.
    """
    found = {0.0}
    for event in scenario.get("declared_events", ()):
        shape = event_shape(event)
        if shape is not None:
            start = float(event["time_s"])
            found.update((start, start + float(event[shape])))
    for control, (times, values) in control_changes(scenario["events"]).items():
        levels = np.concatenate([[NOMINAL_CONTROLS.get(control, math.nan)], values])
        jumps = np.abs(np.diff(levels))
        # A control without a known start jumps at its first event.
        found.update(times[~(jumps <= _ABRUPT_SHARE * (np.nanmax(levels) - np.nanmin(levels)))].tolist())
    return sorted(found)
