"""Runs a cavity case from ``configs/cavity`` and writes its result bundle."""

from __future__ import annotations

import csv
import io
from collections.abc import Callable
from dataclasses import replace
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np

from thorium_reactor.cavity.run import CavityHistory, CavityRun, closure
from thorium_reactor.cavity.scenario import CavityCase, SpinUp, cavity_config_path, load_cavity_case
from thorium_reactor.cavity.simulation import check_fit
from thorium_reactor.cavity.slabs import Box, can_cut
from thorium_reactor.opencl_device import OpenCLDevice
from thorium_reactor.paths import ResultBundle, atomic_write_text, create_result_bundle, write_npz_with_sidecars
from thorium_reactor.reporting.plots import write_xy_line_chart_svg
from thorium_reactor.runtime_context import build_runtime_context

#: A slab smaller than this is done sooner than its ghost planes are exchanged.
CELLS_PER_DEVICE = 2**21
#: The frames are written with every so many writes of the history.
WRITES_PER_FRAMES = 10
FRAME_UNITS = {
    "temperature_k": ("K", "Temperature"),
    "speed_x_m_s": ("m/s", "Velocity along the lid's motion"),
    "speed_z_m_s": ("m/s", "Velocity upwards"),
    "fission_heat_w_m3": ("W/m3", "Heat from fission"),
    "delayed_neutrons_per_m3_s": ("1/(m3 s)", "Neutrons born by decay of precursors"),
}
PLOTS = {
    "fission_power_w": "Fission power (W)",
    "heat_removed_w": "Heat removed (W)",
    "mean_temperature_k": "Mean temperature (K)",
    "highest_temperature_k": "Highest temperature (K)",
    "rms_speed_m_s": "Root mean square speed (m/s)",
}


def open_devices(wanted: int | str, box: Box) -> list[OpenCLDevice]:
    first = OpenCLDevice()
    matching = first.matching_device_indices()
    if wanted == "auto":
        number = max(1, min(len(matching), box.cells // CELLS_PER_DEVICE))
        while number > 1 and not can_cut(box, number):
            number -= 1
    else:
        number = int(wanted)
    if number > len(matching):
        raise ValueError(f"{number} devices were asked for, but there are {len(matching)} of {first.device_label}.")
    return [first, *(OpenCLDevice(index=index) for index in matching[1:number])]


def on_other_mesh(case: CavityCase, cells: int) -> CavityCase:
    """``case`` on another mesh, with its spin-up on the coarser meshes that still lead there."""
    coarser = [stage for stage in case.spin_up[:-1] if stage.cells < cells]
    # Where no coarser mesh has stirred the salt before, this one has to do all of it.
    seconds = case.spin_up[-1].duration_s if coarser else max(stage.duration_s for stage in case.spin_up)
    return replace(case.on_mesh(cells), spin_up=(*coarser, SpinUp(cells, seconds)))


def run_cavity_case(
    repo_root: Path,
    name: str,
    *,
    run_id: str | None = None,
    cells: int | None = None,
    duration_s: float | None = None,
    devices: int | str = "auto",
    report: Callable[[str], None] | None = None,
) -> tuple[ResultBundle, dict[str, Any]]:
    path = cavity_config_path(repo_root, name)
    case = load_cavity_case(path)
    if cells is not None:
        case = on_other_mesh(case, cells)
    if duration_s is not None:
        if not duration_s > 0.0:
            raise ValueError("The duration must be positive.")
        case = replace(case, duration_s=duration_s)
    opened = open_devices(devices, case.problem.box)
    check_fit(case.problem, opened)
    bundle = create_result_bundle(repo_root, name, run_id)
    bundle.write_text("cavity_case.yaml", path.read_text(encoding="utf-8"))
    bundle.write_json("cavity_run.json", _what_runs(case, opened))
    writes = count(1)

    def write(what: Callable[[str], None], name: str, last: bool) -> None:
        # Someone may have the file open. The run is worth more than one copy of it.
        for attempt in (name, f"{name}_final") if last else (name,):
            try:
                return what(attempt)
            except OSError as error:
                if report is not None:
                    report(f"could not write {attempt} in {bundle.root}: {error}")

    def keep(history: CavityHistory, last: bool) -> None:
        if history.columns:
            write(lambda name: _write_history(bundle, name, history), "cavity_history", last)
        # The cards wait while the frames are compressed, so those are written less often.
        if history.frames and (last or next(writes) % WRITES_PER_FRAMES == 0):
            write(lambda name: _write_frames(bundle, name, case, history), "cavity_frames", last)

    history = CavityRun(case, opened, report=report, keep=keep).execute()
    summary = summarize(case, history, opened)
    summary["runtime"] = build_runtime_context(cwd=repo_root)
    bundle.write_json("cavity_summary.json", summary)
    for column, label in PLOTS.items():
        write_xy_line_chart_svg(
            list(zip(history.columns["time_s"], history.columns[column])),
            bundle.plots_dir / f"cavity_{column}.svg",
            title=case.title,
            x_label="Time (s)",
            y_label=label,
        )
    return bundle, summary


def _what_runs(case: CavityCase, devices: list[OpenCLDevice]) -> dict[str, Any]:
    """The case with whatever the command changed about it."""
    box = case.problem.box
    return {
        "case": case.name,
        "cells": [box.nx, box.ny, box.nz],
        "spin_up": [{"cells": stage.cells, "duration_s": stage.duration_s} for stage in case.spin_up],
        "duration_s": case.duration_s,
        "record_interval_s": case.record_interval_s,
        "frame_interval_s": case.frame_interval_s,
        "courant": case.courant,
        "device": devices[0].device_label,
        "device_count": len(devices),
    }


def summarize(case: CavityCase, history: CavityHistory, devices: list[OpenCLDevice]) -> dict[str, Any]:
    problem, times = case.problem, history.column("time_s")

    def extreme(column: str, pick: Callable[[np.ndarray], Any]) -> dict[str, float]:
        values = history.column(column)
        at = int(pick(values))
        return {"value": float(values[at]), "time_s": float(times[at])}

    return {
        "case": case.name,
        "title": case.title,
        "basis": case.basis,
        "maturity": "research_scaffold",
        "device": devices[0].device_label,
        "device_count": len(devices),
        "dtype": devices[0].dtype_name,
        "cells": [problem.box.nx, problem.box.ny, problem.box.nz],
        "cells_total": problem.box.cells,
        "steps": history.steps,
        "neutron_cycles_per_step": history.neutron_cycles / max(history.steps, 1),
        "duration_s": case.duration_s,
        "spin_up_wall_s": history.spin_up_wall_s,
        "transient_wall_s": history.transient_wall_s,
        "critical_multiplication_factor": history.multiplication,
        "critical_reactivity_scatter_pcm": history.scatter_pcm,
        "largest_courant_number": float(history.column("courant_number").max()),
        "highest_fission_power_w": extreme("fission_power_w", np.argmax),
        "lowest_fission_power_w": extreme("fission_power_w", np.argmin),
        "highest_temperature_k": extreme("highest_temperature_k", np.argmax),
        "highest_mean_temperature_k": extreme("mean_temperature_k", np.argmax),
        "lowest_mean_temperature_k": extreme("mean_temperature_k", np.argmin),
        "highest_speed_m_s": extreme("highest_speed_m_s", np.argmax),
        "final_fission_power_w": history.columns["fission_power_w"][-1],
        "final_decay_heat_w": history.columns["decay_heat_w"][-1],
        "heat_closure_fraction": closure(history, problem),
    }


def _write_history(bundle: ResultBundle, name: str, history: CavityHistory) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(history.columns)
    writer.writerows([f"{value:.7g}" for value in row] for row in zip(*history.columns.values()))
    atomic_write_text(bundle.root / f"{name}.csv", buffer.getvalue())


def _write_frames(bundle: ResultBundle, name: str, case: CavityCase, history: CavityHistory) -> None:
    box = case.problem.box
    arrays = {key: np.stack([frame[key] for frame in history.frames]) for key in history.frames[0]}
    rows, columns = arrays["temperature_k"].shape[1:]
    arrays["time_s"] = np.array(history.frame_times)
    arrays["x_m"] = (np.arange(columns) + 0.5) * box.nx * box.dx / columns
    arrays["z_m"] = (np.arange(rows) + 0.5) * box.nz * box.dz / rows
    descriptions = {
        **{key: (unit, f"{text}, as (time, z, x).") for key, (unit, text) in FRAME_UNITS.items()},
        "time_s": ("s", "Time since the power was let go."),
        "x_m": ("m", "Middle of each column."),
        "z_m": ("m", "Middle of each row, upwards."),
    }
    schema = {
        "schema_version": 1,
        "artifact": f"{name}.npz",
        "arrays": {
            key: {
                "shape": list(values.shape),
                "dtype": str(values.dtype),
                "units": descriptions[key][0],
                "description": descriptions[key][1],
            }
            for key, values in arrays.items()
        },
    }
    write_npz_with_sidecars(
        bundle.root / f"{name}.npz",
        arrays,
        schema,
        title="Cavity Frames",
        notes=["The vertical plane through the middle of the box, averaged over blocks of cells."],
    )
