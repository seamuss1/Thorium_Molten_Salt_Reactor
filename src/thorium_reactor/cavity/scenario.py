"""Cavity cases as they are written down in ``configs/cavity``, and the events they go through."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from thorium_reactor.cavity.problem import CavityProblem, Material, Salt
from thorium_reactor.cavity.slabs import Box
from thorium_reactor.config import ConfigError, load_yaml
from thorium_reactor.paths import safe_path_segment

#: What an event can move: the speed of the lid, and the heat sink relative to its design.
CONTROLS = ("lid_speed_m_s", "cooling_fraction")
#: Vreman's constant for flows along walls, 2.5 times the square of Smagorinsky's 0.1.
EDDY_CONSTANT = 0.025


@dataclass(frozen=True)
class Event:
    """From ``time_s`` on, a control goes to ``value``: linearly over ``ramp_s``, or
    exponentially with ``time_constant_s``, or at once."""

    time_s: float
    control: str
    value: float
    ramp_s: float = 0.0
    time_constant_s: float = 0.0

    def moved(self, before: float, time_s: float) -> float:
        elapsed = time_s - self.time_s
        if elapsed <= 0.0:
            return before
        if self.time_constant_s > 0.0:
            return self.value + (before - self.value) * math.exp(-elapsed / self.time_constant_s)
        if elapsed < self.ramp_s:
            return before + (self.value - before) * elapsed / self.ramp_s
        return self.value


@dataclass(frozen=True)
class SpinUp:
    """A stretch at constant power that brings the salt to its stirred state."""

    cells: int
    duration_s: float


@dataclass(frozen=True)
class CavityCase:
    name: str
    title: str
    basis: str
    problem: CavityProblem
    spin_up: tuple[SpinUp, ...]
    events: tuple[Event, ...]
    duration_s: float
    record_interval_s: float
    frame_interval_s: float
    courant: float

    def control(self, name: str, time_s: float) -> float:
        """The value of a control at ``time_s`` after the power was let go.

        An event starts from where the one before it had brought the control by then, and
        ends that one: an unfinished ramp or decay does not go on underneath.
        """
        value = self.problem.lid_speed if name == "lid_speed_m_s" else 1.0
        events = [event for event in self.events if event.control == name and event.time_s < time_s]
        for event, end in zip(events, [later.time_s for later in events[1:]] + [time_s]):
            value = event.moved(value, end)
        return value

    def on_mesh(self, cells: int) -> CavityCase:
        """This case with ``cells`` along x and cells of the same shape."""
        box = self.problem.box
        ratio = cells / box.nx
        ny, nz = 1 if box.flat else round(box.ny * ratio), round(box.nz * ratio)
        fine = Box(cells, ny, nz, box.dx / ratio, box.dy * box.ny / ny, box.dz * box.nz / nz)
        return replace(self, problem=replace(self.problem, box=fine))


def cavity_config_path(repo_root: Path, name: str) -> Path:
    return repo_root / "configs" / "cavity" / f"{safe_path_segment(name, 'cavity case')}.yaml"


def load_cavity_case(path: Path) -> CavityCase:
    if not path.exists():
        known = sorted(other.stem for other in path.parent.glob("*.yaml") if "salt" in load_yaml(other))
        raise ConfigError(f"There is no cavity case {path.stem!r}; choose from {', '.join(known) or 'none'}.")
    raw = load_yaml(path)
    try:
        return _parse(path, raw)
    except KeyError as error:
        raise ConfigError(f"Cavity case {path} is missing {error}.") from error
    except (TypeError, ValueError) as error:
        raise ConfigError(f"Cavity case {path}: {error}") from error


def _parse(path: Path, raw: Mapping[str, Any]) -> CavityCase:
    size, cells = raw["box"]["size_m"], raw["box"]["cells"]
    if len(size) != 3 or len(cells) != 3:
        raise ValueError("box.size_m and box.cells need three values each, along x, y and z.")
    salt = raw["salt"]
    turbulence = raw.get("turbulence_model", "none")
    if turbulence not in ("none", "vreman"):
        raise ValueError(f"turbulence_model {turbulence!r} is neither none nor vreman.")
    problem = CavityProblem(
        box=Box(*map(int, cells), *(float(length) / int(count) for length, count in zip(size, cells))),
        material=Material.from_config(load_yaml(path.parent / str(raw["nuclear_data"]))),
        salt=Salt(
            density=float(salt["density_kg_m3"]),
            viscosity=float(salt["viscosity_m2_s"]),
            heat_capacity=float(salt["volumetric_heat_capacity_j_m3_k"]),
            expansion=float(salt["expansion_per_k"]),
            prandtl=float(salt["prandtl"]),
            schmidt=float(salt["schmidt"]),
            reference_k=float(salt["reference_temperature_k"]),
            cooling=float(raw["cooling_w_m3_k"]),
        ),
        power_w=float(raw["power_w"]),
        lid_speed=float(raw["lid_speed_m_s"]),
        eddy_constant=EDDY_CONSTANT if turbulence == "vreman" else 0.0,
        decay_heat=tuple(
            (float(group["power_fraction"]), float(group["decay_constant_per_s"]))
            for group in raw.get("decay_heat", ())
        ),
    )
    run = raw["run"]
    case = CavityCase(
        name=str(raw["name"]),
        title=str(raw["title"]),
        basis=str(raw["basis"]),
        problem=problem,
        spin_up=tuple(SpinUp(int(stage["cells"]), float(stage["duration_s"])) for stage in run["spin_up"]),
        events=tuple(sorted((e for entry in raw.get("events", ()) for e in _events(entry)), key=lambda e: e.time_s)),
        duration_s=float(run["duration_s"]),
        record_interval_s=float(run["record_interval_s"]),
        frame_interval_s=float(run["frame_interval_s"]),
        courant=float(run["courant"]),
    )
    if case.name != path.stem:
        raise ValueError(f"name {case.name!r} differs from the name of the file.")
    times = [case.duration_s, case.record_interval_s, case.frame_interval_s, *(s.duration_s for s in case.spin_up)]
    if not all(0.0 < value < math.inf for value in times):
        raise ValueError("Every duration and interval under run must be positive.")
    if not case.spin_up or case.spin_up[-1].cells != problem.box.nx:
        raise ValueError("The last stage of run.spin_up has to have the cells of the box.")
    if not 0.0 < case.courant <= 1.0:
        raise ValueError("run.courant must lie between 0 and 1.")
    return case


def _events(entry: Mapping[str, Any]) -> list[Event]:
    timing = {"time_s", "ramp_s", "time_constant_s"}
    unknown = set(entry) - timing - set(CONTROLS)
    moved = [name for name in CONTROLS if name in entry]
    if unknown or not moved:
        raise ValueError(
            f"An event has a time_s, one of {', '.join(CONTROLS)}, and perhaps ramp_s or time_constant_s; "
            f"got {', '.join(sorted(entry))}."
        )
    shape = {name: float(entry[name]) for name in timing if name in entry}
    if len(shape) == 3 or any(not value >= 0.0 for value in shape.values()):
        raise ValueError("An event needs times that are not negative, and one of ramp_s and time_constant_s at most.")
    return [Event(control=name, value=float(entry[name]), **shape) for name in moved]
