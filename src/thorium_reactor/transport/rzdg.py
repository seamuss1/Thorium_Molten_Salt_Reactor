from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import numpy as np

from thorium_reactor.accelerators import (
    ENSEMBLE_GPU_BACKENDS,
    REFERENCE_DTYPE,
    VECTOR_ARRAY_BACKENDS,
    BackendUnavailable,
    backend_for_device_request,
    create_array_backend,
    find_gpu_backend,
)
from thorium_reactor.opencl_device import OPENCL_BACKEND, OpenCLDevice
from thorium_reactor.paths import write_npz_with_sidecars
from thorium_reactor.precursors import normalize_precursor_groups
from thorium_reactor.transport.stencil import BlockIntegrals, Stencil
from thorium_reactor.transport.tiles import TileKernel, tile_kernel_bytes

FINITE_VOLUME_TRANSPORT_MODEL = "native_rz_finite_volume_ssprk3_v2"
# Import compatibility only; new artifacts always use the accurate v2 model.
RKDG_TRANSPORT_MODEL = FINITE_VOLUME_TRANSPORT_MODEL
TRANSPORT_NPZ_SCHEMA_VERSION = 2
TRANSPORT_BACKENDS = ("auto", OPENCL_BACKEND, *VECTOR_ARRAY_BACKENDS)
#: GPU backends in the order "auto" tries them.
TRANSPORT_GPU_BACKENDS = ENSEMBLE_GPU_BACKENDS

#: Problem size (cells x fields) from which ``backend="auto"`` tries a GPU.
#: An Arc Pro B70 takes 0.11 ms per step up to about this size; numpy on the same
#: host takes 0.32 ms at 38,880 elements and 1.27 ms at 155,520. The shipped
#: cases (38,880 and 10,368 elements) stay on numpy all the same: they solve in
#: a few seconds, of which importing torch would save little.
TRANSPORT_GPU_ELEMENT_THRESHOLD = 131_072

#: Work (cells x fields x steps) from which ``backend="auto"`` tries the OpenCL
#: kernel on a smaller problem. Opening a card and compiling take about a second,
#: numpy about 10 to 20 ns per element and step, and the kernel 0.03 to 0.04 ms
#: per step on an RTX 5060 Ti however small the mesh, or 0.01 ms on an Arc Pro B70.
TRANSPORT_GPU_WORK_THRESHOLD = 100_000_000

#: Smallest share (cells x fields) for which ``devices="auto"`` gives a GPU to
#: itself. It follows from timing PyTorch on one Arc Pro B70. Launching the kernels
#: of a step takes 0.11 ms whatever their size, and the threads driving two cards
#: may have to launch in turn, so two cards can need 0.22 ms per step. One card
#: takes 0.27 ns per element, which for two such shares is 0.28 ms.
TRANSPORT_MULTI_DEVICE_ELEMENT_FLOOR = 524_288
#: The same for the OpenCL kernel. Two Arc Pro B70s against one, whole solves of 15
#: fields: 0.5x at 38,880 values, 1.3x at 622,080, 1.75x at 2.5 million and 1.8x at
#: 10 million.
TRANSPORT_MULTI_DEVICE_TILE_FLOOR = 262_144

#: Share of a GPU's memory a transport solve may plan to use.
TRANSPORT_MEMORY_FRACTION = 0.8

#: Steps advanced between two host/device synchronizations. It bounds the device
#: command queue, and folding each block separately keeps the accumulated
#: integrals free of the drift one running sum picks up over many steps.
TRANSPORT_STEPS_PER_BLOCK = 256

#: Elements per field batch on the numpy kernel. The eleven arrays a batch
#: touches then stay near 1 MB, inside a typical L2 cache.
_NUMPY_BATCH_ELEMENTS = 12_288

#: Elements a torch kernel launch covers at most. Consecutive launches reuse two
#: or three arrays, and a step is fastest while those stay in the GPU's cache. An
#: RTX 5060 Ti (32 MB of it) took 0.6 ns per element and step for launches of 0.6
#: to 1.3 million elements, 1.1 ns at 2.7 million and 1.3 ns at 10 million. An Arc
#: Pro B70 took 0.27 to 0.30 ns from 0.6 to 10 million elements in launches of at
#: most this size.
_TORCH_BATCH_ELEMENTS = 1_048_576

#: Full-width work arrays of a torch batch: two stages, the weighted sum, the
#: scaled source and the diagonal. A positive floor needs the second number more.
_TORCH_WORK_ARRAYS = 5
_TORCH_LIMITER_ARRAYS = 2

DEFAULT_DECAY_HEAT_PRECURSOR_GROUPS: tuple[dict[str, float | str], ...] = (
    {"name": "decay_heat_fast", "decay_constant_s": 0.21, "yield_fraction": 0.38},
    {"name": "decay_heat_medium", "decay_constant_s": 0.030, "yield_fraction": 0.37},
    {"name": "decay_heat_slow", "decay_constant_s": 0.0030, "yield_fraction": 0.25},
)


@dataclass(slots=True)
class RZStructuredMesh:
    radial_edges_m: np.ndarray
    axial_edges_m: np.ndarray

    @property
    def radial_cells(self) -> int:
        return int(self.radial_edges_m.size - 1)

    @property
    def axial_cells(self) -> int:
        return int(self.axial_edges_m.size - 1)

    @property
    def radial_centers_m(self) -> np.ndarray:
        return 0.5 * (self.radial_edges_m[:-1] + self.radial_edges_m[1:])

    @property
    def axial_centers_m(self) -> np.ndarray:
        return 0.5 * (self.axial_edges_m[:-1] + self.axial_edges_m[1:])

    @property
    def dz_m(self) -> float:
        return float(np.min(np.diff(self.axial_edges_m)))

    @property
    def dr_m(self) -> float:
        return float(np.min(np.diff(self.radial_edges_m)))

    @property
    def cell_volumes_m3(self) -> np.ndarray:
        radial_shell_areas = np.pi * (self.radial_edges_m[1:] ** 2 - self.radial_edges_m[:-1] ** 2)
        axial_heights = np.diff(self.axial_edges_m)
        return axial_heights[:, None] * radial_shell_areas[None, :]

    def to_json(self) -> dict[str, Any]:
        return {
            "mesh": "rz_structured",
            "radial_cells": self.radial_cells,
            "axial_cells": self.axial_cells,
            "radial_edges_m": [_round_float(value) for value in self.radial_edges_m],
            "axial_edges_m": [_round_float(value) for value in self.axial_edges_m],
            "radial_extent_m": _round_float(float(self.radial_edges_m[-1])),
            "axial_extent_m": _round_float(float(self.axial_edges_m[-1] - self.axial_edges_m[0])),
            "cell_volume_m3": {
                "min": _round_float(float(np.min(self.cell_volumes_m3))),
                "max": _round_float(float(np.max(self.cell_volumes_m3))),
                "total": _round_float(float(np.sum(self.cell_volumes_m3))),
            },
            "axis_boundary": "finite_no_flux",
            "wall_boundary": "zero_normal_flux",
            "axial_boundary": "upwind_inlet_outlet",
        }


@dataclass(frozen=True, slots=True)
class TransportFieldSpec:
    name: str
    group_set: str
    decay_constant_s: float
    yield_fraction: float


@dataclass(slots=True)
class TransportResult:
    mesh: RZStructuredMesh
    field_specs: list[TransportFieldSpec]
    field_values: np.ndarray
    summary: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _RZOperatorGeometry:
    volumes: np.ndarray
    axial_dz: np.ndarray
    radial_dr: np.ndarray
    radial_shell_areas: np.ndarray
    radial_face_conductance_per_diff: np.ndarray
    axial_face_conductance_per_diff: np.ndarray


class _TransportKernel(Protocol):
    def advance(self, dt: float, steps: int) -> BlockIntegrals: ...

    def store_fields(self, out: np.ndarray) -> None: ...


@dataclass(frozen=True, slots=True)
class _DevicePlan:
    """The devices that will run a problem, one share of the fields each."""

    requested: str
    reason: str
    shares: tuple[slice, ...]
    #: One GPU (or torch) backend per share, or empty for numpy.
    backends: tuple[Any, ...]
    cells: int

    def report(self) -> dict[str, Any]:
        if self.backends:
            primary = self.backends[0]
            details = {"name": primary.name, "device": primary.device_label, "dtype": primary.dtype_name}
            labels = [(int(backend.device_index), backend.device_label) for backend in self.backends]
        else:
            details = {"name": "numpy", "device": "cpu", "dtype": REFERENCE_DTYPE}
            labels = [(0, "cpu")]
        field_counts = [share.stop - share.start for share in self.shares]
        return {
            "requested": self.requested,
            "selected": details["name"],
            "reason": self.reason,
            "elements": sum(field_counts) * self.cells,
            "details": details,
            "devices": [
                {"index": index, "name": name, "fields": count, "elements": count * self.cells}
                for (index, name), count in zip(labels, field_counts)
            ],
        }


def _build_operator_geometry(mesh: RZStructuredMesh) -> _RZOperatorGeometry:
    radial_edges = mesh.radial_edges_m
    axial_edges = mesh.axial_edges_m
    axial_dz = np.diff(axial_edges)
    radial_dr = np.diff(radial_edges)
    radial_shell_areas = np.pi * (radial_edges[1:] ** 2 - radial_edges[:-1] ** 2)
    volumes = axial_dz[:, None] * radial_shell_areas[None, :]
    if mesh.radial_cells > 1:
        r_face = radial_edges[1:-1]
        dr_center = 0.5 * (radial_dr[:-1] + radial_dr[1:])
        radial_conductance = 2.0 * np.pi * axial_dz[:, None] * (r_face / dr_center)[None, :]
    else:
        radial_conductance = np.empty((mesh.axial_cells, 0), dtype=float)
    if mesh.axial_cells > 1:
        dz_center = 0.5 * (axial_dz[:-1] + axial_dz[1:])
        axial_conductance = radial_shell_areas[None, :] / dz_center[:, None]
    else:
        axial_conductance = np.empty((0, mesh.radial_cells), dtype=float)
    return _RZOperatorGeometry(
        volumes=volumes,
        axial_dz=axial_dz,
        radial_dr=radial_dr,
        radial_shell_areas=radial_shell_areas,
        radial_face_conductance_per_diff=radial_conductance,
        axial_face_conductance_per_diff=axial_conductance,
    )


def build_rz_mesh(
    config: Any | None = None,
    *,
    radial_cells: int = 24,
    axial_cells: int = 48,
    radius_m: float | None = None,
    height_m: float | None = None,
) -> RZStructuredMesh:
    geometry = getattr(config, "geometry", {}) if config is not None else {}
    if radius_m is None:
        radius_cm = _first_number(
            geometry,
            ("core_radius", "plenum_radius", "vessel_outer_radius", "reflector_outer_radius"),
            default=20.5,
        )
        radius_m = radius_cm / 100.0
    if height_m is None:
        height_cm = _first_number(geometry, ("active_core_height_cm", "height_cm"), default=52.0)
        height_m = height_cm / 100.0
    if radial_cells <= 0 or axial_cells <= 0:
        raise ValueError("R-Z mesh radial_cells and axial_cells must be positive.")
    if radius_m <= 0.0 or height_m <= 0.0:
        raise ValueError("R-Z mesh radius_m and height_m must be positive.")
    return RZStructuredMesh(
        radial_edges_m=np.linspace(0.0, float(radius_m), int(radial_cells) + 1),
        axial_edges_m=np.linspace(0.0, float(height_m), int(axial_cells) + 1),
    )


def solve_transport_fields(
    mesh: RZStructuredMesh,
    field_specs: Sequence[TransportFieldSpec],
    *,
    duration_s: float,
    time_step_s: float,
    velocity_z_m_s: float = 0.0,
    diffusion_coefficient_m2_s: float = 0.0,
    cleanup_rate_s: float = 0.0,
    source_density: np.ndarray | None = None,
    initial_fields: np.ndarray | None = None,
    polynomial_order: int = 0,
    positivity_floor: float = 0.0,
    balance_tolerance: float = 1e-8,
    backend: str = "auto",
    devices: int | str = "auto",
) -> TransportResult:
    """Integrate independent scalar fields on one mesh, always in float64.

    ``devices`` is the number of GPUs that share the fields, or ``"auto"`` for as
    many as get at least :data:`TRANSPORT_MULTI_DEVICE_ELEMENT_FLOOR` elements
    each, or :data:`TRANSPORT_MULTI_DEVICE_TILE_FLOOR` with OpenCL. Fields do not interact, so the result does not depend on it.
    """
    if not field_specs:
        raise ValueError("At least one transported field is required.")
    if duration_s < 0.0:
        raise ValueError("duration_s must be non-negative.")
    if time_step_s <= 0.0:
        raise ValueError("time_step_s must be positive.")
    if polynomial_order != 0:
        raise ValueError("Only polynomial_order=0 is supported: cell-average finite-volume transport, not DG.")
    if not all(
        math.isfinite(v)
        for v in (
            duration_s,
            time_step_s,
            velocity_z_m_s,
            diffusion_coefficient_m2_s,
            cleanup_rate_s,
            positivity_floor,
            balance_tolerance,
        )
    ):
        raise ValueError("Transport parameters must be finite.")
    if min(diffusion_coefficient_m2_s, cleanup_rate_s, positivity_floor) < 0 or balance_tolerance <= 0:
        raise ValueError("Transport diffusion, cleanup and floor must be non-negative; tolerance must be positive.")
    if any(not math.isfinite(spec.decay_constant_s) or spec.decay_constant_s < 0 for spec in field_specs):
        raise ValueError("Decay constants must be finite and non-negative.")
    shape = (len(field_specs), mesh.axial_cells, mesh.radial_cells)
    decay_vector = np.array([max(spec.decay_constant_s, 0.0) for spec in field_specs], dtype=float)
    reaction_vector = decay_vector + max(cleanup_rate_s, 0.0)

    def stable_step(operator_geom: _RZOperatorGeometry) -> float:
        return _stable_time_step(
            mesh,
            cfl=0.9,
            velocity_z_m_s=velocity_z_m_s,
            diffusion_coefficient_m2_s=diffusion_coefficient_m2_s,
            reaction_rate_s=float(np.max(reaction_vector)),
            operator_geom=operator_geom,
        )

    def step_count_estimate() -> float:
        return duration_s / min(time_step_s, stable_step(_build_operator_geometry(mesh)))

    # Before anything of the size of a large mesh is allocated.
    plan = _plan_devices(backend, devices, shape, positivity_floor, step_count_estimate)
    operator_geom = _build_operator_geometry(mesh)
    stable_dt = stable_step(operator_geom)
    effective_dt = min(time_step_s, stable_dt)

    if initial_fields is None:
        fields = np.zeros(shape, dtype=float)
    else:
        fields = np.array(initial_fields, dtype=float, copy=True)
        if fields.shape != shape:
            raise ValueError(f"initial_fields must have shape {shape}.")
    if source_density is None:
        source = np.zeros(shape, dtype=float)
    else:
        source = np.array(source_density, dtype=float, copy=True)
        if source.shape != shape:
            raise ValueError(f"source_density must have shape {shape}.")

    if not np.all(np.isfinite(fields)) or not np.all(np.isfinite(source)) or np.any(fields < 0) or np.any(source < 0):
        raise ValueError("Initial fields and sources must be finite and non-negative.")
    volumes = operator_geom.volumes
    initial_inventory = _field_masses(fields, volumes)
    source_mass_rate = _field_masses(source, volumes)
    source_integral = np.zeros(len(field_specs), dtype=float)
    mass_integral = np.zeros(len(field_specs), dtype=float)
    outlet_integral = np.zeros(len(field_specs), dtype=float)
    limiter_integral = np.zeros(len(field_specs), dtype=float)
    minimum_value = float(np.min(fields)) if fields.size else 0.0

    step_blocks = list(_step_blocks(float(duration_s), effective_dt))
    integrals = _integrate(
        plan,
        _build_stencil(operator_geom, velocity_z_m_s, diffusion_coefficient_m2_s),
        reaction_vector,
        source,
        fields,
        positivity_floor,
        step_blocks,
    )
    step_count = 0
    for (dt, steps), block in zip(step_blocks, integrals):
        source_integral += source_mass_rate * (dt * steps)
        mass_integral += block.mass_s
        outlet_integral += block.outlet
        limiter_integral += block.limiter
        minimum_value = min(minimum_value, block.minimum)
        step_count += steps
    decay_integral = decay_vector * mass_integral
    cleanup_integral = cleanup_rate_s * mass_integral

    final_inventory = _field_masses(fields, volumes)
    expected_final = initial_inventory + source_integral - decay_integral - cleanup_integral - outlet_integral
    scale = np.maximum(
        np.maximum(np.abs(initial_inventory) + source_integral, np.abs(final_inventory)), np.finfo(float).tiny
    )
    residuals = np.abs(final_inventory - expected_final) / scale
    corrected_residuals = np.abs(final_inventory - expected_final - limiter_integral) / scale
    limiter_fractions = np.abs(limiter_integral) / scale
    accepted = bool(
        np.all(np.isfinite(fields))
        and np.all(residuals <= balance_tolerance)
        and np.all(corrected_residuals <= balance_tolerance)
        and np.all(limiter_fractions <= balance_tolerance)
    )
    dof_per_cell = 1
    backend_report = plan.report()
    device_label = backend_report["details"]["device"]
    if len(plan.shares) > 1:
        device_label = f"{len(plan.shares)} x {device_label}"
    field_summaries: list[dict[str, Any]] = []
    for index, spec in enumerate(field_specs):
        field_summaries.append(
            {
                "name": spec.name,
                "group_set": spec.group_set,
                "decay_constant_s": _round_float(spec.decay_constant_s),
                "yield_fraction": _round_float(spec.yield_fraction),
                "initial_inventory": float(initial_inventory[index]),
                "final_inventory": float(final_inventory[index]),
                "source_integral": float(source_integral[index]),
                "decay_integral": float(decay_integral[index]),
                "cleanup_integral": float(cleanup_integral[index]),
                "outlet_integral": float(outlet_integral[index]),
                "balance_residual": float(residuals[index]),
                "limiter_inventory_correction": float(limiter_integral[index]),
                "corrected_balance_residual": float(corrected_residuals[index]),
            }
        )
    summary = {
        "status": "completed" if accepted else "failed",
        "execution_status": "completed",
        "numerical_acceptance": {
            "status": "accepted" if accepted else "failed",
            "balance_tolerance": balance_tolerance,
        },
        "spatial_discretization": "cell_average_finite_volume_first_order_upwind",
        "limiter_inventory_correction": float(np.sum(limiter_integral)),
        "corrected_conservation_residual": float(np.max(corrected_residuals)),
        "effective_time_step_s": effective_dt,
        "stable_time_step_s": stable_dt if math.isfinite(stable_dt) else None,
        "timestep_subdivided": effective_dt < time_step_s,
        "model": RKDG_TRANSPORT_MODEL,
        "backend": backend_report["selected"],
        "device": device_label,
        "backend_report": backend_report,
        "mesh": {
            "type": "rz_structured",
            "radial_cells": mesh.radial_cells,
            "axial_cells": mesh.axial_cells,
            "radial_extent_m": _round_float(float(mesh.radial_edges_m[-1])),
            "axial_extent_m": _round_float(float(mesh.axial_edges_m[-1] - mesh.axial_edges_m[0])),
        },
        "polynomial_order": int(polynomial_order),
        "dof_per_cell": dof_per_cell,
        "time_integration": "ssp_rk3",
        "duration_s": _round_float(duration_s),
        "time_step_s": _round_float(time_step_s),
        "step_count": step_count,
        "velocity_z_m_s": _round_float(velocity_z_m_s),
        "diffusion_coefficient_m2_s": _round_float(diffusion_coefficient_m2_s),
        "cleanup_rate_s": _round_float(cleanup_rate_s),
        "limiter": "positivity_preserving_floor",
        "minimum_field_value": minimum_value,
        "conservation_residual": float(np.max(residuals)) if residuals.size else 0.0,
        "initial_inventory": float(np.sum(initial_inventory)),
        "final_inventory": float(np.sum(final_inventory)),
        "source_integral": float(np.sum(source_integral)),
        "decay_integral": float(np.sum(decay_integral)),
        "cleanup_integral": float(np.sum(cleanup_integral)),
        "outlet_integral": float(np.sum(outlet_integral)),
        "fields": field_summaries,
    }
    return TransportResult(mesh=mesh, field_specs=list(field_specs), field_values=fields, summary=summary)


def solve_transport_case(
    config: Any,
    summary: Mapping[str, Any],
    *,
    refine: int = 1,
    backend: str = "auto",
    devices: int | str = "auto",
) -> TransportResult:
    """Solve the case's transport problem without writing anything.

    ``refine`` multiplies the radial and the axial cell count of the case. A time
    step set by the case is divided by it. Otherwise the CFL limit of the refined
    mesh sets the step, which shrinks less than the cells where decay dominates it.
    """
    # Before anything of the size of the mesh is allocated.
    check_transport_case_fits(config, refine=refine, backend=backend, devices=devices)
    settings = _transport_settings(config)
    base_radial_cells, base_axial_cells = _base_cells(settings)
    mesh = build_rz_mesh(config, radial_cells=base_radial_cells * refine, axial_cells=base_axial_cells * refine)
    specs = _field_specs(config, settings)
    velocity = _representative_velocity(summary, settings)
    diffusion = max(float(settings.get("diffusion_coefficient_m2_s", 1.0e-5)), 0.0)
    cfl = max(float(settings.get("cfl", 0.35)), 1.0e-6)
    duration = max(float(settings.get("duration_s", 2.0)), 0.0)
    configured_dt = settings.get("time_step_s")
    cleanup_rate = float(settings.get("cleanup_rate_s", _cleanup_rate_from_summary(summary)))
    if configured_dt is None:
        time_step = _stable_time_step(
            mesh,
            cfl=cfl,
            velocity_z_m_s=velocity,
            diffusion_coefficient_m2_s=diffusion,
            reaction_rate_s=max(spec.decay_constant_s for spec in specs) + cleanup_rate,
        )
    else:
        time_step = float(configured_dt)
    time_step = min(max(time_step, 1.0e-9), max(duration, 1.0e-9))
    if configured_dt is not None:
        # After the bounds, which would otherwise hold every refinement to one step.
        time_step /= refine
    polynomial_order = settings.get("polynomial_order", 0)
    cleanup_rate = max(float(settings.get("cleanup_rate_s", _cleanup_rate_from_summary(summary))), 0.0)
    source_density = _source_density(mesh, specs, summary)
    initial_fields = _initial_fields(mesh, specs, source_density, cleanup_rate_s=cleanup_rate)
    result = solve_transport_fields(
        mesh,
        specs,
        duration_s=duration,
        time_step_s=time_step,
        velocity_z_m_s=velocity,
        diffusion_coefficient_m2_s=diffusion,
        cleanup_rate_s=cleanup_rate,
        source_density=source_density,
        initial_fields=initial_fields,
        polynomial_order=polynomial_order,
        positivity_floor=float(settings.get("positivity_floor", 0.0)),
        balance_tolerance=float(settings.get("balance_tolerance", 1e-8)),
        backend=backend,
        devices=devices,
    )
    result.summary["cfl"] = _round_float(cfl)
    result.summary["refinement"] = {
        "factor": refine,
        "base_radial_cells": base_radial_cells,
        "base_axial_cells": base_axial_cells,
    }
    return result


def check_transport_case_fits(
    config: Any, *, refine: int = 1, backend: str = "auto", devices: int | str = "auto"
) -> None:
    """Raise BackendUnavailable if the refined case cannot run on the devices asked for."""
    if isinstance(refine, bool) or not isinstance(refine, int) or refine < 1:
        raise ValueError(f"The mesh refinement factor must be a positive integer, not {refine!r}.")
    settings = _transport_settings(config)
    radial_cells, axial_cells = _base_cells(settings)
    shape = (len(_field_specs(config, settings)), axial_cells * refine, radial_cells * refine)
    _plan_devices(backend, devices, shape, float(settings.get("positivity_floor", 0.0)))


def run_transport_case(
    config: Any,
    bundle: Any,
    summary: dict[str, Any],
    *,
    backend: str = "auto",
    devices: int | str = "auto",
    refine: int = 1,
) -> dict[str, Any]:
    """Solve the case's transport problem and write its artifacts to ``bundle``."""
    result = solve_transport_case(config, summary, refine=refine, backend=backend, devices=devices)
    mesh = result.mesh

    group_sets: dict[str, dict[str, float]] = {}
    for field in result.summary["fields"]:
        group = field["group_set"]
        record = group_sets.setdefault(
            group,
            {
                "initial_inventory": 0.0,
                "final_inventory": 0.0,
                "source_integral": 0.0,
                "decay_integral": 0.0,
                "outlet_integral": 0.0,
            },
        )
        for key in ("initial_inventory", "final_inventory", "source_integral", "decay_integral", "outlet_integral"):
            record[key] += float(field[key])
    source_fractions = {}
    for group, record in group_sets.items():
        total_source = max(record["decay_integral"] + record["outlet_integral"], 1.0e-30)
        source_fractions[group] = {
            "decay_source_fraction": _round_float(record["decay_integral"] / total_source),
            "outlet_source_fraction": _round_float(record["outlet_integral"] / total_source),
            "final_inventory_fraction": _round_float(
                record["final_inventory"] / max(result.summary["final_inventory"], 1.0e-30)
            ),
        }

    mesh_path = bundle.write_json("transport_mesh.json", mesh.to_json())
    transport_summary = dict(result.summary)
    transport_summary.update(
        {
            "field_count": len(result.field_specs),
            "group_sets": sorted(group_sets),
            "source_fractions": source_fractions,
            "artifacts": {
                "mesh_path": str(mesh_path.name),
                "summary_path": "transport_summary.json",
                "solution_path": "transport_solution.npz",
                "solution_schema_path": "transport_solution.schema.json",
                "solution_human_summary_path": "transport_solution.summary.md",
            },
            "coupling_status": "additive_artifact_not_coupled_to_reduced_order_physics_core",
        }
    )
    bundle.write_json("transport_summary.json", transport_summary)
    _write_solution_npz(bundle.root / "transport_solution.npz", result)
    summary["transport_solver"] = transport_summary
    metrics = summary.setdefault("metrics", {})
    metrics["transport_rkdg_radial_cells"] = mesh.radial_cells
    metrics["transport_rkdg_axial_cells"] = mesh.axial_cells
    metrics["transport_rkdg_conservation_residual"] = transport_summary["conservation_residual"]
    metrics["transport_rkdg_minimum_field_value"] = transport_summary["minimum_field_value"]
    # Retain legacy metric keys for old consumers; v2 names describe the method.
    for suffix in ("radial_cells", "axial_cells", "conservation_residual", "minimum_field_value"):
        metrics[f"transport_fv_{suffix}"] = metrics[f"transport_rkdg_{suffix}"]
    bundle.write_json("summary.json", summary)
    bundle.write_metrics(metrics)
    return transport_summary


def _plan_devices(
    requested: str,
    devices: int | str,
    shape: tuple[int, int, int],
    positivity_floor: float,
    step_count: Callable[[], float] = lambda: 0.0,
) -> _DevicePlan:
    """Choose what runs a problem, and refuse one that its GPUs cannot hold.

    ``step_count`` estimates the steps of a small problem, to tell whether it is
    long enough for a GPU all the same.
    """
    field_count, axial_cells, radial_cells = shape
    cells = axial_cells * radial_cells
    if requested not in TRANSPORT_BACKENDS:
        raise BackendUnavailable(
            f"Unsupported transport backend: {requested!r}. Choose one of {', '.join(TRANSPORT_BACKENDS)}."
        )
    resolved = backend_for_device_request(requested, devices, dtype=REFERENCE_DTYPE, candidates=TRANSPORT_GPU_BACKENDS)
    if resolved != requested:
        primary, reason = _float64_backend(resolved), f"{devices} devices requested"
    else:
        primary, reason = _resolve_backend(requested, field_count * cells, step_count)
    if primary is None:
        return _DevicePlan(requested, reason, (slice(0, field_count),), (), cells)
    backends = (primary, *_open_further_devices(primary, devices, field_count, cells))
    shares = _contiguous_slices(field_count, len(backends))
    for backend, share in zip(backends, shares):
        _check_device_memory(backend, (share.stop - share.start, axial_cells, radial_cells), positivity_floor)
    return _DevicePlan(requested, reason, shares, backends, cells)


def _resolve_backend(requested: str, elements: int, step_count: Callable[[], float]) -> tuple[Any | None, str]:
    """Return the backend to use, or None for numpy, and why."""
    if requested == "numpy":
        return None, "explicit backend requested"
    if requested != "auto":
        return _float64_backend(requested), "explicit backend requested"
    reason = f"auto mode prefers a GPU from {TRANSPORT_GPU_ELEMENT_THRESHOLD:,} elements (cells x fields)"
    candidates: Sequence[str] = TRANSPORT_GPU_BACKENDS
    if elements < TRANSPORT_GPU_ELEMENT_THRESHOLD:
        # Importing torch would cost more than a problem of this size can save.
        candidates = (OPENCL_BACKEND,)
        threshold = f"{TRANSPORT_GPU_WORK_THRESHOLD:,} element-steps (cells x fields x steps)"
        if elements * step_count() < TRANSPORT_GPU_WORK_THRESHOLD:
            return None, f"auto mode keeps problems below {threshold} on numpy"
        reason = f"auto mode prefers an OpenCL GPU from {threshold}"
    name, problems = find_gpu_backend(dtype=REFERENCE_DTYPE, candidates=candidates)
    if name is None:
        return None, f"{problems}; numpy is used instead"
    try:
        backend = _float64_backend(name)
    except BackendUnavailable as exc:
        return None, f"{name} unavailable ({exc}); numpy is used instead"
    return backend, reason


def _open_further_devices(primary: Any, devices: int | str, field_count: int, cells: int) -> list[Any]:
    """The GPUs that join ``primary``, all of its model, so that equal shares take equal time."""
    visible = primary.matching_device_indices()
    if str(devices).strip().lower() == "auto":
        tiled = isinstance(primary, OpenCLDevice)
        floor = TRANSPORT_MULTI_DEVICE_TILE_FLOOR if tiled else TRANSPORT_MULTI_DEVICE_ELEMENT_FLOOR
        count = min(len(visible), field_count * cells // floor)
    else:
        count = int(devices)
        if count > len(visible):
            raise BackendUnavailable(
                f"{count} devices requested, but {primary.name} has {len(visible)} matching {primary.device_label!r}."
            )
    others = [index for index in visible if index != primary.device_index]
    wanted = max(min(count, field_count) - 1, 0)
    return [_float64_backend(primary.name, index) for index in others[:wanted]]


def _float64_backend(name: str, device_index: int = 0) -> Any:
    if name == OPENCL_BACKEND:
        # Refuses a device without float64 by itself.
        return create_array_backend(name, dtype=REFERENCE_DTYPE, device_index=device_index)
    return _float64_torch_backend(name, device_index)


def _float64_torch_backend(name: str, device_index: int = 0) -> Any:
    """Open a torch backend, or raise BackendUnavailable if it cannot run float64.

    The balance tolerance is out of reach in single precision, and a device
    without float64 may only say so through an opaque driver error on first use.
    """
    try:
        backend: Any = create_array_backend(name, dtype=REFERENCE_DTYPE, device_index=device_index)
        torch = backend.torch
        probe = torch.ones(2, dtype=torch.float64, device=backend.device) / 3.0
        if float(probe.sum().cpu()) != 2.0 / 3.0:
            raise BackendUnavailable(f"{backend.device_label} does not return float64 results.")
    except Exception as exc:
        raise BackendUnavailable(f"{name} cannot run R-Z transport, which needs float64: {exc}") from exc
    return backend


def _estimate_device_bytes(shape: tuple[int, int, int], positivity_floor: float) -> int:
    """Device memory of a :class:`_TorchKernel` for ``shape``, counted from its arrays."""
    field_count, axial_cells, radial_cells = shape
    cells = axial_cells * radial_cells
    batch = max(share.stop - share.start for share in _torch_batches(field_count, cells))
    work_arrays = _TORCH_WORK_ARRAYS + (_TORCH_LIMITER_ARRAYS if positivity_floor > 0.0 else 0)
    # The state and the source of every field, the work arrays of one batch, and
    # the loss rates and volumes that all fields share.
    values = cells * (2 * field_count + work_arrays * batch + 2)
    values += 2 * axial_cells + (3 + batch) * radial_cells
    values += TRANSPORT_STEPS_PER_BLOCK * len(_stage_rows(batch, axial_cells, radial_cells))
    return values * np.dtype(REFERENCE_DTYPE).itemsize


def _check_device_memory(backend: Any, shape: tuple[int, int, int], positivity_floor: float) -> None:
    total = backend.device_total_memory_bytes()
    if isinstance(backend, OpenCLDevice):
        needed = tile_kernel_bytes(backend, shape)
        largest = 8 * math.prod(shape)
        if largest > backend.device.max_mem_alloc_size:
            raise BackendUnavailable(
                f"One array of this problem takes {largest / 2**30:.1f} GiB, more than {backend.device_label} allocates "
                "in one piece. Refine less, or share the fields among more devices."
            )
    else:
        needed = _estimate_device_bytes(shape, positivity_floor)
    if total is None or needed <= total * TRANSPORT_MEMORY_FRACTION:
        return
    field_count, axial_cells, radial_cells = shape
    raise BackendUnavailable(
        f"{field_count} fields on {radial_cells:,} radial x {axial_cells:,} axial cells need about "
        f"{needed / 2**30:.1f} GiB of device memory, which exceeds {TRANSPORT_MEMORY_FRACTION:.0%} of the "
        f"{total / 2**30:.1f} GiB on {backend.device_label}. Refine less, or share the fields among more devices."
    )


def _contiguous_slices(total: int, parts: int) -> tuple[slice, ...]:
    """Split ``range(total)`` into ``parts`` runs whose lengths differ by at most one."""
    edges = [(total * index + parts - 1) // parts for index in range(parts + 1)]
    return tuple(slice(start, stop) for start, stop in pairwise(edges))


def _integrate(
    plan: _DevicePlan,
    stencil: Stencil,
    reaction_vector: np.ndarray,
    source: np.ndarray,
    fields: np.ndarray,
    positivity_floor: float,
    step_blocks: Sequence[tuple[float, int]],
) -> list[BlockIntegrals]:
    """Advance ``fields`` in place and return the integrals of every block."""
    if not step_blocks:
        return []
    if not plan.backends:
        kernels: list[_TransportKernel] = [
            _NumpyKernel(stencil, reaction_vector, source, fields, positivity_floor),
        ]
    else:
        gpu_kernels: list[_TorchKernel | TileKernel] = [
            (TileKernel if isinstance(backend, OpenCLDevice) else _TorchKernel)(
                backend, stencil, reaction_vector[share], source[share], fields[share], positivity_floor
            )
            for backend, share in zip(plan.backends, plan.shares)
        ]
        if len(gpu_kernels) > 1:
            for gpu_kernel, share in zip(gpu_kernels, plan.shares):
                gpu_kernel.load_kernels(step_blocks[0][0], fields[share])
        kernels = [*gpu_kernels]
    if len(kernels) == 1:
        integrals = [kernels[0].advance(dt, steps) for dt, steps in step_blocks]
    else:
        integrals = [
            BlockIntegrals(
                mass_s=np.concatenate([part.mass_s for part in parts]),
                outlet=np.concatenate([part.outlet for part in parts]),
                limiter=np.concatenate([part.limiter for part in parts]),
                minimum=min(part.minimum for part in parts),
            )
            for parts in zip(*_advance_concurrently(kernels, step_blocks))
        ]
    for kernel, share in zip(kernels, plan.shares):
        kernel.store_fields(fields[share])
    return integrals


def _advance_concurrently(
    kernels: Sequence[_TransportKernel], step_blocks: Sequence[tuple[float, int]]
) -> list[list[BlockIntegrals]]:
    """Run every kernel through all blocks in a thread of its own.

    The kernels share nothing they write, so they need not keep step. The first
    failure in time stops the others at their next block and is raised as it was.
    """
    stop = threading.Event()
    failures: list[BaseException] = []

    def drive(kernel: _TransportKernel) -> list[BlockIntegrals]:
        integrals = []
        try:
            for dt, steps in step_blocks:
                if stop.is_set():
                    break
                integrals.append(kernel.advance(dt, steps))
        except BaseException as exc:
            failures.append(exc)
            stop.set()
            raise
        return integrals

    with ThreadPoolExecutor(max_workers=len(kernels), thread_name_prefix="transport-shard") as pool:
        try:
            futures = [pool.submit(drive, kernel) for kernel in kernels]
            # Woken regularly, because Windows only delivers Ctrl-C between waits.
            while wait(futures, timeout=0.5).not_done:
                pass
        finally:
            # For a thread that cannot start and for Ctrl-C, which no kernel sees.
            stop.set()
    if failures:
        raise failures[0]
    return [future.result() for future in futures]


def _step_blocks(duration_s: float, effective_dt: float) -> Iterator[tuple[float, int]]:
    """Yield ``(dt, steps)`` runs of equal steps covering ``duration_s``.

    Every backend consumes this one sequence, so the step count and the
    truncated last step cannot depend on where the arithmetic runs.
    """
    elapsed = 0.0
    block_dt = 0.0
    steps = 0
    while elapsed < duration_s:
        dt = min(effective_dt, duration_s - elapsed)
        if elapsed + dt <= elapsed:
            raise RuntimeError("Transport timestep cannot advance floating-point time.")
        if steps and (dt != block_dt or steps == TRANSPORT_STEPS_PER_BLOCK):
            yield block_dt, steps
            steps = 0
        block_dt = dt
        steps += 1
        elapsed += dt
    if steps:
        yield block_dt, steps


def _build_stencil(
    operator_geom: _RZOperatorGeometry, velocity_z_m_s: float, diffusion_coefficient_m2_s: float
) -> Stencil:
    volumes = operator_geom.volumes
    radial_cells = volumes.shape[1]
    from_inner, from_outer, from_below, from_above = (np.zeros_like(volumes) for _ in range(4))
    if diffusion_coefficient_m2_s > 0.0:
        radial = diffusion_coefficient_m2_s * operator_geom.radial_face_conductance_per_diff
        axial = diffusion_coefficient_m2_s * operator_geom.axial_face_conductance_per_diff
        from_inner[:, 1:] = radial / volumes[:, 1:]
        from_outer[:, :-1] = radial / volumes[:, :-1]
        from_below[1:] = axial / volumes[1:]
        from_above[:-1] = axial / volumes[:-1]
    # Upwinding: every cell passes |v|/dz downstream, the last one to the outlet.
    # Nothing enters through the inlet face.
    advection = np.broadcast_to((abs(velocity_z_m_s) / operator_geom.axial_dz)[:, None], volumes.shape)
    loss = from_inner + from_outer + from_below + from_above + advection
    if velocity_z_m_s >= 0.0:
        from_below[1:] += advection[1:]
        outlet = slice(volumes.size - radial_cells, volumes.size)
    else:
        from_above[:-1] += advection[:-1]
        outlet = slice(0, radial_cells)
    neighbours = ((-1, from_inner), (1, from_outer), (-radial_cells, from_below), (radial_cells, from_above))
    return Stencil(
        volumes=volumes.ravel(),
        loss=loss.ravel(),
        gains=tuple((offset, rate.ravel()) for offset, rate in neighbours if np.any(rate)),
        outlet=outlet,
        outlet_rates=abs(velocity_z_m_s) * operator_geom.radial_shell_areas,
    )


def _offset_slices(offset: int, size: int) -> tuple[slice, slice]:
    """Slices ``(target, source)`` of a flat array with ``source = target + offset``."""
    if offset > 0:
        return slice(0, size - offset), slice(offset, size)
    return slice(-offset, size), slice(0, size + offset)


def _stage_diagonal(stencil: Stencil, reaction_vector: np.ndarray, dt: float) -> np.ndarray:
    # At least 0.1 for every dt within the CFL 0.9 limit of _stable_time_step, so a
    # forward-Euler stage only ever adds non-negative numbers.
    return (1.0 - dt * reaction_vector[:, None]) - dt * stencil.loss[None, :]


class _NumpyKernel:
    """SSP-RK3 on preallocated buffers, a cache-sized batch of fields at a time.

    With ``E(u) = u + dt * rhs(u)`` the stages are ``u1 = E(u0)``,
    ``u2 = (3 u0 + E(u1)) / 4`` and ``u3 = (u0 / 2 + E(u2)) * 2 / 3``.
    """

    def __init__(
        self,
        stencil: Stencil,
        reaction_vector: np.ndarray,
        source: np.ndarray,
        fields: np.ndarray,
        positivity_floor: float,
    ) -> None:
        self._shape = fields.shape
        self._field_count = fields.shape[0]
        self._cells = stencil.volumes.size
        self._stencil = stencil
        self._reaction_vector = reaction_vector
        self._source = source.reshape(-1)
        self._floor = positivity_floor
        self._state = fields.reshape(-1).copy()
        self._batch = min(self._field_count, max(1, _NUMPY_BATCH_ELEMENTS // self._cells))
        # One-dimensional operands keep every ufunc to a single inner loop, which
        # is why the shared rates are repeated for each field of a batch.
        self._gains = [(offset, np.tile(rate, self._batch)) for offset, rate in stencil.gains]
        self._buffers = [np.empty(self._batch * self._cells) for _ in range(5)]
        self._dt: float | None = None

    def _set_time_step(self, dt: float) -> None:
        self._dt = dt
        self._dt_source = self._source * dt
        self._diagonal = _stage_diagonal(self._stencil, self._reaction_vector, dt).reshape(-1)
        self._dt_gains = [(offset, rate * dt) for offset, rate in self._gains]

    def advance(self, dt: float, steps: int) -> BlockIntegrals:
        if dt != self._dt:
            self._set_time_step(dt)
        block = BlockIntegrals(
            mass_s=np.zeros(self._field_count),
            outlet=np.zeros(self._field_count),
            limiter=np.zeros(self._field_count),
            minimum=math.inf,
        )
        for first in range(0, self._field_count, self._batch):
            self._advance_batch(slice(first, min(first + self._batch, self._field_count)), dt, steps, block)
        return block

    def _advance_batch(self, batch: slice, dt: float, steps: int, block: BlockIntegrals) -> None:
        cells = self._cells
        flat = slice(batch.start * cells, batch.stop * cells)
        size = flat.stop - flat.start
        u0, u1, u2, base, scratch = (buffer[:size] for buffer in self._buffers)
        diagonal = self._diagonal[flat]
        dt_source = self._dt_source[flat]
        multiply, add, einsum = np.multiply, np.add, np.einsum

        def bind_stage(values: np.ndarray, target: np.ndarray, constant: np.ndarray) -> Callable[[], None]:
            terms = []
            for offset, rate in self._dt_gains:
                into, out_of = _offset_slices(offset, size)
                terms.append((rate[into], values[out_of], scratch[into], target[into]))

            def stage() -> None:
                multiply(diagonal, values, out=target)
                for rate, neighbour, product, receiving in terms:
                    multiply(rate, neighbour, out=product)
                    add(receiving, product, out=receiving)
                add(target, constant, out=target)

            return stage

        stage1 = bind_stage(u0, u1, dt_source)
        stage2 = bind_stage(u1, u2, base)
        stage3 = bind_stage(u2, u0, base)
        weighted = scratch.reshape(-1, cells)
        weighted_outlet = weighted[:, self._stencil.outlet]
        volumes, outlet_rates = self._stencil.volumes, self._stencil.outlet_rates
        mass = np.zeros(size // cells)
        outlet = np.zeros(size // cells)
        limiter = block.limiter[batch]
        # Without a positive floor there is nothing to clamp: the stages only add
        # products of non-negative numbers (see _stage_diagonal).
        clamp = self._floor > 0.0

        u0[:] = self._state[flat]
        for _ in range(steps):
            stage1()
            if clamp:
                self._apply_floor(u1, scratch, limiter, 1.0 / 6.0)
            multiply(u0, 3.0, out=base)
            add(base, dt_source, out=base)
            stage2()
            multiply(u2, 0.25, out=u2)
            if clamp:
                self._apply_floor(u2, scratch, limiter, 2.0 / 3.0)
            # SSP-RK3 weighs the right-hand sides at u0, u1 and u2 by 1/6, 1/6 and
            # 2/3, and the balance is linear in the field, so one reduction of the
            # weighted sum serves all three stages.
            multiply(u2, 4.0, out=scratch)
            add(scratch, u1, out=scratch)
            add(scratch, u0, out=scratch)
            mass += einsum("fk,k->f", weighted, volumes)
            outlet += einsum("fk,k->f", weighted_outlet, outlet_rates)
            multiply(u0, 0.5, out=base)
            add(base, dt_source, out=base)
            stage3()
            multiply(u0, 2.0 / 3.0, out=u0)
            if clamp:
                self._apply_floor(u0, scratch, limiter, 1.0)
            block.minimum = min(block.minimum, float(u0.min()))
        self._state[flat] = u0
        block.mass_s[batch] = mass * (dt / 6.0)
        block.outlet[batch] = outlet * (dt / 6.0)

    def _apply_floor(self, values: np.ndarray, scratch: np.ndarray, limiter: np.ndarray, weight: float) -> None:
        # Written so that a NaN minimum takes the slow path and stays visible.
        if float(values.min()) >= self._floor:
            return
        np.maximum(values, self._floor, out=scratch)
        np.subtract(scratch, values, out=values)
        limiter += weight * np.einsum("fk,k->f", values.reshape(-1, self._cells), self._stencil.volumes)
        values[:] = scratch

    def store_fields(self, out: np.ndarray) -> None:
        out[...] = self._state.reshape(self._shape)


def _torch_batches(field_count: int, cells: int) -> tuple[slice, ...]:
    """Fields that a torch kernel advances together."""
    widest = max(1, _TORCH_BATCH_ELEMENTS // cells)
    return _contiguous_slices(field_count, math.ceil(field_count / widest))


def _stage_rows(batch: int, axial_cells: int, radial_cells: int) -> list[tuple[slice, slice, slice]]:
    """The axial rows each Runge-Kutta stage covers, tile by tile.

    A batch that is still too large as a single field is cut into tiles of rows,
    and a tile goes through a whole step before the next one starts. A stage
    reads one row beyond the rows it writes, so within a tile each stage trails
    the one before it by a row. The next tile then finds every row it still needs
    of ``u0`` and ``u1`` untouched, which takes at least three rows per tile.
    """
    tiles = max(1, min(math.ceil(batch * axial_cells * radial_cells / _TORCH_BATCH_ELEMENTS), axial_cells // 3))
    rows = []
    for index, tile in enumerate(_contiguous_slices(axial_cells, tiles)):
        first, last = index == 0, index == tiles - 1

        def trailing(lag: int, tile: slice = tile, first: bool = first, last: bool = last) -> slice:
            return slice(0 if first else tile.start - lag, axial_cells if last else tile.stop - lag)

        rows.append((trailing(0), trailing(1), trailing(2)))
    return rows


class _TorchStage(NamedTuple):
    """Views for one forward-Euler stage over the rows of one tile."""

    values: Any
    target: Any
    dt_source: Any
    diagonal: Any
    #: ``(receiving, rate, neighbour)`` per direction.
    terms: list[tuple[Any, Any, Any]]
    u0: Any
    #: Scratch and accumulated correction of the positivity floor, if there is one.
    limiter: tuple[Any, ...]


class _TorchKernel:
    """The :class:`_NumpyKernel` stages with all state held on a torch device.

    A step is one kernel launch per stage, one per neighbour term and stage, two
    for the Runge-Kutta combinations and four for the diagnostics. Fields go
    through a whole block of steps a batch at a time, so only the state and the
    source are held for all of them. The host waits for the device once per batch
    and block, when the integrals are read back.
    """

    def __init__(
        self,
        backend: Any,
        stencil: Stencil,
        reaction_vector: np.ndarray,
        source: np.ndarray,
        fields: np.ndarray,
        positivity_floor: float,
    ) -> None:
        self._torch = torch = backend.torch
        self._backend = backend
        self._reaction_vector = reaction_vector
        self._floor = positivity_floor
        self._dt: float | None = None
        field_count, axial_cells, radial_cells = fields.shape
        self._mesh_shape = (axial_cells, radial_cells)
        self._batches = _torch_batches(field_count, axial_cells * radial_cells)
        widest = max(batch.stop - batch.start for batch in self._batches)
        self._stage_rows = _stage_rows(widest, axial_cells, radial_cells)
        self._outlet_row = stencil.outlet.start // radial_cells
        self._gains: list[tuple[int, int, np.ndarray]] = []
        for offset, rate in stencil.gains:
            table = rate.reshape(self._mesh_shape)
            # With a single radial cell the axial neighbours are one element away too.
            if abs(offset) < radial_cells:
                self._gains.append((0, offset, table[:1]))
            else:
                self._gains.append((offset // radial_cells, 0, table[:, :1]))
        work_arrays = _TORCH_WORK_ARRAYS + (_TORCH_LIMITER_ARRAYS if positivity_floor > 0.0 else 0)
        with torch.inference_mode():
            self._state = self._empty(fields.shape)
            self._source = self._empty(source.shape)
            self._upload(self._state, fields)
            self._upload(self._source, source)
            self._loss = backend.asarray(stencil.loss.reshape(self._mesh_shape))
            self._volumes = backend.asarray(stencil.volumes.reshape(self._mesh_shape))
            self._outlet_rates = backend.asarray(stencil.outlet_rates)
            self._work = [self._empty((widest, *self._mesh_shape)) for _ in range(work_arrays)]
            self._minima = self._empty((TRANSPORT_STEPS_PER_BLOCK * len(self._stage_rows),))
            self._minimum_slots = self._minima.unbind(0)

    def _empty(self, shape: tuple[int, ...]) -> Any:
        return self._torch.empty(shape, dtype=self._torch.float64, device=self._backend.device)

    def _upload(self, target: Any, values: np.ndarray) -> None:
        target.copy_(self._torch.from_numpy(values))

    def load_kernels(self, dt: float, fields: np.ndarray) -> None:
        """Take one step and discard it, so that every GPU kernel has been used once.

        Must be called for all devices from one thread before any of them runs in
        its own. SYCL runtimes before intel/llvm#19747 and #20124 crash when two
        threads reach a new kernel together; see ``EnsembleShard.load_kernels``.
        """
        self.advance(dt, 1)
        with self._torch.inference_mode():
            self._upload(self._state, fields)

    def _set_time_step(self, dt: float) -> None:
        asarray = self._backend.asarray
        self._dt = dt
        self._retained = asarray(1.0 - dt * self._reaction_vector).view(-1, 1, 1)
        self._dt_gains = [
            (row_offset, column_offset, asarray(rate * dt).expand(self._mesh_shape))
            for row_offset, column_offset, rate in self._gains
        ]

    def _bind_stage(self, values: Any, target: Any, u0: Any, rows: slice, count: int) -> _TorchStage:
        axial_cells, radial_cells = self._mesh_shape
        dt_source, diagonal, *limiter = (array[:count, rows] for array in self._work[3:])
        terms = []
        for row_offset, column_offset, rate in self._dt_gains:
            into_rows = slice(max(rows.start, -row_offset), min(rows.stop, axial_cells - row_offset))
            from_rows = slice(into_rows.start + row_offset, into_rows.stop + row_offset)
            into, out_of = _offset_slices(column_offset, radial_cells)
            terms.append((target[:, into_rows, into], rate[into_rows, into], values[:, from_rows, out_of]))
        return _TorchStage(values[:, rows], target[:, rows], dt_source, diagonal, terms, u0[:, rows], tuple(limiter))

    def _euler(self, stage: _TorchStage) -> None:
        self._torch.addcmul(stage.dt_source, stage.diagonal, stage.values, out=stage.target)
        for receiving, rate, neighbour in stage.terms:
            receiving.addcmul_(rate, neighbour)

    def _apply_floor(self, values: Any, limiter: tuple[Any, ...], weight: float) -> None:
        if not limiter:
            return
        # The correction is formed before it is summed, so it is exactly zero
        # wherever the floor does not bind.
        raw, limited = limiter
        raw.copy_(values)
        values.clamp_(min=self._floor)
        self._torch.sub(values, raw, out=raw)
        limited.add_(raw, alpha=weight)

    def advance(self, dt: float, steps: int) -> BlockIntegrals:
        field_count = self._state.shape[0]
        block = BlockIntegrals(
            mass_s=np.zeros(field_count), outlet=np.zeros(field_count), limiter=np.zeros(field_count), minimum=math.inf
        )
        with self._torch.inference_mode():
            if dt != self._dt:
                self._set_time_step(dt)
            for batch in self._batches:
                self._advance_batch(batch, dt, steps, block)
        return block

    def _advance_batch(self, batch: slice, dt: float, steps: int, block: BlockIntegrals) -> None:
        torch = self._torch
        count = batch.stop - batch.start
        u0 = self._state[batch]
        u1, u2, weighted, dt_source, diagonal, *limiter = (array[:count] for array in self._work)
        torch.mul(self._source[batch], dt, out=dt_source)
        torch.sub(self._retained[batch], self._loss, alpha=dt, out=diagonal)
        weighted.zero_()
        for array in limiter:
            array.zero_()
        tiles = [
            (
                self._bind_stage(u0, u1, u0, first, count),
                self._bind_stage(u1, u2, u0, second, count),
                # The third stage may overwrite u1: the diagnostics have read it by then.
                self._bind_stage(u2, u1, u0, third, count),
                weighted[:, third],
            )
            for first, second, third in self._stage_rows
        ]
        slots = iter(self._minimum_slots)
        for _ in range(steps):
            for stage1, stage2, stage3, weighted_rows in tiles:
                self._euler(stage1)
                self._apply_floor(stage1.target, stage1.limiter, 1.0 / 6.0)
                self._euler(stage2)
                torch.lerp(stage2.u0, stage2.target, 0.25, out=stage2.target)
                self._apply_floor(stage2.target, stage2.limiter, 2.0 / 3.0)
                weighted_rows.add_(stage3.u0)
                weighted_rows.add_(stage3.target)
                weighted_rows.add_(stage3.values, alpha=4.0)
                self._euler(stage3)
                stage3.u0.lerp_(stage3.target, 2.0 / 3.0)
                self._apply_floor(stage3.u0, stage3.limiter, 1.0)
                torch.amin(stage3.u0, dim=(0, 1, 2), out=next(slots))
        # Each field is summed on its own: how a reduction groups its terms may
        # depend on how many fields share it, and so on the number of devices.
        sums = [(row * self._outlet_rates).sum() for row in weighted[:, self._outlet_row]]
        sums += [field.sum() for field in weighted.mul_(self._volumes)]
        if limiter:
            sums += [field.sum() for field in limiter[1].mul_(self._volumes)]
        host = torch.cat([torch.stack(sums), self._minima[: steps * len(tiles)]]).cpu().numpy()
        block.outlet[batch] = host[:count] * (dt / 6.0)
        block.mass_s[batch] = host[count : 2 * count] * (dt / 6.0)
        if limiter:
            block.limiter[batch] = host[2 * count : 3 * count]
        block.minimum = min(block.minimum, float(np.fmin.reduce(host[len(sums) :])))

    def store_fields(self, out: np.ndarray) -> None:
        with self._torch.inference_mode():
            self._torch.from_numpy(out).copy_(self._state)


def _field_masses(fields: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    return np.sum(fields * volumes[None, :, :], axis=(1, 2))


def _transport_settings(config: Any) -> dict[str, Any]:
    data = getattr(config, "data", {})
    settings = data.get("transport_solver", {})
    return dict(settings) if isinstance(settings, Mapping) else {}


def _base_cells(settings: Mapping[str, Any]) -> tuple[int, int]:
    """Radial and axial cell counts of the unrefined case."""
    return int(settings.get("radial_cells", 24)), int(settings.get("axial_cells", 48))


def _field_specs(config: Any, settings: Mapping[str, Any]) -> list[TransportFieldSpec]:
    transient = getattr(config, "data", {}).get("transient", {})
    physics_core = getattr(config, "data", {}).get("physics_core", {})
    precursor_transport = physics_core.get("precursor_transport", {}) if isinstance(physics_core, Mapping) else {}
    delayed_groups = normalize_precursor_groups(
        transient.get("delayed_neutron_precursor_groups") if isinstance(transient, Mapping) else None
    )
    decay_heat_groups = _normalize_group_set(
        precursor_transport.get("decay_heat_groups") if isinstance(precursor_transport, Mapping) else None,
        DEFAULT_DECAY_HEAT_PRECURSOR_GROUPS,
    )
    specs: list[TransportFieldSpec] = []
    for group in delayed_groups:
        specs.append(
            TransportFieldSpec(
                name=f"dnp_{group['name']}",
                group_set="delayed_neutron_precursors",
                decay_constant_s=float(group["decay_constant_s"]),
                yield_fraction=float(group["relative_yield_fraction"]),
            )
        )
    for group in decay_heat_groups:
        specs.append(
            TransportFieldSpec(
                name=str(group["name"]),
                group_set="decay_heat_precursors",
                decay_constant_s=float(group["decay_constant_s"]),
                yield_fraction=float(group["relative_yield_fraction"]),
            )
        )
    for custom in settings.get("custom_group_sets", []) if isinstance(settings.get("custom_group_sets"), list) else []:
        if not isinstance(custom, Mapping):
            continue
        group_set = str(custom.get("name", "custom"))
        for group in _normalize_group_set(custom.get("groups"), ()):
            specs.append(
                TransportFieldSpec(
                    name=f"{group_set}_{group['name']}",
                    group_set=group_set,
                    decay_constant_s=float(group["decay_constant_s"]),
                    yield_fraction=float(group["relative_yield_fraction"]),
                )
            )
    return specs


def _normalize_group_set(
    raw_groups: Any | None, default_groups: Sequence[Mapping[str, float | str]]
) -> list[dict[str, float | str]]:
    groups = list(default_groups if raw_groups is None else raw_groups)
    if not groups:
        return []
    total = 0.0
    normalized: list[dict[str, float | str]] = []
    for index, group in enumerate(groups, start=1):
        if not isinstance(group, Mapping):
            raise ValueError(f"Transport group {index} must be a mapping.")
        decay_constant_s = float(group.get("decay_constant_s", 0.0))
        yield_fraction = float(group.get("yield_fraction", 0.0))
        if decay_constant_s <= 0.0:
            raise ValueError(f"Transport group {index} must have positive decay_constant_s.")
        if yield_fraction < 0.0:
            raise ValueError(f"Transport group {index} must have non-negative yield_fraction.")
        total += yield_fraction
        normalized.append(
            {
                "name": str(group.get("name", f"group_{index}")),
                "decay_constant_s": decay_constant_s,
                "yield_fraction": yield_fraction,
            }
        )
    if total <= 0.0:
        raise ValueError("Transport groups must have positive total yield_fraction.")
    for group in normalized:
        group["relative_yield_fraction"] = float(group["yield_fraction"]) / total
    return normalized


def _representative_velocity(summary: Mapping[str, Any], settings: Mapping[str, Any]) -> float:
    if "velocity_z_m_s" in settings:
        return float(settings["velocity_z_m_s"]) * max(float(settings.get("flow_fraction", 1.0)), 0.0)
    reduced = summary.get("flow", {}).get("reduced_order", {}) if isinstance(summary.get("flow"), Mapping) else {}
    active_flow = reduced.get("active_flow", {}) if isinstance(reduced, Mapping) else {}
    velocity = active_flow.get("representative_velocity_m_s")
    if velocity is None:
        velocity = summary.get("primary_system", {}).get("loop_hydraulics", {}).get("limiting_velocity_m_s", 0.02)
    return float(velocity) * max(float(settings.get("flow_fraction", 1.0)), 0.0)


def _cleanup_rate_from_summary(summary: Mapping[str, Any]) -> float:
    cleanup_days = (
        summary.get("fuel_cycle", {}).get("cleanup_turnover_days")
        if isinstance(summary.get("fuel_cycle"), Mapping)
        else None
    )
    if cleanup_days is None:
        return 0.0
    cleanup_efficiency = float(summary.get("fuel_cycle", {}).get("cleanup_removal_efficiency", 0.0))
    return max(cleanup_efficiency, 0.0) / max(float(cleanup_days) * 86400.0, 1.0e-12)


def _stable_time_step(
    mesh: RZStructuredMesh,
    *,
    cfl: float,
    velocity_z_m_s: float,
    diffusion_coefficient_m2_s: float,
    reaction_rate_s: float = 0.0,
    operator_geom: _RZOperatorGeometry | None = None,
) -> float:
    if not math.isfinite(cfl) or not 0 < cfl <= 1:
        raise ValueError("CFL must be in (0, 1].")
    # Maximum outgoing rate of the actual FV operator, including cylindrical
    # areas, nonuniform cells, reactions, and all simultaneous losses.
    geom = operator_geom if operator_geom is not None else _build_operator_geometry(mesh)
    volumes = geom.volumes
    dz = geom.axial_dz
    dr = geom.radial_dr
    if not np.all(np.isfinite(volumes)) or np.any(volumes <= 0) or np.any(dz <= 0) or np.any(dr <= 0):
        raise ValueError("Mesh cells must be finite and positive.")
    rates = np.full_like(volumes, reaction_rate_s) + abs(velocity_z_m_s) / dz[:, None]
    if diffusion_coefficient_m2_s > 0.0:
        if geom.radial_face_conductance_per_diff.shape[1] > 0:
            r_cond = diffusion_coefficient_m2_s * geom.radial_face_conductance_per_diff
            rates[:, :-1] += r_cond / volumes[:, :-1]
            rates[:, 1:] += r_cond / volumes[:, 1:]
        if geom.axial_face_conductance_per_diff.shape[0] > 0:
            z_cond = diffusion_coefficient_m2_s * geom.axial_face_conductance_per_diff
            rates[:-1, :] += z_cond / volumes[:-1, :]
            rates[1:, :] += z_cond / volumes[1:, :]
    maximum = float(np.max(rates))
    return cfl / maximum if maximum > 0 else math.inf


def _source_density(
    mesh: RZStructuredMesh, specs: Sequence[TransportFieldSpec], summary: Mapping[str, Any]
) -> np.ndarray:
    axial_shape = _axial_power_shape(mesh, summary)
    radial_shape = np.ones(mesh.radial_cells, dtype=float)
    base_shape = axial_shape[:, None] * radial_shape[None, :]
    volumes = mesh.cell_volumes_m3
    normalized_shape = base_shape / max(float(np.sum(base_shape * volumes)), 1.0e-30)
    source = np.zeros((len(specs), mesh.axial_cells, mesh.radial_cells), dtype=float)
    for index, spec in enumerate(specs):
        source[index] = spec.yield_fraction * normalized_shape
    return source


def _initial_fields(
    mesh: RZStructuredMesh,
    specs: Sequence[TransportFieldSpec],
    source_density: np.ndarray,
    *,
    cleanup_rate_s: float,
) -> np.ndarray:
    fields = np.zeros((len(specs), mesh.axial_cells, mesh.radial_cells), dtype=float)
    for index, spec in enumerate(specs):
        fields[index] = source_density[index] / max(spec.decay_constant_s + cleanup_rate_s, 1.0e-30)
    return fields


def _axial_power_shape(mesh: RZStructuredMesh, summary: Mapping[str, Any]) -> np.ndarray:
    power_shape = None
    physics_core = summary.get("physics_core", {}) if isinstance(summary.get("physics_core"), Mapping) else {}
    neutronics = physics_core.get("neutronics", {}) if isinstance(physics_core, Mapping) else {}
    candidate = neutronics.get("power_shape") if isinstance(neutronics, Mapping) else None
    if isinstance(candidate, list) and candidate:
        power_shape = np.array([max(float(value), 0.0) for value in candidate], dtype=float)
    if power_shape is None or not np.any(power_shape > 0.0):
        z = mesh.axial_centers_m / max(float(mesh.axial_edges_m[-1]), 1.0e-30)
        power_shape = 0.75 + 0.5 * np.sin(np.pi * z)
    source_grid = np.linspace(0.0, 1.0, power_shape.size)
    target_grid = mesh.axial_centers_m / max(float(mesh.axial_edges_m[-1]), 1.0e-30)
    interpolated = np.interp(target_grid, source_grid, power_shape)
    return np.maximum(interpolated, 1.0e-12)


def _write_solution_npz(path: Path, result: TransportResult) -> None:
    arrays = {
        "field_values": result.field_values,
        "field_names": np.array([spec.name for spec in result.field_specs]),
        "group_sets": np.array([spec.group_set for spec in result.field_specs]),
        "decay_constants_s": np.array([spec.decay_constant_s for spec in result.field_specs], dtype=float),
        "radial_edges_m": result.mesh.radial_edges_m,
        "axial_edges_m": result.mesh.axial_edges_m,
        "cell_volumes_m3": result.mesh.cell_volumes_m3,
    }
    write_npz_with_sidecars(
        path,
        arrays,
        _transport_npz_schema(result, arrays),
        title="Transport Solution NPZ",
        notes=[
            "Coordinates use axisymmetric R-Z ordering with field_values[field, axial_cell, radial_cell].",
            "Cell volumes are in m3 and correspond to axial_cells x radial_cells.",
            f"Maximum conservation residual reported by the solver: {result.summary.get('conservation_residual')}.",
        ],
    )


def _transport_npz_schema(result: TransportResult, arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    return {
        "schema_version": TRANSPORT_NPZ_SCHEMA_VERSION,
        "generator": "thorium_reactor.transport.rzdg._write_solution_npz",
        "migration": "v1 arrays already stored cell averages; v2 corrects model/order metadata without changing array layout",
        "polynomial_order": 0,
        "dof_per_cell": 1,
        "artifact": "transport_solution.npz",
        "model": RKDG_TRANSPORT_MODEL,
        "coordinate_conventions": {
            "mesh": "axisymmetric_rz_structured",
            "field_values_order": ["field", "axial_cell", "radial_cell"],
            "radial_coordinate": "radial_edges_m bound radial cells in meters from centerline",
            "axial_coordinate": "axial_edges_m bound axial cells in meters from inlet plane",
        },
        "normalization": {
            "source_density": "source shapes are normalized over cell volumes before field scaling",
            "conservation": "field inventories use field_values times cell_volumes_m3",
            "residual": result.summary.get("conservation_residual"),
        },
        "arrays": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "units": _transport_units(name),
                "description": _transport_array_description(name),
            }
            for name, value in arrays.items()
        },
    }


def _transport_units(name: str) -> str:
    return {
        "field_values": "arbitrary precursor density per m3 basis",
        "field_names": "label",
        "group_sets": "label",
        "decay_constants_s": "1/s",
        "radial_edges_m": "m",
        "axial_edges_m": "m",
        "cell_volumes_m3": "m3",
    }[name]


def _transport_array_description(name: str) -> str:
    return {
        "field_values": "transported scalar fields on the R-Z mesh",
        "field_names": "field labels aligned with field_values axis 0",
        "group_sets": "precursor group-set labels aligned with field_values axis 0",
        "decay_constants_s": "decay constants aligned with field_values axis 0",
        "radial_edges_m": "radial cell edge coordinates",
        "axial_edges_m": "axial cell edge coordinates",
        "cell_volumes_m3": "axisymmetric cell volumes by axial and radial cell",
    }[name]


def _first_number(mapping: Mapping[str, Any], keys: Sequence[str], *, default: float) -> float:
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return float(value)
    return float(default)


def _round_float(value: Any, digits: int = 10) -> float:
    return round(float(value), digits)
