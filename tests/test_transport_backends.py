"""Backend coverage for the R-Z transport solver.

``_original_solve`` is a frozen copy of the straightforward allocating solver
the optimized kernels replaced. It defines the scheme, so do not "simplify" it
to match the production code.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import thorium_reactor.accelerators as accelerators
from thorium_reactor.accelerators import BackendUnavailable, create_array_backend
from thorium_reactor.config import load_case_config
from thorium_reactor.paths import create_result_bundle
from thorium_reactor.sidecar_schemas import validate_bundle_sidecars
from thorium_reactor.transport import (
    RZStructuredMesh,
    TransportFieldSpec,
    build_rz_mesh,
    run_transport_case,
    rzdg,
    solve_transport_case,
    solve_transport_fields,
)

INTEGRALS = (
    "initial_inventory",
    "final_inventory",
    "source_integral",
    "decay_integral",
    "cleanup_integral",
    "outlet_integral",
    "limiter_inventory_correction",
)
DECAY = (0.0, 0.3, 4.0)
SPECS = [TransportFieldSpec(f"f{index}", "test", decay, 1.0) for index, decay in enumerate(DECAY)]


def _original_rhs(u, mesh, reaction, source, velocity, diffusion):
    dz = np.diff(mesh.axial_edges_m)
    dr = np.diff(mesh.radial_edges_m)
    areas = np.pi * (mesh.radial_edges_m[1:] ** 2 - mesh.radial_edges_m[:-1] ** 2)
    volumes = mesh.cell_volumes_m3
    rhs = source - reaction[:, None, None] * u
    flux = np.zeros((u.shape[0], u.shape[1] + 1, u.shape[2]))
    if velocity >= 0.0:
        flux[:, 1:] = velocity * u
    else:
        flux[:, :-1] = velocity * u
    rhs -= (flux[:, 1:] - flux[:, :-1]) / dz[None, :, None]
    if u.shape[2] > 1:
        conductance = 2.0 * np.pi * dz[:, None] * (mesh.radial_edges_m[1:-1] / (0.5 * (dr[:-1] + dr[1:])))[None, :]
        radial = diffusion * conductance * (u[:, :, 1:] - u[:, :, :-1])
        rhs[:, :, :-1] += radial / volumes[:, :-1]
        rhs[:, :, 1:] -= radial / volumes[:, 1:]
    if u.shape[1] > 1:
        axial = diffusion * areas / (0.5 * (dz[:-1] + dz[1:]))[:, None] * (u[:, 1:] - u[:, :-1])
        rhs[:, :-1] += axial / volumes[:-1]
        rhs[:, 1:] -= axial / volumes[1:]
    return rhs


def _original_solve(mesh, initial, source, *, dt_limit, duration, velocity, diffusion, cleanup, floor):
    decay = np.array(DECAY[: initial.shape[0]])
    volumes = mesh.cell_volumes_m3
    areas = np.pi * (mesh.radial_edges_m[1:] ** 2 - mesh.radial_edges_m[:-1] ** 2)

    def mass(u):
        return np.sum(u * volumes, axis=(1, 2))

    def euler(u, dt):
        return u + dt * _original_rhs(u, mesh, decay + cleanup, source, velocity, diffusion)

    u = initial.copy()
    totals = {key: np.zeros(initial.shape[0]) for key in INTEGRALS}
    totals["initial_inventory"] = mass(u)
    minimum = float(np.min(u))
    steps = []
    elapsed = 0.0
    while elapsed < duration:
        dt = min(dt_limit, duration - elapsed)
        raw1 = euler(u, dt)
        u1 = np.maximum(raw1, floor)
        raw2 = 0.75 * u + 0.25 * euler(u1, dt)
        u2 = np.maximum(raw2, floor)
        raw3 = u / 3 + (2 / 3) * euler(u2, dt)
        u3 = np.maximum(raw3, floor)
        totals["source_integral"] += dt * mass(source)
        for weight, stage in ((1 / 6, u), (1 / 6, u1), (2 / 3, u2)):
            totals["decay_integral"] += weight * dt * decay * mass(stage)
            totals["cleanup_integral"] += weight * dt * cleanup * mass(stage)
            outlet = stage[:, -1] if velocity >= 0.0 else stage[:, 0]
            totals["outlet_integral"] += weight * dt * abs(velocity) * np.sum(outlet * areas, axis=1)
        totals["limiter_inventory_correction"] += mass((u1 - raw1) / 6 + (2 / 3) * (u2 - raw2) + (u3 - raw3))
        u = u3
        minimum = min(minimum, float(np.min(u)))
        elapsed += dt
        steps.append(dt)
    totals["final_inventory"] = mass(u)
    return u, totals, minimum, steps


def _uniform(axial_cells: int = 7, radial_cells: int = 5) -> RZStructuredMesh:
    return build_rz_mesh(radial_cells=radial_cells, axial_cells=axial_cells, radius_m=0.3, height_m=0.9)


def _graded() -> RZStructuredMesh:
    return RZStructuredMesh(
        radial_edges_m=np.array([0.0, 0.05, 0.12, 0.2, 0.31]),
        axial_edges_m=np.array([0.0, 0.1, 0.17, 0.4, 0.5, 0.72, 0.9]),
    )


# The durations are not multiples of the time step, so every case ends on a truncated step.
CASES: dict[str, tuple[RZStructuredMesh, dict[str, float]]] = {
    "upward": (_uniform(), {}),
    "downward": (_uniform(), {"velocity": -0.8}),
    "graded_mesh": (_graded(), {}),
    "graded_mesh_downward": (_graded(), {"velocity": -0.8}),
    "zero_velocity": (_uniform(), {"velocity": 0.0}),
    "zero_diffusion": (_uniform(), {"diffusion": 0.0}),
    "zero_diffusion_downward": (_uniform(), {"diffusion": 0.0, "velocity": -0.8}),
    "reaction_only": (_uniform(), {"velocity": 0.0, "diffusion": 0.0}),
    "single_radial_cell": (_uniform(radial_cells=1), {}),
    "single_axial_cell": (_uniform(axial_cells=1), {}),
    "single_axial_cell_downward": (_uniform(axial_cells=1), {"velocity": -0.8}),
    "single_cell": (_uniform(1, 1), {}),
    "active_floor": (_uniform(), {"floor": 0.5}),
    "active_floor_downward": (_graded(), {"floor": 0.5, "velocity": -0.8}),
    "short_run": (_uniform(), {"duration": 0.004}),
}


def _problem(name: str) -> tuple[RZStructuredMesh, np.ndarray, np.ndarray, dict[str, float]]:
    mesh, overrides = CASES[name]
    settings = {"velocity": 0.8, "diffusion": 2.0e-3, "cleanup": 0.05, "floor": 0.0, "duration": 0.7531}
    settings.update(overrides)
    rng = np.random.default_rng(11)
    shape = (len(DECAY), mesh.axial_cells, mesh.radial_cells)
    return mesh, rng.uniform(0.2, 3.0, shape), rng.uniform(0.0, 2.0, shape), settings


def _solve(name: str, backend: str, **overrides: Any):
    mesh, initial, source, settings = _problem(name)
    return solve_transport_fields(
        mesh,
        SPECS,
        duration_s=overrides.get("duration_s", settings["duration"]),
        time_step_s=0.01,
        velocity_z_m_s=settings["velocity"],
        diffusion_coefficient_m2_s=settings["diffusion"],
        cleanup_rate_s=settings["cleanup"],
        source_density=source,
        initial_fields=initial,
        positivity_floor=settings["floor"],
        backend=backend,
    )


def _assert_same_solution(result, reference, *, rtol: float = 1.0e-11) -> None:
    np.testing.assert_allclose(result.field_values, reference.field_values, rtol=rtol, atol=0.0)
    for key in INTEGRALS:
        np.testing.assert_allclose(
            [field[key] for field in result.summary["fields"]],
            [field[key] for field in reference.summary["fields"]],
            rtol=rtol,
            atol=0.0,
            err_msg=key,
        )
    assert result.summary["minimum_field_value"] == pytest.approx(reference.summary["minimum_field_value"], rel=rtol)
    for key in ("status", "step_count", "effective_time_step_s", "stable_time_step_s"):
        assert result.summary[key] == reference.summary[key]


@pytest.mark.parametrize("name", CASES)
def test_numpy_kernel_matches_the_original_formulas(name: str) -> None:
    mesh, initial, source, settings = _problem(name)
    result = _solve(name, "numpy")
    fields, totals, minimum, steps = _original_solve(
        mesh,
        initial,
        source,
        dt_limit=result.summary["effective_time_step_s"],
        duration=settings["duration"],
        velocity=settings["velocity"],
        diffusion=settings["diffusion"],
        cleanup=settings["cleanup"],
        floor=settings["floor"],
    )

    np.testing.assert_allclose(result.field_values, fields, rtol=1.0e-12, atol=0.0)
    for key in INTEGRALS:
        actual = [field[key] for field in result.summary["fields"]]
        np.testing.assert_allclose(actual, totals[key], rtol=1.0e-11, atol=0.0, err_msg=key)
    assert result.summary["minimum_field_value"] == pytest.approx(minimum, rel=1.0e-12)
    assert result.summary["step_count"] == len(steps)
    assert steps[-1] < result.summary["effective_time_step_s"]
    assert (result.summary["limiter_inventory_correction"] > 0.0) == (settings["floor"] > 0.0)


@pytest.mark.parametrize(
    ("duration", "limit"), [(1.0, 0.1), (0.7, 0.1), (2.0, 9.352122832727832e-05), (0.05, 0.05), (0.01, 0.3), (0.0, 0.1)]
)
def test_step_blocks_reproduce_the_sequential_time_loop(duration: float, limit: float) -> None:
    expected = []
    elapsed = 0.0
    while elapsed < duration:
        dt = min(limit, duration - elapsed)
        elapsed += dt
        expected.append(dt)

    blocks = list(rzdg._step_blocks(duration, limit))

    assert [dt for dt, steps in blocks for _ in range(steps)] == expected
    assert all(0 < steps <= rzdg.TRANSPORT_STEPS_PER_BLOCK for _, steps in blocks)


def test_step_blocks_refuse_a_step_that_cannot_advance_time() -> None:
    with pytest.raises(RuntimeError, match="cannot advance"):
        list(rzdg._step_blocks(1.0, 0.0))


def test_field_batches_and_step_blocks_do_not_change_the_solution(monkeypatch) -> None:
    whole = _solve("graded_mesh", "numpy")
    monkeypatch.setattr(rzdg, "_NUMPY_BATCH_ELEMENTS", 2 * 24)
    monkeypatch.setattr(rzdg, "TRANSPORT_STEPS_PER_BLOCK", 7)
    split = _solve("graded_mesh", "numpy")

    np.testing.assert_array_equal(split.field_values, whole.field_values)
    _assert_same_solution(split, whole, rtol=1.0e-13)


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu"])
def test_solution_does_not_alias_the_initial_fields(backend: str) -> None:
    if backend != "numpy":
        pytest.importorskip("torch")
    mesh, initial, _, _ = _problem("upward")
    before = initial.copy()
    kwargs = {"time_step_s": 0.01, "velocity_z_m_s": 0.8, "initial_fields": initial, "backend": backend}

    unchanged = solve_transport_fields(mesh, SPECS, duration_s=0.0, **kwargs)
    solve_transport_fields(mesh, SPECS, duration_s=0.1, **kwargs)

    assert unchanged.summary["step_count"] == 0
    np.testing.assert_array_equal(unchanged.field_values, before)
    np.testing.assert_array_equal(initial, before)
    assert not np.shares_memory(unchanged.field_values, initial)


# --------------------------------------------------------------------------
# torch
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASES)
def test_torch_cpu_matches_numpy(name: str) -> None:
    pytest.importorskip("torch")
    result = _solve(name, "torch-cpu")

    _assert_same_solution(result, _solve(name, "numpy"))
    assert result.summary["backend"] == "torch-cpu"


def test_torch_kernel_reads_back_once_per_block(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    reads = []
    for name in ("cpu", "item", "tolist", "__bool__", "__float__"):

        def counted(self, *args, _original=getattr(torch.Tensor, name), **kwargs):
            reads.append(1)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, counted)
    monkeypatch.setattr(rzdg, "TRANSPORT_STEPS_PER_BLOCK", 25)

    totals = []
    for duration_s in (0.255, 1.005):
        reads.clear()
        _solve("active_floor", "torch-cpu", duration_s=duration_s)
        totals.append(len(reads))

    # 26 and 101 steps: one and four full blocks, each followed by a truncated step.
    assert totals[1] - totals[0] == 3


@pytest.mark.hardware
def test_torch_xpu_matches_numpy() -> None:
    pytest.importorskip("torch")
    try:
        rzdg._float64_torch_backend("torch-xpu")
    except BackendUnavailable as exc:
        pytest.skip(str(exc))
    for name in CASES:
        result = _solve(name, "torch-xpu")
        _assert_same_solution(result, _solve(name, "numpy"))
        assert result.summary["backend"] == "torch-xpu"
        assert result.summary["backend_report"]["details"]["dtype"] == "float64"


# --------------------------------------------------------------------------
# backend selection
# --------------------------------------------------------------------------


def test_auto_keeps_small_problems_on_numpy_without_opening_a_device(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("auto must not open a device below the threshold")

    monkeypatch.setattr(rzdg, "create_array_backend", refuse)
    summary = _solve("upward", "auto").summary

    assert summary["backend"] == "numpy"
    assert summary["backend_report"]["requested"] == "auto"
    assert summary["backend_report"]["elements"] == 3 * 7 * 5
    assert summary["backend_report"]["details"] == {"name": "numpy", "device": "cpu", "dtype": "float64"}


def test_auto_tries_only_gpus_at_the_threshold(monkeypatch) -> None:
    requests = []

    def unavailable(name, **kwargs):
        requests.append((name, kwargs["dtype"]))
        raise BackendUnavailable("no device here")

    monkeypatch.setattr(accelerators, "create_array_backend", unavailable)
    monkeypatch.setattr(rzdg, "TRANSPORT_GPU_ELEMENT_THRESHOLD", 3 * 7 * 5)
    summary = _solve("upward", "auto").summary

    assert requests == [("opencl", "float64"), ("torch-xpu", "float64"), ("torch-cuda", "float64")]
    assert summary["backend"] == "numpy"
    assert "no device here" in summary["backend_report"]["reason"]


def test_auto_uses_the_xpu_when_one_is_available(monkeypatch) -> None:
    pytest.importorskip("torch")

    def stand_in(name, **kwargs):
        if name == "opencl":
            raise BackendUnavailable("no OpenCL here")
        assert name == "torch-xpu"
        backend = create_array_backend("torch-cpu", **kwargs)
        backend.name, backend.device_label = name, "stand-in device"
        return backend

    monkeypatch.setattr(accelerators, "create_array_backend", stand_in)
    monkeypatch.setattr(rzdg, "create_array_backend", stand_in)
    monkeypatch.setattr(rzdg, "TRANSPORT_GPU_ELEMENT_THRESHOLD", 1)
    result = _solve("upward", "auto")

    assert result.summary["backend"] == "torch-xpu"
    assert result.summary["device"] == "stand-in device"
    _assert_same_solution(result, _solve("upward", "numpy"))


def test_device_without_float64_is_refused_or_falls_back(monkeypatch) -> None:
    def refuse(*args, dtype, **kwargs):
        assert dtype == "float64"
        raise BackendUnavailable("Some iGPU has no float64 support.")

    monkeypatch.setattr(accelerators, "create_array_backend", refuse)
    monkeypatch.setattr(rzdg, "create_array_backend", refuse)
    monkeypatch.setattr(rzdg, "TRANSPORT_GPU_ELEMENT_THRESHOLD", 1)

    with pytest.raises(BackendUnavailable, match="Some iGPU has no float64"):
        _solve("upward", "torch-xpu")
    summary = _solve("upward", "auto").summary
    assert summary["backend"] == "numpy"
    assert "float64" in summary["backend_report"]["reason"]


def test_missing_torch_is_reported_as_an_unavailable_backend(monkeypatch) -> None:
    def missing(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'torch'")

    monkeypatch.setattr(rzdg, "create_array_backend", missing)
    with pytest.raises(BackendUnavailable, match="No module named 'torch'"):
        _solve("upward", "torch-cpu")


@pytest.mark.parametrize("name", ["python", "cuda", ""])
def test_unknown_transport_backend_is_rejected(name: str) -> None:
    with pytest.raises(BackendUnavailable, match="Unsupported transport backend"):
        _solve("upward", name)


@pytest.mark.parametrize("backend", ["auto", "torch-cpu"])
def test_transport_case_records_the_backend_that_ran(tmp_path, backend: str) -> None:
    if backend != "auto":
        pytest.importorskip("torch")
    repo_root = Path(__file__).resolve().parents[1]
    config = load_case_config(repo_root / "configs" / "cases" / "immersed_pool_reference" / "case.yaml")
    config.data["transport_solver"] = {"radial_cells": 3, "axial_cells": 4, "duration_s": 0.05, "velocity_z_m_s": 0.01}
    bundle = create_result_bundle(tmp_path, config.name, "transport-backend")

    run_transport_case(config, bundle, {}, backend=backend)

    persisted = json.loads((bundle.root / "transport_summary.json").read_text(encoding="utf-8"))
    selected = "numpy" if backend == "auto" else backend
    assert persisted["backend"] == persisted["backend_report"]["selected"] == selected
    assert persisted["backend_report"]["requested"] == backend
    assert persisted["device"] == persisted["backend_report"]["details"]["device"] == "cpu"
    assert math.isfinite(persisted["conservation_residual"])
    assert validate_bundle_sidecars(bundle.root) == []


# --------------------------------------------------------------------------
# several devices
# --------------------------------------------------------------------------

#: Rows of 16 cells: torch on a CPU rounds the elements left over from its vector
#: loop differently, and where those fall depends on what shares the array. GPUs
#: treat every element alike.
ROW = 16
SHARED_SPECS = [TransportFieldSpec(f"f{index}", "test", 0.4 * index, 1.0) for index in range(5)]


class _HostKernel(rzdg._NumpyKernel):
    """The numpy kernel behind the interface of the torch one, for machines without torch."""

    def __init__(self, backend, *problem) -> None:
        super().__init__(*problem)
        self._backend = backend

    def load_kernels(self, dt: float, fields: np.ndarray) -> None:
        self.advance(dt, 1)
        self._state[:] = fields.reshape(-1)


class _HostTensor(np.ndarray):
    def cpu(self) -> _HostTensor:
        return self


#: As much of torch as the solver needs to see whether a device has float64.
_PROBED_TORCH = SimpleNamespace(
    float64=np.float64, ones=lambda count, *, dtype, device: np.ones(count, dtype).view(_HostTensor)
)


def _use_gpus(
    monkeypatch,
    count: int,
    *,
    indices: Sequence[int] | None = None,
    memory_bytes: int | None = None,
    torch_kernel: bool = False,
) -> list[int]:
    """Let CPUs pose as ``count`` matching XPUs, and record which are opened.

    They stand in for ``create_array_backend`` and know their index only from its
    arguments, as real devices do, so an index lost on the way there shows.

    CI has no torch, so only the tests that are about the torch kernel ask for it.
    """
    opened: list[int] = []
    pose = {
        "name": "torch-xpu",
        "device_label": "stand-in GPU",
        "dtype_name": "float64",
        "matching_device_indices": lambda: list(range(count) if indices is None else indices),
        "device_total_memory_bytes": lambda: memory_bytes,
    }

    def open_backend(name, *, dtype, device_index=0):
        assert (name, dtype) == ("torch-xpu", "float64")
        opened.append(device_index)
        backend = (
            create_array_backend("torch-cpu", dtype=dtype)
            if torch_kernel
            else SimpleNamespace(torch=_PROBED_TORCH, device="cpu")
        )
        vars(backend).update(pose, device_index=device_index)
        return backend

    if torch_kernel:
        pytest.importorskip("torch")
    else:
        monkeypatch.setattr(rzdg, "_TorchKernel", _HostKernel)
    monkeypatch.setattr(rzdg, "create_array_backend", open_backend)
    monkeypatch.setattr(rzdg, "find_gpu_backend", lambda **kwargs: ("torch-xpu", ""))
    monkeypatch.setattr(accelerators, "find_gpu_backend", lambda **kwargs: ("torch-xpu", ""))
    return opened


def _solve_shared(*, devices: int | str, floor: float = 0.0, backend: str = "torch-xpu", velocity: float = 0.8):
    mesh = _uniform(axial_cells=12, radial_cells=ROW)
    rng = np.random.default_rng(5)
    shape = (len(SHARED_SPECS), mesh.axial_cells, mesh.radial_cells)
    return solve_transport_fields(
        mesh,
        SHARED_SPECS,
        duration_s=0.7531,
        time_step_s=0.01,
        velocity_z_m_s=velocity,
        diffusion_coefficient_m2_s=2.0e-3,
        cleanup_rate_s=0.05,
        source_density=rng.uniform(0.0, 2.0, shape),
        initial_fields=rng.uniform(0.2, 3.0, shape),
        positivity_floor=floor,
        backend=backend,
        devices=devices,
    )


def _numbers(result) -> dict[str, Any]:
    """Everything a solve reports, except which devices ran it."""
    return {key: value for key, value in result.summary.items() if key not in ("backend_report", "device")}


@pytest.mark.parametrize("floor", [0.0, 0.5])
@pytest.mark.parametrize("velocity", [0.8, -0.8])
@pytest.mark.parametrize("devices", [2, 3, 5])
def test_fields_do_not_depend_on_the_number_of_devices(
    monkeypatch, devices: int, velocity: float, floor: float
) -> None:
    _use_gpus(monkeypatch, 5, torch_kernel=True)
    monkeypatch.setattr(rzdg, "TRANSPORT_STEPS_PER_BLOCK", 25)
    alone = _solve_shared(devices=1, floor=floor, velocity=velocity)
    shared = _solve_shared(devices=devices, floor=floor, velocity=velocity)

    np.testing.assert_array_equal(shared.field_values, alone.field_values)
    assert _numbers(shared) == _numbers(alone)
    assert (alone.summary["limiter_inventory_correction"] > 0.0) == (floor > 0.0)
    report = shared.summary["backend_report"]
    assert [device["index"] for device in report["devices"]] == list(range(devices))
    assert sum(device["fields"] for device in report["devices"]) == len(SHARED_SPECS)
    assert sum(device["elements"] for device in report["devices"]) == report["elements"] == 5 * 12 * ROW
    assert shared.summary["device"] == f"{devices} x stand-in GPU"
    assert alone.summary["device"] == "stand-in GPU"


@pytest.mark.parametrize("floor", [0.0, 0.5])
def test_shares_are_put_back_together_in_order(monkeypatch, floor: float) -> None:
    """The splitting, threading and merging above, where there is no torch."""
    _use_gpus(monkeypatch, 3)
    monkeypatch.setattr(rzdg, "TRANSPORT_STEPS_PER_BLOCK", 25)
    shared = _solve_shared(devices=3, floor=floor)
    alone = _solve_shared(devices=1, floor=floor, backend="numpy")

    np.testing.assert_array_equal(shared.field_values, alone.field_values)
    # The numpy kernel sums a batch of fields together, so its sums may round differently.
    _assert_same_solution(shared, alone, rtol=1.0e-13)


def test_every_share_runs_on_a_device_of_its_own(monkeypatch) -> None:
    """Shares that all run on the first device give the right fields, only later."""
    # Another GPU may sit between two matching ones.
    opened = _use_gpus(monkeypatch, 3, indices=[0, 2, 3])
    advance = _HostKernel.advance
    ran: dict[int, int] = {}

    def recorded(self, dt, steps):
        ran[self._backend.device_index] = self._field_count
        return advance(self, dt, steps)

    monkeypatch.setattr(_HostKernel, "advance", recorded)
    report = _solve_shared(devices=3).summary["backend_report"]

    assert opened == [0, 2, 3]
    assert ran == {0: 2, 2: 2, 3: 1}
    assert {device["index"]: device["fields"] for device in report["devices"]} == ran


@pytest.mark.parametrize("decays", [(5.0, 1.0, 0.0), (0.0, 5.0, 1.0), (1.0, 0.0, 5.0)])
def test_the_smallest_value_may_come_from_any_device(monkeypatch, decays: tuple[float, ...]) -> None:
    _use_gpus(monkeypatch, 3)
    specs = [TransportFieldSpec(f"f{index}", "test", decay, 1.0) for index, decay in enumerate(decays)]
    mesh = _uniform()
    result = solve_transport_fields(
        mesh,
        specs,
        duration_s=0.5,
        time_step_s=0.01,
        initial_fields=np.ones((3, mesh.axial_cells, mesh.radial_cells)),
        backend="torch-xpu",
        devices=3,
    )

    # Nothing but decay: the smallest value is the last one of the field that decays fastest.
    smallest = result.field_values.min(axis=(1, 2))
    assert int(smallest.argmin()) == decays.index(5.0)
    assert result.summary["minimum_field_value"] == smallest.min() < 0.1


@pytest.mark.parametrize("floor", [0.0, 0.5])
@pytest.mark.parametrize("velocity", [0.8, -0.8])
@pytest.mark.parametrize(
    ("launch_elements", "batches", "tiles"), [(2 * 12 * ROW, 3, 1), (12 * ROW, 5, 1), (5 * ROW, 5, 3), (1, 5, 4)]
)
def test_batches_and_tiles_do_not_change_the_solution(
    monkeypatch, launch_elements: int, batches: int, tiles: int, velocity: float, floor: float
) -> None:
    """Large fields are advanced in overlapping row tiles; each stage must still see the rows it needs."""
    pytest.importorskip("torch")
    whole = _solve_shared(devices=1, backend="torch-cpu", floor=floor, velocity=velocity)
    monkeypatch.setattr(rzdg, "_TORCH_BATCH_ELEMENTS", launch_elements)
    assert len(rzdg._torch_batches(5, 12 * ROW)) == batches
    assert len(rzdg._stage_rows(1, 12, ROW)) == tiles
    split = _solve_shared(devices=1, backend="torch-cpu", floor=floor, velocity=velocity)

    np.testing.assert_array_equal(split.field_values, whole.field_values)
    _assert_same_solution(split, whole, rtol=1.0e-13)


@pytest.mark.parametrize("axial_cells", [1, 2, 3, 7, 12, 100])
@pytest.mark.parametrize("launch_elements", [1, 40, 10_000])
def test_every_stage_covers_every_row_once(monkeypatch, axial_cells: int, launch_elements: int) -> None:
    monkeypatch.setattr(rzdg, "_TORCH_BATCH_ELEMENTS", launch_elements)
    tiles = rzdg._stage_rows(1, axial_cells, 4)

    for stage in range(3):
        rows = [row for tile in tiles for row in range(axial_cells)[tile[stage]]]
        assert rows == list(range(axial_cells))


def test_auto_shares_the_fields_only_when_each_device_gets_enough(monkeypatch) -> None:
    opened = _use_gpus(monkeypatch, 4)
    elements = 5 * 12 * ROW
    used = {}
    for floor in (elements + 1, elements // 2, elements // 3, 1):
        monkeypatch.setattr(rzdg, "TRANSPORT_MULTI_DEVICE_ELEMENT_FLOOR", floor)
        opened.clear()
        report = _solve_shared(devices="auto").summary["backend_report"]
        used[floor] = [device["fields"] for device in report["devices"]]
        assert opened == list(range(len(used[floor])))

    assert list(used.values()) == [[5], [3, 2], [2, 2, 1], [2, 1, 1, 1]]


def test_devices_beyond_the_field_count_stay_idle(monkeypatch) -> None:
    _use_gpus(monkeypatch, 8)
    report = _solve_shared(devices=7).summary["backend_report"]

    assert [device["fields"] for device in report["devices"]] == [1] * 5


def test_asking_for_several_devices_uses_a_gpu_for_a_small_problem(monkeypatch) -> None:
    _use_gpus(monkeypatch, 2)
    summary = _solve_shared(devices=2, backend="auto").summary

    assert summary["backend"] == "torch-xpu"
    assert summary["backend_report"]["requested"] == "auto"
    assert summary["backend_report"]["reason"] == "2 devices requested"


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu"])
def test_several_devices_on_a_cpu_backend_are_refused(backend: str) -> None:
    with pytest.raises(BackendUnavailable, match=f"2 devices requested, but {backend} runs on the CPU only"):
        _solve_shared(devices=2, backend=backend)


def test_more_devices_than_exist_are_refused(monkeypatch) -> None:
    _use_gpus(monkeypatch, 2)
    with pytest.raises(BackendUnavailable, match="3 devices requested, but torch-xpu has 2 matching 'stand-in GPU'"):
        _solve_shared(devices=3)


@pytest.mark.parametrize("devices", [0, -1, "two", None])
def test_invalid_device_counts_are_refused(devices: Any) -> None:
    with pytest.raises(BackendUnavailable, match="Invalid device count"):
        _solve_shared(devices=devices, backend="numpy")


def test_a_failing_device_fails_the_solve_and_stops_the_others(monkeypatch) -> None:
    _use_gpus(monkeypatch, 3)
    monkeypatch.setattr(rzdg, "TRANSPORT_STEPS_PER_BLOCK", 1)
    advance = _HostKernel.advance
    main_thread = threading.get_ident()
    failure = RuntimeError("device lost")
    failed = threading.Event()
    blocks_after_failure = []

    def fail_second(self, dt, steps):
        if threading.get_ident() == main_thread:
            return advance(self, dt, steps)
        if self._backend.device_index == 1:
            failed.set()
            raise failure
        # The others only go on once the failure has happened, so whatever they
        # still do is what it took to stop them.
        assert failed.wait(timeout=30.0)
        blocks_after_failure.append(self)
        threading.Event().wait(0.05)
        return advance(self, dt, steps)

    monkeypatch.setattr(_HostKernel, "advance", fail_second)
    with pytest.raises(RuntimeError) as caught:
        _solve_shared(devices=3)

    assert caught.value is failure
    assert len(blocks_after_failure) < 40  # of 152
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("transport-shard")]


def test_the_failure_that_came_first_is_the_one_raised(monkeypatch) -> None:
    """A later one may only be a consequence of it, whatever the order of the devices."""
    _use_gpus(monkeypatch, 3)
    advance = _HostKernel.advance
    main_thread = threading.get_ident()
    first = RuntimeError("device lost")
    all_running = threading.Barrier(3)
    failed = threading.Event()

    def fail_last_device_first(self, dt, steps):
        if threading.get_ident() == main_thread:
            return advance(self, dt, steps)
        # No device can be stopped before it fails: all are inside a block by now.
        all_running.wait(timeout=30.0)
        if self._backend.device_index == 2:
            failed.set()
            raise first
        assert failed.wait(timeout=30.0)
        time.sleep(0.2)
        raise RuntimeError(f"device {self._backend.device_index} failed later")

    monkeypatch.setattr(_HostKernel, "advance", fail_last_device_first)
    with pytest.raises(RuntimeError) as caught:
        _solve_shared(devices=3)

    assert caught.value is first


def test_a_thread_that_cannot_start_fails_the_solve_and_stops_the_others(monkeypatch) -> None:
    _use_gpus(monkeypatch, 2)
    monkeypatch.setattr(rzdg, "TRANSPORT_STEPS_PER_BLOCK", 1)
    advance = _HostKernel.advance
    main_thread = threading.get_ident()
    start = threading.Thread.start
    workers = []
    blocks = []

    def counted(self, dt, steps):
        if threading.get_ident() != main_thread:
            blocks.append(self)
            time.sleep(0.05)
        return advance(self, dt, steps)

    def limited(self):
        if self.name.startswith("transport-shard"):
            workers.append(self)
            if len(workers) == 2:
                raise RuntimeError("can't start new thread")
        start(self)

    monkeypatch.setattr(_HostKernel, "advance", counted)
    monkeypatch.setattr(threading.Thread, "start", limited)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        _solve_shared(devices=2)

    assert len(blocks) < 20  # of 76 for each device
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("transport-shard")]


@pytest.mark.parametrize("floor", [0.0, 0.5])
def test_device_threads_only_use_kernels_that_are_already_loaded(monkeypatch, floor: float) -> None:
    """Two threads reaching a new GPU kernel together crash older SYCL runtimes.

    No CPU backend can show that crash, so this checks the rule that prevents it:
    every operation of a thread was used before, on its device, by the main thread.
    """
    _use_gpus(monkeypatch, 2, torch_kernel=True)
    from torch.utils._python_dispatch import TorchDispatchMode

    # Two batches on the first device, of different widths.
    monkeypatch.setattr(rzdg, "_TORCH_BATCH_ELEMENTS", 2 * 12 * ROW)
    main_thread = threading.get_ident()
    loaded: dict[int, set[str]] = {0: set(), 1: set()}
    threaded: dict[int, set[str]] = {0: set(), 1: set()}
    first_thread_start: list[int] = []

    class Record(TorchDispatchMode):
        def __init__(self, operations):
            super().__init__()
            self.operations = operations

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.operations.add(str(func))
            return func(*args, **(kwargs or {}))

    advance = rzdg._TorchKernel.advance

    def recorded(self, dt, steps):
        index = self._backend.device_index
        in_main = threading.get_ident() == main_thread
        if in_main:
            assert not first_thread_start, "a kernel was loaded while another device was already running"
        else:
            first_thread_start.append(index)
        with Record((loaded if in_main else threaded)[index]):
            return advance(self, dt, steps)

    monkeypatch.setattr(rzdg._TorchKernel, "advance", recorded)
    _solve_shared(devices=2, floor=floor)

    for index in (0, 1):
        assert threaded[index] <= loaded[index]
        assert any("addcmul" in name for name in threaded[index])
        assert any("clamp" in name for name in threaded[index]) == (floor > 0.0)


# --------------------------------------------------------------------------
# memory and mesh refinement
# --------------------------------------------------------------------------


@pytest.mark.parametrize("floor", [0.0, 0.5])
@pytest.mark.parametrize("launch_elements", [2**20, 2 * 96 * 96, 96 * 40])
def test_memory_estimate_counts_the_arrays_the_kernel_holds(monkeypatch, floor: float, launch_elements: int) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(rzdg, "_TORCH_BATCH_ELEMENTS", launch_elements)
    mesh = _uniform(axial_cells=96, radial_cells=96)
    fields = np.ones((5, 96, 96))
    stencil = rzdg._build_stencil(rzdg._build_operator_geometry(mesh), 0.8, 2.0e-3)
    kernel = rzdg._TorchKernel(rzdg._float64_torch_backend("torch-cpu"), stencil, np.ones(5), fields, fields, floor)
    kernel.advance(1.0e-4, 1)

    held: dict[int, int] = {}

    def visit(value: Any) -> None:
        if torch.is_tensor(value):
            held[value.untyped_storage().data_ptr()] = value.untyped_storage().nbytes()
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(list(vars(kernel).values()))
    assert rzdg._estimate_device_bytes(fields.shape, floor) == pytest.approx(sum(held.values()), rel=2.0e-3)


def test_a_problem_that_does_not_fit_is_refused_before_it_is_allocated(monkeypatch) -> None:
    needed = rzdg._estimate_device_bytes((5, 12, ROW), 0.0)
    _use_gpus(monkeypatch, 2, memory_bytes=int(needed / rzdg.TRANSPORT_MEMORY_FRACTION) + 1)
    _solve_shared(devices=1)

    _use_gpus(monkeypatch, 2, memory_bytes=int(needed / rzdg.TRANSPORT_MEMORY_FRACTION) - 1)
    # Each of two devices only holds its share.
    _solve_shared(devices=2)

    def allocated(*args, **kwargs):
        raise AssertionError("the solver allocated before it checked the memory")

    monkeypatch.setattr(rzdg, "_build_operator_geometry", allocated)
    with pytest.raises(BackendUnavailable, match=r"5 fields on 16 radial x 12 axial cells need about .* GiB"):
        _solve_shared(devices=1)


def test_the_memory_check_counts_the_arrays_of_a_positive_floor(monkeypatch) -> None:
    needed, needed_with_floor = (rzdg._estimate_device_bytes((5, 12, ROW), floor) for floor in (0.0, 0.5))
    between = (needed + needed_with_floor) / 2
    _use_gpus(monkeypatch, 1, memory_bytes=int(between / rzdg.TRANSPORT_MEMORY_FRACTION))

    _solve_shared(devices=1)
    with pytest.raises(BackendUnavailable, match="need about"):
        _solve_shared(devices=1, floor=0.5)


def _pool_case(**settings: Any):
    repo_root = Path(__file__).resolve().parents[1]
    config = load_case_config(repo_root / "configs" / "cases" / "immersed_pool_reference" / "case.yaml")
    config.data["transport_solver"] = {
        "radial_cells": 3,
        "axial_cells": 4,
        "duration_s": 0.05,
        "velocity_z_m_s": 0.3,
        **settings,
    }
    return config


def test_a_refined_case_that_does_not_fit_is_refused_before_it_is_allocated(monkeypatch) -> None:
    _use_gpus(monkeypatch, 1, memory_bytes=32 * 2**30)

    def allocated(*args, **kwargs):
        raise AssertionError("the case allocated before it checked the memory")

    monkeypatch.setattr(rzdg, "_source_density", allocated)
    monkeypatch.setattr(rzdg, "_build_operator_geometry", allocated)
    with pytest.raises(BackendUnavailable, match=r"30,000 radial x 40,000 axial .* of the 32\.0 GiB on stand-in GPU"):
        solve_transport_case(_pool_case(), {}, refine=10_000, backend="torch-xpu")


def test_refinement_multiplies_both_cell_counts(tmp_path) -> None:
    config = _pool_case()
    bundle = create_result_bundle(tmp_path, config.name, "refined")
    refined = run_transport_case(config, bundle, {}, refine=3, backend="numpy")
    explicit = solve_transport_case(_pool_case(radial_cells=9, axial_cells=12), {}, backend="numpy")

    persisted = json.loads((bundle.root / "transport_summary.json").read_text(encoding="utf-8"))
    assert persisted["refinement"] == {"factor": 3, "base_radial_cells": 3, "base_axial_cells": 4}
    assert (persisted["mesh"]["radial_cells"], persisted["mesh"]["axial_cells"]) == (9, 12)
    with np.load(bundle.root / "transport_solution.npz") as artifact:
        np.testing.assert_array_equal(artifact["field_values"], explicit.field_values)
    assert refined["fields"] == explicit.summary["fields"]
    assert validate_bundle_sidecars(bundle.root) == []


def test_unrefined_case_is_the_configured_problem() -> None:
    """The default, a factor of one and a direct solve of the configured mesh agree in every bit."""
    config = _pool_case(diffusion_coefficient_m2_s=1.0e-4, cleanup_rate_s=0.01, duration_s=0.5, time_step_s=0.01)
    default = solve_transport_case(config, {})
    factor_one = solve_transport_case(config, {}, refine=1)
    mesh = build_rz_mesh(config, radial_cells=3, axial_cells=4)
    source = rzdg._source_density(mesh, default.field_specs, {})
    direct = solve_transport_fields(
        mesh,
        default.field_specs,
        duration_s=0.5,
        time_step_s=0.01,
        velocity_z_m_s=0.3,
        diffusion_coefficient_m2_s=1.0e-4,
        cleanup_rate_s=0.01,
        source_density=source,
        initial_fields=rzdg._initial_fields(mesh, default.field_specs, source, cleanup_rate_s=0.01),
    )

    assert default.summary["step_count"] >= 50
    np.testing.assert_array_equal(factor_one.field_values, default.field_values)
    np.testing.assert_array_equal(direct.field_values, default.field_values)
    assert factor_one.summary == default.summary


@pytest.mark.parametrize(
    ("time_step_s", "duration_s", "unrefined_step_s"),
    [(0.01, 0.05, 0.01), (1.0e-9, 5.0e-9, 1.0e-9), (1.0e-12, 5.0e-9, 1.0e-9), (0.2, 0.05, 0.05)],
    ids=["configured", "at_the_smallest_step", "below_the_smallest_step", "longer_than_the_run"],
)
def test_refinement_divides_a_configured_time_step(
    time_step_s: float, duration_s: float, unrefined_step_s: float
) -> None:
    # Slow enough for the CFL limit to leave the configured step alone.
    config = _pool_case(time_step_s=time_step_s, duration_s=duration_s, velocity_z_m_s=0.01)

    steps = [solve_transport_case(config, {}, refine=refine).summary["effective_time_step_s"] for refine in (1, 2, 4)]

    assert steps == [unrefined_step_s, unrefined_step_s / 2, unrefined_step_s / 4]


@pytest.mark.parametrize("refine", [0, -2, 1.5, True, "2"])
def test_invalid_refinement_factors_are_refused(refine: Any) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        solve_transport_case(_pool_case(), {}, refine=refine)


# --------------------------------------------------------------------------
# real devices
# --------------------------------------------------------------------------


def _float64_gpu() -> str | None:
    """A backend whose GPU can run the solver; None where there is no such GPU."""
    for name in accelerators.GPU_ARRAY_BACKENDS:
        try:
            rzdg._float64_torch_backend(name)
        except BackendUnavailable:
            continue
        return name
    return None


@pytest.fixture
def gpu() -> str:
    name = _float64_gpu()
    if name is None:
        pytest.skip("no GPU with float64")
    return name


def _refined_flagship(refine: int, *, backend: str, devices: int = 1, duration_s: float = 0.02, floor: float = 0.0):
    repo_root = Path(__file__).resolve().parents[1]
    config = load_case_config(repo_root / "configs" / "cases" / "flagship_grid_msr" / "case.yaml")
    config.data["transport_solver"].update(duration_s=duration_s, velocity_z_m_s=0.5, positivity_floor=floor)
    return solve_transport_case(config, {}, refine=refine, backend=backend, devices=devices)


@pytest.mark.hardware
def test_gpu_matches_numpy(gpu: str) -> None:
    for name in CASES:
        _assert_same_solution(_solve(name, gpu), _solve(name, "numpy"))


@pytest.mark.hardware
@pytest.mark.parametrize("refine", [4, 8, 20])
def test_gpu_matches_numpy_on_refined_meshes(gpu: str, refine: int) -> None:
    """One batch, several batches, and fields cut into row tiles."""
    duration_s = 0.002
    result = _refined_flagship(refine, backend=gpu, duration_s=duration_s)

    _assert_same_solution(result, _refined_flagship(refine, backend="numpy", duration_s=duration_s))


@pytest.mark.hardware
@pytest.mark.parametrize("floor", [0.0, 1.0e-9])
@pytest.mark.parametrize("refine", [1, 8])
def test_threads_sharing_a_gpu_give_the_result_of_one(monkeypatch, gpu: str, refine: int, floor: float) -> None:
    """Real GPU kernels under several threads, on a machine with only one card."""

    def first_card(name, *, device_index=0, **kwargs):
        backend = create_array_backend(name, **kwargs)
        backend.device_index = device_index
        backend.matching_device_indices = lambda: [0, 1, 2]
        return backend

    alone = _refined_flagship(refine, backend=gpu, floor=floor)
    monkeypatch.setattr(rzdg, "create_array_backend", first_card)
    # Memory queries follow the index, and only the first card is certain to exist.
    monkeypatch.setattr(rzdg, "_check_device_memory", lambda *args: None)
    shared = _refined_flagship(refine, backend=gpu, devices=3, floor=floor)

    assert len(shared.summary["backend_report"]["devices"]) == 3
    np.testing.assert_array_equal(shared.field_values, alone.field_values)
    assert _numbers(shared) == _numbers(alone)


@pytest.mark.hardware
@pytest.mark.parametrize("floor", [0.0, 1.0e-9])
@pytest.mark.parametrize("refine", [1, 8])
def test_two_gpus_give_the_result_of_one(gpu: str, refine: int, floor: float) -> None:
    matching = rzdg._float64_torch_backend(gpu).matching_device_indices()[:2]
    if len(matching) < 2:
        pytest.skip("needs two matching GPUs")
    cards = [rzdg._float64_torch_backend(gpu, index) for index in matching]
    held_before = []
    for card in cards:
        card.reset_peak_memory_stats()
        held_before.append(card.memory_allocated_bytes())
    two = _refined_flagship(refine, backend=gpu, devices=2, floor=floor)
    held = [card.max_memory_allocated_bytes() - before for card, before in zip(cards, held_before)]
    one = _refined_flagship(refine, backend=gpu, devices=1, floor=floor)

    # The results would be the same if one card ran both shares, so look at the cards too.
    devices = two.summary["backend_report"]["devices"]
    assert [device["index"] for device in devices] == matching
    for device, device_bytes in zip(devices, held):
        # The state and the source of its fields, in float64.
        assert device_bytes >= 2 * 8 * device["elements"]
    np.testing.assert_array_equal(two.field_values, one.field_values)
    assert _numbers(two) == _numbers(one)


@pytest.mark.hardware
@pytest.mark.parametrize("floor", [0.0, 1.0e-9])
def test_memory_estimate_matches_the_measured_peak(gpu: str, floor: float) -> None:
    backend = rzdg._float64_torch_backend(gpu)
    mesh = build_rz_mesh(radial_cells=36 * 8, axial_cells=72 * 8, radius_m=1.0, height_m=2.0)
    fields = np.ones((15, mesh.axial_cells, mesh.radial_cells))
    stencil = rzdg._build_stencil(rzdg._build_operator_geometry(mesh), 0.5, 1.0e-5)
    before = backend.memory_allocated_bytes()
    backend.reset_peak_memory_stats()
    kernel = rzdg._TorchKernel(backend, stencil, np.ones(15), fields, fields, floor)
    kernel.advance(1.0e-5, 3)

    measured = backend.max_memory_allocated_bytes() - before
    assert rzdg._estimate_device_bytes(fields.shape, floor) == pytest.approx(measured, rel=0.02)
