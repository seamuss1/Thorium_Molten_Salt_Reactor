"""The tiled OpenCL transport kernel against the NumPy one."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import usable_opencl

import thorium_reactor.accelerators as accelerators
from thorium_reactor.accelerators import BackendUnavailable
from thorium_reactor.opencl_device import OpenCLDevice
from thorium_reactor.transport import RZStructuredMesh, TransportFieldSpec, rzdg, solve_transport_fields, tiles
from thorium_reactor.transport.tiles import TileKernel, TileShape, tile_kernel_bytes, tile_shape

needs_opencl = pytest.mark.skipif(not usable_opencl(), reason="needs an OpenCL device with float64")
SPECS = [TransportFieldSpec(f"f{index}", "test", 0.4 * index, 1.0) for index in range(5)]
INTEGRALS = ("source_integral", "decay_integral", "cleanup_integral", "outlet_integral", "limiter_inventory_correction")
#: Small tiles, so that a small mesh spans many of them.
SMALL = TileShape(16, 16, 1, 64)


def _mesh(axial_cells: int, radial_cells: int) -> RZStructuredMesh:
    """Cells of uneven size, so that a rate taken from the wrong row or column shows."""
    rng = np.random.default_rng(axial_cells * 100 + radial_cells)
    axial, radial = (np.cumsum(rng.uniform(0.02, 0.05, count)) for count in (axial_cells, radial_cells))
    return RZStructuredMesh(np.concatenate([[0.0], radial]), np.concatenate([[0.0], axial]))


def _solve(backend: str, *, axial: int = 41, radial: int = 37, floor: float = 0.0, velocity: float = 0.8, **options):
    mesh = _mesh(axial, radial)
    rng = np.random.default_rng(5)
    shape = (len(SPECS), axial, radial)
    return solve_transport_fields(
        mesh,
        SPECS,
        duration_s=options.pop("duration_s", 0.2531),
        time_step_s=0.01,
        velocity_z_m_s=velocity,
        diffusion_coefficient_m2_s=2.0e-3,
        cleanup_rate_s=0.05,
        source_density=rng.uniform(0.0, 2.0, shape),
        initial_fields=rng.uniform(0.2, 3.0, shape),
        positivity_floor=floor,
        backend=backend,
        **options,
    )


def _assert_same(result, reference) -> None:
    np.testing.assert_allclose(result.field_values, reference.field_values, rtol=1.0e-12, atol=0.0)
    assert result.summary["step_count"] == reference.summary["step_count"]
    assert result.summary["minimum_field_value"] == pytest.approx(reference.summary["minimum_field_value"], rel=1e-12)
    for field, expected in zip(result.summary["fields"], reference.summary["fields"]):
        for name in INTEGRALS:
            assert field[name] == pytest.approx(expected[name], rel=1.0e-11), (field["name"], name)


@needs_opencl
@pytest.mark.parametrize("velocity", [0.8, -0.8])
@pytest.mark.parametrize("floor", [0.0, 0.5])
@pytest.mark.parametrize("steps", [1, 2])
def test_tiles_give_the_result_of_the_whole_mesh(monkeypatch, steps: int, floor: float, velocity: float) -> None:
    """The mesh spans several tiles each way, and the odd step count leaves a launch part full."""
    monkeypatch.setattr(tiles, "TILE_SHAPES", (SMALL._replace(steps=steps),))
    result = _solve("opencl", floor=floor, velocity=velocity)

    _assert_same(result, _solve("numpy", floor=floor, velocity=velocity))
    assert result.summary["backend"] == "opencl"
    # All but the last, truncated step form one block.
    assert (result.summary["step_count"] - 1) % 2 == 1


@needs_opencl
@pytest.mark.parametrize("shape", tiles.TILE_SHAPES, ids=str)
def test_every_listed_tile_shape_works(monkeypatch, shape: TileShape) -> None:
    device = OpenCLDevice(dtype="float64").device
    if shape.group > device.max_work_group_size or 16 * shape.local_cells() > device.local_mem_size:
        pytest.skip("this device cannot run the shape")
    monkeypatch.setattr(tiles, "TILE_SHAPES", (shape,))
    _assert_same(_solve("opencl", axial=70, radial=61), _solve("numpy", axial=70, radial=61))


@needs_opencl
@pytest.mark.parametrize(("axial", "radial"), [(1, 1), (1, 23), (23, 1), (10, 10), (11, 11), (20, 9)])
def test_meshes_that_end_on_and_off_tile_edges(monkeypatch, axial: int, radial: int) -> None:
    """A small tile advances 10 x 10 cells, so these meshes end at, before and after its edge."""
    monkeypatch.setattr(tiles, "TILE_SHAPES", (SMALL,))
    assert SMALL.interior() == (10, 10)
    _assert_same(_solve("opencl", axial=axial, radial=radial), _solve("numpy", axial=axial, radial=radial))


POISON = """
kernel __attribute__((reqd_work_group_size(64, 1, 1))) void poison(local float *cells, int count, global float *out)
{
    for (int k = get_local_id(0); k < count; k += 64)
        cells[k] = NAN;
    barrier(CLK_LOCAL_MEM_FENCE);
    out[get_global_id(0)] = cells[(get_local_id(0) * 7) % count];
}
"""


@needs_opencl
@pytest.mark.parametrize("floor", [0.0, 0.5])
def test_leftovers_in_local_memory_do_not_reach_the_result(monkeypatch, floor: float) -> None:
    """Local memory starts with whatever the last kernel left there, here NaN before every launch."""
    advance = TileKernel.advance

    def after_poison(self, dt, steps):
        device = self._device
        cl, groups = device.cl, 64 * device.device.max_compute_units
        program = cl.Program(device.context, POISON).build()
        size = int(device.device.local_mem_size) // 2
        size = min(size, 1 << 17)
        out = cl.Buffer(device.context, cl.mem_flags.READ_WRITE, size=4 * 64 * groups)
        program.poison(device.queue, (64 * groups,), (64,), cl.LocalMemory(size), np.int32(size // 4), out).wait()
        return advance(self, dt, steps)

    monkeypatch.setattr(TileKernel, "advance", after_poison)
    monkeypatch.setattr(tiles, "TILE_SHAPES", (SMALL,))
    monkeypatch.setattr(rzdg, "TRANSPORT_STEPS_PER_BLOCK", 1)
    _assert_same(_solve("opencl", floor=floor), _solve("numpy", floor=floor))


@needs_opencl
@pytest.mark.parametrize("shape", [SMALL, TileShape(32, 32, 2, 128)], ids=str)
def test_dispatches_are_split_without_changing_the_result(monkeypatch, shape: TileShape) -> None:
    """A launch that takes two steps updates every cell twice, which counts towards the limit."""
    monkeypatch.setattr(tiles, "TILE_SHAPES", (shape,))
    whole = _solve("opencl")
    launched = []
    enqueue = OpenCLDevice(dtype="float64").cl.enqueue_nd_range_kernel

    def recorded(queue, kernel, size, *args, **kwargs):
        launched.append(size[0] // shape.group)
        return enqueue(queue, kernel, size, *args, **kwargs)

    monkeypatch.setattr("pyopencl.enqueue_nd_range_kernel", recorded)
    monkeypatch.setattr(tiles, "_DISPATCH_CELLS", 7 * shape.width * shape.height * shape.steps)
    split = _solve("opencl")

    assert max(launched) == 7
    field_count, axial_cells, radial_cells = np.shape(split.field_values)
    tiles_per_launch = field_count * math.prod(tiles._tile_grid(shape, axial_cells, radial_cells))
    assert sum(launched) % tiles_per_launch == 0
    assert sum(launched) >= tiles_per_launch * whole.summary["step_count"] / shape.steps
    np.testing.assert_array_equal(split.field_values, whole.field_values)
    assert split.summary["fields"] == whole.summary["fields"]


@needs_opencl
def test_fields_do_not_depend_on_what_shares_their_device(monkeypatch) -> None:
    """Three contexts on one device stand in for three devices."""
    single = _solve("opencl", devices=1)
    monkeypatch.setattr(OpenCLDevice, "matching_device_indices", lambda self: [0, 1, 2])
    create = accelerators.create_array_backend
    opened = []

    def first_card(name, *, dtype, device_index=0, **kwargs):
        backend = create(name, dtype=dtype, device_index=0, **kwargs)
        backend.device_index = device_index
        opened.append(device_index)
        return backend

    monkeypatch.setattr(rzdg, "create_array_backend", first_card)
    shared = _solve("opencl", devices=3)

    np.testing.assert_array_equal(shared.field_values, single.field_values)
    assert shared.summary["fields"] == single.summary["fields"]
    assert sorted(opened) == [0, 1, 2]
    assert [device["fields"] for device in shared.summary["backend_report"]["devices"]] == [2, 2, 1]


@needs_opencl
def test_the_host_waits_once_per_block(monkeypatch) -> None:
    transfers = []
    read = OpenCLDevice.read
    monkeypatch.setattr(OpenCLDevice, "read", lambda self, *args, **kw: transfers.append(1) or read(self, *args, **kw))
    monkeypatch.setattr(rzdg, "TRANSPORT_STEPS_PER_BLOCK", 10)
    steps = _solve("opencl").summary["step_count"]

    # The last, truncated step is a block of its own, and the fields are read once.
    assert len(transfers) == math.ceil((steps - 1) / 10) + 1 + 1


@needs_opencl
def test_memory_estimate_counts_what_the_kernel_holds() -> None:
    device = OpenCLDevice(dtype="float64")
    mesh = _mesh(70, 61)
    fields = np.ones((5, 70, 61))
    stencil = rzdg._build_stencil(rzdg._build_operator_geometry(mesh), 0.8, 1.0e-3)
    kernel = TileKernel(device, stencil, np.ones(5), fields, fields, 0.0)

    assert device.memory_allocated_bytes() == tile_kernel_bytes(device, fields.shape)
    kernel.advance(1.0e-4, 3)
    assert device.max_memory_allocated_bytes() == tile_kernel_bytes(device, fields.shape)


def _limits(**limits) -> SimpleNamespace:
    return SimpleNamespace(
        device=SimpleNamespace(**{"max_work_group_size": 1024, "local_mem_size": 1 << 16, **limits}),
        device_label="Some GPU",
        real=np.dtype(np.float64),
    )


def test_tile_shape_follows_the_limits_of_the_device() -> None:
    first, second, third, fourth, fifth = tiles.TILE_SHAPES
    assert tile_shape(_limits()) == first
    assert tile_shape(_limits(local_mem_size=48 << 10)) == second
    assert tile_shape(_limits(max_work_group_size=256)) == third
    assert tile_shape(_limits(max_work_group_size=128)) == fourth
    assert tile_shape(_limits(local_mem_size=16 * fourth.local_cells())) == fourth
    assert tile_shape(_limits(max_work_group_size=64)) == fifth
    with pytest.raises(BackendUnavailable, match="Some GPU allows 32 work items"):
        tile_shape(_limits(max_work_group_size=32))


def test_auto_gives_a_long_run_on_a_small_mesh_to_opencl_only(monkeypatch) -> None:
    asked = []

    def none_found(*, dtype, candidates):
        asked.append((dtype, tuple(candidates)))
        return None, "no device here"

    monkeypatch.setattr(rzdg, "find_gpu_backend", none_found)
    elements = len(SPECS) * 41 * 37
    steps = _solve("numpy").summary["step_count"]

    monkeypatch.setattr(rzdg, "TRANSPORT_GPU_WORK_THRESHOLD", elements * (steps + 1))
    assert "on numpy" in _solve("auto").summary["backend_report"]["reason"]
    assert asked == []

    monkeypatch.setattr(rzdg, "TRANSPORT_GPU_WORK_THRESHOLD", elements * (steps - 2))
    report = _solve("auto").summary["backend_report"]
    assert report["selected"] == "numpy"
    assert "no device here" in report["reason"]
    assert asked == [("float64", ("opencl",))]


@needs_opencl
def test_auto_runs_a_long_enough_problem_on_opencl(monkeypatch) -> None:
    monkeypatch.setattr(rzdg, "TRANSPORT_GPU_WORK_THRESHOLD", 1)
    result = _solve("auto")
    assert result.summary["backend_report"]["selected"] == "opencl"
    assert "OpenCL GPU" in result.summary["backend_report"]["reason"]
    json.dumps(result.summary, allow_nan=False)


@needs_opencl
def test_a_problem_too_large_for_the_card_is_refused_before_it_starts(monkeypatch) -> None:
    monkeypatch.setattr(OpenCLDevice, "device_total_memory_bytes", lambda self: 1 << 17)
    with pytest.raises(BackendUnavailable, match="Refine less"):
        _solve("opencl")
    monkeypatch.setattr(OpenCLDevice, "device_total_memory_bytes", lambda self: 1 << 62)
    monkeypatch.setattr(rzdg, "TileKernel", lambda *args: pytest.fail("must not be allocated"))
    with pytest.raises(BackendUnavailable, match="in one piece"):
        rzdg._plan_devices("opencl", 1, (15, 400_000, 400_000), 0.0)


@needs_opencl
def test_auto_shares_tiles_only_from_their_own_floor(monkeypatch) -> None:
    monkeypatch.setattr(OpenCLDevice, "matching_device_indices", lambda self: [0, 1])
    monkeypatch.setattr(rzdg, "_float64_backend", lambda name, index=0: OpenCLDevice(dtype="float64"))
    floor = rzdg.TRANSPORT_MULTI_DEVICE_TILE_FLOOR
    assert len(rzdg._plan_devices("opencl", "auto", (2, 1, floor - 1), 0.0).shares) == 1
    assert len(rzdg._plan_devices("opencl", "auto", (2, 1, floor), 0.0).shares) == 2


@needs_opencl
@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize(("source", "lowest_at"), [(0.0, -1), (5.0, 0)], ids=["falling", "rising"])
def test_the_minimum_covers_every_step_of_a_block(monkeypatch, steps: int, source: float, lowest_at: int) -> None:
    """Falling fields are lowest after the last step, rising ones after the first, which later launches must keep."""
    monkeypatch.setattr(tiles, "TILE_SHAPES", (SMALL._replace(steps=steps),))
    stencil = rzdg._build_stencil(rzdg._build_operator_geometry(_mesh(41, 37)), 0.0, 2.0e-3)
    fields = np.random.default_rng(5).uniform(1.0, 1.01, (2, 41, 37))
    problem = (stencil, np.array([0.5, 0.7]), np.full(fields.shape, source), fields, 0.0)
    reference = rzdg._NumpyKernel(*problem)
    lowest = [reference.advance(0.01, 1).minimum for _ in range(8)]
    assert lowest.index(min(lowest)) == range(8)[lowest_at]
    block = TileKernel(OpenCLDevice(dtype="float64"), *problem).advance(0.01, 8)
    assert block.minimum == pytest.approx(min(lowest), rel=1.0e-12)


@pytest.mark.hardware
@pytest.mark.skipif(not usable_opencl(2), reason="needs two matching OpenCL GPUs")
def test_two_cards_give_the_result_of_one() -> None:
    shared = _solve("opencl", devices=2)
    single = _solve("opencl", devices=1)
    np.testing.assert_array_equal(shared.field_values, single.field_values)
    assert shared.summary["fields"] == single.summary["fields"]
    first, second = shared.summary["backend_report"]["devices"]
    assert first["index"] != second["index"]
