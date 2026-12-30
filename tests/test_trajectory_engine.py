"""The per-trajectory OpenCL kernels against the array kernel and against NumPy.

They run on whatever OpenCL device is present: a GPU, or a CPU driver when
THORIUM_OPENCL_DEVICE_TYPE=cpu, which is how CI runs them. Two contexts on one
device stand in for two cards.
"""

from __future__ import annotations

import os
import threading
import warnings
from functools import cache
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import build_minimal_summary, usable_opencl

import thorium_reactor.opencl_device as opencl_device
import thorium_reactor.sensitivity as sensitivity
import thorium_reactor.trajectory_engine as engine
from thorium_reactor.accelerators import BackendUnavailable, create_array_backend
from thorium_reactor.config import load_case_config
from thorium_reactor.ensemble_kernel import CampaignCancelled, integrate_ensemble, nominal_controls
from thorium_reactor.opencl_device import DispatchThrottle, OpenCLDevice
from thorium_reactor.sensitivity import base_design, build_sensitivity_payload, scale_events
from thorium_reactor.time_grid import SHAPE_KEYS, expand_events
from thorium_reactor.trajectory_engine import RowCounter, integrate_sweep, interval_table, select_ranks
from thorium_reactor.transient import _resolve_scenario
from thorium_reactor.transient_sweep import _iter_vector_perturbations, resolve_ensemble_inputs

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES = ("immersed_pool_reference", "tmsr_lf1_core", "flagship_grid_msr")
requires_opencl = pytest.mark.skipif(not usable_opencl(), reason="no OpenCL device with float64")


@cache
def _inputs(name: str):
    config = load_case_config(REPO_ROOT / "configs" / "cases" / name / "case.yaml")
    return resolve_ensemble_inputs(config, build_minimal_summary())


def _model(name: str = "immersed_pool_reference", **changes):
    inputs = _inputs(name)
    return inputs, inputs.model({**_resolve_scenario(inputs.transient_config, None), **changes})


def _sweep(devices, name: str = "immersed_pool_reference", *, samples: int = 1500, **changes):
    inputs, model = _model(name, **changes)
    drawn = _iter_vector_perturbations(samples, 5, inputs.uncertainty_model)
    if isinstance(devices[0], OpenCLDevice):
        return integrate_sweep(devices, model, drawn, samples=samples)
    return integrate_ensemble(devices, model, drawn, samples=samples)


def _same(left, right) -> None:
    np.testing.assert_array_equal(left.bands, right.bands)
    np.testing.assert_array_equal(left.recorded_extrema, right.recorded_extrema)
    np.testing.assert_array_equal(left.screened_extrema, right.screened_extrema)
    assert left.minimum_precursor_inventory == right.minimum_precursor_inventory


# -- without a device ----------------------------------------------------------


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("longest", [1, 7, 64])
def test_interval_table_reproduces_the_plan(name: str, longest: int) -> None:
    _, model = _model(name)
    rows, counts = interval_table(model.plan(), longest=longest)
    unrolled = []
    for row, steps in zip(rows, counts):
        for step in range(steps):
            closing = row[-1] if step == steps - 1 else row[1]
            unrolled.append((row[0], tuple(row[1:-1]), closing))

    assert counts.max() <= longest
    assert unrolled == [(step.dt, tuple(step.controls), step.closing_reactivity_pcm) for step in model.plan()]


def _random_scenario(rng) -> dict:
    step = float(rng.choice([1.0, 0.25, 0.1, 0.3, 1 / 3]))
    duration = float(rng.choice([step * rng.integers(1, 200), rng.uniform(0.2, 50.0)]))
    keys = ["reactivity_step_pcm", "flow_fraction", "secondary_sink_temp_offset_c", "note"]
    events = []
    for _ in range(rng.integers(0, 7)):
        grid = step * rng.integers(0, 60)
        time = float(
            rng.choice([grid, np.nextafter(grid, 99.0), rng.uniform(0, duration), 0.0, duration, duration + 1])
        )
        events.append(
            {"time_s": time, **{str(key): float(rng.choice([0.0, 0.5, 20.0])) for key in rng.choice(keys, 2)}}
        )
        if rng.random() < 0.3 and "note" not in events[-1]:
            events[-1][str(rng.choice(SHAPE_KEYS))] = float(step * rng.uniform(0.1, 30.0))
    events = expand_events(sorted(events, key=lambda event: event["time_s"]), duration, step)
    if rng.random() < 0.3:
        events = scale_events(events, 0.7, nominal_controls({"gas_stripping_efficiency": 0.5}))
    return {"duration_s": duration, "time_step_s": step, "events": events}


def test_intervals_from_events_equal_those_from_the_step_list() -> None:
    """The short way must agree with the plan for any mix of events on, near and off the grid."""
    rng = np.random.default_rng(11)
    models = [_model(name)[1] for name in CASES] + [_model(**_random_scenario(rng))[1] for _ in range(400)]
    for model in models:
        for longest in (3, 64):
            rows, counts = engine.scenario_intervals(model, longest=longest)
            expected_rows, expected_counts = interval_table(model.plan(), longest=longest)
            assert counts.tolist() == expected_counts.tolist(), model.scenario
            assert rows.tolist() == expected_rows.tolist(), model.scenario


def test_intervals_end_with_every_recorded_step_and_keep_the_plan() -> None:
    rng = np.random.default_rng(12)
    for _ in range(100):
        model = _model(**_random_scenario(rng))[1]
        whole_rows, whole_counts = engine.scenario_intervals(model)
        steps = int(whole_counts.sum())
        stops = np.flatnonzero(rng.random(steps) < 0.2)
        rows, counts = engine.scenario_intervals(model, stops=stops)

        assert set(stops.tolist()) <= set((np.cumsum(counts) - 1).tolist())
        # The closing reactivity belongs to the last step of an interval alone.
        for column in range(rows.shape[1] - 1):
            np.testing.assert_array_equal(
                np.repeat(rows[:, column], counts), np.repeat(whole_rows[:, column], whole_counts)
            )
        closing, whole_closing = np.repeat(rows[:, 1], counts), np.repeat(whole_rows[:, 1], whole_counts)
        closing[np.cumsum(counts) - 1] = rows[:, -1]
        whole_closing[np.cumsum(whole_counts) - 1] = whole_rows[:, -1]
        np.testing.assert_array_equal(closing, whole_closing)


@pytest.mark.parametrize(
    ("mask", "seen", "used"),
    [
        # The driver hid the other card and numbered this one from zero.
        ("1", ["card1"], ["card1"]),
        ("0,1", ["card0", "card1"], ["card0", "card1"]),
        ("1.0,0.0", ["card0", "card1"], ["card0", "card1"]),
        ("3", [], []),
        # The driver ignored the mask.
        ("1", ["card0", "card1"], ["card1"]),
        ("0,2", ["card0", "card1", "card2"], ["card0", "card2"]),
        ("5", ["card0", "card1"], []),
        ("", ["card0", "card1"], ["card0", "card1"]),
    ],
)
@pytest.mark.parametrize(("vendor", "variable"), [("intel", "ZE_AFFINITY_MASK"), ("nvidia", "CUDA_VISIBLE_DEVICES")])
def test_a_masked_card_is_not_used(monkeypatch, vendor, variable, mask, seen, used) -> None:
    monkeypatch.setenv(variable, mask)
    assert opencl_device._visible(vendor, seen) == used
    assert opencl_device._visible("some other vendor", seen) == seen


def test_a_mask_that_cannot_be_applied_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1234")
    assert opencl_device._visible("nvidia", ["card1"]) == ["card1"]
    with pytest.raises(BackendUnavailable, match="not a list of device numbers"):
        opencl_device._visible("nvidia", ["card0", "card1"])


def _driver(vendor: str, names: list[str], *, honours_the_mask: bool, variable: str):
    """A stand-in for a vendor's platform, with its cards listed in falling bus order."""

    def get_devices(device_type):
        cards = [
            SimpleNamespace(
                name=f"{name} ",
                bus=bus,
                double_fp_config=1,
                global_mem_size=32 << 30,
                pci_bus_info_khr=SimpleNamespace(pci_domain=0, pci_bus=bus, pci_device=0, pci_function=0),
            )
            for bus, name in enumerate(names)
        ]
        mask = os.environ.get(variable, "")
        if honours_the_mask and mask:
            cards = [cards[int(number)] for number in mask.split(",")]
        return cards[::-1]

    return SimpleNamespace(vendor=vendor, get_devices=get_devices)


@pytest.mark.parametrize("honours_the_mask", [True, False])
@pytest.mark.parametrize(
    ("vendor", "variable"),
    [("Intel(R) Corporation", "ZE_AFFINITY_MASK"), ("NVIDIA Corporation", "CUDA_VISIBLE_DEVICES")],
)
def test_the_card_list_follows_the_mask_whether_the_driver_does_or_not(
    monkeypatch, vendor: str, variable: str, honours_the_mask: bool
) -> None:
    """A job must not land on a card that someone else has reserved."""
    platform = _driver(vendor, ["B70", "B70"], honours_the_mask=honours_the_mask, variable=variable)
    module = SimpleNamespace(Error=OSError, device_type=SimpleNamespace(CPU=2, GPU=4), get_platforms=lambda: [platform])
    monkeypatch.setattr(opencl_device.importlib, "import_module", lambda name: module)
    monkeypatch.delenv(opencl_device.DEVICE_TYPE_VARIABLE, raising=False)
    for mask, buses in (("", [0, 1]), ("0", [0]), ("1", [1]), ("0,1", [0, 1])):
        monkeypatch.setenv(variable, mask)
        assert [card.bus for card in opencl_device.list_opencl_gpus()] == buses, mask


def test_only_cards_of_one_model_work_together(monkeypatch) -> None:
    cards = [SimpleNamespace(name=name) for name in ("B70", "iGPU", "B70 ")]
    monkeypatch.setattr(opencl_device, "list_opencl_gpus", lambda: cards)
    primary = SimpleNamespace(device_label="B70")
    assert OpenCLDevice.matching_device_indices(primary) == [0, 2]


def _throttle(seconds_per_unit: float):
    device = SimpleNamespace(queue=SimpleNamespace(flush=lambda: None))
    throttle = DispatchThrottle(device, seconds=0.1)

    def launch(units: float) -> None:
        profile = SimpleNamespace(start=0, end=int(units * seconds_per_unit * 1e9))
        throttle.launch(lambda: SimpleNamespace(wait=lambda: None, profile=profile), units=units)

    return throttle, launch


def test_dispatches_grow_slowly_towards_the_time_budget() -> None:
    """Drivers reset a card whose job runs for seconds, so a job may not suddenly become long."""
    throttle, launch = _throttle(seconds_per_unit=1e-6)
    sizes = []
    for _ in range(20):
        sizes.append(throttle.budget(smallest=100.0))
        launch(sizes[-1])

    assert sizes[0] == 100.0
    assert all(later <= 2.0 * earlier for earlier, later in pairwise(sizes))
    assert sizes[-1] == pytest.approx(0.1 / 1e-6, rel=0.01)


def test_dispatches_shrink_on_a_card_that_turns_out_slow() -> None:
    throttle, launch = _throttle(seconds_per_unit=1e-2)
    launch(throttle.budget(smallest=100.0))
    assert throttle.budget(smallest=100.0) == pytest.approx(0.1 / 1e-2)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("largest_buffer", [4 << 30, 31 << 30])
def test_the_planned_buffers_can_be_allocated(monkeypatch, dtype: str, largest_buffer: int) -> None:
    """The records are padded to whole strips, which no memory check may forget."""
    device = SimpleNamespace(
        real=np.dtype(dtype),
        device=SimpleNamespace(max_mem_alloc_size=largest_buffer),
        device_total_memory_bytes=lambda: 32 << 30,
        device_label="a card",
    )
    _, model = _model("flagship_grid_msr", duration_s=300.0, events=[])
    rng = np.random.default_rng(3)
    planned = 0
    for samples in [420_000, 842_000, 950_000, 1_900_000, *rng.integers(1_000, 20_000_000, 400).tolist()]:
        try:
            steps = engine.sweep_block_steps(device, model, samples=samples)
        except BackendUnavailable:
            continue
        planned += 1
        columns = max(-(-size // engine.LANES) * engine.LANES for size in engine._shard_sizes(samples))
        assert steps * engine._RECORDED * columns * device.real.itemsize <= largest_buffer, samples
        used = engine.sweep_bytes(device, model, samples=samples, block_steps=steps)
        assert used <= engine.MEMORY_HEADROOM * (32 << 30), samples
    assert planned > 200


def test_the_real_failure_is_reported_when_one_card_stops_the_others() -> None:
    crew = engine.DeviceCrew([["good"], ["bad"]])

    def task(shard: str) -> str:
        if shard == "bad":
            raise OSError("card lost")
        assert crew.cancelled.wait(10.0)
        raise CampaignCancelled

    with pytest.raises(OSError, match="card lost"), crew:
        crew.map(task)


def test_an_interrupt_stops_the_cards() -> None:
    crew = engine.DeviceCrew([["only"]])
    with pytest.raises(KeyboardInterrupt), crew:
        assert crew.map(str.upper) == ["ONLY"]
        raise KeyboardInterrupt
    assert crew.cancelled.is_set()


def test_a_missing_driver_is_reported_as_an_unavailable_backend(monkeypatch) -> None:
    def missing(name):
        raise ModuleNotFoundError(f"No module named {name!r}")

    monkeypatch.setattr(opencl_device.importlib, "import_module", missing)
    with pytest.raises(BackendUnavailable, match="pyopencl is not installed"):
        OpenCLDevice()


# -- order statistics ----------------------------------------------------------


def _awkward_rows(columns: int, dtype: str) -> np.ndarray:
    rng = np.random.default_rng(4)
    rows = np.stack(
        [
            rng.normal(700.0, 10.0, columns),
            rng.normal(0.0, 1e-3, columns),
            np.full(columns, 1.0449),
            rng.integers(-3, 3, columns).astype(float),
            10.0 ** rng.uniform(-30, 30, columns) * rng.choice([-1.0, 1.0], columns),
            np.where(rng.random(columns) < 0.99, 0.0, rng.normal(size=columns)),
            np.where(rng.random(columns) < 0.5, -0.0, 0.0),
            np.where(rng.random(columns) < 0.02, np.nan, rng.normal(size=columns)),
            np.where(rng.random(columns) < 0.02, np.inf, rng.normal(size=columns)),
        ]
    )
    return rows.astype(dtype)


@requires_opencl
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("shares", [(5000,), (1,), (3000, 1500), (1024, 1, 4097)])
def test_selected_ranks_are_exact(dtype: str, interleaved: bool, shares: tuple[int, ...]) -> None:
    total = sum(shares)
    values = _awkward_rows(total, dtype)
    wanted = (0, total // 20, total // 20 + 1, total // 2, total // 2, (19 * total) // 20, total - 2, total - 1)
    ranks = [min(max(rank, 0), total - 1) for rank in wanted]
    counters = []
    for start, columns in zip(np.cumsum((0, *shares)), shares):
        device = OpenCLDevice(dtype=dtype)
        part = values[:, start : start + columns]
        if interleaved:
            strips = -(-columns // engine.LANES)
            padded = np.zeros((len(part), strips * engine.LANES), dtype=dtype)
            padded[:, :columns] = part
            part = padded.reshape(len(part), strips, engine.LANES).swapaxes(0, 1)
        program = device.kernels("statistics.cl", engine.statistics_defines(device))
        counters.append(
            RowCounter(device, program, device.constant(part.copy()), columns=columns, interleaved=interleaved)
        )
    selected, limits = select_ranks(
        counters, ranks, rows=len(values), run=lambda task: [task(counter) for counter in counters]
    )
    ordered = np.sort(values, axis=1).astype(np.float64)

    np.testing.assert_array_equal(selected, ordered[:, ranks])
    np.testing.assert_array_equal(limits, ordered[:, [0, -1]])


# -- the sweep -----------------------------------------------------------------


@requires_opencl
@pytest.mark.parametrize("name", CASES)
def test_sweep_matches_the_array_kernel(name: str) -> None:
    samples = 300 if name == "flagship_grid_msr" else 1500
    kernel = _sweep([OpenCLDevice(dtype="float64")], name, samples=samples)
    reference = _sweep([create_array_backend("numpy", dtype="float64")], name, samples=samples)

    np.testing.assert_allclose(kernel.bands, reference.bands, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(kernel.inventory.core_by_group, reference.inventory.core_by_group, rtol=1e-12)
    np.testing.assert_allclose(kernel.inventory.segment_by_group, reference.inventory.segment_by_group, rtol=1e-12)
    assert kernel.inventory.core_fraction_sum == pytest.approx(reference.inventory.core_fraction_sum, rel=1e-12)
    assert kernel.minimum_precursor_inventory == pytest.approx(reference.minimum_precursor_inventory, rel=1e-10)
    for field, extremes in ((0, "recorded"), (1, "recorded"), (3, "recorded"), (0, "screened"), (1, "screened")):
        found, expected = (getattr(trace, f"{extremes}_extrema")[:, field] for trace in (kernel, reference))
        assert found[0, 0] == pytest.approx(expected[:, 0].min(), abs=1e-10)
        assert found[0, 1] == pytest.approx(expected[:, 1].max(), abs=1e-10)
    for field in (2, 3):
        assert kernel.screened_extrema[0, field, 0] == pytest.approx(
            reference.screened_extrema[:, field, 0].min(), abs=1e-12
        )


class BuildRefused(Exception):
    """Stands in for pyopencl's error, which is not a built-in one."""


def test_interval_changes_name_the_controls_that_changed() -> None:
    #          dt, reactivity, flow, seven more controls and the closing reactivity
    rows = np.zeros((4, 10))
    rows[:, 0], rows[:, 2] = 1.0, 1.0
    rows[1:, 2] = 0.5  # the flow drops
    rows[2:, 1] = rows[2:, 9] = 30.0  # then the reactivity steps up
    rows[3, 0] = 0.25  # then a shorter step, at whose end the reactivity is back
    rows[3, 9] = 0.0

    changes = engine.interval_changes(rows)

    assert changes.dtype == np.int32
    assert changes[0] & 0x1FF == 0x1FF, "nothing is known before the first interval"
    assert changes[1:].tolist() == [1 << 2, 1 << 1, 1 << 0 | 1 << 9]


@pytest.mark.parametrize(
    ("dtype", "vendor", "refusal", "expected"),
    [
        ("float64", "Intel(R) Corporation", None, [True]),
        ("float64", "Intel(R) Corporation", BuildRefused("unknown option"), [True, False]),
        # What pyopencl's cache makes of the refusal by Intel's driver for processors.
        ("float64", "Intel(R) Corporation", KeyError("PYOPENCL_CACHE_FAILURE_FATAL"), [True, False]),
        ("float64", "NVIDIA Corporation", None, [False]),
        ("float32", "Intel(R) Corporation", None, [False]),
    ],
)
def test_only_float64_on_intel_asks_for_more_registers(dtype, vendor, refusal, expected) -> None:
    """A driver that does not know the option must still get the kernel compiled."""
    attempts = []

    class Program:
        def __init__(self, context, source) -> None:
            pass

        def build(self, options):
            attempts.append(any("256-GRF" in option for option in options))
            if attempts[-1] and refusal:
                raise refusal
            return self

    device = OpenCLDevice.__new__(OpenCLDevice)
    device.cl = SimpleNamespace(Program=Program, Error=BuildRefused)
    device.device = SimpleNamespace(platform=SimpleNamespace(vendor=vendor))
    device.context, device._programs, device._kernels = None, {}, {}
    device.real, device.has_float64 = np.dtype(dtype), True

    _, model = _model()
    engine._trajectory_kernels(device, model)
    engine._trajectory_kernels(device, model)

    assert attempts == expected


@requires_opencl
def test_kernels_are_looked_up_once() -> None:
    """Each lookup takes a millisecond, and pyopencl warns the user of the second one."""
    device = OpenCLDevice(dtype="float32")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _sweep([device], samples=64)
        _sweep([device], samples=64)
    assert not [warning for warning in caught if "RepeatedKernelRetrieval" in warning.category.__name__]


@requires_opencl
def test_sweep_resolves_events_inside_and_at_the_end_of_the_run() -> None:
    changes = {
        "duration_s": 20.0,
        "time_step_s": 1.0,
        "events": [
            {"time_s": 0.0, "flow_fraction": 0.9},
            {"time_s": 3.3, "reactivity_step_pcm": 60.0, "heat_sink_fraction": 0.5},
            {"time_s": 20.0, "reactivity_step_pcm": -40.0},
        ],
    }
    kernel = _sweep([OpenCLDevice(dtype="float64")], **changes)
    reference = _sweep([create_array_backend("numpy", dtype="float64")], **changes)

    np.testing.assert_allclose(kernel.bands, reference.bands, rtol=1e-11, atol=1e-10)


CONTROL_VALUES = {
    "reactivity_step_pcm": (-60.0, 90.0),
    "flow_fraction": (0.4, 1.2),
    "heat_sink_fraction": (0.3, 1.1),
    "cleanup_multiplier": (0.2, 3.0),
    "secondary_sink_temp_offset_c": (-30.0, 25.0),
    "redox_setpoint_shift_ev": (-0.05, 0.04),
    "impurity_ingress_multiplier": (0.0, 6.0),
    "gas_stripping_efficiency": (0.1, 1.0),
}


@requires_opencl
@pytest.mark.parametrize("step", [1.0, 600.0])
@pytest.mark.parametrize("control", CONTROL_VALUES)
def test_a_control_that_changes_inside_a_dispatch_is_followed(control: str, step: float) -> None:
    """The kernel recomputes only what a changed control affects, and everything at the start of a dispatch."""
    low, high = CONTROL_VALUES[control]
    other = "heat_sink_fraction" if control == "flow_fraction" else "flow_fraction"
    events = [
        {"time_s": 0.0, "gas_stripping_efficiency": 0.8},
        {"time_s": 10.0 * step, other: 0.9},
        {"time_s": 15.5 * step, control: low},
        {"time_s": 25.0 * step, "ramp_s": 12.0 * step, control: high},
    ]
    changes = {"duration_s": 60 * step, "time_step_s": step, "events": expand_events(events, 60 * step, step)}
    kernel = _sweep([OpenCLDevice(dtype="float64")], "flagship_grid_msr", samples=64, **changes)
    reference = _sweep([create_array_backend("numpy", dtype="float64")], "flagship_grid_msr", samples=64, **changes)
    np.testing.assert_allclose(kernel.bands, reference.bands, rtol=1e-10, atol=1e-10)


@requires_opencl
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_sweep_does_not_depend_on_how_the_work_is_cut(monkeypatch, dtype: str) -> None:
    whole = _sweep([OpenCLDevice(dtype=dtype)])
    _same(_sweep([OpenCLDevice(dtype=dtype) for _ in range(3)]), whole)
    monkeypatch.setattr(engine, "MAX_BLOCK_STEPS", 5)
    _same(_sweep([OpenCLDevice(dtype=dtype)]), whole)
    monkeypatch.setattr(engine, "MAX_SHARD_SAMPLES", 400)
    _same(_sweep([OpenCLDevice(dtype=dtype) for _ in range(2)]), whole)


@requires_opencl
def test_a_cancelled_card_starts_no_further_dispatch(monkeypatch) -> None:
    device = OpenCLDevice(dtype="float32")
    inputs, model = _model()
    drawn = np.stack([values for _, values in _iter_vector_perturbations(64, 5, inputs.uncertainty_model)])
    plan = engine._RecordingPlan(device, model, None, block=8)
    shard = engine._SweepShard(device, model, drawn, plan=plan, block_steps=8)
    launches = []
    monkeypatch.setattr(shard._throttle, "launch", lambda enqueue, units: launches.append(units))
    cancelled = threading.Event()
    shard.record(0, 1, cancelled)
    assert len(launches) == 1
    cancelled.set()
    with pytest.raises(CampaignCancelled):
        shard.record(0, 1, cancelled)
    assert len(launches) == 1


@requires_opencl
def test_a_sweep_too_large_for_the_card_is_refused(monkeypatch) -> None:
    device = OpenCLDevice(dtype="float32")
    monkeypatch.setattr(device, "device_total_memory_bytes", lambda: 1 << 20)
    with pytest.raises(BackendUnavailable, match="Reduce --samples"):
        engine.sweep_block_steps(device, _model()[1], samples=100_000)


@requires_opencl
@pytest.mark.parametrize("samples", [1_025, 9_000])
def test_a_sweep_uses_about_the_memory_it_planned_and_gives_it_back(samples: int) -> None:
    device = OpenCLDevice(dtype="float32")
    _, model = _model()
    steps = engine.sweep_block_steps(device, model, samples=samples)
    # No more than the run has.
    assert steps == len(model.plan()) < engine.MAX_BLOCK_STEPS
    planned = engine.sweep_bytes(device, model, samples=samples, block_steps=steps)
    _sweep([device], samples=samples)
    assert device.memory_allocated_bytes() == 0
    assert 0.5 * planned < device.max_memory_allocated_bytes() <= planned


@requires_opencl
def test_a_small_sweep_on_two_cards_stays_within_its_plan() -> None:
    """With few samples nearly every rank has a bracket of its own, which is the most counting can need."""
    pair = [OpenCLDevice(dtype="float32") for _ in range(2)]
    changes = {"duration_s": 300.0}
    _, model = _model(**changes)
    steps = engine.sweep_block_steps(pair[0], model, samples=100)
    planned = engine.sweep_bytes(pair[0], model, samples=100, block_steps=steps)
    _sweep(pair, samples=200, **changes)
    assert max(device.max_memory_allocated_bytes() for device in pair) <= planned


# -- sensitivity ---------------------------------------------------------------


@requires_opencl
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_the_design_made_on_the_device_is_scipys(dtype: str) -> None:
    count, inputs = 2048, _inputs("flagship_grid_msr")
    worker = sensitivity._KernelWorker(OpenCLDevice(dtype=dtype), inputs.uncertainty_model, seed=9, base_samples=count)
    directions, shifts = engine.sobol_directions(22, sensitivity._scramble(9, 3), bits=11)
    worker._engine.set_design(directions, shifts)
    device = worker.backend
    design = device.read(worker._engine._design, (2, engine.PARAMETERS, count))

    normals = base_design(9, 3, count)
    for index, (_, sigma, mean, lower, upper) in enumerate(sensitivity.PERTURBATION_SPECS):
        expected = np.clip(mean + normals[:, index] * inputs.uncertainty_model[sigma], lower, upper)
        np.testing.assert_allclose(design[:, index], expected, rtol=2e-7 if dtype == "float32" else 1e-13, atol=1e-9)


def _analyze(name: str = "immersed_pool_reference", **options):
    config = load_case_config(REPO_ROOT / "configs" / "cases" / name / "case.yaml")
    # "all" would also integrate the scenarios of hours and days, which takes NumPy minutes.
    transient = config.data["transient"]
    transient["scenarios"] = [
        item for item in transient["scenarios"] if item["duration_s"] <= 200 * item["time_step_s"]
    ]
    options = {"base_samples": 512, "replicates": 3, "dtype": "float64", "backend": "opencl", **options}
    return build_sensitivity_payload(config, build_minimal_summary(), **options)


def _numbers(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _numbers(item, f"{path}/{key}")
    elif isinstance(value, float):
        yield path, value


@requires_opencl
@pytest.mark.parametrize("name", ["immersed_pool_reference", "tmsr_lf1_core"])
def test_sensitivity_matches_the_array_kernel(name: str) -> None:
    kernel, reference = (_analyze(name, backend=backend, scenario="all") for backend in ("opencl", "numpy"))

    for left, right in zip(kernel["cases"], reference["cases"], strict=True):
        expected = dict(_numbers(right["outcomes"]))
        found = dict(_numbers(left["outcomes"]))
        assert found.keys() == expected.keys()
        for path, value in found.items():
            assert value == pytest.approx(expected[path], abs=2e-6, rel=1e-6), path


@requires_opencl
@pytest.mark.parametrize("steps_per_dispatch", [5, 1000])
def test_every_change_of_a_control_reaches_the_outcomes(monkeypatch, steps_per_dispatch: int) -> None:
    """The kernel only updates what the host says has changed, also after a dispatch that starts mid-run."""
    changes = (
        {"cleanup_multiplier": 2.4},
        {"flow_fraction": 0.5},
        {"heat_sink_fraction": 0.4},
        {"sink_temp_offset_c": 30.0},
        {"gas_stripping_efficiency": 0.05},
        {"impurity_ingress_multiplier": 3.5},
        {"redox_setpoint_shift_ev": 0.05},
        {"reactivity_step_pcm": 60.0},
    )
    events = [{"time_s": 20.0 * (number + 1), **change} for number, change in enumerate(changes)]
    # The final reactivity also shows what happens at the very end of the run.
    events.append({"time_s": 400.0, "reactivity_step_pcm": -40.0})
    config = load_case_config(REPO_ROOT / "configs" / "cases" / "flagship_grid_msr" / "case.yaml")
    config.data["transient"]["scenarios"] = [
        {"name": "one by one", "duration_s": 400.0, "time_step_s": 10.0, "events": events}
    ]

    def analyze(backend: str) -> dict[str, float]:
        options = {"base_samples": 128, "replicates": 2, "dtype": "float64", "backend": backend}
        return dict(
            _numbers(build_sensitivity_payload(config, build_minimal_summary(), **options)["cases"][0]["outcomes"])
        )

    expected = analyze("numpy")
    monkeypatch.setattr(
        DispatchThrottle, "budget", lambda self, *, smallest: smallest / engine.MAX_INTERVAL_STEPS * steps_per_dispatch
    )
    found = analyze("opencl")
    assert found.keys() == expected.keys()
    for path, value in found.items():
        assert value == pytest.approx(expected[path], abs=2e-6, rel=1e-6), path


@requires_opencl
def test_sensitivity_does_not_depend_on_how_the_work_is_cut(monkeypatch) -> None:
    whole = _analyze(dtype="float32")["cases"]
    monkeypatch.setattr(engine, "TILE", 700)
    monkeypatch.setattr(engine, "MAX_INTERVAL_STEPS", 3)
    monkeypatch.setattr(opencl_device, "DISPATCH_SECONDS", 1e-6)
    assert _analyze(dtype="float32")["cases"] == whole
    monkeypatch.setattr(
        sensitivity,
        "select_ensemble_devices",
        lambda primary, *, dtype, **_: [primary, OpenCLDevice(dtype=dtype), OpenCLDevice(dtype=dtype)],
    )
    shared = _analyze(dtype="float32")
    assert shared["cases"] == whole
    assert shared["runtime_performance"]["device_count"] == 3


@requires_opencl
def test_a_cancelled_replicate_stops() -> None:
    inputs, model = _model()
    worker = sensitivity._KernelWorker(OpenCLDevice(), inputs.uncertainty_model, seed=1, base_samples=128)
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(CampaignCancelled):
        worker.run(model, 0, cancelled=cancelled)


@requires_opencl
def test_planned_memory_covers_what_a_replicate_allocates() -> None:
    payload = _analyze(base_samples=4096, dtype="float32")
    budget = payload["backend_report"]["memory_budget"]["estimated_state_bytes"]
    assert payload["runtime_performance"]["backend_peak_memory_allocated_bytes"] <= budget


@pytest.mark.hardware
@pytest.mark.skipif(not usable_opencl(2), reason="needs two matching OpenCL GPUs")
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_two_cards_give_the_result_of_one(dtype: str) -> None:
    pair = [OpenCLDevice(index=index, dtype=dtype) for index in OpenCLDevice().matching_device_indices()[:2]]
    _same(_sweep(pair, "tmsr_lf1_core", samples=600_001), _sweep(pair[:1], "tmsr_lf1_core", samples=600_001))
    two, one = (
        _analyze("tmsr_lf1_core", base_samples=65_536, replicates=4, dtype=dtype, devices=devices) for devices in (2, 1)
    )
    assert two["runtime_performance"]["device_count"] == 2
    assert two["cases"] == one["cases"]
