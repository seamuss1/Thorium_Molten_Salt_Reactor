"""Contracts of the accelerated ensemble: sampling, percentiles, sharding, transfers.

Nothing here needs a GPU. Several "devices" are several CPU backends, which
exercises the same sharding, merging and failure paths. The tests that need real
GPUs are marked ``hardware`` and skip without them.
"""

from __future__ import annotations

import json
import math
import random
import threading
from pathlib import Path

import numpy as np
import pytest
from conftest import build_minimal_summary, usable_gpu

import thorium_reactor.accelerators as accelerators
import thorium_reactor.ensemble_kernel as kernel
import thorium_reactor.transient_sweep as sweep_module
from thorium_reactor.accelerators import NumpyBackend, create_array_backend
from thorium_reactor.config import load_case_config
from thorium_reactor.ensemble_kernel import (
    QUANTILES,
    STEPS_PER_TRANSFER,
    EnsembleShard,
    RankWindow,
    ShardMergeError,
    merge_order_statistics,
    split_samples,
)
from thorium_reactor.ensemble_sampling import iter_normal_blocks
from thorium_reactor.transient_sweep import (
    NumericalHealthError,
    _build_perturbations,
    _iter_vector_perturbations,
    _resolve_uncertainty_model,
    build_transient_sweep_payload,
    transient_sweep_summary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TIMING_METRICS = {"runtime_elapsed_s", "sample_steps_per_s"}


def _sweep(
    *,
    samples: int = 257,
    backend: str = "numpy",
    dtype: str = "float64",
    duration_s: float | None = None,
    seed: int = 13,
    chemistry: dict | None = None,
    cleanup_turnover_days: float | None = None,
):
    config = load_case_config(REPO_ROOT / "configs" / "cases" / "immersed_pool_reference" / "case.yaml")
    if duration_s is not None:
        for scenario in config.data["transient"]["scenarios"]:
            scenario["duration_s"] = duration_s
    config.data.setdefault("chemistry", {}).update(chemistry or {})
    summary = build_minimal_summary()
    if cleanup_turnover_days is not None:
        summary["fuel_cycle"]["cleanup_turnover_days"] = cleanup_turnover_days
    return build_transient_sweep_payload(
        config,
        summary,
        scenario_name="partial_heat_sink_loss",
        samples=samples,
        seed=seed,
        backend=backend,
        dtype=dtype,
    )


def _use_devices(monkeypatch, count: int) -> None:
    def select(primary, *, dtype, seed, **_):
        return [primary, *(create_array_backend(primary.name, dtype=dtype, seed=seed) for _ in range(count - 1))]

    monkeypatch.setattr(sweep_module, "select_ensemble_devices", select)


def _results(payload: dict) -> dict:
    return {
        "history": payload["history"],
        "metrics": {key: value for key, value in payload["metrics"].items() if key not in TIMING_METRICS},
        "baseline": payload["baseline"],
        "checks": payload["numerical_checks"],
    }


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 42, -7, 2**70 + 1])
@pytest.mark.parametrize("block_size", [1, 33, 1000])
def test_normal_blocks_reproduce_the_reference_stream(seed: int, block_size: int) -> None:
    """Odd blocks split a Box-Muller pair, so the cached half has to carry over."""
    reference = random.Random(seed)
    expected = np.array([[reference.gauss(0.0, 1.0) for _ in range(block_size)] for _ in range(5)])

    blocks = np.array(list(iter_normal_blocks(seed, block_size=block_size, blocks=5)))

    # Not bitwise: NumPy's log, sin and cos may differ from libm in the last bit.
    np.testing.assert_allclose(blocks, expected, rtol=1.0e-13, atol=1.0e-15)


def test_vector_and_reference_paths_sample_the_same_ensemble() -> None:
    model = _resolve_uncertainty_model({})
    expected = _build_perturbations(1001, 7, model)
    sampled = dict(_iter_vector_perturbations(1001, 7, model))

    assert list(sampled) == list(expected)
    for name, values in expected.items():
        np.testing.assert_allclose(sampled[name], values, rtol=1.0e-13, atol=1.0e-15, err_msg=name)


# --------------------------------------------------------------------------
# exact percentiles across shards
# --------------------------------------------------------------------------


def _merge(values: np.ndarray, shards: int, quantile: float) -> float:
    shares = split_samples(values.size, shards)
    pieces = [np.sort(piece) for piece in np.split(values, np.cumsum(shares)[:-1])]
    windows = [RankWindow.around(quantile, shard_samples=piece.size, total_samples=values.size) for piece in pieces]
    slices = [piece[window.start : window.stop] for piece, window in zip(pieces, windows)]
    return float(merge_order_statistics(slices, windows, shares, quantile))


@pytest.mark.parametrize("quantile", QUANTILES)
@pytest.mark.parametrize("shards", [1, 2, 3, 8])
def test_merged_percentiles_are_exact(quantile: float, shards: int) -> None:
    generator = np.random.default_rng(5)
    for values in (
        generator.normal(size=50_001),
        generator.lognormal(sigma=3.0, size=20_000),
        generator.integers(0, 4, size=9_999).astype(float),
        np.full(1_000, 2.5),
        generator.normal(size=37),
    ):
        assert _merge(values, shards, quantile) == pytest.approx(np.quantile(values, quantile), rel=1.0e-14, abs=1e-15)


def test_windows_stay_a_small_part_of_a_large_ensemble() -> None:
    windows = [RankWindow.around(q, shard_samples=2_000_000, total_samples=4_000_000) for q in QUANTILES]

    assert sum(window.stop - window.start for window in windows) < 2_000_000 * 0.02


@pytest.mark.parametrize("quantile", QUANTILES)
def test_merge_refuses_rather_than_approximates(quantile: float) -> None:
    """Shards that do not look alike put the answer outside the windows."""
    low, high = np.sort(np.random.default_rng(1).normal(size=(2, 100_000)), axis=1)
    high += 100.0
    windows = [RankWindow.around(quantile, shard_samples=100_000, total_samples=200_000)] * 2

    with pytest.raises(ShardMergeError):
        merge_order_statistics(
            [shard[windows[0].start : windows[0].stop] for shard in (low, high)], windows, [100_000] * 2, quantile
        )


# --------------------------------------------------------------------------
# sharded runs
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("backend", "seed"), [("numpy", 13), ("numpy", 14), ("numpy", 15), ("torch-cpu", 13)])
@pytest.mark.parametrize("devices", [2, 3])
def test_results_do_not_depend_on_the_number_of_devices(monkeypatch, backend: str, seed: int, devices: int) -> None:
    """Several seeds, so that the ensemble extremes do not always sit in the first shard."""
    if backend == "torch-cpu":
        pytest.importorskip("torch")
    alone = _sweep(backend=backend, seed=seed)
    _use_devices(monkeypatch, devices)
    shared = _sweep(backend=backend, seed=seed)

    assert _results(shared) == _results(alone)
    assert [device["samples"] for device in shared["backend_report"]["devices"]] == split_samples(257, devices)
    assert shared["runtime_performance"]["device_count"] == devices
    assert transient_sweep_summary(shared, history_path="x")["device"] == f"{devices} x cpu"
    assert transient_sweep_summary(alone, history_path="x")["device"] == "cpu"


def test_devices_that_disagree_fail_the_sweep(monkeypatch) -> None:
    """Chance does not put a percentile outside ten sigma: a device is computing wrong numbers."""
    _use_devices(monkeypatch, 2)
    order_statistics = NumpyBackend.order_statistics
    faulty: list[NumpyBackend] = []

    def corrupted(self, fields, ranks):
        if not faulty:
            faulty.append(self)
        values = order_statistics(self, fields, ranks)
        return values + 100.0 if self is faulty[0] else values

    monkeypatch.setattr(NumpyBackend, "order_statistics", corrupted)

    with pytest.raises(ShardMergeError, match="at least one of them computed wrong values"):
        _sweep(samples=20_000, duration_s=3.0)


def test_a_failing_device_fails_the_sweep(monkeypatch) -> None:
    """The other shards must neither hang nor hide the error."""
    _use_devices(monkeypatch, 3)
    run = EnsembleShard.run
    started: list[EnsembleShard] = []

    def fail_second(self, plan, recorded=None):
        started.append(self)
        if len(started) == 2:
            raise RuntimeError("device lost")
        yield from run(self, plan)

    monkeypatch.setattr(EnsembleShard, "run", fail_second)

    with pytest.raises(RuntimeError, match="device lost"):
        _sweep()


def test_shard_threads_only_use_kernels_that_are_already_loaded(monkeypatch) -> None:
    """Two threads reaching a new GPU kernel together crash older SYCL runtimes.

    No CPU backend can show that crash, so this checks the rule that prevents
    it: an operation is first used, on every device, before the threads start.
    """
    _use_devices(monkeypatch, 2)
    main_thread = threading.get_ident()
    loaded: set[tuple[int, str]] = set()
    raced: set[str] = set()

    def watch(name):
        original = getattr(NumpyBackend, name)

        def watched(self, *arguments, **keywords):
            if threading.get_ident() == main_thread:
                loaded.add((id(self), name))
            elif (id(self), name) not in loaded:
                raced.add(name)
            return original(self, *arguments, **keywords)

        monkeypatch.setattr(NumpyBackend, name, watched)

    operations = (
        "add_product",
        "add_scaled",
        "lerp",
        "clip",
        "maximum",
        "sum",
        "order_statistics",
        "extrema",
        "to_host",
    )
    for name in operations:
        watch(name)
    _sweep()

    assert raced == set()
    assert {name for _, name in loaded} >= set(operations)


@pytest.mark.parametrize("devices", [1, 2])
@pytest.mark.parametrize("parameter", ["flow_scale", "redox_bias_ev", "event_reactivity_scale"])
def test_one_non_finite_sample_fails_the_health_checks(monkeypatch, devices: int, parameter: str) -> None:
    """A single bad trajectory is far below what any percentile band can show."""
    _use_devices(monkeypatch, devices)
    original = sweep_module._iter_vector_perturbations

    def poisoned(*arguments):
        for name, values in original(*arguments):
            if name == parameter:
                values = values.copy()
                values[-1] = math.nan
            yield name, values

    monkeypatch.setattr(sweep_module, "_iter_vector_perturbations", poisoned)

    with pytest.raises(NumericalHealthError):
        _sweep()


# --------------------------------------------------------------------------
# what makes it fast
# --------------------------------------------------------------------------


def test_host_reads_grow_with_blocks_not_steps() -> None:
    """A read per step stalls the device per step, which no profile of the
    kernels shows. This is the property that makes a long sweep worth offloading.
    """
    short = _sweep(duration_s=10.0)
    long = _sweep(duration_s=320.0)
    blocks = [math.ceil(run["metrics"]["history_points"] / STEPS_PER_TRANSFER) for run in (short, long)]

    fixed = short["runtime_performance"]["host_transfers"] - blocks[0]
    assert fixed <= 3
    assert long["runtime_performance"]["host_transfers"] == fixed + blocks[1]
    # Not in terms of the block size, which could itself be shrunk to one step.
    assert long["metrics"]["history_points"] > 300
    assert long["runtime_performance"]["host_transfers"] < 15


def test_interval_coefficients_are_built_once_per_control_interval(monkeypatch) -> None:
    """Differences of 0.1 * i are not all the same double; they must not count as new steps."""
    builds = []
    build = EnsembleShard._build_coefficients

    def counted(self, controls, dt):
        builds.append((controls, dt))
        return build(self, controls, dt)

    monkeypatch.setattr(EnsembleShard, "_build_coefficients", counted)
    config = load_case_config(REPO_ROOT / "configs" / "cases" / "immersed_pool_reference" / "case.yaml")
    for scenario in config.data["transient"]["scenarios"]:
        scenario["time_step_s"] = 0.1
    payload = build_transient_sweep_payload(
        config, build_minimal_summary(), scenario_name="partial_heat_sink_loss", samples=32, backend="numpy"
    )

    assert payload["metrics"]["history_points"] > 500
    assert len(builds) <= 2 * (payload["metrics"]["event_count"] + 1)


def test_float32_accumulates_slow_burnup() -> None:
    """Burnup per step is about 1e-9 of the inventory: added to 1.0 in float32 it is lost."""
    single = _sweep(dtype="float32")["numerical_checks"]["trajectory"]["fissile_inventory_min"]
    double = _sweep(dtype="float64")["numerical_checks"]["trajectory"]["fissile_inventory_min"]

    assert single == pytest.approx(double, abs=1.0e-6)


def test_float32_impurity_balance_does_not_drift() -> None:
    """Fast cleanup against heavy ingress nearly cancels at every step."""
    single, double = (
        _sweep(
            dtype=dtype,
            samples=64,
            duration_s=1500.0,
            chemistry={"oxidant_ingress_fraction_per_day": 0.1},
            cleanup_turnover_days=0.25,
        )
        for dtype in ("float32", "float64")
    )

    assert double["metrics"]["peak_corrosion_index_max"] > 1.5
    drift = max(
        abs(row[key] - other[key])
        for row, other in zip(single["history"], double["history"], strict=True)
        for key in ("corrosion_index_p05", "corrosion_index_p50", "corrosion_index_p95")
    )
    assert drift < 1.0e-4


def test_a_worker_that_cannot_start_does_not_hang_the_sweep(monkeypatch) -> None:
    _use_devices(monkeypatch, 2)
    start = threading.Thread.start
    workers = []

    def limited(self):
        if self.name.startswith("ensemble-shard"):
            workers.append(self)
            if len(workers) == 2:
                raise RuntimeError("can't start new thread")
        start(self)

    monkeypatch.setattr(threading.Thread, "start", limited)

    # Long enough for the first shard to fill its queue and wait for a reader.
    with pytest.raises(RuntimeError, match="can't start new thread"):
        _sweep(samples=32, duration_s=700.0)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_both_torch_sort_paths_return_exact_order_statistics(monkeypatch, dtype: str) -> None:
    """Large ensembles sort field by field; no other CPU test is large enough to get there."""
    pytest.importorskip("torch")
    fields = np.random.default_rng(3).normal(size=(5, 4001)).astype(dtype)
    ranks = (0, 7, 7, 2000, 3999, 4000)
    expected = np.sort(fields, axis=1)[:, ranks]
    backend = create_array_backend("torch-cpu", dtype=dtype)
    for threshold in (4001, 4002):
        monkeypatch.setattr(accelerators, "SEPARATE_SORT_MIN_ELEMENTS", threshold)
        (values,) = backend.to_host([backend.order_statistics([backend.asarray(row) for row in fields], ranks)])
        np.testing.assert_array_equal(values, expected)


def test_delayed_source_uses_the_configured_decay_constants() -> None:
    """The floor that keeps the loop solve regular must not enter the source."""
    backend = create_array_backend("numpy", dtype="float64")
    groups = [{"decay_constant_s": 1.0e-13, "relative_yield_fraction": 1.0}]

    assert kernel._source_column(backend, groups).tolist() == [[1.0e-13]]
    assert kernel._decay_column(backend, groups).tolist() == [[1.0e-12]]


@pytest.mark.parametrize("backend", ["numpy", "python"])
def test_every_backend_records_its_devices_the_same_way(backend: str) -> None:
    payload = json.loads(json.dumps(_sweep(samples=32, backend=backend, duration_s=3.0)))

    assert payload["backend_report"]["devices"] == [{"index": 0, "name": "cpu", "samples": 32}]


# --------------------------------------------------------------------------
# real devices
# --------------------------------------------------------------------------


def _largest_history_difference(left: dict, right: dict) -> float:
    return max(
        abs(row[key] - other[key]) for row, other in zip(left["history"], right["history"], strict=True) for key in row
    )


@pytest.mark.hardware
@pytest.mark.skipif(usable_gpu() is None, reason="no GPU with float64")
@pytest.mark.parametrize("samples", [4096, 300_000])
def test_gpu_history_matches_numpy(samples: int) -> None:
    """At both sizes, because large ensembles are sorted by a different path."""
    gpu, cpu = (_sweep(backend=backend, samples=samples) for backend in (usable_gpu(), "numpy"))

    # One unit in the last recorded digit: equal values can round apart.
    assert _largest_history_difference(gpu, cpu) <= 1.5e-6


@pytest.mark.hardware
@pytest.mark.skipif(usable_gpu(2) is None, reason="needs two matching GPUs with float64")
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_two_gpus_give_the_result_of_one(dtype: str) -> None:
    config = load_case_config(REPO_ROOT / "configs" / "cases" / "tmsr_lf1_core" / "case.yaml")
    two, one = (
        build_transient_sweep_payload(
            config, build_minimal_summary(), samples=600_001, backend=usable_gpu(2), dtype=dtype, devices=devices
        )
        for devices in (2, 1)
    )

    assert two["runtime_performance"]["device_count"] == 2
    assert two["history"] == one["history"]
