"""Contracts of the variance-based sensitivity analysis.

The estimators are checked against functions whose indices are known in closed
form, the trajectories against the sweep's kernel, and the job scheduling with
several NumPy backends standing in for GPUs.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import build_minimal_summary, usable_gpu

import thorium_reactor.sensitivity as sensitivity
from thorium_reactor.accelerators import BackendUnavailable, NumpyBackend, create_array_backend
from thorium_reactor.config import load_case_config
from thorium_reactor.ensemble_kernel import EnsembleShard, nominal_controls
from thorium_reactor.opencl_device import OpenCLDevice
from thorium_reactor.sensitivity import (
    OUTCOMES,
    PARAMETERS,
    analyze_outcomes,
    available_quantiles,
    base_design,
    build_design,
    build_sensitivity_payload,
    resolve_base_samples,
    scale_events,
    sensitivity_summary,
)
from thorium_reactor.sidecar_schemas import SidecarValidationError, validate_transient_sensitivity
from thorium_reactor.transient import _resolve_scenario
from thorium_reactor.transient_sweep import NumericalHealthError, resolve_ensemble_inputs

REPO_ROOT = Path(__file__).resolve().parents[1]


def _case(name: str = "immersed_pool_reference"):
    config = load_case_config(REPO_ROOT / "configs" / "cases" / name / "case.yaml")
    # The scenarios after these run for up to days, which "all" would integrate too.
    config.data["transient"]["scenarios"] = config.data["transient"]["scenarios"][:2]
    return config


def _analyze(name: str = "immersed_pool_reference", **options):
    options = {"base_samples": 128, "replicates": 3, "backend": "numpy", "dtype": "float64", **options}
    return build_sensitivity_payload(_case(name), build_minimal_summary(), **options)


def _use_devices(monkeypatch, count: int) -> list[NumpyBackend]:
    created: list[NumpyBackend] = []

    def select(primary, *, dtype, seed, **_):
        created.extend([primary, *(create_array_backend("numpy", dtype=dtype, seed=seed) for _ in range(count - 1))])
        return list(created)

    monkeypatch.setattr(sensitivity, "select_ensemble_devices", select)
    return created


# -- estimators ---------------------------------------------------------------


def test_indices_match_a_function_with_known_ones() -> None:
    """y = 3a + 2b + c + 2de for independent standard normals: variance 9 + 4 + 1 + 4."""
    count = 8192
    a, b, c, d, e = range(5)
    exact_first = np.zeros(len(PARAMETERS))
    exact_first[[a, b, c]] = np.array([9.0, 4.0, 1.0]) / 18.0
    exact_total = exact_first.copy()
    exact_total[[d, e]] = 4.0 / 18.0

    first, second = base_design(5, 0, count)
    blocks = [first, second]
    for column in range(len(PARAMETERS)):
        mixed = first.copy()
        mixed[column] = second[column]
        blocks.append(mixed)
    x = np.concatenate(blocks, axis=1)
    y = 700.0 + 3 * x[a] + 2 * x[b] + x[c] + 2 * x[d] * x[e]
    result = analyze_outcomes(create_array_backend("numpy", dtype="float64"), [y], base_samples=count)

    assert result["mean"][0] == pytest.approx(700.0, abs=0.01)
    assert result["variance"][0] == pytest.approx(18.0, rel=0.02)
    np.testing.assert_allclose(result["first_order"][0] / result["variance"][0], exact_first, atol=0.02)
    np.testing.assert_allclose(result["total_effect"][0] / result["variance"][0], exact_total, atol=0.02)


def test_quantiles_and_extremes_are_exact_and_use_only_independent_rows() -> None:
    count = 1024
    rng = np.random.default_rng(1)
    independent = rng.normal(size=2 * count)
    # The mixed designs hold absurd values, which must not reach the distribution.
    absurd = np.resize([-1.0e6, 1.0e6], len(PARAMETERS) * count)
    outcome = np.concatenate([independent, absurd])
    result = analyze_outcomes(create_array_backend("numpy", dtype="float64"), [outcome], base_samples=count)

    expected = np.quantile(independent, available_quantiles(count), method="median_unbiased")
    np.testing.assert_allclose(result["quantiles"][0], expected, rtol=1e-12)
    assert (result["minimum"][0], result["maximum"][0]) == (independent.min(), independent.max())
    assert result["mean"][0] == pytest.approx(independent.mean(), abs=1e-12)


def _replicate(**changes) -> sensitivity.ReplicateResult:
    rows, columns = len(OUTCOMES), len(PARAMETERS)
    values = {
        "mean": np.full(rows, 10.0),
        "variance": np.full(rows, 4.0),
        "minimum": np.full(rows, 5.0),
        "maximum": np.full(rows, 15.0),
        "quantiles": np.tile([7.0, 10.0, 13.0], (rows, 1)),
        "first_order": np.zeros((rows, columns)),
        "total_effect": np.zeros((rows, columns)),
        "minimum_precursor_inventory": 0.0,
    }
    return sensitivity.ReplicateResult(**{**values, **changes})


def test_replicates_combine_into_the_statistics_worked_out_by_hand() -> None:
    shares = [np.zeros((len(OUTCOMES), len(PARAMETERS))) for _ in range(2)]
    shares[0][:, 3], shares[1][:, 3] = 1.0, 3.0
    results = [
        _replicate(mean=np.full(len(OUTCOMES), 9.0), first_order=shares[0], total_effect=shares[0]),
        _replicate(
            mean=np.full(len(OUTCOMES), 11.0),
            first_order=shares[1],
            total_effect=shares[1],
            maximum=np.full(len(OUTCOMES), 16.0),
        ),
    ]
    outcome = sensitivity.summarize_replicates(results, base_samples=128, dtype="float64")["peak_power_fraction"]

    # Student's t for one degree of freedom, and a standard error of |11 - 9| / 2.
    assert outcome["mean"] == {"estimate": 10.0, "ci95": pytest.approx(12.706205, abs=1e-5)}
    assert outcome["standard_deviation"] == 2.0
    assert (outcome["minimum"], outcome["maximum"]) == (5.0, 16.0)
    assert outcome["first_order"][PARAMETERS[3]] == {"estimate": 0.5, "ci95": pytest.approx(12.706205 / 4, abs=1e-5)}
    assert outcome["interaction_share"] == 0.5
    assert outcome["ranking"][0] == PARAMETERS[3]


def test_a_replicate_that_saw_no_variation_does_not_blow_up_the_indices() -> None:
    """Rare excursions leave some replicates with A and B constant but not every mixed row."""
    rare = np.zeros((len(OUTCOMES), len(PARAMETERS)))
    rare[:, 0] = 1.0e-15
    results = [
        _replicate(variance=np.full(len(OUTCOMES), variance), first_order=rare, total_effect=rare)
        for variance in (1.0e-12, 4.9e-32, 0.0, 2.6e-14)
    ]
    outcome = sensitivity.summarize_replicates(results, base_samples=128, dtype="float64")["peak_corrosion_index"]

    assert outcome["status"] == "resolved"
    assert 0.0 <= outcome["total_effect"][PARAMETERS[0]]["estimate"] < 0.01


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu"])
def test_float32_rounding_of_the_mean_does_not_inflate_the_variance(backend: str) -> None:
    """The spread here is 3e-7 around 1, three units in the last place."""
    if backend == "torch-cpu":
        pytest.importorskip("torch")
    count = 4096
    first, second = base_design(3, 0, count)
    blocks = [first[0], second[0], *(second[0] if column == 0 else first[0] for column in range(len(PARAMETERS)))]
    outcome = 1.0449 + 6.0e-7 * np.concatenate(blocks)
    device = create_array_backend(backend, dtype="float32")
    result = analyze_outcomes(device, [device.asarray(outcome)], base_samples=count)

    assert result["variance"][0] == pytest.approx(3.6e-13, rel=0.05)
    assert result["total_effect"][0, 0] / result["variance"][0] == pytest.approx(1.0, abs=0.05)


def test_only_quantiles_with_enough_samples_beyond_them_are_reported() -> None:
    assert available_quantiles(sensitivity.MIN_BASE_SAMPLES) == (0.05, 0.50, 0.95)
    assert available_quantiles(512)[-1] == 0.99
    assert available_quantiles(1 << 19)[0] == 1.0e-5
    for base_samples in (64, 256, 4096):
        levels = available_quantiles(base_samples)
        assert all(2 * base_samples * min(level, 1 - level) >= 10 for level in levels)


# -- designs ------------------------------------------------------------------


def test_base_designs_are_finite_standard_normal_and_independent() -> None:
    designs = [base_design(7, replicate, 4096) for replicate in range(2)]
    for design in designs:
        assert np.all(np.isfinite(design))
        np.testing.assert_allclose(design.mean(axis=-1), 0.0, atol=0.01)
        np.testing.assert_allclose(design.std(axis=-1), 1.0, atol=0.01)
    correlation = np.corrcoef(designs[0].reshape(2 * len(PARAMETERS), -1))
    assert np.abs(correlation - np.eye(len(correlation))).max() < 0.05
    assert not np.array_equal(designs[0], designs[1])
    np.testing.assert_array_equal(designs[0], base_design(7, 0, 4096))


def test_each_mixed_block_differs_from_the_first_in_one_column() -> None:
    count = 64
    sigmas = resolve_ensemble_inputs(_case(), build_minimal_summary()).uncertainty_model
    design = build_design(
        create_array_backend("numpy", dtype="float64"), sigmas, seed=1, replicate=0, base_samples=count
    )
    blocks = np.stack([design[name].reshape(len(PARAMETERS) + 2, count) for name in PARAMETERS], axis=1)

    for index in range(len(PARAMETERS)):
        expected = blocks[0].copy()
        expected[index] = blocks[1, index]
        np.testing.assert_array_equal(blocks[index + 2], expected)
    assert not np.any(np.all(blocks[0] == blocks[1], axis=1))


# -- trajectories -------------------------------------------------------------


def test_reduced_trajectories_agree_with_the_sweep_kernel() -> None:
    """Same kernel, two ways of looking: the extreme peak is the peak of the per-step extremes."""
    inputs = resolve_ensemble_inputs(_case(), build_minimal_summary())
    model = inputs.model(_resolve_scenario(inputs.transient_config, None))
    backend = create_array_backend("numpy", dtype="float64")
    design = build_design(backend, inputs.uncertainty_model, seed=1, replicate=0, base_samples=64)
    samples = design["flow_scale"].size
    per_step, reducing = (EnsembleShard(backend, model, design, samples=samples, total_samples=samples) for _ in "ab")
    blocks = list(per_step.run(model.plan()))
    ranked = np.concatenate([block.ranked for block in blocks])
    screened = np.concatenate([block.screened for block in blocks])
    reduced = dict(
        zip(
            [outcome.name for outcome in OUTCOMES],
            reducing.reduce_trajectories(model.plan(), [(outcome.field, outcome.reduction) for outcome in OUTCOMES]),
        )
    )

    # Order of RECORDED_FIELDS: power, fuel, reactivity, corrosion, delayed_source.
    assert reduced["peak_power_fraction"].max() == ranked[:, 0, -1].max()
    assert reduced["peak_fuel_temperature_c"].max() == ranked[:, 1, -1].max()
    assert reduced["peak_corrosion_index"].max() == ranked[:, 3, -1].max()
    assert reduced["minimum_core_delayed_neutron_source_fraction"].min() == ranked[:, 4, 0].min()
    assert reduced["peak_graphite_temperature_c"].max() == screened[:, 0, 1].max()
    assert reduced["final_power_fraction"].max() == ranked[-1, 0, -1]
    assert reduced["final_total_reactivity_pcm"].min() == ranked[-1, 2, 0]


def test_temperatures_are_reported_in_absolute_degrees() -> None:
    outcomes = _analyze()["cases"][0]["outcomes"]

    assert 650.0 < outcomes["peak_fuel_temperature_c"]["mean"]["estimate"] < 800.0
    for name in ("peak_fuel_temperature_c", "peak_graphite_temperature_c"):
        levels = [value["estimate"] for value in outcomes[name]["quantiles"].values()]
        assert 600.0 < outcomes[name]["minimum"] <= levels[0] < levels[-1] <= outcomes[name]["maximum"]
    assert outcomes["peak_fuel_temperature_c"]["minimum"] >= 690.0


# -- severity -----------------------------------------------------------------


def test_severity_scales_departures_from_nominal_and_respects_physical_limits() -> None:
    nominal = nominal_controls({"gas_stripping_efficiency": 0.8})
    events = [
        {"time_s": 5.0, "reactivity_step_pcm": 40.0, "flow_fraction": 0.4, "note": "trip"},
        {"time_s": 9.0, "sink_temp_offset_c": 10.0, "gas_stripping_efficiency": 0.95, "cleanup_multiplier": 1.5},
    ]

    assert scale_events(events, 1.0, nominal) == events
    doubled = scale_events(events, 2.0, nominal)
    assert doubled[0] == {"time_s": 5.0, "reactivity_step_pcm": 80.0, "flow_fraction": 0.0, "note": "trip"}
    assert doubled[1] == {
        "time_s": 9.0,
        "sink_temp_offset_c": 20.0,
        "gas_stripping_efficiency": 1.0,
        "cleanup_multiplier": 2.0,
    }
    assert scale_events(events, 0.5, nominal)[0]["flow_fraction"] == pytest.approx(0.7)


@pytest.mark.parametrize("severity", [1.0, 0.5])
def test_a_scenario_with_ramps_is_recorded_as_declared(severity: float) -> None:
    """The events that ramps resolve into are arrays, which no result file can hold."""
    events = [{"time_s": 2.0, "ramp_s": 6.0, "flow_fraction": 0.4}, {"time_s": 15.0, "reactivity_step_pcm": 20.0}]
    config = _case()
    config.data["transient"]["scenarios"] = [
        {"name": "moving", "duration_s": 30.0, "time_step_s": 1.0, "events": events}
    ]
    payload = build_sensitivity_payload(
        config, build_minimal_summary(), severities=(severity,), base_samples=128, replicates=2, backend="numpy"
    )
    recorded = json.loads(json.dumps(payload, allow_nan=False))["cases"][0]
    assert recorded["definition"]["events"] == events
    assert recorded["severity"] == severity


def test_every_scenario_and_severity_becomes_a_case() -> None:
    payload = _analyze(scenario="all", severities=(0.5, 1.0), replicates=2)

    assert [(case["scenario"], case["severity"]) for case in payload["cases"]] == [
        ("load_follow_step", 0.5),
        ("load_follow_step", 1.0),
        ("partial_heat_sink_loss", 0.5),
        ("partial_heat_sink_loss", 1.0),
    ]
    assert payload["design"]["trajectories"] == 4 * 2 * 13 * 128
    alone = _analyze(scenario="partial_heat_sink_loss", replicates=2)
    assert alone["cases"][0]["outcomes"] == payload["cases"][3]["outcomes"]


# -- scheduling ---------------------------------------------------------------


def test_repeated_severities_and_scenarios_without_events_run_once() -> None:
    payload = _analyze(severities=(1.0, 1.0, 2.0), replicates=2)
    assert [case["severity"] for case in payload["cases"]] == [1.0, 2.0]

    config = _case()
    for scenario in config.data["transient"]["scenarios"]:
        scenario["events"] = []
    quiet = build_sensitivity_payload(
        config, build_minimal_summary(), severities=(0.5, 2.0), base_samples=128, replicates=2, backend="numpy"
    )
    assert [case["severity"] for case in quiet["cases"]] == [1.0]


@pytest.mark.parametrize("devices", [2, 3])
def test_results_do_not_depend_on_the_number_of_devices(monkeypatch, devices: int) -> None:
    options = {"scenario": "all", "replicates": 4}
    alone = _analyze(**options)
    used = _use_devices(monkeypatch, devices)
    shared = _analyze(**options)

    assert shared["cases"] == alone["cases"]
    assert shared["runtime_performance"]["device_count"] == devices == len(shared["backend_report"]["devices"])
    assert all(backend.host_transfers > 0 for backend in used)


def test_scenarios_share_a_replicate_s_design(monkeypatch) -> None:
    drawn = []
    monkeypatch.setattr(
        sensitivity,
        "base_design",
        lambda seed, replicate, n: drawn.append(replicate) or base_design(seed, replicate, n),
    )
    _analyze(scenario="all", severities=(0.5, 1.0, 1.5), replicates=3)

    assert drawn == [0, 1, 2]


def test_a_worker_keeps_its_replicate_and_then_helps() -> None:
    board = sensitivity._JobBoard(models=3, replicates=2)
    first = [board.next_job(0), board.next_job(1)]
    assert first == [(0, 0), (1, 0)]
    assert [board.next_job(0), board.next_job(0)] == [(0, 1), (0, 2)]
    # Replicate 0 is done, so worker 0 helps with what worker 1 has left.
    assert [board.next_job(0), board.next_job(1), board.next_job(0)] == [(1, 1), (1, 2), None]


def test_an_interrupt_stops_every_device_after_its_current_job(monkeypatch) -> None:
    """Freeing the cards must not wait for the rest of the campaign."""
    _use_devices(monkeypatch, 2)
    run = sensitivity._ArrayWorker.run
    finished = []

    def counted(self, model, replicate, **options):
        result = run(self, model, replicate, **options)
        finished.append(replicate)
        return result

    def interrupted(futures, timeout):
        raise KeyboardInterrupt

    monkeypatch.setattr(sensitivity._ArrayWorker, "run", counted)
    monkeypatch.setattr("thorium_reactor.ensemble_kernel.wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _analyze(replicates=40)
    assert len(finished) <= 6


def test_a_failing_device_fails_the_analysis_without_hanging(monkeypatch) -> None:
    _use_devices(monkeypatch, 2)
    run = sensitivity._ArrayWorker.run
    main_thread = threading.main_thread()

    def failing(self, model, replicate, **options):
        if threading.current_thread() is not main_thread and replicate == 1:
            raise RuntimeError("device lost")
        return run(self, model, replicate, **options)

    monkeypatch.setattr(sensitivity._ArrayWorker, "run", failing)
    with pytest.raises(RuntimeError, match="device lost"):
        _analyze(replicates=6)
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("sensitivity")]


def test_every_device_loads_its_kernels_from_the_calling_thread_first(monkeypatch) -> None:
    """Two threads reaching a new SYCL kernel together crash; see EnsembleShard.load_kernels."""
    _use_devices(monkeypatch, 2)
    order = []
    load, run = sensitivity._ArrayWorker.load_kernels, sensitivity._ArrayWorker.run
    monkeypatch.setattr(
        sensitivity._ArrayWorker,
        "load_kernels",
        lambda self, *a: (order.append(("load", threading.get_ident())), load(self, *a)),
    )
    monkeypatch.setattr(
        sensitivity._ArrayWorker,
        "run",
        lambda self, *a, **k: (order.append(("run", threading.get_ident())), run(self, *a, **k))[1],
    )
    _analyze(replicates=4)

    mine = threading.get_ident()
    # Loading goes through run(), so each load is followed by a run on this thread.
    assert order[:4] == [("load", mine), ("run", mine)] * 2
    assert all(name == "run" and thread != mine for name, thread in order[4:])


# -- sizes and refusals -------------------------------------------------------


def test_max_is_the_largest_design_that_fits() -> None:
    class Card(NumpyBackend):
        def device_total_memory_bytes(self) -> int:
            return 32 * 2**30

    inputs = resolve_ensemble_inputs(_case("flagship_grid_msr"), build_minimal_summary())
    model = inputs.model(_resolve_scenario(inputs.transient_config, None))
    card = Card(dtype_name="float32", seed=1)
    count = resolve_base_samples("max", backend=card, dtype="float32", model=model)
    needed = [
        sensitivity._bytes_needed(card, base_samples=samples, dtype="float32", model=model) / (32 * 2**30)
        for samples in (count, 2 * count)
    ]
    assert count & (count - 1) == 0
    assert needed[0] <= sensitivity.MEMORY_HEADROOM < needed[1]
    with pytest.raises(BackendUnavailable, match="Reduce --base-samples"):
        resolve_base_samples(2 * count, backend=card, dtype="float32", model=model)


def test_max_respects_the_largest_buffer_of_a_driver() -> None:
    """Some drivers allocate far less in one piece than the card holds."""
    inputs = resolve_ensemble_inputs(_case("flagship_grid_msr"), build_minimal_summary())
    model = inputs.model(_resolve_scenario(inputs.transient_config, None))
    counts = []
    for largest in (32 << 30, 1 << 30):
        card = OpenCLDevice.__new__(OpenCLDevice)
        card.real, card.device_label = np.dtype("float32"), "a card"
        card.device = SimpleNamespace(global_mem_size=32 << 30, max_mem_alloc_size=largest)
        counts.append(resolve_base_samples("max", backend=card, dtype="float32", model=model))
        assert sensitivity.ReplicateEngine.largest_buffer_bytes(card, base_samples=counts[-1]) <= largest
    assert counts[0] > counts[1]


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"base_samples": 100}, ValueError, "power of two"),
        ({"base_samples": 64}, ValueError, "power of two"),
        ({"base_samples": "max"}, BackendUnavailable, "is not one"),
        ({"replicates": 1}, ValueError, "two replicates"),
        ({"severities": (0.0,)}, ValueError, "positive"),
        ({"severities": ()}, ValueError, "positive"),
        ({"devices": 2}, BackendUnavailable, "runs on the CPU only"),
        ({"seed": -1}, ValueError, "negative"),
        ({"backend": "python"}, BackendUnavailable, "cannot run a sensitivity analysis"),
    ],
)
def test_bad_requests_are_refused(options: dict, error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        _analyze(**options)


# -- records ------------------------------------------------------------------


def test_payload_is_strict_json_and_passes_its_schema() -> None:
    payload = _analyze(scenario="all")
    text = json.dumps(payload, allow_nan=False)

    validate_transient_sensitivity(json.loads(text))
    assert json.dumps(sensitivity_summary(payload, history_path="x"), allow_nan=False)
    outcome = payload["cases"][0]["outcomes"]["peak_fuel_temperature_c"]
    assert outcome["ranking"][0] == max(PARAMETERS, key=lambda name: outcome["total_effect"][name]["estimate"])
    assert all(entry["ci95"] >= 0.0 and math.isfinite(entry["ci95"]) for entry in outcome["first_order"].values())


def test_outcomes_without_spread_are_called_constant(monkeypatch) -> None:
    config = _case()
    config.data["transient"]["ensemble"] = {
        "uncertainties": dict.fromkeys(resolve_ensemble_inputs(config, build_minimal_summary()).uncertainty_model, 0.0)
    }
    payload = build_sensitivity_payload(
        config, build_minimal_summary(), base_samples=128, replicates=2, backend="numpy", dtype="float32"
    )

    assert {outcome["status"] for outcome in payload["cases"][0]["outcomes"].values()} == {"constant"}
    assert json.dumps(payload, allow_nan=False)
    assert (
        sensitivity_summary(payload, history_path="x")["cases"][0]["outcomes"]["peak_power_fraction"]["drivers"] == []
    )


@pytest.mark.parametrize(
    ("row", "value", "failure"),
    [
        (0, 11.0, "power_within_bounds"),
        (1, 2600.0, "temperature_within_bounds"),
        (1, np.nan, "finite_outcomes"),
        (None, -1.0, "precursor_inventory_non_negative"),
    ],
)
def test_unhealthy_trajectories_fail_the_analysis_by_name(monkeypatch, row, value, failure: str) -> None:
    reduce_trajectories = EnsembleShard.reduce_trajectories

    def corrupted(self, plan, reductions, **options):
        values = reduce_trajectories(self, plan, reductions, **options)
        if row is not None:
            values[row][5] = value
        return values

    monkeypatch.setattr(EnsembleShard, "reduce_trajectories", corrupted)
    if row is None:
        monkeypatch.setattr(EnsembleShard, "minimum_precursor_inventory", lambda self: value)
    with pytest.raises(NumericalHealthError, match=f"Sensitivity analysis .*{failure}"):
        _analyze()


def test_schema_rejects_an_analysis_that_misstates_itself() -> None:
    payload = _analyze(replicates=2)
    for change in (
        {"backend": "torch-xpu"},
        {"numerical_checks": {"status": "failed"}},
        {"design": {**payload["design"], "trajectories": 1}},
        {"cases": []},
        {"parameters": []},
        {"cases": [{"outcomes": {}}, *payload["cases"][1:]]},
        {"cases": [{"outcomes": {"x": {"status": "resolved", "first_order": {}, "total_effect": {}}}}]},
    ):
        with pytest.raises(SidecarValidationError):
            validate_transient_sensitivity({**payload, **change})


def test_command_writes_a_reportable_bundle(tmp_path: Path, capsys) -> None:
    from thorium_reactor.cli import main

    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    shutil.copytree(REPO_ROOT / "benchmarks", tmp_path / "benchmarks")
    where = ["--repo-root", str(tmp_path)]
    selected = ["immersed_pool_reference", "--run-id", "s"]
    options = ["--scenario", "partial_heat_sink_loss", "--severity", "1,1.5", "--base-samples", "256"]
    options += ["--replicates", "2", "--seed", "7", "--dtype", "float64", "--backend", "numpy"]

    assert main([*where, "sensitivity", *selected, *options]) == 0
    assert "13,312 trajectories" in capsys.readouterr().out
    assert main([*where, "report", *selected]) == 0
    assert main([*where, "verify-bundle", *selected]) == 0
    bundle = tmp_path / "results" / "immersed_pool_reference" / "s"
    report = (bundle / "report.md").read_text(encoding="utf-8")
    assert "### partial_heat_sink_loss, severity 1.5" in report
    payload = json.loads((bundle / "transient_sensitivity.json").read_text(encoding="utf-8"))
    assert (payload["seed"], payload["dtype"], payload["backend"]) == (7, "float64", "numpy")
    assert payload["provenance"]["execution"]["backend"] == "numpy"
    assert "transient_sensitivity.json" in (bundle / "result_claims.json").read_text(encoding="utf-8")
    stages = json.loads((bundle / "stage_manifest.json").read_text(encoding="utf-8"))["stages"]
    assert ("sensitivity", "host-cpu") in [(stage["stage"], stage["device"]) for stage in stages]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--base-samples", "100"],
        ["--severity", "1,-2"],
        ["--severity", "nan"],
        ["--seed", "-1"],
        ["--replicates", "1"],
        ["--backend", "numpy", "--devices", "2"],
        ["--backend", "python"],
    ],
)
def test_command_refuses_bad_arguments_before_making_a_bundle(tmp_path: Path, arguments: list[str]) -> None:
    from thorium_reactor.cli import main

    with pytest.raises(SystemExit) as refused:
        main(["--repo-root", str(tmp_path), "sensitivity", "immersed_pool_reference", *arguments])
    assert refused.value.code == 2
    assert not list(tmp_path.iterdir())


# -- hardware -----------------------------------------------------------------


@pytest.mark.hardware
@pytest.mark.skipif(usable_gpu() is None, reason="no GPU with float64")
def test_gpu_matches_numpy() -> None:
    gpu, cpu = (
        _analyze("tmsr_lf1_core", backend=backend, base_samples=1024)["cases"][0]["outcomes"]
        for backend in (usable_gpu(), "numpy")
    )
    for name, outcome in cpu.items():
        assert gpu[name]["ranking"][:2] == outcome["ranking"][:2]
        for parameter, index in outcome["total_effect"].items():
            assert gpu[name]["total_effect"][parameter]["estimate"] == pytest.approx(index["estimate"], abs=2e-6)
        for level, value in outcome["quantiles"].items():
            assert gpu[name]["quantiles"][level]["estimate"] == pytest.approx(value["estimate"], abs=2e-6)


@pytest.mark.hardware
@pytest.mark.skipif(usable_gpu(2) is None, reason="needs two matching GPUs with float64")
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_two_gpus_give_the_result_of_one(dtype: str) -> None:
    two, one = (
        _analyze("tmsr_lf1_core", backend=usable_gpu(2), dtype=dtype, base_samples=16_384, devices=devices)
        for devices in (2, 1)
    )
    assert two["runtime_performance"]["device_count"] == 2
    assert two["cases"] == one["cases"]
