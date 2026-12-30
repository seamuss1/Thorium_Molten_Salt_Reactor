"""Regressions for the accelerated transient-sweep path.

Every test here pins a defect found by auditing a real end-to-end GPU run of
``flagship_grid_msr`` on an Intel Arc Pro B70. The XPU-specific ones skip when
no device is present; everything else runs anywhere.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import build_minimal_summary, usable_gpu

from thorium_reactor import accelerators
from thorium_reactor.accelerators import (
    BackendUnavailable,
    create_array_backend,
    estimate_state_bytes,
    resolve_runtime_backend,
)
from thorium_reactor.config import load_case_config
from thorium_reactor.paths import create_result_bundle
from thorium_reactor.precursors import (
    LOOP_SEGMENT_PRECURSOR_TRANSPORT_MODEL,
    TWO_REGION_PRECURSOR_TRANSPORT_MODEL,
)
from thorium_reactor.sidecar_schemas import SidecarValidationError, validate_transient_sweep
from thorium_reactor.transient_sweep import (
    NumericalHealthError,
    _build_perturbations,
    _resolve_requested_backend,
    build_transient_sweep_payload,
    run_transient_sweep_case,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
IMMERSED_POOL = REPO_ROOT / "configs" / "cases" / "immersed_pool_reference" / "case.yaml"


requires_gpu = pytest.mark.skipif(usable_gpu() is None, reason="no GPU with float64")
hardware = pytest.mark.hardware


def _sweep(backend: str, *, transport_model: str | None = None, dtype: str = "float64", samples: int = 64) -> dict:
    config = load_case_config(IMMERSED_POOL)
    if transport_model is not None:
        config.data["transient"]["precursor_transport_model"] = transport_model
    return build_transient_sweep_payload(
        config,
        build_minimal_summary(),
        scenario_name="partial_heat_sink_loss",
        samples=samples,
        seed=13,
        backend=backend,
        dtype=dtype,
    )


# --------------------------------------------------------------------------
# torch import ordering
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_torch_cpu_backend_does_not_abort_the_interpreter() -> None:
    """``--backend torch-cpu`` used to kill the process outright.

    The OpenMP guard was installed only on the XPU branch, after torch may
    already have loaded, so the CPU branch tripped ``OMP: Error #15`` and exited
    3 -- an abort no ``except`` clause can catch.
    """
    pytest.importorskip("torch")
    script = (
        "from thorium_reactor.accelerators import create_array_backend\n"
        "print(create_array_backend('torch-cpu', dtype='float32', seed=1).describe()['name'])\n"
    )
    environment = {
        "PATH": __import__("os").environ.get("PATH", ""),
        "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", ""),
        "PYTHONPATH": str(REPO_ROOT / "src"),
    }
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=environment, cwd=str(REPO_ROOT)
    )

    assert result.returncode == 0, f"torch-cpu aborted: {result.stdout}{result.stderr}"
    assert "torch-cpu" in result.stdout


def test_configure_torch_environment_sets_the_openmp_guard() -> None:
    accelerators.configure_torch_environment()

    assert __import__("os").environ["KMP_DUPLICATE_LIB_OK"] == "TRUE"


# --------------------------------------------------------------------------
# backend selection contract
# --------------------------------------------------------------------------


def test_backend_request_defaults_to_auto() -> None:
    assert _resolve_requested_backend("auto") == "auto"
    assert _resolve_requested_backend("") == "auto"


def test_explicit_backend_is_honoured_verbatim() -> None:
    assert _resolve_requested_backend("torch-cpu") == "torch-cpu"
    assert _resolve_requested_backend("  Torch-CPU  ") == "torch-cpu"


def test_unknown_backend_and_dtype_are_rejected() -> None:
    with pytest.raises(BackendUnavailable):
        resolve_runtime_backend("cuda", samples=64)
    with pytest.raises(BackendUnavailable):
        resolve_runtime_backend("numpy", samples=64, dtype="float8")


def test_python_backend_selection_reports_float64() -> None:
    """The reference integrator is always float64 regardless of --dtype."""
    selection = resolve_runtime_backend("python", samples=64, dtype="float32")

    assert selection.dtype == "float64"


def test_undersized_ensembles_are_flagged_in_the_selection_reason() -> None:
    selection = resolve_runtime_backend("auto", samples=1024)

    assert selection.selected == "numpy"
    assert "floor" in selection.reason


# --------------------------------------------------------------------------
# physics: the transport model must reach every backend
# --------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu"])
def test_precursor_transport_model_changes_results_on_vector_backends(backend: str) -> None:
    """The vectorized integrator used to hard-code the loop-segment model.

    Selecting ``two_region`` silently changed nothing on numpy/torch, which are
    the only backends ``auto`` ever picks.
    """
    pytest.importorskip("torch") if backend.startswith("torch") else None
    two_region = _sweep(backend, transport_model=TWO_REGION_PRECURSOR_TRANSPORT_MODEL)
    loop_segment = _sweep(backend, transport_model=LOOP_SEGMENT_PRECURSOR_TRANSPORT_MODEL)

    assert (
        two_region["metrics"]["final_total_reactivity_pcm_p50"]
        != loop_segment["metrics"]["final_total_reactivity_pcm_p50"]
    )


@pytest.mark.parametrize(
    "transport_model",
    [TWO_REGION_PRECURSOR_TRANSPORT_MODEL, LOOP_SEGMENT_PRECURSOR_TRANSPORT_MODEL],
)
def test_numpy_matches_the_python_reference_for_every_transport_model(transport_model: str) -> None:
    reference = _sweep("python", transport_model=transport_model)
    vector = _sweep("numpy", transport_model=transport_model)

    for key in (
        "final_core_delayed_neutron_source_fraction_p50",
        "minimum_core_delayed_neutron_source_fraction_p05",
        "peak_power_fraction_p95",
        "peak_fuel_temperature_c_p95",
    ):
        assert vector["metrics"][key] == pytest.approx(reference["metrics"][key], abs=5.0e-4)
    assert vector["metrics"]["final_total_reactivity_pcm_p50"] == pytest.approx(
        reference["metrics"]["final_total_reactivity_pcm_p50"], abs=5.0e-3
    )


def test_baseline_precursor_annotations_agree_between_backends() -> None:
    """These summaries feed the report, so both paths must mean the same thing."""
    reference = _sweep("python")
    vector = _sweep("numpy")

    for key in (
        "initial_core_precursor_fraction",
        "initial_core_delayed_neutron_source_absolute_fraction",
        "initial_precursor_transport_loss_fraction",
    ):
        assert vector["baseline"][key] == pytest.approx(reference["baseline"][key], abs=5.0e-3)


# --------------------------------------------------------------------------
# ensemble identity
# --------------------------------------------------------------------------


def test_streaming_perturbations_match_the_reference_stream() -> None:
    """The vector path streams parameters to avoid holding 11 Python lists.

    It must still consume the RNG in the same order, or CPU and GPU runs stop
    being the same ensemble.
    """
    from thorium_reactor.transient_sweep import _iter_perturbation_arrays, _resolve_uncertainty_model

    model = _resolve_uncertainty_model({})
    expected = _build_perturbations(128, 7, model)
    streamed = dict(_iter_perturbation_arrays(128, 7, model))

    assert list(streamed) == list(expected)
    for key, values in expected.items():
        assert streamed[key] == values


# --------------------------------------------------------------------------
# failing numerics must not be publishable
# --------------------------------------------------------------------------


def test_failed_numerical_checks_raise_instead_of_being_written(monkeypatch) -> None:
    """A "failed" status used to be recorded next to the metrics, exit code 0."""
    import thorium_reactor.transient_sweep as module

    original = module._integrate_transient_ensemble

    def failing(**kwargs):
        history, metrics, label, report, performance, checks = original(**kwargs)
        checks = {**checks, "status": "failed", "failures": ["power_fraction_bounded_over_trajectory"]}
        return history, metrics, label, report, performance, checks

    monkeypatch.setattr(module, "_integrate_transient_ensemble", failing)

    with pytest.raises(NumericalHealthError, match="power_fraction_bounded_over_trajectory"):
        _sweep("numpy")


def test_numerical_checks_screen_the_whole_trajectory() -> None:
    payload = _sweep("numpy")
    checks = payload["numerical_checks"]["checks"]

    assert checks["history_finite_at_every_step"] is True
    assert checks["power_fraction_bounded_over_trajectory"] is True
    assert payload["numerical_checks"]["trajectory"]["steps_observed"] == payload["metrics"]["history_points"]


# --------------------------------------------------------------------------
# bundle contract
# --------------------------------------------------------------------------


def test_history_path_is_recorded_relative_to_the_repository(tmp_path: Path) -> None:
    config = load_case_config(IMMERSED_POOL)
    bundle = create_result_bundle(tmp_path, config.name, "run")
    summary = build_minimal_summary()

    run_transient_sweep_case(
        config, bundle, summary, scenario_name="partial_heat_sink_loss", samples=32, backend="numpy"
    )

    history_path = summary["transient_sweep"]["history_path"]
    assert not Path(history_path).is_absolute()
    assert history_path.endswith("transient_sweep.json")
    assert str(tmp_path) not in history_path


def test_summary_records_the_device_and_precision() -> None:
    payload = _sweep("numpy", dtype="float32")
    from thorium_reactor.transient_sweep import transient_sweep_summary

    summary = transient_sweep_summary(payload, history_path="results/x/y/transient_sweep.json")

    assert summary["backend"] == "numpy"
    assert summary["requested_backend"] == "numpy"
    assert summary["device"] == "cpu"
    assert summary["dtype"] == "float32"


def test_sweep_provenance_names_what_the_sweep_ran_on() -> None:
    """The bundle's runtime record predates the sweep and always says host-cpu."""
    config = load_case_config(IMMERSED_POOL)
    recorded = {"runtime": {"backend": {"device": "host-cpu"}}}

    payload = build_transient_sweep_payload(
        config, build_minimal_summary(), samples=32, backend="numpy", dtype="float64", provenance=recorded
    )

    assert payload["provenance"]["runtime"] == recorded["runtime"]
    assert payload["provenance"]["execution"] == {
        "backend": "numpy",
        "dtype": "float64",
        "devices": [{"index": 0, "name": "cpu", "samples": 32}],
    }


def test_stage_manifest_records_the_accelerator(tmp_path: Path) -> None:
    from thorium_reactor.cli import _finish_cli_stage

    bundle = create_result_bundle(tmp_path, "case", "run")
    for stage, device in (("transient-sweep", "Arc"), ("transient-sweep", "cpu"), ("report", "Arc")):
        summary = {"transient_sweep": {"device": device}, "transport_solver": {"device": "Arc"}}
        _finish_cli_stage(bundle, stage, [stage, "case"], "2026-01-01T00:00:00Z", {}, {}, summary=summary)

    stages = json.loads((bundle.root / "stage_manifest.json").read_text(encoding="utf-8"))["stages"]
    assert [record["device"] for record in stages] == ["Arc", "host-cpu", "host-cpu"]


def test_failed_gpu_stage_is_not_recorded_as_a_cpu_run(tmp_path: Path) -> None:
    """A lost card is what the manifest has to help diagnose."""
    from thorium_reactor.cli import _finish_cli_stage

    bundle = create_result_bundle(tmp_path, "case", "run")
    _finish_cli_stage(
        bundle, "transient-sweep", ["transient-sweep", "case"], "2026-01-01T00:00:00Z", {}, {}, status="failed"
    )

    (stage,) = json.loads((bundle.root / "stage_manifest.json").read_text(encoding="utf-8"))["stages"]
    assert (stage["status"], stage["device"]) == ("failed", "unknown")


@pytest.mark.parametrize("backend", ["numpy", "python", "torch-cpu"])
def test_cli_refuses_several_devices_on_a_cpu_backend(backend: str, capsys) -> None:
    from thorium_reactor.cli import main

    with pytest.raises(SystemExit) as refused:
        main(["transient-sweep", "immersed_pool_reference", "--backend", backend, "--devices", "2"])
    assert refused.value.code == 2
    assert "runs on the CPU only" in capsys.readouterr().err


@pytest.mark.parametrize("backend", ["numpy", "python"])
def test_several_devices_on_a_cpu_backend_are_refused_by_the_library_too(backend: str) -> None:
    with pytest.raises(BackendUnavailable, match="runs on the CPU only"):
        build_transient_sweep_payload(
            load_case_config(IMMERSED_POOL), build_minimal_summary(), samples=32, backend=backend, devices=2
        )


def test_asking_for_several_devices_asks_for_gpus_at_any_size(monkeypatch) -> None:
    """With auto, a small ensemble would otherwise resolve to NumPy and blame its one CPU."""
    import thorium_reactor.accelerators as accelerators
    import thorium_reactor.transient_sweep as module

    requested = []
    monkeypatch.setattr(accelerators, "find_gpu_backend", lambda **_: ("torch-cuda", ""))

    def record(backend_name, **_):
        requested.append(backend_name)
        raise BackendUnavailable("stop here")

    monkeypatch.setattr(module, "resolve_runtime_backend", record)
    with pytest.raises(BackendUnavailable):
        build_transient_sweep_payload(
            load_case_config(IMMERSED_POOL), build_minimal_summary(), samples=32, backend="auto", devices=2
        )
    assert requested == ["torch-cuda"]


def test_several_devices_without_any_gpu_name_what_is_missing(monkeypatch) -> None:
    import thorium_reactor.accelerators as accelerators

    monkeypatch.setattr(accelerators, "find_gpu_backend", lambda **_: (None, "torch-xpu unavailable (no driver)"))
    with pytest.raises(BackendUnavailable, match="no GPU can be used.*no driver"):
        build_transient_sweep_payload(
            load_case_config(IMMERSED_POOL), build_minimal_summary(), samples=32, backend="auto", devices=2
        )


def test_cli_passes_devices_on_and_reports_an_unavailable_gpu_plainly(tmp_path: Path, monkeypatch, capsys) -> None:
    import shutil

    import thorium_reactor.transient_sweep as module
    from thorium_reactor.cli import main

    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    seen = {}

    def unavailable(*_, **keywords):
        seen.update(keywords)
        raise BackendUnavailable("2 devices requested, but only one is visible.")

    monkeypatch.setattr("thorium_reactor.cli.run_case", lambda *args, **kwargs: {})
    monkeypatch.setattr(module, "run_transient_sweep_case", unavailable)
    status = main(["--repo-root", str(tmp_path), "transient-sweep", "immersed_pool_reference", "--devices", "2"])

    assert (status, seen["devices"]) == (1, 2)
    assert "only one is visible" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1", "two", "1.5", ""])
def test_cli_refuses_an_invalid_device_count(value: str, capsys) -> None:
    from thorium_reactor.cli import build_parser

    assert build_parser().parse_args(["transient-sweep", "case", "--devices", "2"]).devices == 2
    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args(["transient-sweep", "case", f"--devices={value}"])
    assert refused.value.code == 2
    assert "neither 'auto' nor a positive number" in capsys.readouterr().err


def test_transient_sweep_sidecar_accepts_a_real_payload() -> None:
    payload = _sweep("numpy")

    assert validate_transient_sweep(payload) is payload


def test_transient_sweep_sidecar_rejects_a_backend_that_disagrees_with_its_report() -> None:
    payload = copy.deepcopy(_sweep("numpy"))
    payload["backend"] = "torch-xpu"

    with pytest.raises(SidecarValidationError, match="disagrees"):
        validate_transient_sweep(payload)


def test_transient_sweep_sidecar_rejects_published_failed_checks() -> None:
    payload = copy.deepcopy(_sweep("numpy"))
    payload["numerical_checks"]["status"] = "failed"

    with pytest.raises(SidecarValidationError, match="numerical checks"):
        validate_transient_sweep(payload)


# --------------------------------------------------------------------------
# memory budget
# --------------------------------------------------------------------------


def test_state_estimate_scales_with_samples_and_precision() -> None:
    small = estimate_state_bytes(samples=1000, dtype="float32", groups=6, loop_segments=4)
    large = estimate_state_bytes(samples=2000, dtype="float32", groups=6, loop_segments=4)
    wide = estimate_state_bytes(samples=1000, dtype="float64", groups=6, loop_segments=4)

    assert large == 2 * small
    assert wide == 2 * small


@pytest.mark.parametrize(
    ("loop_segments", "samples", "measured_peak"), [(3, 1_000_000, 694_157_312), (4, 524_288, 435_864_064)]
)
def test_state_estimate_covers_the_peak_measured_on_a_b70(loop_segments: int, samples: int, measured_peak: int) -> None:
    """The estimate was once 2.6 times too low, so the budget check let through runs that could not fit."""
    estimate = estimate_state_bytes(samples=samples, dtype="float32", groups=6, loop_segments=loop_segments)

    assert measured_peak <= estimate <= 1.2 * measured_peak


@requires_gpu
@hardware
def test_oversized_ensemble_is_refused_before_integrating() -> None:
    from thorium_reactor.accelerators import check_memory_budget

    backend = create_array_backend(usable_gpu(), dtype="float32", seed=1)
    with pytest.raises(BackendUnavailable, match="device memory"):
        check_memory_budget(backend, samples=2_000_000_000, dtype="float32", groups=6, loop_segments=4)


# --------------------------------------------------------------------------
# GPU parity, when a device is present
# --------------------------------------------------------------------------


@requires_gpu
@hardware
def test_gpu_matches_numpy_on_the_same_ensemble() -> None:
    cpu = _sweep("numpy", dtype="float32", samples=256)
    gpu = _sweep(usable_gpu(), dtype="float32", samples=256)

    assert gpu["backend"] == usable_gpu()
    for key in ("peak_power_fraction_p95", "peak_fuel_temperature_c_p95", "final_power_fraction_p50"):
        assert gpu["metrics"][key] == pytest.approx(cpu["metrics"][key], rel=1.0e-5)


@requires_gpu
@hardware
def test_gpu_run_records_its_device_and_peak_memory() -> None:
    payload = _sweep(usable_gpu(), dtype="float32", samples=256)

    assert payload["backend_report"]["details"]["device"]
    assert payload["backend_report"]["available"] is True
    assert payload["runtime_performance"]["backend_peak_memory_allocated_bytes"] is not None
    assert payload["backend_report"]["memory_budget"]["status"] == "ok"


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------


def test_report_lists_every_varied_parameter(tmp_path: Path) -> None:
    """The report used to truncate to the first eight of eleven parameters."""
    from thorium_reactor.reporting.reports import generate_report

    config = load_case_config(REPO_ROOT / "configs" / "cases" / "flagship_grid_msr" / "case.yaml")
    payload = build_transient_sweep_payload(
        config,
        build_minimal_summary(),
        scenario_name="flagship_load_follow_recovery",
        samples=32,
        seed=1,
        backend="numpy",
    )
    varied = payload["ensemble_definition"]["varied_parameters"]
    assert len(varied) > 8, "flagship ensemble should vary more than the old cap"

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps({"case": config.name, "transient_sweep": {**payload, "status": "completed"}}), encoding="utf-8"
    )
    report = generate_report(config.name, config.data, summary_path, None, None, None, {})

    assert f"Varied parameter count: `{len(varied)}`" in report
    for parameter in varied:
        assert f"Varied `{parameter['parameter']}`" in report


# --------------------------------------------------------------------------
# Review findings on PR #92 (codex gpt-5.6-sol)
# --------------------------------------------------------------------------


def test_trajectory_extrema_are_exact_not_percentile_bands() -> None:
    """An excursion in <5% of samples must not hide behind the p05 band.

    The first cut fed percentile bands into the health screen, so a negative
    or non-finite excursion confined to a minority of samples could recover
    before the final step and pass.
    """
    reference = _sweep("python")
    vector = _sweep("numpy")

    for key in ("power_fraction_min", "power_fraction_max", "temperature_min_c", "temperature_max_c"):
        assert vector["numerical_checks"]["trajectory"][key] == pytest.approx(
            reference["numerical_checks"]["trajectory"][key], rel=1e-6
        )
    # The band is strictly inside the true extrema, which is what makes bands
    # unsafe for this check -- assert we are not reporting the band.
    trajectory = vector["numerical_checks"]["trajectory"]
    worst_band_low = min(row["power_fraction_p05"] for row in vector["history"])
    assert trajectory["power_fraction_min"] <= worst_band_low


def test_trajectory_extrema_cover_graphite_and_coolant() -> None:
    """Only fuel temperature was tracked; a graphite/coolant excursion escaped."""
    payload = _sweep("numpy")
    trajectory = payload["numerical_checks"]["trajectory"]
    coolest_fuel_band = min(row["fuel_temp_c_p05"] for row in payload["history"])

    # Graphite and coolant start below the fuel hot leg, so covering them must
    # pull the tracked minimum below anything the fuel-only band could report.
    assert trajectory["temperature_min_c"] < coolest_fuel_band


def test_failed_stage_is_not_reported_as_a_completed_run(tmp_path: Path) -> None:
    """A CLI stage that raised leaves an earlier summary.json behind.

    That used to read as a clean success in the web UI, because status was
    inferred purely from which artifacts existed.
    """
    from thorium_reactor.web.repository import infer_status_from_files

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text("{}", encoding="utf-8")
    assert infer_status_from_files(run_dir) == "completed"

    (run_dir / "stage_manifest.json").write_text(
        json.dumps(
            {"stages": [{"stage": "run", "status": "completed"}, {"stage": "transient-sweep", "status": "failed"}]}
        ),
        encoding="utf-8",
    )
    assert infer_status_from_files(run_dir) == "failed"


def test_corrupt_status_file_does_not_pin_a_run_live_forever(tmp_path: Path) -> None:
    """Treating any unparseable status as "running" left the SSE stream open.

    A torn read during an atomic write is transient and the retry absorbs it; a
    genuinely corrupt file is permanent, so it must fall through to inference
    rather than reporting the run live forever.
    """
    from thorium_reactor.web.repository import read_status_payload

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "job_status.json").write_text("{ this is not json", encoding="utf-8")

    assert read_status_payload(run_dir) == {}

    (run_dir / "job_status.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    assert read_status_payload(run_dir)["status"] == "running"


def test_missing_status_file_reads_as_empty(tmp_path: Path) -> None:
    from thorium_reactor.web.repository import read_status_payload

    assert read_status_payload(tmp_path) == {}


@pytest.mark.parametrize("device", ["torch-cpu", pytest.param("gpu", marks=[pytest.mark.hardware, requires_gpu])])
def test_clamp_shortcut_preserves_nan_semantics(device: str) -> None:
    """clamp(x, min=nan) leaves x alone; maximum(x, nan) propagates nan.

    The scalar fast path must not silently swallow a corrupt threshold.
    """
    pytest.importorskip("torch")
    backend = create_array_backend(usable_gpu() if device == "gpu" else device, dtype="float32", seed=1)
    values = backend.asarray([1.0, 2.0, 3.0])
    corrupt, clamped = backend.to_host([backend.maximum(values, float("nan")), backend.maximum(values, 2.0)])

    assert all(value != value for value in corrupt)
    # A finite bound still takes the cheap path and behaves like maximum.
    assert clamped.tolist() == [2.0, 2.0, 3.0]


@pytest.mark.parametrize("device", ["torch-cpu", pytest.param("gpu", marks=[pytest.mark.hardware, requires_gpu])])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_precision_order_statistics_do_not_raise(device: str, dtype: str) -> None:
    """Half precisions are advertised dtypes, but not every device can sort them."""
    pytest.importorskip("torch")
    backend = create_array_backend(usable_gpu() if device == "gpu" else device, dtype=dtype, seed=1)
    (ranked,) = backend.to_host(
        [backend.order_statistics([backend.asarray([float(255 - index) for index in range(256)])], (0, 128, 255))]
    )

    assert ranked.tolist() == [[0.0, 128.0, 255.0]]


def test_memory_budget_uses_the_segments_the_integrator_allocates() -> None:
    """Two-region collapses to one segment, so budgeting the configured count
    would reject an ensemble that actually fits."""
    from thorium_reactor.transient_sweep import _effective_loop_segments

    baseline = {"precursor_loop_segments": [{"id": f"s{index}"} for index in range(4)]}
    two_region = {"precursor_transport_model": TWO_REGION_PRECURSOR_TRANSPORT_MODEL}
    loop_segment = {"precursor_transport_model": LOOP_SEGMENT_PRECURSOR_TRANSPORT_MODEL}

    assert len(_effective_loop_segments(two_region, baseline)) == 1
    assert len(_effective_loop_segments(loop_segment, baseline)) == 4
