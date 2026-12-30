"""Scenario maps: what is varied, what is computed at each point, and what is reported."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest
from conftest import build_minimal_summary, usable_opencl

import thorium_reactor.scenario_map as scenario_map
from thorium_reactor.accelerators import BackendUnavailable
from thorium_reactor.config import ConfigError, load_case_config
from thorium_reactor.ensemble_kernel import nominal_controls
from thorium_reactor.opencl_device import OpenCLDevice
from thorium_reactor.reporting.plots import _write_scenario_map_svg
from thorium_reactor.scenario_map import MapAxis, build_scenario_map, scenario_map_summary, varied_scenario
from thorium_reactor.sensitivity import OUTCOMES
from thorium_reactor.sidecar_schemas import SidecarValidationError, validate_scenario_map
from thorium_reactor.transient_sweep import build_transient_sweep_payload, resolve_ensemble_inputs

REPO_ROOT = Path(__file__).resolve().parents[1]
FUEL = "peak_fuel_temperature_c"
needs_opencl = pytest.mark.skipif(not usable_opencl(), reason="needs an OpenCL device with float64")
SCENARIOS = [
    {
        "name": "outage",
        "duration_s": 40.0,
        "time_step_s": 1.0,
        "events": [
            {"time_s": 5.0, "flow_fraction": 0.4},
            {"time_s": 12.0, "flow_fraction": 0.7, "heat_sink_fraction": 0.5},
            {"time_s": 20.0, "flow_fraction": 1.0},
        ],
    },
    {
        "name": "daily",
        "duration_s": 60.0,
        "time_step_s": 1.0,
        "schedule": {"period_s": 20.0, "cycles": 3, "events": [{"time_s": 2.0, "ramp_s": 5.0, "flow_fraction": 0.5}]},
    },
    {"name": "quiet", "duration_s": 20.0, "time_step_s": 1.0, "events": []},
]


def _config(name: str = "immersed_pool_reference"):
    config = load_case_config(REPO_ROOT / "configs" / "cases" / name / "case.yaml")
    config.data["transient"]["scenarios"] = SCENARIOS
    return config


def _map(*vary: str, backend: str = "numpy", samples: int = 256, scenario: str = "outage", **options):
    return build_scenario_map(
        _config(),
        build_minimal_summary(),
        axes=[MapAxis.parse(text) for text in vary],
        scenario=scenario,
        samples=samples,
        backend=backend,
        dtype=options.pop("dtype", "float64"),
        **options,
    )


def _varied(name: str, point: dict[str, float]) -> list[dict]:
    inputs = resolve_ensemble_inputs(_config(), build_minimal_summary())
    return varied_scenario(inputs.transient_config, name, point, nominal_controls(inputs.chemistry))["events"]


# -- what is varied ------------------------------------------------------------


def test_axes_are_ranges_or_lists() -> None:
    assert MapAxis.parse("flow_fraction=0.1:0.5:5") == MapAxis(
        "flow_fraction", (0.1, 0.2, 0.30000000000000004, 0.4, 0.5)
    )
    assert MapAxis.parse("severity=0,1,2.5") == MapAxis("severity", (0.0, 1.0, 2.5))
    for text in ("flow_fraction", "=1,2", "a=", "a=1:2", "a=x,1", "a=nan,1", "a=1:2:0"):
        with pytest.raises(ValueError, match="not of the form"):
            MapAxis.parse(text)
    with pytest.raises(ValueError, match="repeats"):
        MapAxis.parse("a=1,1")


def test_the_largest_departure_takes_the_value_and_a_recovery_stays_one() -> None:
    flows = [event["flow_fraction"] for event in _varied("outage", {"flow_fraction": 0.1})]
    # 0.4 is farthest from 1; 0.7 is half as far, and 1.0 is the recovery.
    assert flows == pytest.approx([0.1, 0.55, 1.0])
    assert [event["flow_fraction"] for event in _varied("outage", {"flow_fraction": 1.0})] == pytest.approx([1.0] * 3)
    heat = [event.get("heat_sink_fraction") for event in _varied("outage", {"flow_fraction": 0.1})]
    assert heat == [None, 0.5, None]


def test_severity_scales_every_control() -> None:
    events = _varied("outage", {"severity": 0.5})
    assert [event["flow_fraction"] for event in events] == pytest.approx([0.7, 0.85, 1.0])
    assert events[1]["heat_sink_fraction"] == pytest.approx(0.75)


def test_events_of_a_schedule_and_ramp_lengths_vary_too() -> None:
    assert min(event["flow_fraction"] for event in _varied("daily", {"flow_fraction": 0.2})) == pytest.approx(0.2)
    quick, slow = (_varied("daily", {"ramp_s": seconds}) for seconds in (1.0, 10.0))
    assert len(quick) < len(slow)


def test_a_control_is_found_under_either_of_its_names() -> None:
    config = _config()
    config.data["transient"]["scenarios"] = [
        {
            **SCENARIOS[0],
            "events": [
                {"time_s": 5.0, "reactivity_step_pcm": 100.0},
                {"time_s": 12.0, "reactivity_pcm": -300.0},
                {"time_s": 20.0, "reactivity_step_pcm": 0.0},
            ],
        }
    ]
    inputs = resolve_ensemble_inputs(config, build_minimal_summary())
    for key in ("reactivity_step_pcm", "reactivity_pcm"):
        events = varied_scenario(inputs.transient_config, "outage", {key: 150.0}, nominal_controls(inputs.chemistry))[
            "events"
        ]
        # -300 is farthest from nominal, so it takes the value and the others keep their proportion.
        assert [event.get("reactivity_step_pcm", event.get("reactivity_pcm")) for event in events] == [-50.0, 150.0, 0]


def test_a_map_over_ramps_records_the_declared_scenario() -> None:
    payload = _map("flow_fraction=0.4,0.8", scenario="daily")
    recorded = json.loads(json.dumps(payload, allow_nan=False))
    assert [event["time_s"] for event in recorded["scenario"]["events"]] == [2.0, 22.0, 42.0]


def test_the_case_itself_is_not_changed() -> None:
    config = _config()
    before = json.dumps(config.data["transient"])
    build_scenario_map(
        config, build_minimal_summary(), axes=[MapAxis("flow_fraction", (0.2,))], samples=256, backend="numpy"
    )
    assert json.dumps(config.data["transient"]) == before


# -- what is computed ----------------------------------------------------------


def test_a_point_is_the_scenario_with_those_values() -> None:
    """The map's median trajectory outcomes bracket what a sweep of the same scenario finds."""
    payload = _map("flow_fraction=0.4,0.8", samples=1024)
    config = _config()
    sweep = build_transient_sweep_payload(
        config, build_minimal_summary(), scenario_name="outage", samples=4096, backend="numpy", dtype="float64"
    )
    outcome = payload["outcomes"]["final_power_fraction"]
    # At 0.4 the map runs the declared scenario. Both draws estimate the same median.
    assert outcome["quantiles"]["p50"][0] == pytest.approx(sweep["metrics"]["final_power_fraction_p50"], rel=6.0e-3)
    assert payload["outcomes"][FUEL]["mean"][0] > payload["outcomes"][FUEL]["mean"][1] + 5.0


def test_statistics_are_those_of_the_trajectories(monkeypatch) -> None:
    seen = []
    run = scenario_map._ArrayMapper.run

    def recorded(self, models, positions, limits, cancelled):
        (model,) = models
        shard = scenario_map.EnsembleShard(self.backend, model, self._design, samples=256, total_samples=256)
        reduced = shard.reduce_trajectories(model.plan(), [(o.field, o.reduction) for o in OUTCOMES])
        seen.append(np.array(reduced))
        return run(self, [model], positions, limits, cancelled)

    monkeypatch.setattr(scenario_map._ArrayMapper, "run", recorded)
    payload = _map("flow_fraction=0.3,0.6", "heat_sink_fraction=0.5,0.9,1.0", limits={FUEL: 700.0})
    inputs = resolve_ensemble_inputs(_config(), build_minimal_summary())
    steady = float(inputs.baseline["hot_leg_temp_c"])
    row = [outcome.name for outcome in OUTCOMES].index(FUEL)
    outcome = payload["outcomes"][FUEL]
    for number, values in enumerate(seen):
        fuel = values[row] + steady
        at = divmod(number, 3)
        assert outcome["mean"][at[0]][at[1]] == pytest.approx(fuel.mean(), rel=1.0e-7)
        assert outcome["maximum"][at[0]][at[1]] == pytest.approx(fuel.max(), rel=1.0e-7)
        assert outcome["probability_above_limit"][at[0]][at[1]] == np.mean(fuel > 700.0)
        expected = np.quantile(fuel, 0.95, method="median_unbiased")
        assert outcome["quantiles"]["p95"][at[0]][at[1]] == pytest.approx(expected, rel=1.0e-7)
    assert len(seen) == payload["points"] == 6


def _assert_same_map(left: dict, right: dict, *, rel: float) -> None:
    assert left["axes"] == right["axes"]
    for name, outcome in left["outcomes"].items():
        for key, value in outcome.items():
            other = right["outcomes"][name][key]
            grids = value.items() if isinstance(value, dict) else [(key, value)]
            for label, grid in grids:
                if not isinstance(grid, str):
                    expected = other[label] if isinstance(other, dict) else other
                    np.testing.assert_allclose(grid, expected, rtol=rel, err_msg=f"{name} {label}")


@needs_opencl
@pytest.mark.parametrize("scenario", ["outage", "daily"])
def test_the_kernels_match_numpy(scenario: str) -> None:
    axes = ("flow_fraction=0.3:1.0:4", "severity=0.5,1.0")
    options = {"scenario": scenario, "samples": 1024, "limits": {FUEL: 700.0}}
    _assert_same_map(_map(*axes, backend="opencl", **options), _map(*axes, **options), rel=1.0e-7)


@needs_opencl
def test_a_map_does_not_depend_on_how_the_points_are_cut(monkeypatch) -> None:
    axes = ("flow_fraction=0.3:1.0:7",)
    whole = _map(*axes, backend="opencl")
    monkeypatch.setattr(scenario_map, "_POINTS_PER_BATCH", 3)
    monkeypatch.setattr("thorium_reactor.trajectory_engine.TILE", 100)
    # Two contexts on one device stand in for two devices.
    cards = [OpenCLDevice(dtype="float64"), OpenCLDevice(dtype="float64")]
    monkeypatch.setattr(scenario_map, "select_ensemble_devices", lambda *args, **options: cards)
    cut = _map(*axes, backend="opencl", provenance={"runtime": {}})
    assert cut["runtime_performance"]["device_count"] == 2
    assert len(cut["provenance"]["execution"]["devices"]) == 2
    assert cut["provenance"]["execution"]["devices"] == cut["backend_report"]["devices"]
    assert cut["outcomes"] == whole["outcomes"]


def test_a_small_map_keeps_every_card_busy() -> None:
    """A map that fits in one batch used to leave the second card without work."""
    both_at_work = threading.Barrier(2, timeout=20.0)

    class Mapper:
        batch = 64

        def __init__(self) -> None:
            self.points: list[int] = []

        def run(self, models, positions, limits, cancelled):
            if not self.points:
                both_at_work.wait()
            points = list(models)
            self.points += points
            return {"point": np.array(points)}

    mappers = [Mapper(), Mapper()]
    found = scenario_map._run_points(mappers, lambda number: number, 5, np.empty(0), np.empty(0))
    assert found["point"].tolist() == [0, 1, 2, 3, 4]
    assert sorted(mappers[0].points + mappers[1].points) == [0, 1, 2, 3, 4]


@needs_opencl
def test_a_map_opens_no_more_cards_than_it_has_points(monkeypatch) -> None:
    cards = [OpenCLDevice(dtype="float64"), OpenCLDevice(dtype="float64")]
    monkeypatch.setattr(scenario_map, "select_ensemble_devices", lambda *args, **options: cards)
    payload = _map("flow_fraction=0.5", backend="opencl")
    assert payload["runtime_performance"]["device_count"] == len(payload["backend_report"]["devices"]) == 1


@needs_opencl
def test_memory_estimate_covers_a_map(monkeypatch) -> None:
    estimates = []
    needed = scenario_map.VariantEngine.bytes_needed
    monkeypatch.setattr(
        scenario_map.VariantEngine,
        "bytes_needed",
        staticmethod(lambda *args, **kw: estimates.append(needed(*args, **kw)) or estimates[-1]),
    )
    payload = _map("flow_fraction=0.3:1.0:7", backend="opencl", samples=4096)
    peak = payload["runtime_performance"]["backend_peak_memory_allocated_bytes"]
    assert 0 < peak <= estimates[0]


def test_a_point_is_only_resolved_when_its_turn_comes(monkeypatch) -> None:
    """With a ramp as long as the run a point takes megabytes, and a map may have thousands."""
    order = []
    resolve, run = scenario_map.varied_scenario, scenario_map._ArrayMapper.run
    monkeypatch.setattr(scenario_map, "varied_scenario", lambda *args: order.append("resolve") or resolve(*args))
    monkeypatch.setattr(scenario_map._ArrayMapper, "run", lambda *args: order.append("run") or run(*args))
    _map("flow_fraction=0.3,0.6,0.9")
    assert order == ["run", "resolve"] * 3


# -- what is refused and reported ----------------------------------------------


@pytest.mark.parametrize(
    ("vary", "options", "error", "message"),
    [
        (["time=1,2"], {}, ValueError, "No event of 'outage' sets 'time'"),
        (["flow_fraction=-0.5,1"], {}, ConfigError, "non-negative"),
        (["flow_fraction=0.5,1", "flow_fraction=0.2,1"], {}, ValueError, "two different axes"),
        (["flow_fraction=0.5,1"], {"samples": 300}, ValueError, "power of two"),
        (["flow_fraction=0.5,1"], {"limits": {"power": 1.0}}, ValueError, "Unknown outcome 'power'"),
        (["flow_fraction=0.5,1"], {"seed": -1}, ValueError, "seed"),
        (["flow_fraction=0:1:70000"], {}, ValueError, "at most 65,536 points"),
        (["flow_fraction=0:1:300", "heat_sink_fraction=0:1:300"], {}, ValueError, "not 90,000"),
        (["time_s=5,10"], {}, ValueError, "No event of 'outage' sets 'time_s'"),
        (["severity=-1,1"], {}, ValueError, "negative severity"),
        (["severity=0,1"], {"scenario": "quiet"}, ValueError, "no events"),
        (["flow_fraction=0.5,1"], {"limits": {FUEL: float("nan")}}, ValueError, "finite"),
        (["reactivity_step_pcm=0,1", "reactivity_pcm=0,1"], {}, ValueError, "two different axes"),
        (["flow_fraction=0.5,1"], {"backend": "python"}, BackendUnavailable, "cannot run a scenario map"),
    ],
)
def test_bad_requests_are_refused(vary: list[str], options: dict, error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        _map(*vary, **options)


@needs_opencl
def test_a_map_too_large_for_the_card_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(OpenCLDevice, "device_total_memory_bytes", lambda self: 1 << 20)
    monkeypatch.setattr(scenario_map, "VariantEngine", _OnlyEstimates)
    with pytest.raises(BackendUnavailable, match="Reduce --samples"):
        _map("flow_fraction=0.5,1", backend="opencl", samples=65_536)


class _OnlyEstimates(scenario_map.VariantEngine):
    def __init__(self, *args, **options) -> None:
        pytest.fail("must not be allocated")


def test_schema_rejects_a_map_that_misstates_itself() -> None:
    payload = _map("flow_fraction=0.3,0.6", "severity=1,2", limits={FUEL: 700.0})
    validate_scenario_map(json.loads(json.dumps(payload, allow_nan=False)))
    broken = [
        (lambda data: data.update(points=5), "disagrees with the axes"),
        (lambda data: data["outcomes"][FUEL]["mean"].pop(), "shaped"),
        (lambda data: data["outcomes"][FUEL]["quantiles"]["p95"][0].__setitem__(1, None), "finite"),
        (lambda data: data["numerical_checks"].update(status="failed"), "failed"),
        (lambda data: data.update(backend="opencl"), "disagrees"),
        (lambda data: data.update(outcomes={}), "must not be empty"),
        (lambda data: data["outcomes"][FUEL].pop("maximum"), "maximum"),
        (lambda data: data["outcomes"][FUEL].update(limit=None), "limit"),
        (lambda data: data["outcomes"][FUEL].pop("probability_above_limit"), "from 0 to 1"),
        (lambda data: data["outcomes"][FUEL]["probability_above_limit"][0].__setitem__(1, 7.0), "from 0 to 1"),
    ]
    for change, message in broken:
        damaged = json.loads(json.dumps(payload))
        change(damaged)
        with pytest.raises(SidecarValidationError, match=message):
            validate_scenario_map(damaged)


def test_summary_finds_the_worst_point_of_each_tail() -> None:
    payload = _map("flow_fraction=0.3,1.0", "heat_sink_fraction=1.0,0.4", limits={FUEL: 700.0})
    summary = scenario_map_summary(payload, history_path="scenario_map.json")
    assert summary["outcomes"][FUEL]["worst_at"] == {"flow_fraction": 0.3, "heat_sink_fraction": 0.4}
    assert summary["outcomes"][FUEL]["mildest_at"] == {"flow_fraction": 1.0, "heat_sink_fraction": 1.0}
    lowest = summary["outcomes"]["minimum_core_delayed_neutron_source_fraction"]
    assert lowest["level"] == "p5"
    assert lowest["worst"] < lowest["mildest"]
    chances = np.array(payload["outcomes"][FUEL]["probability_above_limit"])
    assert summary["outcomes"][FUEL]["points_beyond_limit_5_percent"] == np.count_nonzero(chances > 0.05)
    assert summary["outcomes"][FUEL]["adverse_side"] == "above"


def test_a_limit_counts_the_points_on_its_adverse_side() -> None:
    """A low delayed neutron source is the adverse one, so the points that do not exceed the limit count."""
    name = "minimum_core_delayed_neutron_source_fraction"
    middle = _map("flow_fraction=0.3,0.6,1.0")["outcomes"][name]["quantiles"]["p50"][1]
    payload = _map("flow_fraction=0.3,0.6,1.0", limits={name: middle})
    outcome = scenario_map_summary(payload, history_path="")["outcomes"][name]
    below = 1.0 - np.array(payload["outcomes"][name]["probability_above_limit"])
    assert outcome["adverse_side"] == "at_or_below"
    assert outcome["highest_probability_beyond_limit"] == pytest.approx(below.max())
    assert outcome["points_beyond_limit_5_percent"] == np.count_nonzero(below > 0.05) > 0
    assert below[0] > below[2]


def test_summary_gives_the_range_of_a_list_in_any_order() -> None:
    summary = scenario_map_summary(_map("heat_sink_fraction=0.4,1.0,0.6"), history_path="scenario_map.json")
    assert summary["axes"] == [{"key": "heat_sink_fraction", "from": 0.4, "to": 1.0, "count": 3}]


@pytest.mark.parametrize(
    ("place", "note", "edges"),
    [
        (lambda low, high: low - 1.0, "Every point is above the limit", 0),
        (lambda low, high: low, "Black line: limit of", 3),
        (lambda low, high: high, "No point is above the limit", 0),
        (lambda low, high: high + 1.0, "No point is above the limit", 0),
    ],
)
def test_figure_says_on_which_side_of_the_limit_the_map_lies(tmp_path: Path, place, note: str, edges: int) -> None:
    payload = _map("flow_fraction=1.0,0.3", "heat_sink_fraction=0.4,1.0")
    values = [value for row in payload["outcomes"][FUEL]["quantiles"]["p95"] for value in row]
    payload["outcomes"][FUEL]["limit"] = place(min(values), max(values))
    _write_scenario_map_svg(payload, tmp_path / "map.svg")
    figure = (tmp_path / "map.svg").read_text(encoding="utf-8")
    assert note in figure
    # The cell at the limit has two inner edges, and the scale one mark.
    assert figure.count('stroke-width="2.5"') == edges


def test_figure_of_a_flat_map_looks_flat(tmp_path: Path) -> None:
    payload = _map("flow_fraction=1.0,0.3", "heat_sink_fraction=0.4,1.0")
    payload["outcomes"][FUEL]["quantiles"]["p95"] = [[703.0, 703.1], [703.05, 703.0]]
    _write_scenario_map_svg(payload, tmp_path / "map.svg")
    figure = (tmp_path / "map.svg").read_text(encoding="utf-8")
    scale = [line.split("</text>")[0].split(">")[-1] for line in figure.split('font-size="12" fill="#5c6670">')[1:]]
    assert scale[:5] == ["703", "704", "706", "707", "708"] or len(set(scale[:5])) == 5


def test_figure_over_one_axis_shows_its_points_and_the_limit(tmp_path: Path) -> None:
    for vary, points in (("flow_fraction=0.3,0.6,1.0", 3), ("flow_fraction=0.3", 1)):
        payload = _map(vary, limits={FUEL: 900.0})
        _write_scenario_map_svg(payload, tmp_path / "map.svg")
        figure = (tmp_path / "map.svg").read_text(encoding="utf-8")
        assert figure.count("<circle") == points
        assert "No point is above the limit of 900 C" in figure
        assert figure.count('stroke-width="2.5"') == 1


def test_figure_puts_low_values_at_the_lower_left_and_outlines_the_limit(tmp_path: Path) -> None:
    payload = _map("flow_fraction=1.0,0.3", "heat_sink_fraction=0.4,1.0")
    fuel = payload["outcomes"][FUEL]["quantiles"]["p95"]
    ordered = sorted(value for row in fuel for value in row)
    payload["outcomes"][FUEL]["limit"] = (ordered[1] + ordered[2]) / 2
    _write_scenario_map_svg(payload, tmp_path / "map.svg")
    figure = (tmp_path / "map.svg").read_text(encoding="utf-8")

    titles = [line.split("</title>")[0] for line in figure.split("<title>")[1:]]
    # Rows run from the highest flow down, columns from the lowest heat sink up.
    assert [title.split(":")[0] for title in titles] == [
        "flow_fraction 1, heat_sink_fraction 0.4",
        "flow_fraction 1, heat_sink_fraction 1",
        "flow_fraction 0.3, heat_sink_fraction 0.4",
        "flow_fraction 0.3, heat_sink_fraction 1",
    ]
    assert float(titles[0].split(": ")[1].split()[0]) == pytest.approx(fuel[0][0], abs=0.05)
    assert "Black line: limit of" in figure
    # Two of the four inner edges separate cells on either side, and one mark is on the scale.
    assert figure.count('stroke-width="2.5"') == 3


def test_command_writes_a_reportable_bundle(tmp_path: Path, capsys) -> None:
    from thorium_reactor.cli import main

    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    shutil.copytree(REPO_ROOT / "benchmarks", tmp_path / "benchmarks")
    where = ["--repo-root", str(tmp_path)]
    selected = ["immersed_pool_reference", "--run-id", "m"]
    vary = ["--scenario", "partial_heat_sink_loss", "--vary", "heat_sink_fraction=0.2:1.0:3", "--samples", "256"]
    limit = ["--limit", f"{FUEL}=650", "--backend", "numpy"]

    assert main([*where, "scenario-map", *selected, *vary, *limit]) == 0
    assert "3 points, 768 trajectories" in capsys.readouterr().out
    assert main([*where, "report", *selected]) == 0
    assert main([*where, "verify-bundle", *selected]) == 0
    bundle = tmp_path / "results" / "immersed_pool_reference" / "m"
    report = (bundle / "report.md").read_text(encoding="utf-8")
    assert "## Scenario Map" in report
    assert "`heat_sink_fraction` from 0.2 to 1 in 3" in report
    assert (bundle / "plots" / "scenario_map_peak_fuel_temperature.svg").exists()
    assert "not a safety limit" in (bundle / "result_claims.json").read_text(encoding="utf-8")
    stages = json.loads((bundle / "stage_manifest.json").read_text(encoding="utf-8"))["stages"]
    assert ("scenario-map", "host-cpu") in [(stage["stage"], stage["device"]) for stage in stages]

    capsys.readouterr()
    unknown = ["--scenario", "partial_heat_sink_loss", "--vary", "flow_fraction=0.5,1", "--backend", "numpy"]
    assert main([*where, "scenario-map", *selected, *unknown]) == 1
    assert "sets 'flow_fraction'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--vary", "flow_fraction"],
        ["--vary", "flow_fraction=1,2", "--samples", "1000"],
        ["--vary", "flow_fraction=1,2", "--limit", "power=1"],
        ["--vary", "flow_fraction=1,2", "--limit", f"{FUEL}=hot"],
        ["--vary", "flow_fraction=1,2", "--limit", f"{FUEL}=nan"],
        ["--vary", "severity=-1,1"],
        ["--vary", "flow_fraction=1,2", "--backend", "numpy", "--devices", "2"],
    ],
)
def test_command_refuses_bad_arguments_before_making_a_bundle(tmp_path: Path, arguments: list[str]) -> None:
    from thorium_reactor.cli import main

    with pytest.raises(SystemExit) as error:
        main(["--repo-root", str(tmp_path), "scenario-map", "immersed_pool_reference", *arguments])
    assert error.value.code == 2
    assert not (tmp_path / "results").exists()
