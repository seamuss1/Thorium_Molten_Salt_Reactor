"""Grid-convergence study of the R-Z transport solver, against exact answers."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from thorium_reactor.accelerators import BackendUnavailable
from thorium_reactor.config import load_case_config
from thorium_reactor.paths import create_result_bundle
from thorium_reactor.sidecar_schemas import (
    SidecarValidationError,
    validate_bundle_sidecars,
    validate_transport_convergence,
)
from thorium_reactor.transport import (
    TransportFieldSpec,
    TransportResult,
    build_rz_mesh,
    convergence,
    grid_convergence,
    run_transport_convergence_case,
    rzdg,
    solve_transport_case,
    solve_transport_fields,
    study_transport_convergence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RADIUS_M, HEIGHT_M, VELOCITY_M_S, DURATION_S = 0.3, 0.9, 0.8, 2.0
AREA_M2 = math.pi * RADIUS_M**2
DECAY_CONSTANTS = (0.0, 0.7, 3.0)


# --------------------------------------------------------------------------
# one output
# --------------------------------------------------------------------------


@pytest.mark.parametrize("order", [0.5, 0.97, 1.0])
@pytest.mark.parametrize("coefficient", [0.4, -0.4])
def test_recovers_a_known_power_law(order: float, coefficient: float) -> None:
    exact = 3.0
    values = [exact + coefficient * 0.5 ** (order * level) for level in range(4)]

    record = grid_convergence(values)

    assert record["status"] == "monotone"
    assert record["values"] == values
    assert record["observed_order"] == pytest.approx(order, abs=1.0e-9)
    assert record["observed_orders"] == pytest.approx([order, order], abs=1.0e-9)
    assert record["extrapolated_value"] == pytest.approx(exact, rel=1.0e-12)
    # For a pure power law the index is the safety factor times the true error.
    assert record["gci_absolute"] == pytest.approx(1.25 * abs(values[-1] - exact), rel=1.0e-9)
    assert record["gci_fraction"] == pytest.approx(record["gci_absolute"] / values[-1], rel=1.0e-12)
    assert record["asymptotic_range"] is (order >= 0.9)
    assert (record["reason"] is None) == record["asymptotic_range"]


def test_reproduces_the_published_example() -> None:
    """NPARC Alliance CFD Verification and Validation, "Examining Spatial (Grid) Convergence"."""
    record = grid_convergence([0.96178, 0.96854, 0.97050], formal_order=2.0)

    assert record["observed_order"] == pytest.approx(1.786170, abs=5.0e-7)
    assert record["extrapolated_value"] == pytest.approx(0.97130, abs=5.0e-6)
    assert 100.0 * record["gci_fraction"] == pytest.approx(0.103083, abs=5.0e-7)


def test_an_order_above_the_formal_one_does_not_shrink_the_index() -> None:
    values = [1.0 + 0.5 ** (3 * level) for level in range(3)]
    record = grid_convergence(values)

    assert record["observed_order"] == pytest.approx(3.0)
    assert record["gci_absolute"] == pytest.approx(1.25 * (values[1] - values[2]))
    assert record["asymptotic_range"] is False


def test_the_asymptotic_range_needs_every_recent_triplet() -> None:
    """The last three values alone look first-order; the triplet before shows that this is luck."""
    values = [9.0, 8.0, 4.0, 2.0]

    assert grid_convergence(values[1:])["asymptotic_range"] is True
    assert grid_convergence(values)["asymptotic_range"] is False


@pytest.mark.parametrize(
    ("values", "scale", "status"),
    [
        ([1.0, 1.2, 1.1], 0.0, "oscillatory"),
        ([1.0, 1.1, 1.3], 0.0, "not_converging"),
        ([1.0, 1.1, 1.2], 0.0, "not_converging"),
        ([1.0, 1.1, 1.1999], 0.0, "not_converging"),
        ([1.0, 1.0, 1.1], 0.0, "not_converging"),
        ([1.0, 1.1, 1.1], 0.0, "converged_to_rounding"),
        ([0.0, 0.0, 0.0], 0.0, "converged_to_rounding"),
        ([1.0, 1.0 + 4.0e-15, 1.0 + 1.0e-15], 0.0, "converged_to_rounding"),
        ([1.0e-9, 3.0e-9, 4.0e-9], 1.0e4, "converged_to_rounding"),
        ([1.0, math.nan, 1.0], 0.0, "not_finite"),
        ([1.0, 1.0, math.inf], 0.0, "not_finite"),
    ],
)
def test_outputs_without_an_order_say_why(values: list[float], scale: float, status: str) -> None:
    record = grid_convergence(values, scale=scale)

    assert record["status"] == status
    assert record["reason"]
    for key in ("observed_order", "extrapolated_value", "gci_absolute", "gci_fraction", "asymptotic_range"):
        assert record[key] is None
    json.dumps(record, allow_nan=False)


def test_a_finest_value_of_zero_has_no_relative_index() -> None:
    record = grid_convergence([3.0, 1.0, 0.0])

    assert record["status"] == "monotone"
    assert record["gci_absolute"] == pytest.approx(1.25)
    assert record["gci_fraction"] is None
    json.dumps(record, allow_nan=False)


def test_a_finest_value_within_rounding_of_zero_has_no_relative_index() -> None:
    """Dividing by it gives a number without meaning, or an infinity that JSON cannot hold."""
    for finest in (1.0e-310, 1.0e-12):
        record = grid_convergence([3.0, 1.0, finest])
        assert record["status"] == "monotone"
        assert record["gci_absolute"] == pytest.approx(1.25)
        assert record["gci_fraction"] is None
        json.dumps(record, allow_nan=False)
    assert grid_convergence([3.0, 1.0, 1.0e-10])["gci_fraction"] == pytest.approx(1.25e10)
    assert grid_convergence([3.0, 1.0, 1.0e-10], scale=100.0)["gci_fraction"] is None


def test_a_change_from_almost_nothing_is_not_convergence() -> None:
    record = grid_convergence([5.0e-324, 0.0, -2.0])

    assert record["status"] == "not_converging"
    assert record["observed_orders"] == [None]


def test_two_levels_are_not_enough() -> None:
    with pytest.raises(ValueError, match="at least 3 levels"):
        grid_convergence([1.0, 1.1])


# --------------------------------------------------------------------------
# a problem with an exact solution
# --------------------------------------------------------------------------


def _solve_uniform_source(refine: int, *, velocity: float = VELOCITY_M_S, floor: float = 0.0) -> TransportResult:
    """A uniform unit source and decay in plug flow that starts out clean."""
    mesh = build_rz_mesh(radial_cells=2 * refine, axial_cells=16 * refine, radius_m=RADIUS_M, height_m=HEIGHT_M)
    specs = [TransportFieldSpec(f"decay_{decay}", "test", decay, 1.0) for decay in DECAY_CONSTANTS]
    return solve_transport_fields(
        mesh,
        specs,
        duration_s=DURATION_S,
        time_step_s=0.02 / refine,
        velocity_z_m_s=velocity,
        source_density=np.ones((len(specs), mesh.axial_cells, mesh.radial_cells)),
        positivity_floor=floor,
        backend="numpy",
    )


def _exact(decay: float) -> dict[str, float]:
    """Follow the salt: after a time t it carries (1 - exp(-decay t)) / decay, up to the transit time."""
    transit = HEIGHT_M / VELOCITY_M_S
    assert transit < DURATION_S
    if decay == 0.0:
        inventory = VELOCITY_M_S * transit**2 / 2.0
        outlet = VELOCITY_M_S * (transit**2 / 2.0 + (DURATION_S - transit) * transit)
    else:
        kept = math.exp(-decay * transit)
        saturated = (transit - (1.0 - kept) / decay) / decay
        inventory = VELOCITY_M_S * saturated
        outlet = VELOCITY_M_S * (saturated + (DURATION_S - transit) * (1.0 - kept) / decay)
    return {"final_inventory": AREA_M2 * inventory, "outlet_integral": AREA_M2 * outlet}


@pytest.fixture(scope="module")
def uniform_source_study() -> dict[str, Any]:
    return study_transport_convergence(_solve_uniform_source, levels=4)


def test_study_observes_first_order_convergence_to_the_exact_solution(uniform_source_study) -> None:
    study = uniform_source_study

    assert study["status"] == "completed"
    for field, decay in zip(study["fields"], DECAY_CONSTANTS, strict=True):
        for output, exact in _exact(decay).items():
            record = field[output]
            error = abs(record["values"][-1] - exact)
            assert record["status"] == "monotone"
            assert record["observed_order"] == pytest.approx(1.0, abs=0.05)
            assert record["asymptotic_range"] is True
            # The index is meant to bound the error, without being far larger than it.
            assert error <= record["gci_absolute"] <= 2.0 * error
            assert abs(record["extrapolated_value"] - exact) <= 0.05 * error
    assert study["output_count"] == study["outputs_in_asymptotic_range"] == 2 * (len(DECAY_CONSTANTS) + 1)
    assert study["outputs_by_status"] == {"monotone": study["output_count"]}


def test_study_totals_are_those_of_the_fields(uniform_source_study) -> None:
    for output in convergence.OUTPUTS:
        columns = [field[output]["values"] for field in uniform_source_study["fields"]]
        assert uniform_source_study["totals"][output]["values"] == pytest.approx(np.sum(columns, axis=0), rel=1.0e-13)
    indices = [
        record[output]["gci_fraction"]
        for record in (uniform_source_study["totals"], *uniform_source_study["fields"])
        for output in convergence.OUTPUTS
    ]
    assert uniform_source_study["largest_gci_fraction"] == max(indices)
    assert uniform_source_study["outputs_with_gci_fraction"] == len(indices)


def test_study_records_that_the_time_step_shrinks_with_the_cells(uniform_source_study) -> None:
    levels = uniform_source_study["levels"]

    assert [level["refinement_factor"] for level in levels] == [1, 2, 4, 8]
    assert [(level["radial_cells"], level["axial_cells"]) for level in levels] == [(2, 16), (4, 32), (8, 64), (16, 128)]
    assert [level["effective_time_step_s"] for level in levels] == [0.02, 0.01, 0.005, 0.0025]
    assert uniform_source_study["scope"] == "space_and_time_together"
    assert "time discretization together" in uniform_source_study["scope_note"]
    assert "last two triplets" in uniform_source_study["asymptotic_criterion"]


def test_without_flow_only_the_time_step_leaves_an_error() -> None:
    """Nothing leaves, a uniform source fills every mesh alike, and RK3 integrates a constant exactly."""
    study = study_transport_convergence(lambda refine: _solve_uniform_source(refine, velocity=0.0))
    inert, *decaying = study["fields"]

    assert study["status"] == "completed"
    for record in (inert["final_inventory"], *(field["outlet_integral"] for field in study["fields"])):
        assert record["status"] == "converged_to_rounding"
        assert record["observed_order"] is None
    assert inert["outlet_integral"]["values"] == [0.0, 0.0, 0.0]
    for field in decaying:
        assert field["final_inventory"]["observed_order"] == pytest.approx(3.0, abs=0.05)
        assert field["final_inventory"]["asymptotic_range"] is False
    assert study["outputs_by_status"] == {"converged_to_rounding": 5, "monotone": 3}
    # The largest index speaks for these three only.
    assert study["outputs_with_gci_fraction"] == 3
    json.dumps(study, allow_nan=False)


def test_a_level_that_fails_acceptance_fails_the_study() -> None:
    """A floor that binds adds inventory, which the solver does not accept."""
    study = study_transport_convergence(lambda refine: _solve_uniform_source(refine, floor=0.2 if refine == 2 else 0.0))

    assert study["status"] == "failed"
    assert [level["status"] for level in study["levels"]] == ["completed", "failed", "completed"]


def test_a_level_that_blows_up_leaves_valid_json() -> None:
    def solve(refine: int) -> TransportResult:
        result = _solve_uniform_source(refine)
        if refine == 4:
            result.summary.update(status="failed", conservation_residual=math.nan, final_inventory=math.nan)
            result.summary["fields"][1].update(final_inventory=math.nan, outlet_integral=math.inf)
        return result

    study = study_transport_convergence(solve)

    json.dumps(study, allow_nan=False)
    assert study["status"] == "failed"
    assert study["levels"][-1]["conservation_residual"] is None
    assert study["totals"]["final_inventory"]["status"] == "not_finite"
    assert study["outputs_by_status"] == {"monotone": 5, "not_finite": 3}


@pytest.mark.parametrize("handled", ["initial_inventory", "source_integral"])
def test_rounding_is_judged_by_the_inventory_a_field_handled(handled: str) -> None:
    """What is left of a field may be so little that its changes are the rounding of what went through."""
    left = {1: 1.0e-13, 2: 3.0e-13, 4: 4.0e-13}
    other = {"initial_inventory": "source_integral", "source_integral": "initial_inventory"}[handled]

    def solve(refine: int) -> TransportResult:
        result = _solve_uniform_source(refine)
        result.summary["fields"][1].update({"final_inventory": left[refine], handled: 1.0, other: 0.0})
        return result

    record = study_transport_convergence(solve)["fields"][1]["final_inventory"]

    assert record["values"] == list(left.values())
    assert record["status"] == "converged_to_rounding"
    # On their own, the same values look like first-order convergence.
    assert grid_convergence(record["values"])["asymptotic_range"] is True


def test_a_vanishing_finest_value_leaves_the_study_valid_json() -> None:
    left = {1: 3.0, 2: 1.0, 4: 1.0e-310}

    def solve(refine: int) -> TransportResult:
        result = _solve_uniform_source(refine)
        result.summary["fields"][1].update(final_inventory=left[refine])
        return result

    study = study_transport_convergence(solve)

    json.dumps(study, allow_nan=False)
    assert study["outputs_by_status"] == {"monotone": study["output_count"]}
    assert study["outputs_with_gci_fraction"] == study["output_count"] - 1
    assert math.isfinite(study["largest_gci_fraction"])


@pytest.mark.parametrize("levels", [2, 0, 3.0, True, "3"])
def test_invalid_level_counts_are_refused(levels: Any) -> None:
    with pytest.raises(ValueError, match="number of levels"):
        study_transport_convergence(_solve_uniform_source, levels=levels)


# --------------------------------------------------------------------------
# a case
# --------------------------------------------------------------------------


def _pool_case():
    repo_root = Path(__file__).resolve().parents[1]
    config = load_case_config(repo_root / "configs" / "cases" / "immersed_pool_reference" / "case.yaml")
    config.data["transport_solver"] = {
        "radial_cells": 2,
        "axial_cells": 8,
        "duration_s": 2.0,
        "velocity_z_m_s": 0.3,
        "diffusion_coefficient_m2_s": 1.0e-5,
    }
    return config


def test_case_study_is_written_to_the_bundle(tmp_path) -> None:
    config = _pool_case()
    bundle = create_result_bundle(tmp_path, config.name, "convergence")
    summary: dict[str, Any] = {"metrics": {"kept": 1.0}}

    study = run_transport_convergence_case(config, bundle, summary, levels=3, refine=2, backend="numpy")

    artifact = json.loads((bundle.root / "transport_convergence.json").read_text(encoding="utf-8"))
    persisted = json.loads((bundle.root / "summary.json").read_text(encoding="utf-8"))
    assert artifact == json.loads(json.dumps(study, allow_nan=False))
    section = persisted["transport_convergence"]
    assert section["artifact"] == "transport_convergence.json"
    assert section["totals"] == artifact["totals"]
    assert "fields" not in section
    assert persisted["metrics"] == {"kept": 1.0}
    assert [level["refinement_factor"] for level in artifact["levels"]] == [2, 4, 8]
    # Each level is what a run at that refinement gives.
    for position, factor in enumerate((2, 4, 8)):
        level = solve_transport_case(config, {}, refine=factor, backend="numpy").summary
        assert artifact["totals"]["outlet_integral"]["values"][position] == level["outlet_integral"]
        assert artifact["levels"][position]["step_count"] == level["step_count"]
    assert artifact["totals"]["final_inventory"]["observed_order"] == pytest.approx(1.0, abs=0.1)
    assert validate_bundle_sidecars(bundle.root) == []


def test_a_finest_level_that_does_not_fit_is_refused_before_any_is_solved(tmp_path, monkeypatch) -> None:
    config = _pool_case()
    bundle = create_result_bundle(tmp_path, config.name, "convergence-too-large")
    checked = []

    def plan(backend, devices, shape, positivity_floor):
        checked.append(shape)
        raise BackendUnavailable("does not fit")

    monkeypatch.setattr(rzdg, "_plan_devices", plan)
    monkeypatch.setattr(convergence, "solve_transport_case", lambda *args, **kwargs: pytest.fail("solved a level"))

    with pytest.raises(BackendUnavailable, match="does not fit"):
        run_transport_convergence_case(config, bundle, {}, levels=4)

    assert [shape[1:] for shape in checked] == [(8 * 8, 2 * 8)]
    assert not (bundle.root / "transport_convergence.json").exists()


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------


def _command_root(tmp_path: Path) -> list[str]:
    """A repository of its own whose pool case has a coarse transport mesh."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    shutil.copytree(REPO_ROOT / "benchmarks", tmp_path / "benchmarks")
    path = tmp_path / "configs" / "cases" / "immersed_pool_reference" / "case.yaml"
    case = yaml.safe_load(path.read_text(encoding="utf-8"))
    case["transport_solver"] = {"radial_cells": 3, "axial_cells": 6, "duration_s": 0.2, "velocity_z_m_s": 0.3}
    path.write_text(yaml.safe_dump(case), encoding="utf-8")
    return ["--repo-root", str(tmp_path)]


def test_command_runs_a_convergence_study(tmp_path: Path, capsys) -> None:
    from thorium_reactor.cli import main

    where, selected = _command_root(tmp_path), ["immersed_pool_reference", "--run-id", "c"]
    options = ["--convergence-levels", "3", "--refine", "2", "--backend", "numpy"]
    assert main([*where, "transport", *selected, *options]) == 0
    printed = capsys.readouterr().out
    assert "largest grid convergence index: " in printed
    assert main([*where, "report", *selected]) == 0
    assert main([*where, "verify-bundle", *selected]) == 0

    bundle = tmp_path / "results" / "immersed_pool_reference" / "c"
    study = json.loads((bundle / "transport_convergence.json").read_text(encoding="utf-8"))
    assert [level["refinement_factor"] for level in study["levels"]] == [2, 4, 8]
    assert f"over {study['outputs_with_gci_fraction']} outputs" in printed
    report = (bundle / "report.md").read_text(encoding="utf-8")
    assert "## Transport Grid Convergence" in report
    assert "| 8 | 24 x 48 |" in report
    stages = json.loads((bundle / "stage_manifest.json").read_text(encoding="utf-8"))["stages"]
    assert ("transport", "host-cpu") in [(stage["stage"], stage["device"]) for stage in stages]


def test_command_refines_a_single_solve(tmp_path: Path) -> None:
    from thorium_reactor.cli import main

    where, selected = _command_root(tmp_path), ["immersed_pool_reference", "--run-id", "r"]
    assert main([*where, "transport", *selected, "--refine", "3", "--backend", "numpy"]) == 0
    bundle = tmp_path / "results" / "immersed_pool_reference" / "r"
    summary = json.loads((bundle / "transport_summary.json").read_text(encoding="utf-8"))
    assert (summary["mesh"]["radial_cells"], summary["mesh"]["axial_cells"]) == (9, 18)
    assert summary["refinement"]["factor"] == 3


@pytest.mark.parametrize(
    "arguments",
    [
        ["--refine", "0"],
        ["--refine", "1.5"],
        ["--convergence-levels", "2"],
        ["--devices", "0"],
        ["--devices", "2", "--backend", "numpy"],
        ["--backend", "python"],
    ],
)
def test_command_refuses_bad_transport_arguments(tmp_path: Path, arguments: list[str]) -> None:
    from thorium_reactor.cli import main

    with pytest.raises(SystemExit) as error:
        main(["--repo-root", str(tmp_path), "transport", "immersed_pool_reference", *arguments])
    assert error.value.code == 2
    assert not (tmp_path / "results").exists()


def test_schema_rejects_a_study_that_misstates_itself() -> None:
    record = {"refinement_factor": 1, "status": "completed"}
    outputs = {
        "initial_inventory": {"status": "exact", "gci_fraction": None},
        "final_inventory": {"status": "monotone", "gci_fraction": 0.01},
    }
    study = {
        "status": "completed",
        "levels": [record, {**record, "refinement_factor": 2}, {**record, "refinement_factor": 4}],
        "totals": outputs,
        "fields": [{"name": "xenon", "group_set": "gas", **outputs}],
        "output_count": 4,
        "outputs_by_status": {"exact": 2, "monotone": 2},
        "largest_gci_fraction": 0.01,
        "outputs_with_gci_fraction": 2,
    }
    validate_transport_convergence(study)
    flat = {"final_inventory": {"status": "exact", "gci_fraction": None}}
    without = {"outputs_by_status": {"exact": 2}, "largest_gci_fraction": None, "outputs_with_gci_fraction": 0}
    validate_transport_convergence({**study, "totals": flat, "fields": [flat], "output_count": 2, **without})
    broken: list[tuple[dict[str, Any], str]] = [
        ({"status": "failed"}, "expected 'completed'"),
        ({"levels": [record, record, record]}, "coarsest"),
        ({"levels": [record]}, "at least three"),
        ({"fields": []}, "non-empty"),
        ({"totals": None}, "totals"),
        ({"output_count": 6}, "4 outputs"),
        ({"outputs_by_status": {"exact": "2", "monotone": 2}}, "disagrees"),
        ({"outputs_by_status": {"exact": 1, "monotone": 3}}, "disagrees"),
        ({"outputs_with_gci_fraction": 3}, "is not 2"),
        ({"largest_gci_fraction": None}, "not the largest"),
        ({"largest_gci_fraction": 1.0e-9}, "not the largest"),
    ]
    for change, message in broken:
        with pytest.raises(SidecarValidationError, match=message):
            validate_transport_convergence({**study, **change})


def test_a_damaged_sidecar_is_listed_and_does_not_hide_the_others(tmp_path: Path) -> None:
    (tmp_path / "transport_convergence.json").write_bytes(b'{"status": "\xff"}')
    (tmp_path / "scenario_map.json").write_text(
        json.dumps(
            {
                **dict.fromkeys(("case", "model", "backend"), "x"),
                "backend_report": {"selected": "x"},
                "numerical_checks": {"status": "ok"},
                "axes": [{"values": 3}],
            }
        ),
        encoding="utf-8",
    )
    errors = validate_bundle_sidecars(tmp_path)
    assert len(errors) == 2
    assert any("scenario_map.json: malformed (TypeError" in error for error in errors)
    assert any("transport_convergence.json: not readable" in error for error in errors)
