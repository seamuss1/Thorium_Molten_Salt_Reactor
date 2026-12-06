from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as scipy_sparse

from thorium_reactor.benchmark_evidence import _json_safe
from thorium_reactor.chemistry import (
    build_chemistry_assumptions,
    build_steady_state_chemistry_summary,
    corrosion_index_from_state,
)
from thorium_reactor.config import load_case_config
from thorium_reactor.depletion.chain import (
    DepletionChain,
    DepletionNuclide,
    DepletionReaction,
    load_openmc_xml_chain,
)
from thorium_reactor.depletion.matrix import build_depletion_matrix, step_depletion
from thorium_reactor.flow import primary_system
from thorium_reactor.flow.properties import darcy_friction_factor
from thorium_reactor.neutronics.workflows import run_case
from thorium_reactor.paths import case_config_path, create_result_bundle, write_npz_with_sidecars
from thorium_reactor.physics_core import (
    _darcy_friction_factor as physics_core_darcy_friction_factor,
)
from thorium_reactor.physics_core import (
    _flow_reversal_screen,
    _heat_exchanger_fv_summary,
)
from thorium_reactor.precursors import estimate_external_loop_residence_time
from thorium_reactor.reporting.plots import _format_value, _write_bar_chart_svg
from thorium_reactor.sidecar_schemas import validate_bundle_sidecars, validate_npz_schema
from thorium_reactor.transient import _build_transient_baseline
from thorium_reactor.transport.rzdg import RZStructuredMesh, TransportFieldSpec, solve_transport_fields
from thorium_reactor.uncertainty.sweep import _write_uncertainty_plots

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_estimate_external_loop_residence_time_deducts_active_core_and_falls_back() -> None:
    summary = {
        "primary_system": {
            "primary_volumetric_flow_m3_s": 0.5,
            "inventory": {"fuel_salt": {"total_m3": 5.0}},
            "loop_segments": [{"id": "hot_leg", "length_m": 2.0, "inner_diameter_m": 1.0, "volumetric_flow_m3_s": 0.5}],
        },
        "flow": {"reduced_order": {"active_flow": {"total_salt_volume_cm3": 1_000_000.0}}},
    }
    direct = estimate_external_loop_residence_time(summary, core_residence_time_s=2.0)
    assert direct["residence_time_s"] == pytest.approx(8.0)
    assert direct["basis"] == "fuel_salt_inventory_minus_active_core_volume_over_primary_flow"

    # When total inventory does not exceed active core volume, fall back to loop segments.
    segmented_summary = {
        "primary_system": {
            "volumetric_flow_m3_s": 0.5,
            "inventory": {"fuel_salt": {"total_m3": 1.0}},
            "loop_segments": [
                {"id": "hot_leg", "length_m": 4.0, "inner_diameter_m": 0.5, "volumetric_flow_m3_s": 0.25}
            ],
        },
        "flow": {"reduced_order": {"active_flow": {"total_salt_volume_cm3": 1_000_000.0}}},
    }
    expected_pipe_time = (math.pi * 0.25**2 * 4.0) / 0.25
    segmented = estimate_external_loop_residence_time(segmented_summary, core_residence_time_s=2.0)
    assert segmented["residence_time_s"] == pytest.approx(expected_pipe_time)
    assert segmented["basis"] == "primary_system_pipe_segment_volume_over_local_flow"

    # When neither inventory nor pipe geometry is available, scale active core residence time.
    scaled = estimate_external_loop_residence_time(
        {},
        core_residence_time_s=1.5,
        fallback_scale=8.0,
        fallback_floor_s=5.0,
    )
    assert scaled["residence_time_s"] == pytest.approx(12.0)
    assert scaled["basis"] == "core_residence_time_scaled_fallback"


@pytest.mark.parametrize("case_name", ["immersed_pool_reference", "flagship_grid_msr"])
def test_transient_baseline_matches_physics_core_loop_residence_for_msr_cases(tmp_path: Path, case_name: str) -> None:
    config = load_case_config(case_config_path(REPO_ROOT, case_name))
    bundle = create_result_bundle(tmp_path, case_name, run_id="parity-check")
    summary = run_case(config, bundle, solver_enabled=False, repo_root=REPO_ROOT)

    baseline = _build_transient_baseline(config, summary)
    physics_loop_tau = summary["physics_core"]["precursor_transport"]["loop_residence_time_s"]

    assert baseline["loop_residence_basis"] == "fuel_salt_inventory_minus_active_core_volume_over_primary_flow"
    assert baseline["loop_residence_time_s"] == pytest.approx(physics_loop_tau, rel=1e-6)


def test_heat_exchanger_fv_summary_matches_counterflow_lmtd_and_cr_unity() -> None:
    # Target counterflow duty Q = 100 MW with C_h = 2.0 MW/K and C_c = 2.5 MW/K (C_r = 0.8).
    u_w_m2k = 1200.0
    t_h_in = 700.0
    t_c_in = 500.0
    duty_w = 100.0e6
    c_h = 1000.0 * 2000.0
    c_c = 1250.0 * 2000.0
    t_h_out = t_h_in - duty_w / c_h
    t_c_out = t_c_in + duty_w / c_c
    dt1 = t_h_in - t_c_out
    dt2 = t_h_out - t_c_in
    lmtd = (dt1 - dt2) / math.log(dt1 / dt2)
    area_m2 = duty_w / (u_w_m2k * lmtd)

    config = SimpleNamespace(reactor={})
    summary = {
        "primary_system": {
            "primary_mass_flow_kg_s": 1000.0,
            "salt_properties": {"cp_j_kgk": 2000.0},
            "heat_exchanger": {
                "required_area_m2": area_m2,
                "effective_u_w_m2k": u_w_m2k,
                "primary_inlet_mixed_temp_c": t_h_in,
                "secondary_inlet_temp_c": t_c_in,
                "secondary_mass_flow_kg_s": 1250.0,
                "secondary_hx_side": {"properties": {"cp_j_kgk": 2000.0}},
            },
        }
    }
    hx = _heat_exchanger_fv_summary(
        config,
        summary,
        mass_flow_kg_s=1000.0,
        cp_j_kgk=2000.0,
        hot_leg_temp_c=t_h_in,
        cold_leg_temp_c=t_h_out,
    )
    assert hx["capacity_ratio"] == pytest.approx(0.8, rel=1e-6)
    assert hx["estimated_rejected_power_mw"] == pytest.approx(100.0, rel=1e-4)

    # Balanced counterflow limit C_r = 1.0 uses effectiveness = NTU / (1 + NTU).
    summary_cr1 = {
        "primary_system": {
            "primary_mass_flow_kg_s": 1000.0,
            "salt_properties": {"cp_j_kgk": 2000.0},
            "heat_exchanger": {
                "required_area_m2": area_m2,
                "effective_u_w_m2k": u_w_m2k,
                "primary_inlet_mixed_temp_c": t_h_in,
                "secondary_inlet_temp_c": t_c_in,
                "secondary_mass_flow_kg_s": 1000.0,
                "secondary_hx_side": {"properties": {"cp_j_kgk": 2000.0}},
            },
        }
    }
    hx_cr1 = _heat_exchanger_fv_summary(
        config,
        summary_cr1,
        mass_flow_kg_s=1000.0,
        cp_j_kgk=2000.0,
        hot_leg_temp_c=t_h_in,
        cold_leg_temp_c=t_h_out,
    )
    expected_ntu = area_m2 * u_w_m2k / c_h
    assert hx_cr1["capacity_ratio"] == pytest.approx(1.0, rel=1e-6)
    assert hx_cr1["effectiveness"] == pytest.approx(expected_ntu / (1.0 + expected_ntu), rel=1e-5)


def test_flow_reversal_screen_scales_margin_quadratically_with_pump_speed() -> None:
    screen = _flow_reversal_screen(
        pump_curve={"shutoff_head_m": 25.0, "runout_flow_m3_s": 2.0},
        nominal_flow_m3_s=1.0,
        density_kg_m3=2000.0,
        resistive_pressure_pa=50_000.0,
        buoyancy_pressure_pa=0.0,
    )
    nominal_margin = float(screen[0]["margin_kpa"])
    assert nominal_margin > 0.0
    for row in screen:
        alpha = float(row["pump_speed_fraction"])
        assert float(row["margin_kpa"]) == pytest.approx(nominal_margin * (alpha**2), abs=1e-3)


def test_darcy_friction_factor_is_single_canonical_implementation() -> None:
    assert physics_core_darcy_friction_factor is darcy_friction_factor
    assert primary_system._darcy_friction_factor is darcy_friction_factor


def test_sparse_depletion_scales_to_1500_nuclides_and_conserves_closed_chain() -> None:
    count = 1500
    nuclides = []
    for index in range(count):
        target = f"N{(index + 1) % count}"
        if index % 2 == 0:
            nuclides.append(
                DepletionNuclide(
                    name=f"N{index}",
                    half_life_s=1000.0,
                    decay_modes=(DepletionReaction(reaction_type="decay", target=target, branching_ratio=1.0),),
                )
            )
        else:
            nuclides.append(
                DepletionNuclide(
                    name=f"N{index}",
                    reactions=(
                        DepletionReaction(
                            reaction_type="(n,gamma)",
                            target=target,
                            branching_ratio=1.0,
                            default_rate_per_s=1.0e-4,
                        ),
                    ),
                )
            )
    chain = DepletionChain(
        name="closed_ring_1500",
        source="synthetic",
        source_format="yaml",
        nuclides=tuple(nuclides),
    )
    built = build_depletion_matrix(chain)
    assert built.backend == "scipy_sparse_expm_multiply"
    assert built.shape == (count, count)
    assert scipy_sparse.isspmatrix_csr(built.matrix)
    assert scipy_sparse.isspmatrix_csr(built.augmented_matrix)

    initial = np.linspace(1.0e18, 2.0e18, count, dtype=float)
    stepped = step_depletion(built, initial, dt_s=60.0)
    assert np.all(stepped >= 0.0)
    assert float(np.sum(stepped)) == pytest.approx(float(np.sum(initial)), rel=1e-11)


def test_openmc_xml_loader_guards_against_cyclic_fission_yield_parents(tmp_path: Path) -> None:
    xml_path = tmp_path / "cyclic_chain.xml"
    xml_path.write_text(
        """<depletion_chain name="cyclic_test">
  <nuclide name="U235" half_life="2.22e16">
    <neutron_fission_yields parent="Pu239"/>
  </nuclide>
  <nuclide name="Pu239" half_life="7.60e11">
    <neutron_fission_yields parent="U235"/>
  </nuclide>
</depletion_chain>
""",
        encoding="utf-8",
    )
    chain = load_openmc_xml_chain(xml_path)
    assert chain.nuclide_names == ["U235", "Pu239"]


def test_rz_transport_vectorized_radial_axial_diffusion_decay_and_acceptance() -> None:
    mesh = RZStructuredMesh(
        radial_edges_m=np.linspace(0.0, 0.2, 9),
        axial_edges_m=np.linspace(0.0, 0.4, 13),
    )
    spec = TransportFieldSpec(
        name="precursor_1",
        group_set="delayed_neutron",
        decay_constant_s=0.1,
        yield_fraction=1.0,
    )
    initial = np.zeros((1, mesh.axial_cells, mesh.radial_cells), dtype=float)
    initial[0, 5:8, 0:2] = 100.0

    result = solve_transport_fields(
        mesh,
        [spec],
        duration_s=0.5,
        time_step_s=0.05,
        velocity_z_m_s=0.0,
        diffusion_coefficient_m2_s=2.0e-3,
        cleanup_rate_s=0.0,
        initial_fields=initial,
    )
    assert result.summary["numerical_acceptance"]["status"] == "accepted"
    assert float(result.summary["conservation_residual"]) < 1.0e-10
    assert np.all(result.field_values >= 0.0)
    assert float(np.max(result.field_values)) < float(np.max(initial))
    assert float(result.field_values[0, 6, 3]) > 0.0
    assert float(result.field_values[0, 3, 0]) > 0.0


def test_write_npz_with_sidecars_and_validators(tmp_path: Path) -> None:
    npz_path = tmp_path / "depletion_matrix.npz"
    arrays = {
        "data": np.array([1.0, -1.0], dtype=float),
        "indices": np.array([0, 1], dtype=np.int64),
    }
    schema = {
        "schema_version": 1,
        "artifact": "depletion_matrix.npz",
        "model": "native_sparse_bateman_depletion_matrix_v1",
        "arrays": {
            "data": {"shape": [2], "dtype": "float64", "units": "1/s", "description": "values"},
            "indices": {"shape": [2], "dtype": "int64", "units": "index", "description": "column indices"},
        },
    }
    write_npz_with_sidecars(npz_path, arrays, schema, title="Test NPZ", notes=["Note 1"])

    assert npz_path.exists()
    assert npz_path.with_suffix(".schema.json").exists()
    assert npz_path.with_suffix(".summary.md").exists()
    assert list(tmp_path.glob("*.tmp")) == []
    with np.load(npz_path) as loaded:
        assert np.allclose(loaded["data"], arrays["data"])
    validated = validate_npz_schema(json.loads(npz_path.with_suffix(".schema.json").read_text(encoding="utf-8")))
    assert validated["artifact"] == "depletion_matrix.npz"


def test_sidecar_validators_accept_valid_and_reject_corrupt_transport_depletion(tmp_path: Path) -> None:
    transport_valid = {
        "status": "completed",
        "model": "native_rz_finite_volume_ssprk3_v2",
        "time_integration": "ssp_rk3",
        "spatial_discretization": "cell_average_finite_volume_first_order_upwind",
        "numerical_acceptance": {"status": "accepted", "balance_tolerance": 1.0e-8},
        "conservation_residual": 1.0e-12,
        "fields": [{"name": "group_1"}],
    }
    depletion_valid = {
        "status": "completed",
        "model": "native_sparse_bateman_depletion_matrix_v1",
        "backend": "scipy_sparse_expm_multiply",
        "chain_format": "yaml",
        "chain_name": "test_chain",
        "isotope_count": 3,
        "zone_count": 1,
        "steps": 4,
        "atom_balance_status": "closed_chain",
        "atom_balance_residual": 1.0e-14,
    }
    npz_schema = {
        "schema_version": 2,
        "artifact": "transport_solution.npz",
        "model": "native_rz_finite_volume_ssprk3_v2",
        "arrays": {
            "field_values": {"shape": [1, 4, 4], "dtype": "float64", "units": "1/m3", "description": "cell averages"}
        },
    }
    (tmp_path / "transport_summary.json").write_text(json.dumps(transport_valid), encoding="utf-8")
    (tmp_path / "depletion_summary.json").write_text(json.dumps(depletion_valid), encoding="utf-8")
    (tmp_path / "transport_solution.schema.json").write_text(json.dumps(npz_schema), encoding="utf-8")
    assert validate_bundle_sidecars(tmp_path) == []

    transport_bad = dict(transport_valid)
    transport_bad["numerical_acceptance"] = {"status": "failed", "balance_tolerance": 1.0e-8}
    depletion_bad = dict(depletion_valid)
    depletion_bad["atom_balance_residual"] = -1.0
    (tmp_path / "transport_summary.json").write_text(json.dumps(transport_bad), encoding="utf-8")
    (tmp_path / "depletion_summary.json").write_text(json.dumps(depletion_bad), encoding="utf-8")
    errors = validate_bundle_sidecars(tmp_path)
    assert any("transport_summary.json" in err and "numerical_acceptance.status" in err for err in errors)
    assert any("depletion_summary.json" in err and "atom_balance_residual" in err for err in errors)


def test_uncertainty_plots_write_portable_v2_manifest_and_pass_validation(tmp_path: Path) -> None:
    bundle = create_result_bundle(tmp_path, "test_case", run_id="uq-manifest")
    budget = {
        "observables": {
            "keff": {
                "nominal": 1.012,
                "target": 1.010,
                "input_interval": {"p02_5": 1.005, "p50": 1.012, "p97_5": 1.019},
            }
        },
        "dominant_contributors": [
            {"parameter_id": "fuel_density", "ranking_score_pcm": 145.0},
            {"parameter_id": "graphite_density", "ranking_score_pcm": 62.0},
        ],
    }
    resolved = _write_uncertainty_plots(bundle, budget)
    assert set(resolved) == {"uncertainty_keff_interval", "uncertainty_tornado"}

    manifest = json.loads((bundle.root / "plots_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["figures"]["uncertainty_keff_interval"]["path"] == "plots/uncertainty_keff_interval.svg"
    assert manifest["figures"]["uncertainty_tornado"]["path"] == "plots/uncertainty_tornado.svg"
    assert validate_bundle_sidecars(bundle.root) == []


def test_benchmark_evidence_json_safe_handles_numpy_nonfinite_scalars() -> None:
    assert _json_safe(np.float32("nan")) is None
    assert _json_safe(np.float64("inf")) is None
    assert _json_safe(np.float64("-inf")) is None
    assert _json_safe(np.float32(1.25)) == pytest.approx(1.25)


def test_chemistry_summary_and_corrosion_risk_regimes() -> None:
    low_config = SimpleNamespace(
        data={
            "chemistry": {
                "target_redox_state_ev": -0.03,
                "initial_redox_state_ev": -0.04,
                "oxidant_ingress_fraction_per_day": 1.0e-5,
            }
        }
    )
    assumptions = build_chemistry_assumptions(low_config)
    assert assumptions["initial_redox_state_ev"] == pytest.approx(-0.04)
    low_summary = build_steady_state_chemistry_summary(
        low_config,
        fuel_salt_volume_m3=4.0,
        bulk_temperature_c=650.0,
        cleanup_turnover_days=14.0,
    )
    assert low_summary["corrosion_risk"] == "low"

    moderate_index = corrosion_index_from_state(
        redox_state_ev=0.05,
        target_redox_state_ev=-0.03,
        impurity_fraction=1.0e-4,
        corrosion_acceleration_per_ev=4.0,
    )
    assert 1.25 <= moderate_index < 1.8

    high_config = SimpleNamespace(
        data={
            "chemistry": {
                "target_redox_state_ev": -0.05,
                "initial_redox_state_ev": 0.25,
                "corrosion_acceleration_per_ev": 5.0,
            }
        }
    )
    high_summary = build_steady_state_chemistry_summary(
        high_config,
        fuel_salt_volume_m3=4.0,
        bulk_temperature_c=650.0,
        cleanup_turnover_days=14.0,
    )
    assert high_summary["corrosion_risk"] == "high"


def test_bar_chart_svg_normalizes_negative_zero_and_avoids_right_edge_clip(tmp_path: Path) -> None:
    assert _format_value(-0.0) == "0.0000"
    svg_path = tmp_path / "cost_waterfall.svg"
    _write_bar_chart_svg(
        {"tax_credit_adjustment": -0.0, "total_capitalized_cost": 4.977},
        svg_path,
        title="capital cost breakdown",
    )
    svg = svg_path.read_text(encoding="utf-8")
    assert "-0.0000" not in svg
    assert ">0.0000<" in svg
    assert 'text-anchor="end"' in svg
    assert "rotate(-28 " in svg
