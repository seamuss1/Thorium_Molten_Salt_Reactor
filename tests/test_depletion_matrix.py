from __future__ import annotations

import dataclasses
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest

from thorium_reactor.config import load_case_config
from thorium_reactor.depletion import (
    DepletionChain,
    DepletionMatrixResult,
    DepletionNuclide,
    DepletionReaction,
    build_depletion_matrix,
    load_depletion_chain,
    run_depletion_case,
    step_depletion,
)
from thorium_reactor.depletion import matrix as matrix_module
from thorium_reactor.paths import create_result_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]
STEP_BACKENDS = (matrix_module.DENSE_PROPAGATOR_BACKEND, matrix_module.SPARSE_ACTION_BACKEND)


def _force_backend(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    monkeypatch.setattr(matrix_module, "_select_backend", lambda size, rate_norm: backend)


def _count_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    calls = dict.fromkeys(STEP_BACKENDS, 0)

    def counted(backend, function):
        def wrapper(*args):
            calls[backend] += 1
            return function(*args)

        return wrapper

    for backend, name in zip(STEP_BACKENDS, ("scipy_dense_expm", "scipy_expm_multiply"), strict=True):
        monkeypatch.setattr(matrix_module, name, counted(backend, getattr(matrix_module, name)))
    return calls


def _flagship_chain_matrix(zone_count: int) -> DepletionMatrixResult:
    chain = load_depletion_chain(REPO_ROOT / "resources" / "depletion" / "flagship_thorium_chain.yaml")
    zones = [f"zone_{index}" for index in range(zone_count)]
    return build_depletion_matrix(
        chain,
        zone_names=zones,
        feed_atoms_per_s={"zone_0": {"Th232": 2.0e13}},
        zone_transfers_per_s=[
            {"from": zone, "to": zones[(index + 1) % zone_count], "rate_per_s": 0.01 * (1 + index % 3)}
            for index, zone in enumerate(zones)
        ],
    )


def _bateman_inventory(rates: list[float], start_atoms: float, feed_atoms_per_s: float, time_s: float) -> list[float]:
    """Evaluate the closed-form solution of a linear chain fed at its head; the alternating sums need many digits."""
    with localcontext() as context:
        context.prec = 120
        exact = [Decimal(rate) for rate in rates]
        time = Decimal(time_s)
        inventory = []
        for last in range(len(exact)):
            production = math.prod(exact[:last], start=Decimal(1))
            total = Decimal(0)
            for index, rate in enumerate(exact[: last + 1]):
                others = [other - rate for position, other in enumerate(exact[: last + 1]) if position != index]
                survival = (-rate * time).exp()
                fed = (1 - survival) / rate if rate else time
                weight = Decimal(start_atoms) * survival + Decimal(feed_atoms_per_s) * fed
                total += weight / math.prod(others, start=Decimal(1))
            inventory.append(float(production * total))
        return inventory


def test_one_nuclide_decay_matches_analytic_solution() -> None:
    chain = DepletionChain(
        name="one_decay",
        source="test",
        source_format="memory",
        nuclides=(DepletionNuclide(name="A", half_life_s=10.0),),
    )
    matrix = build_depletion_matrix(chain)
    final = step_depletion(matrix, np.array([100.0]), 10.0)

    assert final[0] == pytest.approx(50.0, rel=1e-10)


def test_parent_daughter_bateman_solution_conserves_atoms() -> None:
    chain = DepletionChain(
        name="parent_daughter",
        source="test",
        source_format="memory",
        nuclides=(
            DepletionNuclide(
                name="A",
                half_life_s=10.0,
                decay_modes=(DepletionReaction("beta-", target="B"),),
            ),
            DepletionNuclide(name="B"),
        ),
    )
    matrix = build_depletion_matrix(chain)
    final = step_depletion(matrix, np.array([100.0, 0.0]), 10.0)

    assert final[0] == pytest.approx(50.0, rel=1e-10)
    assert final[1] == pytest.approx(50.0, rel=1e-10)
    assert final.sum() == pytest.approx(100.0, abs=1e-8)


def test_removal_feed_operator_preserves_equilibrium_inventory() -> None:
    chain = DepletionChain(
        name="feed_removal",
        source="test",
        source_format="memory",
        nuclides=(DepletionNuclide(name="Xe135"),),
    )
    matrix = build_depletion_matrix(
        chain,
        removal_rates_per_s={"Xe135": 0.1},
        feed_atoms_per_s={"Xe135": 10.0},
    )
    final = step_depletion(matrix, np.array([100.0]), 25.0)

    assert final[0] == pytest.approx(100.0, rel=1e-10)


def test_fission_yield_matrix_accounts_for_closed_tiny_chain() -> None:
    chain = DepletionChain(
        name="fission_yield",
        source="test",
        source_format="memory",
        nuclides=(
            DepletionNuclide(
                name="U233",
                reactions=(
                    DepletionReaction(
                        "fission",
                        default_rate_per_s=0.05,
                        fission_yields={"A": 0.6, "B": 0.4},
                    ),
                ),
            ),
            DepletionNuclide(name="A"),
            DepletionNuclide(name="B"),
        ),
    )
    matrix = build_depletion_matrix(chain)
    final = step_depletion(matrix, np.array([10.0, 0.0, 0.0]), 2.0)

    assert final.sum() == pytest.approx(10.0, abs=1e-8)
    assert final[1] > 0.0
    assert final[2] > 0.0


def test_openmc_xml_mini_chain_import(tmp_path) -> None:
    path = tmp_path / "mini_chain.xml"
    path.write_text(
        """
<depletion_chain name="mini">
  <nuclide name="A" half_life="10.0">
    <decay type="beta-" target="B" branching_ratio="1.0" />
  </nuclide>
  <nuclide name="B" />
</depletion_chain>
""".strip(),
        encoding="utf-8",
    )

    chain = load_depletion_chain(path, source_format="openmc")

    assert chain.source_format == "openmc_xml"
    assert chain.nuclide_names == ["A", "B"]
    assert math.isclose(chain.nuclides[0].half_life_s or 0.0, 10.0)


def test_openmc_xml_imports_neutron_fission_yield_blocks(tmp_path) -> None:
    path = tmp_path / "fission_chain.xml"
    path.write_text(
        """
<depletion_chain name="mini_fission">
  <nuclide name="U233" reactions="1">
    <reaction type="fission" rate_per_s="0.05" />
    <neutron_fission_yields>
      <energies>0.0253 500000.0</energies>
      <fission_yields energy="0.0253">
        <products>I135 Xe135</products>
        <data>0.063 0.002</data>
      </fission_yields>
      <fission_yields energy="500000.0">
        <products>I135 Xe135</products>
        <data>0.05 0.003</data>
      </fission_yields>
    </neutron_fission_yields>
  </nuclide>
  <nuclide name="I135" />
  <nuclide name="Xe135" />
</depletion_chain>
""".strip(),
        encoding="utf-8",
    )

    chain = load_depletion_chain(path, source_format="openmc")
    fission = chain.nuclides[0].reactions[0]

    assert fission.reaction_type == "fission"
    assert fission.fission_yields == {"I135": 0.063, "Xe135": 0.002}


def test_depletion_case_writes_native_artifacts(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config = load_case_config(repo_root / "configs" / "cases" / "immersed_pool_reference" / "case.yaml")
    config.data["depletion_solver"] = {
        "chain_path": "resources/depletion/tiny_thorium_chain.yaml",
        "steps": 1,
        "time_step_days": 0.01,
        "zones": ["core"],
    }
    bundle = create_result_bundle(tmp_path, config.name, "depletion-test")
    summary = {"metrics": {}}

    depletion = run_depletion_case(config, bundle, summary)

    assert depletion["status"] == "completed"
    assert depletion["isotope_count"] >= 3
    assert (bundle.root / "depletion_chain.json").exists()
    assert (bundle.root / "depletion_summary.json").exists()
    assert (bundle.root / "depletion_history.json").exists()
    assert (bundle.root / "depletion_matrix.npz").exists()
    assert (bundle.root / "depletion_matrix.schema.json").exists()
    assert (bundle.root / "depletion_matrix.summary.md").exists()
    assert depletion["atom_balance_basis"] in {"closed_chain_total_atoms_conserved", "not_applicable_open_system"}

    schema = json.loads((bundle.root / "depletion_matrix.schema.json").read_text(encoding="utf-8"))
    with np.load(bundle.root / "depletion_matrix.npz") as artifact:
        assert set(artifact.files) == set(schema["arrays"])
        assert schema["arrays"]["shape"]["shape"] == list(artifact["shape"].shape)
    human = (bundle.root / "depletion_matrix.summary.md").read_text(encoding="utf-8")
    assert "Flat inventory order is zone-major" in human
    assert "Closed-chain conservation" in human


def test_depletion_case_uses_chain_initial_atoms_when_material_is_absent(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    chain_path = tmp_path / "synthetic_chain.yaml"
    chain_path.write_text(
        """
name: synthetic_initial_inventory
nuclides:
  - name: Synthetic999
    initial_atoms: 123.0
""".strip(),
        encoding="utf-8",
    )
    config = load_case_config(repo_root / "configs" / "cases" / "immersed_pool_reference" / "case.yaml")
    config.data["depletion_solver"] = {
        "chain_path": str(chain_path),
        "steps": 1,
        "time_step_s": 1.0,
    }
    bundle = create_result_bundle(tmp_path, config.name, "depletion-initial-test")

    depletion = run_depletion_case(config, bundle, {"metrics": {}})
    history = json.loads((bundle.root / "depletion_history.json").read_text(encoding="utf-8"))

    assert depletion["initial_total_atoms"] == pytest.approx(123.0)
    assert history["records"][0]["zones"]["core"]["inventory_atoms"]["Synthetic999"] == pytest.approx(123.0)


def test_open_depletion_case_marks_atom_balance_not_applicable(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    chain_path = tmp_path / "feed_removal_chain.yaml"
    chain_path.write_text(
        """
name: feed_removal_open_system
nuclides:
  - name: Synthetic999
    initial_atoms: 100.0
""".strip(),
        encoding="utf-8",
    )
    config = load_case_config(repo_root / "configs" / "cases" / "immersed_pool_reference" / "case.yaml")
    config.data["depletion_solver"] = {
        "chain_path": str(chain_path),
        "steps": 1,
        "time_step_s": 10.0,
        "removal_rates_per_s": {"Synthetic999": 0.1},
        "feed_atoms_per_s": {"Synthetic999": 10.0},
    }
    bundle = create_result_bundle(tmp_path, config.name, "depletion-open-test")

    depletion = run_depletion_case(config, bundle, {"metrics": {}})

    assert depletion["final_total_atoms"] == pytest.approx(100.0)
    assert depletion["atom_balance_residual"] is None
    assert depletion["atom_balance_basis"] == "not_applicable_open_system"
    assert depletion["atom_balance_status"] == "open_system_sources_or_sinks_present"


# SciPy exponentiates triangular operators with separate code, so parents-first and daughters-first orders need their
# own coverage next to the mixed order of real cases.
@pytest.mark.parametrize(
    "order", [(0, 1, 2, 3, 4, 5, 6), (6, 5, 4, 3, 2, 1, 0), (3, 0, 6, 2, 5, 1, 4)], ids=["lower", "upper", "mixed"]
)
@pytest.mark.parametrize("backend", STEP_BACKENDS)
def test_stiff_fed_chain_matches_analytic_bateman_solution(monkeypatch, backend, order) -> None:
    half_lives = [1.0e9, 1.0e2, 3.0e6, 3.0e2, 2.0e4, 1.0e3, None]
    chain = DepletionChain(
        name="stiff_bateman",
        source="test",
        source_format="memory",
        nuclides=tuple(
            DepletionNuclide(
                name=f"N{index}",
                half_life_s=half_lives[index],
                decay_modes=(DepletionReaction("decay", target=f"N{index + 1}"),) if half_lives[index] else (),
            )
            for index in order
        ),
    )
    time_s = 259200.0
    # Exponentiating the operator without scaling this feed column gives errors of order one.
    feed_atoms_per_s = 2.0e18
    matrix = build_depletion_matrix(chain, feed_atoms_per_s={"N0": feed_atoms_per_s})
    start = np.zeros(len(order))
    start[order.index(0)] = 1.0e24
    rates = [math.log(2.0) / half_life if half_life else 0.0 for half_life in half_lives]
    expected = np.array(_bateman_inventory(rates, 1.0e24, feed_atoms_per_s, time_s))[list(order)]
    _force_backend(monkeypatch, backend)

    final = step_depletion(matrix, start, time_s)

    assert expected.max() / expected.min() > 1.0e7
    np.testing.assert_allclose(final, expected, rtol=1.0e-10, atol=0.0)


@pytest.mark.parametrize("time_s", [60.0, 3600.0, 86400.0])
def test_fed_long_lived_nuclide_listed_last_accumulates_at_the_feed_rate(time_s) -> None:
    chain = DepletionChain(
        name="daughters_first",
        source="test",
        source_format="memory",
        nuclides=(
            DepletionNuclide(name="O16"),
            DepletionNuclide(name="N16", half_life_s=7.13, decay_modes=(DepletionReaction("beta-", target="O16"),)),
            DepletionNuclide(name="U238", half_life_s=1.40996e17),
        ),
    )
    matrix = build_depletion_matrix(chain, feed_atoms_per_s={"U238": 2.0e13})

    final = step_depletion(matrix, np.array([0.0, 1.0e15, 0.0]), time_s)

    remaining = 1.0e15 * math.exp(-math.log(2.0) / 7.13 * time_s)
    decay_constant = math.log(2.0) / 1.40996e17
    fed = 2.0e13 * -math.expm1(-decay_constant * time_s) / decay_constant
    np.testing.assert_allclose(final, [1.0e15 - remaining, remaining, fed], rtol=1.0e-10, atol=0.0)


@pytest.mark.parametrize("time_s", [1200.0, 3600.0, 86400.0])
def test_adjacent_long_lived_nuclides_keep_their_accuracy_beside_a_stiff_pair(time_s) -> None:
    year_s = 365.25 * 86400.0
    pairs = {("U236", "Th232"): (2.342e7 * year_s, 1.405e10 * year_s), ("Br88", "Kr88"): (16.3, 10224.0)}
    start_atoms = {"U236": 1.0e24, "Br88": 1.0e18}
    nuclides = []
    expected: list[float] = []
    for (parent, daughter), half_lives in pairs.items():
        decay = (DepletionReaction("decay", target=daughter),)
        nuclides.append(DepletionNuclide(name=parent, half_life_s=half_lives[0], decay_modes=decay))
        nuclides.append(DepletionNuclide(name=daughter, half_life_s=half_lives[1]))
        rates = [math.log(2.0) / half_life for half_life in half_lives]
        expected.extend(_bateman_inventory(rates, start_atoms[parent], 0.0, time_s))
    chain = DepletionChain(name="parents_first", source="test", source_format="memory", nuclides=tuple(nuclides))
    matrix = build_depletion_matrix(chain)

    final = step_depletion(matrix, np.array([start_atoms.get(name, 0.0) for name in chain.nuclide_names]), time_s)

    np.testing.assert_allclose(final, expected, rtol=1.0e-12, atol=0.0)


def test_slow_removal_survives_fast_zone_exchange() -> None:
    chain = DepletionChain(
        name="exchange", source="test", source_format="memory", nuclides=(DepletionNuclide(name="Th232"),)
    )
    # Powers of two keep the diagonal, the sum of both rates, free of rounding, while its product with this time step
    # does round. That rounding, or squaring without a correction, costs about eight digits here.
    removal_per_s, exchange_per_s = 2.0**-20, 2.0**10
    time_s = 1.0e6 / 3.0
    matrix = build_depletion_matrix(
        chain,
        zone_names=("core", "loop"),
        removal_rates_per_s={"Th232": removal_per_s},
        zone_transfers_per_s=[
            {"from": "core", "to": "loop", "rate_per_s": exchange_per_s},
            {"from": "loop", "to": "core", "rate_per_s": exchange_per_s},
        ],
    )

    final = step_depletion(matrix, np.array([1.0e24, 0.0]), time_s)

    np.testing.assert_allclose(final, np.full(2, 0.5e24 * math.exp(-removal_per_s * time_s)), rtol=1.0e-12, atol=0.0)


def test_atom_multiplying_cycle_matches_closed_form_growth() -> None:
    rate = 0.01
    chain = DepletionChain(
        name="gain_cycle",
        source="test",
        source_format="memory",
        nuclides=(
            DepletionNuclide(
                name="A",
                reactions=(DepletionReaction("gain", target="B", branching_ratio=3.0, default_rate_per_s=rate),),
            ),
            DepletionNuclide(name="B", reactions=(DepletionReaction("return", target="A", default_rate_per_s=rate),)),
        ),
    )
    matrix = build_depletion_matrix(chain)

    final = step_depletion(matrix, np.array([1.0e10, 0.0]), 40.0 / rate)

    growth = 40.0 * math.sqrt(3.0)
    expected = [math.cosh(growth), math.sqrt(3.0) * math.sinh(growth)]
    np.testing.assert_allclose(final, 1.0e10 * math.exp(-40.0) * np.array(expected), rtol=1.0e-12, atol=0.0)


def test_dense_and_sparse_routes_agree_on_mid_size_system(monkeypatch) -> None:
    matrix = _flagship_chain_matrix(10)
    start = np.tile(np.geomspace(1.0e12, 1.0e24, 30), 10)
    results = {}
    for backend in STEP_BACKENDS:
        _force_backend(monkeypatch, backend)
        results[backend] = step_depletion(matrix, start, 2.0e4)
        assert matrix.backend == backend

    assert matrix.size == 300
    np.testing.assert_allclose(*results.values(), rtol=1.0e-10, atol=0.0)


def test_equal_steps_reuse_one_propagator_and_cache_stays_bounded(monkeypatch) -> None:
    calls = _count_calls(monkeypatch)
    dense = matrix_module.DENSE_PROPAGATOR_BACKEND
    matrix = _flagship_chain_matrix(3)
    inventory = np.full(matrix.size, 1.0e20)
    for _ in range(24):
        inventory = step_depletion(matrix, inventory, 3600.0)
    assert calls[dense] == 1

    step_depletion(matrix, inventory, 1800.0)
    step_depletion(matrix, inventory, 3600.0)
    assert calls[dense] == 2

    other = _flagship_chain_matrix(3)
    step_depletion(other, inventory, 3600.0)
    assert calls[dense] == 3

    for index in range(3 * matrix_module.PROPAGATOR_CACHE_LIMIT):
        step_depletion(matrix, inventory, 100.0 + index)
    assert len(matrix._propagators) == matrix_module.PROPAGATOR_CACHE_LIMIT


@pytest.mark.parametrize("backend", STEP_BACKENDS)
def test_replaced_matrix_or_feed_never_reuses_a_stale_operator(monkeypatch, backend) -> None:
    _force_backend(monkeypatch, backend)
    chain = DepletionChain(
        name="feed_removal",
        source="test",
        source_format="memory",
        nuclides=(DepletionNuclide(name="Xe135"),),
    )
    slow, fast = (
        build_depletion_matrix(chain, removal_rates_per_s={"Xe135": rate}, feed_atoms_per_s={"Xe135": 10.0})
        for rate in (0.1, 0.2)
    )
    start = np.array([50.0])

    def expected(rate: float, feed: float) -> float:
        return feed / rate + (50.0 - feed / rate) * math.exp(-rate * 5.0)

    assert step_depletion(slow, start, 5.0)[0] == pytest.approx(expected(0.1, 10.0), rel=1e-10)
    replaced = dataclasses.replace(slow, matrix=fast.matrix)
    assert step_depletion(replaced, start, 5.0)[0] == pytest.approx(expected(0.2, 10.0), rel=1e-10)
    slow.matrix = fast.matrix
    assert step_depletion(slow, start, 5.0)[0] == pytest.approx(expected(0.2, 10.0), rel=1e-10)
    slow.feed_vector = np.array([30.0])
    assert step_depletion(slow, start, 5.0)[0] == pytest.approx(expected(0.2, 30.0), rel=1e-10)
    slow.feed_vector[0] = 40.0
    assert step_depletion(slow, start, 5.0)[0] == pytest.approx(expected(0.2, 40.0), rel=1e-10)


@pytest.mark.parametrize(
    ("zone_count", "dt_s", "backend"),
    [
        (1, 1.0, matrix_module.DENSE_PROPAGATOR_BACKEND),
        (3, 2.0e4, matrix_module.DENSE_PROPAGATOR_BACKEND),
        (10, 1.0, matrix_module.SPARSE_ACTION_BACKEND),
        (10, 2.0e4, matrix_module.DENSE_PROPAGATOR_BACKEND),
    ],
)
def test_backend_label_names_the_method_that_ran(monkeypatch, zone_count, dt_s, backend) -> None:
    calls = _count_calls(monkeypatch)
    matrix = _flagship_chain_matrix(zone_count)

    step_depletion(matrix, np.full(matrix.size, 1.0e20), dt_s)

    assert matrix.backend == backend
    assert calls == {name: int(name == backend) for name in STEP_BACKENDS}


@pytest.mark.parametrize(
    ("time_step_s", "backend"),
    [(864.0, matrix_module.DENSE_PROPAGATOR_BACKEND), (0.0, matrix_module.ZERO_STEP_BACKEND)],
)
def test_depletion_artifacts_record_the_method_that_ran(tmp_path, time_step_s, backend) -> None:
    config = load_case_config(REPO_ROOT / "configs" / "cases" / "immersed_pool_reference" / "case.yaml")
    config.data["depletion_solver"] = {
        "chain_path": "resources/depletion/tiny_thorium_chain.yaml",
        "steps": 2,
        "time_step_s": time_step_s,
    }
    bundle = create_result_bundle(tmp_path, config.name, "depletion-backend-test")

    depletion = run_depletion_case(config, bundle, {"metrics": {}})

    assert depletion["backend"] == backend
    with np.load(bundle.root / "depletion_matrix.npz") as artifact:
        assert artifact["backend"].tolist() == [backend]
