"""Grid-convergence study of the R-Z transport solver.

A problem is solved on meshes that are each twice as fine as the one before, and
every output of interest gets an observed order of accuracy, a Richardson
extrapolation and the Grid Convergence Index of its finest value, after
P. J. Roache, *Verification and Validation in Computational Science and
Engineering* (1998).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
from typing import Any

from thorium_reactor.transport.rzdg import TransportResult, check_transport_case_fits, solve_transport_case

CONVERGENCE_ARTIFACT = "transport_convergence.json"
REFINEMENT_RATIO = 2
#: Order of first-order upwinding, the least accurate part of the scheme.
FORMAL_ORDER = 1.0
#: Roache's factor for an order observed on three or more grids.
GCI_SAFETY_FACTOR = 1.25
MINIMUM_LEVELS = 3
#: An observed order this close to the formal one counts as asymptotic.
ASYMPTOTIC_ORDER_BAND = 0.1
#: A change below this fraction of an output's scale is taken for rounding. The
#: solver's backends agree on these outputs to about 1e-14 of it, so an order
#: taken from larger changes is good to at least two digits.
ROUNDING_FRACTION = 1.0e-11

OUTPUTS = ("final_inventory", "outlet_integral")

SCOPE_NOTE = (
    "The time step is refined with the cells: by the same factor where the case sets a step within the stability "
    "limit, otherwise through the CFL limit of each mesh. The orders and indices therefore cover the space and time "
    "discretization together, not either alone. Where decay dominates the CFL limit, the step shrinks less than the "
    "cells, and time error that stays the same from level to level is not seen; the levels list their steps. Nothing "
    "here covers the error of the model itself."
)


def grid_convergence(
    values: Sequence[float], *, scale: float = 0.0, formal_order: float = FORMAL_ORDER
) -> dict[str, Any]:
    """Assess one output computed on successively doubled meshes, coarsest first.

    ``scale`` is the size of the quantities the output is computed from, against
    which rounding is judged; the largest value itself is used if that is larger.

    ``status`` is ``monotone`` if the changes shrink with one sign, which is the
    only case with an order. Otherwise ``reason`` says why there is none.
    """
    if len(values) < MINIMUM_LEVELS:
        raise ValueError(f"A grid-convergence study needs at least {MINIMUM_LEVELS} levels, not {len(values)}.")
    values = [float(value) for value in values]
    record: dict[str, Any] = {
        "values": [value if math.isfinite(value) else None for value in values],
        "status": "monotone",
        "observed_order": None,
        "observed_orders": [],
        "extrapolated_value": None,
        "gci_absolute": None,
        "gci_fraction": None,
        "asymptotic_range": None,
        "reason": None,
    }
    if not all(math.isfinite(value) for value in values):
        return record | {"status": "not_finite", "reason": "At least one level did not give a finite value."}

    rounding = ROUNDING_FRACTION * max(scale, *map(abs, values))
    changes = [coarse - fine for coarse, fine in pairwise(values)]
    record["observed_orders"] = [_observed_order(before, after, rounding) for before, after in pairwise(changes)]
    before, last = changes[-2:]
    if abs(last) <= rounding:
        return record | {
            "status": "converged_to_rounding",
            "reason": "The last refinement changed the value by no more than rounding, so there is no order to observe.",
        }
    if abs(before) > rounding and before * last < 0.0:
        return record | {
            "status": "oscillatory",
            "reason": "The last two changes have opposite signs, so no order can be taken from them.",
        }
    order = record["observed_orders"][-1]
    if order is None:
        return record | {
            "status": "not_converging",
            "reason": "The changes from level to level do not shrink, so no order can be taken from them.",
        }
    # Roache's index grows as the order falls. Capping the order keeps an output
    # that happens to converge faster than the scheme from looking better than it is.
    uncertainty = GCI_SAFETY_FACTOR * abs(last) / (REFINEMENT_RATIO ** min(order, formal_order) - 1.0)
    # Two triplets of grids where there are enough: an order that is right by
    # accident on one is rarely right on the next.
    recent = record["observed_orders"][-2:]
    asymptotic = all(value is not None and abs(value - formal_order) <= ASYMPTOTIC_ORDER_BAND for value in recent)
    return record | {
        "observed_order": order,
        "extrapolated_value": values[-1] - last / (REFINEMENT_RATIO**order - 1.0),
        "gci_absolute": uncertainty,
        # A finest value within rounding of zero has no meaningful relative index.
        "gci_fraction": uncertainty / abs(values[-1]) if abs(values[-1]) > rounding else None,
        "asymptotic_range": asymptotic,
        "reason": None if asymptotic else "The observed order is not the formal one, so the index is only indicative.",
    }


def _observed_order(before: float, after: float, rounding: float) -> float | None:
    """The order behind two successive changes, or None if they do not define one."""
    if min(abs(before), abs(after)) <= rounding or before * after <= 0.0:
        return None
    order = math.log(abs(before) / abs(after), REFINEMENT_RATIO)
    # Changes that hardly shrink would extrapolate to values without meaning.
    return order if order >= 0.1 else None


def study_transport_convergence(
    solve: Callable[[int], TransportResult], *, levels: int = MINIMUM_LEVELS, refine: int = 1
) -> dict[str, Any]:
    """Solve at refinement factors ``refine``, ``2 refine``, ``4 refine``... and compare.

    ``solve`` takes a refinement factor. It must divide the size of the cells by it
    and refine the time step along with them.

    ``largest_gci_fraction`` covers only the ``outputs_with_gci_fraction`` outputs
    that have a relative index; ``outputs_by_status`` tells what became of the rest.
    """
    if isinstance(levels, bool) or not isinstance(levels, int) or levels < MINIMUM_LEVELS:
        raise ValueError(f"A grid-convergence study needs an integer number of levels from {MINIMUM_LEVELS}.")
    summaries = []
    for factor in _refinement_factors(levels, refine):
        # The fields of a level can take gigabytes; only its summary is kept.
        summaries.append((factor, solve(factor).summary))

    finest = summaries[-1][1]
    fields = []
    for index, field in enumerate(finest["fields"]):
        history = [summary["fields"][index] for _, summary in summaries]
        fields.append({"name": field["name"], "group_set": field["group_set"], **_assess(history)})
    totals = _assess([summary for _, summary in summaries])
    records = [record[output] for record in (totals, *fields) for output in OUTPUTS]
    fractions = [record["gci_fraction"] for record in records if record["gci_fraction"] is not None]
    accepted = all(summary["status"] == "completed" for _, summary in summaries)
    return {
        "status": "completed" if accepted else "failed",
        "model": finest["model"],
        "method": "richardson_extrapolation_with_grid_convergence_index",
        "scope": "space_and_time_together",
        "scope_note": SCOPE_NOTE,
        "refinement_ratio": REFINEMENT_RATIO,
        "formal_order": FORMAL_ORDER,
        "gci_safety_factor": GCI_SAFETY_FACTOR,
        "gci_order": "observed order, but no more than the formal order",
        "asymptotic_criterion": (
            f"observed order within {ASYMPTOTIC_ORDER_BAND} of the formal order "
            + ("on the last two triplets of levels" if levels > MINIMUM_LEVELS else "on the only triplet of levels")
        ),
        "levels": [_level_record(factor, summary) for factor, summary in summaries],
        "totals": totals,
        "fields": fields,
        "output_count": len(records),
        "outputs_by_status": {
            status: sum(record["status"] == status for record in records)
            for status in sorted({record["status"] for record in records})
        },
        "outputs_in_asymptotic_range": sum(record["asymptotic_range"] is True for record in records),
        "outputs_with_gci_fraction": len(fractions),
        "largest_gci_fraction": max(fractions, default=None),
    }


def run_transport_convergence_case(
    config: Any,
    bundle: Any,
    summary: dict[str, Any],
    *,
    levels: int = MINIMUM_LEVELS,
    refine: int = 1,
    backend: str = "auto",
    devices: int | str = "auto",
) -> dict[str, Any]:
    """Run the study for a case and record it in ``bundle``.

    ``refine`` is the refinement factor of the coarsest level. The fields
    themselves are not written; ``run_transport_case`` does that for one mesh.
    """

    def solve(factor: int) -> TransportResult:
        return solve_transport_case(config, summary, refine=factor, backend=backend, devices=devices)

    # The finest level is solved last, which is a bad time to learn that it does not fit.
    finest = _refinement_factors(levels, refine)[-1]
    check_transport_case_fits(config, refine=finest, backend=backend, devices=devices)
    study = study_transport_convergence(solve, levels=levels, refine=refine)
    bundle.write_json(CONVERGENCE_ARTIFACT, study)
    # The per-field records stay in the artifact.
    summary["transport_convergence"] = {key: value for key, value in study.items() if key != "fields"} | {
        "artifact": CONVERGENCE_ARTIFACT,
        # Coarse levels may have stayed on the CPU; the finest did most of the work.
        "device": study["levels"][-1]["device"],
    }
    bundle.write_json("summary.json", summary)
    return study


def _refinement_factors(levels: int, refine: int) -> list[int]:
    return [refine * REFINEMENT_RATIO**level for level in range(levels)]


def _assess(history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scale = max(abs(float(record["initial_inventory"])) + abs(float(record["source_integral"])) for record in history)
    return {output: grid_convergence([record[output] for record in history], scale=scale) for output in OUTPUTS}


def _level_record(factor: int, summary: Mapping[str, Any]) -> dict[str, Any]:
    mesh = summary["mesh"]
    residual = float(summary["conservation_residual"])
    return {
        "refinement_factor": factor,
        "radial_cells": mesh["radial_cells"],
        "axial_cells": mesh["axial_cells"],
        "elements": summary["backend_report"]["elements"],
        "effective_time_step_s": summary["effective_time_step_s"],
        "step_count": summary["step_count"],
        "status": summary["status"],
        "conservation_residual": residual if math.isfinite(residual) else None,
        "backend": summary["backend"],
        "device": summary["device"],
    }
