"""Lightweight fail-closed schema validation for machine-readable sidecars.

Bundles carry provenance, artifact status, stage manifests, readiness, claims,
and figure metadata as JSON sidecars. These validators catch corrupted or
structurally invalid payloads before reports or QA make decisions from them.
Errors always identify the artifact path and the offending field.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

SUPPORTED_ARTIFACT_STATUS_VERSIONS = {1}
SUPPORTED_STAGE_MANIFEST_VERSIONS = {1}
SUPPORTED_PROVENANCE_VERSIONS = {1}
SUPPORTED_FIGURE_CATALOG_VERSIONS = {1, 2}


class SidecarValidationError(ValueError):
    def __init__(self, artifact: str, field: str, message: str) -> None:
        self.artifact = artifact
        self.field = field
        super().__init__(f"{artifact}: field '{field}' {message}")


def validate_artifact_status(payload: Any, *, artifact: str = "artifact_status.json") -> dict[str, Any]:
    data = _require_mapping(payload, artifact, "<root>")
    _require_version(data, artifact, SUPPORTED_ARTIFACT_STATUS_VERSIONS)
    for field in ("case_name", "run_id", "updated_utc"):
        _require_str(data, artifact, field)
    groups = _require_mapping(data.get("groups"), artifact, "groups")
    for name, group in groups.items():
        group_map = _require_mapping(group, artifact, f"groups.{name}")
        _require_str(group_map, artifact, f"groups.{name}.state", value=group_map.get("state"))
        if not isinstance(group_map.get("artifacts"), list):
            raise SidecarValidationError(artifact, f"groups.{name}.artifacts", "must be a list")
        for field in ("blockers", "warnings"):
            if not isinstance(group_map.get(field, []), list):
                raise SidecarValidationError(artifact, f"groups.{name}.{field}", "must be a list")
    for field in ("blockers", "warnings"):
        if field in data and not isinstance(data[field], list):
            raise SidecarValidationError(artifact, field, "must be a list")
    return data


def validate_stage_manifest(payload: Any, *, artifact: str = "stage_manifest.json") -> dict[str, Any]:
    data = _require_mapping(payload, artifact, "<root>")
    _require_version(data, artifact, SUPPORTED_STAGE_MANIFEST_VERSIONS)
    for field in ("case_name", "run_id"):
        _require_str(data, artifact, field)
    stages = data.get("stages")
    if not isinstance(stages, list):
        raise SidecarValidationError(artifact, "stages", "must be a list")
    for index, stage in enumerate(stages):
        stage_map = _require_mapping(stage, artifact, f"stages[{index}]")
        for field in ("stage", "status", "started_utc", "ended_utc"):
            _require_str(stage_map, artifact, f"stages[{index}].{field}", value=stage_map.get(field))
        if not isinstance(stage_map.get("sequence"), int):
            raise SidecarValidationError(artifact, f"stages[{index}].sequence", "must be an integer")
        if not isinstance(stage_map.get("command"), list):
            raise SidecarValidationError(artifact, f"stages[{index}].command", "must be a list")
        if not isinstance(stage_map.get("output_artifacts", []), list):
            raise SidecarValidationError(artifact, f"stages[{index}].output_artifacts", "must be a list")
    return data


def validate_provenance(payload: Any, *, artifact: str = "provenance.json") -> dict[str, Any]:
    data = _require_mapping(payload, artifact, "<root>")
    _require_version(data, artifact, SUPPORTED_PROVENANCE_VERSIONS)
    for field in ("case_name", "run_id", "created_utc"):
        _require_str(data, artifact, field)
    # input_snapshots / git / runtime are optional for legacy bundles but must
    # be mappings when present.
    for field in ("input_snapshots", "git", "runtime"):
        if field in data and data[field] is not None and not isinstance(data[field], dict):
            raise SidecarValidationError(artifact, field, "must be a mapping when present")
    return data


def validate_design_readiness(payload: Any, *, artifact: str = "design_readiness.json") -> dict[str, Any]:
    data = _require_mapping(payload, artifact, "<root>")
    _require_str(data, artifact, "status")
    if not isinstance(data.get("severe_finding_count"), int):
        raise SidecarValidationError(artifact, "severe_finding_count", "must be an integer")
    findings = data.get("findings")
    if not isinstance(findings, list):
        raise SidecarValidationError(artifact, "findings", "must be a list")
    for index, finding in enumerate(findings):
        finding_map = _require_mapping(finding, artifact, f"findings[{index}]")
        for field in ("metric", "severity", "basis", "evidence_artifact"):
            _require_str(finding_map, artifact, f"findings[{index}].{field}", value=finding_map.get(field))
    if not isinstance(data.get("commercial_or_build_candidate_language_allowed"), bool):
        raise SidecarValidationError(artifact, "commercial_or_build_candidate_language_allowed", "must be a boolean")
    return data


def validate_result_claims(payload: Any, *, artifact: str = "result_claims.json") -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        raise SidecarValidationError(artifact, "<root>", "must be a list of claims")
    for index, claim in enumerate(payload):
        claim_map = _require_mapping(claim, artifact, f"[{index}]")
        for field in ("claim", "status", "evidence_artifact", "evidence_tier"):
            _require_str(claim_map, artifact, f"[{index}].{field}", value=claim_map.get(field))
    return payload


def validate_figure_catalog(payload: Any, *, artifact: str = "plots_manifest.json") -> dict[str, Any]:
    data = _require_mapping(payload, artifact, "<root>")
    version = data.get("schema_version")
    figures = data.get("figures")
    if version is None and figures is None:
        # Legacy flat {plot_id: path} manifests remain readable.
        for plot_id, value in data.items():
            if not isinstance(value, str):
                raise SidecarValidationError(artifact, str(plot_id), "legacy manifest entries must be path strings")
        return data
    if version not in SUPPORTED_FIGURE_CATALOG_VERSIONS:
        raise SidecarValidationError(artifact, "schema_version", f"unsupported version {version!r}")
    figures_map = _require_mapping(figures, artifact, "figures")
    for plot_id, entry in figures_map.items():
        entry_map = _require_mapping(entry, artifact, f"figures.{plot_id}")
        for field in ("path", "title", "caption", "quality_status", "status"):
            _require_str(entry_map, artifact, f"figures.{plot_id}.{field}", value=entry_map.get(field))
    return data


def validate_transient_sensitivity(payload: Any, *, artifact: str = "transient_sensitivity.json") -> dict[str, Any]:
    """Validate a sensitivity analysis: attributed, healthy, and with an index behind every claim."""
    data = _require_mapping(payload, artifact, "<root>")
    for field in ("case", "model", "backend"):
        _require_str(data, artifact, field, value=data.get(field))
    report = _require_mapping(data.get("backend_report"), artifact, "backend_report")
    if report.get("selected") != data.get("backend"):
        raise SidecarValidationError(artifact, "backend", "disagrees with backend_report.selected")
    checks = _require_mapping(data.get("numerical_checks"), artifact, "numerical_checks")
    if checks.get("status") != "ok" or not all(checks.get("checks", {}).values()):
        raise SidecarValidationError(artifact, "numerical_checks.status", f"is {checks.get('status')!r}")
    design = _require_mapping(data.get("design"), artifact, "design")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise SidecarValidationError(artifact, "cases", "must be a non-empty list")
    parameters = [str(item.get("name")) for item in data.get("parameters", []) if isinstance(item, dict)]
    if not parameters:
        raise SidecarValidationError(artifact, "parameters", "must list the sampled inputs")
    trajectories = design.get("trajectories")
    if (
        not isinstance(trajectories, int)
        or trajectories < 1
        or trajectories
        != len(cases) * (design.get("replicates") or 0) * (design.get("trajectories_per_replicate") or 0)
    ):
        raise SidecarValidationError(artifact, "design.trajectories", "disagrees with the cases and replicates run")
    for number, case in enumerate(cases):
        outcomes = _require_mapping(_require_mapping(case, artifact, "cases").get("outcomes"), artifact, "outcomes")
        if not outcomes:
            raise SidecarValidationError(artifact, f"cases[{number}].outcomes", "must not be empty")
        for name, outcome in outcomes.items():
            field = f"cases[{number}].outcomes.{name}"
            entry = _require_mapping(outcome, artifact, field)
            if entry.get("status") not in ("resolved", "constant"):
                raise SidecarValidationError(artifact, f"{field}.status", "must be 'resolved' or 'constant'")
            if entry["status"] == "resolved":
                for index in ("first_order", "total_effect"):
                    shares = _require_mapping(entry.get(index), artifact, f"{field}.{index}")
                    for parameter in parameters:
                        share = _require_mapping(shares.get(parameter), artifact, f"{field}.{index}.{parameter}")
                        for part in ("estimate", "ci95"):
                            value = share.get(part)
                            if not isinstance(value, (int, float)) or not math.isfinite(value):
                                raise SidecarValidationError(
                                    artifact, f"{field}.{index}.{parameter}.{part}", "must be a finite number"
                                )
    return data


def validate_transport_convergence(payload: Any, *, artifact: str = "transport_convergence.json") -> dict[str, Any]:
    """Validate a grid-convergence study: every level solved, and every output accounted for."""
    data = _require_mapping(payload, artifact, "<root>")
    if data.get("status") != "completed":
        raise SidecarValidationError(artifact, "status", f"is {data.get('status')!r}; expected 'completed'")
    levels = data.get("levels")
    if not isinstance(levels, list) or len(levels) < 3:
        raise SidecarValidationError(artifact, "levels", "must list at least three meshes")
    factors = []
    for index, level in enumerate(levels):
        record = _require_mapping(level, artifact, f"levels[{index}]")
        if record.get("status") != "completed":
            raise SidecarValidationError(artifact, f"levels[{index}].status", f"is {record.get('status')!r}")
        factors.append(
            _require_finite_number(record.get("refinement_factor"), artifact, f"levels[{index}]", positive=True)
        )
    if factors != sorted(set(factors)):
        raise SidecarValidationError(artifact, "levels", "must run from the coarsest mesh to the finest")
    fields = data.get("fields")
    if not isinstance(fields, list) or not fields:
        raise SidecarValidationError(artifact, "fields", "must be a non-empty list")
    records = [
        record
        for group in (_require_mapping(data.get("totals"), artifact, "totals"), *fields)
        for record in _require_mapping(group, artifact, "fields").values()
        if isinstance(record, dict)
    ]
    found = [record.get("status") for record in records]
    if data.get("output_count") != len(records):
        raise SidecarValidationError(artifact, "output_count", f"is not the {len(records)} outputs recorded")
    if data.get("outputs_by_status") != {status: found.count(status) for status in found}:
        raise SidecarValidationError(artifact, "outputs_by_status", "disagrees with the outputs recorded")
    fractions = [record["gci_fraction"] for record in records if record.get("gci_fraction") is not None]
    for fraction in fractions:
        _require_finite_number(fraction, artifact, "gci_fraction", non_negative=True)
    if data.get("outputs_with_gci_fraction") != len(fractions):
        raise SidecarValidationError(artifact, "outputs_with_gci_fraction", f"is not {len(fractions)}")
    if data.get("largest_gci_fraction") != max(fractions, default=None):
        raise SidecarValidationError(artifact, "largest_gci_fraction", "is not the largest of the outputs recorded")
    return data


def validate_scenario_map(payload: Any, *, artifact: str = "scenario_map.json") -> dict[str, Any]:
    """Validate a scenario map: attributed, healthy, and with a value at every point it claims."""
    data = _require_mapping(payload, artifact, "<root>")
    for field in ("case", "model", "backend"):
        _require_str(data, artifact, field, value=data.get(field))
    report = _require_mapping(data.get("backend_report"), artifact, "backend_report")
    if report.get("selected") != data.get("backend"):
        raise SidecarValidationError(artifact, "backend", "disagrees with backend_report.selected")
    checks = _require_mapping(data.get("numerical_checks"), artifact, "numerical_checks")
    if checks.get("status") != "ok":
        raise SidecarValidationError(artifact, "numerical_checks.status", f"is {checks.get('status')!r}")
    axes = data.get("axes")
    if not isinstance(axes, list) or not axes:
        raise SidecarValidationError(artifact, "axes", "must be a non-empty list")
    shape = [len(_require_mapping(axis, artifact, "axes").get("values") or []) for axis in axes]
    if math.prod(shape) != data.get("points") or not data.get("points"):
        raise SidecarValidationError(artifact, "points", "disagrees with the axes")
    outcomes = _require_mapping(data.get("outcomes"), artifact, "outcomes")
    if not outcomes:
        raise SidecarValidationError(artifact, "outcomes", "must not be empty")
    for name, outcome in outcomes.items():
        entry = _require_mapping(outcome, artifact, f"outcomes.{name}")
        grids = {
            **{label: entry.get(label) for label in ("mean", "minimum", "maximum")},
            **_require_mapping(entry.get("quantiles"), artifact, f"outcomes.{name}"),
        }
        if "limit" in entry or "probability_above_limit" in entry:
            _require_finite_number(entry.get("limit"), artifact, f"outcomes.{name}.limit")
            if not _is_finite_grid(entry.get("probability_above_limit"), shape, low=0.0, high=1.0):
                raise SidecarValidationError(
                    artifact, f"outcomes.{name}.probability_above_limit", f"must be from 0 to 1 and shaped {shape}"
                )
        for label, grid in grids.items():
            if not _is_finite_grid(grid, shape):
                raise SidecarValidationError(artifact, f"outcomes.{name}.{label}", f"must be finite and shaped {shape}")
    return data


def _is_finite_grid(grid: Any, shape: list[int], *, low: float = -math.inf, high: float = math.inf) -> bool:
    if not shape:
        return isinstance(grid, (int, float)) and math.isfinite(grid) and low <= grid <= high
    return (
        isinstance(grid, list)
        and len(grid) == shape[0]
        and all(_is_finite_grid(row, shape[1:], low=low, high=high) for row in grid)
    )


def validate_transient_sweep(payload: Any, *, artifact: str = "transient_sweep.json") -> dict[str, Any]:
    """Validate the accelerated ensemble artifact.

    The sweep is the one artifact whose numbers depend on which device produced
    them, so the checks here are about attribution as much as shape: a bundle
    must not be able to claim a backend it did not run, or record a numerical
    status of "failed" alongside published metrics.
    """
    data = _require_mapping(payload, artifact, "<root>")
    for field in ("case", "model", "backend"):
        _require_str(data, artifact, field, value=data.get(field))
    for field in ("samples", "seed"):
        value = data.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise SidecarValidationError(artifact, field, "must be a non-negative integer")

    report = _require_mapping(data.get("backend_report"), artifact, "backend_report")
    for field in ("requested", "selected"):
        _require_str(report, artifact, f"backend_report.{field}", value=report.get(field))
    if report.get("selected") != data.get("backend"):
        raise SidecarValidationError(
            artifact,
            "backend",
            f"backend {data.get('backend')!r} disagrees with backend_report.selected {report.get('selected')!r}",
        )
    if not isinstance(report.get("available"), bool):
        raise SidecarValidationError(artifact, "backend_report.available", "must be a boolean")
    if report.get("available") and not isinstance(report.get("details"), dict):
        raise SidecarValidationError(
            artifact, "backend_report.details", "must describe the device when the backend is available"
        )

    checks = _require_mapping(data.get("numerical_checks"), artifact, "numerical_checks")
    status = checks.get("status")
    if status != "ok":
        raise SidecarValidationError(
            artifact,
            "numerical_checks.status",
            f"is {status!r}; a bundle must not publish sweep metrics that failed their own numerical checks",
        )

    metrics = _require_mapping(data.get("metrics"), artifact, "metrics")
    if metrics.get("samples") != data.get("samples"):
        raise SidecarValidationError(artifact, "metrics.samples", "disagrees with the recorded sample count")
    history = data.get("history")
    if not isinstance(history, list) or not history:
        raise SidecarValidationError(artifact, "history", "must be a non-empty list of recorded time steps")
    return data


def validate_transport_summary(payload: Any, *, artifact: str = "transport_summary.json") -> dict[str, Any]:
    """Validate serialized R-Z finite-volume transport summary metadata and numerical acceptance."""
    data = _require_mapping(payload, artifact, "<root>")
    for field in ("model", "time_integration", "spatial_discretization"):
        _require_str(data, artifact, field)
    if data.get("status") != "completed":
        raise SidecarValidationError(artifact, "status", f"is {data.get('status')!r}; expected 'completed'")
    acceptance = _require_mapping(data.get("numerical_acceptance"), artifact, "numerical_acceptance")
    if acceptance.get("status") != "accepted":
        raise SidecarValidationError(
            artifact,
            "numerical_acceptance.status",
            f"is {acceptance.get('status')!r}; a bundle must not publish unaccepted transport solutions",
        )
    tolerance = _require_finite_number(
        acceptance.get("balance_tolerance"),
        artifact,
        "numerical_acceptance.balance_tolerance",
        positive=True,
    )
    residual = _require_finite_number(
        data.get("conservation_residual"),
        artifact,
        "conservation_residual",
        non_negative=True,
    )
    if residual > tolerance:
        raise SidecarValidationError(
            artifact,
            "conservation_residual",
            f"{residual} exceeds balance_tolerance {tolerance}",
        )
    fields = data.get("fields")
    if not isinstance(fields, list) or not fields:
        raise SidecarValidationError(artifact, "fields", "must be a non-empty list")
    return data


def validate_depletion_summary(payload: Any, *, artifact: str = "depletion_summary.json") -> dict[str, Any]:
    """Validate serialized Bateman depletion summary metadata and closed-chain conservation fields."""
    data = _require_mapping(payload, artifact, "<root>")
    for field in ("model", "backend", "chain_format", "chain_name", "atom_balance_status"):
        _require_str(data, artifact, field)
    if data.get("status") != "completed":
        raise SidecarValidationError(artifact, "status", f"is {data.get('status')!r}; expected 'completed'")
    for field in ("isotope_count", "zone_count", "steps"):
        _require_positive_int(data, artifact, field)
    if data.get("atom_balance_status") == "closed_chain":
        _require_finite_number(
            data.get("atom_balance_residual"),
            artifact,
            "atom_balance_residual",
            non_negative=True,
        )
    return data


def validate_npz_schema(payload: Any, *, artifact: str = "npz.schema.json") -> dict[str, Any]:
    """Validate schema metadata accompanying compressed NPZ simulation archives."""
    data = _require_mapping(payload, artifact, "<root>")
    _require_positive_int(data, artifact, "schema_version")
    for field in ("artifact", "model"):
        _require_str(data, artifact, field)
    arrays = _require_mapping(data.get("arrays"), artifact, "arrays")
    if not arrays:
        raise SidecarValidationError(artifact, "arrays", "must be a non-empty mapping")
    for name, spec in arrays.items():
        spec_map = _require_mapping(spec, artifact, f"arrays.{name}")
        shape = spec_map.get("shape")
        if not isinstance(shape, list) or not all(
            isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
        ):
            raise SidecarValidationError(artifact, f"arrays.{name}.shape", "must be a list of non-negative integers")
        for field in ("dtype", "units", "description"):
            _require_str(spec_map, artifact, f"arrays.{name}.{field}", value=spec_map.get(field))
    return data


_SIDECAR_VALIDATORS = {
    "artifact_status.json": validate_artifact_status,
    "stage_manifest.json": validate_stage_manifest,
    "provenance.json": validate_provenance,
    "design_readiness.json": validate_design_readiness,
    "result_claims.json": validate_result_claims,
    "plots_manifest.json": validate_figure_catalog,
    "transient_sweep.json": validate_transient_sweep,
    "transient_sensitivity.json": validate_transient_sensitivity,
    "scenario_map.json": validate_scenario_map,
    "transport_summary.json": validate_transport_summary,
    "transport_convergence.json": validate_transport_convergence,
    "depletion_summary.json": validate_depletion_summary,
    "transport_solution.schema.json": validate_npz_schema,
    "depletion_matrix.schema.json": validate_npz_schema,
}


def validate_bundle_sidecars(bundle_dir: Path) -> list[str]:
    """Validate every recognized sidecar present in a bundle.

    Returns a list of human-readable errors; an empty list means every present
    sidecar parsed and validated. Missing sidecars are not errors here - the
    evidence gate and QA decide what absence means.
    """
    errors: list[str] = []
    for name, validator in _SIDECAR_VALIDATORS.items():
        path = Path(bundle_dir) / name
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: not readable as JSON ({exc}).")
            continue
        try:
            validator(payload, artifact=name)
        except SidecarValidationError as exc:
            errors.append(str(exc))
        except (TypeError, ValueError, AttributeError, LookupError) as exc:
            # A value of a type no validator expects must not hide the other sidecars.
            errors.append(f"{name}: malformed ({type(exc).__name__}: {exc}).")
    return errors


def _require_mapping(value: Any, artifact: str, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SidecarValidationError(artifact, field, "must be a mapping")
    return value


def _require_str(data: dict[str, Any], artifact: str, field: str, *, value: Any = None) -> str:
    resolved = value if value is not None else data.get(field.split(".")[-1])
    if not isinstance(resolved, str) or not resolved:
        raise SidecarValidationError(artifact, field, "must be a non-empty string")
    return resolved


def _require_version(data: dict[str, Any], artifact: str, supported: set[int]) -> int:
    version = data.get("schema_version")
    if version not in supported:
        raise SidecarValidationError(artifact, "schema_version", f"unsupported version {version!r}")
    return version


def _require_positive_int(data: dict[str, Any], artifact: str, field: str) -> int:
    value = data.get(field)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise SidecarValidationError(artifact, field, "must be a positive integer")
    return value


def _require_finite_number(
    value: Any,
    artifact: str,
    field: str,
    *,
    non_negative: bool = False,
    positive: bool = False,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise SidecarValidationError(artifact, field, "must be a finite number")
    number = float(value)
    if positive and number <= 0.0:
        raise SidecarValidationError(artifact, field, "must be positive")
    if non_negative and number < 0.0:
        raise SidecarValidationError(artifact, field, "must be non-negative")
    return number
