# Result Bundles

`results/` is a runtime output directory. Git tracks only this README and `.gitkeep`; individual run bundles are ignored because they can contain generated plots, geometry meshes, solver outputs, and large intermediate files.

The stable contract is:

```text
results/<case>/<run_id>/
```

Every run bundle should be readable after the fact without consulting mutable case files.

## Input Integrity And Resume

Commands reading or extending an existing bundle load its case snapshot before
consulting the canonical case. A missing or invalid current case therefore does
not invalidate an archived run with a valid snapshot.

When `provenance.json` records SHA-256 hashes for case or benchmark snapshots,
loading, extending, and `verify-bundle` compare the current files with those
hashes. A changed or missing recorded snapshot fails; it is not silently recreated
or assigned a new hash. Legacy bundles without recorded hashes remain readable,
but have no historical hash verification.

Solver-backed uncertainty sweeps record a fingerprint of the case, benchmark,
uncertainty inputs, seed, sampler, and model. `--resume` rejects incompatible or
unverifiable fingerprints before replacing the sweep manifest. An unchanged sweep
may increase its sample count or change worker count. Each reused child must have
a completed finite result and matching saved inputs. Before rerunning a child,
its old result is invalidated; execution failure records a failed summary without
stale metrics. Older sweeps without fingerprints require a new run.

Explicit solver execution failures return nonzero CLI status for benchmarks.

## Bundle Lifecycle

| Command | Creates or extends | Typical files |
| --- | --- | --- |
| `build` | Creates a bundle | `case_snapshot.yaml`, `benchmark_snapshot.yaml`, `provenance.json`, `build_manifest.json`, `geometry_description.json`, `openmc/*.xml` when available |
| `run` | Creates a bundle | build outputs plus `summary.json`, `state_store.json`, `runtime_context.json`, `property_audit.json`, `metrics.csv`, `benchmark_residuals.json` |
| `validate` | Extends latest or selected bundle | `validation.json`, validation status used by reports and web |
| `report` | Extends latest or selected bundle | `report.md`, `plots/*.svg`, `plots_manifest.json` |
| `render` | Extends latest or selected bundle | `geometry/exports/*.png`, `*.svg`, `*.obj`, `*.stl`, `*.gltf`, `*_mesh_validation.json`, `render_assets.json` |
| `transient` | Extends or creates bundle | `transient.json`, transient metrics folded into `summary.json`, transient plots after report |
| `transient-sweep` | Extends or creates bundle | `transient_sweep.json`, p05/p50/p95 metrics, backend report, envelope plots |
| `sensitivity` | Extends or creates bundle | `transient_sensitivity.json`: distributions of peak and final values, Sobol indices with confidence intervals, backend report |
| `cavity` | Creates a bundle of its own | `cavity_run.json`, `cavity_summary.json`, `cavity_history.csv`, `cavity_frames.npz` and plots, for a case from `configs/cavity`; see [coupled-cavity.md](coupled-cavity.md) |
| `scenario-map` | Extends or creates bundle | `scenario_map.json`: the distribution of every outcome at each point of a grid of event values, and a heatmap of peak fuel temperature |
| `transport` | Extends or creates bundle | `transport_mesh.json`, `transport_summary.json`, `transport_solution.npz`, finite-volume metrics folded into `summary.json`; with `--convergence-levels`, `transport_convergence.json` instead |
| `deplete` | Extends or creates bundle | `depletion_chain.json`, `depletion_summary.json`, `depletion_history.json`, `depletion_matrix.npz`, depletion metrics folded into `summary.json` |
| `economics` | Extends or creates bundle | `finance.json`, `schedule.json`, `cash_flow.csv`, `cost_breakdown.csv`, `project_plan.json`, finance plots |

## Core Files

| File | Why it exists |
| --- | --- |
| `case_snapshot.yaml` | The exact case definition used by the run |
| `benchmark_snapshot.yaml` | The benchmark metadata active during the run, when configured |
| `provenance.json` | Origin paths, snapshot state, and reproducibility metadata |
| `build_manifest.json` | Geometry/material build facts, workflow capabilities, traceability summary, and visualization state |
| `summary.json` | Main machine-readable result summary across neutronics, BOP, flow, transient, chemistry, validation maturity, and economics |
| `metrics.csv` | Flat metric list for plotting, quick review, and spreadsheet workflows |
| `validation.json` | Acceptance target results and pass/fail status |
| `report.md` | Human-readable generated report for the run |
| `plots_manifest.json` | Plot names, paths, and display labels consumed by the web app |
| `render_assets.json` | Geometry export paths and available visual views |
| `transport_summary.json` | Native R-Z finite-volume mesh/order/time-step, source-fraction, and conservation diagnostics when `transport` has run |
| `depletion_summary.json` | Native sparse depletion chain, matrix, inventory-delta, feed/removal, and atom-balance diagnostics when `deplete` has run |

## Geometry Exports

Rendered cases may contain:

```text
geometry/exports/<case>.png
geometry/exports/<case>.svg
geometry/exports/<case>.obj
geometry/exports/<case>.stl
geometry/exports/<case>.gltf
geometry/exports/<case>.bin
geometry/exports/<case>_hero_cutaway.png
geometry/exports/<case>_annotated_cutaway.png
geometry/exports/<case>_physics_overlay.png
geometry/exports/<case>_mesh_validation.json
geometry/exports/<case>_blender_gpu.py
```

The browser 3D view prefers glTF when present and falls back to generated images when a browser-safe model is unavailable.

## Web App Behavior

The web backend reads `results/` directly. It does not need a database for normal browsing. Live browser-launched jobs add:

| File | Purpose |
| --- | --- |
| `job_status.json` | Current status, command, timestamps, and failure message if any |
| `job_events.ndjson` | Append-only event stream displayed by the Run log |
| `case_snapshot.yaml` | Draft-per-run case input, including browser edits |

Canonical case files are not modified by browser runs.

Browser drafts may select only existing `benchmarks/<name>/benchmark.yaml` files
within the repository benchmark catalog. Host paths, directory traversal, and
symlinks escaping that catalog are rejected before a bundle or quota claim is
created. Run listings and details both honor failed CLI stage manifests.

## Refreshing README Figures

The top-level README does not link directly into ignored result bundles. Durable copies live in [resources/readme](../resources/readme). After regenerating a figure, copy the selected output into that directory and update [resources/README.md](../resources/README.md) with the source bundle.

## Cleanup

Generated bundles can be deleted when no longer needed, but avoid removing a bundle while the web app is reading it or a job is running. Keep `.gitkeep` and this README.
