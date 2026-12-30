# GPU Acceleration

Which parts of the simulation stack use a GPU, how to run them, how they work, and
what was measured.

The kernels are written in OpenCL C and tuned for Intel Arc Pro B70 cards (32 GB,
float64). They also run on other Intel and NVIDIA cards and, for testing, on a CPU.

## What runs where

| Stage | Runs on | Why |
| --- | --- | --- |
| `transient-sweep` | One or more GPUs, or NumPy | Millions of independent trajectories |
| `sensitivity` | One or more GPUs, or NumPy | Hundreds of millions of trajectories per analysis |
| `scenario-map` | One or more GPUs, or NumPy | An ensemble at each of thousands of event sizes |
| `transport` | One or more GPUs, or NumPy | Refined meshes and grid-convergence studies take 10,000 to 100,000 steps |
| `cavity` | One or more GPUs | Flow and neutrons in millions of cells; described in [coupled-cavity.md](coupled-cavity.md) |
| `deplete` | CPU | The largest shipped system is 90 x 90; the whole stage solves in milliseconds |
| `transient`, `run --no-solver` | CPU | One trajectory, or small dense solves |
| `benchmark`, solver-backed `run`, `uncertainty-sweep` | CPU, through OpenMC | OpenMC is a CPU code |

## Setup

```bash
pip install -e ".[gpu]"
python -c "import pyopencl; print(pyopencl.get_platforms())"
```

This installs `pyopencl`. The card's own driver has to provide OpenCL: NVIDIA's
does, and for Intel cards on Linux it is the `intel-opencl-icd` package. Kernels are
compiled for the card on first use, which takes a few seconds, and the driver
keeps them for later runs.

The Docker Compose services have no GPU access. Run the CLI directly in a Python
environment on the machine that holds the cards.

```bash
reactor transient-sweep flagship_grid_msr --samples 1048576
```

| Option | Meaning |
| --- | --- |
| `--backend auto` | A GPU when one is present and the problem is large enough, NumPy otherwise (default) |
| `--backend opencl` | The kernels described here, or an error if there is no GPU for them |
| `--backend numpy` | The CPU |
| `--backend torch-xpu`, `--backend torch-cuda` | The older array path through PyTorch, which needs the extra `gpu-intel` or `gpu-nvidia` |
| `--devices auto` | Every visible GPU of the same model that would get enough work (default) |
| `--devices 2` | That many GPUs, exactly |
| `--dtype float32` | Default for ensembles. `transport` always computes in float64 |

`auto` takes a GPU for ensembles from 8,192 trajectories, and through the kernels
described here also for smaller ones from 10,000 time steps, which NumPy launches
one by one. For `transport` it takes one from 131,072 values (cells times fields) or
100 million value-steps.

To keep a job off a card, hide the card: `ZE_AFFINITY_MASK=1` (Intel) or
`CUDA_VISIBLE_DEVICES=1` (NVIDIA) leaves only the second one visible. The drivers
apply these variables. If more cards are visible than the variable names, the
program applies it as well, so that a job does not land on a card that someone else
has reserved.

Results record what ran: `backend_report.devices` lists each card. For ensembles
`provenance.execution` repeats it, and `runtime_performance` holds the timings and
peak memory. `transport_convergence.json` names the backend and device of each level.
The older `provenance.runtime.backend` field describes the process that
created the bundle and reads `host-cpu` even for a GPU run.

## Ensembles of a scenario

`transient-sweep` integrates one scenario for every sampled set of uncertainties and
reports percentiles over time. Runs of more than 3,601 steps record a selection of
them; see [numerical integrity](numerical-integrity.md#recorded-steps-of-long-transients).

[Transient scenarios](transient-scenarios.md) lists what the cases ship: pump
coastdowns, losses of heat sink, blackouts, and daily load following over three days.

## Sensitivity campaigns

The sweep says how far a scenario's outcomes spread. `sensitivity` says which of
the eleven sampled uncertainties spread them, and how far out the tails reach:

```bash
reactor sensitivity flagship_grid_msr --scenario all --severity 0.5,1,1.5 --base-samples 65536
```

| Option | Meaning |
| --- | --- |
| `--scenario all` | Every scenario the case declares. A name, or nothing for the first one, also works |
| `--severity 0.5,1,1.5` | Repeat each scenario with its events that many times as far from nominal |
| `--base-samples 4096` | Size of the design, a power of two. Each base sample costs 13 trajectories |
| `--base-samples max` | The largest design one GPU can hold |
| `--replicates 8` | Independent repeats, which give the confidence intervals |

For each peak and final value it reports the mean, percentiles, and the
first-order and total-effect Sobol indices of every input, all with 95%
confidence intervals. The results are in `transient_sensitivity.json` and in a
table in `report.md`. [Current model equations](current-model-equations.md) has
the definitions.

Percentiles of a *peak* are not the peaks of the sweep's percentile curves. The
curves take percentiles at each time step, and trajectories peak at different
times, so the sweep's highest p95 is at or below the p95 of the peaks.

A replicate runs whole on one card, so cards work side by side without exchanging
anything, and results are the same on any number of cards. A percentile is reported
only when at least ten trajectories lie beyond it.

The indices rank the spreads configured for the case, within the reduced-order
model. They say nothing about uncertainties that neither contains.

## Scenario maps

One scenario answers what happens if the flow drops to 10%. A map answers it for
every flow and every loss of heat sink at once, and shows where a limit is crossed:

```bash
reactor scenario-map flagship_grid_msr --scenario station_blackout \
  --vary flow_fraction=0.05:0.5:46 --vary heat_sink_fraction=0:0.6:46 \
  --limit peak_fuel_temperature_c=800
```

| Option | Meaning |
| --- | --- |
| `--vary KEY=START:STOP:COUNT` | A control that the scenario's events set, or a shape key such as `ramp_s`. Give it once or twice; `KEY=1,2,5` lists values |
| `--vary severity=0:2:41` | Scale all events together, after another axis has set its value |
| `--samples 65536` | Trajectories at each point, a power of two |
| `--limit OUTCOME=VALUE` | Also report how likely the outcome is to exceed a value |

`scenario_map.json` has the distribution of every outcome at every point, and
`report.md` a summary and a heatmap of the 95th percentile of peak fuel temperature.
The event farthest from nominal takes the value and the others keep their proportion
to it, so a recovery stays one. All points use the same sampled uncertainties. The
events of a point are only worked out when a card is ready for it, as arrays: 72,000
steps of a ramp take about 0.04 s on the host.

A boundary on the map is a property of the reduced-order model, not a safety limit.

## Refined transport

```bash
reactor transport flagship_grid_msr --convergence-levels 4
reactor transport flagship_grid_msr --refine 8
```

`--refine 8` splits every cell of the case's mesh eight times each way.
`--convergence-levels 4` solves on four meshes, each twice as fine as the last, and
writes the observed order of convergence and the grid convergence index of every
output to `transport_convergence.json`. For `flagship_grid_msr` on refinements 1, 2,
4 and 8, all 32 outputs converge with an order of 0.99 to 1.00, as a first-order
scheme should, and the index of the finest mesh is at most 0.22%.

Cards share the fields, which do not interact, and the result is the same on any
number of them.

## How it gets its speed

Array libraries launch every operation separately. For a model this small that
means some sixty launches per time step, each reading its operands from memory and
writing the result back, while the card's arithmetic units wait.

**Ensembles.** Each work item integrates one whole trajectory with its state in
registers ([`trajectory.cl`](../src/thorium_reactor/kernels/trajectory.cl)).

- Everything that depends on the scenario's controls is computed when they change,
  and then only the part that a changed control affects.
- The model's constants are compiled in, and its short loops unrolled. Without
  that, Intel's compiler kept the state in memory and ran 75 times slower.
- Sobol designs are generated on the card, so nothing is uploaded per trajectory.

**Percentiles** ([`statistics.cl`](../src/thorium_reactor/kernels/statistics.cl))
come from counting instead of sorting. Each pass counts values in 4,096 bins and
narrows the range that holds the wanted rank, until it is one stored value. The
result is the exact order statistic. Counts from several cards simply add up.

**Transport** ([`transport.cl`](../src/thorium_reactor/kernels/transport.cl)) copies
a tile of cells, with a halo, into the card's local memory, takes whole Runge-Kutta
steps there, and writes the interior back. The tile depends on how much local memory
a card has:

| Card | Tile | Steps per launch | Reads of each value per step |
| --- | --- | ---: | ---: |
| Arc Pro B70, 128 KB | 64 x 48 cells | 2 | 0.8 |
| RTX 5060 Ti, 48 KB | 64 x 32 cells | 1 | 1.4 |

**Flow and neutrons in 3D** ([`cavity_flow.cl`](../src/thorium_reactor/kernels/cavity_flow.cl),
[`cavity_multigrid.cl`](../src/thorium_reactor/kernels/cavity_multigrid.cl)) are limited by
how fast the card reads its memory, so the kernels do more with each value read.

- A work item advances four carried quantities at once, which share the velocities around
  their cell. That made transport 1.5 times as fast on a B70.
- All six neutron groups of a cell are solved together. A transient step needs one multigrid
  cycle where it needed four, because the balance of the whole box sets the amplitudes. That
  brought a step on 256 cells a side from 141 to 66 ms.
- Cell numbers are 32-bit, as a B70 has no fast 64-bit multiplication. An array too long for
  them is refused.

**Short dispatches.** Drivers reset a card whose job runs too long, two seconds on
Windows and five with Intel's Linux driver, and nothing else can use the card in the
meantime. Ensembles are therefore cut into dispatches of about 0.15 s, at most
doubling from one to the next. Transport splits a launch that would update more than
$2^{28}$ cells.

**Registers.** A float64 trajectory does not fit in the registers that Intel gives a
thread by default. The engine asks for twice as many, at half the threads, which made
the integration 1.2 to 1.6 times as fast on a B70. In float32 the threads matter more,
so it does not ask.

## Measured

On two Intel Arc Pro B70 cards (driver 26.22.38646.7, Ubuntu 24.04), with everything a
command does except starting Python and writing files. The kernels were compiled
before, and results were identical on one card and two:

| Workload | Trajectories | Steps each | One card | Two cards |
| --- | ---: | ---: | ---: | ---: |
| Sweep, `flagship_grid_msr`, `flagship_grid_stress` | 1.05 million | 3,601 | 1.0 s | 0.77 s |
| Sweep, the same | 16.8 million | 3,601 | 18.9 s | 10.6 s |
| Sweep, the same, float64 | 1.05 million | 3,601 | 3.9 s | 2.4 s |
| Sweep, `flagship_grid_msr`, `three_day_load_following` | 1.05 million | 259,201 | 8.5 s | 4.5 s |
| Sweep, `flagship_grid_msr`, `station_blackout` | 4.2 million | 72,001 | 12.4 s | 6.4 s |
| Sensitivity, `tmsr_lf1_core`, `max`, 4 replicates | 1,745 million | 81 | 5.4 s | 3.0 s |
| Sensitivity, `flagship_grid_stress`, 4 replicates | 109 million | 3,601 | 10.3 s | 5.2 s |
| Sensitivity, the same, float64 | 27.3 million | 3,601 | 34.4 s | 17.3 s |
| Sensitivity, `flagship_grid_msr`, `station_blackout` | 13.6 million | 72,001 | 30.1 s | 15.2 s |
| Map of 64 x 64 points, `flagship_grid_stress` | 268 million | 3,601 | 28.4 s | 14.2 s |
| Map of 12 x 12 points, `station_blackout` | 9.4 million | 72,001 | 20.6 s | 11.0 s |
| Map of 12 x 12 points, `immersed_pool_reference`, `unprotected_loss_of_flow` | 9.4 million | 36,001 | 28.6 s | 15.5 s |

The integration alone reaches 40 billion trajectory-steps per second on a card in
float32 and 2.9 billion in float64. It is slowest, at 12 billion, where a ramp moves
the flow at almost every step, because the coefficients of the precursor loop then
have to be computed again each time.

An NVIDIA RTX 5060 Ti (16 GB, Windows), float32, for comparison:

| Workload | Trajectories | Steps each | Time |
| --- | ---: | ---: | ---: |
| Sweep, `tmsr_lf1_core` | 1,000,000 | 81 | 0.6 s |
| Sweep, `flagship_grid_msr`, `flagship_grid_stress` | 1,048,576 | 3,601 | 1.9 s |
| Sweep, `flagship_grid_msr`, `three_day_load_following` | 1,048,576 | 259,201 | 9.2 s |
| Sensitivity, `tmsr_lf1_core`, `max`, 4 replicates | 872 million | 81 | 3.9 s |
| Sensitivity, `flagship_grid_stress`, 4 replicates | 54.5 million | 3,601 | 4.3 s |
| Map of 46 x 46 points, `flagship_grid_stress` | 138.7 million | 3,601 | 18 s |

The PyTorch path needed 17.3 s for the first row of the B70 table on one card.

`transport`, 15 fields, float64, milliseconds per step on one card:

| Values | B70, PyTorch | B70, tiles | RTX 5060 Ti, PyTorch | RTX 5060 Ti, tiles | NumPy, 2 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 38,880 (shipped mesh) | 0.11 | 0.009 | 0.27 | 0.039 | 0.51 |
| 155,520 | 0.11 | 0.031 | 0.29 | 0.088 | 2.0 |
| 622,080 | 0.17 | 0.089 | 0.36 | 0.26 | 10.0 |
| 2,488,320 (`--refine 8`) | 0.75 | 0.34 | 1.41 | 0.90 | |
| 9,953,280 (`--refine 16`) | 2.7 | 1.4 | | 3.4 | |

The RTX has 1/64 of its float32 speed in float64, which limits it on larger meshes.
Two B70s solve 1.3 times as fast as one at 622,080 values, 1.75 times at `--refine 8`
and 1.8 times at `--refine 16`. `reactor transport flagship_grid_msr
--convergence-levels 5`, which ends with some 34,000 steps at `--refine 16`, took 33 s
on two cards.

Accuracy, against NumPy float64 on the same ensemble:

- float64 kernels give the same history in all six recorded decimals, also over the
  259,201 steps of `three_day_load_following` and the 72,001 of the
  `immersed_pool_reference` blackout. Transport fields agree to about 1e-14.
- float32 stays within 0.0032 C and 0.02 pcm over the five scenarios compared:
  `control_rod_withdrawal` of `tmsr_lf1_core`, `station_blackout` of
  `immersed_pool_reference`, and `flagship_grid_stress`, `loss_of_xenon_removal` and
  `three_day_load_following` of `flagship_grid_msr`.

A sweep, analysis, map or mesh that would not fit in the card's memory is refused
before it starts.

## Several cards

Each card is driven by its own thread. Sweeps split the ensemble and combine counts;
sensitivity analyses and maps hand out whole replicates and batches of points;
transport splits the fields. A failure on one card, or Ctrl-C, stops the others at
their next dispatch, and in transport at the end of their block of up to 256 steps.

`--devices auto` uses a second card only when each would get enough work:

| Command | Least work for each card |
| --- | --- |
| `transient-sweep`, `sensitivity`, `scenario-map` | 524,288 trajectories, or $2^{34}$ trajectory-steps in float32 and $2^{31}$ in float64, which take a B70 0.4 to 2.7 s |
| `transport` | 262,144 values |

Cards that share a sweep have to agree on the percentiles of every recorded step.
They exchange 64 partial counts for each rank they look for, and then the 64 counts
around it, instead of whole histograms. For 3,601 steps that takes 0.1 s in float32 and
0.3 s in float64, where whole histograms took 1.2 s and more.

`cavity` cuts its box into slabs, one per card, which need each other's outermost planes after
every stage. A card computes those first, and they travel through the host on a queue of
their own while it computes the rest. How fast that is, is in
[coupled-cavity.md](coupled-cavity.md#speed-and-scaling).

The PyTorch path loads its kernels on each card in turn before the cards run side by
side. Intel's SYCL runtime could crash when two threads first used the same kernel
together ([intel/llvm#19747](https://github.com/intel/llvm/pull/19747)): with PyTorch
2.9, six of six fresh two-card runs failed without this step and twelve of twelve
passed with it.

## Tests

CI runs the kernels on the CPU through PoCL, which the `dev` extra installs on Linux:

```bash
THORIUM_OPENCL_DEVICE_TYPE=cpu python -m pytest tests/test_trajectory_engine.py tests/test_transport_tiles.py tests/test_cavity.py
```

On a machine with a card, the same tests use the card. The two-card tests skip when
there is only one:

```bash
python -m pytest -m hardware
```
