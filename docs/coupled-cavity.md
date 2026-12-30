# Coupled Cavity Solver

Flow, heat, delayed neutron precursors and neutrons in a box of molten salt, resolved in
every cell and solved together in time, in two or three dimensions, on one or more GPUs.

It is the only part of this repository that resolves the flow. The other models follow a
reactor as a whole; this one shows what they average out: jets, swirls, hot spots, and
precursors that decay away from where they were born. It is a research tool, checked
against a published benchmark. It is not a model of a plant and not validated for design.

## Running it

```bash
reactor cavity loss_of_flow_and_heat_sink --cells 128 --duration 40
```

It needs a GPU with OpenCL and float64 (`pip install -e ".[gpu]"`, see
[gpu-acceleration.md](gpu-acceleration.md)). There is no NumPy version.

| Option | Meaning |
| --- | --- |
| `--cells N` | Cells along x instead of the case's; the shape of the box is kept |
| `--duration S` | Seconds of events to simulate, instead of the case's |
| `--devices N` | Equal GPUs that share the box; `auto` uses as many as get two million cells each |
| `--run-id` | Name of the result folder |

Cases are files in `configs/cavity`, each with its salt, its box, its events and the
sources of its numbers. The nuclear data are in a file of their own. An event moves
`lid_speed_m_s` or `cooling_fraction` at `time_s`: at once, over `ramp_s`, or with
`time_constant_s`.

A run writes these files to `results/<case>/<run_id>/`. While it runs it writes the history
once a minute and the frames every ten, so a run that is stopped or fails leaves behind what
it had. A file that another program holds open is written under a name ending in `_final`:

| File | Content |
| --- | --- |
| `cavity_summary.json` | Extremes with their times, the heat balance, mesh, steps and wall time |
| `cavity_history.csv` | Power, heat, temperatures, speeds and controls every `record_interval_s` |
| `cavity_frames.npz` | Temperature, velocity, fission heat and delayed neutrons in the vertical plane through the middle, every `frame_interval_s`, on at most 128 points a side |
| `cavity_case.yaml` | The case file |
| `cavity_run.json` | What the options made of it: mesh, spin-up, durations and devices |
| `plots/cavity_*.svg` | Power, heat removed, temperatures and speed over time |

## Equations

The salt is incompressible, with density changes only in its weight:

$$
\frac{\partial \mathbf u}{\partial t} + \nabla\cdot(\mathbf u\mathbf u) = -\nabla p
+ \nabla\cdot\left[(\nu+\nu_t)\left(\nabla\mathbf u+\nabla\mathbf u^T\right)\right]
+ g\,\beta_{th}\,(T-T_0)\,\hat{\mathbf z},
\qquad \nabla\cdot\mathbf u = 0
$$

The box has no-slip walls, and its lid moves along $x$. The eddy viscosity $\nu_t$ is
Vreman's (2004) with the constant 0.025, which stands for Smagorinsky's 0.1. It vanishes
in laminar flow and at walls. A case without a turbulence model has $\nu_t=0$.

Temperature, eight families of precursors $C_i$ and groups of decay heat $H_j$ are carried
along:

$$
\frac{\partial T}{\partial t}+\nabla\cdot(\mathbf uT) = \nabla\cdot\left[\left(\tfrac{\nu}{Pr}+\tfrac{\nu_t}{Pr_t}\right)\nabla T\right]
+\frac{(1-\sum_j f_j)\,q+\sum_j\mu_jH_j-\gamma\,(T-T_0)}{\rho c_p}
$$

$$
\frac{\partial C_i}{\partial t}+\nabla\cdot(\mathbf uC_i) = \nabla\cdot\left[\left(\tfrac{\nu}{Sc}+\tfrac{\nu_t}{Pr_t}\right)\nabla C_i\right]
+\beta_i\sum_g\nu\Sigma_{f,g}\phi_g-\lambda_iC_i
$$

$H_j$ obeys the second equation with the source $f_jq$ and the decay constant $\mu_j$;
$q=E\sum_g\Sigma_{f,g}\phi_g$ is the heat of fission. $\gamma$ is a heat sink spread over the
salt, as in the benchmark. Walls are adiabatic and let nothing through.

Neutrons in six energy groups diffuse:

$$
\frac{1}{v_g}\frac{\partial\phi_g}{\partial t} = \nabla\cdot D_g\nabla\phi_g-\Sigma_{r,g}\phi_g+\sum_{g'<g}\Sigma_{s,g'\to g}\phi_{g'}
+\frac{1}{k}\left[(1-\beta)\chi^p_g\sum_{g'}\nu\Sigma_{f,g'}\phi_{g'}+\chi^d_g\sum_i\lambda_iC_i\right]
$$

No neutrons come in through the walls. Cross sections scale with the density
$\rho/\rho_0=1-\beta_{th}(T-T_0)$ and $D_g$ with its inverse, which is the only feedback.
Before the events the power is held and $k$ is found. From then on $k$ stays as it was, and
the power does what the equations say.

## Numerics

- A uniform staggered grid. Momentum: central differences of second order, which neither
  create nor destroy kinetic energy, three Runge-Kutta stages, and a projection that makes
  the flow free of divergence. Carried quantities: Koren's limited third-order flux, which
  creates no new extremes, and two stages.
- Pressure: two multigrid cycles a step, starting from the last step's increment. What they
  leave behind goes into the next step's right-hand side and does not accumulate.
- Neutrons: implicit in time. One multigrid cycle solves all groups together, with the six
  coupled equations of a cell solved exactly in every relaxation.
- A reactor is within a fraction of a percent of having no steady solution at all, so its
  power is about 150 times as sensitive as anything else to errors in the flux. After each
  cycle the amplitudes of the six groups are therefore set from the balance of the whole
  box, summed in float64 and weighted with the importance of a neutron. That cancels the
  effect of small errors in the shape. One cycle a step then gives the power to about
  $10^{-5}$, where an unweighted balance needed five.
- The fission rate for the carried quantities is extrapolated to the middle of the step.
- Fields are float32, sums float64. The step follows from the Courant number `courant`,
  which is looked at every ten steps. It also stays within the limits of explicit diffusion
  and decay, and is halved after a step that changed the power by more than 10%.
- A run that cannot go on says so and stops: when a field is no longer finite, when the
  neutrons do not settle, or when the reactor goes prompt critical within one step, where an
  implicit step has no positive solution.

Several cards share the box in slabs along z, and after each stage swap one or two planes of
cells through the host. A card computes the planes that its neighbour waits for first, and
they travel while it computes the others. The result is that of plain exchanges to the last
bit. Multigrid levels of 32 cells a side and below are solved whole on every card.

## Validation

The benchmark is a square of 2 m a side with a moving lid, 1 GW, and a salt whose
properties were chosen to make couplings show ([Tiberga et al. 2020](https://doi.org/10.1016/j.anucene.2020.107428)).
Four European codes solved it, and later Moltres ([Park and Munk 2022](https://doi.org/10.1016/j.anucene.2022.109111)),
which solves the same diffusion equations as this one. Reactivities in pcm:

| Step | This solver | Moltres | The other codes |
| --- | ---: | ---: | --- |
| 0.2: salt at rest, 900 K | 466.4 | 465.6 | 353.7 to 578.1, with the transport approximation |
| 1.1: drift of precursors | -61.3 | -62.7 | -60.7 to -63.0 |
| 1.2: heating, after 1.1 | -1143.9 | -1142.2 | -1122.0 to -1161.0 |
| 1.3: buoyancy alone, from 0.2 | -1205.3 | -1207.7 | -1184.4 to -1227.0 |
| 1.4: lid and buoyancy, from 0.2 | -1190.0 | | -1169.7 to -1214.0 |

Steps 0.2 and 1.1 on 128 cells a side, the others on 64. The drift converges with the
square of the cell size (-62.9, -61.6, -61.3 on 32, 64 and 128 cells). With first-order
upwind fluxes, which most of the published codes used, it is -68.6, -65.7 and -63.9: this
salt does not mix by itself, so whatever a scheme smears shows in the result.

Step 2.1: the heat sink oscillates by 10%, and the power follows with this gain and phase.
The published values are read off a figure:

| Frequency (Hz) | Gain | Published | Phase (degrees) | Published |
| ---: | ---: | ---: | ---: | ---: |
| 0.0125 | 0.853 | 0.86 | -11 | -9 to -11 |
| 0.025 | 0.822 | 0.83 | -20 | -16 to -19 |
| 0.05 | 0.736 | 0.74 | -37 | -34 to -39 |
| 0.1 | 0.509 | 0.51 | -58 | -56 to -60 |
| 0.2 | 0.279 | 0.28 | -77 | -76 to -80 |
| 0.4 | 0.135 | 0.135 | -86 | -83 to -87 |
| 0.8 | 0.065 | 0.065 | -89 | -88 to -90 |

Further checks, most of them in `tests/test_cavity.py` and `tests/test_cavity_terms.py`:

- The velocities of step 0.1 lie within 1.2% of the published profiles on 32 cells.
- In a cube at a Reynolds number of 400, on 64 cells, the velocities on the middle lines
  differ from [Sheu and Tsai (2002)](https://doi.org/10.1016/S0045-7930(01)00083-4) by 0.6% and
  0.9% of the lid's speed in the root mean square. Those values were read off a graph.
- $k$ equals that of an independently written dense solution to $3\times10^{-7}$, and
  converges with the square of the cell size in a cube.
- After steps of reactivity of +300 and -200 pcm, the power follows a matrix exponential of
  the same equations to 0.1%.
- $k$ also equals that of a dense solution where the density varies from place to place.
- The eddy viscosity is Vreman's formula, and the energy it takes from the flow is that of
  its stress, both written out separately. Heat mixes with it at the rate known for a cosine.
- A flow with its axes renamed gives the same flow with its axes renamed.
- Two and three slabs give the power of one to $2\times10^{-5}$.
- Carried quantities are conserved to $2\times10^{-6}$ and stay within their bounds.

```bash
python -m pytest tests/test_cavity.py tests/test_cavity_terms.py tests/test_cavity_benchmark.py
```

The last file repeats the benchmark on 32 cells and takes about two minutes on a GPU.

## The scenario

`loss_of_flow_and_heat_sink` asks what the benchmark leaves out: turbulence, the third
dimension, decay heat, and a transient that takes the reactor far from where it started. A
cube of 2 m a side holds the benchmark's salt at the benchmark's power density, 2 GW in all.
Its viscosity is 250 times lower, so that the flow is turbulent.

| Time | Event |
| --- | --- |
| before 0 | Spin-up at constant power on 64, 128 and 256 cells a side, 126 s in all |
| 5 s | The lid, which stands for the pump, coasts down with a time constant of 6 s |
| 5 to 10 s | The heat sink falls to 20% |
| 90 to 92 s | The heat sink returns, at 150%, onto hot salt |
| 160 s | End |

![Salt temperature in the middle plane at four moments, and fission power and heat removed over 160 s](../resources/readme/cavity-scenario.png)

- **Losing flow and cooling.** The salt warms by 85 K on average within 14 s, thins, and
  brings the fission power down to 0.37 GW without any control. It settles near 20%, where
  fission and decay heat together make up for the heat still removed.
- **Overcooling.** The returning heat sink cools the salt by 75 K in 5 s. The power rises
  from 0.4 to 3.0 GW, 150% of what the reactor started with, within 9 s. It overshoots the
  heat removed by up to 17% and then follows it. A strong plume rises through the middle.

The same case on coarser meshes, with the 256 cells computed on two B70s and the others on
one RTX 5060 Ti:

| Cells a side | Steps | Lowest power | Highest power | Hottest salt | RMS speed at 100 s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 6,600 | 0.367 GW | 3.07 GW | 1,333 K | 0.51 m/s |
| 64 | 12,030 | 0.363 GW | 3.01 GW | 1,356 K | 0.49 m/s |
| 128 | 21,845 | 0.368 GW | 3.03 GW | 1,344 K | 0.47 m/s |
| 256 | 43,198 | 0.366 GW | 3.00 GW | 1,352 K | 0.47 m/s |

The power hardly depends on the mesh: `--cells 64` answers questions about it within
minutes. What fine meshes add is local, such as the eddies and where the hot spots are. The
highest temperatures come and go with single eddies, so they do not converge in a run like
this one. On 256 cells, 0.00008% of the heat produced is unaccounted for.

## Speed and scaling

Milliseconds for a whole step, flow and neutrons, on Intel Arc Pro B70 cards:

| Cells a side | Cells | Memory on each of two cards | One card | Two cards | Gain | Whole scenario on two cards |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 16.8 million | 1.8 GiB | 66 | 43 | 1.5 | 35 minutes |
| 384 | 56.6 million | 6.1 GiB | 242 | 134 | 1.8 | about 2.5 hours |
| 512 | 134 million | 14.5 GiB | 637 | 327 | 1.95 | about 8 hours |
| 640 | 262 million | 28.2 GiB | does not fit | 638 | | about 20 hours |

The times of the last column that begin with "about" were not run: they follow from the time
of a step. A step also gets shorter with the cells, so the whole scenario takes 16 times as
long with twice the cells a side. 640 is the most that fits on two cards of 32 GB. A box that
does not fit is refused before anything is computed.

## What it leaves out

- **The plant.** There are no pumps, heat exchangers, pipes or structures. The lid and a heat
  sink spread evenly over the salt stand in for them, as in the benchmark.
- **Safety systems.** Nothing trips or drains. The events are assumptions, not an analysis of
  what could happen.
- **Other neutronics.** Cross sections change only with density. There is no Doppler effect, no
  xenon and no transport correction, and the benchmark's group constants hold for its own salt.
- **Compressibility.** Density changes only the weight of the salt. That is fair for
  excursions of seconds, not for a prompt-critical burst.
- **Boiling, freezing and heat conduction in walls.** The walls are adiabatic.
- **Small eddies.** They are modelled, not resolved, and nothing published covers this flow
  with this power. The laminar benchmark validates the coupling, not the turbulence.
