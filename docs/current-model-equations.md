# Current Model Equations And Correlations

This note documents the equations, closures, and input-unit assumptions used by the repository as it exists today. It is intentionally scoped to the implemented reduced-order model, not a future higher-fidelity roadmap.

See [Numerical method contracts and acceptance](numerical-integrity.md) for exact
transient timing, diffusion-method naming, frozen calibration, one-way coupling,
conservative precursor transport, and numerical rejection criteria.

## Heat-transfer property uncertainty refresh

The October 2026 literature refresh adds an optional local uncertainty screen.
Enable it in a case draft only after checking applicability:

```yaml
property_uncertainty:
  heat_transfer_model: dittus_boelter_fixed_mass_flux
```

For the existing turbulent heating closure, $Nu=0.023 Re^{0.8}Pr^{0.4}$,
$Re=GD/\mu$, $Pr=c_p\mu/k$, and $h=Nu\,k/D$. At fixed mass flux $G$ and
diameter $D$, this implies $h\propto k^{0.6}c_p^{0.4}\mu^{-0.4}$.
The signed logarithmic sensitivities for density, heat capacity, conductivity,
and viscosity are respectively $0,0.4,0.6,-0.4$. With independent small relative
errors and a common coverage factor, the relative 95% property contribution is

$$u_{h,95}=\sqrt{(0.4u_{c_p,95})^2+(0.6u_{k,95})^2+(0.4u_{\mu,95})^2}.$$

The familiar 10% bands on those three properties give 8.246% for this screen.
This derivation uses the implemented correlation, not fitted coefficients from
the July 2026 SPECTRA/SUE paper. The optional result feeds the existing sweep's
heat-sink multiplier (with its existing 0.09 one-sigma floor and explicit
ensemble override precedence); it does not sample individual correlated properties
or recalculate every local flow regime.

Use only for fully developed turbulent internal flow with the heating exponent
0.4 and fixed mass flux/diameter. The selector does not check Reynolds/Prandtl
validity. Laminar/transition flow, cooling-exponent changes, natural circulation,
flow-property feedback, covariance, correlation discrepancy, and system-level
heat-exchanger resistance uncertainty require separate treatment. In particular,
density need not have zero sensitivity when velocity or pump behavior replaces
fixed mass flux as the constraint.

The default `legacy_rss_screen` retains $\sqrt{u_{c_p}^2+u_k^2}$ as a heuristic.
Existing outlet-temperature and flow uncertainty screens are unchanged. Neither
screen establishes a calibrated plant-level confidence interval. Source bands
outside a confirmed temperature range are excluded from automatic reuse; reports
identify the fallback to an assumption/default, which does not bound extrapolation
error. Source composition must still be independently appropriate.

## Implemented model scope

The current workflow combines:

- OpenMC eigenvalue-style neutronics setup from case-config simulation inputs,
- a reduced-order core flow allocation model,
- a 1D-style primary-loop hydraulic budget,
- lumped heat-exchanger and thermal-profile calculations,
- a reduced-order transient proxy for temperature, reactivity, segmented precursor transport, and cleanup scenarios,
- a deterministic finite-volume handoff for delayed-neutron and decay-heat precursor source partitioning,
- a steady-state salt chemistry proxy and transient chemistry/depletion coupling terms,
- and literature-backed screening models for molten-salt property uncertainty, tritium distribution, and graphite irradiation lifetime.

The relevant implementation lives in:

- [src/thorium_reactor/neutronics/workflows.py](../src/thorium_reactor/neutronics/workflows.py)
- [src/thorium_reactor/flow/reduced_order.py](../src/thorium_reactor/flow/reduced_order.py)
- [src/thorium_reactor/flow/primary_system.py](../src/thorium_reactor/flow/primary_system.py)
- [src/thorium_reactor/flow/properties.py](../src/thorium_reactor/flow/properties.py)
- [src/thorium_reactor/transient.py](../src/thorium_reactor/transient.py)
- [src/thorium_reactor/chemistry.py](../src/thorium_reactor/chemistry.py)

## Input Units

Case loading now validates the property-unit combinations below:

- Density: `g/cm3`, `kg/m3`
- Specific heat: `j/kg-k`, `kj/kg-k`
- Thermal conductivity: `w/m-k`
- Dynamic viscosity: `pa-s`

Supported property models are:

- `constant`: requires `value`
- `linear`: requires `reference_value`, `reference_temperature_c`, `slope_per_c`
- `arrhenius`: requires `pre_exponential`, `activation_temperature_k`

Geometry inputs remain case-specific, but the current flow model assumes:

- most core and render-layout dimensions in centimeters,
- pipe and channel radii declared in centimeters unless a field name explicitly ends in `_m2` or `_m`,
- internal pressure-drop and heat-transfer calculations converted to SI units before use.

## Material Property Evaluation

The property evaluator supports:

$$
x(T) = \text{value}
$$

$$
x(T) = x_{\mathrm{ref}} + s(T - T_{\mathrm{ref}})
$$

$$
x(T) = A \exp \left(\frac{T_a}{T_K}\right)
$$

where $T_K = T_C + 273.15$.

The run summary also carries a TMSR-SF0-inspired uncertainty screen for molten
salt thermophysical properties. The default 95% confidence bands are:

$$
\sigma_{95}(\rho)=2\%, \qquad
\sigma_{95}(c_p)=10\%, \qquad
\sigma_{95}(k)=10\%, \qquad
\sigma_{95}(\mu)=10\%
$$

The reported core outlet temperature uncertainty defaults to the larger of the
case-propagated heat-capacity/density uncertainty and 10 C.

## Reduced-Order Core Flow Allocation

The reduced-order core model distributes total primary mass flow across salt-bearing channels.

For active channels, the allocated mass-flow fraction is:

$$
f_i = \frac{w_i}{\sum_j w_j}
$$

Two weighting rules are implemented:

- `salt_area_weighted`

$$
w_i = A_i
$$

- `pressure_balanced`

$$
w_i = \frac{A_iD_{h,i}^{2}}{L_i},
\qquad
L_i = \frac{V_i}{A_i}
$$

This second option is an equal-pressure-drop conductance proxy, not a calibrated channel friction model.

Derived channel outputs include:

$$
\dot m_i = \dot m_{\mathrm{total}} f_i,
\qquad
\dot V_i = \dot V_{\mathrm{total}} f_i,
\qquad
u_i = \frac{\dot V_i}{A_i},
\qquad
t_{\mathrm{res},i} = \frac{V_i}{\dot V_i}
$$

## Primary-Loop Pressure Drop

For each declared pipe run, the model computes:

$$
D=2r,
\qquad
A=\pi r^2,
\qquad
u=\frac{\dot V}{A},
\qquad
Re=\frac{\rho uD}{\mu}
$$

The current Darcy friction factor closure is:

$$
f =
\begin{cases}
\frac{64}{Re}, & Re < 2300 \\
\frac{0.3164}{Re^{0.25}}, & Re \ge 2300
\end{cases}
$$

That is laminar Hagen-Poiseuille plus a Blasius-style turbulent correlation.

Pressure losses per run are:

$$
\Delta p_f = f\frac{L}{D}\frac{\rho u^2}{2},
\qquad
\Delta p_K = K\frac{\rho u^2}{2},
\qquad
\Delta p_g = \rho g\Delta z
$$

where:

- `K = K_terminal + N_bends * K_elbow`
- `L` is the polyline run length converted from centimeters to meters
- `Delta_z` is the net elevation change across the run

## Parallel Branch Solver

If the loop graph contains parallel branches, the solver assumes a common branch pressure drop and uses bisection:

1. Estimate a high pressure-drop bound from each branch evaluated at full flow.
2. Bisect the shared branch pressure drop for 40 iterations.
3. For each branch, invert pressure drop to flow with a second bisection solve.

This is appropriate while each branch pressure drop increases monotonically with flow.

## Internal Convection And Heat Transfer

For pipe-side and heat-exchanger-side film coefficients, the current model computes:

$$
Pr=\frac{c_p\mu}{k}
$$

$$
Nu =
\begin{cases}
3.66, & Re < 2300 \\
\text{linear blend}(3.66, Nu_t), & 2300 \le Re < 4000 \\
0.023Re^{0.8}Pr^{0.4}, & Re \ge 4000
\end{cases}
$$

$$
h=\frac{Nu\,k}{D_h}
$$

The turbulent branch is a Dittus-Boelter-style correlation. The transitional branch is a linear interpolation between laminar and turbulent limits.

When the heat exchanger does not rely on an explicit configured `U`, the clean overall coefficient is:

$$
\frac{1}{U_{\mathrm{clean}}}
=
\frac{1}{h_{\mathrm{primary}}}
+
\frac{1}{h_{\mathrm{secondary}}}
$$

Wall resistance and fouling are not yet modeled explicitly.

## Heat Exchanger Sizing

The current heat-exchanger calculation uses:

$$
Q=\dot m_{\mathrm{secondary}}c_{p,\mathrm{secondary}}\Delta T_{\mathrm{secondary}}
$$

$$
LMTD=
\frac{\Delta T_{\mathrm{hot}}-\Delta T_{\mathrm{cold}}}
{\ln(\Delta T_{\mathrm{hot}}/\Delta T_{\mathrm{cold}})}
$$

$$
A_{\mathrm{required}}=\frac{Q}{U_{\mathrm{effective}}LMTD}
$$

with:

- `U_effective = configured U` when `steam_generator_overall_u_w_m2k > 0`
- otherwise `U_effective = U_clean`

The report surfaces both the configured and estimated clean `U`. In `physics_core`, the diagnostic heat-exchanger summary evaluates counterflow effectiveness-NTU using the effective overall heat-transfer coefficient $U_{\mathrm{effective}}$ and heat-capacity ratio $C_r = C_{\min} / C_{\max}$:

$$
\varepsilon =
\begin{cases}
1 - \exp(-\mathrm{NTU}), & C_r = 0 \\
\frac{\mathrm{NTU}}{1 + \mathrm{NTU}}, & C_r = 1 \\
\frac{1 - \exp\left[-\mathrm{NTU}(1 - C_r)\right]}{1 - C_r\exp\left[-\mathrm{NTU}(1 - C_r)\right]}, & 0 < C_r < 1
\end{cases}
$$

with $Q_{\mathrm{est}} = C_{\min}\varepsilon(T_{\mathrm{hot,in}} - T_{\mathrm{secondary,in}})$.

## OpenMC Simulation Inputs

The repo currently serializes the configured neutronics assumptions into the build manifest and run summary:

- run mode
- particles
- batches
- inactive batches
- active batches
- source definition
- tally list
- radial boundary
- axial boundary when the geometry uses the detailed ring-lattice core

The implemented source helper currently supports a point source:

```text
source.type = point
source.parameters = [x, y, z]
```

## Reduced-Order Transient Proxy

The transient command uses a scenario-driven, first-order nodal proxy rather than a high-fidelity transient multiphysics solve.

Controls change at event times:

- external reactivity insertion in pcm,
- flow fraction,
- heat-sink fraction,
- cleanup multiplier,
- sink-temperature offset,
- redox setpoint shift,
- impurity ingress multiplier,
- and gas-stripping efficiency.

An event sets its controls at once or moves them over time. A move from the level
$u_0$ at time $t_0$ to $u_1$ follows

$$
u(t)=u_1+(u_0-u_1)\,r(t-t_0),
\qquad
r(t)=1-\frac{t}{T},\quad e^{-t/\tau},\quad\text{or}\quad\frac{1}{1+t/\tau}
$$

for a linear ramp, an exponential approach, and a pump coastdown. The integrators
only handle steps, so a move is replaced by one step per time step $[t_n,t_{n+1}]$
that holds the exact mean

$$
u_n=\frac{1}{t_{n+1}-t_n}\int_{t_n}^{t_{n+1}}u(t)\,dt
$$

This substitution is second-order accurate in the time step. The explicit Euler
update of temperatures and power below is first order and dominates the error of
a run. The syntax, the shipped scenarios, and their sources are in
[transient-scenarios.md](transient-scenarios.md).

The transient state tracks:

- power fraction,
- representative fuel, graphite, and coolant temperatures,
- delayed-neutron precursor inventories in core and external-loop regions,
- core precursor fraction and core delayed-neutron source fraction,
- and xenon-poison fraction.

The implemented update pattern is first-order relaxation toward control-dependent targets:

$$
\frac{dX}{dt} = \frac{X_{\mathrm{target}} - X}{\tau}
$$

with temperature-reactivity feedback assembled as:

$$
\rho_{\mathrm{total}} =
\rho_{\mathrm{control}}
+ \alpha_{\mathrm{fuel}}(T_{\mathrm{fuel}}-T_{\mathrm{fuel},0})
+ \alpha_{\mathrm{graphite}}(T_{\mathrm{graphite}}-T_{\mathrm{graphite},0})
+ \alpha_{\mathrm{coolant}}(T_{\mathrm{coolant}}-T_{\mathrm{coolant},0})
+ \rho_{\mathrm{precursor}}
+ \rho_{\mathrm{xenon}}
$$

and power fraction driven toward:

$$
P_{\mathrm{target}}
=
\operatorname{clamp}
\left(
1+\frac{\rho_{\mathrm{total}}}{\rho_{\mathrm{scale}}},
P_{\min},
P_{\max}
\right)
$$

Delayed-neutron precursor transport uses a configurable group set. By default,
the repository uses six conventional delayed-neutron groups, each with a declared
decay constant `lambda_i` and yield fraction `y_i`. The older two-region
transport model remains available and splits each group into core and
external-loop inventories:

$$
\frac{dC_{\mathrm{core},i}}{dt}
=
y_iP
+ \frac{C_{\mathrm{loop},i}}{\tau_{\mathrm{loop}}}
- \frac{C_{\mathrm{core},i}}{\tau_{\mathrm{core}}}
- \lambda_i C_{\mathrm{core},i}
$$

$$
\frac{dC_{\mathrm{loop},i}}{dt}
=
\frac{C_{\mathrm{core},i}}{\tau_{\mathrm{core}}}
- \frac{C_{\mathrm{loop},i}}{\tau_{\mathrm{loop}}}
- \lambda_i C_{\mathrm{loop},i}
- k_{\mathrm{cleanup}} C_{\mathrm{loop},i}
$$

The residence times are derived from the steady-state reduced-order flow summary
and scaled as:

$$
\tau_{\mathrm{core}}=\frac{\tau_{\mathrm{core},0}}{f_{\mathrm{flow}}},
\qquad
\tau_{\mathrm{loop}}=\frac{\tau_{\mathrm{loop},0}}{f_{\mathrm{flow}}}
$$

The precursor reactivity term follows the core delayed-neutron source rather
than a scalar inventory relaxation:

$$
S_{\mathrm{core}}=\sum_i \lambda_i C_{\mathrm{core},i},
\qquad
\rho_{\mathrm{precursor}}
=
W_{\mathrm{precursor}}
\left(\frac{S_{\mathrm{core}}}{S_{\mathrm{core},0}}-1\right)
$$

The default transport model now subdivides the external loop into configured
segments. For segment `j`:

$$
\frac{dC_{1,i}}{dt}
=
\frac{C_{\mathrm{core},i}}{\tau_{\mathrm{core}}}
- \frac{C_{1,i}}{\tau_1}
- \lambda_i C_{1,i}
- k_{\mathrm{cleanup},1} C_{1,i}
$$

$$
\frac{dC_{j,i}}{dt}
=
\frac{C_{j-1,i}}{\tau_{j-1}}
- \frac{C_{j,i}}{\tau_j}
- \lambda_i C_{j,i}
- k_{\mathrm{cleanup},j} C_{j,i}
$$

$$
\frac{dC_{\mathrm{core},i}}{dt}
=
y_iP
+ \frac{C_{\mathrm{last},i}}{\tau_{\mathrm{last}}}
- \frac{C_{\mathrm{core},i}}{\tau_{\mathrm{core}}}
- \lambda_i C_{\mathrm{core},i}
$$

Segment residence fractions are normalized from the case `loop_segments` block,
or inferred from primary-loop pipe geometry when available. The update is solved
implicitly so severe flow-reduction scenarios remain numerically stable.

The deterministic `physics_core` finite-volume precursor handoff and the transient baseline both derive the external-loop residence time from the same inventory-excluding-core estimator instead of double-counting the active core volume. When primary-system inventory and flow are available, the loop residence estimate is:

$$
\tau_{\mathrm{loop,FV}}
=
\frac{V_{\mathrm{fuel,total}}-V_{\mathrm{active\ core}}}
{\dot V_{\mathrm{primary}}}
$$

If that inventory balance is unavailable, the handoff falls back to pipe segment
volume divided by local segment flow, then to a core-residence scaled fallback.
The reported `loop_residence_basis` records which path was used.

The deterministic neutronics handoff now reports `beta_eff` with a static
adjoint-shape precursor worth correction, following recent Squirrel and
Griffin/Pronghorn/Squirrel MSRE validation work. For core finite-volume cell
`j`, the precursor solve reports the delayed-neutron source fraction
`s_{d,j}`. The deterministic neutron solve reports a normalized axial importance
profile `w_j`, and the thermal-hydraulic source profile gives the stationary
source fraction `s_{0,j}`. The flowing-fuel worth fraction is:

$$
F_{\beta,\mathrm{flow}}
=
\frac{\sum_{j \in \mathrm{core}} s_{d,j}w_j}
{\sum_{j \in \mathrm{core}} s_{0,j}w_j}
$$

The deterministic effective delayed-neutron fraction is then:

$$
\beta_{\mathrm{eff,flow}}
=
\beta_{\mathrm{total}}F_{\beta,\mathrm{flow}}
$$

The older unweighted core delayed-neutron source fraction remains in the JSON as
`unweighted_beta_eff` and `core_delayed_neutron_source_absolute_fraction` for
comparison.

The same finite-volume ring is also used to screen decay-heat precursor
transport. Recent 2025-2026 liquid-fueled MSR work emphasizes that decay heat
is not released only in the core when fuel circulates through the primary loop.
For decay-heat group `g`, the implemented screening equation is:

$$
\frac{dH_g}{dt}
+
\nabla \cdot (uH_g)
=
\nabla \cdot (D_g\nabla H_g)
+
q_gS_f
-
\lambda_gH_g
-
k_{\mathrm{cleanup}}H_g
$$

where `q_g` is the configured group weight. The default reduced-order set uses
three decay-heat groups, following recent MSFR reduced-order-model practice for
decay-heat precursor transport. Cases may override the group set through
`physics_core.precursor_transport.decay_heat_groups`.

The report aggregates the solved decay-heat source into:

$$
F_{\mathrm{DH,core}}
=
\frac{\sum_{j\in \mathrm{core}}\sum_g \lambda_gH_{g,j}}
{\sum_j\sum_g \lambda_gH_{g,j}},
\qquad
F_{\mathrm{DH,loop}}
=
1-F_{\mathrm{DH,core}}
$$

and also reports source fractions by configured loop segment. This remains the
reduced-order screening handoff used by `physics_core`.

## Native R-Z Finite-Volume Scalar Transport

The additive `reactor transport <case>` path writes screening precursor artifacts
without replacing `physics_core`. Version 2 uses one cell-average value per field
on a structured axisymmetric R-Z mesh, first-order upwind advection, finite-volume
diffusion, and SSP-RK3 time integration. Only `polynomial_order: 0` is supported;
higher orders are rejected. The scalar equation is:

$$
\frac{\partial C_g}{\partial t}
+
u_z\frac{\partial C_g}{\partial z}
=
D_g\nabla^2_{r,z}C_g
-
(\lambda_g+k_{\mathrm{cleanup}})C_g
+
S_g(r,z).
$$

The axis boundary uses a finite no-flux condition, radial walls use zero
normal flux, and axial boundaries use upwind inlet/outlet fluxes. The native
artifacts are `transport_mesh.json`, `transport_summary.json`, and
`transport_solution.npz`. Reports and the browser show mesh/order/time-step,
CFL, minimum field value, source fractions, and conservation residuals.

## Native Sparse Depletion Matrix

The additive `reactor deplete <case>` path solves constant-rate isotope
evolution with a sparse Bateman matrix:

$$
\frac{d\mathbf{n}}{dt}
=
A(t)\mathbf{n}
+
\mathbf{b}(t),
$$

where `A` contains decay, neutron transmutation, fission-yield production,
online removal, and optional inter-zone transfer terms, while `b` contains
feed/source terms. The rates are constant over a step, so one step applies the
exponential of the augmented operator

$$
\begin{bmatrix}\mathbf{n}(t+\Delta t)\\ s\end{bmatrix}
=
\exp\!\left(
\Delta t\begin{bmatrix}A & \mathbf{b}/s\\ 0 & 0\end{bmatrix}
\right)
\begin{bmatrix}\mathbf{n}(t)\\ s\end{bmatrix}.
$$

The scale $s$ is a power of two that keeps the 1-norm of the feed column at or
below $\max(\lVert A\Delta t\rVert_1, 1)$. It does not change the solution;
without it the feed magnitude (atoms/s) sets the operator norm, which slows
`expm_multiply` and can make the dense exponential wrong by orders of magnitude.

The method depends on the system size $n$ and the stiffness
$\lVert A\Delta t\rVert_1$, and `backend` in the depletion artifacts names the
one that ran:

- `scipy_dense_expm_propagator`: forms the propagator by scaling and squaring,
  with `scipy.linalg.expm` for the scaled operator, and reuses it for equal
  steps. Used for $n \le 200$, and up to $n = 2000$ when
  $n^3 \le 7.5\times 10^4\,\lVert A\Delta t\rVert_1$.
- `scipy_sparse_expm_multiply`: applies
  `scipy.sparse.linalg.expm_multiply` to the sparse CSR operator for every step.
- `none_zero_time_step`: the configured time step is zero, so nothing ran.

Plain squaring loses digits in proportion to $\lVert A\Delta t\rVert_1$, so very
short half-lives combined with long steps would spoil the long-lived nuclides.
The dense route prevents this with one extra state that collects the net loss of
each column of $A$. Every inventory column of the exact extended propagator then
sums to one, and each squaring is followed by a rescaling that restores that
sum. Columns whose magnitudes add up to more than 4 are not rescaled; that needs
a cycle whose branching ratios multiply atoms. The sparse route has no such
correction, and its rounding error does grow with
$\lVert A\Delta t\rVert_1$.

The repo-local test chain lives at
`resources/depletion/tiny_thorium_chain.yaml`, and OpenMC-style XML chain
imports are supported for realistic depletion-chain handoffs.

The native depletion artifacts are `depletion_chain.json`,
`depletion_summary.json`, `depletion_history.json`, and
`depletion_matrix.npz`. Reports and the browser surface the chain source,
isotope count, zone count, matrix nonzeros, inventory deltas, feed/removal
totals, and atom-balance residuals.

The xenon piece remains an explicit proxy:

- xenon follows power with a configurable lag and cleanup removal term.

This model is intended for scenario comparison and qualitative trend studies, not licensing-grade transient prediction.

## Depletion And Cleanup Assumptions

Case configs may now declare an optional `depletion` section to make cleanup assumptions explicit in both steady-state fuel-cycle summaries and transient runs.

The current implementation records:

- `chain`
- `cleanup_scenario`
- `volatile_removal_efficiency`
- `xenon_removal_fraction`
- `protactinium_holdup_days`

These assumptions parameterize reduced-order poison, breeding, and cleanup
proxies. Full native depletion-chain calculations are emitted separately by
`reactor deplete` and are not yet predictor-corrector coupled back into the
transient proxy.

## Salt Chemistry Proxy

The repository now includes a steady-state salt chemistry summary and transient chemistry state variables.

The steady-state chemistry model tracks:

- redox state relative to a target setpoint,
- oxidant/impurity ingress,
- impurity capture and gas stripping,
- a derived corrosion index,
- noble metal plateout fraction,
- and tritium release fraction.

The chemistry proxy computes a corrosion indicator of the form:

$$
I_{\mathrm{corrosion}}
=
1
+ \max(R_{\mathrm{state}}-R_{\mathrm{target}},0)a_{\mathrm{redox}}
+ C_{\mathrm{imp}}f_{\mathrm{impurity}}
$$

with the current implementation using a simple linear impurity penalty.

## Tritium Transport Screen

The tritium model is a reduced-order distribution screen, not an isotope
transport solver. It tracks normalized tritium production and partitions the
inventory into:

- environmental release,
- active removal,
- graphite retention,
- and circulating inventory.

The default closure follows recent 10 MWe TMSR literature: unmitigated systems
can release about one-third of produced tritium, while MSRE-like spray-gas
removal can remove about two-thirds and reduce permeation toward roughly 10%.
Graphite saturation adds a configurable release penalty over operating time.

## Graphite Irradiation Lifetime Screen

The graphite screen uses recent SINAP graphite optimization literature as a
first-pass design check. It reports:

- fuel volume fraction,
- control-channel fraction,
- fast-flux peaking proxy,
- nominal maximum fast flux,
- estimated lifetime against a default `3e22 n/cm2` fast-fluence limit,
- and a pass/watch status against the configured target lifetime.

The screen is intentionally conservative: it highlights when a case should be
sent to a neutronics/thermal-mechanics workflow, rather than replacing that
workflow.

## MSRE Pump-Transient Benchmark Screen

Recent MSRE pump-transient benchmark work compared a simplified
one-dimensional system model with an R-Z porous-medium model and experimental
MSRE pump startup/coastdown data. The repository now reports this as a
validation screen rather than changing the reduced-order solver closure.

The report carries the literature mean-error envelopes:

$$
\epsilon_{\mathrm{startup}} = 11\text{ to }21\ \mathrm{pcm}
$$

$$
\epsilon_{\mathrm{coastdown}} = 5\text{ to }13\ \mathrm{pcm}
$$

It also reports the fraction of tracked salt inventory outside the configured
active-flow channels:

$$
f_{\mathrm{nonactive}}
=
\frac{V_{\mathrm{nonactive}}}
{V_{\mathrm{active}} + V_{\mathrm{nonactive}}}
$$

and the stagnant subset:

$$
f_{\mathrm{stagnant}}
=
\frac{V_{\mathrm{stagnant}}}
{V_{\mathrm{active}} + V_{\mathrm{nonactive}}}
$$

The screen is marked `watch` when non-active or stagnant salt inventory is
present, because one-dimensional early transient reactivity rates may then be
limited by radial distribution or bypass-like flow effects. It is a reporting
and validation-context metric, not a replacement for a spatial
thermal-hydraulic solve.

## Coupled Depletion And Chemistry Terms In The Transient Proxy

The transient model now also tracks:

- fissile inventory fraction,
- protactinium inventory fraction,
- redox state,
- impurity fraction,
- and corrosion index.

The depletion proxy evolves fissile inventory with breeding, burnup, and a sink term:

$$
\frac{df_{\mathrm{fissile}}}{dt}
=
G_{\mathrm{breeding}}
- r_{\mathrm{burn}}P_{\mathrm{fraction}}
- S_{\mathrm{minor\ actinide}}
$$

Protactinium inventory relaxes toward a holdup-time target proportional to breeding rate and power.

The transient reactivity balance now includes additional proxy terms:

$$
\rho_{\mathrm{total}}
=
\rho_{\mathrm{control}}
+ \rho_{\mathrm{temperature}}
+ \rho_{\mathrm{precursor}}
+ \rho_{\mathrm{xenon}}
+ \rho_{\mathrm{depletion}}
+ \rho_{\mathrm{chemistry}}
$$

where `rho_depletion` depends on fissile and protactinium inventory fractions, and `rho_chemistry` depends on redox and impurity state.

## Global Sensitivity Of The Transient Ensemble

`sensitivity` treats an outcome of a transient, such as peak fuel temperature, as
a function $Y=f(X_1,\dots,X_d)$ of the $d=11$ independent perturbations that
`transient-sweep` samples, with the same means, spreads, and bounds. The
first-order index $S_i$ is the share of the variance that $X_i$ explains alone,
and the total effect $S_{Ti}$ includes its interactions:

$$
S_i=\frac{\mathrm{Var}\left(\mathrm{E}[Y\mid X_i]\right)}{\mathrm{Var}(Y)},
\qquad
S_{Ti}=\frac{\mathrm{E}\left[\mathrm{Var}(Y\mid X_{\sim i})\right]}{\mathrm{Var}(Y)}
$$

With independent designs $A$ and $B$ of $N$ rows, and $A_B^{(i)}$ being $A$ with
column $i$ taken from $B$, the estimators are those of Saltelli (2010) and Jansen
(1999), with $\bar f$ and $\mathrm{Var}(Y)$ taken over $A$ and $B$ together:

$$
\widehat{V_i}=\frac1N\sum_{j=1}^{N}\left(f(B)_j-\bar f\right)\left(f(A_B^{(i)})_j-f(A)_j\right),
\qquad
\widehat{V_{Ti}}=\frac1{2N}\sum_{j=1}^{N}\left(f(A)_j-f(A_B^{(i)})_j\right)^2
$$

This costs $N(d+2)$ trajectories. $A$ and $B$ are the two halves of one scrambled
Sobol sequence in $2d$ dimensions. The analysis is repeated over $R$ independent
scrambles, and each reported value is the mean of the repeats with the half-width
$t_{0.975,R-1}\,s/\sqrt R$. The indices are ratios, so they are taken from the
mean numerator and the mean variance over all repeats, and their interval comes
from the repeats' deviations from that ratio. Percentiles use the $2N=n$
trajectories of $A$ and $B$ only. The level $q$ is read between the two order
statistics around position $q\,(n+\tfrac13)-\tfrac23$, counted from zero, which is
nearly free of bias in the tails.

A severity $\sigma$ replaces each control level $u$ set by an event with
$u_0+\sigma(u-u_0)$, where $u_0$ is its nominal value. Fractions, multipliers,
and efficiencies are kept at or above zero, and efficiencies at or below one.

## Scenario Maps

`scenario-map` evaluates the same outcomes on a grid of event values. At the
value $v$ for a control with nominal level $u_0$, the event level $u_m$ farthest
from $u_0$ becomes $v$, and every other level keeps its proportion:

$$
u\;\to\;u_0+(v-u_0)\,\frac{u-u_0}{u_m-u_0}
$$

A return to nominal therefore stays one. The axis `severity` scales all controls
at once, as above, and does so after the other axis has set its value. All points share one scrambled Sobol sample of the 11
perturbations, so two points differ because of the scenario alone. With a limit
$L$ on an outcome, the map also gives $P(Y>L)$, the share of trajectories above it.
The report counts the points where more than 5% of the trajectories lie on the
adverse side of the limit, which is the lower one for the delayed neutron source.

## Current Boundaries And Limitations

This document describes the implemented reduced-order model only. Flow, precursor drift and
kinetics that are resolved in space and coupled exist for one geometry, a box of salt, in a
solver of their own: see [coupled-cavity.md](coupled-cavity.md). For the reactor cases, this
model does not imply:

- transient thermal hydraulics,
- spatially resolved precursor drift or coupled kinetics,
- benchmark-grade depletion or online reprocessing,
- or validated molten-salt-specific closure laws beyond the current first-pass correlations.
