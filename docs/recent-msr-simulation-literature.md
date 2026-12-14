# Recent MSR Simulation Literature Review

This note records the 2024-2026 literature review used to guide the next realism
upgrades in this repository. The implemented changes from this review are the
segmented delayed-neutron precursor transport model, molten-salt property
uncertainty screen, tritium distribution screen, graphite irradiation lifetime
screen, summary-derived deterministic physics-core loop residence handoff, and
static adjoint-shape weighting for flowing-fuel precursor worth. The May 17,
2026 follow-up also made the existing deterministic decay-heat precursor
transport explicit in reports and metrics with core and external-loop segment
source fractions. These implemented equations are documented in
`docs/current-model-equations.md`.

## December 14, 2026 Update

This focused screen covers primary literature published or accepted since the
previous December review. It confirms that the repository's explicit
multi-group precursor and decay-heat transport screens are the appropriate
reduced-order boundary, but does not support a new numerical closure.

| Source and evidence accessed | Finding relevant to this repository | Action |
| --- | --- | --- |
| Lee and Paek, [on-line DNP-drift reactivity observer](https://doi.org/10.1016/j.net.2026.104741), accepted September 2026, publisher pre-proof | During varying-power transients, a static flowing-fuel `beta_eff` conflates ordinary precursor lag with the flow-induced drift channel. The paper's shadow observer uses one differential equation per group and is verified against closed-form references, not MSRE measurements. | Retain the current static, post-processed `beta_eff` and explicitly do not present it as a time-domain drift-reactivity observer. Adding that observer would require an independently verified transient reactivity accounting contract. |
| Li et al., [MSRE loop decay-heat distribution](https://doi.org/10.1016/j.pnucene.2025.106060), *Progress in Nuclear Energy* 191 (2026) 106060 | The coupled flow-transfer-burnup calculation attributes about 40% of equilibrium decay heat to 1 s--1 min nuclides, reports salt-phase decay heat redistribution with flow, and finds that long-lived insoluble nuclides can accumulate on high-surface-area components. Its reported wall, gas, and salt allocations depend on nuclide transport, deposition, and mass-transfer inputs. | Keep the three-group salt-phase decay-heat source partition as a screening result only. Do not infer wall/off-gas heat fractions or add a deposition multiplier without a species inventory, deposition, and geometry model. |
| Deng et al., [RKDG DNP and decay-heat transport](https://doi.org/10.1016/j.applthermaleng.2026.129983), *Applied Thermal Engineering* 289 (2026) 129983 | A higher-order one-dimensional transport treatment reduces numerical diffusion and was checked against MSRE startup, coastdown, and reactivity-insertion data. Its result supports spatially resolved transport, but it is a RELAP5-class solver extension rather than a coefficient source. | No implementation: replacing the repository's implicit finite-volume screen with RKDG would require discretization convergence studies and case-level validation, not a narrow patch. |

The 2025 MSRE pump-transient benchmark remains the most directly reusable
validation context for the present model: it reports 1D-versus-experiment
reactivity error and identifies bypass flow and radial DNP distribution as
early-transient limitations. The source does not make its full transient input
series a drop-in canonical case for this repository. Its published MSRE salt
property uncertainty table is likewise case-specific and is not transplanted
into the TMSR or generic-case defaults.

Source: Elhareef et al., [MSRE pump-transient benchmark](https://doi.org/10.1080/00295639.2025.2475650), *Nuclear Science and Engineering* (2025).

Result: no code, configuration, or test change is warranted in this run. The
current documentation continues to distinguish reduced-order transport and
screening from coupled depletion, deposition, and transient-reactivity models.

## October 28, 2026 Update

This targeted refresh checks primary publisher and laboratory records available
through October 28, 2026. It is not an exhaustive systematic review. The earlier
addenda below are historical; the current numerical contract in
[numerical-integrity.md](numerical-integrity.md) takes precedence over their
older descriptions of adjoint weighting and coupled behavior.

| Source and evidence accessed | Finding relevant to this repository | Action |
| --- | --- | --- |
| Stempniewicz et al., [MSRE SPECTRA/SUE property sensitivity](https://doi.org/10.1080/00295450.2026.2700691), published online July 29, 2026; publisher abstract | Conductivity dominates the reported HTC sensitivity; viscosity contributes negatively and heat capacity positively. These rankings belong to the studied conditions. | Add an opt-in correlation-based property screen that includes viscosity and publishes signed sensitivities. Do not treat the paper's rankings as universal coefficients. |
| Walker et al., [structural coherence and ML interatomic potentials](https://doi.org/10.1007/s10765-026-03842-3), October 2026; [ORNL abstract and publication metadata](https://impact.ornl.gov/en/publications/integration-of-a-structural-coherence-model-with-a-semi-universal/) | A chloride-salt conductivity proof of concept combines atomistic structure with thermal-property inputs; experimental comparison remains important. | Retain composition-specific property provenance. Do not transplant chloride predictions into fluoride fuel cases. |
| [Development of integrated system-level analysis capabilities in SAM](https://doi.org/10.1016/j.nucengdes.2026.115082), October 2026; [ORNL publication record](https://impact.ornl.gov/en/publications/development-of-integrated-system-level-analysis-capabilities-in-s/) | Integrated species, precursor drift, decay heat, corrosion and thermal hydraulics remain active system-model developments. | Keep coupled species/chemistry work deferred; the existing one-way screening model does not acquire SAM capability from this review. |
| [Active-learned potentials in thorium molten salts](https://doi.org/10.1103/4dsc-6432), June 2026; publisher abstract | Actinide-induced structure changes can increase viscosity and reduce conductivity relative to the carrier salt. | Do not replace fuel-mixture properties with carrier-salt constants on the basis of composition similarity alone. No numerical fit was imported. |

The accessible abstracts and metadata support the decisions above, but do not
provide a complete case-matched coefficient dataset. No new plant operating
point, cross-section library, corrosion rate, or validation acceptance band is
inferred from them. The [official ORNL MSD site](https://msd.ornl.gov/) confirms
the database naming and property role; it does not prove that a newer dataset
has been downloaded into this repository.

Implemented changes:

- `property_uncertainty.heat_transfer_model: dittus_boelter_fixed_mass_flux`
  enables a first-order sensitivity screen derived from the repository's existing
  turbulent heating correlation. It includes viscosity and feeds the existing
  transient-sweep heat-sink multiplier, subject to its existing floor and explicit
  ensemble overrides. This is a local property screen,
  not reproduction or validation of SPECTRA/SUE.
- The default remains `legacy_rss_screen`. No canonical case is opted in without
  establishing its flow regime and fixed-flow assumptions. Reports now state the
  selected model, signed sensitivities and applicability limits.
- Source uncertainty is automatically reused only when finite, nonnegative and
  explicitly within its temperature range. Extrapolated/unknown-range uncertainty
  falls back to an explicit case assumption or the existing default band, with
  the exclusion reason recorded. The fallback is not a validated extrapolation
  uncertainty, nor a conservative bound. Central property evaluation still obeys
  the existing provider's extrapolation policy. Temperature applicability alone
  does not establish composition applicability.

See [the implemented equations](current-model-equations.md#heat-transfer-property-uncertainty-refresh)
for derivation, assumptions and opt-in configuration. Tests compare the signed
elasticities with direct perturbations of the dimensional correlation and cover
source exclusion, explicit overrides, and report visibility. These are software
verification checks; MSRE/plant validation maturity is unchanged.

## July 3, 2026 Addendum

This follow-up screened recent primary sources from the last 24 months with
focus on liquid-fueled MSR thermal hydraulics, flowing-fuel neutronics,
delayed-neutron precursor transport, species transport, chemistry, depletion,
validation, and reporting. The main checked items were Deng et al.'s 2026
RELAP5/RKDG delayed-neutron and decay-heat precursor transport paper, the 2026
MSR code-to-code benchmark by Pfahl et al., the 2025 MSRE validation study for
Squirrel/Griffin/Pronghorn, the 2025 MSRE pump-transient benchmark by Elhareef
et al., the 2025/2026 official INL Virtual Test Bed MSRE lower-plenum CFD
documentation, and the 2025 Acierno et al. reduced-order MSFR transport work.

Repository assessment: no additional focused implementation is warranted beyond
the changes already captured in the May 2026 review. The recent sources keep
pointing in the same direction: reduced-order MSR tools should propagate
explicit loop residence, multi-group DNP transport, decay-heat precursor
transport, and validation caveats tied to MSRE pump and plenum behavior. Those
are now already represented in this repository's current precursor, decay-heat,
validation-screen, and reporting paths.

The remaining scientific gaps still require larger architecture changes rather
than a safe narrow patch:

- Species transport: recent Griffin/Mole, ThorFPMC, and related multiphysics
  work still implies a finite-volume nuclide/species inventory model with
  cleanup and removal coupling, not a documentation-only coefficient tweak.
- Chemistry: recent public work remains either mechanistic corrosion research or
  broad coupled-chemistry statements, without a small peer-reviewed closure that
  can defensibly replace the current redox/impurity screening proxy.
- Depletion: recent online-processing and multi-point depletion results still
  imply zone-coupled inventory transport with reaction-rate feedback, beyond the
  repository's present constant-rate sparse matrix screen.
- Validation: the official VTB MSRE lower-plenum CFD model strengthens the case
  for future inlet-profile and bypass-aware calibration, but the repository does
  not yet have a radial lower-plenum or resolved inlet-distribution model to
  tune against it.

Result: no repository code/config/test change was made in this follow-up. The
current reduced-order architecture remains directionally aligned with the newest
public science, while the next material upgrades still require larger
species-transport, chemistry, or depletion coupling work rather than an
incremental patch.

The May 2026 refresh prioritized primary or official-lab sources published since
2024-05-17. It did not identify a reason to replace the repository's
reduced-order architecture, but it did support focused implementation upgrades:
the deterministic finite-volume physics-core precursor handoff now uses
summary-derived external-loop residence time instead of a fixed nominal loop
time, and its reported delayed-neutron worth now weights the flowing precursor
source by the deterministic adjoint/shape importance profile. A May 2026
follow-up added an MSRE pump-transient benchmark screen so reports carry the
published one-dimensional model error envelope and flag bypass-like salt
inventory that can limit early transient reactivity predictions.

## May 17, 2026 Follow-Up

The latest 24-month screen found one focused implementation opportunity rather
than a need to replace the repository's architecture. Deng et al. published a
2026 RELAP5/RKDG kinetics module that solves delayed-neutron precursor transport
and a simplified decay-heat model consistently over primary-loop control
volumes, validating against MSRE startup, coastdown, and reactivity-insertion
tests before applying the model to MSBR transients. Acierno et al. separately
reported MSFR reduced-order thermal-fluid work that carries both six DNP groups
and three decay-heat precursor groups for future multiphysics coupling. The
repository already had a finite-volume decay-heat precursor screen inside
`physics_core`, but it was not visible enough to users.

Repository action: expose the decay-heat precursor model as a first-class
transport report, add literature source metadata, report core versus
external-loop source fractions, identify the dominant loop segment, publish
summary metrics, validate configured decay-heat groups, and document the
equations. This remains a reduced-order finite-volume screen, not the high-order
RKDG method from the 2026 paper.

Sources: https://doi.org/10.1016/j.applthermaleng.2026.129983 and
https://doi.org/10.1080/00295450.2025.2530813

Other checked items did not justify narrow code changes. The 2026 thermal-MSR
code-to-code benchmark by Pfahl et al. reinforces the existing DNP drift,
temperature-feedback, and simplified heat-exchanger direction. The 2026
multi-point depletion model by Elhareef and Wu is important for future
depletion work but would require a connected-cell isotope inventory matrix, not
a small patch. INL Virtual Test Bed MSRE lower-plenum CFD documentation
supports future channel inlet/profile validation, while the current repository
does not yet have a radial lower-plenum model to calibrate.

Sources: https://doi.org/10.1016/j.nucengdes.2026.114790,
https://doi.org/10.3390/jne7010017, and
https://virtualtestbed.inl.gov/msr/msre/lp_nekrs_model.html

## May 2026 Model Impact Assessment

The review screened each model area named in the May 2026 task and separated
science that changed the repository from science that should remain roadmap
context until higher-fidelity data or architecture exists.

| Area | Usefulness assessment | Repository action |
| --- | --- | --- |
| Reduced-order thermal hydraulics | Recent RELAP5-TMSR, SyTH, and RESTA3D work reinforces explicit loop residence, flow-fraction scaling, and finite-volume handoff patterns. The repo already had the core reduced-order closures, so the material gap was not a new TH correlation but better residence propagation into coupled precursor outputs. | Kept the reduced-order TH architecture. Used summary-derived loop residence in the deterministic precursor handoff. |
| Neutronics handoffs | Squirrel and Griffin/Pronghorn/Squirrel MSRE validation work shows that point-kinetics reductions for liquid fuel should account for spatial source importance when precursor material moves out of high-worth regions. | Changed deterministic `physics_core.beta_eff` to use static adjoint-shape-weighted flowing precursor source, while preserving `unweighted_beta_eff` for comparison. |
| Delayed-neutron precursor transport | New and recent DNP studies consistently support multi-group moving precursor treatment with core/external-loop residence effects. The existing segmented six-group model is directionally appropriate, but its deterministic handoff needed a worth-weighted metric. | Added cell-level delayed-neutron source fractions and the adjoint-weighted flowing-fuel worth report. |
| Species transport | Mole/Griffin and ThorFPMC results show that fission-product migration, decay heat, xenon poison, source term, and online removal are coupled. That is scientifically relevant, but a real implementation would require a finite-volume species inventory model rather than a narrow patch. | No code change in this pass. Kept as roadmap context; current xenon, cleanup, and tritium pieces remain screening proxies. |
| Chemistry | Recent multiphysics and fission-product transport work supports coupling chemistry, cleanup, and species state. The available public findings did not provide a small defensible replacement for the current redox/impurity/corrosion proxy. | No chemistry model change. Existing chemistry outputs remain explicitly labeled as proxy/screening values. |
| Depletion | Current literature points toward online processing and inventory-control coupling, but implementing that well would require depletion-chain transport or SaltProc-style integration beyond this reduced-order patch. | No depletion code change. Existing depletion fields remain assumption metadata and reduced-order transient terms. |
| Validation | MSRE remains the strongest public validation anchor, and recent CAD/CSG OpenMC plus Squirrel/Griffin/Pronghorn work increases confidence that MSRE pump and natural-circulation cases are the right next validation targets. | No new benchmark dataset was added in this pass. The literature note now records the validation relevance and the implemented metric can be compared against MSRE flowing-fuel delayed-neutron worth studies. |
| Reporting | The original repository outputs reported precursor loss but not an importance-weighted delayed-neutron worth. It also lacked a concise validation note for the expected error of one-dimensional MSRE pump-transient reductions and did not surface decay-heat precursor source partitioning. | Reports now expose weighted `beta_eff`, `beta_eff_basis`, `unweighted_beta_eff`, `delayed_neutron_flow_loss_pcm`, precursor-coupling fractions, decay-heat precursor core/loop/segment source fractions, and an MSRE pump-transient benchmark screen with startup/coastdown error bands and non-active salt inventory fractions. |

## Main Findings

- Lee et al. coupled Mole species transport with Griffin neutronics for the MSRE
  and explicitly tracked six delayed-neutron precursor groups with position- and
  flow-dependent primary-loop velocity. Their results reinforce that MSR
  neutronics should not treat delayed precursors as stationary-core inventory.
  Source: https://doi.org/10.1016/j.nucengdes.2023.112824

- Chen et al. used RELAP5-TMSR with one-dimensional DNP transport for MSBR
  transients and reported strong coupling among DNP redistribution, temperature
  feedback, and reactor power, especially in primary-flow transients. This
  supports making flow fraction act directly on precursor residence times.
  Source: https://doi.org/10.3390/en18030670

- Abuqudaira et al. compared reduced, conventional six-group, and expanded DNP
  representations for thermal-spectrum MSRs. Their conclusion that reduced DNP
  models can distort reactivity loss and transient power response argues for a
  configurable multi-group model rather than a single precursor lag.
  Source: https://doi.org/10.1016/j.anucene.2025.111461

- Pecora et al. derived one-dimensional delayed-neutron and decay-heat precursor
  transport equations in the SyTH system thermal-hydraulics model. The paper is
  a useful next step for extending this repository from a two-region model to
  finite-volume loop segments with physically meaningful residence times.
  Source: https://doi.org/10.13182/MC25-47271

- Elhareef and Wu benchmarked a consistent point-reactor kinetics method against
  MSRE reactivity insertion and natural-circulation tests while solving delayed
  precursor concentration as part of the thermal-hydraulics/species-transport
  model. This reinforces treating loop residence and flow as first-class inputs
  to the precursor handoff, not as a hard-coded constant.
  Source: https://doi.org/10.1016/j.anucene.2025.111366

- Elhareef et al. developed a peer-reviewed MSRE pump-transient benchmark using
  simplified one-dimensional and R-Z porous-medium models. The reported mean
  reactivity-response errors for the one-dimensional model were 11-21 pcm for
  pump startup and 5-13 pcm for coastdown, while the higher-order model improved
  the early transient rate by resolving radial salt distribution and bypass
  flow. This directly motivated the new `msre_pump_transient_benchmark` report
  section and the non-active salt inventory metrics.
  Source: https://doi.org/10.1080/00295639.2025.2475650

- Pfahl et al. developed the MOOSE-based Squirrel point-kinetics solver and
  emphasized that liquid-fuel transient reactivity should weight moving delayed
  neutron precursors by a static adjoint or neutron-shape importance function
  when reducing spatial dynamics to a point-kinetics handoff. A related
  DTU/INL/Idaho National Laboratory validation study compared Squirrel, Griffin,
  and Pronghorn against MSRE zero-power pump transients and natural-circulation
  tests; it reported good agreement for point and spatial dynamics models and
  quantified roughly 35% flowing-fuel delayed-neutron worth loss in MSRE cases.
  This directly motivated the new deterministic `physics_core` adjoint-weighted
  delayed-neutron worth report.
  Sources: https://doi.org/10.1080/00295639.2025.2494182 and
  https://doi.org/10.3389/fnuen.2025.1617048

- Yilmaz et al. compared CAD and CSG OpenMC models for the MSRE and reiterated
  that MSRE remains one of the few high-value validation anchors for liquid-fuel
  MSRs. This supports the repository's MSRE benchmark-harness direction but did
  not justify a reduced-order model change by itself.
  Source: https://doi.org/10.3389/fnuen.2024.1385478

- Chen et al. developed and verified ThorFPMC for coupled fission-product
  transport, highlighting that source term, decay heat, shielding, xenon poison,
  and online removal are all affected by species migration. This points to a
  future replacement for the current xenon and cleanup proxies.
  Source: https://doi.org/10.3390/en17215448

- Holler et al. presented a multiphysics and uncertainty framework for
  liquid-fueled MSRs using coupled thermal hydraulics, neutronics, inventory
  control, species distribution, optimization, and UQ. This supports the repo's
  existing transient-sweep direction and suggests that future improvements should
  keep uncertainty metadata near each closure.
  Source: https://doi.org/10.3390/app14177615

- Davidson et al. showed that accounting for moving delayed-neutron precursors
  can materially change activation source terms for primary heat-exchanger
  components in MSBR shielding calculations. This broadens the relevance of DNP
  transport beyond reactor kinetics into maintenance dose and component
  activation handoffs.
  Source: https://doi.org/10.1016/j.anucene.2023.110276

## China Thorium And TMSR Leads

- Wang et al. extended RESTA3D for MSR transient safety analysis with
  multi-channel thermal hydraulics, delayed-neutron precursor transport, and
  few-group cross sections generated by TMSR-LINK/OpenMC. Their public 2 MWth
  TMSR operating point reports 696 active fuel channels, 873 K inlet, 893 K
  outlet, 55 kg/s fuel-salt mass flow, and 55.25 s residence time outside the
  core. This directly motivated the new loop-segment precursor model and the
  source-linked benchmark operating-point dataset.
  Source: https://doi.org/10.3390/en19040964

- Poo summarized China's Wuwei TMSR milestones: first criticality in October
  2023, 100% operating capacity in June 2024, and reported thorium-to-uranium
  conversion in November 2025. This turned the TMSR-LF1 benchmark note from a
  purely surrogate context into a partially literature-backed operating-point
  record.
  Source: https://doi.org/10.1093/nsr/nwaf509

- Zeng et al. simulated tritium distribution in a 10 MWe TMSR and found that
  unmitigated tritium can substantially permeate out of the system, while
  MSRE-like spray-gas removal can remove roughly two-thirds and lower permeation
  toward about 10%. This motivated the normalized tritium distribution screen.
  Source: https://doi.org/10.1016/j.anucene.2023.110272

- Kang et al. optimized small modular TMSR core parameters to flatten fast
  neutron flux and extend graphite lifetime, using a graphite fast-fluence
  limit around `3e22 n/cm2` above 0.05 MeV. This motivated the fuel-volume,
  control-channel, and fast-flux peaking screen.
  Source: https://doi.org/10.3390/jne5020012

- Zhong et al. compared TMSR graphite component deformation and reported that a
  hexagonal prism assembly deformed more slowly than a round-channel assembly
  under comparable conditions. This informed the optional graphite assembly
  credit used by the screening model.
  Source: https://doi.org/10.3390/en17112469

- Wang et al. propagated FLiNaK thermophysical-property uncertainties through a
  TMSR-SF0 RELAP5 model and reported default 95% bands of 2% density and 10%
  heat capacity, conductivity, and viscosity, with about 10 C uncertainty in
  core outlet temperature. This is now the default property-uncertainty screen.
  Source: https://doi.org/10.1016/j.net.2023.11.016

## Implemented Scope

The implemented models are intentionally reduced-order bridges:

- six configurable DNP groups,
- core plus configurable external-loop segment inventories,
- summary-derived external-loop residence time for deterministic
  finite-volume precursor handoffs,
- adjoint-shape-weighted deterministic beta-effective and flowing-fuel delayed
  neutron loss metrics,
- three-group decay-heat precursor source partitioning over the same
  finite-volume core and external-loop cells,
- implicit advection-decay stepping for numerical stability,
- residence-time scaling with transient flow fraction,
- cleanup removal weighted by loop segment,
- core delayed-neutron source fraction reported into transient history and
  summaries.
- property uncertainty bands in run summaries and transient sweeps,
- normalized tritium production/distribution accounting,
- and graphite fast-flux/lifetime screening metrics.
- and the MSRE pump-transient validation screen for one-dimensional reactivity
  response limits and bypass-like inventory awareness.

It is still not a spatial neutron kinetics solve, a Mole/Griffin coupling, a
RELAP5-class system model, or a finite-volume species-transport solver. The next
scientifically natural step is to calibrate these screens against open
cross-code outputs and, where data are available, measured operating histories.
