# Transient Scenarios

How to write a transient scenario, what the shipped ones contain and where their
numbers come from, and what the reduced-order model can and cannot say about
each. The model itself is described in
[current-model-equations.md](current-model-equations.md#reduced-order-transient-proxy).

## Writing A Scenario

Scenarios live in `transient.scenarios` of a
[case file](../configs/cases/README.md). The first one is the default.

```yaml
- name: pump_trip_with_operator_action
  basis: "Assumption: values chosen for this example."
  duration_s: 600.0
  time_step_s: 0.1
  events:
    - { time_s: 5.0, reactivity_step_pcm: 20.0 }                              # a step
    - { time_s: 10.0, coastdown_time_constant_s: 5.0, flow_fraction: 0.2 }    # moves over time
    - { time_s: 60.0, ramp_s: 30.0, reactivity_step_pcm: -100.0 }
```

An event sets one or more controls: `reactivity_step_pcm`, `flow_fraction`,
`heat_sink_fraction`, `cleanup_multiplier`, `sink_temp_offset_c`,
`redox_setpoint_shift_ev`, `impurity_ingress_multiplier`, and
`gas_stripping_efficiency`. A value is the new level, not a change:
`reactivity_step_pcm: 0` takes out what an earlier event put in. A control keeps
its level until another event sets it.

Without a shape key, an event is a step. With one, its controls move from their
level at that moment, $u_0$, to the value in the event, $u_1$:

$$
u(t)=u_1+(u_0-u_1)\,r(t-t_0)
$$

| Key | $r(t)$ | Ends | Typical use |
| --- | --- | --- | --- |
| `ramp_s: T` | $1-t/T$ | after $T$ | valve closure, rod motion, load change |
| `exponential_time_constant_s: tau` | $e^{-t/\tau}$ | after $20\tau$, with $2\times10^{-9}$ of the change left | approach to an equilibrium |
| `coastdown_time_constant_s: tau` | $1/(1+t/\tau)$ | never | pump coastdown |

The coastdown is the speed of a rotor that only friction slows down, with a
torque proportional to the square of the speed: $I\dot\omega=-k\omega^2$ gives
$\omega=\omega_0/(1+t/\tau)$ with $\tau=I/(k\omega_0)$. It has a long tail: after
$10\tau$, 9% of the change is still to come.

**Overlap.** A later event on the same control, step or not, ends an unfinished
move there and starts from the level it had reached. When two events on one
control have the same time, the later one in the list wins. The other controls of
the interrupted event carry on.

**Daily patterns.** `schedule` repeats a list of events, whose times count from
the start of each cycle:

```yaml
  schedule:
    start_s: 0.0        # optional
    period_s: 86400.0
    cycles: 3
    events:
      - { time_s: 50400.0, ramp_s: 3600.0, heat_sink_fraction: 0.5 }
      - { time_s: 82800.0, ramp_s: 3600.0, heat_sink_fraction: 1.0 }
```

All cycles have to fit into the scenario, and every event, with its ramp, into
one cycle. A scenario may have both `events` and a `schedule`; the overlap rule
applies between them, with the schedule counting as the later part of the list.

**`basis`** is one line that says which numbers have a source and which are
assumptions. It is copied into the result bundle. Loading a case fails on unknown
keys, on two shape keys in one event, on a ramp that ends after the scenario, and
on a ramp of `gas_stripping_efficiency` without an earlier event on it, because
its nominal value comes from the `chemistry` section.

## How A Move Is Integrated

When a scenario is resolved, each move becomes one plain step event per time step,
holding the mean of the control over that step. Every integrator therefore sees
ordinary events. A bundle lists the events as the case declares them, with a
schedule written out, and `event_count` counts those.

- The error from holding the mean over a step falls by a factor of 4 when the step
  is halved.
- The model as a whole does not converge that fast. Its temperatures and power
  use an explicit Euler step, so its error falls by a factor of 2.

The steps of the scenarios below are at most 56% of the fastest first-order
response of their case, the power response of 1.8 to 2.5 s, and much shorter
where the event is fast. Integrating each of them again with half the step moved
the peak fuel temperature by less than 0.4 C. The largest difference at any one
moment was 1.0 C, during the fast part of the `tmsr_lf1_core` blackout. The
three-day run was compared over its first day only.

## What The Model Leaves Out

These limits apply to every scenario below.

- **No decay heat.** After power falls, nothing keeps heating the salt. A loss of
  heat sink or a blackout looks milder here than it is: published studies find
  that decay heat then sets the temperature rise. The model settles at a constant
  temperature where a real plant would keep heating up unless something removes
  the heat.
- **No point kinetics.** Power moves towards $1+\rho/\rho_{\mathrm{scale}}$ with a
  time constant of about 2 s, between 2% and a configured maximum. There is no
  prompt jump and no prompt criticality, so power peaks after a reactivity
  insertion are too low.
- **A floor under heat removal.** The heat-sink fraction counts as at least 15%,
  and the product of flow and heat-sink fraction as at least 5%. A total loss of
  heat sink therefore still removes heat. A blackout ends with the same heat
  removal whether the flow stops at 10% or 20%.
- **Flow is an input.** Natural circulation is not calculated. The flow at which a
  coastdown levels off is part of the scenario. The model never goes below 5%.
- **Response times do not depend on flow.** Fuel temperature follows its target
  with the same 6 to 8 s at 10% flow as at full flow. Real salt needs longer to
  pass through the core, so the peak after a fast flow loss is overstated.
- **One temperature each for fuel, graphite, and coolant.** There is no cold leg,
  no freezing, and no metal temperature.
- **Xenon follows power** with a time constant of 220 to 240 s. Iodine, and the
  hours that real xenon takes, are missing.

In an ensemble, every sample starts from the nominal state although its
perturbed parameters have another steady state, which it reaches within about
10 s. With no event at all, that gives a 95th percentile of the peak fuel
temperature of 712 C (`tmsr_lf1_core`), 702 C (`immersed_pool_reference`), and
716 C (`flagship_grid_msr`). A scenario whose peak is no higher than that says
nothing about its event.

Over days the chemistry moves by itself, too: with no event, the corrosion index
rises from about 1.04 to between 1.14 and 1.17 within 40 hours. Reactivity drifts
by about 0.1 pcm.

## The Library

Peak fuel temperatures are those of the deterministic integrator, and in brackets
the highest in a sweep of 32 samples (seed 42) with the Python reference. Steady
fuel temperature is 700 C, and 690 C in
`immersed_pool_reference`. The power column gives the lowest or highest power on
the way and the power at the end, as fractions of full power. All moves start at
10 s, and at one hour in the xenon scenarios. Letters in brackets refer to the
[sources](#sources).

### Unprotected loss of flow

`unprotected_loss_of_flow`: the fuel pumps stop, nothing else changes, no rod moves.

| Case | Input | Duration / step | Peak fuel C | Power: lowest, end |
| --- | --- | --- | --- | --- |
| `tmsr_lf1_core` | in 10 s [A], linear and to 20% (assumptions) | 1800 s / 0.05 s | 892.8 (914.6) | 0.23, 0.46 |
| `immersed_pool_reference` | coastdown, 5 s, to 20% (assumption) | 1800 s / 0.05 s | 812.6 (830.5) | 0.46, 0.46 |
| `flagship_grid_msr` | exponential, 20 s [B], to 10% [C] | 1800 s / 0.05 s | 790.0 (811.3) | 0.18, 0.19 |

Can say: temperature feedback alone brings the power down towards what the
remaining flow carries, and how the peak depends on the speed of the coastdown.
In the first two cases precursors that stay near the core add reactivity at first,
so power rises slightly before it falls.

Cannot say: how low the flow really falls, or how hot the salt gets on its way
through a slow core. In source A the pump stops completely and the reactor is at
zero power; only the 10 s is taken from it. In source B the flow goes down to
0.1%. The 10% of source C is an arbitrary minimum, which supposes that something
like a pony motor keeps it up. Source D finds 38% power after a flow loss to 10% within 1 s in a 2250 MWt
MSBR, twice what the flagship model gives.

`tmsr_lf1_core` and `immersed_pool_reference` stop at 20% for a reason. At 10%
their precursor return, delayed by the slow loop, drives a power oscillation. In
`immersed_pool_reference` it does not die out. In `tmsr_lf1_core` the nominal run
settles within about 1000 s, but about 40% of the samples of an ensemble keep
oscillating to the end. Halving the step changes neither. Those two cases have a
core residence time of only 0.05 s in the steady-state summary, so this is a
property of the model and not a prediction.

### Unprotected loss of heat sink

`unprotected_loss_of_heat_sink`: heat removal collapses while the fuel circulates.

| Case | Input | Duration / step | Peak fuel C | Power: lowest, end |
| --- | --- | --- | --- | --- |
| `tmsr_lf1_core` | linear in 1 s to zero [E] | 1800 s / 0.05 s | 853.9 (872.3) | 0.19, 0.31 |
| `immersed_pool_reference` | exponential, 1 s [F], to zero | 1800 s / 0.05 s | 839.3 (857.1) | 0.17, 0.31 |
| `flagship_grid_msr` | in 10 s to 10% [D], linear (assumption) | 1800 s / 0.05 s | 816.8 (835.7) | 0.19, 0.27 |

Can say: the first tens of seconds, in which feedback shuts down most of the
fission power, and how that depends on the feedback coefficients.

Cannot say: anything after that. All three inputs end below the 15% floor, so
every sample ends at that floor, and with no decay heat the temperature settles.
Source E reaches 1200 C after 17 minutes in an adiabatic 3 GW fast reactor. Source
D reduces the secondary flow, and taking heat removal as proportional to it is an
assumption; it finds 16% power at the end.

### Reactivity insertion

| Case and scenario | Input | Duration / step | Peak fuel C | Power: highest, end |
| --- | --- | --- | --- | --- |
| `tmsr_lf1_core`, `control_rod_withdrawal` | +479 pcm in 225 s, as nine ramps [G] | 900 s / 0.05 s | 752.0 (773.5) | 1.53, 1.49 |
| `immersed_pool_reference`, `fuel_addition` | +120 pcm [H], exponential, 30 s (assumption) | 900 s / 0.1 s | 702.4 (716.2) | 1.13, 1.12 |
| `flagship_grid_msr`, `reactivity_ramp` | +50 pcm in 30 s [I] | 900 s / 0.1 s | 706.5 (722.4) | 1.07, 1.06 |

The rod scenario follows the worth table of source G, one 25 s ramp for each 20 cm
at its fastest speed of 0.8 cm/s. The source starts from 105% power and trips the
reactor after 53 s; here nothing trips it. The time constant of the fuel addition
stands for mixing in the pump bowl, which source H describes without a number.

Can say: the final temperature and power at which feedback balances the insertion.

Cannot say: the power peak. For the same +50 pcm ramp source I gives a peak of
about 130% in a 1000 MWe MSBR, against 107% here.

### Overcooling

`overcooling`: the salt behind the heat exchanger gets colder.

| Case | Input | Duration / step | Lowest fuel C | Power: highest, end |
| --- | --- | --- | --- | --- |
| `tmsr_lf1_core` | 20 C linear in 10 s [A] | 1000 s / 0.1 s | 697.2 | 1.03, 1.02 |
| `immersed_pool_reference` | 50 C linear in 30 s (assumption) | 1000 s / 0.1 s | 683.4 | 1.07, 1.06 |
| `flagship_grid_msr` | 100 C exponential, 1 s [F] | 1000 s / 0.05 s | 687.0 | 1.16, 1.14 |

The peak fuel temperature is the starting one in all three (highest of 32 samples:
712.8, 702.1, and 716.4 C), so look at power.

Can say: the direction and rough size of the power rise at full power.

Cannot say: whether salt freezes, which is the main concern in practice, or what
happens from low power, where overcooling is worst [E]: the model always
starts at full power. It passes on only a quarter of a sink temperature change to
the fuel. In source A the drop is at the core inlet, so the same 20 C is a weaker
disturbance here.

### Station blackout

`station_blackout`: flow and heat sink are lost together, with the shapes of the
two scenarios above, and nothing corrects it. In the MSRE study behind it [J] both
salt pumps and the radiator fan trip at once, but the radiator damper stays open.
Taking the whole heat sink away is an assumption.

| Case | Duration / step | Peak fuel C | Power: lowest, end |
| --- | --- | --- | --- |
| `tmsr_lf1_core` | 3600 s / 0.05 s | 893.0 (914.9) | 0.06, 0.12 |
| `immersed_pool_reference` | 3600 s / 0.05 s | 904.4 (928.7) | 0.05, 0.12 |
| `flagship_grid_msr` | 3600 s / 0.05 s | 838.1 (859.9) | 0.08, 0.10 |

Can say: the first minute. For a few seconds the power target reaches its 2% limit
in all three cases (3 to 7 s in total).

Cannot say: the grace period, which depends on decay heat against passive cooling.
The model's floor leaves 5% of the full-power cooling in place. The passive system
of the real TMSR-LF1 is designed for 2% of full power [K].

### Loss of xenon removal

`loss_of_xenon_removal`: gas stripping stops and Xe-135 builds up for 39 hours.

**The reactivity in this scenario is imposed, not calculated.** The model's own
xenon state cannot show the event: setting `cleanup_multiplier` to zero for
40 hours changes it by less than 0.0002, or about 0.02 pcm, and
`gas_stripping_efficiency` acts on impurities only.

- Size: 540 pcm. A study of the 350 MWth MSR-FUJI puts Xe-135 at 0.6% without
  removal and 0.06% with 90% removal [L]. That is a preprint, and it cites a
  private communication. The MSRE shows how uncertain such a number is: 1.08% was
  predicted without circulating bubbles, and 0.26 to 0.28% was measured in
  operation [M].
- The model's own xenon still follows power down and gives back 58 to 76 pcm by the
  end, so slightly less than the imposed reactivity acts.
- Speed: a time constant of 47,782 s, which is a half-life of 552 minutes [M]
  divided by $\ln 2$. This leaves out burnup of xenon, which would make the
  approach faster.

| Case | Duration / step | Lowest fuel C | Power at the end |
| --- | --- | --- | --- |
| `tmsr_lf1_core` | 40 h / 1 s | 648.4 | 0.47 |
| `immersed_pool_reference` | 40 h / 1 s | 640.8 | 0.48 |
| `flagship_grid_msr` | 40 h / 1 s | 642.8 | 0.42 |

`xenon_removal_outage_and_recovery`, for `flagship_grid_msr` only, runs 48 h:
stripping is lost for 24 h and then takes the xenon out again with a time constant
of 1 h (assumption). Power falls to 0.48 and returns to 1.00 without passing it.

The peak fuel temperature is the starting one in all four. The highest of 32
samples, 712.9 C, 702.2 C, and 716.2 C for both flagship scenarios, comes from the
start of the ensemble and not from the event.

Can say: how far power and temperature drift when nobody compensates, and how
that depends on the feedback coefficients.

Cannot say: how much xenon there is, or how it responds to the falling power.

### Three days of load following

`three_day_load_following`, for `flagship_grid_msr` only: 14 h at full load, 1 h
down, 8 h at half load, 1 h up, three times. The pattern is that of a study of
MSR-FUJI [L], which leaves xenon out and follows the load with the fuel flow.

Here the heat sink goes to 50% while -232 pcm of rod reactivity moves with it.
That value is tuned so that this model holds 50% power at the nominal fuel
temperature. It is not a plant value. Duration 72 h, step 1 s, peak fuel 700.6 C,
power between 0.50 and 1.00. The highest of 32 samples, 716.2 C, again comes from
the start of the ensemble.

Can say: how uncertain feedback and worth spoil such a fixed rod programme over
three days.

Cannot say: anything about xenon during the cycles, thermal fatigue, or steam
temperature.

## Cost

| Scenario | Time steps | Trajectory-steps at 4,194,304 samples |
| --- | --- | --- |
| `flagship_grid_stress`, the longest before | 3,600 | $1.5\times10^{10}$ |
| `overcooling` | 10,000 to 20,000 | $4.2$ to $8.4\times10^{10}$ |
| losses of flow or heat sink | 36,000 | $1.5\times10^{11}$ |
| `station_blackout` | 72,000 | $3.0\times10^{11}$ |
| `loss_of_xenon_removal` | 144,000 | $6.0\times10^{11}$ |
| `three_day_load_following` | 259,200 | $1.1\times10^{12}$ |

Measured rates are in [gpu-acceleration.md](gpu-acceleration.md).

A run of more than 3,600 steps records only about that many of them in its history.
The peaks of `transient` and the maxima over all samples of a sweep still come from
every step; the peaks of a sweep's percentile bands come from the recorded steps.
The three-day run takes about 40 s in `transient`.

## Sources

| Key | Source | Read as |
| --- | --- | --- |
| A | [Energies 19 (2026) 964](https://www.mdpi.com/1996-1073/19/4/964): RESTA3D, 2 MWth TMSR | web page, through a text extractor |
| B | [ORNL/TM-2018/876](https://info.ornl.gov/sites/publications/Files/Pub111804.pdf): 750 MWt MSDR model, decay constants of 1/20 and 1/40 per second | PDF text |
| C | [ORNL-TM-2927](https://moltensalt.org/references/static/downloads/pdf/ORNL-TM-2927.pdf): 1000 MWe MSBR, arbitrary minimum flow of 10% | PDF text (scan) |
| D | [Energies 18 (2025) 670](https://mdpi.com/1996-1073/18/3/670): 2250 MWt MSBR | web page, through a text extractor |
| E | [Gerardin et al., PHYTRA4 (2018)](https://lpsc.in2p3.fr/wp-content/uploads/2025/01/Full-Paper-PHYTR4-SS4-002-MSFR.pdf): 3 GWth MSFR | PDF text |
| F | [Fiorina et al., MSFR transient behaviour](https://re.public.polimi.it/retrieve/e0c31c0d-d7dc-4599-e053-1705fe0aef77/Modelling%20and%20analysis%20of%20the%20MSFR%20transient%20behaviour_11311-762027_Luzzi.pdf) | PDF text |
| G | [Nuclear Techniques 43 (2020) 090606](https://files.sciengine.com/pdfs/0253-3219/DAE03A0EE0D04B21B9FB6C3D69DBE05D.pdf): rod withdrawal, 2 MWth TMSR | PDF text, Table 2 |
| H | [ORNL-TM-2111](https://moltensalt.org/references/static/downloads/pdf/ORNL-TM-2111.pdf): MSRE safety analysis for U-233 | PDF text (scan) |
| I | [ORNL-TM-2489](https://moltensalt.org/references/static/downloads/pdf/ORNL-TM-2489.pdf): 1000 MWe MSBR, section 3.4 | PDF text (scan) |
| J | [Energies 18 (2025) 2179](https://mdpi.com/1996-1073/18/9/2179): MSRE without control system | web page, through a text extractor |
| K | [Dai, Design of TMSR-LF1](https://na.eventscloud.com/file_uploads/9ea37d88d779be6181deb01698302258_3.5DesignofThoriumMoltenSaltReactor.pdf), slides | PDF text |
| L | [Shimazu and Yoshioka, preprint (2025)](https://www.preprints.org/frontend/manuscript/0bc4d95130a2fee8648a8b5525691269/download_pub) | PDF text |
| M | [ORNL-TM-3464](https://moltensalt.org/references/static/downloads/pdf/ORNL-TM-3464.pdf): xenon in the MSRE | PDF text (scan) |

None of these reactors is one of the three cases. `tmsr_lf1_core` has 250 MWth
where the real TMSR-LF1 has 2 MWth, and no published transient was found for a
design like `immersed_pool_reference`. The published results are quoted to show
what the model misses, not to validate it.
