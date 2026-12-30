/* Transient trajectories, one per work item.
 *
 * The same model and time discretization as EnsembleShard in ensemble_kernel.py,
 * whose comments explain the numerics. There every operation streams the whole
 * ensemble through memory; here a trajectory stays in registers for many steps,
 * so a run is limited by arithmetic instead of by memory bandwidth.
 *
 * The host defines REAL, WIDE, the sizes GROUPS and SEGMENTS, and every model
 * constant (see trajectory_engine.py). Temperatures, fissile inventory and
 * redox are deviations from fixed reference values that the host adds back.
 */

MODEL_TABLES

/* Intel's compiler only keeps small arrays in registers when the loops over them
 * are unrolled. Left to itself it did not, and the kernel ran 75 times slower. */
#define UNROLLED __attribute__((opencl_unroll_hint(16)))
#define EACH_GROUP(g) UNROLLED for (int g = 0; g < GROUPS; ++g)
#define EACH_SEGMENT(k) UNROLLED for (int k = 0; k < SEGMENTS; ++k)
#define EACH_PARAMETER(p) UNROLLED for (int p = 0; p < PARAMETERS; ++p)

/* Written so that NaN passes through: a corrupt trajectory has to reach the
 * health checks instead of being clamped into range. */
inline REAL at_least(REAL x, REAL low) { return x < low ? low : x; }
inline REAL at_most(REAL x, REAL high) { return x > high ? high : x; }
inline REAL bounded(REAL x, REAL low, REAL high) { return x < low ? low : (x > high ? high : x); }
inline REAL toward(REAL current, REAL target, REAL weight) { return mad(weight, target - current, current); }

/* Columns of the sampled design, in PERTURBATION_SPECS order. */
enum { EVENT_REACTIVITY, FLOW, HEAT_SINK, CLEANUP, FEEDBACK, PRECURSOR_WORTH, XENON_WORTH_SCALE, SINK_BIAS, REDOX_BIAS,
       INGRESS, GAS_STRIPPING, PARAMETERS };

/* Columns of the interval table: a run of steps with the same controls and dt. */
enum { DT, REACTIVITY_PCM, FLOW_FRACTION, HEAT_SINK_FRACTION, CLEANUP_MULTIPLIER, SINK_OFFSET_C, REDOX_SHIFT_EV,
       INGRESS_MULTIPLIER, GAS_EFFICIENCY, CLOSING_PCM, INTERVAL_COLUMNS };

typedef struct {
    REAL power, fuel, graphite, coolant, xenon, protactinium, fissile, redox, impurity;
    REAL core[GROUPS];
    REAL segment[SEGMENTS][GROUPS];
} State;

#define STATE_VALUES (9 + GROUPS * (1 + SEGMENTS))

typedef struct {
    REAL power, fuel, graphite, corrosion, delayed_source, reactivity;
} Observed;

inline REAL cleanup_rate(REAL multiplier, REAL scale)
{
    return mad(bounded(multiplier * scale, R(0.0), R(2.5)), CLEANUP_RATE_PER_MULTIPLIER, VOLATILE_REMOVAL_RATE);
}

/* Steady inventories at nominal power, and the core source they give. */
inline REAL steady_precursors(State *s, const REAL *x)
{
    const REAL flow = bounded(x[FLOW], R(0.05), R(1.5));
    const REAL cleanup = cleanup_rate(R(1.0), x[CLEANUP]);
    const REAL core_rate = flow * CORE_RATE;
    REAL source = R(0.0);
    EACH_GROUP(g) {
        REAL inflow = core_rate;
        REAL ratio[SEGMENTS];
        EACH_SEGMENT(k) {
            const REAL rate = flow * SEGMENT_RATE[k];
            ratio[k] = inflow / at_least(DECAY[g] + (rate + cleanup * CLEANUP_WEIGHT[k]), R(1.0e-18));
            inflow = rate * ratio[k];
        }
        s->core[g] = at_least(YIELD[g] / at_least(DECAY[g] + core_rate - inflow, R(1.0e-18)), R(0.0));
        EACH_SEGMENT(k)
            s->segment[k][g] = s->core[g] * ratio[k];
        source += s->core[g] * SOURCE_DECAY[g];
    }
    return at_least(source, R(1.0e-12));
}

inline State initial_state(const REAL *x, REAL *steady_source)
{
    State s;
    s.power = R(1.0);
    s.fuel = s.graphite = s.coolant = R(0.0);
    s.xenon = R(1.0);
    s.protactinium = s.fissile = R(0.0);
    s.redox = INITIAL_REDOX;
    s.impurity = INITIAL_IMPURITY;
    *steady_source = steady_precursors(&s, x);
    return s;
}

inline void load_state(State *s, global const REAL *memory, size_t item, size_t items)
{
    global const REAL *p = memory + item;
#define NEXT (*p); p += items
    s->power = NEXT; s->fuel = NEXT; s->graphite = NEXT; s->coolant = NEXT; s->xenon = NEXT;
    s->protactinium = NEXT; s->fissile = NEXT; s->redox = NEXT; s->impurity = NEXT;
    EACH_GROUP(g) { s->core[g] = NEXT; }
    EACH_SEGMENT(k)
        EACH_GROUP(g) { s->segment[k][g] = NEXT; }
#undef NEXT
}

inline void store_state(const State *s, global REAL *memory, size_t item, size_t items)
{
    global REAL *p = memory + item;
#define NEXT(value) *p = value; p += items
    NEXT(s->power); NEXT(s->fuel); NEXT(s->graphite); NEXT(s->coolant); NEXT(s->xenon);
    NEXT(s->protactinium); NEXT(s->fissile); NEXT(s->redox); NEXT(s->impurity);
    EACH_GROUP(g) { NEXT(s->core[g]); }
    EACH_SEGMENT(k)
        EACH_GROUP(g) { NEXT(s->segment[k][g]); }
#undef NEXT
}

/* Work items are identified by the trajectory's sample row and, in a sensitivity
 * design, by which column comes from the second half of the design. */
inline REAL sampled(int parameter, global const REAL *design, uint row, uint rows, int block)
{
    const uint second = (block == 1 || block == parameter + 2) ? 1u : 0u;
    return design[((size_t)second * PARAMETERS + parameter) * rows + row];
}

inline void load_sample(REAL *x, global const REAL *design, uint row, uint rows, int block)
{
    EACH_PARAMETER(p)
        x[p] = sampled(p, design, row, rows, block);
}

/* What holds for a trajectory while the controls and dt hold. Registers are the
 * scarce resource, so values that cost one multiplication are not kept. */
typedef struct {
    REAL load, sink, flow_dt;
    REAL segment_inverse[SEGMENTS][GROUPS];
    REAL core_inverse[GROUPS];
    REAL xenon_retention, redox_drive, ingress, impurity_loss, control_reactivity;
} Coefficients;

/* The same for every trajectory. */
typedef struct {
    REAL dt, dt_days;
    REAL fuel_weight, graphite_weight, coolant_weight, xenon_weight, protactinium_weight, redox_weight, power_weight;
} Clock;

inline REAL relaxation(REAL dt, REAL time_constant) { return dt / max(time_constant, dt); }

inline Clock clock_for(REAL dt)
{
    Clock t;
    t.dt = dt;
    t.dt_days = dt * R(1.1574074074074073e-05);
    t.fuel_weight = relaxation(dt, FUEL_RESPONSE_S);
    t.graphite_weight = relaxation(dt, GRAPHITE_RESPONSE_S);
    t.coolant_weight = relaxation(dt, COOLANT_RESPONSE_S);
    t.xenon_weight = relaxation(dt, XENON_RESPONSE_S);
    t.protactinium_weight = relaxation(dt, PROTACTINIUM_RESPONSE_S);
    t.redox_weight = relaxation(dt, REDOX_RESPONSE_S);
    t.power_weight = relaxation(dt, POWER_RESPONSE_S);
    return t;
}

/* Bring the clock and the coefficients up to date with an interval. During a ramp
 * every step is an interval of its own, so only what depends on a control that
 * changed is computed again, and only the samples that takes are read. */
inline void enter_interval(Coefficients *c, Clock *t, global const REAL *interval, int changes,
                           global const REAL *design, uint row, uint rows, int block)
{
#define CHANGED(column) ((changes & (1 << (column))) != 0)
#define SAMPLED(parameter) sampled(parameter, design, row, rows, block)
    const bool step_size = CHANGED(DT);
    const bool loop = step_size || CHANGED(FLOW_FRACTION) || CHANGED(CLEANUP_MULTIPLIER);
    if (step_size)
        *t = clock_for(interval[DT]);
    if (loop || CHANGED(HEAT_SINK_FRACTION)) {
        const REAL flow = bounded(interval[FLOW_FRACTION] * SAMPLED(FLOW), R(0.05), R(1.5));
        const REAL heat_sink = bounded(interval[HEAT_SINK_FRACTION] * SAMPLED(HEAT_SINK), R(0.0), R(1.5));
        c->load = R(1.0) / at_least(flow * at_least(heat_sink, R(0.15)), R(0.05));
        if (loop) {
            const REAL cleanup = cleanup_rate(interval[CLEANUP_MULTIPLIER], SAMPLED(CLEANUP));
            c->flow_dt = flow * t->dt;
            EACH_GROUP(g) {
                REAL inflow = c->flow_dt * CORE_RATE;
                EACH_SEGMENT(k) {
                    const REAL loss = R(1.0) + t->dt * (flow * SEGMENT_RATE[k] + cleanup * CLEANUP_WEIGHT[k]);
                    c->segment_inverse[k][g] = R(1.0) / at_least(mad(DECAY[g], t->dt, loss), R(1.0e-18));
                    inflow = c->flow_dt * SEGMENT_RATE[k] * (inflow * c->segment_inverse[k][g]);
                }
                c->core_inverse[g] =
                    R(1.0) / at_least(mad(DECAY[g], t->dt, R(1.0) + c->flow_dt * CORE_RATE) - inflow, R(1.0e-18));
            }
            c->xenon_retention = at_least(R(1.0) - cleanup * (XENON_REMOVAL * t->dt), R(0.0));
        }
    }
    if (CHANGED(SINK_OFFSET_C))
        c->sink = interval[SINK_OFFSET_C] + SAMPLED(SINK_BIAS);
    if (CHANGED(REDOX_SHIFT_EV))
        c->redox_drive = interval[REDOX_SHIFT_EV] + SAMPLED(REDOX_BIAS);
    if (step_size || CHANGED(INGRESS_MULTIPLIER))
        c->ingress =
            INGRESS_PER_DAY * bounded(interval[INGRESS_MULTIPLIER] * SAMPLED(INGRESS), R(0.0), R(4.0)) * t->dt_days;
    if (step_size || CHANGED(GAS_EFFICIENCY)) {
        const REAL gas = bounded(interval[GAS_EFFICIENCY] * SAMPLED(GAS_STRIPPING), R(0.0), R(1.0));
        c->impurity_loss = (IMPURITY_CAPTURE + gas) * CLEANUP_TURNOVERS_PER_DAY * -t->dt_days;
    }
    if (CHANGED(REACTIVITY_PCM))
        c->control_reactivity = interval[REACTIVITY_PCM] * SAMPLED(EVENT_REACTIVITY);
#undef CHANGED
#undef SAMPLED
}

/* What a trajectory's reactivity sum needs besides its state. */
typedef struct {
    REAL offset, feedback, precursor_worth, xenon_worth, inverse_source;
} Worths;

inline Worths worths(const REAL *x, REAL steady_source)
{
    Worths w;
    w.feedback = x[FEEDBACK];
    w.precursor_worth = PRECURSOR_WORTH_PCM * x[PRECURSOR_WORTH];
    w.xenon_worth = XENON_WORTH_PCM * x[XENON_WORTH_SCALE];
    w.offset = REACTIVITY_CONSTANT - w.precursor_worth - w.xenon_worth;
    w.inverse_source = R(1.0) / steady_source;
    return w;
}

inline void advance(State *s, const Coefficients *c, const Clock *t)
{
    const REAL power = s->power;
    const REAL old_fuel = s->fuel;
    s->fuel = toward(old_fuel, mad(c->load * power - R(1.0), DELTA_T_C * R(0.7), c->sink * R(0.25)), t->fuel_weight);
    s->graphite = toward(s->graphite, old_fuel * R(0.7), t->graphite_weight);
    s->coolant =
        toward(s->coolant, mad(c->load * power - R(1.0), DELTA_T_C * R(0.45), c->sink * R(0.55)), t->coolant_weight);

    /* Implicit Euler around the loop: eliminate the segments in flow order,
     * each as held + response * core, then close on the core balance. */
    EACH_GROUP(g) {
        REAL held[SEGMENTS];
        REAL arriving = R(0.0);
        EACH_SEGMENT(k) {
            held[k] = (s->segment[k][g] + arriving) * c->segment_inverse[k][g];
            arriving = c->flow_dt * SEGMENT_RATE[k] * held[k];
        }
        const REAL core = (mad(YIELD[g] * t->dt, power, s->core[g]) + arriving) * c->core_inverse[g];
        s->core[g] = core;
        REAL response = c->flow_dt * CORE_RATE;
        EACH_SEGMENT(k) {
            response *= c->segment_inverse[k][g];
            s->segment[k][g] = mad(response, core, held[k]);
            response *= c->flow_dt * SEGMENT_RATE[k];
        }
    }

    s->xenon = toward(s->xenon, power, t->xenon_weight) * c->xenon_retention;
    s->protactinium = toward(s->protactinium, power * PROTACTINIUM_PER_POWER, t->protactinium_weight);
    const REAL bred = at_least(R(1.0) - s->protactinium, R(0.0));
    REAL fissile = mad(bred, BREEDING_PER_DAY * t->dt_days, s->fissile);
    fissile = mad(power, -BURN_PER_DAY * t->dt_days, fissile);
    s->fissile = bounded(fissile - ACTINIDE_SINK_PER_DAY * t->dt_days, FISSILE_LOW, FISSILE_HIGH);

    s->redox = toward(s->redox, mad(s->impurity, R(0.03), c->redox_drive), t->redox_weight);
    s->impurity = bounded(s->impurity + mad(s->impurity, c->impurity_loss, c->ingress), R(0.0), R(0.05));
}

/* Close a step on the new reactivity, and report what an observer sees. */
inline Observed observe(State *s, const Coefficients *c, const Clock *t, const Worths *w)
{
    Observed seen;
    REAL source = R(0.0);
    EACH_GROUP(g)
        source = mad(s->core[g], SOURCE_DECAY[g], source);
    seen.delayed_source = source * w->inverse_source;
    REAL total = w->offset + c->control_reactivity;
    const REAL thermal = mad(FUEL_FEEDBACK, s->fuel, mad(GRAPHITE_FEEDBACK, s->graphite, COOLANT_FEEDBACK * s->coolant));
    total = mad(thermal, w->feedback, total);
    total = mad(w->precursor_worth, seen.delayed_source, total);
    total = mad(w->xenon_worth, s->xenon, total);
    total = mad(s->fissile, DEPLETION_WORTH, total);
    total = mad(s->protactinium, PROTACTINIUM_WORTH, total);
    total = mad(s->redox, REDOX_WORTH, total);
    total = mad(s->impurity, IMPURITY_WORTH, total);
    s->power = toward(s->power, bounded(mad(total, POWER_PER_PCM, R(1.0)), R(0.02), MAX_POWER), t->power_weight);
    seen.power = s->power;
    seen.fuel = s->fuel;
    seen.graphite = s->graphite;
    /* The run starts from the index the steady state reports, not from this formula. */
    seen.corrosion = t->dt > R(0.0) ? at_least(
        mad(at_least(s->redox, R(0.0)), CORROSION_PER_EV, mad(s->impurity, R(400.0), R(1.0))), R(0.1))
                            : INITIAL_CORROSION;
    seen.reactivity = total;
    return seen;
}

inline REAL lowest_precursors(const State *s)
{
    REAL lowest = s->core[0];
    EACH_GROUP(g) {
        lowest = lowest < s->core[g] ? lowest : s->core[g];
        EACH_SEGMENT(k)
            lowest = lowest < s->segment[k][g] ? lowest : s->segment[k][g];
    }
    /* A comparison drops NaN again; a sum cannot. */
    REAL sum = R(0.0);
    EACH_GROUP(g) {
        sum += s->core[g];
        EACH_SEGMENT(k)
            sum += s->segment[k][g];
    }
    return isnan(sum) ? sum : lowest;
}

/* Peaks and final values of whole trajectories, in the order of OUTCOMES in
 * sensitivity.py. One dispatch advances one tile by a range of intervals. */
kernel void reduce_trajectories(
    global const REAL *design, uint rows, uint first_trajectory,
    global const REAL *intervals, global const int *interval_steps, global const int *interval_changes, int first_interval, int last_interval,
    int final_interval, global REAL *states, global REAL *sources,
    global REAL *o0, global REAL *o1, global REAL *o2, global REAL *o3, global REAL *o4, global REAL *o5, global REAL *o6,
    global REAL *lowest_inventory)
{
    const uint item = get_global_id(0);
    const uint items = get_global_size(0);
    const size_t trajectory = (size_t)first_trajectory + item;
    const uint row = (uint)(trajectory % rows);
    const int block = (int)(trajectory / rows);
    REAL x[PARAMETERS];
    load_sample(x, design, row, rows, block);

    State s;
    REAL steady_source;
    REAL power, fuel, graphite, corrosion, source, last_power, last_reactivity;
    if (first_interval == 0) {
        s = initial_state(x, &steady_source);
        sources[item] = steady_source;
        power = fuel = graphite = corrosion = -INFINITY;
        source = INFINITY;
        last_power = last_reactivity = R(0.0);
    } else {
        load_state(&s, states, item, items);
        steady_source = sources[item];
        power = o0[trajectory]; fuel = o1[trajectory]; graphite = o2[trajectory];
        corrosion = o3[trajectory]; source = o4[trajectory];
        last_power = o5[trajectory]; last_reactivity = o6[trajectory];
    }
    const Worths w = worths(x, steady_source);
    Clock t;
    Coefficients c;
    for (int number = first_interval; number < last_interval; ++number) {
        global const REAL *interval = intervals + number * INTERVAL_COLUMNS;
        enter_interval(&c, &t, interval, number == first_interval ? ~0 : interval_changes[number], design, row, rows, block);
        const int steps = interval_steps[number];
        for (int step = 0; step < steps; ++step) {
            if (t.dt > R(0.0))
                advance(&s, &c, &t);
            const Observed seen = observe(&s, &c, &t, &w);
            power = power > seen.power ? power : seen.power;
            fuel = fuel > seen.fuel ? fuel : seen.fuel;
            graphite = graphite > seen.graphite ? graphite : seen.graphite;
            corrosion = corrosion > seen.corrosion ? corrosion : seen.corrosion;
            source = source < seen.delayed_source ? source : seen.delayed_source;
            last_power = seen.power;
            last_reactivity = seen.reactivity;
        }
        /* An event at the end of the interval shows in its last step's reactivity. */
        if (interval_changes[number] & (1 << CLOSING_PCM))
            last_reactivity += (interval[CLOSING_PCM] - interval[REACTIVITY_PCM])
                * sampled(EVENT_REACTIVITY, design, row, rows, block);
    }
    o0[trajectory] = power; o1[trajectory] = fuel; o2[trajectory] = graphite; o3[trajectory] = corrosion;
    o4[trajectory] = source; o5[trajectory] = last_power; o6[trajectory] = last_reactivity;
    store_state(&s, states, item, items);
    if (last_interval == final_interval) {
        const REAL lowest = lowest_precursors(&s);
        if (isnan(lowest) || lowest < lowest_inventory[item])
            lowest_inventory[item] = lowest;
    }
}

/* Extremes over a whole run, in the order of RUN_EXTREMES in trajectory_engine.py. */
enum { RUN_EXTREMES = 12 };

inline void widen(REAL *extremes, const State *s, const Observed *seen)
{
    const REAL low[6] = {seen->power, seen->fuel, seen->graphite, s->coolant, seen->corrosion, s->fissile};
    const REAL high[5] = {seen->power, seen->fuel, seen->graphite, s->coolant, seen->corrosion};
    UNROLLED for (int i = 0; i < 6; ++i)
        extremes[i] = extremes[i] < low[i] ? extremes[i] : low[i];
    UNROLLED for (int i = 0; i < 5; ++i)
        extremes[6 + i] = extremes[6 + i] > high[i] ? extremes[6 + i] : high[i];
    extremes[11] = extremes[11] < s->protactinium ? extremes[11] : s->protactinium;
}

/* Put every trajectory in its steady state. */
kernel void start_trajectories(global const REAL *design, uint samples, global REAL *states, global REAL *sources,
                               global REAL *extremes)
{
    const uint trajectory = get_global_id(0);
    REAL x[PARAMETERS];
    load_sample(x, design, trajectory, samples, 0);
    REAL steady_source;
    const State s = initial_state(x, &steady_source);
    store_state(&s, states, trajectory, samples);
    sources[trajectory] = steady_source;
    for (int i = 0; i < RUN_EXTREMES; ++i)
        extremes[(size_t)i * samples + trajectory] = i < 6 || i == 11 ? INFINITY : -INFINITY;
}

/* Advance every trajectory by a range of intervals and write what RECORDED_FIELDS
 * lists for each step. The layout is records[strip][step][field][LANES], with
 * LANES neighbouring trajectories per strip: one row per field for the whole
 * ensemble would put a trajectory's next value megabytes away. */
kernel void record_trajectories(
    global const REAL *design, uint samples,
    global const REAL *intervals, global const int *interval_steps, global const int *interval_changes, global const int *interval_records,
    int first_interval, int last_interval,
    global REAL *states, global const REAL *sources, global REAL *extremes, global REAL *records,
    uint rows, uint first_row)
{
    const size_t trajectory = get_global_id(0);
    REAL x[PARAMETERS];
    load_sample(x, design, (uint)trajectory, samples, 0);
    State s;
    load_state(&s, states, trajectory, samples);
    const Worths w = worths(x, sources[trajectory]);
    REAL seen_extremes[RUN_EXTREMES];
    UNROLLED for (int i = 0; i < RUN_EXTREMES; ++i)
        seen_extremes[i] = extremes[(size_t)i * samples + trajectory];
    global REAL *record = records + ((trajectory / LANES * rows + first_row) * LANES + trajectory % LANES);
    Clock t;
    Coefficients c;
    for (int number = first_interval; number < last_interval; ++number) {
        global const REAL *interval = intervals + number * INTERVAL_COLUMNS;
        enter_interval(&c, &t, interval, number == first_interval ? ~0 : interval_changes[number], design, (uint)trajectory, samples, 0);
        REAL closing = R(0.0);
        if (interval_changes[number] & (1 << CLOSING_PCM))
            closing = (interval[CLOSING_PCM] - interval[REACTIVITY_PCM])
                * sampled(EVENT_REACTIVITY, design, (uint)trajectory, samples, 0);
        const int steps = interval_steps[number];
        /* Either every step of an interval is recorded, or its last one, or none. */
        const int unrecorded = steps - interval_records[number];
        for (int step = 1; step <= steps; ++step) {
            if (t.dt > R(0.0))
                advance(&s, &c, &t);
            const Observed seen = observe(&s, &c, &t, &w);
            widen(seen_extremes, &s, &seen);
            if (step <= unrecorded)
                continue;
            *record = seen.power; record += LANES;
            *record = seen.fuel; record += LANES;
            *record = step == steps ? seen.reactivity + closing : seen.reactivity; record += LANES;
            *record = seen.corrosion; record += LANES;
            *record = seen.delayed_source; record += LANES;
        }
    }
    store_state(&s, states, trajectory, samples);
    UNROLLED for (int i = 0; i < RUN_EXTREMES; ++i)
        extremes[(size_t)i * samples + trajectory] = seen_extremes[i];
}

/* Partial sums of the precursor inventories, and of the share of them in the core. */
enum { INVENTORY_SUMS = GROUPS * (1 + SEGMENTS) + 1 };

kernel void inventory_sums(global const REAL *states, uint samples, global WIDE *sums)
{
    const uint lane = get_global_id(0);
    const uint lanes = get_global_size(0);
    WIDE total[INVENTORY_SUMS];
    for (int i = 0; i < INVENTORY_SUMS; ++i)
        total[i] = W(0.0);
    for (uint trajectory = lane; trajectory < samples; trajectory += lanes) {
        WIDE core = W(0.0), all = W(0.0);
        for (int i = 0; i < GROUPS * (1 + SEGMENTS); ++i) {
            const WIDE held = states[(size_t)(STATE_VALUES - GROUPS * (1 + SEGMENTS) + i) * samples + trajectory];
            total[i] += held;
            all += held;
            core += i < GROUPS ? held : W(0.0);
        }
        total[INVENTORY_SUMS - 1] += core / (all > W(1.0e-12) ? all : W(1.0e-12));
    }
    for (int i = 0; i < INVENTORY_SUMS; ++i)
        sums[(size_t)i * lanes + lane] = total[i];
}

kernel void lowest_inventories(global const REAL *states, uint samples, global REAL *lowest)
{
    State s;
    load_state(&s, states, get_global_id(0), samples);
    lowest[get_global_id(0)] = lowest_precursors(&s);
}

