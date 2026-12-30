/* Designs and statistics for ensembles that stay on the device.
 *
 * The host defines REAL, WIDE and PARAMETERS (see trajectory_engine.py).
 */

inline WIDE horner(constant const WIDE *a, WIDE r)
{
    return ((((((a[7] * r + a[6]) * r + a[5]) * r + a[4]) * r + a[3]) * r + a[2]) * r + a[1]) * r + a[0];
}

/* Wichura (1988), algorithm AS 241: the normal quantile to about 16 digits. */
constant const WIDE A[8] = {W(3.3871328727963666080), W(1.3314166789178437745e2), W(1.9715909503065514427e3),
    W(1.3731693765509461125e4), W(4.5921953931549871457e4), W(6.7265770927008700853e4), W(3.3430575583588128105e4),
    W(2.5090809287301226727e3)};
constant const WIDE B[8] = {W(1.0), W(4.2313330701600911252e1), W(6.8718700749205790830e2), W(5.3941960214247511077e3),
    W(2.1213794301586595867e4), W(3.9307895800092710610e4), W(2.8729085735721942674e4), W(5.2264952788528545610e3)};
constant const WIDE C[8] = {W(1.42343711074968357734), W(4.63033784615654529590), W(5.76949722146069140550),
    W(3.64784832476320460504), W(1.27045825245236838258), W(2.41780725177450611770e-1), W(2.27238449892691845833e-2),
    W(7.74545014278341407640e-4)};
constant const WIDE D[8] = {W(1.0), W(2.05319162663775882187), W(1.67638483018380384940), W(6.89767334985100004550e-1),
    W(1.48103976427480074590e-1), W(1.51986665636164571966e-2), W(5.47593808499534494600e-4),
    W(1.05075007164441684324e-9)};
constant const WIDE E[8] = {W(6.65790464350110377720), W(5.46378491116411436990), W(1.78482653991729133580),
    W(2.96560571828504891230e-1), W(2.65321895265761230930e-2), W(1.24266094738807843860e-3),
    W(2.71155556874348757815e-5), W(2.01033439929228813265e-7)};
constant const WIDE F[8] = {W(1.0), W(5.99832206555887937690e-1), W(1.36929880922735805310e-1),
    W(1.48753612908506148525e-2), W(7.86869131145613259100e-4), W(1.84631831751005468180e-5),
    W(1.42151175831644588870e-7), W(2.04426310338993978564e-15)};

/* Normal quantile of (cell + 1/2) / 2^30. Worked from the nearer end, so that
 * the tails keep their precision in either type. */
inline WIDE normal_quantile(uint cell)
{
    const bool upper = cell >= (1u << 29);
    const uint from_end = upper ? (1u << 30) - 1u - cell : cell;
    const WIDE tail = ((WIDE)from_end + W(0.5)) * W(9.31322574615478515625e-10);
    const WIDE q = W(0.5) - tail;
    WIDE size;
    if (q <= W(0.425)) {
        const WIDE r = W(0.180625) - q * q;
        size = q * horner(A, r) / horner(B, r);
    } else {
        const WIDE r = sqrt(-log(tail));
        size = r <= W(5.0) ? horner(C, r - W(1.6)) / horner(D, r - W(1.6)) : horner(E, r - W(5.0)) / horner(F, r - W(5.0));
    }
    return upper ? size : -size;
}

/* Point `row` of a scrambled Sobol sequence, mapped to one perturbation. */
kernel void sobol_design(global REAL *design, constant const uint *directions, constant const uint *shifts,
                         constant const WIDE *distribution)
{
    const uint row = get_global_id(0);
    const uint rows = get_global_size(0);
    const uint dimension = get_global_id(1);
    uint cell = shifts[dimension];
    uint gray = row ^ (row >> 1);
    for (uint bit = 0; gray; ++bit, gray >>= 1)
        if (gray & 1u)
            cell ^= directions[dimension * 30u + bit];
    constant const WIDE *shape = distribution + 4 * (dimension % PARAMETERS);
    const WIDE value = shape[0] + normal_quantile(cell) * shape[1];
    design[(size_t)dimension * rows + row] = (REAL)(value < shape[2] ? shape[2] : (value > shape[3] ? shape[3] : value));
}

/* Partial sums over every get_global_size(0)-th base sample of one outcome laid
 * out as blocks [A, B, A with one column from B, ...]. Values are taken relative
 * to `center`, a number near their mean; the host finishes the centring exactly. */
enum { SUM_A = 0, SUM_B, SUM_SQUARES, PER_PARAMETER, SUMS = PER_PARAMETER + 3 * PARAMETERS };

kernel void outcome_sums(global const REAL *outcome, uint rows, REAL center, global WIDE *sums)
{
    const uint lane = get_global_id(0);
    const uint lanes = get_global_size(0);
    WIDE total[SUMS];
    for (int i = 0; i < SUMS; ++i)
        total[i] = W(0.0);
    for (uint row = lane; row < rows; row += lanes) {
        const WIDE a = (WIDE)(outcome[row] - center);
        const WIDE b = (WIDE)(outcome[(size_t)rows + row] - center);
        total[SUM_A] += a;
        total[SUM_B] += b;
        total[SUM_SQUARES] += a * a + b * b;
        __attribute__((opencl_unroll_hint(PARAMETERS))) for (int p = 0; p < PARAMETERS; ++p) {
            const WIDE change = (WIDE)(outcome[(size_t)rows * (p + 2) + row] - center) - a;
            total[PER_PARAMETER + 3 * p] += change;
            total[PER_PARAMETER + 3 * p + 1] += b * change;
            total[PER_PARAMETER + 3 * p + 2] += change * change;
        }
    }
    for (int i = 0; i < SUMS; ++i)
        sums[(size_t)i * lanes + lane] = total[i];
}

/* ---- Exact order statistics ------------------------------------------------
 *
 * A float maps to an integer that sorts the same way. Counting how many values
 * fall into each of BINS equal ranges of those integers narrows a rank to one
 * range, and repeating it on that range ends at the one stored value that holds
 * the rank. Nothing is sorted or approximated, ties need no special case, and
 * the counts of several devices add up.
 */
#define BIN_BITS 12
#define BINS (1u << BIN_BITS)

#if REAL_BITS == 64
typedef ulong KEY;
#define SIGN_BIT 0x8000000000000000UL
#define BITS_OF(x) as_ulong(x)
#else
typedef uint KEY;
#define SIGN_BIT 0x80000000u
#define BITS_OF(x) as_uint(x)
#endif

/* NaN sorts last, and negative zero equals zero. */
inline KEY ordered(REAL value)
{
    const KEY bits = BITS_OF(value + R(0.0));
    return isnan(value) ? ~(KEY)0 : (bits & SIGN_BIT ? ~bits : bits | SIGN_BIT);
}

/* A row's values are dealt out to LANES work items: item `lane` takes the values
 * at first + lane, then every `stride` further on, `columns` in all lanes
 * together. With a stride equal to the number of lanes a row is contiguous; the
 * recorded steps interleave their rows instead (see record_trajectories).
 *
 * Reading several values per turn keeps enough requests in flight to use the
 * memory's full bandwidth. */
#define FOR_EACH_KEY(ACTION)                                                      \
    {                                                                             \
        global const REAL *at = values + (size_t)row * pitch + lane;              \
        const uint turns = columns / lanes + (lane < columns % lanes ? 1u : 0u);  \
        uint turn = 0;                                                            \
        for (; turn + 4u <= turns; turn += 4u, at += 4 * (size_t)stride) {        \
            const REAL v0 = at[0], v1 = at[stride];                               \
            const REAL v2 = at[2 * (size_t)stride], v3 = at[3 * (size_t)stride];  \
            const KEY k0 = ordered(v0), k1 = ordered(v1), k2 = ordered(v2), k3 = ordered(v3); \
            ACTION(k0) ACTION(k1) ACTION(k2) ACTION(k3)                           \
        }                                                                         \
        for (; turn < turns; ++turn, at += stride) {                              \
            const KEY k0 = ordered(*at);                                          \
            ACTION(k0)                                                            \
        }                                                                         \
    }

/* Smallest and largest key of every row, one pair per work group. */
kernel void row_range(global const REAL *values, uint columns, uint pitch, uint stride, global KEY *ranges,
                      local KEY *mine)
{
    const uint row = get_global_id(1);
    const uint lane = get_global_id(0);
    const uint lanes = get_global_size(0);
    const uint item = get_local_id(0);
    KEY low = ~(KEY)0, high = 0;
#define WIDEN(key) low = min(low, key); high = max(high, key);
    FOR_EACH_KEY(WIDEN)
    mine[2 * item] = low;
    mine[2 * item + 1] = high;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (item == 0) {
        for (uint other = 1; other < get_local_size(0); ++other) {
            low = min(low, mine[2 * other]);
            high = max(high, mine[2 * other + 1]);
        }
        const size_t pair = ((size_t)row * get_num_groups(0) + get_group_id(0)) * 2;
        ranges[pair] = low;
        ranges[pair + 1] = high;
    }
}

/* First count of a row: every value lands in a bin, so count in local memory. */
kernel void count_rows(global const REAL *values, uint columns, uint pitch, uint stride, global const KEY *bases,
                       global const uint *shifts, volatile global uint *counts, volatile local uint *mine)
{
    const uint row = get_global_id(1);
    const uint lane = get_global_id(0);
    const uint lanes = get_global_size(0);
    const uint width = get_local_size(0);
    for (uint bin = get_local_id(0); bin < BINS; bin += width)
        mine[bin] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    const KEY base = bases[row];
    const uint shift = shifts[row];
#define COUNT(key) atomic_inc(&mine[(uint)((key - base) >> shift)]);
    FOR_EACH_KEY(COUNT)
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint bin = get_local_id(0); bin < BINS; bin += width)
        if (mine[bin])
            atomic_add(&counts[(size_t)row * BINS + bin], mine[bin]);
}

/* Later counts: only the few values inside a bracket count. Each work row looks
 * at row `rows[work]` and has up to SLOTS brackets, whose histograms follow each
 * other from `offsets[work]`; a shift of NO_BRACKET ends the list. */
#define SLOTS 6
#define NO_BRACKET 0xffffffffu

kernel void count_brackets(global const REAL *values, uint columns, uint pitch, uint stride, global const uint *rows,
                           global const KEY *bases, global const uint *shifts, global const uint *offsets,
                           volatile global uint *counts)
{
    const size_t work = get_global_id(1);
    const uint row = rows[work];
    const uint lane = get_global_id(0);
    const uint lanes = get_global_size(0);
    uint slots = 0;
    KEY base[SLOTS];
    uint shift[SLOTS];
    __attribute__((opencl_unroll_hint(SLOTS))) for (uint slot = 0; slot < SLOTS; ++slot) {
        base[slot] = bases[work * SLOTS + slot];
        shift[slot] = shifts[work * SLOTS + slot];
        slots += shift[slot] != NO_BRACKET ? 1u : 0u;
    }
    volatile global uint *histograms = counts + (size_t)offsets[work] * BINS;
#define COUNT_INSIDE(key)                                                                       \
    __attribute__((opencl_unroll_hint(SLOTS))) for (uint slot = 0; slot < SLOTS; ++slot) {      \
        if (slot < slots && key >= base[slot]) {                                                \
            const KEY bin = (key - base[slot]) >> shift[slot];                                  \
            if (bin < BINS)                                                                     \
                atomic_inc(&histograms[slot * BINS + (uint)bin]);                               \
        }                                                                                       \
    }
    FOR_EACH_KEY(COUNT_INSIDE)
}

/* For each target, the bin of its histogram that holds the target's rank, and
 * how many counted values lie in the bins before it. */
kernel void locate_ranks(global const uint *counts, global const uint *histograms, global const uint *ranks,
                         global uint *found)
{
    const size_t target = get_global_id(0);
    global const uint *histogram = counts + (size_t)histograms[target] * BINS;
    const uint rank = ranks[target];
    uint before = 0, bin = 0;
    for (; bin < BINS - 1u; ++bin) {
        const uint next = before + histogram[bin];
        if (next > rank)
            break;
        before = next;
    }
    found[2 * target] = bin;
    found[2 * target + 1] = before;
}

/* The same search where the counts are spread over several buffers, for which the
 * host adds up two short lists instead of whole histograms: first the sums over
 * every COARSE bins, then the bins of the one stretch that holds the rank. */
kernel void coarse_counts(global const uint *counts, global uint *coarse)
{
    const size_t stretch = get_global_id(0);
    uint sum = 0;
    for (uint bin = 0; bin < COARSE; ++bin)
        sum += counts[stretch * COARSE + bin];
    coarse[stretch] = sum;
}

kernel void pick_stretches(global const uint *counts, global const uint *stretches, global uint *picked)
{
    const size_t item = get_global_id(0);
    picked[item] = counts[(size_t)stretches[item / COARSE] * COARSE + item % COARSE];
}

/* Partial sums of every row, and counts of its values above the row's limit. A
 * limit of NaN counts nothing. */
kernel void row_sums(global const REAL *values, uint columns, global const REAL *limits, global WIDE *sums)
{
    const size_t row = get_global_id(1);
    const uint lane = get_global_id(0);
    const uint lanes = get_global_size(0);
    const REAL limit = limits[row];
    WIDE total = W(0.0), above = W(0.0);
    for (uint column = lane; column < columns; column += lanes) {
        const REAL value = values[row * columns + column];
        total += value;
        above += value > limit ? W(1.0) : W(0.0);
    }
    sums[(row * lanes + lane) * 2] = total;
    sums[(row * lanes + lane) * 2 + 1] = above;
}
