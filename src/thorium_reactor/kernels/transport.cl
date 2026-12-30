/* SSP-RK3 steps of the R-Z finite-volume operator, a tile at a time.
 *
 * A work group copies a tile of one field into local memory, takes up to STEPS
 * whole steps there and writes the interior back. A stage reaches one cell in
 * every direction, so the tile starts with a halo of 3 * STEPS cells, and one
 * ring of it goes stale per stage. Global memory is thus read once and written
 * once per launch, however many stages run in between.
 *
 * With E(u) = u + dt * rhs(u) the stages are u1 = E(u0),
 * u2 = (3 u0 + E(u1)) / 4 and u3 = (u0 + 2 E(u2)) / 3.
 *
 * WIDTH x HEIGHT cells form a tile, along the radius and the axis. Each of the
 * GROUP work items owns one column of ITEM_CELLS cells, ITEM_ROWS rows apart, and
 * keeps what never leaves the item in registers.
 */
#define HALO (3 * STEPS)
#define ITEM_ROWS (GROUP / WIDTH)
#define ITEM_CELLS (HEIGHT / ITEM_ROWS)
#define TOTALS 4

#define EACH_CELL(j) __attribute__((opencl_unroll_hint(ITEM_CELLS))) for (int j = 0; j < ITEM_CELLS; ++j)

/* One forward-Euler stage from one local array into the other. FINISH turns
 * "value" into the result of the stage; "kept" is the cell's volume, or zero
 * outside the interior, and "share" the stage's part in the limiter balance. */
#define STAGE(from, to, share, FINISH)                                                                                 \
    EACH_CELL(j)                                                                                                       \
    {                                                                                                                  \
        const int at = first + j * (ITEM_ROWS * WIDTH);                                                                \
        REAL value = mad(diagonal[j], from[at],                                                                        \
                         mad(from_inner, from[at - 1],                                                                 \
                             mad(from_outer, from[at + 1],                                                             \
                                 mad(from_below[j], from[at - WIDTH], mad(from_above[j], from[at + WIDTH], gain[j]))))); \
        FINISH;                                                                                                        \
        LIMIT(share)                                                                                                   \
        to[at] = value;                                                                                                \
    }                                                                                                                  \
    barrier(CLK_LOCAL_MEM_FENCE);

#ifdef FLOOR
#define LIMIT(share)                                                                                                   \
    {                                                                                                                  \
        const REAL raw = value;                                                                                        \
        value = fmax(raw, FLOOR);                                                                                      \
        limited += kept[j] * (share) * (value - raw);                                                                  \
    }
#else
#define LIMIT(share)
#endif

/* Both integrals weigh u0, u1 and u2 by 1, 1 and 4, times dt / 6. */
#define WEIGH(amount, factor)                                                                                          \
    {                                                                                                                  \
        mass += (factor) * kept[j] * (amount);                                                                         \
        leaving += j == outlet_cell && kept[j] > R(0.0) ? (factor) * outlet_rate * (amount) : R(0.0);                  \
    }

kernel __attribute__((reqd_work_group_size(GROUP, 1, 1))) void advance_tiles(
    global const REAL *restrict state,
    global REAL *restrict next,
    global const REAL *restrict source,
    global const REAL *restrict loss,
    global const REAL *restrict volumes,
    global const REAL *restrict radial_rates, /* from the inner, then from the outer neighbour */
    global const REAL *restrict axial_rates,  /* from below, then from above */
    global const REAL *restrict outlet_rates,
    global const REAL *restrict reaction,
    int axial_cells,
    int radial_cells,
    int axial_tiles,
    int radial_tiles,
    int outlet_row,
    REAL dt,
    int steps,
    global REAL *restrict totals, /* mass, outflow, limiter and minimum of every tile */
    local REAL *even_cells,
    local REAL *odd_cells)
{
    /* One spare row above and below keeps the neighbours of edge cells in bounds.
     * These must not be "restrict": other work items write them between barriers. */
    local REAL *const even = even_cells + WIDTH;
    local REAL *const odd = odd_cells + WIDTH;
    const int item = get_local_id(0);
    const int tile = get_group_id(0) + get_global_offset(0) / GROUP;
    const int field = tile / (axial_tiles * radial_tiles);
    const int column = item % WIDTH;
    const int row = item / WIDTH;
    const int first = row * WIDTH + column;
    const int top = (tile / radial_tiles) % axial_tiles * (HEIGHT - 2 * HALO) - HALO + row;
    const int radial = tile % radial_tiles * (WIDTH - 2 * HALO) - HALO + column;
    const bool in_radius = radial >= 0 && radial < radial_cells;
    const bool in_width = in_radius && column >= HALO && column < WIDTH - HALO;
    const size_t base = (size_t)field * axial_cells * radial_cells;

    const REAL from_inner = in_radius ? dt * radial_rates[radial] : R(0.0);
    const REAL from_outer = in_radius ? dt * radial_rates[radial_cells + radial] : R(0.0);
    const REAL outlet_rate = in_radius ? outlet_rates[radial] : R(0.0);
    const REAL retained = R(1.0) - dt * reaction[field];
    int outlet_cell = -1;
    if (row == 0) {
        /* The halo may hold anything finite, but a NaN left here by another
         * kernel would get into the sums, where it is multiplied by zero. */
        even_cells[column] = odd_cells[column] = R(0.0);
        even[HEIGHT * WIDTH + column] = odd[HEIGHT * WIDTH + column] = R(0.0);
    }
    REAL start[ITEM_CELLS], gain[ITEM_CELLS], diagonal[ITEM_CELLS], kept[ITEM_CELLS];
    REAL from_below[ITEM_CELLS], from_above[ITEM_CELLS];
    EACH_CELL(j)
    {
        const int axial = top + j * ITEM_ROWS;
        const int tile_row = row + j * ITEM_ROWS;
        const bool in_axis = axial >= 0 && axial < axial_cells;
        const size_t cell = (size_t)axial * radial_cells + radial;
        start[j] = gain[j] = diagonal[j] = kept[j] = from_below[j] = from_above[j] = R(0.0);
        if (in_axis && in_radius) {
            start[j] = state[base + cell];
            gain[j] = dt * source[base + cell];
            diagonal[j] = retained - dt * loss[cell];
            from_below[j] = dt * axial_rates[axial];
            from_above[j] = dt * axial_rates[axial_cells + axial];
            if (in_width && tile_row >= HALO && tile_row < HEIGHT - HALO)
                kept[j] = volumes[cell];
        }
        if (axial == outlet_row)
            outlet_cell = j;
        even[first + j * (ITEM_ROWS * WIDTH)] = start[j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    REAL mass = R(0.0), leaving = R(0.0), limited = R(0.0), lowest = INFINITY;
    for (int step = 0; step < steps; ++step) {
        /* Three stages swap the arrays an odd number of times, so the last one
         * writes where the next step reads from only if they are swapped back. */
        STAGE(even, odd, R(1.0) / R(6.0), WEIGH(start[j], R(1.0)))
        STAGE(odd, even, R(2.0) / R(3.0), {
            WEIGH(odd[at], R(1.0));
            value = mad(R(0.25), value - start[j], start[j]);
        })
        STAGE(even, odd, R(1.0), {
            WEIGH(even[at], R(4.0));
            value = mad(R(2.0) / R(3.0), value - start[j], start[j]);
        })
        EACH_CELL(j)
        {
            const int at = first + j * (ITEM_ROWS * WIDTH);
            start[j] = odd[at];
            even[at] = start[j];
            lowest = kept[j] > R(0.0) ? fmin(lowest, start[j]) : lowest;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    EACH_CELL(j)
    {
        if (kept[j] > R(0.0))
            next[base + (size_t)(top + j * ITEM_ROWS) * radial_cells + radial] = start[j];
    }
    /* Sum over the group, eight work items into one at a time. */
    REAL4 sums = (REAL4)(mass, leaving, limited, lowest);
    for (int items = GROUP; items > 1; items /= 8) {
        const int parts = min(items, 8);
        if (item < items)
            vstore4(sums, item, even);
        barrier(CLK_LOCAL_MEM_FENCE);
        const int survivors = items / parts;
        if (item < survivors) {
            for (int part = 1; part < parts; ++part) {
                const REAL4 other = vload4(item + part * survivors, even);
                sums = (REAL4)(sums.xyz + other.xyz, fmin(sums.w, other.w));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (item == 0) {
        const REAL4 before = vload4(tile, totals);
        vstore4((REAL4)(before.xyz + sums.xyz, fmin(before.w, sums.w)), tile, totals);
    }
}
