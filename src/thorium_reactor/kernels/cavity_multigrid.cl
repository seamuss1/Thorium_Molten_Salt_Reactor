/* Multigrid on one slab of a box of cells, for two problems of the same shape:
 * the pressure (one field, insulated walls) and the neutron flux (GROUPS fields
 * coupled in every cell, with leakage through the walls).
 *
 * Every level has a ghost plane at either end of the slab. A level is described
 * by its size, the planes below it in the whole box (their parity decides the
 * colour of a cell), whether it ends at a wall, and its couplings, one over the
 * square of the cell size along x, y and z.
 *
 * The host defines REAL and, for the neutrons, GROUPS and the tables of the
 * material. Without GROUPS only the pressure kernels are compiled.
 */

typedef struct {
    int nx, ny, nz, below, low, high;
} Level;

#define LEVEL_ARGUMENTS int nx, int ny, int nz, int below, int low, int high
#define LEVEL (Level){nx, ny, nz, below, low, high}

/* Indices are 32 bits wide, because Intel's cards have no fast 64-bit multiplication.
 * The host checks that they suffice. */
inline uint cell(Level g, int i, int j, int k) { return (uint)(((k + 1) * g.ny + j) * g.nx + i); }

/* A mask of the faces that have a cell behind them: x low and high, y, z. */
inline int open_faces(Level g, int i, int j, int k)
{
    return (i > 0) | (i < g.nx - 1) << 1 | (j > 0) << 2 | (j < g.ny - 1) << 3 | (!g.low || k > 0) << 4
        | (!g.high || k < g.nz - 1) << 5;
}

/* The cell of one colour that a work item of a half-size launch stands for. */
inline int coloured(Level g, int half_i, int j, int k, int colour)
{
    return 2 * half_i + ((j + k + g.below + colour) & 1);
}

/* Weights of trilinear interpolation: a fine cell lies a quarter of a coarse
 * cell from its parent's centre. */
#define NEAR R(0.75)
#define FAR R(0.25)

/* -- pressure: laplacian(p) = rhs ------------------------------------------- */

inline REAL neighbours(Level g, global const REAL *p, int i, int j, int k, REAL4 w, REAL *diagonal)
{
    const int open = open_faces(g, i, j, k);
    const uint c = cell(g, i, j, k);
    REAL sum = R(0.0), weight = R(0.0);
    if (open & 1) { sum += w.x * p[c - 1]; weight += w.x; }
    if (open & 2) { sum += w.x * p[c + 1]; weight += w.x; }
    if (open & 4) { sum += w.y * p[c - g.nx]; weight += w.y; }
    if (open & 8) { sum += w.y * p[c + g.nx]; weight += w.y; }
    if (open & 16) { sum += w.z * p[c - (uint)g.nx * g.ny]; weight += w.z; }
    if (open & 32) { sum += w.z * p[c + (uint)g.nx * g.ny]; weight += w.z; }
    *diagonal = weight;
    return sum;
}

kernel void relax_pressure(global REAL *p, global const REAL *rhs, LEVEL_ARGUMENTS, REAL4 w, int colour)
{
    const Level g = LEVEL;
    const int j = get_global_id(1), k = get_global_id(2);
    const int i = coloured(g, get_global_id(0), j, k, colour);
    if (i >= nx)
        return;
    REAL diagonal;
    const REAL sum = neighbours(g, p, i, j, k, w, &diagonal);
    const uint c = cell(g, i, j, k);
    p[c] = (sum - rhs[c]) / diagonal;
}

/* The residual, averaged over the fine cells of a coarse one. ``split`` is 1 when
 * y is halved as well. */
kernel void restrict_pressure(global const REAL *p, global const REAL *rhs, LEVEL_ARGUMENTS, REAL4 w, int split,
                              global REAL *coarse)
{
    const Level g = LEVEL;
    const int ci = get_global_id(0), cj = get_global_id(1), ck = get_global_id(2);
    REAL total = R(0.0);
    for (int dk = 0; dk < 2; ++dk)
        for (int dj = 0; dj <= split; ++dj)
            for (int di = 0; di < 2; ++di) {
                const int i = 2 * ci + di, j = split ? 2 * cj + dj : cj, k = 2 * ck + dk;
                REAL diagonal;
                const REAL sum = neighbours(g, p, i, j, k, w, &diagonal);
                const uint c = cell(g, i, j, k);
                total += rhs[c] - (sum - diagonal * p[c]);
            }
    coarse[((uint)(ck + 1) * (split ? ny / 2 : ny) + cj) * (nx / 2) + ci] = total * (split ? R(0.125) : R(0.25));
}

/* Interpolate field ``coarse`` to fine cell (i, j, k). ``edge`` scales the value
 * that stands for the cell beyond a wall. */
inline REAL interpolated(Level g, global const REAL *coarse, int i, int j, int k, int split, REAL edge)
{
    const int cx = g.nx / 2, cy = split ? g.ny / 2 : g.ny;
    const int ci = i >> 1, cj = split ? j >> 1 : j, ck = k >> 1;
    const int ni = ci + ((i & 1) ? 1 : -1), nj = split ? cj + ((j & 1) ? 1 : -1) : cj, nk = ck + ((k & 1) ? 1 : -1);
    const bool wi = ni < 0 || ni >= cx, wj = split && (nj < 0 || nj >= cy);
    const bool wk = (g.low && nk < 0) || (g.high && nk >= g.nz / 2);
    REAL total = R(0.0);
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b <= split; ++b)
            for (int d = 0; d < 2; ++d) {
                REAL weight = (a ? FAR : NEAR) * (split ? (b ? FAR : NEAR) : R(1.0)) * (d ? FAR : NEAR);
                int x = ci, y = cj, z = ck;
                if (a) { if (wi) weight *= edge; else x = ni; }
                if (b) { if (wj) weight *= edge; else y = nj; }
                if (d) { if (wk) weight *= edge; else z = nk; }
                total += weight * coarse[((uint)(z + 1) * cy + y) * cx + x];
            }
    return total;
}

/* With ``ghosts`` the launch has two more planes: the ghost planes are corrected in
 * the same way as the neighbouring slab corrects those cells, which saves an exchange. */
kernel void correct_pressure(global REAL *p, LEVEL_ARGUMENTS, int split, global const REAL *coarse, uint skip,
                             int ghosts)
{
    const int i = get_global_id(0), j = get_global_id(1), k = (int)get_global_id(2) - ghosts;
    if ((low && k < 0) || (high && k >= nz))
        return;
    p[cell(LEVEL, i, j, k)] += interpolated(LEVEL, coarse + skip, i, j, k, split, R(1.0));
}

/* Sums of squares of the residual and of the right-hand side, per lane. */
kernel void pressure_residual(global const REAL *p, global const REAL *rhs, LEVEL_ARGUMENTS, REAL4 w, global WIDE *sums)
{
    const Level g = LEVEL;
    const int i = get_global_id(0), j = get_global_id(1);
    WIDE left = W(0.0), size = W(0.0);
    for (int k = 0; k < nz; ++k) {
        REAL diagonal;
        const REAL sum = neighbours(g, p, i, j, k, w, &diagonal);
        const uint c = cell(g, i, j, k);
        const REAL r = rhs[c] - (sum - diagonal * p[c]);
        left += r * r;
        size += rhs[c] * rhs[c];
    }
    sums[2 * (j * nx + i)] = left;
    sums[2 * (j * nx + i) + 1] = size;
}

/* Add up ``count`` interleaved quantities over the first ``rows`` rows, one part per lane. */
kernel void add_up(global const WIDE *values, uint rows, uint count, global WIDE *parts)
{
    const uint lane = get_global_id(0), lanes = get_global_size(0), quantity = get_global_id(1);
    WIDE total = W(0.0);
    for (uint row = lane; row < rows; row += lanes)
        total += values[row * count + quantity];
    parts[lane * count + quantity] = total;
}

#ifdef GROUPS
/* -- neutrons ---------------------------------------------------------------- */

/* The host's tables, per metre: DIFFUSION[g] in metres, REMOVAL[g], SCATTER[from][to]
 * (zero unless to > from), FISSION[g] neutrons produced, FISSIONS[g], PROMPT[g] the
 * prompt spectrum times 1 - beta, DELAYED[g]. Cross sections scale with the density
 * relative to the reference, and diffusion coefficients with one over it. */
MATERIAL_TABLES
#if GROUPS > 8
#error "The tables of ones and the loops are made for at most eight groups."
#endif

#define EACH_GROUP(g) __attribute__((opencl_unroll_hint(8))) for (int g = 0; g < GROUPS; ++g)

/* Coupling to the cell behind a face, for diffusion coefficient 1: the harmonic mean
 * of the two cells' coefficients is 2 / (sum of their densities). */
inline REAL shared(REAL here, REAL there, REAL w) { return w * R(2.0) / (here + there); }

/* Leakage of group g through a wall, per flux in the cell next to it: a cell's half
 * width of diffusion, then the vacuum (partial current in is zero). */
inline REAL leakage(int g, REAL density, REAL w)
{
    const REAL root = sqrt(w); /* one over the cell size */
    return root / (R(2.0) + density / (R(2.0) * DIFFUSION[g] * root));
}

/* Solve the coupled groups of one cell: (lower triangular - fission) phi = b. The
 * fission term has rank one, so two forward substitutions are enough. */
inline void solve_cell(const REAL *diagonal, REAL density, REAL fission, const REAL *b, REAL *phi)
{
    REAL spectrum[GROUPS];
    REAL from_b = R(0.0), from_spectrum = R(0.0);
    EACH_GROUP(g) {
        REAL sum_b = b[g], sum_s = PROMPT[g];
        EACH_GROUP(f)
            if (f < g) {
                sum_b += density * SCATTER[f][g] * phi[f];
                sum_s += density * SCATTER[f][g] * spectrum[f];
            }
        phi[g] = sum_b / diagonal[g];
        spectrum[g] = sum_s / diagonal[g];
        from_b += FISSION[g] * phi[g];
        from_spectrum += FISSION[g] * spectrum[g];
    }
    const REAL rate = fission * density;
    const REAL source = rate * from_b / (R(1.0) - rate * from_spectrum);
    EACH_GROUP(g)
        phi[g] += source * spectrum[g];
}

/* What every kernel below needs of a cell: its density, its couplings to the six
 * neighbours for a diffusion coefficient of 1, and the walls' leakage. */
typedef struct {
    uint c, field;
    REAL density;
    REAL face[6];
    int open;
    /* Bit 0: the first plane of the slab. Bit 1: the last. */
    int edge;
} Around;

inline Around around(Level g, global const REAL *density, int i, int j, int k, REAL4 w)
{
    Around a;
    a.c = cell(g, i, j, k);
    a.field = (uint)(g.nz + 2) * g.ny * g.nx;
    a.open = open_faces(g, i, j, k);
    a.edge = (k == 0) | (k == g.nz - 1) << 1;
    a.density = density[a.c];
    const uint plane = (uint)g.nx * g.ny;
    a.face[0] = a.open & 1 ? shared(a.density, density[a.c - 1], w.x) : R(0.0);
    a.face[1] = a.open & 2 ? shared(a.density, density[a.c + 1], w.x) : R(0.0);
    a.face[2] = a.open & 4 ? shared(a.density, density[a.c - g.nx], w.y) : R(0.0);
    a.face[3] = a.open & 8 ? shared(a.density, density[a.c + g.nx], w.y) : R(0.0);
    a.face[4] = a.open & 16 ? shared(a.density, density[a.c - plane], w.z) : R(0.0);
    a.face[5] = a.open & 32 ? shared(a.density, density[a.c + plane], w.z) : R(0.0);
    return a;
}

/* Leakage through the walls of a cell. ``flat`` marks sides across y as mirrors. */
inline REAL walls(const Around *a, int g, REAL4 w, int flat)
{
    REAL total = R(0.0);
    if (!(a->open & 1)) total += leakage(g, a->density, w.x);
    if (!(a->open & 2)) total += leakage(g, a->density, w.x);
    if (!flat && !(a->open & 4)) total += leakage(g, a->density, w.y);
    if (!flat && !(a->open & 8)) total += leakage(g, a->density, w.y);
    if (!(a->open & 16)) total += leakage(g, a->density, w.z);
    if (!(a->open & 32)) total += leakage(g, a->density, w.z);
    return total;
}

/* What group n's neutrons do across the faces of a cell, for a diffusion coefficient
 * of 1, with the neighbours counted ``scale`` times, or ``beyond`` times where they
 * belong to another slab. Taking differences first matters:
 * on fine meshes the sums are thousands of times the balance they leave, and the
 * rounding of sums would show in the reactivity. */
inline REAL exchanged(global const REAL *e, REAL here, REAL scale, REAL beyond, const Around *a, int nx, uint plane)
{
    REAL total = R(0.0);
    if (a->open & 1) total += a->face[0] * (scale * e[-1] - here);
    if (a->open & 2) total += a->face[1] * (scale * e[1] - here);
    if (a->open & 4) total += a->face[2] * (scale * e[-nx] - here);
    if (a->open & 8) total += a->face[3] * (scale * e[nx] - here);
    if (a->open & 16) total += a->face[4] * ((a->edge & 1 ? beyond : scale) * e[-(int)plane] - here);
    if (a->open & 32) total += a->face[5] * ((a->edge & 2 ? beyond : scale) * e[plane] - here);
    return total;
}

/* What is missing in the balance of every group in one cell, whose flux is ``here``. */
inline void flux_residual(Level g, global const REAL *flux, global const REAL *rhs, const Around *a, const REAL *lost,
                          constant const REAL *scale, constant const REAL *beyond, REAL fission, const REAL *here,
                          REAL *left)
{
    REAL born = R(0.0);
    EACH_GROUP(n) born += FISSION[n] * here[n];
    born *= fission * a->density;
    EACH_GROUP(n) {
        const uint at = n * a->field + a->c;
        REAL gain = rhs[at] + PROMPT[n] * born - lost[n] * here[n];
        EACH_GROUP(f)
            if (f < n)
                gain += a->density * SCATTER[f][n] * here[f];
        left[n] = gain + DIFFUSION[n] * exchanged(flux + at, here[n], scale[n], beyond[n], a, g.nx, (uint)g.nx * g.ny);
    }
}

/* What a cell loses of each group's flux other than to its neighbours. */
inline void losses(const Around *a, REAL4 w, int flat, REAL inertia, REAL *lost)
{
    EACH_GROUP(n) lost[n] = walls(a, n, w, flat) + a->density * REMOVAL[n] + inertia * INVERSE_SPEED[n];
}

/* ``fission`` is 1/k, lowered a little on the coarse levels to keep them well away
 * from criticality; ``inertia`` is one over the time step, or zero. The flux next door
 * counts ``scale`` times, group by group. What a cell held before does not affect the
 * result, except in rounding, so relaxing one colour with a scale and then the other
 * without rescales the whole field. The ghost planes are not relaxed, so there the
 * second colour needs the scale as well: ``beyond``. */
kernel void relax_flux(global REAL *flux, global const REAL *rhs, global const REAL *density, LEVEL_ARGUMENTS, REAL4 w,
                       int flat, REAL fission, REAL inertia, int colour, constant const REAL *scale,
                       constant const REAL *beyond)
{
    const Level g = LEVEL;
    const int j = get_global_id(1), k = get_global_id(2);
    const int i = coloured(g, get_global_id(0), j, k, colour);
    if (i >= nx)
        return;
    const Around a = around(g, density, i, j, k, w);
    const REAL out = a.face[0] + a.face[1] + a.face[2] + a.face[3] + a.face[4] + a.face[5];
    REAL here[GROUPS], lost[GROUPS], left[GROUPS], diagonal[GROUPS], change[GROUPS];
    EACH_GROUP(n) here[n] = scale[n] * flux[n * a.field + a.c];
    losses(&a, w, flat, inertia, lost);
    flux_residual(g, flux, rhs, &a, lost, scale, beyond, fission, here, left);
    EACH_GROUP(n) diagonal[n] = DIFFUSION[n] * out + lost[n];
    solve_cell(diagonal, a.density, fission, left, change);
    EACH_GROUP(n) flux[n * a.field + a.c] = here[n] + change[n];
}

constant const REAL AS_IT_IS[] = {R(1.0), R(1.0), R(1.0), R(1.0), R(1.0), R(1.0), R(1.0), R(1.0)};

kernel void restrict_flux(global const REAL *flux, global const REAL *rhs, global const REAL *density, LEVEL_ARGUMENTS,
                          REAL4 w, int flat, REAL fission, REAL inertia, int split, global REAL *coarse)
{
    const int ci = get_global_id(0), cj = get_global_id(1), ck = get_global_id(2);
    REAL total[GROUPS];
    EACH_GROUP(n) total[n] = R(0.0);
    for (int dk = 0; dk < 2; ++dk)
        for (int dj = 0; dj <= split; ++dj)
            for (int di = 0; di < 2; ++di) {
                const Around a = around(LEVEL, density, 2 * ci + di, split ? 2 * cj + dj : cj, 2 * ck + dk, w);
                REAL here[GROUPS], lost[GROUPS], left[GROUPS];
                EACH_GROUP(n) here[n] = flux[n * a.field + a.c];
                losses(&a, w, flat, inertia, lost);
                flux_residual(LEVEL, flux, rhs, &a, lost, AS_IT_IS, AS_IT_IS, fission, here, left);
                EACH_GROUP(n) total[n] += left[n];
            }
    const int cx = nx / 2, cy = split ? ny / 2 : ny;
    const uint c = ((uint)(ck + 1) * cy + cj) * cx + ci, field = (uint)(nz / 2 + 2) * cy * cx;
    EACH_GROUP(n)
        coarse[n * field + c] = total[n] * (split ? R(0.125) : R(0.25));
}

kernel void average_density(global const REAL *density, LEVEL_ARGUMENTS, int split, global REAL *coarse)
{
    const int ci = get_global_id(0), cj = get_global_id(1), ck = get_global_id(2);
    REAL total = R(0.0);
    for (int dk = 0; dk < 2; ++dk)
        for (int dj = 0; dj <= split; ++dj)
            for (int di = 0; di < 2; ++di)
                total += density[cell(LEVEL, 2 * ci + di, split ? 2 * cj + dj : cj, 2 * ck + dk)];
    coarse[((uint)(ck + 1) * (split ? ny / 2 : ny) + cj) * (nx / 2) + ci] = total * (split ? R(0.125) : R(0.25));
}

/* A wall lets flux through, so what stands beyond it continues the slope to the
 * vacuum: 2 * surface - cell, with the surface at cell / (1 + h / 4D). */
kernel void correct_flux(global REAL *flux, LEVEL_ARGUMENTS, REAL4 w, int split, global const REAL *coarse,
                         uint skip, uint coarse_field, int ghosts)
{
    const int i = get_global_id(0), j = get_global_id(1), k = (int)get_global_id(2) - ghosts;
    if ((low && k < 0) || (high && k >= nz))
        return;
    const uint c = cell(LEVEL, i, j, k), field = (uint)(nz + 2) * ny * nx;
    const REAL size = R(2.0) / sqrt(w.x);
    EACH_GROUP(n) {
        const REAL edge = R(2.0) / (R(1.0) + size / (R(4.0) * DIFFUSION[n])) - R(1.0);
        flux[n * field + c] += interpolated(LEVEL, coarse + skip + n * coarse_field, i, j, k, split, edge);
    }
}

/* -- between the flux and the rest of the reactor ------------------------------ */

/* density = 1 - expansion * temperature above the reference, from the padded array
 * of transported scalars. */
kernel void find_density(global const REAL *theta, uint skip, REAL expansion, global REAL *density, uint plane)
{
    const uint c = get_global_id(0);
    density[plane + c] = R(1.0) - expansion * theta[skip + c];
}

/* What the neutrons of a step start from: decays of precursors, times 1/k in
 * ``fission``, and with ``inertia`` the flux ``scale`` * ``flux`` of the step before. */
kernel void flux_source(global const REAL *delayed, uint skip, global const REAL *flux, constant const REAL *scale,
                        uint plane, uint field, REAL fission, REAL inertia, global REAL *rhs)
{
    const uint c = get_global_id(0);
    const REAL late = fission * delayed[skip + c];
    EACH_GROUP(n) {
        const uint at = n * field + plane + c;
        rhs[at] = DELAYED[n] * late
            + (inertia > R(0.0) ? inertia * INVERSE_SPEED[n] * scale[n] * flux[at] : R(0.0));
    }
}

/* The importance of a neutron is close to a product of three profiles, one along each
 * axis: ``profiles`` has nx, ny and nz + 2 values, the last with those of the ghost
 * planes. Balances over the whole box are weighted with it, which makes them blind to
 * small errors in the shape of the flux. */
typedef struct {
    REAL x, y, z;
    constant const REAL *along_x, *along_y, *along_z;
} Importance;

inline Importance importance(Level g, constant const REAL *profiles, int i, int j, int k)
{
    Importance p;
    p.along_x = profiles + i;
    p.along_y = profiles + g.nx + j;
    p.along_z = profiles + g.nx + g.ny + k + 1;
    p.x = *p.along_x;
    p.y = *p.along_y;
    p.z = *p.along_z;
    return p;
}

/* What the balance of each group needs, per column of cells: importance times density
 * times flux, importance times flux, what diffusion and leakage take of the importance,
 * and density times flux by itself. The last three say how the flux of all groups leans
 * along x, y and z, which none of the others would show. */
enum { BALANCE = 4 * GROUPS + 3 };
kernel void flux_balance(global const REAL *flux, global const REAL *density, LEVEL_ARGUMENTS, REAL4 w, int flat,
                         constant const REAL *profiles, int planes, global WIDE *columns)
{
    const Level g = LEVEL;
    const int i = get_global_id(0), j = get_global_id(1);
    WIDE sums[BALANCE];
    for (int n = 0; n < BALANCE; ++n)
        sums[n] = W(0.0);
    for (int k = 0; k < nz; ++k) {
        const Around a = around(g, density, i, j, k, w);
        const Importance p = importance(g, profiles, i, j, k);
        REAL x = R(0.0), y = R(0.0), z = R(0.0);
        if (a.open & 1) x += a.face[0] * (p.x - p.along_x[-1]);
        if (a.open & 2) x += a.face[1] * (p.x - p.along_x[1]);
        if (a.open & 4) y += a.face[2] * (p.y - p.along_y[-1]);
        if (a.open & 8) y += a.face[3] * (p.y - p.along_y[1]);
        if (a.open & 16) z += a.face[4] * (p.z - p.along_z[-1]);
        if (a.open & 32) z += a.face[5] * (p.z - p.along_z[1]);
        const WIDE here = p.x * p.y * p.z, spread = x * p.y * p.z + p.x * y * p.z + p.x * p.y * z;
        const WIDE dense = a.density;
        REAL all = R(0.0);
        EACH_GROUP(n) {
            const WIDE value = flux[n * a.field + a.c];
            all += (REAL)value;
            sums[n] += here * dense * value;
            sums[GROUPS + n] += here * value;
            sums[2 * GROUPS + n] += (DIFFUSION[n] * spread + (a.open != 63 ? walls(&a, n, w, flat) * here : W(0.0))) * value;
            sums[3 * GROUPS + n] += dense * value;
        }
        sums[4 * GROUPS] += all * ((i + R(0.5)) / nx - R(0.5));
        sums[4 * GROUPS + 1] += all * ((j + R(0.5)) / ny - R(0.5));
        sums[4 * GROUPS + 2] += all * ((below + k + R(0.5)) / planes - R(0.5));
    }
    for (int n = 0; n < BALANCE; ++n)
        columns[(uint)(j * nx + i) * BALANCE + n] = sums[n];
}

/* Importance times ``values``, summed over each column of cells. */
kernel void weigh(global const REAL *values, uint skip, LEVEL_ARGUMENTS, constant const REAL *profiles,
                  global WIDE *columns)
{
    const Level g = LEVEL;
    const int i = get_global_id(0), j = get_global_id(1);
    WIDE total = W(0.0);
    for (int k = 0; k < nz; ++k) {
        const Importance p = importance(g, profiles, i, j, k);
        total += (WIDE)(p.x * p.y * p.z) * values[skip + (uint)((k * ny + j) * nx + i)];
    }
    columns[j * nx + i] = total;
}

/* Neutrons and heat from fission in every cell, into arrays with the flow's padding. */
kernel void fission_source(global const REAL *flux, constant const REAL *scale, global const REAL *density, uint plane,
                           uint field, global REAL *out, uint skip, uint out_field, REAL heat)
{
    const uint c = get_global_id(0);
    REAL produced = R(0.0), fissions = R(0.0);
    EACH_GROUP(n) {
        const REAL value = scale[n] * flux[n * field + plane + c];
        produced += FISSION[n] * value;
        fissions += FISSIONS[n] * value;
    }
    out[skip + c] = produced * density[plane + c];
    out[out_field + skip + c] = fissions * density[plane + c] * heat;
}
#endif
