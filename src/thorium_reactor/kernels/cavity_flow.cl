/* Incompressible flow and transported scalars in a box, on one slab of it.
 *
 * A marker-and-cell grid: scalars and pressure sit at cell centres, and u[i],
 * v[j], w[k] on the face between a cell and the next one up. The box is cut
 * along z, so x is the fastest index and every plane is contiguous. Each array
 * has PAD further planes at either end. They hold the neighbouring slab's cells
 * or, at the end of the box, what fill_ends() writes there.
 *
 * The host defines REAL, NX, NY, NZ (of this slab), PAD, RDX, RDY, RDZ (one over
 * the cell size), YSIDE (-1 for no-slip walls across y, 1 for a two-dimensional
 * problem of one cell) and, for a turbulent run, LES.
 */

/* Indices are 32 bits wide, because Intel's cards have no fast 64-bit multiplication.
 * The host checks that they suffice. */
#define PLANE ((uint)(NX * NY))
#define AT(i, j, k) ((uint)((k) + PAD) * PLANE + (uint)((j) * NX + (i)))
#define CELLS ((uint)(NZ + 2 * PAD) * PLANE)

/* The pressure solver's arrays have one ghost plane. */
#define SOLVER(c) ((c) - (PAD - 1) * PLANE)

inline REAL half_sum(REAL a, REAL b) { return R(0.5) * (a + b); }

/* A velocity along x. The wall at the low end has no storage of its own. Loads are
 * unconditional, so that the compiler can share them between the terms that need them. */
inline REAL UX(global const REAL *u, int i, int j, int k)
{
    const int row = clamp(j, 0, NY - 1);
    const REAL value = u[AT(max(i, 0), row, k)];
    return i < 0 ? R(0.0) : row == j ? value : YSIDE * value;
}

inline REAL VY(global const REAL *v, int i, int j, int k)
{
    const int column = clamp(i, 0, NX - 1);
    const REAL value = v[AT(column, max(j, 0), k)];
    return j < 0 ? R(0.0) : column == i ? value : -value;
}

inline REAL WZ(global const REAL *w, int i, int j, int k)
{
    const int column = clamp(i, 0, NX - 1), row = clamp(j, 0, NY - 1);
    const REAL value = w[AT(column, row, k)];
    return column != i ? -value : row != j ? YSIDE * value : value;
}

/* The nearest cell inside, across x and y; z has its ghost planes. */
inline REAL Q(global const REAL *q, int i, int j, int k)
{
    return q[AT(clamp(i, 0, NX - 1), clamp(j, 0, NY - 1), k)];
}

/* The ghost planes at the ends of the box, where the walls are. A velocity along the
 * wall is mirrored about the wall's own, so that their mean is right; one across it is
 * zero on the wall, whose face at the top is the last one stored. */
kernel void fill_velocity_ends(global REAL *u, global REAL *v, global REAL *w, int low, int high, REAL lid)
{
    const int i = get_global_id(0), j = get_global_id(1);
    for (int depth = 0; depth < PAD; ++depth) {
        const uint inside = AT(i, j, depth), ghost = AT(i, j, -1 - depth);
        if (low) {
            u[ghost] = -u[inside];
            v[ghost] = -v[inside];
            w[ghost] = depth == 0 ? R(0.0) : -w[AT(i, j, depth - 1)];
        }
        const uint under = AT(i, j, NZ - 1 - depth), over = AT(i, j, NZ + depth);
        if (high) {
            u[over] = R(2.0) * lid - u[under];
            v[over] = -v[under];
            w[over] = -w[AT(i, j, NZ - 2 - depth)];
        }
    }
}

/* The same for as many cell-centred arrays as the launch has planes. With ``sign`` 1
 * they have no gradient at the wall, with -1 they vanish on it. */
kernel void fill_ends(global REAL *q, int low, int high, REAL sign)
{
    const int i = get_global_id(0), j = get_global_id(1);
    global REAL *field = q + get_global_id(2) * CELLS;
    for (int depth = 0; depth < PAD; ++depth) {
        if (low)
            field[AT(i, j, -1 - depth)] = sign * field[AT(i, j, depth)];
        if (high)
            field[AT(i, j, NZ + depth)] = sign * field[AT(i, j, NZ - 1 - depth)];
    }
}

#ifdef LES
/* The eddy viscosity is zero on a wall, so beyond it stands the opposite of what is
 * inside. The ghost planes hold that already. */
inline REAL eddies(global const REAL *eddy, int i, int j, int k)
{
    const REAL value = Q(eddy, i, j, k);
    const bool beyond_x = i < 0 || i >= NX, beyond_y = NY > 1 && (j < 0 || j >= NY);
    return beyond_x != beyond_y ? -value : value;
}
#define VISCOSITY(i, j, k) (NU + eddies(eddy, i, j, k))
#else
#define VISCOSITY(i, j, k) NU
#endif

/* One stage of a Runge-Kutta step: out = keep * start + take * (now + dt * rate(now)).
 * ``high`` says that the slab ends at the top wall. The buoyancy is taken from
 * the temperature above the reference, theta + ahead * (theta - theta_before). */
kernel void advance_velocity(global const REAL *start_u, global const REAL *start_v, global const REAL *start_w,
                             global const REAL *u, global const REAL *v, global const REAL *w,
                             global REAL *out_u, global REAL *out_v, global REAL *out_w,
                             global const REAL *pressure, global const REAL *theta, global const REAL *theta_before,
                             global const REAL *eddy, REAL keep, REAL take, REAL dt, REAL ahead, int high)
{
    const int i = get_global_id(0), j = get_global_id(1), k = get_global_id(2);
    const uint c = AT(i, j, k);
    const REAL p = pressure[c];
    const REAL u0 = u[c], v0 = v[c], w0 = w[c];
    const REAL u_low = UX(u, i - 1, j, k), v_low = VY(v, i, j - 1, k), w_low = WZ(w, i, j, k - 1);

    /* Fluxes through the edges of the three staggered volumes that share this
     * cell: each is momentum carried across minus the shear stress there. */
#define EDGE_XY(ii, jj)                                                                                    \
    (half_sum(UX(u, ii, jj, k), UX(u, ii, jj + 1, k)) * half_sum(VY(v, ii, jj, k), VY(v, ii + 1, jj, k))       \
     - viscosity_xy(ii, jj)                                                                                \
        * ((UX(u, ii, jj + 1, k) - UX(u, ii, jj, k)) * RDY + (VY(v, ii + 1, jj, k) - VY(v, ii, jj, k)) * RDX))
#define EDGE_XZ(ii, kk)                                                                                    \
    (half_sum(UX(u, ii, j, kk), UX(u, ii, j, kk + 1)) * half_sum(WZ(w, ii, j, kk), WZ(w, ii + 1, j, kk))       \
     - viscosity_xz(ii, kk)                                                                                \
        * ((UX(u, ii, j, kk + 1) - UX(u, ii, j, kk)) * RDZ + (WZ(w, ii + 1, j, kk) - WZ(w, ii, j, kk)) * RDX))
#define EDGE_YZ(jj, kk)                                                                                    \
    (half_sum(VY(v, i, jj, kk), VY(v, i, jj, kk + 1)) * half_sum(WZ(w, i, jj, kk), WZ(w, i, jj + 1, kk))       \
     - viscosity_yz(jj, kk)                                                                                \
        * ((VY(v, i, jj, kk + 1) - VY(v, i, jj, kk)) * RDZ + (WZ(w, i, jj + 1, kk) - WZ(w, i, jj, kk)) * RDY))
#ifdef LES
#define viscosity_xy(ii, jj)                                                                               \
    R(0.25) * (VISCOSITY(ii, jj, k) + VISCOSITY(ii + 1, jj, k) + VISCOSITY(ii, jj + 1, k) + VISCOSITY(ii + 1, jj + 1, k))
#define viscosity_xz(ii, kk)                                                                               \
    R(0.25) * (VISCOSITY(ii, j, kk) + VISCOSITY(ii + 1, j, kk) + VISCOSITY(ii, j, kk + 1) + VISCOSITY(ii + 1, j, kk + 1))
#define viscosity_yz(jj, kk)                                                                               \
    R(0.25) * (VISCOSITY(i, jj, kk) + VISCOSITY(i, jj + 1, kk) + VISCOSITY(i, jj, kk + 1) + VISCOSITY(i, jj + 1, kk + 1))
#else
#define viscosity_xy(ii, jj) NU
#define viscosity_xz(ii, kk) NU
#define viscosity_yz(jj, kk) NU
#endif

    const REAL xy = EDGE_XY(i, j), xz = EDGE_XZ(i, k), yz = EDGE_YZ(j, k);
    const REAL here = VISCOSITY(i, j, k);
    const REAL uu = half_sum(u_low, u0) * half_sum(u_low, u0) - R(2.0) * here * (u0 - u_low) * RDX;
    const REAL vv = half_sum(v_low, v0) * half_sum(v_low, v0) - R(2.0) * here * (v0 - v_low) * RDY;
    const REAL ww = half_sum(w_low, w0) * half_sum(w_low, w0) - R(2.0) * here * (w0 - w_low) * RDZ;

    REAL next_u = R(0.0), next_v = R(0.0), next_w = R(0.0);
    if (i < NX - 1) {
        const REAL beyond = UX(u, i + 1, j, k);
        const REAL far = half_sum(u0, beyond) * half_sum(u0, beyond)
            - R(2.0) * VISCOSITY(i + 1, j, k) * (beyond - u0) * RDX;
        const REAL rate = -(far - uu) * RDX - (xy - EDGE_XY(i, j - 1)) * RDY - (xz - EDGE_XZ(i, k - 1)) * RDZ
            - (pressure[AT(i + 1, j, k)] - p) * RDX;
        next_u = keep * start_u[c] + take * (u0 + dt * rate);
    }
    if (j < NY - 1) {
        const REAL beyond = VY(v, i, j + 1, k);
        const REAL far = half_sum(v0, beyond) * half_sum(v0, beyond)
            - R(2.0) * VISCOSITY(i, j + 1, k) * (beyond - v0) * RDY;
        const REAL rate = -(EDGE_XY(i, j) - EDGE_XY(i - 1, j)) * RDX - (far - vv) * RDY - (yz - EDGE_YZ(j, k - 1)) * RDZ
            - (pressure[AT(i, j + 1, k)] - p) * RDY;
        next_v = keep * start_v[c] + take * (v0 + dt * rate);
    }
    if (!(high && k == NZ - 1)) {
        const uint up = AT(i, j, k + 1);
        const REAL beyond = WZ(w, i, j, k + 1);
        const REAL far = half_sum(w0, beyond) * half_sum(w0, beyond)
            - R(2.0) * VISCOSITY(i, j, k + 1) * (beyond - w0) * RDZ;
        const REAL warm = half_sum(theta[c] + ahead * (theta[c] - theta_before[c]),
                                   theta[up] + ahead * (theta[up] - theta_before[up]));
        const REAL rate = -(EDGE_XZ(i, k) - EDGE_XZ(i - 1, k)) * RDX - (EDGE_YZ(j, k) - EDGE_YZ(j - 1, k)) * RDY
            - (far - ww) * RDZ - (pressure[up] - p) * RDZ + BUOYANCY * warm;
        next_w = keep * start_w[c] + take * (w0 + dt * rate);
    }
    out_u[c] = next_u;
    out_v[c] = next_v;
    out_w[c] = next_w;
}

/* Divergence over dt, which the pressure increment has to remove. */
kernel void divergence(global const REAL *u, global const REAL *v, global const REAL *w, global REAL *rhs, REAL rdt)
{
    const int i = get_global_id(0), j = get_global_id(1), k = get_global_id(2);
    const uint c = AT(i, j, k);
    rhs[SOLVER(c)] = rdt
        * ((u[c] - UX(u, i - 1, j, k)) * RDX + (v[c] - VY(v, i, j - 1, k)) * RDY + (w[c] - w[AT(i, j, k - 1)]) * RDZ);
}

/* Subtract the gradient of the increment, add it to the pressure, and leave the
 * mean of the old and the new velocity, which is free of divergence as well. */
kernel void project(global REAL *u, global REAL *v, global REAL *w, global const REAL *old_u, global const REAL *old_v,
                    global const REAL *old_w, global REAL *mean_u, global REAL *mean_v, global REAL *mean_w,
                    global const REAL *increment, global REAL *pressure, REAL dt, int high)
{
    const int i = get_global_id(0), j = get_global_id(1), k = get_global_id(2);
    const uint c = AT(i, j, k);
    const REAL here = increment[SOLVER(c)];
    REAL new_u = u[c], new_v = v[c], new_w = w[c];
    if (i < NX - 1)
        new_u -= dt * (increment[SOLVER(AT(i + 1, j, k))] - here) * RDX;
    if (j < NY - 1)
        new_v -= dt * (increment[SOLVER(AT(i, j + 1, k))] - here) * RDY;
    if (!(high && k == NZ - 1))
        new_w -= dt * (increment[SOLVER(AT(i, j, k + 1))] - here) * RDZ;
    u[c] = new_u;
    v[c] = new_v;
    w[c] = new_w;
    mean_u[c] = half_sum(old_u[c], new_u);
    mean_v[c] = half_sum(old_v[c], new_v);
    mean_w[c] = half_sum(old_w[c], new_w);
    pressure[c] += here;
}

#ifdef LES
/* Vreman's eddy viscosity (Phys. Fluids 16, 2004), from velocities averaged to
 * cell centres. It vanishes in laminar shear and at walls without damping. The launch
 * starts one plane below the slab and ends one above it. */
kernel void eddy_viscosity(global const REAL *u, global const REAL *v, global const REAL *w, global REAL *eddy)
{
    const int i = get_global_id(0), j = get_global_id(1), k = (int)get_global_id(2) - 1;
#define UC(ii, jj, kk) half_sum(UX(u, (ii) - 1, jj, kk), UX(u, ii, jj, kk))
#define VC(ii, jj, kk) half_sum(VY(v, ii, (jj) - 1, kk), VY(v, ii, jj, kk))
#define WC(ii, jj, kk) half_sum(WZ(w, ii, jj, (kk) - 1), WZ(w, ii, jj, kk))
    const REAL rx = R(0.5) * RDX, ry = R(0.5) * RDY, rz = R(0.5) * RDZ;
    /* gradient[a][b]: how component b changes along a. */
    const REAL g[3][3] = {
        {(UX(u, i, j, k) - UX(u, i - 1, j, k)) * RDX, (VC(i + 1, j, k) - VC(i - 1, j, k)) * rx,
         (WC(i + 1, j, k) - WC(i - 1, j, k)) * rx},
        {(UC(i, j + 1, k) - UC(i, j - 1, k)) * ry, (VY(v, i, j, k) - VY(v, i, j - 1, k)) * RDY,
         (WC(i, j + 1, k) - WC(i, j - 1, k)) * ry},
        {(UC(i, j, k + 1) - UC(i, j, k - 1)) * rz, (VC(i, j, k + 1) - VC(i, j, k - 1)) * rz,
         (WZ(w, i, j, k) - WZ(w, i, j, k - 1)) * RDZ},
    };
#if NY > 1
    const REAL size[3] = {R(1.0) / (RDX * RDX), R(1.0) / (RDY * RDY), R(1.0) / (RDZ * RDZ)};
#else
    const REAL size[3] = {R(1.0) / (RDX * RDX), R(0.0), R(1.0) / (RDZ * RDZ)};
#endif
    REAL total = R(0.0);
    REAL b[3][3];
    for (int a = 0; a < 3; ++a)
        for (int c = 0; c < 3; ++c) {
            total += g[a][c] * g[a][c];
            b[a][c] = R(0.0);
            for (int m = 0; m < 3; ++m)
                b[a][c] += size[m] * g[m][a] * g[m][c];
        }
    const REAL second = b[0][0] * b[1][1] - b[0][1] * b[0][1] + b[0][0] * b[2][2] - b[0][2] * b[0][2]
        + b[1][1] * b[2][2] - b[1][2] * b[1][2];
    eddy[AT(i, j, k)] = total > R(1.0e-20) ? EDDY_CONSTANT * sqrt(max(second, R(0.0)) / total) : R(0.0);
}
#endif

/* Koren's third-order limited value at a face, from the cells upwind of it. */
inline REAL face_value(REAL far, REAL upwind, REAL downwind)
{
    const REAL ahead = downwind - upwind, behind = upwind - far;
    if (ahead * behind <= R(0.0))
        return upwind;
    const REAL size = min(min(fabs(ahead), fabs(behind)), (fabs(behind) + R(2.0) * fabs(ahead)) * R(0.16666666666666666));
    return upwind + copysign(size, ahead);
}

/* What crosses the face between ``below`` and ``above``, with the cells beyond them. */
inline REAL carried(REAL speed, REAL below_far, REAL below, REAL above, REAL above_far, REAL conductance)
{
    const bool upward = speed > R(0.0);
    const REAL value = face_value(upward ? below_far : above_far, upward ? below : above, upward ? above : below);
    return speed * value - conductance * (above - below);
}

/* The host's tables for the SCALARS, of which the first is the temperature: what
 * array of ``source`` feeds each, by how much, its decay rate and its diffusivity. */
SCALAR_TABLES

/* One Runge-Kutta stage of all scalars:
 * dq/dt = -div(velocity * q) + div(diffusivity * grad q) + gain * source - loss * q.
 * A work item advances FUSED of them, which share the reading of the velocities, and
 * the launch has one slab's planes for each such bundle. ``growth`` scales the fission
 * rate in ``source`` to the middle of the step. */
kernel void advance_scalars(global const REAL *start, global const REAL *now, global REAL *out, global const REAL *u,
                            global const REAL *v, global const REAL *w, global const REAL *source,
                            global const REAL *eddy, REAL growth, REAL cooling, REAL keep, REAL take, REAL dt)
{
    const uint bundle = get_global_id(2) % BUNDLES;
    const int i = get_global_id(0), j = get_global_id(1), k = get_global_id(2) / BUNDLES;
    const uint c = AT(i, j, k);
    const REAL xl_speed = UX(u, i - 1, j, k), xh_speed = u[c];
    const REAL zl_speed = w[AT(i, j, k - 1)], zh_speed = w[c];
#if NY > 1
    const REAL yl_speed = VY(v, i, j - 1, k), yh_speed = v[c];
#endif
#ifdef LES
    const REAL here = eddy[c];
#define MIXING(ii, jj, kk) EDDY_RATIO * half_sum(here, Q(eddy, ii, jj, kk))
#else
#define MIXING(ii, jj, kk) R(0.0)
#endif
    const REAL xl_mixing = MIXING(i - 1, j, k), xh_mixing = MIXING(i + 1, j, k);
    const REAL zl_mixing = MIXING(i, j, k - 1), zh_mixing = MIXING(i, j, k + 1);
#if NY > 1
    const REAL yl_mixing = MIXING(i, j - 1, k), yh_mixing = MIXING(i, j + 1, k);
#endif
    for (uint number = bundle * FUSED; number < min((bundle + 1) * FUSED, (uint)SCALARS); ++number) {
        global const REAL *q = now + number * CELLS;
        const REAL gain = number ? growth * GAIN[number] : GAIN[0], loss = number ? LOSS[number] : cooling;
        const REAL slow = DIFFUSIVITY[number];
        const REAL q0 = q[c];
        const REAL xl = Q(q, i - 1, j, k), xh = Q(q, i + 1, j, k), xll = Q(q, i - 2, j, k), xhh = Q(q, i + 2, j, k);
        const REAL zl = q[AT(i, j, k - 1)], zh = q[AT(i, j, k + 1)], zll = q[AT(i, j, k - 2)], zhh = q[AT(i, j, k + 2)];
        REAL rate = (carried(xl_speed, xll, xl, q0, xh, (slow + xl_mixing) * RDX)
                     - carried(xh_speed, xl, q0, xh, xhh, (slow + xh_mixing) * RDX)) * RDX
            + (carried(zl_speed, zll, zl, q0, zh, (slow + zl_mixing) * RDZ)
               - carried(zh_speed, zl, q0, zh, zhh, (slow + zh_mixing) * RDZ)) * RDZ;
#if NY > 1
        const REAL yl = Q(q, i, j - 1, k), yh = Q(q, i, j + 1, k), yll = Q(q, i, j - 2, k), yhh = Q(q, i, j + 2, k);
        rate += (carried(yl_speed, yll, yl, q0, yh, (slow + yl_mixing) * RDY)
                 - carried(yh_speed, yl, q0, yh, yhh, (slow + yh_mixing) * RDY)) * RDY;
#endif
        rate += gain * source[SOURCE[number] * CELLS + c] - loss * q0;
        out[number * CELLS + c] = keep * start[number * CELLS + c] + take * (q0 + dt * rate);
    }
}

/* target = offset * source + sum of weight[n] * fields[n], for sums over transported scalars. */
kernel void combine(global const REAL *source, uint source_number, REAL offset, global const REAL *fields, uint first,
                    uint count, constant const REAL *weight, global REAL *target, uint target_number)
{
    const uint c = get_global_id(0) + PAD * PLANE;
    REAL total = offset == R(0.0) ? R(0.0) : offset * source[source_number * CELLS + c];
    for (uint n = 0; n < count; ++n)
        total += weight[n] * fields[(first + n) * CELLS + c];
    target[target_number * CELLS + c] = total;
}

/* For the record, per lane: the largest speed over the cell size, summed over the
 * directions; the largest square of the speed; the highest and the lowest temperature;
 * and sums of the square of the speed, of vertical speed times temperature, and of
 * every scalar. */
enum { FLOW_RECORD = 6 + SCALARS };
kernel void flow_record(global const REAL *u, global const REAL *v, global const REAL *w, global const REAL *scalars,
                        global WIDE *record)
{
    const uint lane = get_global_id(0), lanes = get_global_size(0);
    const uint first = PAD * PLANE, count = NZ * PLANE;
    REAL courant = R(0.0), hottest = -INFINITY, coldest = INFINITY, fastest = R(0.0);
    WIDE energy = W(0.0), lift = W(0.0), sums[SCALARS];
    for (int n = 0; n < SCALARS; ++n)
        sums[n] = W(0.0);
    for (uint c = first + lane; c < first + count; c += lanes) {
        courant = max(courant, fabs(u[c]) * RDX + fabs(v[c]) * RDY + fabs(w[c]) * RDZ);
        /* A comparison drops NaN, but the sums keep it. */
        const REAL squared = u[c] * u[c] + v[c] * v[c] + w[c] * w[c];
        fastest = max(fastest, squared);
        energy += squared;
        hottest = max(hottest, scalars[c]);
        coldest = min(coldest, scalars[c]);
        lift += w[c] * half_sum(scalars[c], scalars[c + PLANE]);
        for (int n = 0; n < SCALARS; ++n)
            sums[n] += scalars[n * CELLS + c];
    }
    global WIDE *out = record + lane * FLOW_RECORD;
    out[0] = courant;
    out[1] = fastest;
    out[2] = hottest;
    out[3] = coldest;
    out[4] = energy;
    out[5] = lift;
    for (int n = 0; n < SCALARS; ++n)
        out[6 + n] = sums[n];
}
