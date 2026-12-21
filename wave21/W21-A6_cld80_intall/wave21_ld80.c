/*
 * Wave 21 Agent 6: C-Compiled 80-bit Extended-Precision (long double, ~19.2 digits,
 * eps = 1.084e-19) 4D Kruskal Markov-Mukhanov Double-Null PDE Solver.
 *
 * Faithful port of Wave 20 Agent 5's `wave20_ld_solver.py` with:
 *   - alpha_H = 0.03, eta_back = 0.15, M_scale = 0.5, M_cut = 0.05
 *   - Exact slab-factored u-derivatives (exact_du / exact_duu)
 *   - All 10 covariant Bianchi norms (DiffAll, DiffCore, IntAll, IntExt, IntCore) + p95
 *   - Long-double not-a-knot cubic spline for remnant invariants at v_probe = 48.0
 *
 * Compile:
 *   gcc -O3 -Wall -Wextra -o wave21_ld80 wave21_ld80.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>

static const long double ZERO    = 0.0L;
static const long double ONE     = 1.0L;
static const long double TWO     = 2.0L;
static const long double FOUR    = 4.0L;
static const long double SIX     = 6.0L;
static const long double HALF    = 0.5L;
static const long double QUARTER = 0.25L;

static inline long double ld_min(long double a, long double b) {
    if (isnan(a) || isnan(b)) return NAN;
    return a < b ? a : b;
}
static inline long double ld_max(long double a, long double b) {
    if (isnan(a) || isnan(b)) return NAN;
    return a > b ? a : b;
}
static inline long double ld_clip(long double x, long double lo, long double hi) {
    if (isnan(x)) return NAN;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline long double hawking_flux_F_ld(
    long double v, long double M_eff, long double alpha_H,
    long double M_ref, long double M_scale, long double v_on,
    long double dv_on, long double M_cut
) {
    if (alpha_H <= ZERO || M_eff <= ZERO) return ZERO;
    long double w_on = HALF * (ONE + tanhl((v - v_on) / dv_on));
    long double ms = (M_scale > 1e-12L) ? M_scale : 1e-12L;
    long double u = M_eff / ms;
    long double u2 = u * u;
    long double u4 = u2 * u2;
    long double ratio_ref = M_ref / ms;
    long double s_lim = u2 / (ONE + u4);
    long double s_pos = ONE;
    if (M_cut > ZERO) {
        long double z = M_eff / M_cut;
        long double z2 = z * z;
        s_pos = z2 / (ONE + z2);
    }
    return alpha_H * (ratio_ref * ratio_ref) * s_lim * s_pos * w_on;
}

static inline long double backscattering_shape_ld(
    long double u, long double u_c_back, long double w_back,
    long double u_on, long double du_on
) {
    if (u <= ZERO) return ZERO;
    long double d = (u - u_c_back) / w_back;
    long double w_on = HALF * (ONE + tanhl((u - u_on) / du_on));
    return expl(-d * d) * w_on;
}

static long double make_backscatter_amp_ld(
    long double E_back_target, long double u_c_back, long double w_back,
    long double u_on, long double du_on, long double u_max_int
) {
    if (E_back_target <= ZERO) return ZERO;
    int n_pts = 2001;
    long double du = u_max_int / (long double)(n_pts - 1);
    long double integ = ZERO;
    long double prev = backscattering_shape_ld(ZERO, u_c_back, w_back, u_on, du_on);
    for (int k = 1; k < n_pts; k++) {
        long double cur = backscattering_shape_ld(du * (long double)k, u_c_back, w_back, u_on, du_on);
        integ += HALF * du * (prev + cur);
        prev = cur;
    }
    return (integ > ZERO) ? (E_back_target / integ) : ZERO;
}

static inline long double phi_v_at(long double vv, long double amp, long double v_c, long double inv_w2) {
    long double d = vv - v_c;
    long double ph = amp * expl(-(d * d) * inv_w2);
    return ph * (-TWO * d * inv_w2);
}

static void rhs_u0(
    long double vv, long double rr, long double rv, long double ru,
    long double amp, long double v_c, long double inv_w2,
    long double alpha_H, long double M_0_ref, long double M_scale,
    long double v_on, long double dv_on, long double M_cut,
    long double r_floor,
    long double *dr, long double *drv, long double *dru, long double *dfe
) {
    long double r_s = (rr > r_floor) ? rr : r_floor;
    long double m_l = HALF * r_s * (ONE + FOUR * ru * rv);
    long double meff = (m_l > ZERO) ? m_l : ZERO;
    long double pv = phi_v_at(vv, amp, v_c, inv_w2);
    long double fh = hawking_flux_F_ld(vv, meff, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut);
    *dr  = rv;
    *drv = -r_s * (pv * pv) + fh / r_s;
    *dru = -(ru * rv + QUARTER) / r_s;
    *dfe = (-TWO * ru) * fh;
}

static void integrate_u0_ld(
    int N_v, const long double *v_arr, long double r0, long double amp,
    long double v_c, long double w, long double alpha_H, long double M_0_ref,
    long double M_scale, long double v_on, long double dv_on, long double M_cut,
    int ode_sub, long double r_floor,
    long double *r_init, long double *F_H_arr,
    long double *M_0_out, long double *E_rad_out
) {
    long double dv = v_arr[1] - v_arr[0];
    long double inv_w2 = ONE / (w * w);

    for (int j = 0; j < N_v; j++) {
        r_init[j] = NAN;
        F_H_arr[j] = ZERO;
    }

    long double r_cur = r0;
    long double rv_cur = HALF;
    long double ru_cur = -HALF;

    r_init[0] = r_cur;
    F_H_arr[0] = ZERO;

    long double M_0 = ZERO;
    long double E_rad = ZERO;
    long double h = dv / (long double)ode_sub;
    long double h2 = HALF * h;
    long double h6 = h / SIX;

    for (int j = 1; j < N_v; j++) {
        long double v0 = v_arr[j - 1];
        for (int s = 0; s < ode_sub; s++) {
            long double vs = v0 + h * (long double)s;
            long double k1r, k1v, k1u, fe1;
            long double k2r, k2v, k2u, fe2;
            long double k3r, k3v, k3u, fe3;
            long double k4r, k4v, k4u, fe4;

            rhs_u0(vs, r_cur, rv_cur, ru_cur, amp, v_c, inv_w2,
                   alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut, r_floor,
                   &k1r, &k1v, &k1u, &fe1);
            rhs_u0(vs + h2, r_cur + h2 * k1r, rv_cur + h2 * k1v, ru_cur + h2 * k1u, amp, v_c, inv_w2,
                   alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut, r_floor,
                   &k2r, &k2v, &k2u, &fe2);
            rhs_u0(vs + h2, r_cur + h2 * k2r, rv_cur + h2 * k2v, ru_cur + h2 * k2u, amp, v_c, inv_w2,
                   alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut, r_floor,
                   &k3r, &k3v, &k3u, &fe3);
            rhs_u0(vs + h, r_cur + h * k3r, rv_cur + h * k3v, ru_cur + h * k3u, amp, v_c, inv_w2,
                   alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut, r_floor,
                   &k4r, &k4v, &k4u, &fe4);

            r_cur  += h6 * (k1r + TWO * k2r + TWO * k3r + k4r);
            rv_cur += h6 * (k1v + TWO * k2v + TWO * k3v + k4v);
            ru_cur += h6 * (k1u + TWO * k2u + TWO * k3u + k4u);
            E_rad  += h6 * (fe1 + TWO * fe2 + TWO * fe3 + fe4);
            if (r_cur < r_floor) break;
        }
        if (r_cur < r_floor) break;
        long double m_loc = HALF * r_cur * (ONE + FOUR * ru_cur * rv_cur);
        r_init[j] = r_cur;
        long double meff_j = (m_loc > ZERO) ? m_loc : ZERO;
        F_H_arr[j] = hawking_flux_F_ld(v_arr[j], meff_j, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut);
        if (m_loc > M_0) M_0 = m_loc;
    }

    *M_0_out = M_0;
    *E_rad_out = E_rad;
}

typedef struct {
    int ok;
    int converged;
    long double r11, st11, p11, m_loc, K_loc;
} CellResult;

static inline int rhs_cell(
    long double rc, long double stc, long double ruc, long double rvc,
    long double phuc, long double phvc,
    long double rf_l, long double exp_lo, long double exp_hi,
    long double inv_Kc, long double Lambda_max,
    long double *r_uv, long double *s_uv, long double *p_uv,
    long double *m_loc, long double *K_loc
) {
    long double rc_safe = (rc > rf_l) ? rc : rf_l;
    long double two_s = ld_clip(TWO * stc, exp_lo, exp_hi);
    long double om2 = expl(two_s);
    long double rurv = ruc * rvc;
    long double m = HALF * rc_safe * (ONE + FOUR * rurv / om2);
    if (fabsl(m) > 1e100L) return 0;
    long double r2 = rc_safe * rc_safe;
    long double K = 48.0L * (m * m) / (r2 * r2 * r2);
    long double x = K * inv_Kc;
    if (x > 1e10L) x = 1e10L;
    long double x2 = x * x;
    long double sw = x2 / (ONE + x2);
    long double Ge = ONE - sw;
    long double Le = Lambda_max * sw;
    long double inv_r = ONE / rc_safe;
    *r_uv = -(rurv + QUARTER * om2) * inv_r + QUARTER * om2 * rc_safe * Le;
    *s_uv = (rurv + QUARTER * om2) * (inv_r * inv_r) - Ge * phuc * phvc;
    *p_uv = -(ruc * phvc + rvc * phuc) * inv_r;
    *m_loc = m;
    *K_loc = K;
    return 1;
}

static inline CellResult diamond_step(
    long double r00, long double r10, long double r01,
    long double st00, long double st10, long double st01,
    long double p00, long double p10, long double p01,
    long double du_s, long double dv_s,
    int max_iter, long double tol_l,
    long double rf_l, long double rc_l, long double sc_l,
    long double exp_lo, long double exp_hi,
    long double inv_Kc, long double Lambda_max,
    int *max_picard_it, double *max_picard_err, int *unconverged_cells
) {
    CellResult out = {0, 0, ZERO, ZERO, ZERO, ZERO, ZERO};
    long double br = r10 + r01 - r00;
    if (br < rf_l || br > rc_l) return out;
    long double bs = st10 + st01 - st00;
    long double bp = p10 + p01 - p00;
    long double r11 = br, st11 = bs, p11 = bp;
    long double area = du_s * dv_s;
    long double hinv_du = HALF / du_s;
    long double hinv_dv = HALF / dv_s;
    long double r_d = r10 - r00, r_v0 = r01 - r00;
    long double p_d = p10 - p00, p_v0 = p01 - p00;
    long double r_s3 = r00 + r10 + r01, s_s3 = st00 + st10 + st01;

    int converged = 0;
    long double err = ZERO;
    long double m_loc = ZERO, K_loc = ZERO;

    for (int it = 0; it < max_iter; it++) {
        long double r_avg = QUARTER * (r_s3 + r11);
        if (r_avg < rf_l) r_avg = rf_l;
        long double st_avg = QUARTER * (s_s3 + st11);
        long double ru = (r_d + (r11 - r01)) * hinv_du;
        long double rv = (r_v0 + (r11 - r10)) * hinv_dv;
        long double pu = (p_d + (p11 - p01)) * hinv_du;
        long double pv = (p_v0 + (p11 - p10)) * hinv_dv;

        long double r_uv, s_uv, p_uv;
        if (!rhs_cell(r_avg, st_avg, ru, rv, pu, pv, rf_l, exp_lo, exp_hi, inv_Kc, Lambda_max,
                      &r_uv, &s_uv, &p_uv, &m_loc, &K_loc)) {
            return out;
        }
        long double rn = br + area * r_uv;
        long double sn = bs + area * s_uv;
        long double pn = bp + area * p_uv;
        if (!isfinite(rn) || !isfinite(sn) || !isfinite(pn)) return out;
        sn = ld_clip(sn, -sc_l, sc_l);

        long double r11u, s11u, p11u;
        if (it >= 16) {
            r11u = HALF * (r11 + rn);
            s11u = HALF * (st11 + sn);
            p11u = HALF * (p11 + pn);
        } else {
            r11u = rn; s11u = sn; p11u = pn;
        }
        long double er = fabsl(r11u - r11);
        long double es = fabsl(s11u - st11);
        long double ep = fabsl(p11u - p11);
        err = er > es ? er : es;
        if (ep > err) err = ep;
        r11 = r11u; st11 = s11u; p11 = p11u;
        if (err < tol_l) {
            converged = 1;
            if (it + 1 > *max_picard_it) *max_picard_it = it + 1;
            break;
        }
    }
    if (!converged) (*unconverged_cells)++;
    double ef = (double)err;
    if (ef > *max_picard_err) *max_picard_err = ef;
    if (r11 < rf_l || r11 > rc_l) return out;

    out.ok = 1;
    out.converged = converged;
    out.r11 = r11;
    out.st11 = st11;
    out.p11 = p11;
    out.m_loc = m_loc;
    out.K_loc = K_loc;
    return out;
}

static void factored_du_ld(int n, int m, const long double *arr, long double du_t, const long double *c_arr, long double *out_sc) {
    size_t total = (size_t)n * (size_t)m;
    for (size_t idx = 0; idx < total; idx++) out_sc[idx] = NAN;
    long double inv_dut = ONE / du_t;
    for (int i = 1; i < n - 1; i++) {
        long double dc = ld_clip(TWO * (c_arr[i] - c_arr[i + 1]), -600.0L, 600.0L);
        long double hp_s = expl(dc);
        long double hp2 = hp_s * hp_s;
        long double fac = inv_dut / (hp_s * (ONE + hp_s));
        long double coeff_i = hp2 - ONE;
        const long double *am = arr + (size_t)(i - 1) * m;
        const long double *a0 = arr + (size_t)i * m;
        const long double *ap = arr + (size_t)(i + 1) * m;
        long double *o = out_sc + (size_t)i * m;
        for (int j = 0; j < m; j++) {
            o[j] = fac * (ap[j] + coeff_i * a0[j] - hp2 * am[j]);
        }
    }
}

static void factored_duu_ld(int n, int m, const long double *arr, long double du_t, const long double *c_arr, long double *out_sc) {
    size_t total = (size_t)n * (size_t)m;
    for (size_t idx = 0; idx < total; idx++) out_sc[idx] = NAN;
    long double two_inv_dut2 = TWO / (du_t * du_t);
    for (int i = 1; i < n - 1; i++) {
        long double dc = ld_clip(TWO * (c_arr[i] - c_arr[i + 1]), -600.0L, 600.0L);
        long double hp_s = expl(dc);
        long double fac = two_inv_dut2 / (hp_s * (ONE + hp_s));
        long double coeff_i = -(ONE + hp_s);
        const long double *am = arr + (size_t)(i - 1) * m;
        const long double *a0 = arr + (size_t)i * m;
        const long double *ap = arr + (size_t)(i + 1) * m;
        long double *o = out_sc + (size_t)i * m;
        for (int j = 0; j < m; j++) {
            o[j] = fac * (ap[j] + coeff_i * a0[j] + hp_s * am[j]);
        }
    }
}

typedef struct {
    double *data;
    size_t len;
    size_t cap;
} DoubleVec;

static void dvec_init(DoubleVec *v, size_t cap) {
    v->cap = cap > 0 ? cap : 1024;
    v->len = 0;
    v->data = (double *)malloc(v->cap * sizeof(double));
    if (!v->data) { fprintf(stderr, "malloc failed\n"); exit(1); }
}

static inline void dvec_push(DoubleVec *v, double x) {
    if (!isfinite(x)) return;
    if (v->len == v->cap) {
        v->cap *= 2;
        v->data = (double *)realloc(v->data, v->cap * sizeof(double));
        if (!v->data) { fprintf(stderr, "realloc failed\n"); exit(1); }
    }
    v->data[v->len++] = x;
}

static void dvec_free(DoubleVec *v) {
    free(v->data);
    v->data = NULL;
    v->len = v->cap = 0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double dvec_percentile(DoubleVec *v, double q) {
    if (v->len == 0) return NAN;
    qsort(v->data, v->len, sizeof(double), cmp_double);
    double idx = (q / 100.0) * (double)(v->len - 1);
    size_t lo = (size_t)floor(idx);
    size_t hi = (size_t)ceil(idx);
    if (lo == hi) return v->data[lo];
    double frac = idx - (double)lo;
    return v->data[lo] * (1.0 - frac) + v->data[hi] * frac;
}

/* Evaluate uniform-grid not-a-knot cubic spline at x0 (in long double) */
static int eval_not_a_knot_spline_ld(
    int n, long double x_start, long double dx, const long double *y,
    long double x0, long double *y_out, long double *dy_out
) {
    if (n < 4) return 0;
    long double x_end = x_start + dx * (long double)(n - 1);
    if (x0 < x_start || x0 > x_end) return 0;

    /* Solve tridiagonal system for slopes m_i on uniform grid with not-a-knot BCs */
    long double *dl = (long double *)malloc(n * sizeof(long double));
    long double *dd = (long double *)malloc(n * sizeof(long double));
    long double *du = (long double *)malloc(n * sizeof(long double));
    long double *rhs = (long double *)malloc(n * sizeof(long double));

    for (int i = 1; i < n - 1; i++) {
        dl[i] = ONE;
        dd[i] = FOUR;
        du[i] = ONE;
        rhs[i] = 3.0L * (y[i + 1] - y[i - 1]) / dx;
    }
    /* Not-a-knot at left: d3y/dx3 continuous at x_1 => m_0 + 2*m_1 = (5*y_1 - 4*y_0 - y_2)/(2*dx)?
       Wait: exact uniform not-a-knot condition for Hermite slopes m_i:
       S'''(x_1-) = S'''(x_1+) => (m_0 + m_1 - 2*s_0) = (m_1 + m_2 - 2*s_1)
       => m_0 - m_2 = 2*(s_0 - s_1), where s_i = (y_{i+1}-y_i)/dx.
       Combine with interior row i=1: m_0 + 4*m_1 + m_2 = 3*(s_0 + s_1).
       Adding gives: 2*m_0 + 4*m_1 = 5*s_0 + s_1 => m_0 + 2*m_1 = (5*s_0 + s_1)/2. */
    long double s0 = (y[1] - y[0]) / dx;
    long double s1 = (y[2] - y[1]) / dx;
    dl[0] = ZERO;
    dd[0] = ONE;
    du[0] = TWO;
    rhs[0] = 0.5L * (5.0L * s0 + s1);

    /* Right: S'''(x_{n-2}-) = S'''(x_{n-2}+) => m_{n-3} - m_{n-1} = 2*(s_{n-3} - s_{n-2})
       Combine with interior row i=n-2: m_{n-3} + 4*m_{n-2} + m_{n-1} = 3*(s_{n-3} + s_{n-2}).
       Subtracting gives: 4*m_{n-2} + 2*m_{n-1} = s_{n-3} + 5*s_{n-2} => 2*m_{n-2} + m_{n-1} = (s_{n-3} + 5*s_{n-2})/2. */
    long double sn3 = (y[n - 2] - y[n - 3]) / dx;
    long double sn2 = (y[n - 1] - y[n - 2]) / dx;
    dl[n - 1] = TWO;
    dd[n - 1] = ONE;
    du[n - 1] = ZERO;
    rhs[n - 1] = 0.5L * (sn3 + 5.0L * sn2);

    /* Thomas algorithm */
    for (int i = 1; i < n; i++) {
        long double w = dl[i] / dd[i - 1];
        dd[i] -= w * du[i - 1];
        rhs[i] -= w * rhs[i - 1];
    }
    long double *m = rhs;
    m[n - 1] /= dd[n - 1];
    for (int i = n - 2; i >= 0; i--) {
        m[i] = (rhs[i] - du[i] * m[i + 1]) / dd[i];
    }

    int k = (int)((x0 - x_start) / dx);
    if (k < 0) k = 0;
    if (k >= n - 1) k = n - 2;
    long double t = (x0 - (x_start + dx * (long double)k)) / dx;
    long double t2 = t * t;
    long double t3 = t2 * t;

    long double h00 =  2.0L * t3 - 3.0L * t2 + ONE;
    long double h10 =  t3 - 2.0L * t2 + t;
    long double h01 = -2.0L * t3 + 3.0L * t2;
    long double h11 =  t3 - t2;

    *y_out = h00 * y[k] + h10 * dx * m[k] + h01 * y[k + 1] + h11 * dx * m[k + 1];
    if (dy_out) {
        long double dh00 =  6.0L * t2 - 6.0L * t;
        long double dh10 =  3.0L * t2 - 4.0L * t + ONE;
        long double dh01 = -6.0L * t2 + 6.0L * t;
        long double dh11 =  3.0L * t2 - 2.0L * t;
        *dy_out = (dh00 * y[k] + dh10 * dx * m[k] + dh01 * y[k + 1] + dh11 * dx * m[k + 1]) / dx;
    }

    free(dl); free(dd); free(du); free(rhs);
    return 1;
}

static void run_solver(int N_v, long double du_t, int max_rows, long double tol_l, int print_json) {
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    const long double v_max = 50.0L;
    const long double r0    = 8.0L;
    const long double amp   = 0.18L;
    const long double v_c   = 3.0L;
    const long double w     = 1.2L;
    const long double Kc    = 10.0L;
    const long double beta  = 2.0L;
    const long double aH    = 0.03L;
    const long double Ms    = 0.5L;
    const long double Mc    = 0.05L;
    const long double von   = 8.0L;
    const long double dvon  = 2.0L;
    const long double eta   = 0.15L;
    const int ode_sub       = 32;
    const int max_iter      = 40;
    const long double c_rate_limit_phys = 6.25L;
    const long double v_probe = 48.0L;
    const int substeps      = 4;
    const long double rf_l  = 1e-4L;
    const long double rc_l  = 1e4L;
    const long double sc_l  = 40.0L;

    long double dv = v_max / (long double)(N_v - 1);
    long double *v_arr = (long double *)malloc((size_t)N_v * sizeof(long double));
    long double *s0    = (long double *)calloc((size_t)N_v, sizeof(long double));
    long double *p0    = (long double *)malloc((size_t)N_v * sizeof(long double));
    for (int j = 0; j < N_v; j++) {
        v_arr[j] = dv * (long double)j;
        long double z = (v_arr[j] - v_c) / w;
        p0[j] = amp * expl(-(z * z));
    }

    long double *r_ref  = (long double *)malloc((size_t)N_v * sizeof(long double));
    long double *FH_ref = (long double *)malloc((size_t)N_v * sizeof(long double));
    long double M0_ref, Erad_ref;
    integrate_u0_ld(N_v, v_arr, r0, amp, v_c, w, ZERO, 3.0L, Ms, von, dvon, Mc, ode_sub, rf_l,
                    r_ref, FH_ref, &M0_ref, &Erad_ref);

    long double *r_init = (long double *)malloc((size_t)N_v * sizeof(long double));
    long double *F_H_arr = (long double *)malloc((size_t)N_v * sizeof(long double));
    long double M0_u0, E_rad_exact;
    integrate_u0_ld(N_v, v_arr, r0, amp, v_c, w, aH, M0_ref, Ms, von, dvon, Mc, ode_sub, rf_l,
                    r_init, F_H_arr, &M0_u0, &E_rad_exact);
    free(r_ref); free(FH_ref);

    long double E_back_target = (eta > ZERO && E_rad_exact > ZERO) ? (eta * E_rad_exact) : ZERO;
    long double A_back = make_backscatter_amp_ld(E_back_target, 2.5L, 0.8L, 1.2L, 0.25L, 7.0L);

    long double Lambda_max = beta * sqrtl(Kc * 0.375L);
    long double inv_Kc = ONE / Kc;
    long double exp_lo = -TWO * sc_l, exp_hi = TWO * sc_l;

    size_t max_total = (size_t)max_rows * (size_t)N_v;
    long double *r_arr = (long double *)malloc(max_total * sizeof(long double));
    long double *s_arr = (long double *)malloc(max_total * sizeof(long double));
    long double *p_arr = (long double *)malloc(max_total * sizeof(long double));
    long double *u_phys   = (long double *)malloc((size_t)max_rows * sizeof(long double));
    long double *du_exact = (long double *)malloc((size_t)max_rows * sizeof(long double));
    long double *c_arr    = (long double *)malloc((size_t)max_rows * sizeof(long double));
    long double *fb_arr   = (long double *)malloc((size_t)max_rows * sizeof(long double));
    long double *stp      = (long double *)malloc((size_t)N_v * sizeof(long double));
    long double *stc      = (long double *)malloc((size_t)N_v * sizeof(long double));

    if (!r_arr || !s_arr || !p_arr || !u_phys || !du_exact || !c_arr || !fb_arr || !stp || !stc) {
        fprintf(stderr, "Allocation failed for N_v=%d, max_rows=%d\n", N_v, max_rows);
        exit(1);
    }

    memcpy(r_arr, r_init, (size_t)N_v * sizeof(long double));
    memcpy(s_arr, s0,     (size_t)N_v * sizeof(long double));
    memcpy(p_arr, p0,     (size_t)N_v * sizeof(long double));
    free(r_init); free(s0); free(p0);

    u_phys[0] = ZERO; du_exact[0] = ZERO; c_arr[0] = ZERO; fb_arr[0] = ZERO;
    int n_rows = 1;

    long double r_v0_cur = r0, ru_v0_cur = -HALF;
    int crashed = 0;
    long double r_min = 1e100L, K_max = ZERO;
    int substep_triggers = 0, max_picard_it = 0, unconverged_cells = 0;
    double max_picard_err = 0.0;
    long double lim = c_rate_limit_phys * du_t;
    int n_bsub = 32;

    for (int i = 1; i < max_rows; i++) {
        const long double *rp = r_arr + (size_t)(i - 1) * N_v;
        const long double *sp = s_arr + (size_t)(i - 1) * N_v;
        const long double *pp = p_arr + (size_t)(i - 1) * N_v;

        int vp_cnt = 0;
        long double c_target = -1e300L;
        for (int j = 0; j < N_v; j++) {
            if (isfinite(rp[j]) && isfinite(sp[j])) {
                vp_cnt++;
                if (sp[j] > c_target) c_target = sp[j];
            }
        }
        if (vp_cnt < 2) break;

        long double c_prev = c_arr[i - 1];
        long double dc = ld_clip(c_target - c_prev, -lim, lim);
        long double c_i = c_prev + dc;
        if (c_i < ZERO) c_i = ZERO;

        long double du_i = du_t * expl(-TWO * ld_min(c_i, 300.0L));
        long double u_prev = u_phys[i - 1];
        long double u_next = u_prev + du_i;

        long double hu = du_i / (long double)n_bsub;
        long double hu2 = HALF * hu, hu6 = hu / SIX;
        long double rb = r_v0_cur, rub = ru_v0_cur;
        for (int sb = 0; sb < n_bsub; sb++) {
            long double us = u_prev + hu * (long double)sb;
            long double k1r = rub;
            long double k1u = -((A_back > ZERO) ? A_back * backscattering_shape_ld(us, 2.5L, 0.8L, 1.2L, 0.25L) : ZERO) / ld_max(rb, rf_l);

            long double rb2 = rb + hu2 * k1r, rub2 = rub + hu2 * k1u;
            long double k2r = rub2;
            long double k2u = -((A_back > ZERO) ? A_back * backscattering_shape_ld(us + hu2, 2.5L, 0.8L, 1.2L, 0.25L) : ZERO) / ld_max(rb2, rf_l);

            long double rb3 = rb + hu2 * k2r, rub3 = rub + hu2 * k2u;
            long double k3r = rub3;
            long double k3u = -((A_back > ZERO) ? A_back * backscattering_shape_ld(us + hu2, 2.5L, 0.8L, 1.2L, 0.25L) : ZERO) / ld_max(rb3, rf_l);

            long double rb4 = rb + hu * k3r, rub4 = rub + hu * k3u;
            long double k4r = rub4;
            long double k4u = -((A_back > ZERO) ? A_back * backscattering_shape_ld(us + hu, 2.5L, 0.8L, 1.2L, 0.25L) : ZERO) / ld_max(rb4, rf_l);

            rb  += hu6 * (k1r + TWO * k2r + TWO * k3r + k4r);
            rub += hu6 * (k1u + TWO * k2u + TWO * k3u + k4u);
        }
        if (rb < rf_l) break;
        r_v0_cur = rb; ru_v0_cur = rub;
        long double fb_next = (A_back > ZERO) ? A_back * backscattering_shape_ld(u_next, 2.5L, 0.8L, 1.2L, 0.25L) : ZERO;

        long double *rc = r_arr + (size_t)i * N_v;
        long double *sc = s_arr + (size_t)i * N_v;
        long double *pc = p_arr + (size_t)i * N_v;
        for (int j = 0; j < N_v; j++) {
            stp[j] = sp[j] - c_i;
            rc[j] = NAN;
            stc[j] = NAN;
            pc[j] = NAN;
        }
        rc[0] = r_v0_cur;
        stc[0] = -c_i;
        pc[0] = ZERO;

        int row_hit_ceil = 0;
        for (int j = 1; j < N_v; j++) {
            long double r00 = rp[j - 1], r10 = rc[j - 1], r01 = rp[j];
            if (isnan(r00) || isnan(r10) || isnan(r01)) break;

            CellResult res = diamond_step(
                r00, r10, r01, stp[j - 1], stc[j - 1], stp[j], pp[j - 1], pc[j - 1], pp[j],
                du_t, dv, max_iter, tol_l, rf_l, rc_l, sc_l, exp_lo, exp_hi, inv_Kc, Lambda_max,
                &max_picard_it, &max_picard_err, &unconverged_cells
            );
            long double r11 = ZERO, st11 = ZERO, p11 = ZERO, K_loc = ZERO;
            if ((!res.ok || !res.converged) && substeps > 1) {
                substep_triggers++;
                int ns = substeps;
                long double du_s = du_t / (long double)ns, dv_s = dv / (long double)ns;
                long double sr[5][5], ss[5][5], sp_s[5][5];
                for (int a = 0; a <= ns; a++) {
                    long double fa = (long double)a / (long double)ns, omf = ONE - fa;
                    sr[a][0] = omf * r00 + fa * r10;
                    ss[a][0] = omf * stp[j - 1] + fa * stc[j - 1];
                    sp_s[a][0] = omf * pp[j - 1] + fa * pc[j - 1];
                    sr[0][a] = omf * r00 + fa * r01;
                    ss[0][a] = omf * stp[j - 1] + fa * stp[j];
                    sp_s[0][a] = omf * pp[j - 1] + fa * pp[j];
                }
                int ok = 1;
                for (int a = 1; a <= ns && ok; a++) {
                    for (int b = 1; b <= ns; b++) {
                        CellResult sres = diamond_step(
                            sr[a - 1][b - 1], sr[a][b - 1], sr[a - 1][b],
                            ss[a - 1][b - 1], ss[a][b - 1], ss[a - 1][b],
                            sp_s[a - 1][b - 1], sp_s[a][b - 1], sp_s[a - 1][b],
                            du_s, dv_s, max_iter, tol_l, rf_l, rc_l, sc_l, exp_lo, exp_hi, inv_Kc, Lambda_max,
                            &max_picard_it, &max_picard_err, &unconverged_cells
                        );
                        if (!sres.ok) { ok = 0; break; }
                        sr[a][b] = sres.r11; ss[a][b] = sres.st11; sp_s[a][b] = sres.p11;
                        K_loc = sres.K_loc;
                    }
                }
                if (!ok) {
                    if (r10 > HALF * rc_l || r01 > HALF * rc_l) { row_hit_ceil = 1; break; }
                    crashed = 1; break;
                }
                r11 = sr[ns][ns]; st11 = ss[ns][ns]; p11 = sp_s[ns][ns];
            } else if (!res.ok) {
                if (r10 > HALF * rc_l || r01 > HALF * rc_l) { row_hit_ceil = 1; break; }
                crashed = 1; break;
            } else {
                r11 = res.r11; st11 = res.st11; p11 = res.p11; K_loc = res.K_loc;
            }
            rc[j] = r11; stc[j] = st11; pc[j] = p11;
            if (r11 < r_min) r_min = r11;
            if (K_loc > K_max) K_max = K_loc;
        }
        if (crashed) break;

        int fin_cnt = 0;
        for (int j = 0; j < N_v; j++) {
            sc[j] = stc[j] + c_i;
            if (isfinite(rc[j])) fin_cnt++;
        }
        u_phys[i] = u_next; du_exact[i] = du_i; c_arr[i] = c_i; fb_arr[i] = fb_next;
        n_rows++;
        if (row_hit_ceil && fin_cnt < 10) break;
    }

    free(stp); free(stc);

    /* Remnant invariants at v_probe = 48.0 via long-double not-a-knot cubic spline */
    long double *r_slice  = (long double *)malloc((size_t)n_rows * sizeof(long double));
    long double *s_slice  = (long double *)malloc((size_t)n_rows * sizeof(long double));
    long double *rv_slice = (long double *)malloc((size_t)n_rows * sizeof(long double));
    for (int i = 0; i < n_rows; i++) {
        r_slice[i] = NAN; s_slice[i] = NAN; rv_slice[i] = NAN;
        const long double *ri = r_arr + (size_t)i * N_v;
        const long double *si = s_arr + (size_t)i * N_v;
        int n_ok = 0;
        while (n_ok < N_v && isfinite(ri[n_ok])) n_ok++;
        if (n_ok < 4) continue;
        long double rv_o = NAN, sv_o = NAN, rvv_o = NAN;
        if (eval_not_a_knot_spline_ld(n_ok, v_arr[0], dv, ri, v_probe, &rv_o, &rvv_o) &&
            eval_not_a_knot_spline_ld(n_ok, v_arr[0], dv, si, v_probe, &sv_o, NULL)) {
            r_slice[i] = rv_o;
            s_slice[i] = sv_o;
            rv_slice[i] = rvv_o;
        }
    }

    long double r_core_end = NAN, m_core_end = NAN, K_core_end = NAN;
    for (int i = 1; i < n_rows - 1; i++) {
        if (!isfinite(r_slice[i - 1]) || !isfinite(r_slice[i]) || !isfinite(r_slice[i + 1])) continue;
        long double hm = du_exact[i], hp = du_exact[i + 1];
        if (hm <= 1e-300L || hp <= 1e-300L) continue;
        long double r_u_sl = (hm * hm * r_slice[i + 1] + (hp * hp - hm * hm) * r_slice[i] - hp * hp * r_slice[i - 1]) / (hm * hp * (hm + hp));
        long double om2 = expl(ld_clip(TWO * s_slice[i], -80.0L, 80.0L));
        long double rc_s = ld_max(r_slice[i], rf_l);
        long double m_loc = HALF * rc_s * (ONE + FOUR * r_u_sl * rv_slice[i] / om2);
        long double r2 = rc_s * rc_s;
        long double K_loc = 48.0L * (m_loc * m_loc) / (r2 * r2 * r2);
        if (rc_s < TWO) {
            r_core_end = rc_s;
            m_core_end = m_loc;
            K_core_end = K_loc;
        }
    }
    free(r_slice); free(s_slice); free(rv_slice);

    /* Covariant Bianchi diagnostics in 80-bit long double */
    size_t total = (size_t)n_rows * (size_t)N_v;
    long double *r_v  = (long double *)malloc(total * sizeof(long double));
    long double *r_vv = (long double *)malloc(total * sizeof(long double));
    long double *s_v  = (long double *)malloc(total * sizeof(long double));
    long double *p_v  = (long double *)malloc(total * sizeof(long double));
    for (size_t idx = 0; idx < total; idx++) {
        r_v[idx] = NAN; r_vv[idx] = NAN; s_v[idx] = NAN; p_v[idx] = NAN;
    }
    long double inv_2dv = ONE / (TWO * dv);
    long double inv_dv2 = ONE / (dv * dv);
    for (int i = 0; i < n_rows; i++) {
        size_t row = (size_t)i * N_v;
        for (int j = 1; j < N_v - 1; j++) {
            r_v[row + j]  = (r_arr[row + j + 1] - r_arr[row + j - 1]) * inv_2dv;
            r_vv[row + j] = (r_arr[row + j + 1] - TWO * r_arr[row + j] + r_arr[row + j - 1]) * inv_dv2;
            s_v[row + j]  = (s_arr[row + j + 1] - s_arr[row + j - 1]) * inv_2dv;
            p_v[row + j]  = (p_arr[row + j + 1] - p_arr[row + j - 1]) * inv_2dv;
        }
    }

    long double *r_u_sc  = (long double *)malloc(total * sizeof(long double));
    long double *r_uu_sc = (long double *)malloc(total * sizeof(long double));
    long double *s_u_sc  = (long double *)malloc(total * sizeof(long double));
    long double *p_u_sc  = (long double *)malloc(total * sizeof(long double));
    factored_du_ld(n_rows, N_v, r_arr, du_t, c_arr, r_u_sc);
    factored_duu_ld(n_rows, N_v, r_arr, du_t, c_arr, r_uu_sc);
    factored_du_ld(n_rows, N_v, s_arr, du_t, c_arr, s_u_sc);
    factored_du_ld(n_rows, N_v, p_arr, du_t, c_arr, p_u_sc);

    long double *su2 = (long double *)malloc((size_t)n_rows * sizeof(long double));
    for (int i = 0; i < n_rows; i++) {
        su2[i] = expl(-FOUR * ld_min(c_arr[i], 150.0L));
    }

    long double *om2_sc = (long double *)malloc(total * sizeof(long double));
    long double *r_safe = (long double *)malloc(total * sizeof(long double));
    long double *K_g    = (long double *)malloc(total * sizeof(long double));
    long double *Ge_g   = (long double *)malloc(total * sizeof(long double));
    long double *Le_g   = (long double *)malloc(total * sizeof(long double));
    long double *rCv    = (long double *)malloc(total * sizeof(long double));
    long double *rCu_sc = (long double *)malloc(total * sizeof(long double));

    for (int i = 0; i < n_rows; i++) {
        size_t row = (size_t)i * N_v;
        long double ci = c_arr[i];
        long double fbi_su2 = fb_arr[i] * su2[i];
        for (int j = 0; j < N_v; j++) {
            size_t idx = row + j;
            long double rs = ld_max(r_arr[idx], rf_l);
            long double om2 = expl(ld_clip(TWO * (s_arr[idx] - ci), exp_lo, exp_hi));
            long double m_g = HALF * rs * (ONE + FOUR * r_u_sc[idx] * r_v[idx] / om2);
            long double r2 = rs * rs;
            long double K = 48.0L * (m_g * m_g) / (r2 * r2 * r2);
            long double x_g = ld_min(ld_max(ZERO, K) * inv_Kc, 1e10L);
            long double x2_g = x_g * x_g;
            long double sw_g = x2_g / (ONE + x2_g);
            long double Ge = ONE - sw_g;
            long double Le = Lambda_max * sw_g;

            long double Cv_bare = r_vv[idx] - TWO * s_v[idx] * r_v[idx] + rs * Ge * p_v[idx] * p_v[idx] - F_H_arr[j] / rs;
            long double Cu_sc   = r_uu_sc[idx] - TWO * s_u_sc[idx] * r_u_sc[idx] + rs * Ge * p_u_sc[idx] * p_u_sc[idx] + fbi_su2 / rs;

            om2_sc[idx] = om2;
            r_safe[idx] = rs;
            K_g[idx]    = K;
            Ge_g[idx]   = Ge;
            Le_g[idx]   = Le;
            rCv[idx]    = rs * Cv_bare;
            rCu_sc[idx] = rs * Cu_sc;
        }
    }

    free(r_arr); free(s_arr); free(p_arr);

    long double *dGe_v = (long double *)malloc(total * sizeof(long double));
    long double *dLe_v = (long double *)malloc(total * sizeof(long double));
    long double *d_v_rCu_sc = (long double *)malloc(total * sizeof(long double));
    for (size_t idx = 0; idx < total; idx++) {
        dGe_v[idx] = NAN; dLe_v[idx] = NAN; d_v_rCu_sc[idx] = NAN;
    }
    for (int i = 0; i < n_rows; i++) {
        size_t row = (size_t)i * N_v;
        for (int j = 1; j < N_v - 1; j++) {
            dGe_v[row + j]      = (Ge_g[row + j + 1]   - Ge_g[row + j - 1])   * inv_2dv;
            dLe_v[row + j]      = (Le_g[row + j + 1]   - Le_g[row + j - 1])   * inv_2dv;
            d_v_rCu_sc[row + j] = (rCu_sc[row + j + 1] - rCu_sc[row + j - 1]) * inv_2dv;
        }
    }

    long double *dGe_u_sc   = (long double *)malloc(total * sizeof(long double));
    long double *dLe_u_sc   = (long double *)malloc(total * sizeof(long double));
    long double *d_u_rCv_sc = (long double *)malloc(total * sizeof(long double));
    factored_du_ld(n_rows, N_v, Ge_g, du_t, c_arr, dGe_u_sc);
    factored_du_ld(n_rows, N_v, Le_g, du_t, c_arr, dLe_u_sc);
    factored_du_ld(n_rows, N_v, rCv,  du_t, c_arr, d_u_rCv_sc);
    free(Le_g);

    long double *fvG = (long double *)malloc(total * sizeof(long double));
    long double *fvL = (long double *)malloc(total * sizeof(long double));
    long double *fuG = (long double *)malloc(total * sizeof(long double));
    long double *fuL = (long double *)malloc(total * sizeof(long double));
    for (size_t idx = 0; idx < total; idx++) {
        long double r2 = r_safe[idx] * r_safe[idx];
        fvG[idx] = r2 * (p_v[idx] * p_v[idx]) * dGe_u_sc[idx];
        fvL[idx] = QUARTER * om2_sc[idx] * r2 * dLe_v[idx];
        fuG[idx] = r2 * (p_u_sc[idx] * p_u_sc[idx]) * dGe_v[idx];
        fuL[idx] = QUARTER * om2_sc[idx] * r2 * dLe_u_sc[idx];
    }
    free(om2_sc); free(dGe_v); free(dLe_v); free(dGe_u_sc); free(dLe_u_sc);

    long double *Sv_int = (long double *)malloc(total * sizeof(long double));
    long double *Su_int = (long double *)malloc(total * sizeof(long double));
    for (size_t idx = 0; idx < total; idx++) { Sv_int[idx] = NAN; Su_int[idx] = NAN; }

    for (int j = 0; j < N_v; j++) {
        Sv_int[(size_t)1 * N_v + j] = isfinite(rCv[(size_t)1 * N_v + j]) ? rCv[(size_t)1 * N_v + j] : NAN;
    }
    for (int i = 2; i < n_rows - 1; i++) {
        long double ratio_prev = expl(TWO * (c_arr[i - 1] - c_arr[i]));
        size_t row = (size_t)i * N_v;
        size_t prow = (size_t)(i - 1) * N_v;
        for (int j = 0; j < N_v; j++) {
            long double sprev = Sv_int[prow + j];
            long double fprev = fvG[prow + j] + fvL[prow + j];
            long double fcur  = fvG[row + j]  + fvL[row + j];
            if (isfinite(sprev) && isfinite(fprev) && isfinite(fcur)) {
                Sv_int[row + j] = sprev + HALF * du_t * (ratio_prev * fprev + fcur);
            } else if (!isfinite(sprev) && isfinite(rCv[row + j])) {
                Sv_int[row + j] = rCv[row + j];
            }
        }
    }

    for (int i = 0; i < n_rows; i++) {
        size_t row = (size_t)i * N_v;
        Su_int[row + 1] = isfinite(rCu_sc[row + 1]) ? rCu_sc[row + 1] : NAN;
        for (int j = 2; j < N_v - 1; j++) {
            long double sprev = Su_int[row + j - 1];
            long double fprev = fuG[row + j - 1] + fuL[row + j - 1];
            long double fcur  = fuG[row + j]     + fuL[row + j];
            if (isfinite(sprev) && isfinite(fprev) && isfinite(fcur)) {
                Su_int[row + j] = sprev + HALF * dv * (fprev + fcur);
            } else if (!isfinite(sprev) && isfinite(rCu_sc[row + j])) {
                Su_int[row + j] = rCu_sc[row + j];
            }
        }
    }

    size_t est = (size_t)n_rows * (size_t)N_v;
    DoubleVec bu_diff_all, bv_diff_all, bu_diff_core, bv_diff_core;
    DoubleVec bu_int_all, bv_int_all, bu_int_ext, bv_int_ext, bu_int_core, bv_int_core;
    dvec_init(&bu_diff_all, est);  dvec_init(&bv_diff_all, est);
    dvec_init(&bu_diff_core, est / 4); dvec_init(&bv_diff_core, est / 4);
    dvec_init(&bu_int_all, est);   dvec_init(&bv_int_all, est);
    dvec_init(&bu_int_ext, est / 2); dvec_init(&bv_int_ext, est / 2);
    dvec_init(&bu_int_core, est / 4); dvec_init(&bv_int_core, est / 4);

    const long double fl_reg = 1e-6L;
    for (int i = 2; i < n_rows - 2; i++) {
        size_t row = (size_t)i * N_v;
        long double fbi_su2 = fb_arr[i] * su2[i];
        for (int j = 2; j < N_v - 2; j++) {
            size_t idx = row + j;
            long double rc_i = r_safe[idx];
            long double K_i  = K_g[idx];

            long double lv = d_u_rCv_sc[idx], gv = fvG[idx], lv2 = fvL[idx];
            long double lu = d_v_rCu_sc[idx], gu = fuG[idx], lu2 = fuL[idx];
            if (isfinite(lv) && isfinite(gv) && isfinite(lv2) && isfinite(lu) && isfinite(gu) && isfinite(lu2)) {
                long double dv_d = fabsl(lv) + fabsl(gv) + fabsl(lv2) + fl_reg;
                long double du_d = fabsl(lu) + fabsl(gu) + fabsl(lu2) + fl_reg;
                double bv_c = (double)(fabsl(lv - (gv + lv2)) / dv_d);
                double bu_c = (double)(fabsl(lu - (gu + lu2)) / du_d);
                dvec_push(&bv_diff_all, bv_c);
                dvec_push(&bu_diff_all, bu_c);
                if (rc_i < TWO) {
                    dvec_push(&bv_diff_core, bv_c);
                    dvec_push(&bu_diff_core, bu_c);
                }
            }

            long double sv_i = fabsl(r_vv[idx]) + fabsl(TWO * s_v[idx] * r_v[idx])
                             + fabsl(rc_i * Ge_g[idx] * p_v[idx] * p_v[idx])
                             + fabsl(F_H_arr[j] / rc_i) + fabsl(Sv_int[idx] / rc_i) + fl_reg;
            long double Cv_c = (rCv[idx] - Sv_int[idx]) / rc_i;
            if (isfinite(Cv_c) && isfinite(sv_i)) {
                double nv = (double)(fabsl(Cv_c) / sv_i);
                dvec_push(&bv_int_all, nv);
                if (rc_i > 3.0L && K_i < 1e-2L) dvec_push(&bv_int_ext, nv);
                if (rc_i < TWO) dvec_push(&bv_int_core, nv);
            }

            long double su_i = fabsl(r_uu_sc[idx]) + fabsl(TWO * s_u_sc[idx] * r_u_sc[idx])
                             + fabsl(rc_i * Ge_g[idx] * p_u_sc[idx] * p_u_sc[idx])
                             + fabsl(fbi_su2 / rc_i) + fabsl(Su_int[idx] / rc_i) + fl_reg;
            long double Cu_c = (rCu_sc[idx] - Su_int[idx]) / rc_i;
            if (isfinite(Cu_c) && isfinite(su_i)) {
                double nu = (double)(fabsl(Cu_c) / su_i);
                dvec_push(&bu_int_all, nu);
                if (rc_i > 3.0L && K_i < 1e-2L) dvec_push(&bu_int_ext, nu);
                if (rc_i < TWO) dvec_push(&bu_int_core, nu);
            }
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double elapsed = (double)(ts1.tv_sec - ts0.tv_sec) + 1e-9 * (double)(ts1.tv_nsec - ts0.tv_nsec);

    double m_bu_da = dvec_percentile(&bu_diff_all, 50.0);
    double m_bv_da = dvec_percentile(&bv_diff_all, 50.0);
    double m_bu_dc = dvec_percentile(&bu_diff_core, 50.0);
    double m_bv_dc = dvec_percentile(&bv_diff_core, 50.0);
    double p95_bu_dc = dvec_percentile(&bu_diff_core, 95.0);
    double p95_bv_dc = dvec_percentile(&bv_diff_core, 95.0);
    double m_bu_ia = dvec_percentile(&bu_int_all, 50.0);
    double m_bv_ia = dvec_percentile(&bv_int_all, 50.0);
    double m_bu_ie = dvec_percentile(&bu_int_ext, 50.0);
    double m_bv_ie = dvec_percentile(&bv_int_ext, 50.0);
    double m_bu_ic = dvec_percentile(&bu_int_core, 50.0);
    double m_bv_ic = dvec_percentile(&bv_int_core, 50.0);
    double p95_bu_ic = dvec_percentile(&bu_int_core, 95.0);
    double p95_bv_ic = dvec_percentile(&bv_int_core, 95.0);

    if (print_json) {
        printf("{\n");
        printf("  \"N_v\": %d,\n", N_v);
        printf("  \"du_tilde_0\": %.17g,\n", (double)du_t);
        printf("  \"rows_taken\": %d,\n", n_rows);
        printf("  \"tol\": %.17g,\n", (double)tol_l);
        printf("  \"precision\": \"c_longdouble80\",\n");
        printf("  \"sizeof_long_double\": %zu,\n", sizeof(long double));
        printf("  \"ldbl_mant_dig\": %d,\n", LDBL_MANT_DIG);
        printf("  \"max_picard_it\": %d,\n", max_picard_it);
        printf("  \"unconverged_cells\": %d,\n", unconverged_cells);
        printf("  \"max_picard_err\": %.17e,\n", max_picard_err);
        printf("  \"substep_triggers\": %d,\n", substep_triggers);
        printf("  \"r_min\": %.19Lg,\n", r_min);
        printf("  \"r_min_str\": \"%.19Lg\",\n", r_min);
        printf("  \"r_core_end\": %.19Lg,\n", r_core_end);
        printf("  \"m_core_end\": %.19Lg,\n", m_core_end);
        printf("  \"K_core_end\": %.19Lg,\n", K_core_end);
        printf("  \"K_max\": %.19Lg,\n", K_max);
        printf("  \"E_rad_exact\": %.19Lg,\n", E_rad_exact);
        printf("  \"A_back\": %.19Lg,\n", A_back);
        printf("  \"B_u_diff_cov_all\": %.17e,\n", m_bu_da);
        printf("  \"B_v_diff_cov_all\": %.17e,\n", m_bv_da);
        printf("  \"B_u_diff_cov_core\": %.17e,\n", m_bu_dc);
        printf("  \"B_v_diff_cov_core\": %.17e,\n", m_bv_dc);
        printf("  \"B_u_diff_cov_core_p95\": %.17e,\n", p95_bu_dc);
        printf("  \"B_v_diff_cov_core_p95\": %.17e,\n", p95_bv_dc);
        printf("  \"B_u_int_cov_all\": %.17e,\n", m_bu_ia);
        printf("  \"B_v_int_cov_all\": %.17e,\n", m_bv_ia);
        printf("  \"B_u_int_cov_ext\": %.17e,\n", m_bu_ie);
        printf("  \"B_v_int_cov_ext\": %.17e,\n", m_bv_ie);
        printf("  \"B_u_int_cov_core\": %.17e,\n", m_bu_ic);
        printf("  \"B_v_int_cov_core\": %.17e,\n", m_bv_ic);
        printf("  \"B_u_int_cov_core_p95\": %.17e,\n", p95_bu_ic);
        printf("  \"B_v_int_cov_core_p95\": %.17e,\n", p95_bv_ic);
        printf("  \"crashed\": %s,\n", crashed ? "true" : "false");
        printf("  \"elapsed_s\": %.6f\n", elapsed);
        printf("}\n");
    }

    dvec_free(&bu_diff_all); dvec_free(&bv_diff_all);
    dvec_free(&bu_diff_core); dvec_free(&bv_diff_core);
    dvec_free(&bu_int_all); dvec_free(&bv_int_all);
    dvec_free(&bu_int_ext); dvec_free(&bv_int_ext);
    dvec_free(&bu_int_core); dvec_free(&bv_int_core);
    free(v_arr); free(F_H_arr); free(u_phys); free(du_exact); free(c_arr); free(fb_arr); free(su2);
    free(r_v); free(r_vv); free(s_v); free(p_v);
    free(r_u_sc); free(r_uu_sc); free(s_u_sc); free(p_u_sc);
    free(r_safe); free(K_g); free(Ge_g); free(rCv); free(rCu_sc);
    free(d_v_rCu_sc); free(d_u_rCv_sc);
    free(fvG); free(fvL); free(fuG); free(fuL);
    free(Sv_int); free(Su_int);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <N_v> <du_tilde_0> <max_rows> [tol]\n", argv[0]);
        return 1;
    }
    int N_v = atoi(argv[1]);
    long double du_t = strtold(argv[2], NULL);
    int max_rows = atoi(argv[3]);
    long double tol_l = (argc >= 5) ? strtold(argv[4], NULL) : 1e-17L;
    run_solver(N_v, du_t, max_rows, tol_l, 1);
    return 0;
}
