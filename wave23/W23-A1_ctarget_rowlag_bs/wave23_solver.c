/*
 * Wave 22 Agent 4: High-Order / Quad-Precision (__float128 & long double 80-bit)
 * Covariant Bianchi Solver for 10-Digit Continuum Remnant Invariants.
 *
 * Extends Wave 21 Agent 6's `wave21_ld80.c` with:
 *   1. Selectable precision via -DUSE_FLOAT128 (128-bit __float128, eps=1.93e-34,
 *      ~34 decimal digits via -lquadmath) or default 80-bit long double
 *      (eps=1.08e-19, ~19.2 decimal digits).
 *   2. Continuous 2D bicubic (not-a-knot cubic spline) sub-grid root-finding
 *      for r_min on a local patch around (i_min, j_min), eliminating O(h^2)
 *      grid-snapping jitter.
 *   3. Fixed-u_tilde cubic-spline extraction for r_core_end, m_core_end,
 *      K_core_end at u_tilde_probe in {79.0, 79.5} (in addition to legacy
 *      last-row extraction for exact parity with Wave 21).
 *   4. All 10 covariant Bianchi norms (DiffAll, DiffCore, IntAll, IntExt,
 *      IntCore) + 4 core p95 norms.
 *
 * Compile:
 *   gcc -O3 -Wall -Wextra -o wave22_ld80 wave22_solver.c -lm
 *   gcc -O3 -Wall -Wextra -DUSE_FLOAT128 -o wave22_f128 wave22_solver.c -lquadmath -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>

#ifdef USE_FLOAT128
#include <quadmath.h>
typedef __float128 real;
#define R_C(x)        x##Q
#define R_EXP(x)      expq(x)
#define R_SQRT(x)     sqrtq(x)
#define R_TANH(x)     tanhq(x)
#define R_FABS(x)     fabsq(x)
#define R_ISFINITE(x) finiteq(x)
#define R_ISNAN(x)    isnanq(x)
#define R_STRTO(s)    strtoflt128((s), NULL)
#define R_NAN         (0.0Q / 0.0Q)
#define PREC_NAME     "c_float128"
#define PREC_MANT_DIG FLT128_MANT_DIG
static void fmt_real(char *buf, size_t n, real x) {
    quadmath_snprintf(buf, n, "%.34Qg", x);
}
#else
typedef long double real;
#define R_C(x)        x##L
#define R_EXP(x)      expl(x)
#define R_SQRT(x)     sqrtl(x)
#define R_TANH(x)     tanhl(x)
#define R_FABS(x)     fabsl(x)
#define R_ISFINITE(x) isfinite(x)
#define R_ISNAN(x)    isnan(x)
#define R_STRTO(s)    strtold((s), NULL)
#define R_NAN         ((long double)NAN)
#define PREC_NAME     "c_longdouble80"
#define PREC_MANT_DIG LDBL_MANT_DIG
static void fmt_real(char *buf, size_t n, real x) {
    snprintf(buf, n, "%.19Lg", x);
}
#endif

static inline real r_min_fn(real a, real b) {
    if (R_ISNAN(a) || R_ISNAN(b)) return R_NAN;
    return a < b ? a : b;
}
static inline real r_max_fn(real a, real b) {
    if (R_ISNAN(a) || R_ISNAN(b)) return R_NAN;
    return a > b ? a : b;
}
static inline real r_clip(real x, real lo, real hi) {
    if (R_ISNAN(x)) return R_NAN;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline real hawking_flux_F(
    real v, real M_eff, real alpha_H,
    real M_ref, real M_scale, real v_on,
    real dv_on, real M_cut
) {
    if (alpha_H <= R_C(0.0) || M_eff <= R_C(0.0)) return R_C(0.0);
    real w_on = R_C(0.5) * (R_C(1.0) + R_TANH((v - v_on) / dv_on));
    real ms = (M_scale > R_C(1e-12)) ? M_scale : R_C(1e-12);
    real u = M_eff / ms;
    real u2 = u * u;
    real u4 = u2 * u2;
    real ratio_ref = M_ref / ms;
    real s_lim = u2 / (R_C(1.0) + u4);
    real s_pos = R_C(1.0);
    if (M_cut > R_C(0.0)) {
        real z = M_eff / M_cut;
        real z2 = z * z;
        s_pos = z2 / (R_C(1.0) + z2);
    }
    return alpha_H * (ratio_ref * ratio_ref) * s_lim * s_pos * w_on;
}

static inline real backscattering_shape(
    real u, real u_c_back, real w_back, real u_on, real du_on
) {
    if (u <= R_C(0.0)) return R_C(0.0);
    real d = (u - u_c_back) / w_back;
    real w_on = R_C(0.5) * (R_C(1.0) + R_TANH((u - u_on) / du_on));
    return R_EXP(-d * d) * w_on;
}

static real make_backscatter_amp(
    real E_back_target, real u_c_back, real w_back,
    real u_on, real du_on, real u_max_int
) {
    if (E_back_target <= R_C(0.0)) return R_C(0.0);
    int n_pts = 2001;
    real du = u_max_int / (real)(n_pts - 1);
    real integ = R_C(0.0);
    real prev = backscattering_shape(R_C(0.0), u_c_back, w_back, u_on, du_on);
    for (int k = 1; k < n_pts; k++) {
        real cur = backscattering_shape(du * (real)k, u_c_back, w_back, u_on, du_on);
        integ += R_C(0.5) * du * (prev + cur);
        prev = cur;
    }
    return (integ > R_C(0.0)) ? (E_back_target / integ) : R_C(0.0);
}

static inline real phi_v_at(real vv, real amp, real v_c, real inv_w2) {
    real d = vv - v_c;
    real ph = amp * R_EXP(-(d * d) * inv_w2);
    return ph * (-R_C(2.0) * d * inv_w2);
}

static void rhs_u0(
    real vv, real rr, real rv, real ru,
    real amp, real v_c, real inv_w2,
    real alpha_H, real M_0_ref, real M_scale,
    real v_on, real dv_on, real M_cut,
    real r_floor,
    real *dr, real *drv, real *dru, real *dfe
) {
    real r_s = (rr > r_floor) ? rr : r_floor;
    real m_l = R_C(0.5) * r_s * (R_C(1.0) + R_C(4.0) * ru * rv);
    real meff = (m_l > R_C(0.0)) ? m_l : R_C(0.0);
    real pv = phi_v_at(vv, amp, v_c, inv_w2);
    real fh = hawking_flux_F(vv, meff, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut);
    *dr  = rv;
    *drv = -r_s * (pv * pv) + fh / r_s;
    *dru = -(ru * rv + R_C(0.25)) / r_s;
    *dfe = (-R_C(2.0) * ru) * fh;
}

static void integrate_u0(
    int N_v, const real *v_arr, real r0, real amp,
    real v_c, real w, real alpha_H, real M_0_ref,
    real M_scale, real v_on, real dv_on, real M_cut,
    int ode_sub, real r_floor,
    real *r_init, real *F_H_arr,
    real *M_0_out, real *E_rad_out
) {
    real dv = v_arr[1] - v_arr[0];
    real inv_w2 = R_C(1.0) / (w * w);

    for (int j = 0; j < N_v; j++) {
        r_init[j] = R_NAN;
        F_H_arr[j] = R_C(0.0);
    }

    real r_cur = r0;
    real rv_cur = R_C(0.5);
    real ru_cur = -R_C(0.5);

    r_init[0] = r_cur;
    F_H_arr[0] = R_C(0.0);

    real M_0 = R_C(0.0);
    real E_rad = R_C(0.0);
    real h = dv / (real)ode_sub;
    real h2 = R_C(0.5) * h;
    real h6 = h / R_C(6.0);

    for (int j = 1; j < N_v; j++) {
        real v0 = v_arr[j - 1];
        for (int s = 0; s < ode_sub; s++) {
            real vs = v0 + h * (real)s;
            real k1r, k1v, k1u, fe1;
            real k2r, k2v, k2u, fe2;
            real k3r, k3v, k3u, fe3;
            real k4r, k4v, k4u, fe4;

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

            r_cur  += h6 * (k1r + R_C(2.0) * k2r + R_C(2.0) * k3r + k4r);
            rv_cur += h6 * (k1v + R_C(2.0) * k2v + R_C(2.0) * k3v + k4v);
            ru_cur += h6 * (k1u + R_C(2.0) * k2u + R_C(2.0) * k3u + k4u);
            E_rad  += h6 * (fe1 + R_C(2.0) * fe2 + R_C(2.0) * fe3 + fe4);
            if (r_cur < r_floor) break;
        }
        if (r_cur < r_floor) break;
        real m_loc = R_C(0.5) * r_cur * (R_C(1.0) + R_C(4.0) * ru_cur * rv_cur);
        r_init[j] = r_cur;
        real meff_j = (m_loc > R_C(0.0)) ? m_loc : R_C(0.0);
        F_H_arr[j] = hawking_flux_F(v_arr[j], meff_j, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut);
        if (m_loc > M_0) M_0 = m_loc;
    }

    *M_0_out = M_0;
    *E_rad_out = E_rad;
}

typedef struct {
    int ok;
    int converged;
    real r11, st11, p11, m_loc, K_loc;
} CellResult;

static inline int rhs_cell(
    real rc, real stc, real ruc, real rvc,
    real phuc, real phvc,
    real rf_l, real exp_lo, real exp_hi,
    real inv_Kc, real Lambda_max,
    real *r_uv, real *s_uv, real *p_uv,
    real *m_loc, real *K_loc
) {
    real rc_safe = (rc > rf_l) ? rc : rf_l;
    real two_s = r_clip(R_C(2.0) * stc, exp_lo, exp_hi);
    real om2 = R_EXP(two_s);
    real rurv = ruc * rvc;
    real m = R_C(0.5) * rc_safe * (R_C(1.0) + R_C(4.0) * rurv / om2);
    if (R_FABS(m) > R_C(1e100)) return 0;
    real r2 = rc_safe * rc_safe;
    real K = R_C(48.0) * (m * m) / (r2 * r2 * r2);
    real x = K * inv_Kc;
    if (x > R_C(1e10)) x = R_C(1e10);
    real x2 = x * x;
    real sw = x2 / (R_C(1.0) + x2);
    real Ge = R_C(1.0) - sw;
    real Le = Lambda_max * sw;
    real inv_r = R_C(1.0) / rc_safe;
    *r_uv = -(rurv + R_C(0.25) * om2) * inv_r + R_C(0.25) * om2 * rc_safe * Le;
    *s_uv = (rurv + R_C(0.25) * om2) * (inv_r * inv_r) - Ge * phuc * phvc;
    *p_uv = -(ruc * phvc + rvc * phuc) * inv_r;
    *m_loc = m;
    *K_loc = K;
    return 1;
}

static inline CellResult diamond_step(
    real r00, real r10, real r01,
    real st00, real st10, real st01,
    real p00, real p10, real p01,
    real du_s, real dv_s,
    int max_iter, real tol_l,
    real rf_l, real rc_l, real sc_l,
    real exp_lo, real exp_hi,
    real inv_Kc, real Lambda_max,
    int *max_picard_it, double *max_picard_err, int *unconverged_cells
) {
    CellResult out = {0, 0, R_C(0.0), R_C(0.0), R_C(0.0), R_C(0.0), R_C(0.0)};
    real br = r10 + r01 - r00;
    if (br < rf_l || br > rc_l) return out;
    real bs = st10 + st01 - st00;
    real bp = p10 + p01 - p00;
    real r11 = br, st11 = bs, p11 = bp;
    real area = du_s * dv_s;
    real hinv_du = R_C(0.5) / du_s;
    real hinv_dv = R_C(0.5) / dv_s;
    real r_d = r10 - r00, r_v0 = r01 - r00;
    real p_d = p10 - p00, p_v0 = p01 - p00;
    real r_s3 = r00 + r10 + r01, s_s3 = st00 + st10 + st01;

    int converged = 0;
    real err = R_C(0.0);
    real m_loc = R_C(0.0), K_loc = R_C(0.0);

    for (int it = 0; it < max_iter; it++) {
        real r_avg = R_C(0.25) * (r_s3 + r11);
        if (r_avg < rf_l) r_avg = rf_l;
        real st_avg = R_C(0.25) * (s_s3 + st11);
        real ru = (r_d + (r11 - r01)) * hinv_du;
        real rv = (r_v0 + (r11 - r10)) * hinv_dv;
        real pu = (p_d + (p11 - p01)) * hinv_du;
        real pv = (p_v0 + (p11 - p10)) * hinv_dv;

        real r_uv, s_uv, p_uv;
        if (!rhs_cell(r_avg, st_avg, ru, rv, pu, pv, rf_l, exp_lo, exp_hi, inv_Kc, Lambda_max,
                      &r_uv, &s_uv, &p_uv, &m_loc, &K_loc)) {
            return out;
        }
        real rn = br + area * r_uv;
        real sn = bs + area * s_uv;
        real pn = bp + area * p_uv;
        if (!R_ISFINITE(rn) || !R_ISFINITE(sn) || !R_ISFINITE(pn)) return out;
        sn = r_clip(sn, -sc_l, sc_l);

        real r11u, s11u, p11u;
        if (it >= 16) {
            r11u = R_C(0.5) * (r11 + rn);
            s11u = R_C(0.5) * (st11 + sn);
            p11u = R_C(0.5) * (p11 + pn);
        } else {
            r11u = rn; s11u = sn; p11u = pn;
        }
        real er = R_FABS(r11u - r11);
        real es = R_FABS(s11u - st11);
        real ep = R_FABS(p11u - p11);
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

static void factored_du(int n, int m, const real *arr, real du_t, const real *c_arr, const real *du_exact, int u_rule, real *out_sc) {
    size_t total = (size_t)n * (size_t)m;
    for (size_t idx = 0; idx < total; idx++) out_sc[idx] = R_NAN;
    real inv_dut = R_C(1.0) / du_t;
    for (int i = 1; i < n - 1; i++) {
        real hp_s, fac;
        if (u_rule == 0) {
            real dc = r_clip(R_C(2.0) * (c_arr[i] - c_arr[i + 1]), R_C(-600.0), R_C(600.0));
            hp_s = R_EXP(dc);
            fac = inv_dut / (hp_s * (R_C(1.0) + hp_s));
        } else {
            hp_s = du_exact[i + 1] / du_exact[i];
            real du_sc_i = du_exact[i] * R_EXP(R_C(2.0) * r_min_fn(c_arr[i], R_C(300.0)));
            fac = (R_C(1.0) / du_sc_i) / (hp_s * (R_C(1.0) + hp_s));
        }
        real hp2 = hp_s * hp_s;
        real coeff_i = hp2 - R_C(1.0);
        const real *am = arr + (size_t)(i - 1) * m;
        const real *a0 = arr + (size_t)i * m;
        const real *ap = arr + (size_t)(i + 1) * m;
        real *o = out_sc + (size_t)i * m;
        for (int j = 0; j < m; j++) {
            o[j] = fac * (ap[j] + coeff_i * a0[j] - hp2 * am[j]);
        }
    }
}

static void factored_duu(int n, int m, const real *arr, real du_t, const real *c_arr, const real *du_exact, int u_rule, real *out_sc) {
    size_t total = (size_t)n * (size_t)m;
    for (size_t idx = 0; idx < total; idx++) out_sc[idx] = R_NAN;
    real two_inv_dut2 = R_C(2.0) / (du_t * du_t);
    for (int i = 1; i < n - 1; i++) {
        real hp_s, fac;
        if (u_rule == 0) {
            real dc = r_clip(R_C(2.0) * (c_arr[i] - c_arr[i + 1]), R_C(-600.0), R_C(600.0));
            hp_s = R_EXP(dc);
            fac = two_inv_dut2 / (hp_s * (R_C(1.0) + hp_s));
        } else {
            hp_s = du_exact[i + 1] / du_exact[i];
            real du_sc_i = du_exact[i] * R_EXP(R_C(2.0) * r_min_fn(c_arr[i], R_C(300.0)));
            fac = (R_C(2.0) / (du_sc_i * du_sc_i)) / (hp_s * (R_C(1.0) + hp_s));
        }
        real coeff_i = -(R_C(1.0) + hp_s);
        const real *am = arr + (size_t)(i - 1) * m;
        const real *a0 = arr + (size_t)i * m;
        const real *ap = arr + (size_t)(i + 1) * m;
        real *o = out_sc + (size_t)i * m;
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
    free(v->data); v->data = NULL; v->len = v->cap = 0;
}
static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}
static double dvec_percentile(DoubleVec *v, double q) {
    if (v->len == 0) return NAN;
    qsort(v->data, v->len, sizeof(double), cmp_double);
    double idx = (q / 100.0) * (double)(v->len - 1);
    size_t lo = (size_t)floor(idx), hi = (size_t)ceil(idx);
    if (lo == hi) return v->data[lo];
    double frac = idx - (double)lo;
    return v->data[lo] * (1.0 - frac) + v->data[hi] * frac;
}

/* Compute Hermite slopes m_i for uniform-grid not-a-knot cubic spline */
static void not_a_knot_slopes(int n, real dx, const real *y, real *m, real *dl, real *dd, real *du) {
    for (int i = 1; i < n - 1; i++) {
        dl[i] = R_C(1.0);
        dd[i] = R_C(4.0);
        du[i] = R_C(1.0);
        m[i]  = R_C(3.0) * (y[i + 1] - y[i - 1]) / dx;
    }
    real s0 = (y[1] - y[0]) / dx;
    real s1 = (y[2] - y[1]) / dx;
    dl[0] = R_C(0.0); dd[0] = R_C(1.0); du[0] = R_C(2.0);
    m[0]  = R_C(0.5) * (R_C(5.0) * s0 + s1);

    real sn3 = (y[n - 2] - y[n - 3]) / dx;
    real sn2 = (y[n - 1] - y[n - 2]) / dx;
    dl[n - 1] = R_C(2.0); dd[n - 1] = R_C(1.0); du[n - 1] = R_C(0.0);
    m[n - 1]  = R_C(0.5) * (sn3 + R_C(5.0) * sn2);

    for (int i = 1; i < n; i++) {
        real w = dl[i] / dd[i - 1];
        dd[i] -= w * du[i - 1];
        m[i]  -= w * m[i - 1];
    }
    m[n - 1] /= dd[n - 1];
    for (int i = n - 2; i >= 0; i--) {
        m[i] = (m[i] - du[i] * m[i + 1]) / dd[i];
    }
}

static int eval_not_a_knot_spline_ws(
    int n, real x_start, real dx, const real *y, real x0,
    real *y_out, real *dy_out, real *d2y_out,
    real *dl, real *dd, real *du, real *m
) {
    if (n < 4) return 0;
    real x_end = x_start + dx * (real)(n - 1);
    if (x0 < x_start || x0 > x_end) return 0;
    not_a_knot_slopes(n, dx, y, m, dl, dd, du);
    int k = (int)((x0 - x_start) / dx);
    if (k < 0) k = 0;
    if (k >= n - 1) k = n - 2;
    real t = (x0 - (x_start + dx * (real)k)) / dx;
    real t2 = t * t, t3 = t2 * t;
    real h00 =  R_C(2.0) * t3 - R_C(3.0) * t2 + R_C(1.0);
    real h10 =  t3 - R_C(2.0) * t2 + t;
    real h01 = -R_C(2.0) * t3 + R_C(3.0) * t2;
    real h11 =  t3 - t2;
    *y_out = h00 * y[k] + h10 * dx * m[k] + h01 * y[k + 1] + h11 * dx * m[k + 1];
    if (dy_out) {
        real dh00 =  R_C(6.0) * t2 - R_C(6.0) * t;
        real dh10 =  R_C(3.0) * t2 - R_C(4.0) * t + R_C(1.0);
        real dh01 = -R_C(6.0) * t2 + R_C(6.0) * t;
        real dh11 =  R_C(3.0) * t2 - R_C(2.0) * t;
        *dy_out = (dh00 * y[k] + dh10 * dx * m[k] + dh01 * y[k + 1] + dh11 * dx * m[k + 1]) / dx;
    }
    if (d2y_out) {
        real d2h00 =  R_C(12.0) * t - R_C(6.0);
        real d2h10 =  R_C(6.0)  * t - R_C(4.0);
        real d2h01 = -R_C(12.0) * t + R_C(6.0);
        real d2h11 =  R_C(6.0)  * t - R_C(2.0);
        *d2y_out = (d2h00 * y[k] + d2h10 * dx * m[k] + d2h01 * y[k + 1] + d2h11 * dx * m[k + 1]) / (dx * dx);
    }
    return 1;
}

/* Evaluate 2D separable not-a-knot cubic spline on a uniform patch P[ny][nx] in index coords (x, y) */
static void eval_bicubic_patch(
    int ny, int nx, const real *P, real x, real y,
    real *val, real *gx, real *gy, real *hxx, real *hxy, real *hyy
) {
    /* First interpolate along x for each row a = 0..ny-1 */
    real row_v[16], row_dv[16];
    real dl[16], dd[16], du[16], m[16];
    int ix = (int)x;
    if (ix < 0) ix = 0;
    if (ix >= nx - 1) ix = nx - 2;
    real tx = x - (real)ix;
    real tx2 = tx * tx, tx3 = tx2 * tx;
    real hx00 =  R_C(2.0) * tx3 - R_C(3.0) * tx2 + R_C(1.0);
    real hx10 =  tx3 - R_C(2.0) * tx2 + tx;
    real hx01 = -R_C(2.0) * tx3 + R_C(3.0) * tx2;
    real hx11 =  tx3 - tx2;
    real dhx00 =  R_C(6.0) * tx2 - R_C(6.0) * tx;
    real dhx10 =  R_C(3.0) * tx2 - R_C(4.0) * tx + R_C(1.0);
    real dhx01 = -R_C(6.0) * tx2 + R_C(6.0) * tx;
    real dhx11 =  R_C(3.0) * tx2 - R_C(2.0) * tx;
    real d2hx00 =  R_C(12.0) * tx - R_C(6.0);
    real d2hx10 =  R_C(6.0)  * tx - R_C(4.0);
    real d2hx01 = -R_C(12.0) * tx + R_C(6.0);
    real d2hx11 =  R_C(6.0)  * tx - R_C(2.0);
    real row_d2v[16];

    for (int a = 0; a < ny; a++) {
        const real *r = P + a * nx;
        not_a_knot_slopes(nx, R_C(1.0), r, m, dl, dd, du);
        row_v[a]   = hx00   * r[ix] + hx10   * m[ix] + hx01   * r[ix + 1] + hx11   * m[ix + 1];
        row_dv[a]  = dhx00  * r[ix] + dhx10  * m[ix] + dhx01  * r[ix + 1] + dhx11  * m[ix + 1];
        row_d2v[a] = d2hx00 * r[ix] + d2hx10 * m[ix] + d2hx01 * r[ix + 1] + d2hx11 * m[ix + 1];
    }

    int iy = (int)y;
    if (iy < 0) iy = 0;
    if (iy >= ny - 1) iy = ny - 2;
    real ty = y - (real)iy;
    real ty2 = ty * ty, ty3 = ty2 * ty;
    real hy00 =  R_C(2.0) * ty3 - R_C(3.0) * ty2 + R_C(1.0);
    real hy10 =  ty3 - R_C(2.0) * ty2 + ty;
    real hy01 = -R_C(2.0) * ty3 + R_C(3.0) * ty2;
    real hy11 =  ty3 - ty2;
    real dhy00 =  R_C(6.0) * ty2 - R_C(6.0) * ty;
    real dhy10 =  R_C(3.0) * ty2 - R_C(4.0) * ty + R_C(1.0);
    real dhy01 = -R_C(6.0) * ty2 + R_C(6.0) * ty;
    real dhy11 =  R_C(3.0) * ty2 - R_C(2.0) * ty;
    real d2hy00 =  R_C(12.0) * ty - R_C(6.0);
    real d2hy10 =  R_C(6.0)  * ty - R_C(4.0);
    real d2hy01 = -R_C(12.0) * ty + R_C(6.0);
    real d2hy11 =  R_C(6.0)  * ty - R_C(2.0);

    not_a_knot_slopes(ny, R_C(1.0), row_v, m, dl, dd, du);
    *val = hy00   * row_v[iy] + hy10   * m[iy] + hy01   * row_v[iy + 1] + hy11   * m[iy + 1];
    *gy  = dhy00  * row_v[iy] + dhy10  * m[iy] + dhy01  * row_v[iy + 1] + dhy11  * m[iy + 1];
    *hyy = d2hy00 * row_v[iy] + d2hy10 * m[iy] + d2hy01 * row_v[iy + 1] + d2hy11 * m[iy + 1];

    not_a_knot_slopes(ny, R_C(1.0), row_dv, m, dl, dd, du);
    *gx  = hy00  * row_dv[iy] + hy10  * m[iy] + hy01  * row_dv[iy + 1] + hy11  * m[iy + 1];
    *hxy = dhy00 * row_dv[iy] + dhy10 * m[iy] + dhy01 * row_dv[iy + 1] + dhy11 * m[iy + 1];

    not_a_knot_slopes(ny, R_C(1.0), row_d2v, m, dl, dd, du);
    *hxx = hy00 * row_d2v[iy] + hy10 * m[iy] + hy01 * row_d2v[iy + 1] + hy11 * m[iy + 1];
}

/* Sub-grid 2D bicubic spline minimization for r_min */
static int find_subgrid_rmin(
    int n_rows, int N_v, const real *r_arr, int i_min, int j_min,
    real du_t, real dv, real *r_min_out, real *u_star_out, real *v_star_out,
    real *i_star_out, real *j_star_out, int *iters_out
) {
    int half = 4; /* 9x9 patch around discrete minimum */
    int i0 = i_min - half, i1 = i_min + half;
    int j0 = j_min - half, j1 = j_min + half;
    if (i0 < 0) i0 = 0;
    if (i1 >= n_rows) i1 = n_rows - 1;
    if (j0 < 0) j0 = 0;
    if (j1 >= N_v) j1 = N_v - 1;
    int ny = i1 - i0 + 1, nx = j1 - j0 + 1;
    if (ny < 4 || nx < 4 || ny > 16 || nx > 16) return 0;

    real P[256];
    for (int a = 0; a < ny; a++) {
        for (int b = 0; b < nx; b++) {
            real val = r_arr[(size_t)(i0 + a) * N_v + (j0 + b)];
            if (!R_ISFINITE(val)) return 0;
            P[a * nx + b] = val;
        }
    }

    real x = (real)(j_min - j0);
    real y = (real)(i_min - i0);
    real best_v = P[(i_min - i0) * nx + (j_min - j0)];
#ifdef USE_FLOAT128
    real gtol = R_C(1e-28);
#else
    real gtol = R_C(1e-16);
#endif
    int iters = 0;
    for (int it = 0; it < 40; it++) {
        iters = it + 1;
        real val, gx, gy, hxx, hxy, hyy;
        eval_bicubic_patch(ny, nx, P, x, y, &val, &gx, &gy, &hxx, &hxy, &hyy);
        real gnorm = R_SQRT(gx * gx + gy * gy);
        if (gnorm < gtol) { best_v = val; break; }
        real det = hxx * hyy - hxy * hxy;
        real dx, dy;
        if (det > R_C(0.0) && hxx > R_C(0.0)) {
            dx = -(hyy * gx - hxy * gy) / det;
            dy = -(-hxy * gx + hxx * gy) / det;
        } else {
            dx = -R_C(0.2) * gx;
            dy = -R_C(0.2) * gy;
        }
        /* Clamp single step to 1 cell */
        real s_max = R_C(1.0);
        if (R_FABS(dx) > s_max) { real sc = s_max / R_FABS(dx); dx *= sc; dy *= sc; }
        if (R_FABS(dy) > s_max) { real sc = s_max / R_FABS(dy); dx *= sc; dy *= sc; }

        real alpha = R_C(1.0);
        int accepted = 0;
        for (int ls = 0; ls < 12; ls++) {
            real xn = r_clip(x + alpha * dx, R_C(0.0), (real)(nx - 1));
            real yn = r_clip(y + alpha * dy, R_C(0.0), (real)(ny - 1));
            real vn, tgx, tgy, thxx, thxy, thyy;
            eval_bicubic_patch(ny, nx, P, xn, yn, &vn, &tgx, &tgy, &thxx, &thxy, &thyy);
            if (vn <= val) {
                x = xn; y = yn; best_v = vn; accepted = 1; break;
            }
            alpha *= R_C(0.5);
        }
        if (!accepted) break;
    }

    *r_min_out = best_v;
    *i_star_out = (real)i0 + y;
    *j_star_out = (real)j0 + x;
    *u_star_out = ((real)i0 + y) * du_t;
    *v_star_out = ((real)j0 + x) * dv;
    *iters_out = iters;
    return 1;
}


/* Non-uniform not-a-knot cubic spline evaluation at x0 in strictly increasing x[0..n-1] */
static int eval_nonuniform_spline(
    int n, const real *x, const real *y, real x0,
    real *y_out, real *dy_out
) {
    if (n < 4 || x0 < x[0] || x0 > x[n - 1]) return 0;
    real *h  = (real *)malloc((size_t)n * sizeof(real));
    real *dl = (real *)malloc((size_t)n * sizeof(real));
    real *dd = (real *)malloc((size_t)n * sizeof(real));
    real *du = (real *)malloc((size_t)n * sizeof(real));
    real *rhs = (real *)malloc((size_t)n * sizeof(real));
    real *m  = (real *)malloc((size_t)n * sizeof(real));
    if (!h || !dl || !dd || !du || !rhs || !m) {
        free(h); free(dl); free(dd); free(du); free(rhs); free(m);
        return 0;
    }
    for (int i = 0; i < n - 1; i++) h[i] = x[i + 1] - x[i];

    /* Natural/not-a-knot tridiagonal for second derivatives m[i] */
    for (int i = 1; i < n - 1; i++) {
        dl[i]  = h[i - 1];
        dd[i]  = R_C(2.0) * (h[i - 1] + h[i]);
        du[i]  = h[i];
        rhs[i] = R_C(6.0) * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
    }
    /* Not-a-knot left: h[1]*m[0] - (h[0]+h[1])*m[1] + h[0]*m[2] = 0
     * Eliminate m[2] using row 1: */
    real c0 = h[0] / h[1];
    dl[0] = R_C(0.0);
    dd[0] = h[1] - c0 * h[0];
    du[0] = -(h[0] + h[1]) - c0 * R_C(2.0) * (h[0] + h[1]);
    rhs[0] = -c0 * rhs[1];
    /* Actually cleaner: write in terms of Hermite slopes or standard not-a-knot M:
     * Row 0: h1*m0 - (h0+h1)*m1 + h0*m2 = 0
     * Row 1: h0*m0 + 2(h0+h1)*m1 + h1*m2 = rhs1
     * => (h1^2 - h0^2)*m0 - (h0+h1)*(h1 + 2h0)*m1 = -h0*rhs1
     * Divide by (h0+h1): (h1 - h0)*m0 - (h1 + 2h0)*m1 = -h0*rhs1/(h0+h1) */
    real s01 = h[0] + h[1];
    dd[0] = h[1] - h[0];
    du[0] = -(h[1] + R_C(2.0) * h[0]);
    rhs[0] = -h[0] * rhs[1] / s01;
    /* Wait: if h1 == h0 (uniform), dd[0] = 0! Better use Thomas-free safe elimination:
     * Solve from standard row0: (m0,m1,m2) via algebraic combo with row1 where m0 coef != 0?
     * Even simpler & unconditionally diagonally dominant: standard clamped/cubic 4-pt Lagrange endpoint M,
     * i.e. m0 = M_left from cubic through first 4 points (O(h^2) exact on cubics!). */
    {
        /* Cubic second derivative at x[0] from Newton divided differences on x[0..3] */
        real d01 = (y[1] - y[0]) / h[0];
        real d12 = (y[2] - y[1]) / h[1];
        real d23 = (y[3] - y[2]) / h[2];
        real d012 = (d12 - d01) / (x[2] - x[0]);
        real d123 = (d23 - d12) / (x[3] - x[1]);
        real d0123 = (d123 - d012) / (x[3] - x[0]);
        real m0_val = R_C(2.0) * (d012 - d0123 * ((x[1] - x[0]) + (x[2] - x[0])));
        dl[0] = R_C(0.0); dd[0] = R_C(1.0); du[0] = R_C(0.0); rhs[0] = m0_val;
    }
    {
        int k = n - 1;
        real d01 = (y[k-2] - y[k-3]) / h[k-3];
        real d12 = (y[k-1] - y[k-2]) / h[k-2];
        real d23 = (y[k]   - y[k-1]) / h[k-1];
        real d012 = (d12 - d01) / (x[k-1] - x[k-3]);
        real d123 = (d23 - d12) / (x[k]   - x[k-2]);
        real d0123 = (d123 - d012) / (x[k] - x[k-3]);
        real mn_val = R_C(2.0) * (d123 + d0123 * ((x[k] - x[k-1]) + (x[k] - x[k-2])));
        dl[k] = R_C(0.0); dd[k] = R_C(1.0); du[k] = R_C(0.0); rhs[k] = mn_val;
    }

    for (int i = 1; i < n; i++) {
        real w = dl[i] / dd[i - 1];
        dd[i]  -= w * du[i - 1];
        rhs[i] -= w * rhs[i - 1];
    }
    m[n - 1] = rhs[n - 1] / dd[n - 1];
    for (int i = n - 2; i >= 0; i--) {
        m[i] = (rhs[i] - du[i] * m[i + 1]) / dd[i];
    }

    /* Binary search interval [k, k+1] */
    int lo = 0, hi = n - 2;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (x[mid] <= x0) lo = mid; else hi = mid - 1;
    }
    int k = lo;
    real hk = h[k];
    real a = (x[k + 1] - x0) / hk;
    real b = (x0 - x[k]) / hk;
    *y_out = a * y[k] + b * y[k + 1] + ((a * a * a - a) * m[k] + (b * b * b - b) * m[k + 1]) * (hk * hk) / R_C(6.0);
    if (dy_out) {
        *dy_out = (y[k + 1] - y[k]) / hk + (-(R_C(3.0) * a * a - R_C(1.0)) * m[k] + (R_C(3.0) * b * b - R_C(1.0)) * m[k + 1]) * hk / R_C(6.0);
    }
    free(h); free(dl); free(dd); free(du); free(rhs); free(m);
    return 1;
}

/* Extract fixed-u_phys invariants at v_probe = 48.0 using non-uniform cubic spline in u_phys */
static int extract_at_uphys(
    int n_rows, const real *u_phys, real u_probe,
    const real *r_slice, const real *s_slice, const real *rv_slice,
    real rf_l, real *r_out, real *m_out, real *K_out
) {
    int i0 = -1, i1 = -1;
    for (int i = 0; i < n_rows; i++) {
        if (R_ISFINITE(r_slice[i]) && R_ISFINITE(s_slice[i]) && R_ISFINITE(rv_slice[i])) {
            if (i0 < 0) i0 = i;
            i1 = i;
        }
    }
    int n_ok = (i0 >= 0) ? (i1 - i0 + 1) : 0;
    if (n_ok < 4) return 0;
    real r_p, r_u_p, s_p, rv_p;
    if (!eval_nonuniform_spline(n_ok, u_phys + i0, r_slice + i0, u_probe, &r_p, &r_u_p)) return 0;
    if (!eval_nonuniform_spline(n_ok, u_phys + i0, s_slice + i0, u_probe, &s_p, NULL))   return 0;
    if (!eval_nonuniform_spline(n_ok, u_phys + i0, rv_slice + i0, u_probe, &rv_p, NULL)) return 0;

    real om2 = R_EXP(r_clip(R_C(2.0) * s_p, R_C(-80.0), R_C(80.0)));
    real rc_s = r_max_fn(r_p, rf_l);
    real m_loc = R_C(0.5) * rc_s * (R_C(1.0) + R_C(4.0) * r_u_p * rv_p / om2);
    real r2 = rc_s * rc_s;
    real K_loc = R_C(48.0) * (m_loc * m_loc) / (r2 * r2 * r2);

    *r_out = rc_s;
    *m_out = m_loc;
    *K_out = K_loc;
    return 1;
}

/* Extract fixed-u_tilde invariants at v_probe = 48.0 using cubic spline in u_tilde */
static int extract_at_utilde(
    int n_rows, real du_t, real u_probe,
    const real *r_slice, const real *s_slice, const real *rv_slice,
    const real *c_arr, real rf_l,
    real *r_out, real *m_out, real *K_out,
    real *dl, real *dd, real *du, real *m_ws
) {
    /* Find contiguous finite range of r_slice */
    int i0 = -1, i1 = -1;
    for (int i = 0; i < n_rows; i++) {
        if (R_ISFINITE(r_slice[i]) && R_ISFINITE(s_slice[i]) && R_ISFINITE(rv_slice[i])) {
            if (i0 < 0) i0 = i;
            i1 = i;
        }
    }
    int n_ok = (i0 >= 0) ? (i1 - i0 + 1) : 0;
    if (n_ok < 4) return 0;
    real u_start = (real)i0 * du_t;
    real r_p, r_ut_p, s_p, rv_p, c_p;
    if (!eval_not_a_knot_spline_ws(n_ok, u_start, du_t, r_slice + i0, u_probe, &r_p, &r_ut_p, NULL, dl, dd, du, m_ws))
        return 0;
    if (!eval_not_a_knot_spline_ws(n_ok, u_start, du_t, s_slice + i0, u_probe, &s_p, NULL, NULL, dl, dd, du, m_ws))
        return 0;
    if (!eval_not_a_knot_spline_ws(n_ok, u_start, du_t, rv_slice + i0, u_probe, &rv_p, NULL, NULL, dl, dd, du, m_ws))
        return 0;
    if (!eval_not_a_knot_spline_ws(n_ok, u_start, du_t, c_arr + i0, u_probe, &c_p, NULL, NULL, dl, dd, du, m_ws))
        return 0;

    /* r_u = r_{u_tilde} * exp(2 * c), so r_u * r_v / exp(2 * s) = r_{u_tilde} * r_v / exp(2 * (s - c)) */
    real om2_sc = R_EXP(r_clip(R_C(2.0) * (s_p - c_p), R_C(-80.0), R_C(80.0)));
    real rc_s = r_max_fn(r_p, rf_l);
    real m_loc = R_C(0.5) * rc_s * (R_C(1.0) + R_C(4.0) * r_ut_p * rv_p / om2_sc);
    real r2 = rc_s * rc_s;
    real K_loc = R_C(48.0) * (m_loc * m_loc) / (r2 * r2 * r2);

    *r_out = rc_s;
    *m_out = m_loc;
    *K_out = K_loc;
    return 1;
}

static void run_solver(int N_v, real du_t, int max_rows, real tol_l, int skip_bianchi, int u_rule, int diag_flag) {
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    const real v_max = R_C(50.0);
    const real r0    = R_C(8.0);
    const real amp   = R_C(0.18);
    const real v_c   = R_C(3.0);
    const real w     = R_C(1.2);
    const real Kc    = R_C(10.0);
    const real beta  = R_C(2.0);
    const real aH    = R_C(0.03);
    const real Ms    = R_C(0.5);
    const real Mc    = R_C(0.05);
    const real von   = R_C(8.0);
    const real dvon  = R_C(2.0);
    const real eta   = R_C(0.15);
    const int ode_sub = 32;
    const int max_iter = 60;
    const real c_rate_limit_phys = R_C(6.25);
    const real v_probe = R_C(48.0);
    const int substeps = 4;
    const real rf_l = R_C(1e-4);
    const real rc_l = R_C(1e4);
    const real sc_l = R_C(40.0);

    real dv = v_max / (real)(N_v - 1);
    real *v_arr = (real *)malloc((size_t)N_v * sizeof(real));
    real *s0    = (real *)calloc((size_t)N_v, sizeof(real));
    real *p0    = (real *)malloc((size_t)N_v * sizeof(real));
    for (int j = 0; j < N_v; j++) {
        v_arr[j] = dv * (real)j;
        real z = (v_arr[j] - v_c) / w;
        p0[j] = amp * R_EXP(-(z * z));
    }

    real *r_ref  = (real *)malloc((size_t)N_v * sizeof(real));
    real *FH_ref = (real *)malloc((size_t)N_v * sizeof(real));
    real M0_ref, Erad_ref;
    integrate_u0(N_v, v_arr, r0, amp, v_c, w, R_C(0.0), R_C(3.0), Ms, von, dvon, Mc, ode_sub, rf_l,
                 r_ref, FH_ref, &M0_ref, &Erad_ref);

    real *r_init  = (real *)malloc((size_t)N_v * sizeof(real));
    real *F_H_arr = (real *)malloc((size_t)N_v * sizeof(real));
    real M0_u0, E_rad_exact;
    integrate_u0(N_v, v_arr, r0, amp, v_c, w, aH, M0_ref, Ms, von, dvon, Mc, ode_sub, rf_l,
                 r_init, F_H_arr, &M0_u0, &E_rad_exact);
    free(r_ref); free(FH_ref);

    real E_back_target = (eta > R_C(0.0) && E_rad_exact > R_C(0.0)) ? (eta * E_rad_exact) : R_C(0.0);
    real A_back = make_backscatter_amp(E_back_target, R_C(2.5), R_C(0.8), R_C(1.2), R_C(0.25), R_C(7.0));

    real Lambda_max = beta * R_SQRT(Kc * R_C(0.375));
    real inv_Kc = R_C(1.0) / Kc;
    real exp_lo = -R_C(2.0) * sc_l, exp_hi = R_C(2.0) * sc_l;

    size_t max_total = (size_t)max_rows * (size_t)N_v;
    real *r_arr = (real *)malloc(max_total * sizeof(real));
    real *s_arr = (real *)malloc(max_total * sizeof(real));
    real *p_arr = (real *)malloc(max_total * sizeof(real));
    real *u_phys   = (real *)malloc((size_t)max_rows * sizeof(real));
    real *du_exact = (real *)malloc((size_t)max_rows * sizeof(real));
    real *c_arr    = (real *)malloc((size_t)max_rows * sizeof(real));
    real *fb_arr   = (real *)malloc((size_t)max_rows * sizeof(real));
    real *stp      = (real *)malloc((size_t)N_v * sizeof(real));
    real *stc      = (real *)malloc((size_t)N_v * sizeof(real));

    if (!r_arr || !s_arr || !p_arr || !u_phys || !du_exact || !c_arr || !fb_arr || !stp || !stc) {
        fprintf(stderr, "Allocation failed for N_v=%d, max_rows=%d\n", N_v, max_rows);
        exit(1);
    }

    memcpy(r_arr, r_init, (size_t)N_v * sizeof(real));
    memcpy(s_arr, s0,     (size_t)N_v * sizeof(real));
    memcpy(p_arr, p0,     (size_t)N_v * sizeof(real));
    free(r_init); free(s0); free(p0);

    u_phys[0] = R_C(0.0); du_exact[0] = R_C(0.0); c_arr[0] = R_C(0.0); fb_arr[0] = R_C(0.0);
    int n_rows = 1;

    real r_v0_cur = r0, ru_v0_cur = -R_C(0.5);
    int crashed = 0;
    real r_min = R_C(1e100), K_max = R_C(0.0);
    int i_min = -1, j_min = -1;
    int substep_triggers = 0, max_picard_it = 0, unconverged_cells = 0;
    double max_picard_err = 0.0;
    real lim = c_rate_limit_phys * du_t;
    int n_bsub = 32;

    for (int i = 1; i < max_rows; i++) {
        const real *rp = r_arr + (size_t)(i - 1) * N_v;
        const real *sp = s_arr + (size_t)(i - 1) * N_v;
        const real *pp = p_arr + (size_t)(i - 1) * N_v;

        int vp_cnt = 0;
        real c_target = -R_C(1e300);
        for (int j = 0; j < N_v; j++) {
            if (R_ISFINITE(rp[j]) && R_ISFINITE(sp[j])) {
                vp_cnt++;
                if (sp[j] > c_target) c_target = sp[j];
            }
        }
        if (vp_cnt < 2) break;

        real c_prev = c_arr[i - 1];
        real dc = r_clip(c_target - c_prev, -lim, lim);
        real c_i = c_prev + dc;
        if (c_i < R_C(0.0)) c_i = R_C(0.0);

        real du_i;
        if (u_rule == 1) {
            real e_prev = R_EXP(-R_C(2.0) * r_min_fn(c_prev, R_C(300.0)));
            real e_cur  = R_EXP(-R_C(2.0) * r_min_fn(c_i, R_C(300.0)));
            du_i = R_C(0.5) * du_t * (e_prev + e_cur);
        } else if (u_rule == 2) {
            real c_mid = R_C(0.5) * (c_prev + c_i);
            du_i = du_t * R_EXP(-R_C(2.0) * r_min_fn(c_mid, R_C(300.0)));
        } else {
            du_i = du_t * R_EXP(-R_C(2.0) * r_min_fn(c_i, R_C(300.0)));
        }
        real u_prev = u_phys[i - 1];
        real u_next = u_prev + du_i;

        real hu = du_i / (real)n_bsub;
        real hu2 = R_C(0.5) * hu, hu6 = hu / R_C(6.0);
        real rb = r_v0_cur, rub = ru_v0_cur;
        for (int sb = 0; sb < n_bsub; sb++) {
            real us = u_prev + hu * (real)sb;
            real k1r = rub;
            real k1u = -((A_back > R_C(0.0)) ? A_back * backscattering_shape(us, R_C(2.5), R_C(0.8), R_C(1.2), R_C(0.25)) : R_C(0.0)) / r_max_fn(rb, rf_l);

            real rb2 = rb + hu2 * k1r, rub2 = rub + hu2 * k1u;
            real k2r = rub2;
            real k2u = -((A_back > R_C(0.0)) ? A_back * backscattering_shape(us + hu2, R_C(2.5), R_C(0.8), R_C(1.2), R_C(0.25)) : R_C(0.0)) / r_max_fn(rb2, rf_l);

            real rb3 = rb + hu2 * k2r, rub3 = rub + hu2 * k2u;
            real k3r = rub3;
            real k3u = -((A_back > R_C(0.0)) ? A_back * backscattering_shape(us + hu2, R_C(2.5), R_C(0.8), R_C(1.2), R_C(0.25)) : R_C(0.0)) / r_max_fn(rb3, rf_l);

            real rb4 = rb + hu * k3r, rub4 = rub + hu * k3u;
            real k4r = rub4;
            real k4u = -((A_back > R_C(0.0)) ? A_back * backscattering_shape(us + hu, R_C(2.5), R_C(0.8), R_C(1.2), R_C(0.25)) : R_C(0.0)) / r_max_fn(rb4, rf_l);

            rb  += hu6 * (k1r + R_C(2.0) * k2r + R_C(2.0) * k3r + k4r);
            rub += hu6 * (k1u + R_C(2.0) * k2u + R_C(2.0) * k3u + k4u);
        }
        if (rb < rf_l) break;
        r_v0_cur = rb; ru_v0_cur = rub;
        real fb_next = (A_back > R_C(0.0)) ? A_back * backscattering_shape(u_next, R_C(2.5), R_C(0.8), R_C(1.2), R_C(0.25)) : R_C(0.0);

        real *rc = r_arr + (size_t)i * N_v;
        real *sc = s_arr + (size_t)i * N_v;
        real *pc = p_arr + (size_t)i * N_v;
        for (int j = 0; j < N_v; j++) {
            stp[j] = sp[j] - c_i;
            rc[j] = R_NAN; stc[j] = R_NAN; pc[j] = R_NAN;
        }
        rc[0] = r_v0_cur; stc[0] = -c_i; pc[0] = R_C(0.0);

        int row_hit_ceil = 0;
        for (int j = 1; j < N_v; j++) {
            real r00 = rp[j - 1], r10 = rc[j - 1], r01 = rp[j];
            if (R_ISNAN(r00) || R_ISNAN(r10) || R_ISNAN(r01)) break;

            CellResult res = diamond_step(
                r00, r10, r01, stp[j - 1], stc[j - 1], stp[j], pp[j - 1], pc[j - 1], pp[j],
                du_t, dv, max_iter, tol_l, rf_l, rc_l, sc_l, exp_lo, exp_hi, inv_Kc, Lambda_max,
                &max_picard_it, &max_picard_err, &unconverged_cells
            );
            real r11 = R_C(0.0), st11 = R_C(0.0), p11 = R_C(0.0), K_loc = R_C(0.0);
            if ((!res.ok || !res.converged) && substeps > 1) {
                substep_triggers++;
                int ns = substeps;
                real du_s = du_t / (real)ns, dv_s = dv / (real)ns;
                real sr[5][5], ss[5][5], sp_s[5][5];
                for (int a = 0; a <= ns; a++) {
                    real fa = (real)a / (real)ns, omf = R_C(1.0) - fa;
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
                    if (r10 > R_C(0.5) * rc_l || r01 > R_C(0.5) * rc_l) { row_hit_ceil = 1; break; }
                    crashed = 1; break;
                }
                r11 = sr[ns][ns]; st11 = ss[ns][ns]; p11 = sp_s[ns][ns];
            } else if (!res.ok) {
                if (r10 > R_C(0.5) * rc_l || r01 > R_C(0.5) * rc_l) { row_hit_ceil = 1; break; }
                crashed = 1; break;
            } else {
                r11 = res.r11; st11 = res.st11; p11 = res.p11; K_loc = res.K_loc;
            }
            rc[j] = r11; stc[j] = st11; pc[j] = p11;
            if (r11 < r_min) { r_min = r11; i_min = i; j_min = j; }
            if (K_loc > K_max) K_max = K_loc;
        }
        if (crashed) break;

        int fin_cnt = 0;
        for (int j = 0; j < N_v; j++) {
            sc[j] = stc[j] + c_i;
            if (R_ISFINITE(rc[j])) fin_cnt++;
        }
        u_phys[i] = u_next; du_exact[i] = du_i; c_arr[i] = c_i; fb_arr[i] = fb_next;
        n_rows++;
        if (row_hit_ceil && fin_cnt < 10) break;
    }

    free(stp); free(stc);

    /* 1. Continuous 2D bicubic spline sub-grid minimization for r_min */
    real r_min_spline = R_NAN, u_star = R_NAN, v_star = R_NAN, i_star = R_NAN, j_star = R_NAN;
    int rmin_iters = 0;
    int rmin_ok = 0;
    if (i_min >= 0 && j_min >= 0) {
        rmin_ok = find_subgrid_rmin(n_rows, N_v, r_arr, i_min, j_min, du_t, dv,
                                    &r_min_spline, &u_star, &v_star, &i_star, &j_star, &rmin_iters);
    }

    /* 2. Slice at v_probe = 48.0 via not-a-knot cubic spline (reused workspace) */
    size_t ws_n = (size_t)(n_rows > N_v ? n_rows : N_v);
    real *ws_dl = (real *)malloc(ws_n * sizeof(real));
    real *ws_dd = (real *)malloc(ws_n * sizeof(real));
    real *ws_du = (real *)malloc(ws_n * sizeof(real));
    real *ws_m  = (real *)malloc(ws_n * sizeof(real));

    real *r_slice  = (real *)malloc((size_t)n_rows * sizeof(real));
    real *s_slice  = (real *)malloc((size_t)n_rows * sizeof(real));
    real *rv_slice = (real *)malloc((size_t)n_rows * sizeof(real));
    for (int i = 0; i < n_rows; i++) {
        r_slice[i] = R_NAN; s_slice[i] = R_NAN; rv_slice[i] = R_NAN;
        const real *ri = r_arr + (size_t)i * N_v;
        const real *si = s_arr + (size_t)i * N_v;
        int n_ok = 0;
        while (n_ok < N_v && R_ISFINITE(ri[n_ok])) n_ok++;
        if (n_ok < 4) continue;
        real rv_o = R_NAN, sv_o = R_NAN, rvv_o = R_NAN;
        if (eval_not_a_knot_spline_ws(n_ok, v_arr[0], dv, ri, v_probe, &rv_o, &rvv_o, NULL, ws_dl, ws_dd, ws_du, ws_m) &&
            eval_not_a_knot_spline_ws(n_ok, v_arr[0], dv, si, v_probe, &sv_o, NULL, NULL, ws_dl, ws_dd, ws_du, ws_m)) {
            r_slice[i] = rv_o; s_slice[i] = sv_o; rv_slice[i] = rvv_o;
        }
    }

    /* Legacy last-row extraction (exact Wave 21 parity) */
    real r_core_end = R_NAN, m_core_end = R_NAN, K_core_end = R_NAN;
    for (int i = 1; i < n_rows - 1; i++) {
        if (!R_ISFINITE(r_slice[i - 1]) || !R_ISFINITE(r_slice[i]) || !R_ISFINITE(r_slice[i + 1])) continue;
        real hm = du_exact[i], hp = du_exact[i + 1];
        if (hm <= R_C(1e-300) || hp <= R_C(1e-300)) continue;
        real r_u_sl = (hm * hm * r_slice[i + 1] + (hp * hp - hm * hm) * r_slice[i] - hp * hp * r_slice[i - 1]) / (hm * hp * (hm + hp));
        real om2 = R_EXP(r_clip(R_C(2.0) * s_slice[i], R_C(-80.0), R_C(80.0)));
        real rc_s = r_max_fn(r_slice[i], rf_l);
        real m_loc = R_C(0.5) * rc_s * (R_C(1.0) + R_C(4.0) * r_u_sl * rv_slice[i] / om2);
        real r2 = rc_s * rc_s;
        real K_loc = R_C(48.0) * (m_loc * m_loc) / (r2 * r2 * r2);
        if (rc_s < R_C(2.0)) {
            r_core_end = rc_s; m_core_end = m_loc; K_core_end = K_loc;
        }
    }

    /* Fixed-u_tilde extraction via cubic spline in u_tilde */
    real r_u79 = R_NAN, m_u79 = R_NAN, K_u79 = R_NAN;
    real r_u795 = R_NAN, m_u795 = R_NAN, K_u795 = R_NAN;
    int ok_u79  = extract_at_utilde(n_rows, du_t, R_C(79.0), r_slice, s_slice, rv_slice, c_arr, rf_l,
                                    &r_u79, &m_u79, &K_u79, ws_dl, ws_dd, ws_du, ws_m);
    int ok_u795 = extract_at_utilde(n_rows, du_t, R_C(79.5), r_slice, s_slice, rv_slice, c_arr, rf_l,
                                    &r_u795, &m_u795, &K_u795, ws_dl, ws_dd, ws_du, ws_m);

    real u_phys_star = R_NAN, u_phys_at_u79 = R_NAN, c_at_u79 = R_NAN;
    if (rmin_ok && R_ISFINITE(u_star)) {
        eval_not_a_knot_spline_ws(n_rows, R_C(0.0), du_t, u_phys, u_star, &u_phys_star, NULL, NULL, ws_dl, ws_dd, ws_du, ws_m);
    }
    eval_not_a_knot_spline_ws(n_rows, R_C(0.0), du_t, u_phys, R_C(79.0), &u_phys_at_u79, NULL, NULL, ws_dl, ws_dd, ws_du, ws_m);
    eval_not_a_knot_spline_ws(n_rows, R_C(0.0), du_t, c_arr,  R_C(79.0), &c_at_u79,      NULL, NULL, ws_dl, ws_dd, ws_du, ws_m);

    real r_up80 = R_NAN, m_up80 = R_NAN, K_up80 = R_NAN;
    real r_up82 = R_NAN, m_up82 = R_NAN, K_up82 = R_NAN;
    real r_up84 = R_NAN, m_up84 = R_NAN, K_up84 = R_NAN;
    int ok_up80 = extract_at_uphys(n_rows, u_phys, R_C(8.0), r_slice, s_slice, rv_slice, rf_l, &r_up80, &m_up80, &K_up80);
    int ok_up82 = extract_at_uphys(n_rows, u_phys, R_C(8.2), r_slice, s_slice, rv_slice, rf_l, &r_up82, &m_up82, &K_up82);
    int ok_up84 = extract_at_uphys(n_rows, u_phys, R_C(8.4), r_slice, s_slice, rv_slice, rf_l, &r_up84, &m_up84, &K_up84);

    free(ws_dl); free(ws_dd); free(ws_du); free(ws_m);
    free(r_slice); free(s_slice); free(rv_slice);

    double m_bu_da = NAN, m_bv_da = NAN, m_bu_dc = NAN, m_bv_dc = NAN;
    double p95_bu_dc = NAN, p95_bv_dc = NAN;
    double m_bu_ia = NAN, m_bv_ia = NAN, m_bu_ie = NAN, m_bv_ie = NAN;
    double m_bu_ic = NAN, m_bv_ic = NAN, p95_bu_ic = NAN, p95_bv_ic = NAN;
    size_t n_diff_all = 0, n_diff_core = 0, n_int_all = 0, n_int_ext = 0, n_int_core = 0;
    double p25_bu_da = NAN, p75_bu_da = NAN, p95_bu_da = NAN;
    double p25_bu_ia = NAN, p75_bu_ia = NAN, p95_bu_ia = NAN;
    double bu_da_frac_le_1e6 = NAN, bu_ia_frac_le_1e6 = NAN;
    int c_max_idx = 0;

    if (!skip_bianchi) {
        size_t total = (size_t)n_rows * (size_t)N_v;
        real *r_v  = (real *)malloc(total * sizeof(real));
        real *r_vv = (real *)malloc(total * sizeof(real));
        real *s_v  = (real *)malloc(total * sizeof(real));
        real *p_v  = (real *)malloc(total * sizeof(real));
        for (size_t idx = 0; idx < total; idx++) {
            r_v[idx] = R_NAN; r_vv[idx] = R_NAN; s_v[idx] = R_NAN; p_v[idx] = R_NAN;
        }
        real inv_2dv = R_C(1.0) / (R_C(2.0) * dv);
        real inv_dv2 = R_C(1.0) / (dv * dv);
        for (int i = 0; i < n_rows; i++) {
            size_t row = (size_t)i * N_v;
            for (int j = 1; j < N_v - 1; j++) {
                r_v[row + j]  = (r_arr[row + j + 1] - r_arr[row + j - 1]) * inv_2dv;
                r_vv[row + j] = (r_arr[row + j + 1] - R_C(2.0) * r_arr[row + j] + r_arr[row + j - 1]) * inv_dv2;
                s_v[row + j]  = (s_arr[row + j + 1] - s_arr[row + j - 1]) * inv_2dv;
                p_v[row + j]  = (p_arr[row + j + 1] - p_arr[row + j - 1]) * inv_2dv;
            }
        }

        real *r_u_sc  = (real *)malloc(total * sizeof(real));
        real *r_uu_sc = (real *)malloc(total * sizeof(real));
        real *s_u_sc  = (real *)malloc(total * sizeof(real));
        real *p_u_sc  = (real *)malloc(total * sizeof(real));
        factored_du(n_rows, N_v, r_arr, du_t, c_arr, du_exact, u_rule, r_u_sc);
        factored_duu(n_rows, N_v, r_arr, du_t, c_arr, du_exact, u_rule, r_uu_sc);
        factored_du(n_rows, N_v, s_arr, du_t, c_arr, du_exact, u_rule, s_u_sc);
        factored_du(n_rows, N_v, p_arr, du_t, c_arr, du_exact, u_rule, p_u_sc);

        real *su2 = (real *)malloc((size_t)n_rows * sizeof(real));
        for (int i = 0; i < n_rows; i++) su2[i] = R_EXP(-R_C(4.0) * r_min_fn(c_arr[i], R_C(150.0)));

        real *om2_sc = (real *)malloc(total * sizeof(real));
        real *r_safe = (real *)malloc(total * sizeof(real));
        real *K_g    = (real *)malloc(total * sizeof(real));
        real *Ge_g   = (real *)malloc(total * sizeof(real));
        real *Le_g   = (real *)malloc(total * sizeof(real));
        real *rCv    = (real *)malloc(total * sizeof(real));
        real *rCu_sc = (real *)malloc(total * sizeof(real));

        for (int i = 0; i < n_rows; i++) {
            size_t row = (size_t)i * N_v;
            real ci = c_arr[i];
            real fbi_su2 = fb_arr[i] * su2[i];
            for (int j = 0; j < N_v; j++) {
                size_t idx = row + j;
                real rs = r_max_fn(r_arr[idx], rf_l);
                real om2 = R_EXP(r_clip(R_C(2.0) * (s_arr[idx] - ci), exp_lo, exp_hi));
                real m_g = R_C(0.5) * rs * (R_C(1.0) + R_C(4.0) * r_u_sc[idx] * r_v[idx] / om2);
                real r2 = rs * rs;
                real K = R_C(48.0) * (m_g * m_g) / (r2 * r2 * r2);
                real x_g = r_min_fn(r_max_fn(R_C(0.0), K) * inv_Kc, R_C(1e10));
                real x2_g = x_g * x_g;
                real sw_g = x2_g / (R_C(1.0) + x2_g);
                real Ge = R_C(1.0) - sw_g;
                real Le = Lambda_max * sw_g;

                real Cv_bare = r_vv[idx] - R_C(2.0) * s_v[idx] * r_v[idx] + rs * Ge * p_v[idx] * p_v[idx] - F_H_arr[j] / rs;
                real Cu_sc   = r_uu_sc[idx] - R_C(2.0) * s_u_sc[idx] * r_u_sc[idx] + rs * Ge * p_u_sc[idx] * p_u_sc[idx] + fbi_su2 / rs;

                om2_sc[idx] = om2; r_safe[idx] = rs; K_g[idx] = K;
                Ge_g[idx] = Ge; Le_g[idx] = Le;
                rCv[idx] = rs * Cv_bare; rCu_sc[idx] = rs * Cu_sc;
            }
        }
        free(r_arr); free(s_arr); free(p_arr);

        real *dGe_v = (real *)malloc(total * sizeof(real));
        real *dLe_v = (real *)malloc(total * sizeof(real));
        real *d_v_rCu_sc = (real *)malloc(total * sizeof(real));
        for (size_t idx = 0; idx < total; idx++) {
            dGe_v[idx] = R_NAN; dLe_v[idx] = R_NAN; d_v_rCu_sc[idx] = R_NAN;
        }
        for (int i = 0; i < n_rows; i++) {
            size_t row = (size_t)i * N_v;
            for (int j = 1; j < N_v - 1; j++) {
                dGe_v[row + j]      = (Ge_g[row + j + 1]   - Ge_g[row + j - 1])   * inv_2dv;
                dLe_v[row + j]      = (Le_g[row + j + 1]   - Le_g[row + j - 1])   * inv_2dv;
                d_v_rCu_sc[row + j] = (rCu_sc[row + j + 1] - rCu_sc[row + j - 1]) * inv_2dv;
            }
        }

        real *dGe_u_sc   = (real *)malloc(total * sizeof(real));
        real *dLe_u_sc   = (real *)malloc(total * sizeof(real));
        real *d_u_rCv_sc = (real *)malloc(total * sizeof(real));
        factored_du(n_rows, N_v, Ge_g, du_t, c_arr, du_exact, u_rule, dGe_u_sc);
        factored_du(n_rows, N_v, Le_g, du_t, c_arr, du_exact, u_rule, dLe_u_sc);
        factored_du(n_rows, N_v, rCv,  du_t, c_arr, du_exact, u_rule, d_u_rCv_sc);
        free(Le_g);

        real *fvG = (real *)malloc(total * sizeof(real));
        real *fvL = (real *)malloc(total * sizeof(real));
        real *fuG = (real *)malloc(total * sizeof(real));
        real *fuL = (real *)malloc(total * sizeof(real));
        for (size_t idx = 0; idx < total; idx++) {
            real r2 = r_safe[idx] * r_safe[idx];
            fvG[idx] = r2 * (p_v[idx] * p_v[idx]) * dGe_u_sc[idx];
            fvL[idx] = R_C(0.25) * om2_sc[idx] * r2 * dLe_v[idx];
            fuG[idx] = r2 * (p_u_sc[idx] * p_u_sc[idx]) * dGe_v[idx];
            fuL[idx] = R_C(0.25) * om2_sc[idx] * r2 * dLe_u_sc[idx];
        }
        free(om2_sc); free(dGe_v); free(dLe_v); free(dGe_u_sc); free(dLe_u_sc);

        real *Sv_int = (real *)malloc(total * sizeof(real));
        real *Su_int = (real *)malloc(total * sizeof(real));
        for (size_t idx = 0; idx < total; idx++) { Sv_int[idx] = R_NAN; Su_int[idx] = R_NAN; }

        for (int j = 0; j < N_v; j++) {
            Sv_int[(size_t)1 * N_v + j] = R_ISFINITE(rCv[(size_t)1 * N_v + j]) ? rCv[(size_t)1 * N_v + j] : R_NAN;
        }
        for (int i = 2; i < n_rows - 1; i++) {
            real ratio_prev = R_EXP(R_C(2.0) * (c_arr[i - 1] - c_arr[i]));
            real du_sc_i = (u_rule == 0) ? du_t : (du_exact[i] * R_EXP(R_C(2.0) * r_min_fn(c_arr[i], R_C(300.0))));
            size_t row = (size_t)i * N_v;
            size_t prow = (size_t)(i - 1) * N_v;
            for (int j = 0; j < N_v; j++) {
                real sprev = Sv_int[prow + j];
                real fprev = fvG[prow + j] + fvL[prow + j];
                real fcur  = fvG[row + j]  + fvL[row + j];
                if (R_ISFINITE(sprev) && R_ISFINITE(fprev) && R_ISFINITE(fcur)) {
                    Sv_int[row + j] = sprev + R_C(0.5) * du_sc_i * (ratio_prev * fprev + fcur);
                } else if (!R_ISFINITE(sprev) && R_ISFINITE(rCv[row + j])) {
                    Sv_int[row + j] = rCv[row + j];
                }
            }
        }
        for (int i = 0; i < n_rows; i++) {
            size_t row = (size_t)i * N_v;
            Su_int[row + 1] = R_ISFINITE(rCu_sc[row + 1]) ? rCu_sc[row + 1] : R_NAN;
            for (int j = 2; j < N_v - 1; j++) {
                real sprev = Su_int[row + j - 1];
                real fprev = fuG[row + j - 1] + fuL[row + j - 1];
                real fcur  = fuG[row + j]     + fuL[row + j];
                if (R_ISFINITE(sprev) && R_ISFINITE(fprev) && R_ISFINITE(fcur)) {
                    Su_int[row + j] = sprev + R_C(0.5) * dv * (fprev + fcur);
                } else if (!R_ISFINITE(sprev) && R_ISFINITE(rCu_sc[row + j])) {
                    Su_int[row + j] = rCu_sc[row + j];
                }
            }
        }

        size_t est = (size_t)n_rows * (size_t)N_v;
        DoubleVec bu_diff_all, bv_diff_all, bu_diff_core, bv_diff_core;
        DoubleVec bu_int_all, bv_int_all, bu_int_ext, bv_int_ext, bu_int_core, bv_int_core;
        dvec_init(&bu_diff_all, est); dvec_init(&bv_diff_all, est);
        dvec_init(&bu_diff_core, est / 4); dvec_init(&bv_diff_core, est / 4);
        dvec_init(&bu_int_all, est); dvec_init(&bv_int_all, est);
        dvec_init(&bu_int_ext, est / 2); dvec_init(&bv_int_ext, est / 2);
        dvec_init(&bu_int_core, est / 4); dvec_init(&bv_int_core, est / 4);

        const real fl_reg = R_C(1e-6);
        for (int i = 2; i < n_rows - 2; i++) {
            size_t row = (size_t)i * N_v;
            real fbi_su2 = fb_arr[i] * su2[i];
            for (int j = 2; j < N_v - 2; j++) {
                size_t idx = row + j;
                real rc_i = r_safe[idx], K_i = K_g[idx];
                real lv = d_u_rCv_sc[idx], gv = fvG[idx], lv2 = fvL[idx];
                real lu = d_v_rCu_sc[idx], gu = fuG[idx], lu2 = fuL[idx];
                if (R_ISFINITE(lv) && R_ISFINITE(gv) && R_ISFINITE(lv2) &&
                    R_ISFINITE(lu) && R_ISFINITE(gu) && R_ISFINITE(lu2)) {
                    real dv_d = R_FABS(lv) + R_FABS(gv) + R_FABS(lv2) + fl_reg;
                    real du_d = R_FABS(lu) + R_FABS(gu) + R_FABS(lu2) + fl_reg;
                    double bv_c = (double)(R_FABS(lv - (gv + lv2)) / dv_d);
                    double bu_c = (double)(R_FABS(lu - (gu + lu2)) / du_d);
                    dvec_push(&bv_diff_all, bv_c); dvec_push(&bu_diff_all, bu_c);
                    if (rc_i < R_C(2.0)) { dvec_push(&bv_diff_core, bv_c); dvec_push(&bu_diff_core, bu_c); }
                }
                real sv_i = R_FABS(r_vv[idx]) + R_FABS(R_C(2.0) * s_v[idx] * r_v[idx])
                          + R_FABS(rc_i * Ge_g[idx] * p_v[idx] * p_v[idx])
                          + R_FABS(F_H_arr[j] / rc_i) + R_FABS(Sv_int[idx] / rc_i) + fl_reg;
                real Cv_c = (rCv[idx] - Sv_int[idx]) / rc_i;
                if (R_ISFINITE(Cv_c) && R_ISFINITE(sv_i)) {
                    double nv = (double)(R_FABS(Cv_c) / sv_i);
                    dvec_push(&bv_int_all, nv);
                    if (rc_i > R_C(3.0) && K_i < R_C(1e-2)) dvec_push(&bv_int_ext, nv);
                    if (rc_i < R_C(2.0)) dvec_push(&bv_int_core, nv);
                }
                real su_i = R_FABS(r_uu_sc[idx]) + R_FABS(R_C(2.0) * s_u_sc[idx] * r_u_sc[idx])
                          + R_FABS(rc_i * Ge_g[idx] * p_u_sc[idx] * p_u_sc[idx])
                          + R_FABS(fbi_su2 / rc_i) + R_FABS(Su_int[idx] / rc_i) + fl_reg;
                real Cu_c = (rCu_sc[idx] - Su_int[idx]) / rc_i;
                if (R_ISFINITE(Cu_c) && R_ISFINITE(su_i)) {
                    double nu = (double)(R_FABS(Cu_c) / su_i);
                    dvec_push(&bu_int_all, nu);
                    if (rc_i > R_C(3.0) && K_i < R_C(1e-2)) dvec_push(&bu_int_ext, nu);
                    if (rc_i < R_C(2.0)) dvec_push(&bu_int_core, nu);
                }
            }
        }
        n_diff_all = bu_diff_all.len;
        n_diff_core = bu_diff_core.len;
        n_int_all = bu_int_all.len;
        n_int_ext = bu_int_ext.len;
        n_int_core = bu_int_core.len;
        m_bu_da = dvec_percentile(&bu_diff_all, 50.0);
        p25_bu_da = dvec_percentile(&bu_diff_all, 25.0);
        p75_bu_da = dvec_percentile(&bu_diff_all, 75.0);
        p95_bu_da = dvec_percentile(&bu_diff_all, 95.0);
        m_bv_da = dvec_percentile(&bv_diff_all, 50.0);
        if (diag_flag && bu_diff_all.len > 0) {
            size_t cnt = 0;
            for (size_t k = 0; k < bu_diff_all.len; k++) if (bu_diff_all.data[k] <= 1e-6) cnt++;
            bu_da_frac_le_1e6 = (double)cnt / (double)bu_diff_all.len;
        }
        if (diag_flag && bu_int_all.len > 0) {
            size_t cnt = 0;
            for (size_t k = 0; k < bu_int_all.len; k++) if (bu_int_all.data[k] <= 1e-6) cnt++;
            bu_ia_frac_le_1e6 = (double)cnt / (double)bu_int_all.len;
        }
        m_bu_dc = dvec_percentile(&bu_diff_core, 50.0);
        m_bv_dc = dvec_percentile(&bv_diff_core, 50.0);
        p95_bu_dc = dvec_percentile(&bu_diff_core, 95.0);
        p95_bv_dc = dvec_percentile(&bv_diff_core, 95.0);
        m_bu_ia = dvec_percentile(&bu_int_all, 50.0);
        p25_bu_ia = dvec_percentile(&bu_int_all, 25.0);
        p75_bu_ia = dvec_percentile(&bu_int_all, 75.0);
        p95_bu_ia = dvec_percentile(&bu_int_all, 95.0);
        m_bv_ia = dvec_percentile(&bv_int_all, 50.0);
        m_bu_ie = dvec_percentile(&bu_int_ext, 50.0);
        m_bv_ie = dvec_percentile(&bv_int_ext, 50.0);
        m_bu_ic = dvec_percentile(&bu_int_core, 50.0);
        m_bv_ic = dvec_percentile(&bv_int_core, 50.0);
        p95_bu_ic = dvec_percentile(&bu_int_core, 95.0);
        p95_bv_ic = dvec_percentile(&bv_int_core, 95.0);

        dvec_free(&bu_diff_all); dvec_free(&bv_diff_all);
        dvec_free(&bu_diff_core); dvec_free(&bv_diff_core);
        dvec_free(&bu_int_all); dvec_free(&bv_int_all);
        dvec_free(&bu_int_ext); dvec_free(&bv_int_ext);
        dvec_free(&bu_int_core); dvec_free(&bv_int_core);
        free(su2); free(r_v); free(r_vv); free(s_v); free(p_v);
        free(r_u_sc); free(r_uu_sc); free(s_u_sc); free(p_u_sc);
        free(r_safe); free(K_g); free(Ge_g); free(rCv); free(rCu_sc);
        free(d_v_rCu_sc); free(d_u_rCv_sc);
        free(fvG); free(fvL); free(fuG); free(fuL);
        free(Sv_int); free(Su_int);
    } else {
        free(r_arr); free(s_arr); free(p_arr);
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double elapsed = (double)(ts1.tv_sec - ts0.tv_sec) + 1e-9 * (double)(ts1.tv_nsec - ts0.tv_nsec);

    char b[128];
    printf("{\n");
    printf("  \"N_v\": %d,\n", N_v);
    fmt_real(b, sizeof(b), du_t); printf("  \"du_tilde_0_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), dv);   printf("  \"dv_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), du_t / dv); printf("  \"ratio_du_dv_str\": \"%s\",\n", b);
    printf("  \"rows_taken\": %d,\n", n_rows);
    printf("  \"tol\": %.17g,\n", (double)tol_l);
    printf("  \"u_rule\": %d,\n", u_rule);
    printf("  \"precision\": \"%s\",\n", PREC_NAME);
    fmt_real(b, sizeof(b), u_phys[n_rows - 1]); printf("  \"u_phys_end_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), c_arr[n_rows - 1]);  printf("  \"c_end_str\": \"%s\",\n", b);
    (void)c_max_idx;
    printf("  \"sizeof_real\": %zu,\n", sizeof(real));
    printf("  \"mant_dig\": %d,\n", PREC_MANT_DIG);
    printf("  \"max_picard_it\": %d,\n", max_picard_it);
    printf("  \"unconverged_cells\": %d,\n", unconverged_cells);
    printf("  \"max_picard_err\": %.17e,\n", max_picard_err);
    printf("  \"substep_triggers\": %d,\n", substep_triggers);
    fmt_real(b, sizeof(b), r_min);        printf("  \"r_min_grid_str\": \"%s\",\n", b);
    printf("  \"r_min_grid\": %.17g,\n", (double)r_min);
    printf("  \"i_min\": %d, \"j_min\": %d,\n", i_min, j_min);
    printf("  \"rmin_spline_ok\": %s, \"rmin_spline_iters\": %d,\n", rmin_ok ? "true" : "false", rmin_iters);
    fmt_real(b, sizeof(b), r_min_spline); printf("  \"r_min_spline_str\": \"%s\",\n", b);
    printf("  \"r_min_spline\": %.17g,\n", (double)r_min_spline);
    fmt_real(b, sizeof(b), u_star);       printf("  \"u_tilde_star_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), v_star);       printf("  \"v_star_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), r_core_end);   printf("  \"r_core_end_str\": \"%s\",\n", b);
    printf("  \"r_core_end\": %.17g,\n", (double)r_core_end);
    fmt_real(b, sizeof(b), m_core_end);   printf("  \"m_core_end_str\": \"%s\",\n", b);
    printf("  \"m_core_end\": %.17g,\n", (double)m_core_end);
    fmt_real(b, sizeof(b), K_core_end);   printf("  \"K_core_end_str\": \"%s\",\n", b);
    printf("  \"K_core_end\": %.17g,\n", (double)K_core_end);
    printf("  \"ok_u79\": %s,\n", ok_u79 ? "true" : "false");
    fmt_real(b, sizeof(b), r_u79); printf("  \"r_core_u79_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), m_u79); printf("  \"m_core_u79_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), K_u79); printf("  \"K_core_u79_str\": \"%s\",\n", b);
    printf("  \"ok_u795\": %s,\n", ok_u795 ? "true" : "false");
    fmt_real(b, sizeof(b), r_u795); printf("  \"r_core_u795_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), m_u795); printf("  \"m_core_u795_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), K_u795); printf("  \"K_core_u795_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), u_phys_star);   printf("  \"u_phys_star_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), u_phys_at_u79); printf("  \"u_phys_at_u79_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), c_at_u79);      printf("  \"c_at_u79_str\": \"%s\",\n", b);
    printf("  \"ok_up80\": %s,\n", ok_up80 ? "true" : "false");
    fmt_real(b, sizeof(b), r_up80); printf("  \"r_core_up80_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), m_up80); printf("  \"m_core_up80_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), K_up80); printf("  \"K_core_up80_str\": \"%s\",\n", b);
    printf("  \"ok_up82\": %s,\n", ok_up82 ? "true" : "false");
    fmt_real(b, sizeof(b), r_up82); printf("  \"r_core_up82_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), m_up82); printf("  \"m_core_up82_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), K_up82); printf("  \"K_core_up82_str\": \"%s\",\n", b);
    printf("  \"ok_up84\": %s,\n", ok_up84 ? "true" : "false");
    fmt_real(b, sizeof(b), r_up84); printf("  \"r_core_up84_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), m_up84); printf("  \"m_core_up84_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), K_up84); printf("  \"K_core_up84_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), K_max);        printf("  \"K_max_str\": \"%s\",\n", b);
    printf("  \"K_max\": %.17g,\n", (double)K_max);
    fmt_real(b, sizeof(b), E_rad_exact);  printf("  \"E_rad_exact_str\": \"%s\",\n", b);
    fmt_real(b, sizeof(b), A_back);       printf("  \"A_back_str\": \"%s\",\n", b);
    if (!skip_bianchi) {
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
        printf("  \"n_diff_all\": %zu, \"n_diff_core\": %zu, \"n_int_all\": %zu, \"n_int_ext\": %zu, \"n_int_core\": %zu,\n",
               n_diff_all, n_diff_core, n_int_all, n_int_ext, n_int_core);
        printf("  \"B_u_diff_cov_all_p25\": %.17e, \"B_u_diff_cov_all_p75\": %.17e, \"B_u_diff_cov_all_p95\": %.17e,\n",
               p25_bu_da, p75_bu_da, p95_bu_da);
        printf("  \"B_u_int_cov_all_p25\": %.17e, \"B_u_int_cov_all_p75\": %.17e, \"B_u_int_cov_all_p95\": %.17e,\n",
               p25_bu_ia, p75_bu_ia, p95_bu_ia);
        if (diag_flag) {
            printf("  \"bu_da_frac_le_1e6\": %.10f, \"bu_ia_frac_le_1e6\": %.10f,\n",
                   bu_da_frac_le_1e6, bu_ia_frac_le_1e6);
        }
    }
    printf("  \"crashed\": %s,\n", crashed ? "true" : "false");
    printf("  \"elapsed_s\": %.6f\n", elapsed);
    printf("}\n");

    free(v_arr); free(F_H_arr); free(u_phys); free(du_exact); free(c_arr); free(fb_arr);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <N_v> <du_tilde_0> <max_rows> [tol] [skip_bianchi] [u_rule] [diag]\n", argv[0]);
        return 1;
    }
    int N_v = atoi(argv[1]);
    real du_t = R_STRTO(argv[2]);
    int max_rows = atoi(argv[3]);
    real tol_l = (argc >= 5) ? R_STRTO(argv[4]) :
#ifdef USE_FLOAT128
        R_C(1e-30);
#else
        R_C(1e-17);
#endif
    int skip_bianchi = (argc >= 6) ? atoi(argv[5]) : 0;
    int u_rule = (argc >= 7) ? atoi(argv[6]) : 2;
    int diag_flag = (argc >= 8) ? atoi(argv[7]) : 0;
    run_solver(N_v, du_t, max_rows, tol_l, skip_bianchi, u_rule, diag_flag);
    return 0;
}
