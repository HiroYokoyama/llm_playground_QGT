#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <omp.h>

#if defined(USE_QUAD) && USE_QUAD == 1
#include <quadmath.h>
typedef __float128 real;
#define R(x) (x##Q)
#define RFABS(x) fabsq(x)
#define RSQRT(x) sqrtq(x)
#define REXP(x) expq(x)
#define RLOG(x) logq(x)
#define RCOSH(x) coshq(x)
#define RTANH(x) tanhq(x)
#define RMAX(a, b) ((a) > (b) ? (a) : (b))
#define RMIN(a, b) ((a) < (b) ? (a) : (b))
#define R_EPS 1.0e-32Q
#define PREC_NAME "f128"
static void fmt_real(char *buf, size_t n, real x, int digits) {
    char fmt[32];
    snprintf(fmt, sizeof(fmt), "%%.%dQg", digits);
    quadmath_snprintf(buf, n, fmt, x);
}
static double to_double(real x) { return (double)x; }
#else
typedef long double real;
#define R(x) (x##L)
#define RFABS(x) fabsl(x)
#define RSQRT(x) sqrtl(x)
#define REXP(x) expl(x)
#define RLOG(x) logl(x)
#define RCOSH(x) coshl(x)
#define RTANH(x) tanhl(x)
#define RMAX(a, b) ((a) > (b) ? (a) : (b))
#define RMIN(a, b) ((a) < (b) ? (a) : (b))
#define R_EPS 1.0e-18L
#define PREC_NAME "ld80"
static void fmt_real(char *buf, size_t n, real x, int digits) {
    char fmt[32];
    snprintf(fmt, sizeof(fmt), "%%.%dLg", digits);
    snprintf(buf, n, fmt, x);
}
static double to_double(real x) { return (double)x; }
#endif

/* ============================================================================
 * Hayward-NED regular black hole metric & source functions (OpenMP wavefront)
 *   M(r) = M0 * r^3 / (r^3 + g^3),   g^3 = 2 * M0 * ell^2
 *   f(r) = 1 - 2 * M(r) / r
 *   8*pi*r^2 * rho_NED   = 2 * M'(r)
 *   8*pi*r^2 * p_perp    = -r * M''(r)
 * ============================================================================ */
typedef struct {
    real M0;
    real ell;
    real g3;
    real amp_in;
    real amp_out;
    real v_pulse;
    real u_pulse;
    real width;
    real c_mod;
    int lagged;
} Params;

static inline real hayward_M(real r, const Params *p) {
    real r3 = r * r * r;
    return (p->M0 * r3) / (r3 + p->g3);
}

static inline real hayward_Mp(real r, const Params *p) {
    real r2 = r * r;
    real r3 = r2 * r;
    real d = r3 + p->g3;
    return (R(3.0) * p->M0 * p->g3 * r2) / (d * d);
}

static inline real hayward_Mpp(real r, const Params *p) {
    real r3 = r * r * r;
    real d = r3 + p->g3;
    return (R(6.0) * p->M0 * p->g3 * r * (p->g3 - R(2.0) * r3)) / (d * d * d);
}

static inline real hayward_f(real r, const Params *p) {
    return R(1.0) - R(2.0) * hayward_M(r, p) / r;
}

static inline real hayward_fp(real r, const Params *p) {
    return R(2.0) * hayward_M(r, p) / (r * r) - R(2.0) * hayward_Mp(r, p) / r;
}

static inline real four_pi_r2_Tuu(real u, const Params *p) {
    if (p->amp_out == R(0.0)) return R(0.0);
    real z = (u - p->u_pulse) / p->width;
    real ch = RCOSH(z);
    return p->amp_out / (ch * ch);
}

static inline real four_pi_r2_Tvv(real v, const Params *p) {
    if (p->amp_in == R(0.0)) return R(0.0);
    real z = (v - p->v_pulse) / p->width;
    real ch = RCOSH(z);
    return p->amp_in / (ch * ch);
}

static inline real c_target_fn(real u, real v, const Params *p) {
    if (p->c_mod == R(0.0)) return R(0.0);
    real s1 = R(1.0) + p->c_mod * (R(0.6) * u + R(0.4) * v + R(0.25) * u * v);
    return RLOG(s1);
}

static void find_horizons(const Params *p, real *r_minus, real *r_plus) {
    if (p->ell == R(0.0)) {
        *r_minus = R(0.0);
        *r_plus = R(2.0) * p->M0;
        return;
    }
    real lo = R(1.0e-6), hi = R(0.8) * p->M0;
    for (int it = 0; it < 160; ++it) {
        real mid = R(0.5) * (lo + hi);
        if (hayward_f(mid, p) > R(0.0)) lo = mid;
        else hi = mid;
    }
    *r_minus = R(0.5) * (lo + hi);

    lo = R(0.8) * p->M0; hi = R(2.5) * p->M0;
    for (int it = 0; it < 160; ++it) {
        real mid = R(0.5) * (lo + hi);
        if (hayward_f(mid, p) < R(0.0)) lo = mid;
        else hi = mid;
    }
    *r_plus = R(0.5) * (lo + hi);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static inline void pde_rhs(real r, real sig, real ru, real rv, const Params *p,
                           real *r_uv, real *sig_uv) {
    real e2s = REXP(R(2.0) * sig);
    real r2 = r * r;
    real Mp = hayward_Mp(r, p);
    real Mpp = hayward_Mpp(r, p);
    *r_uv = -(ru * rv) / r - (e2s / (R(4.0) * r)) * (R(1.0) - R(2.0) * Mp);
    *sig_uv = (ru * rv) / r2 + (e2s / (R(4.0) * r2)) * (R(1.0) - R(2.0) * Mp + r * Mpp);
}

typedef struct {
    int Nv;
    int Nu;
    double p50;
    double p75;
    double p95;
    double pmax;
    double int_all_Bu;
    double int_all_Bv;
    double bv_p50;
    double bv_p75;
    double bv_p95;
    double bv_pmax;
    real r_end;
    real sig_end;
    real m_end;
    real K_max;
    real C2_max;
    real R_max;
    double wall_sec;
    int n_threads;
} RunResult;

static RunResult run_solver(int Nv, real Umax, real Vmax, const Params *p) {
    double t0 = omp_get_wtime();
    int Nu = Nv;
    real hu = Umax / (real)Nu;
    real hv = Vmax / (real)Nv;
    real huhv = hu * hv;
    real inv_hu = R(1.0) / hu;
    real inv_hv = R(1.0) / hv;
    size_t stride = (size_t)(Nv + 1);
    size_t total = (size_t)(Nu + 1) * stride;

    real *r_grid = (real *)malloc(total * sizeof(real));
    real *s_grid = (real *)malloc(total * sizeof(real));
    if (!r_grid || !s_grid) {
        fprintf(stderr, "Allocation failed for Nv=%d\n", Nv);
        exit(1);
    }

    real r_minus, r_plus;
    find_horizons(p, &r_minus, &r_plus);
    real r0 = R(1.50) * p->M0;
    if (r0 >= r_plus) r0 = R(0.75) * r_plus;

    r_grid[0] = r0;
    s_grid[0] = R(0.5) * RLOG(-hayward_f(r0, p)) + R(0.5) * c_target_fn(R(0.0), R(0.0), p);

    /* Initial data along u = 0 */
    {
        real r = r0;
        real rv = R(0.5) * hayward_f(r0, p);
        for (int j = 0; j < Nv; ++j) {
            real v = (real)j * hv;
            int ns = 2;
            real dh = hv / (real)ns;
            for (int s = 0; s < ns; ++s) {
                real vs = v + (real)s * dh;
                real vm = vs + R(0.5) * dh;
                real ve = vs + dh;

                real sv1 = R(0.5) * (hayward_fp(r, p) / hayward_f(r, p)) * rv;
                real kr1 = rv;
                real krv1 = R(2.0) * sv1 * rv - four_pi_r2_Tvv(vs, p) / r;

                real r2 = r + R(0.5) * dh * kr1;
                real rv2 = rv + R(0.5) * dh * krv1;
                real sv2 = R(0.5) * (hayward_fp(r2, p) / hayward_f(r2, p)) * rv2;
                real kr2 = rv2;
                real krv2 = R(2.0) * sv2 * rv2 - four_pi_r2_Tvv(vm, p) / r2;

                real r3 = r + R(0.5) * dh * kr2;
                real rv3 = rv + R(0.5) * dh * krv2;
                real sv3 = R(0.5) * (hayward_fp(r3, p) / hayward_f(r3, p)) * rv3;
                real kr3 = rv3;
                real krv3 = R(2.0) * sv3 * rv3 - four_pi_r2_Tvv(vm, p) / r3;

                real r4 = r + dh * kr3;
                real rv4 = rv + dh * krv3;
                real sv4 = R(0.5) * (hayward_fp(r4, p) / hayward_f(r4, p)) * rv4;
                real kr4 = rv4;
                real krv4 = R(2.0) * sv4 * rv4 - four_pi_r2_Tvv(ve, p) / r4;

                r += (dh / R(6.0)) * (kr1 + R(2.0) * kr2 + R(2.0) * kr3 + kr4);
                rv += (dh / R(6.0)) * (krv1 + R(2.0) * krv2 + R(2.0) * krv3 + krv4);
            }
            r_grid[j + 1] = r;
            s_grid[j + 1] = R(0.5) * RLOG(-hayward_f(r, p)) + R(0.5) * c_target_fn(R(0.0), (real)(j + 1) * hv, p);
        }
    }

    /* Initial data along v = 0 */
    {
        real r = r0;
        real ru = R(0.5) * hayward_f(r0, p);
        for (int i = 0; i < Nu; ++i) {
            real u = (real)i * hu;
            int ns = 2;
            real dh = hu / (real)ns;
            for (int s = 0; s < ns; ++s) {
                real us = u + (real)s * dh;
                real um = us + R(0.5) * dh;
                real ue = us + dh;

                real su1 = R(0.5) * (hayward_fp(r, p) / hayward_f(r, p)) * ru;
                real kr1 = ru;
                real kru1 = R(2.0) * su1 * ru - four_pi_r2_Tuu(us, p) / r;

                real r2 = r + R(0.5) * dh * kr1;
                real ru2 = ru + R(0.5) * dh * kru1;
                real su2 = R(0.5) * (hayward_fp(r2, p) / hayward_f(r2, p)) * ru2;
                real kr2 = ru2;
                real kru2 = R(2.0) * su2 * ru2 - four_pi_r2_Tuu(um, p) / r2;

                real r3 = r + R(0.5) * dh * kr2;
                real ru3 = ru + R(0.5) * dh * kru2;
                real su3 = R(0.5) * (hayward_fp(r3, p) / hayward_f(r3, p)) * ru3;
                real kr3 = ru3;
                real kru3 = R(2.0) * su3 * ru3 - four_pi_r2_Tuu(um, p) / r3;

                real r4 = r + dh * kr3;
                real ru4 = ru + dh * kru3;
                real su4 = R(0.5) * (hayward_fp(r4, p) / hayward_f(r4, p)) * ru4;
                real kr4 = ru4;
                real kru4 = R(2.0) * su4 * ru4 - four_pi_r2_Tuu(ue, p) / r4;

                r += (dh / R(6.0)) * (kr1 + R(2.0) * kr2 + R(2.0) * kr3 + kr4);
                ru += (dh / R(6.0)) * (kru1 + R(2.0) * kru2 + R(2.0) * kru3 + kru4);
            }
            r_grid[(size_t)(i + 1) * stride] = r;
            s_grid[(size_t)(i + 1) * stride] = R(0.5) * RLOG(-hayward_f(r, p)) + R(0.5) * c_target_fn((real)(i + 1) * hu, R(0.0), p);
        }
    }

    int n_threads = 1;
    int max_diag = (Nu - 1) + (Nv - 1);

    /* OpenMP anti-diagonal wavefront evolution:
     * Cell (i, j) depends on (i, j), (i+1, j), (i, j+1) and writes (i+1, j+1).
     * All cells with constant d = i + j are strictly independent. */
    #pragma omp parallel
    {
        #pragma omp single
        n_threads = omp_get_num_threads();

        for (int d = 0; d <= max_diag; ++d) {
            int i_min = (d - (Nv - 1) > 0) ? (d - (Nv - 1)) : 0;
            int i_max = (d < Nu - 1) ? d : (Nu - 1);

            #pragma omp for schedule(static)
            for (int i = i_min; i <= i_max; ++i) {
                int j = d - i;
                real u_i = (real)i * hu;
                real u_mid = u_i + R(0.5) * hu;
                real u_ct = p->lagged ? u_i : u_mid;
                real v_j = (real)j * hv;
                real v_mid = v_j + R(0.5) * hv;

                size_t idxS = (size_t)i * stride + (size_t)j;
                size_t idxW = idxS + stride;
                size_t idxE = idxS + 1;
                size_t idxN = idxW + 1;

                real rS = r_grid[idxS], rW = r_grid[idxW], rE = r_grid[idxE];
                real sS = s_grid[idxS], sW = s_grid[idxW], sE = s_grid[idxE];

                real rN = rW + rE - rS;
                real sN = sW + sE - sS;

                real ct_uv = R(0.0);
                real ct_val = R(0.0);
                if (p->c_mod != R(0.0)) {
                    real A = R(1.0) + p->c_mod * (R(0.6) * u_ct + R(0.4) * v_mid + R(0.25) * u_ct * v_mid);
                    real Au = p->c_mod * (R(0.6) + R(0.25) * v_mid);
                    real Av = p->c_mod * (R(0.4) + R(0.25) * u_ct);
                    real Auv = p->c_mod * R(0.25);
                    ct_uv = R(0.5) * (Auv / A - (Au * Av) / (A * A));
                    ct_val = R(0.5) * RLOG(A);
                }

                real base_r = rW + rE - rS;
                real base_s = sW + sE - sS;
                real tol = R_EPS * R(10.0);

                for (int it = 0; it < 20; ++it) {
                    real r_bar = R(0.25) * (rS + rW + rE + rN);
                    real s_bar = R(0.25) * (sS + sW + sE + sN) - ct_val;
                    real ru_bar = R(0.5) * ((rW - rS) + (rN - rE)) * inv_hu;
                    real rv_bar = R(0.5) * ((rE - rS) + (rN - rW)) * inv_hv;

                    real r_uv, s_uv;
                    pde_rhs(r_bar, s_bar, ru_bar, rv_bar, p, &r_uv, &s_uv);

                    real rN_new = base_r + huhv * r_uv;
                    real sN_new = base_s + huhv * (s_uv + ct_uv);

                    real diff = RMAX(RFABS(rN_new - rN), RFABS(sN_new - sN));
                    rN = rN_new;
                    sN = sN_new;
                    if (diff < tol) break;
                }
                r_grid[idxN] = rN;
                s_grid[idxN] = sN;
            }
        }
    }

    size_t n_int = (size_t)(Nu - 1) * (size_t)(Nv - 1);
    double *bu_arr = (double *)malloc(n_int * sizeof(double));
    double *bv_arr = (double *)malloc(n_int * sizeof(double));
    double sum_bu = 0.0, sum_bv = 0.0;
    double K_max_d = 0.0, C2_max_d = 0.0, R_max_d = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:sum_bu,sum_bv) reduction(max:K_max_d,C2_max_d,R_max_d)
    for (int i = 1; i < Nu; ++i) {
        real u = (real)i * hu;
        real Tuu_term = four_pi_r2_Tuu(u, p);
        size_t row_off = (size_t)(i - 1) * (size_t)(Nv - 1);
        for (int j = 1; j < Nv; ++j) {
            real v = (real)j * hv;
            real Tvv_term = four_pi_r2_Tvv(v, p);

            size_t c  = (size_t)i * stride + (size_t)j;
            size_t up = c + stride;
            size_t um = c - stride;
            size_t vp = c + 1;
            size_t vm = c - 1;

            real rc = r_grid[c];
            real ru = (r_grid[up] - r_grid[um]) / (R(2.0) * hu);
            real rv = (r_grid[vp] - r_grid[vm]) / (R(2.0) * hv);
            real ruu = (r_grid[up] - R(2.0) * rc + r_grid[um]) / (hu * hu);
            real rvv = (r_grid[vp] - R(2.0) * rc + r_grid[vm]) / (hv * hv);

            real sc = s_grid[c] - R(0.5) * c_target_fn(u, v, p);
            real su = (s_grid[up] - s_grid[um]) / (R(2.0) * hu)
                      - R(0.5) * (c_target_fn(u + hu, v, p) - c_target_fn(u - hu, v, p)) / (R(2.0) * hu);
            real sv = (s_grid[vp] - s_grid[vm]) / (R(2.0) * hv)
                      - R(0.5) * (c_target_fn(u, v + hv, p) - c_target_fn(u, v - hv, p)) / (R(2.0) * hv);

            real Bu = RFABS(ruu - R(2.0) * su * ru + Tuu_term / rc);
            real Bv = RFABS(rvv - R(2.0) * sv * rv + Tvv_term / rc);

            double dbu = to_double(Bu);
            double dbv = to_double(Bv);
            bu_arr[row_off + (size_t)(j - 1)] = dbu;
            bv_arr[row_off + (size_t)(j - 1)] = dbv;
            sum_bu += dbu;
            sum_bv += dbv;

            real r_uv, s_uv;
            pde_rhs(rc, sc, ru, rv, p, &r_uv, &s_uv);
            real em2s = REXP(-R(2.0) * sc);
            real r2 = rc * rc;
            real R_val = R(8.0) * em2s * (s_uv + R(2.0) * r_uv / rc + (ru * rv) / r2) + R(2.0) / r2;
            real psi_term = R(4.0) * em2s * (s_uv - r_uv / rc) + (R(1.0) + R(4.0) * em2s * ru * rv) / r2;
            real C2_val = (R(4.0) / R(3.0)) * psi_term * psi_term;
            real R_tt = R(4.0) * em2s * (s_uv + r_uv / rc);
            real R_thth = R(4.0) * em2s * r_uv / rc + (R(1.0) + R(4.0) * em2s * ru * rv) / r2;
            real RabRab = R(2.0) * R_tt * R_tt + R(2.0) * R_thth * R_thth
                          + R(8.0) * em2s * em2s * (R(2.0) * Tuu_term / r2) * (R(2.0) * Tvv_term / r2);
            real K_val = C2_val + R(2.0) * RabRab - (R(1.0) / R(3.0)) * R_val * R_val;

            double dk = to_double(K_val);
            double dc2 = to_double(C2_val);
            double dR = to_double(RFABS(R_val));
            if (dk > K_max_d) K_max_d = dk;
            if (dc2 > C2_max_d) C2_max_d = dc2;
            if (dR > R_max_d) R_max_d = dR;
        }
    }

    qsort(bu_arr, n_int, sizeof(double), cmp_double);
    qsort(bv_arr, n_int, sizeof(double), cmp_double);

    RunResult res;
    res.Nv = Nv;
    res.Nu = Nu;
    res.p50 = bu_arr[(size_t)(0.50 * (n_int - 1))];
    res.p75 = bu_arr[(size_t)(0.75 * (n_int - 1))];
    res.p95 = bu_arr[(size_t)(0.95 * (n_int - 1))];
    res.pmax = bu_arr[n_int - 1];
    res.bv_p50 = bv_arr[(size_t)(0.50 * (n_int - 1))];
    res.bv_p75 = bv_arr[(size_t)(0.75 * (n_int - 1))];
    res.bv_p95 = bv_arr[(size_t)(0.95 * (n_int - 1))];
    res.bv_pmax = bv_arr[n_int - 1];
    res.int_all_Bu = sum_bu / (double)n_int;
    res.int_all_Bv = sum_bv / (double)n_int;

    size_t end_idx = (size_t)Nu * stride + (size_t)Nv;
    res.r_end = r_grid[end_idx];
    res.sig_end = s_grid[end_idx] - R(0.5) * c_target_fn(Umax, Vmax, p);

    real ru_e = (r_grid[end_idx] - r_grid[end_idx - stride]) / hu;
    real rv_e = (r_grid[end_idx] - r_grid[end_idx - 1]) / hv;
    res.m_end = R(0.5) * res.r_end * (R(1.0) + R(4.0) * REXP(-R(2.0) * res.sig_end) * ru_e * rv_e);
    res.K_max = (real)K_max_d;
    res.C2_max = (real)C2_max_d;
    res.R_max = (real)R_max_d;
    res.n_threads = n_threads;

    free(bu_arr);
    free(bv_arr);
    free(r_grid);
    free(s_grid);

    res.wall_sec = omp_get_wtime() - t0;
    return res;
}

int main(int argc, char **argv) {
    int mode = 0;
    if (argc > 1 && strcmp(argv[1], "lagged") == 0) mode = 1;

    Params p;
    p.M0 = R(1.0);
    p.ell = R(0.25);
    p.g3 = R(2.0) * p.M0 * p.ell * p.ell; /* 0.125 */
    p.amp_in = R(0.0);
    p.amp_out = R(0.0);
    p.v_pulse = R(0.6);
    p.u_pulse = R(0.6);
    p.width = R(0.18);
    p.c_mod = R(0.35);
    p.lagged = mode;

    real Umax = R(1.2), Vmax = R(1.2);
    int nvs[5] = {400, 800, 1200, 1600, 2400};

    char outname[128];
    snprintf(outname, sizeof(outname), "results_%s_%s_omp.csv", PREC_NAME, mode ? "lagged" : "lagfree");
    FILE *fp = fopen(outname, "w");
    fprintf(fp, "prec,mode,threads,Nv,p50,p75,p95,pmax,int_all_Bu,bv_p50,bv_p75,bv_p95,bv_pmax,int_all_Bv,r_end,sig_end,m_end,K_max,C2_max,R_max,wall_sec\n");

    char rbuf[64], sbuf[64], mbuf[64], kbuf[64], cbuf[64], Rbuf[64];
    for (int k = 0; k < 5; ++k) {
        RunResult res = run_solver(nvs[k], Umax, Vmax, &p);

        fmt_real(rbuf, sizeof(rbuf), res.r_end, 22);
        fmt_real(sbuf, sizeof(sbuf), res.sig_end, 22);
        fmt_real(mbuf, sizeof(mbuf), res.m_end, 22);
        fmt_real(kbuf, sizeof(kbuf), res.K_max, 18);
        fmt_real(cbuf, sizeof(cbuf), res.C2_max, 18);
        fmt_real(Rbuf, sizeof(Rbuf), res.R_max, 18);

        fprintf(fp, "%s,%s,%d,%d,%.15e,%.15e,%.15e,%.15e,%.15e,%.15e,%.15e,%.15e,%.15e,%.15e,%s,%s,%s,%s,%s,%s,%.3f\n",
                PREC_NAME, mode ? "lagged" : "lagfree", res.n_threads, res.Nv,
                res.p50, res.p75, res.p95, res.pmax, res.int_all_Bu,
                res.bv_p50, res.bv_p75, res.bv_p95, res.bv_pmax, res.int_all_Bv,
                rbuf, sbuf, mbuf, kbuf, cbuf, Rbuf, res.wall_sec);
        fflush(fp);

        printf("[%s|%s|T=%d] Nv=%4d p50=%.3e p75=%.3e p95=%.3e pmax=%.3e IntAllBu=%.3e r_end=%.18g (%.2fs)\n",
               PREC_NAME, mode ? "lagged" : "lagfree", res.n_threads, res.Nv,
               res.p50, res.p75, res.p95, res.pmax, res.int_all_Bu, to_double(res.r_end), res.wall_sec);
        fflush(stdout);
    }
    fclose(fp);
    return 0;
}
