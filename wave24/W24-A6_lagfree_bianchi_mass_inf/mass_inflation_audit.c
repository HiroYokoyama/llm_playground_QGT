#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

typedef long double real;
#define R(x) (x##L)
#define RFABS(x) fabsl(x)
#define RSQRT(x) sqrtl(x)
#define REXP(x) expl(x)
#define RLOG(x) logl(x)
#define RCOSH(x) coshl(x)
#define RMAX(a, b) ((a) > (b) ? (a) : (b))
#define RMIN(a, b) ((a) < (b) ? (a) : (b))
#define R_EPS 1.0e-18L

typedef struct {
    const char *label;
    real M0;
    real ell;
    real g3;
    real amp_in;
    real amp_out;
    real v_pulse;
    real u_pulse;
    real width;
} CaseParams;

static inline real hayward_M(real r, const CaseParams *p) {
    if (p->ell == R(0.0)) return p->M0;
    real r3 = r * r * r;
    return (p->M0 * r3) / (r3 + p->g3);
}

static inline real hayward_Mp(real r, const CaseParams *p) {
    if (p->ell == R(0.0)) return R(0.0);
    real r2 = r * r;
    real r3 = r2 * r;
    real d = r3 + p->g3;
    return (R(3.0) * p->M0 * p->g3 * r2) / (d * d);
}

static inline real hayward_Mpp(real r, const CaseParams *p) {
    if (p->ell == R(0.0)) return R(0.0);
    real r3 = r * r * r;
    real d = r3 + p->g3;
    return (R(6.0) * p->M0 * p->g3 * r * (p->g3 - R(2.0) * r3)) / (d * d * d);
}

static inline real hayward_f(real r, const CaseParams *p) {
    return R(1.0) - R(2.0) * hayward_M(r, p) / r;
}

static inline real hayward_fp(real r, const CaseParams *p) {
    return R(2.0) * hayward_M(r, p) / (r * r) - R(2.0) * hayward_Mp(r, p) / r;
}

static inline real hayward_fpp(real r, const CaseParams *p) {
    real r2 = r * r;
    real r3 = r2 * r;
    return -R(4.0) * hayward_M(r, p) / r3
           + R(4.0) * hayward_Mp(r, p) / r2
           - R(2.0) * hayward_Mpp(r, p) / r;
}

static inline real flux_u(real u, const CaseParams *p) {
    if (p->amp_out == R(0.0)) return R(0.0);
    real z = (u - p->u_pulse) / p->width;
    if (RFABS(z) > R(35.0)) return R(0.0);
    real ch = RCOSH(z);
    return p->amp_out / (ch * ch);
}

static inline real flux_v(real v, const CaseParams *p) {
    if (p->amp_in == R(0.0)) return R(0.0);
    real z = (v - p->v_pulse) / p->width;
    if (RFABS(z) > R(35.0)) return R(0.0);
    real ch = RCOSH(z);
    return p->amp_in / (ch * ch);
}

static void find_horizons(const CaseParams *p, real *r_minus, real *r_plus, real *kappa_minus) {
    if (p->ell == R(0.0)) {
        *r_minus = R(0.0);
        *r_plus = R(2.0) * p->M0;
        *kappa_minus = R(0.0);
        return;
    }
    real lo = R(1.0e-7), hi = R(0.9) * p->M0;
    for (int it = 0; it < 160; ++it) {
        real mid = R(0.5) * (lo + hi);
        if (hayward_f(mid, p) > R(0.0)) lo = mid;
        else hi = mid;
    }
    *r_minus = R(0.5) * (lo + hi);
    *kappa_minus = R(0.5) * RFABS(hayward_fp(*r_minus, p));

    lo = R(0.9) * p->M0; hi = R(2.5) * p->M0;
    for (int it = 0; it < 160; ++it) {
        real mid = R(0.5) * (lo + hi);
        if (hayward_f(mid, p) < R(0.0)) lo = mid;
        else hi = mid;
    }
    *r_plus = R(0.5) * (lo + hi);
}

static inline void pde_rhs(real r, real sig, real ru, real rv, const CaseParams *p,
                           real *r_uv, real *sig_uv) {
    real e2s = REXP(R(2.0) * sig);
    real r2 = r * r;
    real Mp = hayward_Mp(r, p);
    real Mpp = hayward_Mpp(r, p);
    *r_uv = -(ru * rv) / r - (e2s / (R(4.0) * r)) * (R(1.0) - R(2.0) * Mp);
    *sig_uv = (ru * rv) / r2 + (e2s / (R(4.0) * r2)) * (R(1.0) - R(2.0) * Mp + r * Mpp);
}

/* 1. Static Hayward-NED profile & energy condition audit */
static void run_static_profile(real M0, real ell, const char *path) {
    CaseParams p;
    p.label = "static"; p.M0 = M0; p.ell = ell;
    p.g3 = R(2.0) * M0 * ell * ell;
    p.amp_in = R(0.0); p.amp_out = R(0.0);

    FILE *fp = fopen(path, "w");
    fprintf(fp, "r,f,M,rho,p_r,p_perp,wec_min,nec_min,sec,dec_perp,K,C2,R\n");
    const double pi = 3.14159265358979323846;

    int N = 400;
    real r_min = R(1.0e-3), r_max = R(3.0) * M0;
    real K_peak = R(0.0), R_peak = R(0.0), C2_peak = R(0.0);
    int wec_ok = 1, nec_ok = 1, sec_viol_core = 0, dec_viol_outer = 0;

    for (int k = 0; k <= N; ++k) {
        real t = (real)k / (real)N;
        real r = r_min * REXP(t * RLOG(r_max / r_min));
        real f = hayward_f(r, &p);
        real f_p = hayward_fp(r, &p);
        real fpp = hayward_fpp(r, &p);
        real M = hayward_M(r, &p);
        real Mp = hayward_Mp(r, &p);
        real Mpp = hayward_Mpp(r, &p);

        real rho = Mp / (R(4.0) * pi * r * r);
        real pr = -rho;
        real pperp = -Mpp / (R(8.0) * pi * r);

        real wec_min = RMIN(rho, RMIN(rho + pr, rho + pperp));
        real nec_min = RMIN(rho + pr, rho + pperp);
        real sec = rho + pr + R(2.0) * pperp;
        real dec_perp = rho - RFABS(pperp);

        if (wec_min < -R(1.0e-14)) wec_ok = 0;
        if (nec_min < -R(1.0e-14)) nec_ok = 0;
        if (sec < -R(1.0e-12)) sec_viol_core = 1;
        if (dec_perp < -R(1.0e-12)) dec_viol_outer = 1;

        real R_val = -fpp - R(4.0) * f_p / r + R(2.0) * (R(1.0) - f) / (r * r);
        real K_val = fpp * fpp + R(4.0) * (f_p * f_p) / (r * r) + R(4.0) * (R(1.0) - f) * (R(1.0) - f) / (r * r * r * r);
        real tmp = fpp - R(2.0) * f_p / r - R(2.0) * (R(1.0) - f) / (r * r);
        real C2_val = (tmp * tmp) / R(3.0);

        if (K_val > K_peak) K_peak = K_val;
        if (RFABS(R_val) > R_peak) R_peak = RFABS(R_val);
        if (C2_val > C2_peak) C2_peak = C2_val;

        fprintf(fp, "%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n",
                (double)r, (double)f, (double)M, (double)rho, (double)pr, (double)pperp,
                (double)wec_min, (double)nec_min, (double)sec, (double)dec_perp,
                (double)K_val, (double)C2_val, (double)R_val);
    }
    fclose(fp);

    real r_m, r_p, kap_m;
    find_horizons(&p, &r_m, &r_p, &kap_m);
    printf("[STATIC ell=%.2f] r_-=%.6f r_+=%.6f kappa_-=%.6f | K_core=%.4f (24/ell^4=%.4f) R_core=%.4f (12/ell^2=%.4f) C2_peak=%.4f | WEC=%d NEC=%d SEC_viol=%d DEC_viol_outer=%d\n",
           (double)ell, (double)r_m, (double)r_p, (double)kap_m,
           (double)K_peak, (double)(R(24.0)/(ell*ell*ell*ell)),
           (double)R_peak, (double)(R(12.0)/(ell*ell)),
           (double)C2_peak, wec_ok, nec_ok, sec_viol_core, dec_viol_outer);
}

/* 2. Dynamical double-null evolution & Poisson-Israel mass inflation audit */
static void run_dynamical_case(const CaseParams *p, int N, real Umax, real Vmax, const char *diag_path) {
    real hu = Umax / (real)N;
    real hv = Vmax / (real)N;
    size_t stride = (size_t)(N + 1);
    size_t total = stride * stride;

    real *r_grid = (real *)calloc(total, sizeof(real));
    real *s_grid = (real *)calloc(total, sizeof(real));
    unsigned char *valid = (unsigned char *)calloc(total, sizeof(unsigned char));

    real r_minus, r_plus, kap_m;
    find_horizons(p, &r_minus, &r_plus, &kap_m);
    real r0 = R(1.50) * p->M0;
    real r_floor = (p->ell > R(0.0)) ? RMAX(R(0.05), R(0.15) * r_minus) : R(0.08);

    r_grid[0] = r0;
    s_grid[0] = R(0.5) * RLOG(-hayward_f(r0, p));
    valid[0] = 1;

    /* Initial data along u=0 */
    {
        real r = r0, rv = R(0.5) * hayward_f(r0, p);
        for (int j = 0; j < N; ++j) {
            real v = (real)j * hv;
            int ns = 4; real dh = hv / (real)ns;
            for (int s = 0; s < ns; ++s) {
                real vs = v + (real)s * dh, vm = vs + R(0.5) * dh, ve = vs + dh;
                real f1 = hayward_f(r, p);
                if (r <= r_floor || f1 >= -R(1.0e-12)) break;
                real sv1 = R(0.5) * (hayward_fp(r, p) / f1) * rv;
                real kr1 = rv, krv1 = R(2.0) * sv1 * rv - flux_v(vs, p) / r;

                real r2 = r + R(0.5) * dh * kr1, rv2 = rv + R(0.5) * dh * krv1;
                if (r2 <= r_floor || hayward_f(r2, p) >= -R(1.0e-12)) break;
                real sv2 = R(0.5) * (hayward_fp(r2, p) / hayward_f(r2, p)) * rv2;
                real kr2 = rv2, krv2 = R(2.0) * sv2 * rv2 - flux_v(vm, p) / r2;

                real r3 = r + R(0.5) * dh * kr2, rv3 = rv + R(0.5) * dh * krv2;
                if (r3 <= r_floor || hayward_f(r3, p) >= -R(1.0e-12)) break;
                real sv3 = R(0.5) * (hayward_fp(r3, p) / hayward_f(r3, p)) * rv3;
                real kr3 = rv3, krv3 = R(2.0) * sv3 * rv3 - flux_v(vm, p) / r3;

                real r4 = r + dh * kr3, rv4 = rv + dh * krv3;
                if (r4 <= r_floor || hayward_f(r4, p) >= -R(1.0e-12)) break;
                real sv4 = R(0.5) * (hayward_fp(r4, p) / hayward_f(r4, p)) * rv4;
                real kr4 = rv4, krv4 = R(2.0) * sv4 * rv4 - flux_v(ve, p) / r4;

                r += (dh / R(6.0)) * (kr1 + R(2.0) * kr2 + R(2.0) * kr3 + kr4);
                rv += (dh / R(6.0)) * (krv1 + R(2.0) * krv2 + R(2.0) * krv3 + krv4);
            }
            if (r > r_floor && hayward_f(r, p) < -R(1.0e-12)) {
                r_grid[j + 1] = r;
                s_grid[j + 1] = R(0.5) * RLOG(-hayward_f(r, p));
                valid[j + 1] = 1;
            }
        }
    }

    /* Initial data along v=0 */
    {
        real r = r0, ru = R(0.5) * hayward_f(r0, p);
        for (int i = 0; i < N; ++i) {
            real u = (real)i * hu;
            int ns = 4; real dh = hu / (real)ns;
            for (int s = 0; s < ns; ++s) {
                real us = u + (real)s * dh, um = us + R(0.5) * dh, ue = us + dh;
                real f1 = hayward_f(r, p);
                if (r <= r_floor || f1 >= -R(1.0e-12)) break;
                real su1 = R(0.5) * (hayward_fp(r, p) / f1) * ru;
                real kr1 = ru, kru1 = R(2.0) * su1 * ru - flux_u(us, p) / r;

                real r2 = r + R(0.5) * dh * kr1, ru2 = ru + R(0.5) * dh * kru1;
                if (r2 <= r_floor || hayward_f(r2, p) >= -R(1.0e-12)) break;
                real su2 = R(0.5) * (hayward_fp(r2, p) / hayward_f(r2, p)) * ru2;
                real kr2 = ru2, kru2 = R(2.0) * su2 * ru2 - flux_u(um, p) / r2;

                real r3 = r + R(0.5) * dh * kr2, ru3 = ru + R(0.5) * dh * kru2;
                if (r3 <= r_floor || hayward_f(r3, p) >= -R(1.0e-12)) break;
                real su3 = R(0.5) * (hayward_fp(r3, p) / hayward_f(r3, p)) * ru3;
                real kr3 = ru3, kru3 = R(2.0) * su3 * ru3 - flux_u(um, p) / r3;

                real r4 = r + dh * kr3, ru4 = ru + dh * kru3;
                if (r4 <= r_floor || hayward_f(r4, p) >= -R(1.0e-12)) break;
                real su4 = R(0.5) * (hayward_fp(r4, p) / hayward_f(r4, p)) * ru4;
                real kr4 = ru4, kru4 = R(2.0) * su4 * ru4 - flux_u(ue, p) / r4;

                r += (dh / R(6.0)) * (kr1 + R(2.0) * kr2 + R(2.0) * kr3 + kr4);
                ru += (dh / R(6.0)) * (kru1 + R(2.0) * kru2 + R(2.0) * kru3 + kru4);
            }
            if (r > r_floor && hayward_f(r, p) < -R(1.0e-12)) {
                size_t wi = (size_t)(i + 1) * stride;
                r_grid[wi] = r;
                s_grid[wi] = R(0.5) * RLOG(-hayward_f(r, p));
                valid[wi] = 1;
            }
        }
    }

    real huhv = hu * hv;
    real m_max = R(0.0), K_max = R(0.0), C2_max = R(0.0), R_max = R(0.0);
    real r_min_reached = r0;
    int stopped_early = 0;

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            size_t idxS = (size_t)i * stride + j;
            size_t idxW = (size_t)(i + 1) * stride + j;
            size_t idxE = (size_t)i * stride + (j + 1);
            size_t idxN = (size_t)(i + 1) * stride + (j + 1);
            if (!valid[idxS] || !valid[idxW] || !valid[idxE]) continue;

            real rS = r_grid[idxS], rW = r_grid[idxW], rE = r_grid[idxE];
            real sS = s_grid[idxS], sW = s_grid[idxW], sE = s_grid[idxE];
            real rN = rW + rE - rS;
            real sN = sW + sE - sS;
            int ok = 1;

            for (int it = 0; it < 20; ++it) {
                real r_bar = R(0.25) * (rS + rW + rE + rN);
                if (r_bar <= r_floor || !isfinite((double)r_bar)) { ok = 0; break; }
                real s_bar = R(0.25) * (sS + sW + sE + sN);
                if (s_bar > R(30.0) || s_bar < -R(30.0)) { ok = 0; break; }
                real ru_bar = R(0.5) * ((rW - rS) + (rN - rE)) / hu;
                real rv_bar = R(0.5) * ((rE - rS) + (rN - rW)) / hv;
                real r_uv, s_uv;
                pde_rhs(r_bar, s_bar, ru_bar, rv_bar, p, &r_uv, &s_uv);
                real rN_new = rW + rE - rS + huhv * r_uv;
                real sN_new = sW + sE - sS + huhv * s_uv;
                if (rN_new <= r_floor || !isfinite((double)rN_new) || !isfinite((double)sN_new)) { ok = 0; break; }
                real diff = RMAX(RFABS(rN_new - rN), RFABS(sN_new - sN));
                rN = rN_new; sN = sN_new;
                if (diff < R_EPS * R(10.0)) break;
            }
            if (!ok) { stopped_early = 1; continue; }
            r_grid[idxN] = rN;
            s_grid[idxN] = sN;
            valid[idxN] = 1;
            if (rN < r_min_reached) r_min_reached = rN;
        }
    }

    FILE *fp = fopen(diag_path, "w");
    fprintf(fp, "u,v,r,sigma,m_over_M0,K,C2,R\n");
    int step = N / 120; if (step < 1) step = 1;

    for (int i = 1; i < N; ++i) {
        real u = (real)i * hu;
        real Tuu_t = flux_u(u, p);
        for (int j = 1; j < N; ++j) {
            size_t c  = (size_t)i * stride + j;
            size_t up = (size_t)(i + 1) * stride + j;
            size_t um = (size_t)(i - 1) * stride + j;
            size_t vp = (size_t)i * stride + (j + 1);
            size_t vm = (size_t)i * stride + (j - 1);
            if (!valid[c] || !valid[up] || !valid[um] || !valid[vp] || !valid[vm]) continue;

            real v = (real)j * hv;
            real Tvv_t = flux_v(v, p);
            real rc = r_grid[c], sc = s_grid[c];
            real ru = (r_grid[up] - r_grid[um]) / (R(2.0) * hu);
            real rv = (r_grid[vp] - r_grid[vm]) / (R(2.0) * hv);
            real r_uv, s_uv;
            pde_rhs(rc, sc, ru, rv, p, &r_uv, &s_uv);

            real em2s = REXP(-R(2.0) * sc);
            real r2 = rc * rc;
            real m_loc = R(0.5) * rc * (R(1.0) + R(4.0) * em2s * ru * rv);
            real R_val = R(8.0) * em2s * (s_uv + R(2.0) * r_uv / rc + (ru * rv) / r2) + R(2.0) / r2;
            real psi_term = R(4.0) * em2s * (s_uv - r_uv / rc) + (R(1.0) + R(4.0) * em2s * ru * rv) / r2;
            real C2_val = (R(4.0) / R(3.0)) * psi_term * psi_term;
            real R_tt = R(4.0) * em2s * (s_uv + r_uv / rc);
            real R_thth = R(4.0) * em2s * r_uv / rc + (R(1.0) + R(4.0) * em2s * ru * rv) / r2;
            real RabRab = R(2.0) * R_tt * R_tt + R(2.0) * R_thth * R_thth
                          + R(8.0) * em2s * em2s * (R(2.0) * Tuu_t / r2) * (R(2.0) * Tvv_t / r2);
            real K_val = C2_val + R(2.0) * RabRab - (R(1.0) / R(3.0)) * R_val * R_val;

            if (m_loc > m_max) m_max = m_loc;
            if (K_val > K_max) K_max = K_val;
            if (C2_val > C2_max) C2_max = C2_val;
            if (RFABS(R_val) > R_max) R_max = RFABS(R_val);

            if (i == j && (i % step == 0)) {
                fprintf(fp, "%.10g,%.10g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n",
                        (double)u, (double)v, (double)rc, (double)sc,
                        (double)(m_loc / p->M0), (double)K_val, (double)C2_val, (double)R_val);
            }
        }
    }
    fclose(fp);

    double K_bound = (p->ell > R(0.0)) ? (double)(R(24.0) / (p->ell * p->ell * p->ell * p->ell)) : INFINITY;
    printf("[DYN %-22s] ell=%.2f amp=%.3f r_min=%.5f (r_-=%.5f) m_max/M0=%.4f K_max=%.3e K/(24/ell^4)=%.4f C2_max=%.3e |R|_max=%.3e stopped=%d\n",
           p->label, (double)p->ell, (double)p->amp_in,
           (double)r_min_reached, (double)r_minus,
           (double)(m_max / p->M0), (double)K_max,
           isfinite(K_bound) ? (double)K_max / K_bound : -1.0,
           (double)C2_max, (double)R_max, stopped_early);

    free(r_grid); free(s_grid); free(valid);
}

int main(void) {
    /* Static Hayward-NED profile & energy conditions */
    run_static_profile(R(1.0), R(0.25), "static_hayward_l025.csv");
    run_static_profile(R(1.0), R(0.10), "static_hayward_l010.csv");

    /* Dynamical double-null evolution + Poisson-Israel mass inflation suite */
    CaseParams cases[5] = {
        {"hayward_l025_unpert",  R(1.0), R(0.25), R(0.125), R(0.00), R(0.00), R(0.8), R(0.8), R(0.25)},
        {"hayward_l025_pert02",  R(1.0), R(0.25), R(0.125), R(0.02), R(0.02), R(0.8), R(0.8), R(0.25)},
        {"hayward_l025_pert05",  R(1.0), R(0.25), R(0.125), R(0.05), R(0.05), R(0.8), R(0.8), R(0.25)},
        {"hayward_l010_pert02",  R(1.0), R(0.10), R(0.020), R(0.02), R(0.02), R(0.8), R(0.8), R(0.25)},
        {"schwarz_l000_pert02",  R(1.0), R(0.00), R(0.000), R(0.02), R(0.02), R(0.8), R(0.8), R(0.25)}
    };
    const char *paths[5] = {
        "dyn_hayward_l025_unpert.csv",
        "dyn_hayward_l025_pert02.csv",
        "dyn_hayward_l025_pert05.csv",
        "dyn_hayward_l010_pert02.csv",
        "dyn_schwarz_l000_pert02.csv"
    };

    for (int k = 0; k < 5; ++k) {
        run_dynamical_case(&cases[k], 800, R(2.4), R(2.4), paths[k]);
    }
    return 0;
}
