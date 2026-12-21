#!/usr/bin/env python3
"""Add fixed-u_phys non-uniform spline extraction and Bianchi dip diagnostics to wave23_solver.c."""
from pathlib import Path

src = Path("wave23_solver.c").read_text()

# 1. Add non-uniform cubic spline (not-a-knot) evaluator for u_phys extraction
nu_spline_code = """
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
"""

anchor = "/* Extract fixed-u_tilde invariants at v_probe = 48.0 using cubic spline in u_tilde */"
assert anchor in src, "anchor not found"
src = src.replace(anchor, nu_spline_code + "\n" + anchor, 1)

# 2. Extract u_phys_star, u_phys_at_u79, c_at_u79, and fixed-u_phys invariants at u_phys in {8.0, 8.2, 8.4}
old_ext = """    int ok_u795 = extract_at_utilde(n_rows, du_t, R_C(79.5), r_slice, s_slice, rv_slice, c_arr, rf_l,
                                    &r_u795, &m_u795, &K_u795, ws_dl, ws_dd, ws_du, ws_m);"""
new_ext = old_ext + """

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
    int ok_up84 = extract_at_uphys(n_rows, u_phys, R_C(8.4), r_slice, s_slice, rv_slice, rf_l, &r_up84, &m_up84, &K_up84);"""
assert old_ext in src, "old_ext not found"
src = src.replace(old_ext, new_ext, 1)

# 3. Print new JSON fields
old_p795 = """    fmt_real(b, sizeof(b), K_u795); printf("  \\"K_core_u795_str\\": \\"%s\\",\\n", b);"""
new_p795 = old_p795 + """
    fmt_real(b, sizeof(b), u_phys_star);   printf("  \\"u_phys_star_str\\": \\"%s\\",\\n", b);
    fmt_real(b, sizeof(b), u_phys_at_u79); printf("  \\"u_phys_at_u79_str\\": \\"%s\\",\\n", b);
    fmt_real(b, sizeof(b), c_at_u79);      printf("  \\"c_at_u79_str\\": \\"%s\\",\\n", b);
    printf("  \\"ok_up80\\": %s,\\n", ok_up80 ? "true" : "false");
    fmt_real(b, sizeof(b), r_up80); printf("  \\"r_core_up80_str\\": \\"%s\\",\\n", b);
    fmt_real(b, sizeof(b), m_up80); printf("  \\"m_core_up80_str\\": \\"%s\\",\\n", b);
    fmt_real(b, sizeof(b), K_up80); printf("  \\"K_core_up80_str\\": \\"%s\\",\\n", b);
    printf("  \\"ok_up82\\": %s,\\n", ok_up82 ? "true" : "false");
    fmt_real(b, sizeof(b), r_up82); printf("  \\"r_core_up82_str\\": \\"%s\\",\\n", b);
    fmt_real(b, sizeof(b), m_up82); printf("  \\"m_core_up82_str\\": \\"%s\\",\\n", b);
    fmt_real(b, sizeof(b), K_up82); printf("  \\"K_core_up82_str\\": \\"%s\\",\\n", b);
    printf("  \\"ok_up84\\": %s,\\n", ok_up84 ? "true" : "false");
    fmt_real(b, sizeof(b), r_up84); printf("  \\"r_core_up84_str\\": \\"%s\\",\\n", b);
    fmt_real(b, sizeof(b), m_up84); printf("  \\"m_core_up84_str\\": \\"%s\\",\\n", b);
    fmt_real(b, sizeof(b), K_up84); printf("  \\"K_core_up84_str\\": \\"%s\\",\\n", b);"""
assert old_p795 in src, "old_p795 not found"
src = src.replace(old_p795, new_p795, 1)

Path("wave23_solver.c").write_text(src)
print("Added extract_at_uphys and gauge diagnostics successfully.")
