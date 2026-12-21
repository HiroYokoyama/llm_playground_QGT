#!/usr/bin/env python3
"""Patch wave23_solver.c to support u_rule (0=right, 1=trap, 2=mid) and diag mode."""
from pathlib import Path

src = Path("wave23_solver.c").read_text()

# 1. Update factored_du and factored_duu signatures & implementation
old_fdu = """static void factored_du(int n, int m, const real *arr, real du_t, const real *c_arr, real *out_sc) {
    size_t total = (size_t)n * (size_t)m;
    for (size_t idx = 0; idx < total; idx++) out_sc[idx] = R_NAN;
    real inv_dut = R_C(1.0) / du_t;
    for (int i = 1; i < n - 1; i++) {
        real dc = r_clip(R_C(2.0) * (c_arr[i] - c_arr[i + 1]), R_C(-600.0), R_C(600.0));
        real hp_s = R_EXP(dc);
        real hp2 = hp_s * hp_s;
        real fac = inv_dut / (hp_s * (R_C(1.0) + hp_s));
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

static void factored_duu(int n, int m, const real *arr, real du_t, const real *c_arr, real *out_sc) {
    size_t total = (size_t)n * (size_t)m;
    for (size_t idx = 0; idx < total; idx++) out_sc[idx] = R_NAN;
    real two_inv_dut2 = R_C(2.0) / (du_t * du_t);
    for (int i = 1; i < n - 1; i++) {
        real dc = r_clip(R_C(2.0) * (c_arr[i] - c_arr[i + 1]), R_C(-600.0), R_C(600.0));
        real hp_s = R_EXP(dc);
        real fac = two_inv_dut2 / (hp_s * (R_C(1.0) + hp_s));
        real coeff_i = -(R_C(1.0) + hp_s);
        const real *am = arr + (size_t)(i - 1) * m;
        const real *a0 = arr + (size_t)i * m;
        const real *ap = arr + (size_t)(i + 1) * m;
        real *o = out_sc + (size_t)i * m;
        for (int j = 0; j < m; j++) {
            o[j] = fac * (ap[j] + coeff_i * a0[j] + hp_s * am[j]);
        }
    }
}"""

new_fdu = """static void factored_du(int n, int m, const real *arr, real du_t, const real *c_arr, const real *du_exact, int u_rule, real *out_sc) {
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
}"""
assert old_fdu in src, "old_fdu not found"
src = src.replace(old_fdu, new_fdu, 1)

# 2. Update run_solver signature
old_sig = "static void run_solver(int N_v, real du_t, int max_rows, real tol_l, int skip_bianchi) {"
new_sig = "static void run_solver(int N_v, real du_t, int max_rows, real tol_l, int skip_bianchi, int u_rule, int diag_flag) {"
assert old_sig in src, "old_sig not found"
src = src.replace(old_sig, new_sig, 1)

# 3. Update du_i calculation in time-stepping loop
old_dui = """        real du_i = du_t * R_EXP(-R_C(2.0) * r_min_fn(c_i, R_C(300.0)));"""
new_dui = """        real du_i;
        if (u_rule == 1) {
            real e_prev = R_EXP(-R_C(2.0) * r_min_fn(c_prev, R_C(300.0)));
            real e_cur  = R_EXP(-R_C(2.0) * r_min_fn(c_i, R_C(300.0)));
            du_i = R_C(0.5) * du_t * (e_prev + e_cur);
        } else if (u_rule == 2) {
            real c_mid = R_C(0.5) * (c_prev + c_i);
            du_i = du_t * R_EXP(-R_C(2.0) * r_min_fn(c_mid, R_C(300.0)));
        } else {
            du_i = du_t * R_EXP(-R_C(2.0) * r_min_fn(c_i, R_C(300.0)));
        }"""
assert old_dui in src, "old_dui not found"
src = src.replace(old_dui, new_dui, 1)

# 4. Update factored_du/duu call sites
src = src.replace(
    "factored_du(n_rows, N_v, r_arr, du_t, c_arr, r_u_sc);",
    "factored_du(n_rows, N_v, r_arr, du_t, c_arr, du_exact, u_rule, r_u_sc);"
)
src = src.replace(
    "factored_duu(n_rows, N_v, r_arr, du_t, c_arr, r_uu_sc);",
    "factored_duu(n_rows, N_v, r_arr, du_t, c_arr, du_exact, u_rule, r_uu_sc);"
)
src = src.replace(
    "factored_du(n_rows, N_v, s_arr, du_t, c_arr, s_u_sc);",
    "factored_du(n_rows, N_v, s_arr, du_t, c_arr, du_exact, u_rule, s_u_sc);"
)
src = src.replace(
    "factored_du(n_rows, N_v, p_arr, du_t, c_arr, p_u_sc);",
    "factored_du(n_rows, N_v, p_arr, du_t, c_arr, du_exact, u_rule, p_u_sc);"
)
src = src.replace(
    "factored_du(n_rows, N_v, Ge_g, du_t, c_arr, dGe_u_sc);",
    "factored_du(n_rows, N_v, Ge_g, du_t, c_arr, du_exact, u_rule, dGe_u_sc);"
)
src = src.replace(
    "factored_du(n_rows, N_v, Le_g, du_t, c_arr, dLe_u_sc);",
    "factored_du(n_rows, N_v, Le_g, du_t, c_arr, du_exact, u_rule, dLe_u_sc);"
)
src = src.replace(
    "factored_du(n_rows, N_v, rCv,  du_t, c_arr, d_u_rCv_sc);",
    "factored_du(n_rows, N_v, rCv,  du_t, c_arr, du_exact, u_rule, d_u_rCv_sc);"
)

# 5. Update Sv_int step for u_rule != 0
old_sv = """        for (int i = 2; i < n_rows - 1; i++) {
            real ratio_prev = R_EXP(R_C(2.0) * (c_arr[i - 1] - c_arr[i]));
            size_t row = (size_t)i * N_v;
            size_t prow = (size_t)(i - 1) * N_v;
            for (int j = 0; j < N_v; j++) {
                real sprev = Sv_int[prow + j];
                real fprev = fvG[prow + j] + fvL[prow + j];
                real fcur  = fvG[row + j]  + fvL[row + j];
                if (R_ISFINITE(sprev) && R_ISFINITE(fprev) && R_ISFINITE(fcur)) {
                    Sv_int[row + j] = sprev + R_C(0.5) * du_t * (ratio_prev * fprev + fcur);"""

new_sv = """        for (int i = 2; i < n_rows - 1; i++) {
            real ratio_prev = R_EXP(R_C(2.0) * (c_arr[i - 1] - c_arr[i]));
            real du_sc_i = (u_rule == 0) ? du_t : (du_exact[i] * R_EXP(R_C(2.0) * r_min_fn(c_arr[i], R_C(300.0))));
            size_t row = (size_t)i * N_v;
            size_t prow = (size_t)(i - 1) * N_v;
            for (int j = 0; j < N_v; j++) {
                real sprev = Sv_int[prow + j];
                real fprev = fvG[prow + j] + fvL[prow + j];
                real fcur  = fvG[row + j]  + fvL[row + j];
                if (R_ISFINITE(sprev) && R_ISFINITE(fprev) && R_ISFINITE(fcur)) {
                    Sv_int[row + j] = sprev + R_C(0.5) * du_sc_i * (ratio_prev * fprev + fcur);"""
assert old_sv in src, "old_sv not found"
src = src.replace(old_sv, new_sv, 1)

# 6. Track diagnostic counts & JSON fields
old_dvec_decl = """    double m_bu_da = NAN, m_bv_da = NAN, m_bu_dc = NAN, m_bv_dc = NAN;
    double p95_bu_dc = NAN, p95_bv_dc = NAN;
    double m_bu_ia = NAN, m_bv_ia = NAN, m_bu_ie = NAN, m_bv_ie = NAN;
    double m_bu_ic = NAN, m_bv_ic = NAN, p95_bu_ic = NAN, p95_bv_ic = NAN;"""
new_dvec_decl = old_dvec_decl + """
    size_t n_diff_all = 0, n_diff_core = 0, n_int_all = 0, n_int_ext = 0, n_int_core = 0;
    double p25_bu_da = NAN, p75_bu_da = NAN, p95_bu_da = NAN;
    double p25_bu_ia = NAN, p75_bu_ia = NAN, p95_bu_ia = NAN;
    double bu_da_frac_le_1e6 = NAN, bu_ia_frac_le_1e6 = NAN;
    int c_max_idx = 0;"""
assert old_dvec_decl in src, "old_dvec_decl not found"
src = src.replace(old_dvec_decl, new_dvec_decl, 1)

old_perc = """        m_bu_da = dvec_percentile(&bu_diff_all, 50.0);
        m_bv_da = dvec_percentile(&bv_diff_all, 50.0);"""
new_perc = """        n_diff_all = bu_diff_all.len;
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
        }"""
assert old_perc in src, "old_perc not found"
src = src.replace(old_perc, new_perc, 1)

old_perc2 = """        m_bu_ia = dvec_percentile(&bu_int_all, 50.0);"""
new_perc2 = """        m_bu_ia = dvec_percentile(&bu_int_all, 50.0);
        p25_bu_ia = dvec_percentile(&bu_int_all, 25.0);
        p75_bu_ia = dvec_percentile(&bu_int_all, 75.0);
        p95_bu_ia = dvec_percentile(&bu_int_all, 95.0);"""
assert old_perc2 in src, "old_perc2 not found"
src = src.replace(old_perc2, new_perc2, 1)

# 7. Output u_rule, u_phys_end, c_end, diag stats
old_json = """    printf("  \\"precision\\": \\"%s\\",\\n", PREC_NAME);"""
new_json = """    printf("  \\"u_rule\\": %d,\\n", u_rule);
    printf("  \\"precision\\": \\"%s\\",\\n", PREC_NAME);
    fmt_real(b, sizeof(b), u_phys[n_rows - 1]); printf("  \\"u_phys_end_str\\": \\"%s\\",\\n", b);
    fmt_real(b, sizeof(b), c_arr[n_rows - 1]);  printf("  \\"c_end_str\\": \\"%s\\",\\n", b);
    (void)c_max_idx;"""
assert old_json in src, "old_json not found"
src = src.replace(old_json, new_json, 1)

old_bj = """        printf("  \\"B_v_int_cov_core_p95\\": %.17e,\\n", p95_bv_ic);
    }"""
new_bj = """        printf("  \\"B_v_int_cov_core_p95\\": %.17e,\\n", p95_bv_ic);
        printf("  \\"n_diff_all\\": %zu, \\"n_diff_core\\": %zu, \\"n_int_all\\": %zu, \\"n_int_ext\\": %zu, \\"n_int_core\\": %zu,\\n",
               n_diff_all, n_diff_core, n_int_all, n_int_ext, n_int_core);
        printf("  \\"B_u_diff_cov_all_p25\\": %.17e, \\"B_u_diff_cov_all_p75\\": %.17e, \\"B_u_diff_cov_all_p95\\": %.17e,\\n",
               p25_bu_da, p75_bu_da, p95_bu_da);
        printf("  \\"B_u_int_cov_all_p25\\": %.17e, \\"B_u_int_cov_all_p75\\": %.17e, \\"B_u_int_cov_all_p95\\": %.17e,\\n",
               p25_bu_ia, p75_bu_ia, p95_bu_ia);
        if (diag_flag) {
            printf("  \\"bu_da_frac_le_1e6\\": %.10f, \\"bu_ia_frac_le_1e6\\": %.10f,\\n",
                   bu_da_frac_le_1e6, bu_ia_frac_le_1e6);
        }
    }"""
assert old_bj in src, "old_bj not found"
src = src.replace(old_bj, new_bj, 1)

# 8. Update main()
old_main = """    if (argc < 4) {
        fprintf(stderr, "Usage: %s <N_v> <du_tilde_0> <max_rows> [tol] [skip_bianchi]\\n", argv[0]);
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
    run_solver(N_v, du_t, max_rows, tol_l, skip_bianchi);"""

new_main = """    if (argc < 4) {
        fprintf(stderr, "Usage: %s <N_v> <du_tilde_0> <max_rows> [tol] [skip_bianchi] [u_rule] [diag]\\n", argv[0]);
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
    run_solver(N_v, du_t, max_rows, tol_l, skip_bianchi, u_rule, diag_flag);"""
assert old_main in src, "old_main not found"
src = src.replace(old_main, new_main, 1)

Path("wave23_solver.c").write_text(src)
print("Patched wave23_solver.c successfully.")
