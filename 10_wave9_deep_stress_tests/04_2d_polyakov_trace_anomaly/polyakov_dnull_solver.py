import time
import numpy as np

# =============================================================================
# Metric definitions: Hayward (n=3) and Static F5 (n=5)
# M0 = 1.0, r- = 0.5
# =============================================================================
M0 = 1.0
A3_H = 2.0 * M0 * (3.0 / 16.0)              # 0.375 -> r- = 0.5, r+ = 1.895644
A5_F5 = 2.0 * M0 * (0.5**4) - (0.5**5)      # 0.09375 -> r- = 0.5, r+ = 1.994071

def get_metric(name):
    if name == "Hayward":
        a3 = A3_H
        def m_fn(r):
            r3 = r * r * r
            return M0 * r3 / (r3 + a3)
        def mp_fn(r):
            r2 = r * r
            r3 = r2 * r
            d = r3 + a3
            return 3.0 * M0 * a3 * r2 / (d * d)
        def mpp_fn(r):
            r2 = r * r
            r3 = r2 * r
            d = r3 + a3
            return 3.0 * M0 * a3 * r * (2.0 * a3 - 4.0 * r3) / (d * d * d)
        def f_fn(r):
            return 1.0 - 2.0 * m_fn(r) / r
        return m_fn, mp_fn, mpp_fn, f_fn, 0.222475, -1.250000
    elif name == "F5":
        a5 = A5_F5
        def m_fn(r):
            r5 = r**5
            return M0 * r5 / (r5 + a5)
        def mp_fn(r):
            r4 = r**4
            r5 = r4 * r
            d = r5 + a5
            return 5.0 * M0 * a5 * r4 / (d * d)
        def mpp_fn(r):
            r3 = r**3
            r5 = r3 * r * r
            d = r5 + a5
            return 5.0 * M0 * a5 * r3 * (4.0 * a5 - 6.0 * r5) / (d * d * d)
        def f_fn(r):
            return 1.0 - 2.0 * m_fn(r) / r
        return m_fn, mp_fn, mpp_fn, f_fn, 0.247026, -2.750000
    else:
        raise ValueError(f"Unknown metric: {name}")


# =============================================================================
# 2nd-order Predictor-Corrector Diamond Double-Null Solver
# Self-consistent 2D Polyakov 1-loop trace anomaly in every interior cell
# =============================================================================
def run_simulation(
    metric_name="Hayward",
    kappa_P=0.0,
    mode="exact",       # "exact" or "reg"
    r_c=0.35,
    N=150,
    u_max=0.6,
    v_max=1.8,
    r0=1.60,
    A_phi=0.05,
    v_pulse=0.45,
    w_pulse=0.12,
    use_unruh=True,
    n_iter=4,
):
    m_fn, mp_fn, mpp_fn, f_fn, kappa_plus, kappa_minus = get_metric(metric_name)

    du = u_max / (N - 1)
    dv = v_max / (N - 1)
    dudv = du * dv
    u = np.linspace(0.0, u_max, N)
    v = np.linspace(0.0, v_max, N)

    # Coordinate slope c chosen so classical (kappa_P=0) reaches r <= 0.35
    # starting from r0 = 1.60 inside the trapped region (f(r0) < 0)
    f0 = f_fn(r0)
    assert f0 < 0.0, f"r0={r0} must be inside trapped region!"
    c_v = 0.72
    c_u = 0.45

    r = np.zeros((N, N))
    sigma = np.zeros((N, N))
    phi = np.zeros((N, N))

    # Initial scalar wave packet on u=0 (infalling)
    phi[0, :] = A_phi * np.exp(-0.5 * ((v - v_pulse) / w_pulse) ** 2)
    phi[:, 0] = phi[0, 0]  # match corner smoothly (~0)

    # Initial r on u=0 and v=0
    r[0, :] = r0 - c_v * v
    r[:, 0] = r0 - c_u * u

    # Base conformal factor at corner (0,0) matching trapped-region metric
    sigma0 = 0.5 * np.log(-f0)

    # Solve exact v-constraint on u=0: r_vv - 2 sigma_v r_v = -r phi_v^2 - (kP/(2r))(sigma_vv - sigma_v^2 + t_v)
    # Note r_vv = 0 for linear r(0, v)
    phi_v0 = np.gradient(phi[0, :], dv, edge_order=2)
    r_v0 = -c_v
    t_v = 0.0  # Unruh / Boulware: no incoming radiation from I-
    sig_v0 = (r[0, :] * phi_v0**2) / (2.0 * r_v0)
    if kappa_P > 0.0:
        for _ in range(6):
            sig_vv0 = np.gradient(sig_v0, dv, edge_order=2)
            denom_r2 = r[0, :]**2 if mode == "exact" else (r[0, :]**2 + r_c**2)
            # Self-consistent boundary quantum flux contribution
            t_vv_term = 0.5 * (kappa_P * r[0, :] / denom_r2) * (sig_vv0 - sig_v0**2 + t_v)
            # Avoid blowing up at r <= sqrt(kappa_P) during initial constraint solve
            t_vv_term = np.clip(t_vv_term, -10.0, 10.0)
            sig_v0 = (r[0, :] * phi_v0**2 + t_vv_term) / (2.0 * r_v0)
    # Integrate sig_v0 along v using trapezoidal rule (2nd order)
    sigma[0, 0] = sigma0
    for j in range(1, N):
        sigma[0, j] = sigma[0, j - 1] + 0.5 * dv * (sig_v0[j - 1] + sig_v0[j])

    # Initial sigma on v=0 (phi(u,0) ~ 0)
    sigma[:, 0] = sigma0

    # Track diagnostics
    pole_hit = False
    pole_info = None
    diverged = False
    bounce_hit = False
    bounce_info = None

    max_R2 = 0.0
    max_sig = abs(sigma0)
    min_r = float(np.min(r[0, :]))
    min_D = 1.0
    max_m_ms = 0.0
    m_ms_at_rminus = np.nan
    dist_to_rminus = 1e9
    r_eff_roots_last = 0

    r_floor = 1e-3
    D_floor = 1e-3

    # Evolution loop over interior diamond cells (i, j) -> (i+1, j+1)
    for i in range(N - 1):
        for j in range(N - 1):
            rN = r[i, j]
            rW = r[i + 1, j]
            rE = r[i, j + 1]
            sN = sigma[i, j]
            sW = sigma[i + 1, j]
            sE = sigma[i, j + 1]
            pN = phi[i, j]
            pW = phi[i + 1, j]
            pE = phi[i, j + 1]

            # Predictor (1st-order base values)
            rS = rW + rE - rN
            sS = sW + sE - sN
            pS = pW + pE - pN

            r_uv = 0.0
            s_uv = 0.0
            cell_pole = False
            D_m = 1.0

            for _ in range(n_iter):
                r_m = 0.25 * (rN + rW + rE + rS)
                if r_m <= r_floor:
                    diverged = True
                    cell_pole = True
                    break

                s_m = 0.25 * (sN + sW + sE + sS)
                if s_m > 30.0:
                    s_m = 30.0
                    diverged = True
                elif s_m < -30.0:
                    s_m = -30.0
                    diverged = True

                r_u = 0.5 * ((rW - rN) + (rS - rE)) / du
                r_v = 0.5 * ((rE - rN) + (rS - rW)) / dv
                p_u = 0.5 * ((pW - pN) + (pS - pE)) / du
                p_v = 0.5 * ((pE - pN) + (pS - pW)) / dv

                # Polyakov factor g(r) and determinant D(r) = 1 - g(r)
                if kappa_P == 0.0:
                    g_r = 0.0
                elif mode == "exact":
                    g_r = kappa_P / (r_m * r_m)
                else:
                    g_r = kappa_P / (r_m * r_m + r_c * r_c)

                D_m = 1.0 - g_r
                if mode == "exact" and kappa_P > 0.0 and D_m <= D_floor:
                    pole_hit = True
                    cell_pole = True
                    if pole_info is None:
                        pole_info = (u[i + 1], v[j + 1], r_m, D_m)
                    break

                e2s = np.exp(2.0 * s_m)
                mp = mp_fn(r_m)
                mpp = mpp_fn(r_m)

                S_r = -(r_u * r_v) / r_m - (e2s / (4.0 * r_m)) * (1.0 - 2.0 * mp)
                S_s = (e2s / (4.0 * r_m)) * mpp - p_u * p_v

                r_uv = (S_r - r_m * g_r * S_s) / D_m
                s_uv = (S_s - S_r / r_m) / D_m
                p_uv = -(r_u * p_v + r_v * p_u) / r_m

                rS_new = rW + rE - rN + dudv * r_uv
                sS_new = sW + sE - sN + dudv * s_uv
                pS_new = pW + pE - pN + dudv * p_uv

                if (not np.isfinite(rS_new)) or (not np.isfinite(sS_new)) or (not np.isfinite(pS_new)):
                    diverged = True
                    cell_pole = True
                    break

                err = max(abs(rS_new - rS), abs(sS_new - sS), abs(pS_new - pS))
                rS, sS, pS = rS_new, sS_new, pS_new
                if err < 1e-10:
                    break

            if cell_pole or rS <= r_floor:
                # Freeze remaining cells in this row/col for safe reporting
                r[i + 1, j + 1] = max(r_m if 'r_m' in locals() else r_floor, r_floor)
                sigma[i + 1, j + 1] = np.clip(sS, -30.0, 30.0)
                phi[i + 1, j + 1] = pS
                if pole_hit or rS <= r_floor:
                    break
            else:
                r[i + 1, j + 1] = rS
                sigma[i + 1, j + 1] = sS
                phi[i + 1, j + 1] = pS

                if rS < min_r:
                    min_r = rS
                if D_m < min_D:
                    min_D = D_m
                if abs(sS) > max_sig:
                    max_sig = abs(sS)

                R2_val = abs(8.0 * np.exp(-2.0 * s_m) * s_uv)
                if np.isfinite(R2_val) and R2_val > max_R2:
                    max_R2 = R2_val

                # Check bounce: d_v r changing sign from negative to positive
                r_v_now = (rS - rW) / dv
                r_v_prev = (rE - rN) / dv
                if (not bounce_hit) and r_v_now > 0.0 and rS > 0.05:
                    bounce_hit = True
                    bounce_info = (u[i + 1], v[j + 1], rS, r_v_now)

                # Misner-Sharp mass m_MS = (r/2)(1 + 4 e^{-2sigma} r_u r_v)
                r_u_now = (rS - rE) / du
                e_m2s = np.exp(-2.0 * np.clip(sS, -30.0, 30.0))
                m_ms = 0.5 * rS * (1.0 + 4.0 * e_m2s * r_u_now * r_v_now)
                if np.isfinite(m_ms) and abs(m_ms) < 1e8:
                    if m_ms > max_m_ms:
                        max_m_ms = m_ms
                    d_rm = abs(rS - 0.5)
                    if d_rm < dist_to_rminus:
                        dist_to_rminus = d_rm
                        m_ms_at_rminus = m_ms

        if pole_hit:
            # Fill unreached cells with nan so we don't confuse diagnostics
            r[i + 1:, j + 1:] = np.nan
            break

    # Count roots (sign changes) of f_eff = 1 - 2 m_MS / r = -4 e^{-2sigma} r_u r_v along last valid row
    valid_rows = np.where(np.all(np.isfinite(r), axis=1))[0]
    n_roots = 0
    r_roots = []
    if len(valid_rows) >= 2:
        i_last = valid_rows[-1]
        ru_row = (r[i_last, :] - r[i_last - 1, :]) / du
        rv_row = np.gradient(r[i_last, :], dv, edge_order=2)
        f_eff_row = -4.0 * np.exp(-2.0 * np.clip(sigma[i_last, :], -30.0, 30.0)) * ru_row * rv_row
        # Count sign changes for r > 0.05
        for j in range(1, N - 1):
            if r[i_last, j] > 0.05 and np.isfinite(f_eff_row[j]) and np.isfinite(f_eff_row[j + 1]):
                if f_eff_row[j] * f_eff_row[j + 1] < 0.0:
                    n_roots += 1
                    r_roots.append(round(float(0.5 * (r[i_last, j] + r[i_last, j + 1])), 4))

    # Constraint residual on interior slice i_mid (v-constraint)
    # C_v = r_vv - 2 sigma_v r_v + r phi_v^2 + 0.5 * (kappa_P * r / denom) * (sigma_vv - sigma_v^2)
    c_res_l2 = np.nan
    c_res_max = np.nan
    i_mid = min(N // 2, valid_rows[-1] - 1) if len(valid_rows) >= 3 else 0
    if i_mid > 0 and np.all(np.isfinite(r[i_mid, :])):
        rv = np.gradient(r[i_mid, :], dv, edge_order=2)
        rvv = np.gradient(rv, dv, edge_order=2)
        sv = np.gradient(sigma[i_mid, :], dv, edge_order=2)
        svv = np.gradient(sv, dv, edge_order=2)
        pv = np.gradient(phi[i_mid, :], dv, edge_order=2)
        denom = r[i_mid, :]**2 if mode == "exact" else (r[i_mid, :]**2 + r_c**2)
        q_term = 0.5 * (kappa_P * r[i_mid, :] / denom) * (svv - sv**2) if kappa_P > 0 else 0.0
        # Evaluate away from boundaries (exclude 3 cells each end)
        Cv = (rvv - 2.0 * sv * rv + r[i_mid, :] * pv**2 + q_term)[3:-3]
        if np.all(np.isfinite(Cv)):
            c_res_l2 = float(np.sqrt(np.mean(Cv**2)))
            c_res_max = float(np.max(np.abs(Cv)))

    return {
        "metric": metric_name,
        "mode": mode,
        "kappa_P": kappa_P,
        "N": N,
        "r_min": float(min_r),
        "min_D": float(min_D),
        "pole_hit": pole_hit,
        "pole_info": pole_info,
        "diverged": diverged,
        "bounce_hit": bounce_hit,
        "bounce_info": bounce_info,
        "max_m_ms": float(max_m_ms),
        "m_ms_at_rminus": float(m_ms_at_rminus) if np.isfinite(m_ms_at_rminus) else np.nan,
        "dist_to_rminus": float(dist_to_rminus),
        "max_sig": float(max_sig),
        "max_R2": float(max_R2),
        "n_roots": n_roots,
        "r_roots": r_roots,
        "c_res_l2": c_res_l2,
        "c_res_max": c_res_max,
    }


def fmt_val(x, prec=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    if isinstance(x, float):
        if abs(x) >= 1e4 or (0 < abs(x) < 1e-3):
            return f"{x:.3e}"
        return f"{x:.{prec}f}"
    return str(x)


def main():
    t0 = time.time()
    kappa_list = [0.0, 1e-3, 1e-2, 3e-2, 1e-1]
    N_main = 150

    print("=== WAVE 9 AGENT 4: FULL SELF-CONSISTENT 2D POLYAKOV DOUBLE-NULL SWEEP ===")
    print(f"Grid: N={N_main}x{N_main}, u_max=0.6, v_max=1.8, r0=1.60, A_phi=0.05, r_c=0.35\n")

    for mode_label, mode in [("UNREGULARIZED EXACT POLYAKOV: D(r) = 1 - kappa_P / r^2", "exact"),
                             ("REGULAR-CORE CUTOFF (r_c=0.35): D_reg(r) = 1 - kappa_P / (r^2 + r_c^2)", "reg")]:
        print(f"--- {mode_label} ---")
        header = f"{'Metric':<8} {'kP':>7} {'r_min':>8} {'min_D':>8} {'Pole?':>6} {'r_pole':>8} {'Bounce?':>7} {'r_bnc':>8} {'m_MS(r-)':>9} {'max_mMS':>9} {'max|R2|':>10} {'Roots':>12}"
        print(header)
        print("-" * len(header))
        for metric in ["Hayward", "F5"]:
            for kP in kappa_list:
                res = run_simulation(metric_name=metric, kappa_P=kP, mode=mode, r_c=0.35, N=N_main)
                r_pole = f"{res['pole_info'][2]:.4f}" if res["pole_info"] else "-"
                r_bnc = f"{res['bounce_info'][2]:.4f}" if res["bounce_info"] else "-"
                roots_str = f"{res['n_roots']} {res['r_roots']}"
                print(
                    f"{metric:<8} {kP:>7.3g} {fmt_val(res['r_min'],4):>8} {fmt_val(res['min_D'],4):>8} "
                    f"{'YES' if res['pole_hit'] else 'NO':>6} {r_pole:>8} "
                    f"{'YES' if res['bounce_hit'] else 'NO':>7} {r_bnc:>8} "
                    f"{fmt_val(res['m_ms_at_rminus'],4):>9} {fmt_val(res['max_m_ms'],4):>9} "
                    f"{fmt_val(res['max_R2'],3):>10} {roots_str:>12}"
                )
        print()

    print("=== GRID CONVERGENCE & CONSTRAINT RESIDUALS (N=100 vs N=200) ===")
    header2 = f"{'Metric':<8} {'Mode':<6} {'kP':>6} {'N':>4} {'r_min':>8} {'m_MS(r-)':>9} {'max_mMS':>9} {'C_v L2':>10} {'C_v max':>10}"
    print(header2)
    print("-" * len(header2))
    for metric in ["Hayward", "F5"]:
        for mode, kP in [("exact", 0.0), ("reg", 1e-2)]:
            for N_test in [100, 200]:
                res = run_simulation(metric_name=metric, kappa_P=kP, mode=mode, r_c=0.35, N=N_test)
                print(
                    f"{metric:<8} {mode:<6} {kP:>6.3g} {N_test:>4d} {fmt_val(res['r_min'],5):>8} "
                    f"{fmt_val(res['m_ms_at_rminus'],5):>9} {fmt_val(res['max_m_ms'],5):>9} "
                    f"{fmt_val(res['c_res_l2'],3):>10} {fmt_val(res['c_res_max'],3):>10}"
                )

    print(f"\nTotal runtime: {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
