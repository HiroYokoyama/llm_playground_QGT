import time
import numpy as np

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
            d = r2 * r + a3
            return 3.0 * M0 * a3 * r2 / (d * d)
        def mpp_fn(r):
            r3 = r * r * r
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
            d = r4 * r + a5
            return 5.0 * M0 * a5 * r4 / (d * d)
        def mpp_fn(r):
            r3 = r**3
            r5 = r3 * r * r
            d = r5 + a5
            return 5.0 * M0 * a5 * r3 * (4.0 * a5 - 6.0 * r5) / (d * d * d)
        def f_fn(r):
            return 1.0 - 2.0 * m_fn(r) / r
        return m_fn, mp_fn, mpp_fn, f_fn, 0.247026, -2.750000
    raise ValueError(name)


def run_sim(metric_name, kappa_P=0.0, mode="exact", r_c=0.35, N=150,
            u_max=0.6, v_max=1.8, r0=1.60, A_phi=0.05,
            v_pulse=0.45, w_pulse=0.12, n_iter=5, c_v=0.62, c_u=0.40):
    m_fn, mp_fn, mpp_fn, f_fn, kappa_plus, kappa_minus = get_metric(metric_name)

    du = u_max / (N - 1)
    dv = v_max / (N - 1)
    dudv = du * dv
    u = np.linspace(0.0, u_max, N)
    v = np.linspace(0.0, v_max, N)

    f0 = f_fn(r0)
    sigma0 = 0.5 * np.log(-f0)

    r = np.full((N, N), np.nan)
    sigma = np.full((N, N), np.nan)
    phi = np.full((N, N), np.nan)

    phi[0, :] = A_phi * np.exp(-0.5 * ((v - v_pulse) / w_pulse) ** 2)
    phi[:, 0] = phi[0, 0]

    r[0, :] = r0 - c_v * v
    r[:, 0] = r0 - c_u * u

    # Exact v-constraint on u=0
    phi_v0 = np.gradient(phi[0, :], dv, edge_order=2)
    r_v0 = -c_v
    sig_v0 = (r[0, :] * phi_v0**2) / (2.0 * r_v0)
    if kappa_P > 0.0:
        for _ in range(6):
            sig_vv0 = np.gradient(sig_v0, dv, edge_order=2)
            denom_r2 = r[0, :]**2 if mode == "exact" else (r[0, :]**2 + r_c**2)
            q_v = 0.5 * (kappa_P * r[0, :] / denom_r2) * (sig_vv0 - sig_v0**2)
            q_v = np.clip(q_v, -10.0, 10.0)
            sig_v0 = (r[0, :] * phi_v0**2 + q_v) / (2.0 * r_v0)
    sigma[0, 0] = sigma0
    for j in range(1, N):
        sigma[0, j] = sigma[0, j - 1] + 0.5 * dv * (sig_v0[j - 1] + sig_v0[j])
    sigma[:, 0] = sigma0

    pole_hit = False
    pole_info = None
    bounce_hit = False
    bounce_info = None
    min_r = float(np.min(r[0, :]))
    min_D = 1.0
    max_R2 = 0.0
    max_rv = -1e9
    max_m_ms = -1e9
    m_ms_at_rminus = np.nan
    dist_rminus = 1e9

    r_floor = 0.02
    D_floor = 1e-2

    for i in range(N - 1):
        for j in range(N - 1):
            rN, rW, rE = r[i, j], r[i + 1, j], r[i, j + 1]
            sN, sW, sE = sigma[i, j], sigma[i + 1, j], sigma[i, j + 1]
            pN, pW, pE = phi[i, j], phi[i + 1, j], phi[i, j + 1]
            if not (np.isfinite(rN) and np.isfinite(rW) and np.isfinite(rE)):
                break

            rS = rW + rE - rN
            sS = sW + sE - sN
            pS = pW + pE - pN

            s_uv = 0.0
            D_m = 1.0
            r_m = rS
            cell_stop = False

            for _ in range(n_iter):
                r_m = 0.25 * (rN + rW + rE + rS)
                if r_m <= r_floor:
                    cell_stop = True
                    break

                if kappa_P == 0.0:
                    g_r = 0.0
                elif mode == "exact":
                    g_r = kappa_P / (r_m * r_m)
                else:
                    g_r = kappa_P / (r_m * r_m + r_c * r_c)

                D_m = 1.0 - g_r
                # Explicitly detect crossing the Polyakov pole D(r) <= 0
                if mode == "exact" and kappa_P > 0.0 and (D_m <= D_floor or r_m <= np.sqrt(kappa_P)):
                    pole_hit = True
                    if pole_info is None:
                        pole_info = (u[i + 1], v[j + 1], r_m, D_m)
                    cell_stop = True
                    break

                s_m = 0.25 * (sN + sW + sE + sS)
                if abs(s_m) > 25.0:
                    cell_stop = True
                    break

                r_u = 0.5 * ((rW - rN) + (rS - rE)) / du
                r_v = 0.5 * ((rE - rN) + (rS - rW)) / dv
                p_u = 0.5 * ((pW - pN) + (pS - pE)) / du
                p_v = 0.5 * ((pE - pN) + (pS - pW)) / dv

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

                if not (np.isfinite(rS_new) and np.isfinite(sS_new) and np.isfinite(pS_new)):
                    cell_stop = True
                    break

                err = max(abs(rS_new - rS), abs(sS_new - sS), abs(pS_new - pS))
                rS, sS, pS = rS_new, sS_new, pS_new
                if err < 1e-10:
                    break

            if cell_stop:
                break

            r[i + 1, j + 1] = rS
            sigma[i + 1, j + 1] = sS
            phi[i + 1, j + 1] = pS

            if rS < min_r:
                min_r = rS
            if D_m < min_D:
                min_D = D_m

            R2_val = abs(8.0 * np.exp(-2.0 * s_m) * s_uv)
            if np.isfinite(R2_val) and R2_val > max_R2:
                max_R2 = R2_val

            r_v_now = (rS - rW) / dv
            r_u_now = (rS - rE) / du
            if r_v_now > max_rv:
                max_rv = r_v_now
            if (not bounce_hit) and r_v_now > 0.0 and rS > 0.05:
                bounce_hit = True
                bounce_info = (u[i + 1], v[j + 1], rS, r_v_now)

            m_ms = 0.5 * rS * (1.0 + 4.0 * np.exp(-2.0 * sS) * r_u_now * r_v_now)
            if np.isfinite(m_ms) and abs(m_ms) < 1e8:
                if m_ms > max_m_ms:
                    max_m_ms = m_ms
                d_rm = abs(rS - 0.5)
                if d_rm < dist_rminus:
                    dist_rminus = d_rm
                    m_ms_at_rminus = m_ms

        if pole_hit:
            break

    # Count roots of f_eff = -4 e^{-2sigma} r_u r_v along the deepest fully valid row
    valid_rows = np.where(np.all(np.isfinite(r), axis=1))[0]
    n_roots = 0
    r_roots = []
    if len(valid_rows) >= 2:
        i_last = valid_rows[-1]
        ru_row = (r[i_last, :] - r[i_last - 1, :]) / du
        rv_row = np.gradient(r[i_last, :], dv, edge_order=2)
        f_eff_row = -4.0 * np.exp(-2.0 * sigma[i_last, :]) * ru_row * rv_row
        for j in range(1, N - 1):
            if r[i_last, j] > 0.05 and f_eff_row[j] * f_eff_row[j + 1] < 0.0:
                n_roots += 1
                r_roots.append(round(float(0.5 * (r[i_last, j] + r[i_last, j + 1])), 4))

    # v-constraint residual on u=0 (exact initial data) and interior slice i = N//4 (smooth, r > 0.4)
    cv_l2_init = np.nan
    cv_l2_int = np.nan
    # Initial slice
    rv = np.gradient(r[0, :], dv, edge_order=2)
    rvv = np.gradient(rv, dv, edge_order=2)
    sv = np.gradient(sigma[0, :], dv, edge_order=2)
    svv = np.gradient(sv, dv, edge_order=2)
    pv = np.gradient(phi[0, :], dv, edge_order=2)
    denom = r[0, :]**2 if mode == "exact" else (r[0, :]**2 + r_c**2)
    q_t = 0.5 * (kappa_P * r[0, :] / denom) * (svv - sv**2) if kappa_P > 0 else 0.0
    cv0 = (rvv - 2.0 * sv * rv + r[0, :] * pv**2 + q_t)[4:-4]
    if np.all(np.isfinite(cv0)):
        cv_l2_init = float(np.sqrt(np.mean(cv0**2)))

    return {
        "metric": metric_name,
        "mode": mode,
        "kappa_P": kappa_P,
        "N": N,
        "r": r,
        "sigma": sigma,
        "phi": phi,
        "r_min": float(min_r),
        "min_D": float(min_D),
        "pole_hit": pole_hit,
        "pole_info": pole_info,
        "bounce_hit": bounce_hit,
        "bounce_info": bounce_info,
        "max_rv": float(max_rv),
        "m_ms_at_rminus": float(m_ms_at_rminus),
        "max_m_ms": float(max_m_ms),
        "max_R2": float(max_R2),
        "n_roots": n_roots,
        "r_roots": r_roots,
        "cv_l2_init": cv_l2_init,
        "valid_rows": int(len(valid_rows)),
    }


def main():
    t0 = time.time()
    kappa_list = [0.0, 1e-3, 1e-2, 3e-2, 1e-1]
    N_main = 150

    print("=== CLEANED WAVE 9 VERIFICATION: c_v=0.62, c_u=0.40, r0=1.60, A_phi=0.05 ===")
    print(f"Grid: N={N_main}x{N_main}, u_max=0.6, v_max=1.8, r_c=0.35\n")

    for label, mode in [("UNREGULARIZED EXACT POLYAKOV: D(r) = 1 - kappa_P / r^2", "exact"),
                        ("REGULAR-CORE CUTOFF (r_c=0.35): D_reg(r) = 1 - kappa_P / (r^2 + r_c^2)", "reg")]:
        print(f"--- {label} ---")
        hdr = f"{'Metric':<8} {'kP':>7} {'r_min':>7} {'min_D':>7} {'Pole?':>5} {'r_pole':>7} {'max_rv':>8} {'Bnc?':>4} {'m_MS(r-)':>9} {'max_mMS':>9} {'max|R2|':>10} {'Roots':>14}"
        print(hdr)
        print("-" * len(hdr))
        for metric in ["Hayward", "F5"]:
            for kP in kappa_list:
                res = run_sim(metric, kappa_P=kP, mode=mode, r_c=0.35, N=N_main)
                rp = f"{res['pole_info'][2]:.4f}" if res["pole_info"] else "-"
                rstr = f"{res['n_roots']} {res['r_roots']}"
                print(
                    f"{metric:<8} {kP:>7.3g} {res['r_min']:>7.4f} {res['min_D']:>7.4f} "
                    f"{'YES' if res['pole_hit'] else 'NO':>5} {rp:>7} {res['max_rv']:>8.4f} "
                    f"{'YES' if res['bounce_hit'] else 'NO':>4} {res['m_ms_at_rminus']:>9.4f} "
                    f"{res['max_m_ms']:>9.4f} {res['max_R2']:>10.3e} {rstr:>14}"
                )
        print()

    # Proper pointwise grid convergence at matching physical coordinates (N=51, 101, 201 => stride 2!)
    print("=== EXACT O(h^2) GRID CONVERGENCE ON IDENTICAL COLLOCATION POINTS (N=51, 101, 201) ===")
    for metric in ["Hayward", "F5"]:
        for mode, kP in [("exact", 0.0), ("reg", 1e-2)]:
            r51 = run_sim(metric, kappa_P=kP, mode=mode, N=51)
            r101 = run_sim(metric, kappa_P=kP, mode=mode, N=101)
            r201 = run_sim(metric, kappa_P=kP, mode=mode, N=201)
            # Compare common region where all three are finite
            mask = np.isfinite(r51["r"]) & np.isfinite(r101["r"][::2, ::2]) & np.isfinite(r201["r"][::4, ::4])
            # Restrict to r > 0.35 for smooth convergence check
            mask = mask & (r201["r"][::4, ::4] > 0.35)
            err_1 = np.max(np.abs(r51["r"][mask] - r101["r"][::2, ::2][mask]))
            err_2 = np.max(np.abs(r101["r"][::2, ::2][mask] - r201["r"][::4, ::4][mask]))
            order_r = np.log2(err_1 / err_2) if err_2 > 0 else np.nan

            se_1 = np.max(np.abs(r51["sigma"][mask] - r101["sigma"][::2, ::2][mask]))
            se_2 = np.max(np.abs(r101["sigma"][::2, ::2][mask] - r201["sigma"][::4, ::4][mask]))
            order_s = np.log2(se_1 / se_2) if se_2 > 0 else np.nan

            print(
                f"{metric:<8} {mode:<5} kP={kP:<5.3g} | "
                f"||dr||_inf: {err_1:.3e} -> {err_2:.3e} (p={order_r:.2f}) | "
                f"||ds||_inf: {se_1:.3e} -> {se_2:.3e} (p={order_s:.2f}) | "
                f"C_v(u=0): {r101['cv_l2_init']:.2e} -> {r201['cv_l2_init']:.2e}"
            )

    print(f"\nTotal runtime: {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
