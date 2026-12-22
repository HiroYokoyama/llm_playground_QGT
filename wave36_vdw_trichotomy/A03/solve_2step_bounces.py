#!/usr/bin/env python3
"""
High-precision 2-field 3D bounce action solver (S_3(T)/T = 140) and
exact GW spectrum + LISA/DECIGO/BBO SNRs for the 2-step FOPT benchmarks
found in Region A (W35-safe lam_Hp = 0.70) and Region B (lam_Hp = 1.50).
"""

import json
import math
import numpy as np
from scipy import interpolate, optimize
import ewpt_w36_a3 as base
from ewpt_w36_a3_refined import SW35Renormalized


def shoot_1d_robust(V_func, s_false, s_true, n_iter=60):
    """Robust RK4 overshoot/undershoot solver with adaptive r_max for 2-step barriers."""
    L = abs(s_true - s_false)
    if L < 1.0:
        return None
    sgn = 1.0 if s_true > s_false else -1.0

    s_grid = np.linspace(min(s_false, s_true) - 0.1 * L, max(s_false, s_true) + 0.1 * L, 500)
    v_false = float(V_func(s_false))
    v_grid = np.array([float(V_func(float(s))) - v_false for s in s_grid])
    v_spl = interpolate.CubicSpline(s_grid, v_grid)
    dv_spl = v_spl.derivative(1)
    d2v_spl = v_spl.derivative(2)

    seg = np.linspace(s_false, s_true, 200)
    v_seg = v_spl(seg)
    v_bar = float(np.max(v_seg))
    i_bar = int(np.argmax(v_seg))
    s_bar = float(seg[i_bar])
    if v_bar <= 0.0:
        return None
    # True vacuum must be deeper than false vacuum
    if float(v_spl(s_true)) >= 0.0:
        return None

    # Use curvature scale from barrier height and path length
    m_bar = math.sqrt(max(1.0, 2.0 * v_bar / (0.25 * L)**2))
    m_false = math.sqrt(max(1.0, abs(float(d2v_spl(s_false)))))
    m_eff = 0.5 * (m_bar + m_false)
    dr = 0.015 / m_eff
    r_max = 30.0 / m_eff

    def integrate_shot(s0):
        r = 1e-4 / m_eff
        dv0 = float(dv_spl(s0))
        s = s0 + (1.0 / 6.0) * dv0 * r * r
        ds = (1.0 / 3.0) * dv0 * r
        rs = [0.0, r]
        ss = [s0, s]
        dss = [0.0, ds]
        n_steps = int(r_max / dr)
        s_lo = min(s_false, s_true) - 0.1 * L
        s_hi = max(s_false, s_true) + 0.1 * L
        for _ in range(n_steps):
            def f(rr, y1, y2):
                return y2, float(dv_spl(y1)) - (2.0 / rr) * y2
            k1a, k1b = f(r, s, ds)
            k2a, k2b = f(r + 0.5 * dr, s + 0.5 * dr * k1a, ds + 0.5 * dr * k1b)
            k3a, k3b = f(r + 0.5 * dr, s + 0.5 * dr * k2a, ds + 0.5 * dr * k2b)
            k4a, k4b = f(r + dr, s + dr * k3a, ds + dr * k3b)
            s_new = s + (dr / 6.0) * (k1a + 2 * k2a + 2 * k3a + k4a)
            ds_new = ds + (dr / 6.0) * (k1b + 2 * k2b + 2 * k3b + k4b)
            r_new = r + dr
            if sgn * (s_new - s_false) < 0.0:
                return 1, np.array(rs), np.array(ss), np.array(dss)
            if sgn * ds_new > 0.0 and sgn * (s_new - s_false) > 0.005 * L:
                return -1, np.array(rs), np.array(ss), np.array(dss)
            if s_new < s_lo or s_new > s_hi:
                return (1 if sgn * (s_new - s_false) < 0 else -1), np.array(rs), np.array(ss), np.array(dss)
            r, s, ds = r_new, s_new, ds_new
            rs.append(r)
            ss.append(s)
            dss.append(ds)
        return (-1 if sgn * (s - s_false) > 0.02 * L else 0), np.array(rs), np.array(ss), np.array(dss)

    # First find a point close to s_true that overshoots
    u_lo = None
    for u_try in [-4.0, -8.0, -14.0, -20.0, -26.0, -32.0]:
        s0_try = s_true - sgn * L * math.exp(u_try)
        st, _, _, _ = integrate_shot(s0_try)
        if st == 1:
            u_lo = u_try
            break
    if u_lo is None:
        return None

    # Find u_hi that undershoots
    u_hi = math.log(max(1e-3, abs(s_true - s_bar) / L))
    if u_hi <= u_lo:
        u_hi = math.log(0.95)
    st_hi, _, _, _ = integrate_shot(s_true - sgn * L * math.exp(u_hi))
    if st_hi != -1:
        u_hi = math.log(0.99)

    best = None
    for _ in range(n_iter):
        u_mid = 0.5 * (u_lo + u_hi)
        s0_mid = s_true - sgn * L * math.exp(u_mid)
        st, rs, ss, dss = integrate_shot(s0_mid)
        best = (rs, ss, dss)
        if st == 1:
            u_lo = u_mid
        elif st == -1:
            u_hi = u_mid
        else:
            break
        if abs(u_hi - u_lo) < 1e-4:
            break

    rs, ss, dss = best
    vs = np.array([float(v_spl(float(x))) for x in ss])
    S3 = float(np.trapezoid(4.0 * math.pi * rs**2 * (0.5 * dss**2 + vs), rs))
    if S3 <= 0.0 or not math.isfinite(S3):
        return None
    return S3, rs, ss, dss


def compute_bounce_2field(model, T, p_false, p_true, deform_steps=6):
    """2-field bounce action along curved path (quarter-ellipse init + deformation)."""
    pf = np.array(p_false, dtype=float)
    pt = np.array(p_true, dtype=float)
    # Try both straight line and quarter-ellipse (which goes smoothly around the (0,0) hill!)
    n_pts = 41
    ts = np.linspace(0.0, 1.0, n_pts)
    init_paths = [
        np.outer(1.0 - ts, pf) + np.outer(ts, pt),
        np.column_stack([
            pf[0] + (pt[0] - pf[0]) * np.sin(0.5 * math.pi * ts),
            pf[1] + (pt[1] - pf[1]) * (1.0 - np.cos(0.5 * math.pi * ts)),
        ]),
    ]

    best_overall = None
    for path in init_paths:
        pts = path.copy()
        for it in range(deform_steps + 1):
            diffs = np.diff(pts, axis=0)
            s_arr = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
            L_tot = float(s_arr[-1])
            hx = interpolate.CubicSpline(s_arr, pts[:, 0])
            px = interpolate.CubicSpline(s_arr, pts[:, 1])
            res = shoot_1d_robust(lambda s: model.V_eff(float(hx(s)), float(px(s)), T), 0.0, L_tot)
            if res is None:
                break
            S3, rs, ss, dss = res
            if best_overall is None or S3 < best_overall:
                best_overall = S3
            if it == deform_steps:
                break
            ds_dr_spl = interpolate.interp1d(ss, np.abs(dss), bounds_error=False, fill_value=0.0)
            dh, dp = hx.derivative(1)(s_arr), px.derivative(1)(s_arr)
            d2h, d2p = hx.derivative(2)(s_arr), px.derivative(2)(s_arr)
            eps = 0.25
            new_pts = pts.copy()
            for k in range(1, n_pts - 1):
                t_vec = np.array([dh[k], dp[k]])
                tn = np.linalg.norm(t_vec)
                if tn < 1e-12:
                    continue
                t_hat = t_vec / tn
                n_hat = np.array([-t_hat[1], t_hat[0]])
                hk, pk = pts[k, 0], pts[k, 1]
                gx = (model.V_eff(hk + eps, pk, T) - model.V_eff(hk - eps, pk, T)) / (2.0 * eps)
                gy = (model.V_eff(hk, pk + eps, T) - model.V_eff(hk, pk - eps, T)) / (2.0 * eps)
                grad_perp = gx * n_hat[0] + gy * n_hat[1]
                k_perp = d2h[k] * n_hat[0] + d2p[k] * n_hat[1]
                kin = float(ds_dr_spl(s_arr[k]))**2
                F_n = kin * k_perp - grad_perp
                scale = max(1.0, abs(grad_perp) + abs(kin * k_perp) + 1e4)
                delta = 0.20 * (0.06 * L_tot) * (F_n / scale)
                new_pts[k] = pts[k] + delta * n_hat
                new_pts[k, 0] = max(0.0, new_pts[k, 0])
            pts = new_pts
    return best_overall


def analyze_2step(label, mp, lhp, mu3, lp):
    print(f"\n=== {label} (M_phi={mp}, lam_Hp={lhp}, mu_3={mu3}, lam_p={lp}) ===")
    m = SW35Renormalized(mp, lhp, mu3, lam_p=lp)
    if not m.valid:
        print(f"  INVALID: {m.invalid_reason}")
        return {'label': label, 'valid': False, 'reason': m.invalid_reason}

    # Find T_c
    T_grid = np.linspace(25.0, 200.0, 36)
    idx_c = None
    prev_dV = None
    for i, T in enumerate(T_grid):
        sm, bm = m.find_minima_at_T(float(T))
        dV = bm[2] - sm[2]
        if prev_dV is not None and prev_dV <= 0.0 and dV > 0.0 and bm[0] > 20.0:
            idx_c = i - 1
            break
        prev_dV = dV
    if idx_c is None:
        print("  No T_c found.")
        return {'label': label, 'valid': True, 'has_fopt': False}

    T_c = float(optimize.brentq(
        lambda T: m.find_minima_at_T(float(T))[1][2] - m.find_minima_at_T(float(T))[0][2],
        float(T_grid[idx_c]), float(T_grid[idx_c + 1]), xtol=0.05
    ))
    sm_c, bm_c = m.find_minima_at_T(T_c)
    print(f"  T_c = {T_c:.2f} GeV, v_c = {bm_c[0]:.2f} GeV, v_c/T_c = {bm_c[0]/T_c:.3f}, phi_sym = {sm_c[1]:.1f} GeV")

    # Compute S_3(T)/T curve below T_c
    T_scan = np.linspace(T_c - 1.5, max(12.0, T_c - 65.0), 22)
    s3_curve = []
    bracket = None
    prev = None
    for T in T_scan:
        T = float(T)
        sm, bm = m.find_minima_at_T(T)
        if bm[2] >= sm[2]:
            continue
        S3 = compute_bounce_2field(m, T, (sm[0], sm[1]), (bm[0], bm[1]), deform_steps=3)
        if S3 is None:
            continue
        val = S3 / T
        s3_curve.append((T, val))
        print(f"    T={T:6.2f} GeV -> S_3/T = {val:8.2f} (dV={(sm[2]-bm[2]):.3e})")
        if prev is not None and prev[1] > 140.0 and val <= 140.0:
            bracket = (T, prev[0])
            break
        if prev is None and val <= 140.0:
            bracket = (T, T_c - 0.1)
            break
        prev = (T, val)

    if bracket is None:
        print(f"  SUPERCOOLED / NO NUCLEATION (min S_3/T = {min((x[1] for x in s3_curve), default=None)})")
        return {
            'label': label, 'valid': True, 'has_fopt': True, 'nucleated': False,
            'M_phi': mp, 'lam_Hp': lhp, 'mu_3': mu3, 'lam_p': lp,
            'T_c': T_c, 'v_c': bm_c[0], 'vc_Tc': bm_c[0] / T_c,
            'phi_sym_c': sm_c[1],
            'sin_theta': m.sin_theta, 'delta_kappa_lam_tot': m.delta_kappa_lambda_tot,
            'delta_sigma_Zh_tree': m.delta_sigma_Zh,
            's3_curve': s3_curve,
        }

    # Refine T_n
    T_n = float(optimize.brentq(
        lambda T: (compute_bounce_2field(m, float(T),
                   m.find_minima_at_T(float(T))[0][:2],
                   m.find_minima_at_T(float(T))[1][:2],
                   deform_steps=4) / float(T)) - 140.0,
        bracket[0], bracket[1], xtol=0.05, maxiter=20
    ))
    sm_n, bm_n = m.find_minima_at_T(T_n)
    v_n = bm_n[0]
    vn_Tn = v_n / T_n

    # Compute beta/H_* and alpha_PT
    dT = max(0.08, 0.004 * T_n)
    T_p, T_m = min(T_c - 0.05, T_n + dT), max(8.0, T_n - dT)
    sm_p, bm_p = m.find_minima_at_T(T_p)
    sm_m, bm_m = m.find_minima_at_T(T_m)
    S3_p = compute_bounce_2field(m, T_p, sm_p[:2], bm_p[:2], deform_steps=4)
    S3_m = compute_bounce_2field(m, T_m, sm_m[:2], bm_m[:2], deform_steps=4)
    beta_H = float(T_n * ((S3_p / T_p) - (S3_m / T_m)) / (T_p - T_m))
    dV_n = sm_n[2] - bm_n[2]
    dV_p = sm_p[2] - bm_p[2]
    dV_m = sm_m[2] - bm_m[2]
    d_dV_dT = (dV_p - dV_m) / (T_p - T_m)
    rho_rad = (math.pi**2 / 30.0) * base.G_STAR * T_n**4
    alpha = float((dV_n - 0.25 * T_n * d_dV_dT) / rho_rad)
    alpha_lat = float((dV_n - T_n * d_dV_dT) / rho_rad)

    gw95 = base.compute_snrs(T_n, alpha, beta_H, v_w=0.95)
    gw60 = base.compute_snrs(T_n, alpha, beta_H, v_w=0.60)
    print(f"  *** NUCLEATED! T_n={T_n:.2f} GeV, v_n/T_n={vn_Tn:.3f}, alpha={alpha:.4f}, beta/H_*={beta_H:.1f} ***")
    print(f"  *** GW (v_w=0.95): Om_pk={gw95['Omega_peak_h2']:.2e} @ {gw95['f_peak_Hz']:.2e} Hz | "
          f"SNR LISA(4yr)={gw95['SNR_LISA_4yr']:.2f} (3yr eff={gw95['SNR_LISA_3yr_eff']:.2f}), "
          f"DECIGO={gw95['SNR_DECIGO_4yr']:.2e}, BBO={gw95['SNR_BBO_4yr']:.2e} ***")
    print(f"  *** GW (v_w=0.60): Om_pk={gw60['Omega_peak_h2']:.2e} @ {gw60['f_peak_Hz']:.2e} Hz | "
          f"SNR LISA(4yr)={gw60['SNR_LISA_4yr']:.2f}, DECIGO={gw60['SNR_DECIGO_4yr']:.2e}, BBO={gw60['SNR_BBO_4yr']:.2e} ***")
    print(f"  *** Colliders: sin_theta={m.sin_theta:+.4f}, dk_lam={m.delta_kappa_lambda_tot:+.4f}, dsig_Zh={m.delta_sigma_Zh:+.4f} ***")

    return {
        'label': label, 'valid': True, 'has_fopt': True, 'nucleated': True,
        'M_phi': mp, 'lam_Hp': lhp, 'mu_3': mu3, 'lam_p': lp,
        'T_c': T_c, 'v_c': bm_c[0], 'vc_Tc': bm_c[0] / T_c,
        'T_n': T_n, 'v_n': v_n, 'vn_Tn': vn_Tn,
        'phi_sym_n': sm_n[1], 'phi_brk_n': bm_n[1],
        'alpha': alpha, 'alpha_latent': alpha_lat, 'beta_H': beta_H,
        'gw_vw095': gw95, 'gw_vw060': gw60,
        'sin_theta': m.sin_theta,
        'delta_kappa_lam_tree': m.delta_kappa_lambda,
        'delta_kappa_lam_1loop_phi': m.delta_kappa_lambda_1loop_phi,
        'delta_kappa_lam_tot': m.delta_kappa_lambda_tot,
        'delta_sigma_Zh_tree': m.delta_sigma_Zh,
        's3_curve': s3_curve,
    }


def main():
    cases = [
        ("A5_2step_120_l07_p01",  120.0, 0.70, 0.0, 0.10),
        ("A6_2step_130_l07_p005", 130.0, 0.70, 0.0, 0.05),
        ("B3_2step_200_l15_p01",  200.0, 1.50, 0.0, 0.10),
    ]
    results = [analyze_2step(*c) for c in cases]
    with open('/working_dir/c_95e26e162b7204d5/sw35_2step_bounces.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\nSaved 2-step bounce results to sw35_2step_bounces.json.")

if __name__ == '__main__':
    main()
