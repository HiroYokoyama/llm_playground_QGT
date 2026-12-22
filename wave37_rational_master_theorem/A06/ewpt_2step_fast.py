import json
import time
import csv
import math
import numpy as np
from scipy.interpolate import CubicSpline
from ewpt_2step_scan import (
    XSMModel, gw_snr, V_EW, G_STAR,
)

def solve_1d_bounce_fast(V_func, phi_false, phi_true, n_grid=200, n_shoot=30):
    """
    Ultra-fast 1D bounce solver using plain Python float lists (zero scipy call overhead
    inside the RK4 shooting loop). ~50x faster than CubicSpline scalar calls.
    """
    L = abs(phi_true - phi_false)
    if L < 1.0:
        return None
    sgn = 1.0 if phi_true > phi_false else -1.0
    s_grid = np.linspace(0.0, L, n_grid)
    v_grid = V_func(phi_false + sgn * s_grid)
    v_grid = v_grid - v_grid[0]
    v_true = float(v_grid[-1])
    if v_true >= 0.0:
        return None

    v_max_idx = int(np.argmax(v_grid))
    v_max = float(v_grid[v_max_idx])
    if v_max <= 1e-4:
        return None
    neg_after = np.where(v_grid[v_max_idx:] < 0.0)[0]
    if len(neg_after) == 0:
        return None
    s_exit = float(s_grid[v_max_idx + int(neg_after[0])])

    v_scale = max(v_max, abs(v_true), 1.0)
    s3_pref = (L**3) / math.sqrt(v_scale)
    N = n_grid - 1
    vh_arr = (v_grid / v_scale).tolist()
    # Precompute dvh/du at grid intervals (piecewise constant / central diff)
    dvh_arr = (np.gradient(v_grid / v_scale) * N).tolist()

    def v_hat(u):
        if u <= 0.0:
            return vh_arr[0]
        if u >= 1.0:
            return vh_arr[N]
        x = u * N
        i = int(x)
        f = x - i
        return vh_arr[i] * (1.0 - f) + vh_arr[i + 1] * f

    def dv_hat(u):
        if u <= 0.0:
            return dvh_arr[0]
        if u >= 1.0:
            return dvh_arr[N]
        x = u * N
        i = int(x)
        f = x - i
        return dvh_arr[i] * (1.0 - f) + dvh_arr[i + 1] * f

    u_lo = s_exit / L
    u_hi = 1.0
    if u_lo >= u_hi - 1e-6:
        return None

    def shoot(u0, return_action=False):
        r = 1e-4
        dv0 = dv_hat(u0)
        u = u0 + (1.0/6.0)*dv0*r*r
        du = (1.0/3.0)*dv0*r
        dr = 0.03
        s3_int = 0.0
        for _ in range(500):
            k1u = du
            k1v = dv_hat(u) - 2.0*du/r
            r2 = r + 0.5*dr
            u2 = u + 0.5*dr*k1u
            du2 = du + 0.5*dr*k1v
            k2u = du2
            k2v = dv_hat(u2) - 2.0*du2/r2
            u3 = u + 0.5*dr*k2u
            du3 = du + 0.5*dr*k2v
            k3u = du3
            k3v = dv_hat(u3) - 2.0*du3/r2
            r4 = r + dr
            u4 = u + dr*k3u
            du4 = du + dr*k3v
            k4u = du4
            k4v = dv_hat(u4) - 2.0*du4/r4
            u_new = u + (dr/6.0)*(k1u + 2.0*k2u + 2.0*k3u + k4u)
            du_new = du + (dr/6.0)*(k1v + 2.0*k2v + 2.0*k3v + k4v)
            if return_action:
                rm = 0.5*(r + r4)
                um = 0.5*(u + u_new)
                dum = 0.5*(du + du_new)
                s3_int += 12.566370614359172 * rm * rm * dr * (0.5*dum*dum + v_hat(um))
            if u_new < 0.0:
                return ("overshoot", s3_int) if return_action else "overshoot"
            if du_new > 0.0 and u_new < u0:
                return ("undershoot", s3_int) if return_action else "undershoot"
            if u_new < 1e-3 and abs(du_new) < 1e-3:
                return ("converged", s3_int) if return_action else "converged"
            if u_new > 1.05:
                return ("undershoot", s3_int) if return_action else "undershoot"
            u, du, r = u_new, du_new, r4
            if dr < 0.16:
                dr *= 1.025
        return ("undershoot", s3_int) if return_action else "undershoot"

    if shoot(u_hi - 1e-4) != "overshoot":
        found_ov = False
        for logd in (-4, -5, -6, -7, -8, -9, -10, -11, -12):
            u_try = 1.0 - 10.0**logd
            if shoot(u_try) == "overshoot":
                u_hi = u_try
                found_ov = True
                break
        if not found_ov:
            sigma = float(np.trapezoid(np.sqrt(2.0*np.maximum(v_grid, 0.0)), s_grid))
            return 16.0*math.pi/3.0 * (sigma**3) / (v_true**2)

    if shoot(u_lo) == "overshoot":
        _, s3_hat = shoot(u_lo, return_action=True)
        return max(0.0, float(s3_hat * s3_pref))

    lo, hi = u_lo, u_hi
    for _ in range(n_shoot):
        mid = 0.5*(lo + hi)
        if mid == lo or mid == hi:
            break
        st = shoot(mid)
        if st == "overshoot":
            hi = mid
        elif st == "converged":
            lo = hi = mid
            break
        else:
            lo = mid

    _, s3_hat = shoot(0.5*(lo + hi), return_action=True)
    if s3_hat <= 0.0:
        sigma = float(np.trapezoid(np.sqrt(2.0*np.maximum(v_grid, 0.0)), s_grid))
        return 16.0*math.pi/3.0 * (sigma**3) / (v_true**2)
    return float(s3_hat * s3_pref)

def solve_2d_bounce_fast(model, T, p_false, p_true, n_pts=33, n_iter=6):
    pf = np.array(p_false, dtype=float)
    pt = np.array(p_true, dtype=float)
    t_param = np.linspace(0.0, 1.0, n_pts)
    pts = pf[None, :] * (1.0 - t_param[:, None]) + pt[None, :] * t_param[:, None]

    def eval_along(s_vals, path_pts):
        ds = np.sqrt(np.sum(np.diff(path_pts, axis=0)**2, axis=1))
        arc = np.concatenate([[0.0], np.cumsum(ds)])
        return model.V(np.interp(s_vals, arc, path_pts[:, 0]), np.interp(s_vals, arc, path_pts[:, 1]), T)

    def arc_len(path_pts):
        return float(np.sum(np.sqrt(np.sum(np.diff(path_pts, axis=0)**2, axis=1))))

    L1 = arc_len(pts)
    s3_1d = solve_1d_bounce_fast(lambda s: eval_along(s, pts), 0.0, L1)
    if s3_1d is None:
        return None, None

    best_s3 = s3_1d
    eps_g = 0.25
    step_scale = 0.16
    for _ in range(n_iter):
        hi, pi = pts[1:-1, 0], pts[1:-1, 1]
        gh = (model.V(hi + eps_g, pi, T) - model.V(hi - eps_g, pi, T)) / (2.0*eps_g)
        gp = (model.V(hi, pi + eps_g, T) - model.V(hi, pi - eps_g, T)) / (2.0*eps_g)
        grad = np.column_stack([gh, gp])
        tang = pts[2:, :] - pts[:-2, :]
        tang /= np.sqrt(np.sum(tang**2, axis=1, keepdims=True)) + 1e-12
        n_force = -(grad - np.sum(grad*tang, axis=1, keepdims=True)*tang)
        max_f = float(np.max(np.sqrt(np.sum(n_force**2, axis=1)))) + 1e-12
        delta = step_scale * (n_force / max_f) * min(L1 * 0.08, 12.0)

        cand = pts.copy()
        cand[1:-1, :] = pts[1:-1, :] + delta
        cand[:, 0] = np.maximum(cand[:, 0], 0.0)
        cand[1:-1, :] = 0.7*cand[1:-1, :] + 0.15*(cand[:-2, :] + cand[2:, :])
        ds = np.sqrt(np.sum(np.diff(cand, axis=0)**2, axis=1))
        arc = np.concatenate([[0.0], np.cumsum(ds)])
        arc_u = np.linspace(0.0, arc[-1], n_pts)
        cand_u = np.column_stack([np.interp(arc_u, arc, cand[:, 0]), np.interp(arc_u, arc, cand[:, 1])])
        s3_c = solve_1d_bounce_fast(lambda s: eval_along(s, cand_u), 0.0, arc[-1])
        if s3_c is not None and s3_c < best_s3:
            best_s3, pts, L1 = s3_c, cand_u, arc[-1]
        else:
            step_scale *= 0.6
            if step_scale < 0.01:
                break
    return float(best_s3), float(s3_1d)

def analyze_point_fast(M_phi, lam_Hp, lam_p, mu3=0.0, scheme="AE", mu_T_factor=7.0555, do_2d=True):
    m = XSMModel(M_phi, lam_Hp, lam_p, mu3=mu3, scheme=scheme, mu_T_factor=mu_T_factor)
    if not m.t0_global_ew_ok():
        return {"status": "T0_SINGLET_GLOBAL", "M_phi": M_phi, "lam_Hp": lam_Hp, "lam_p": lam_p, "mu3": mu3}

    # Descending T scan to find 2-step T_c: (0, w) -> (v, 0)
    Ts = np.linspace(210.0, 30.0, 37)
    prev_diff = None
    prev_T = None
    Tc = None
    for T in Ts:
        (hm, vh), (wm, vw) = m.find_minima_axes(T)
        if abs(wm) > 10.0:
            if hm > 20.0:
                diff = vh - vw
                if prev_diff is not None and prev_diff > 0.0 and diff <= 0.0:
                    Tc = float(prev_T + (T - prev_T) * prev_diff / (prev_diff - diff))
                    break
                prev_diff = diff
                prev_T = float(T)
            else:
                prev_diff = 1e9
                prev_T = float(T)

    if Tc is None:
        return {"status": "NO_2STEP_TC", "M_phi": M_phi, "lam_Hp": lam_Hp, "lam_p": lam_p, "mu3": mu3}

    T_scan = np.linspace(Tc - 1.5, max(15.0, Tc - 85.0), 32)
    min_s3T_1d, min_s3T_2d = 1e9, 1e9
    Tn, best_T = None, None
    prev_T, prev_s3T = None, None
    records = []

    for T in T_scan:
        (hm, vh), (wm, vw) = m.find_minima_axes(T)
        if hm < 20.0 or abs(wm) < 5.0:
            break
        if vh >= vw:
            continue

        if do_2d:
            s3_2d, s3_1d = solve_2d_bounce_fast(m, T, (0.0, wm), (hm, 0.0))
        else:
            L = math.hypot(hm, wm)
            s3_1d = solve_1d_bounce_fast(lambda s: m.V((s/L)*hm, (1.0 - s/L)*wm, T), 0.0, L)
            s3_2d = s3_1d

        if s3_1d is None or s3_2d is None:
            continue

        s3T_1d, s3T_2d = s3_1d / T, s3_2d / T
        records.append((float(T), float(s3T_1d), float(s3T_2d)))
        if s3T_1d < min_s3T_1d:
            min_s3T_1d = s3T_1d
        if s3T_2d < min_s3T_2d:
            min_s3T_2d, best_T = s3T_2d, float(T)

        if s3T_2d <= 140.0 and Tn is None:
            if prev_s3T is not None and prev_s3T > 140.0:
                frac = (prev_s3T - 140.0) / (prev_s3T - s3T_2d)
                Tn = float(prev_T + frac * (T - prev_T))
            else:
                Tn = float(T)
            break
        prev_T, prev_s3T = float(T), float(s3T_2d)

    out = {
        "status": "NUCLEATING" if Tn is not None else "NO_NUCLEATION",
        "M_phi": M_phi, "lam_Hp": lam_Hp, "lam_p": lam_p, "mu3": mu3,
        "scheme": scheme, "mu_T_factor": mu_T_factor,
        "mu_p2": float(m.mu_p2),
        "Tc_GeV": float(Tc),
        "min_S3T_1D": float(min_s3T_1d) if min_s3T_1d < 1e8 else None,
        "min_S3T_2D": float(min_s3T_2d) if min_s3T_2d < 1e8 else None,
        "best_T_GeV": best_T,
    }

    if Tn is not None:
        dT = 0.25
        (hm0, vh0), (wm0, vw0) = m.find_minima_axes(Tn)
        (hmp, vhp), (wmp, vwp) = m.find_minima_axes(Tn + dT)
        (hmm, vhm), (wmm, vwm) = m.find_minima_axes(Tn - dT)
        dV0 = vw0 - vh0
        ddV_dT = ((vwp - vhp) - (vwm - vhm)) / (2.0 * dT)
        rho_rad = (np.pi**2 / 30.0) * G_STAR * Tn**4
        alpha_pt = (dV0 - 0.25 * Tn * ddV_dT) / rho_rad

        dT_b = 0.5
        if do_2d:
            s3p, _ = solve_2d_bounce_fast(m, Tn + dT_b, (0.0, wmp), (hmp, 0.0))
            s3m, _ = solve_2d_bounce_fast(m, Tn - dT_b, (0.0, wmm), (hmm, 0.0))
        else:
            s3p = solve_1d_bounce_fast(lambda s: m.V((s/math.hypot(hmp,wmp))*hmp, (1-s/math.hypot(hmp,wmp))*wmp, Tn+dT_b), 0.0, math.hypot(hmp,wmp))
            s3m = solve_1d_bounce_fast(lambda s: m.V((s/math.hypot(hmm,wmm))*hmm, (1-s/math.hypot(hmm,wmm))*wmm, Tn-dT_b), 0.0, math.hypot(hmm,wmm))
        if s3p is not None and s3m is not None:
            beta_H = Tn * (s3p/(Tn+dT_b) - s3m/(Tn-dT_b)) / (2.0*dT_b)
        elif len(records) >= 2:
            beta_H = Tn * (records[-1][2] - records[-2][2]) / (records[-1][0] - records[-2][0])
        else:
            beta_H = 1e4
        beta_H = max(float(beta_H), 1.0)
        gw = gw_snr(Tn, max(float(alpha_pt), 1e-6), beta_H, vw=0.95)
        out.update({
            "Tn_GeV": float(Tn),
            "h_n_GeV": float(hm0),
            "w_n_GeV": float(wm0),
            "v_n_over_T_n": float(hm0 / Tn),
            "alpha_PT": float(alpha_pt),
            "beta_over_H": float(beta_H),
            **gw,
        })
    return out

if __name__ == "__main__":
    t0 = time.time()
    print("=== Wave 37 Track A6 (FAST): 2-Step EWPT Corner Scan & 3D EFT Check ===", flush=True)

    M_grid = [110.0, 120.0, 125.0, 130.0, 135.0, 140.0, 145.0, 150.0]
    lamHp_grid = [0.40, 0.45, 0.50, 0.54, 0.58, 0.62, 0.657, 0.70]
    lamp_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]

    n_total = len(M_grid) * len(lamHp_grid) * len(lamp_grid)
    all_rows, nuc_points = [], []
    n_t0_fail = n_no_tc = n_tc_no_nuc = 0

    for M_phi in M_grid:
        for lhp in lamHp_grid:
            for lp in lamp_grid:
                r = analyze_point_fast(M_phi, lhp, lp, mu3=0.0, scheme="AE", do_2d=False)
                st = r["status"]
                if st == "T0_SINGLET_GLOBAL":
                    n_t0_fail += 1
                    all_rows.append(r)
                    continue
                if st == "NO_2STEP_TC":
                    n_no_tc += 1
                    all_rows.append(r)
                    continue
                if r["min_S3T_1D"] is not None and r["min_S3T_1D"] < 800.0:
                    r = analyze_point_fast(M_phi, lhp, lp, mu3=0.0, scheme="AE", do_2d=True)
                all_rows.append(r)
                if r["status"] == "NUCLEATING":
                    nuc_points.append(r)
                else:
                    n_tc_no_nuc += 1

    print(f"Grid 1 ({n_total} pts) done in {time.time() - t0:.1f}s:", flush=True)
    print(f"  T0 singlet global (excluded): {n_t0_fail}")
    print(f"  No 2-step Tc:                 {n_no_tc}")
    print(f"  2-step Tc, NO nucleation:     {n_tc_no_nuc}")
    print(f"  NUCLEATING (S3_2D/T <= 140):  {len(nuc_points)}", flush=True)

    if nuc_points:
        nuc_sorted = sorted(nuc_points, key=lambda x: x["LISA_SNR_4yr"], reverse=True)
        print("\nTop 15 nucleating points (mu3=0, AE 1-loop daisy, v_w=0.95):")
        print(f"{'M_phi':>5} {'l_Hp':>5} {'l_p':>5} | {'Tc':>6} {'Tn':>6} {'v/T':>5} {'alpha':>7} {'b/H':>7} | {'LISA3':>7} {'LISA4':>7} {'DECIGO':>7} {'BBO':>7}")
        for x in nuc_sorted[:15]:
            print(f"{x['M_phi']:5.1f} {x['lam_Hp']:5.3f} {x['lam_p']:5.2f} | "
                  f"{x['Tc_GeV']:6.1f} {x['Tn_GeV']:6.1f} {x['v_n_over_T_n']:5.2f} "
                  f"{x['alpha_PT']:7.4f} {x['beta_over_H']:7.1f} | "
                  f"{x['LISA_SNR_3yr']:7.2f} {x['LISA_SNR_4yr']:7.2f} "
                  f"{x['DECIGO_SNR_4yr']:7.1f} {x['BBO_SNR_4yr']:7.1f}")
        print(f"\nCount with LISA_SNR_4yr > 10: {sum(1 for x in nuc_points if x['LISA_SNR_4yr'] > 10.0)}")
        print(f"Count with DECIGO_SNR_4yr > 10: {sum(1 for x in nuc_points if x['DECIGO_SNR_4yr'] > 10.0)}")
        print(f"Count with BBO_SNR_4yr > 10: {sum(1 for x in nuc_points if x['BBO_SNR_4yr'] > 10.0)}")

    # Grid 2: Soft Z2-breaking mu3 in [2, 5, 10, 15, 20] GeV
    print("\nScanning soft Z2-breaking mu3 in [2, 5, 10, 15, 20] GeV at M_phi=130 GeV...", flush=True)
    mu3_rows = []
    for mu3 in [2.0, 5.0, 10.0, 15.0, 20.0]:
        for lhp in [0.54, 0.58, 0.62, 0.657, 0.70]:
            for lp in [0.05, 0.10, 0.15, 0.20]:
                r = analyze_point_fast(130.0, lhp, lp, mu3=mu3, scheme="AE", do_2d=True)
                mu3_rows.append(r)

    nuc_mu3 = [x for x in mu3_rows if x["status"] == "NUCLEATING"]
    print(f"mu3 > 0 scan: {len(nuc_mu3)} / {len(mu3_rows)} nucleating", flush=True)
    if nuc_mu3:
        for x in sorted(nuc_mu3, key=lambda x: x["LISA_SNR_4yr"], reverse=True)[:10]:
            print(f"  mu3={x['mu3']:4.1f} l_Hp={x['lam_Hp']:.3f} l_p={x['lam_p']:.2f} | "
                  f"Tc={x['Tc_GeV']:.1f} Tn={x['Tn_GeV']:.1f} a={x['alpha_PT']:.4f} b/H={x['beta_over_H']:.1f} | "
                  f"LISA4={x['LISA_SNR_4yr']:.2f} DECIGO={x['DECIGO_SNR_4yr']:.1f} BBO={x['BBO_SNR_4yr']:.1f}")

    # Grid 3: 3D EFT Dimensional Reduction Cross-Check
    bench = sorted(nuc_points, key=lambda x: x["LISA_SNR_4yr"], reverse=True)[:5] if nuc_points else \
            sorted([x for x in all_rows if x.get("Tc_GeV")], key=lambda x: x.get("min_S3T_2D") or 1e9)[:5]

    print("\n=== 3D EFT Dimensional Reduction Cross-Check (mu_T in [pi*T, 7.055*T, 4*pi*T]) ===", flush=True)
    eft_compare = []
    for b in bench:
        M_phi, lhp, lp = b["M_phi"], b["lam_Hp"], b["lam_p"]
        print(f"\nBenchmark: M_phi={M_phi:.1f}, lam_Hp={lhp:.3f}, lam_p={lp:.2f}")
        print(f"  AE 1L daisy: Tc={b['Tc_GeV']:.2f}, " +
              (f"Tn={b['Tn_GeV']:.2f}, alpha={b['alpha_PT']:.4f}, beta/H={b['beta_over_H']:.1f}, LISA4={b['LISA_SNR_4yr']:.2f}"
               if b["status"] == "NUCLEATING" else f"NO_NUC (min S3/T={b.get('min_S3T_2D')})"))
        comp = {"AE": b, "3DEFT": {}}
        for label, fac in [("pi_T", np.pi), ("central_7.055T", 7.0555), ("4pi_T", 4.0*np.pi)]:
            reft = analyze_point_fast(M_phi, lhp, lp, mu3=0.0, scheme="3DEFT", mu_T_factor=fac, do_2d=True)
            comp["3DEFT"][label] = reft
            if reft["status"] == "NUCLEATING":
                print(f"  3D EFT ({label:14s}): Tc={reft['Tc_GeV']:.2f}, Tn={reft['Tn_GeV']:.2f}, "
                      f"alpha={reft['alpha_PT']:.4f}, beta/H={reft['beta_over_H']:.1f}, LISA4={reft['LISA_SNR_4yr']:.2f}")
            else:
                print(f"  3D EFT ({label:14s}): status={reft['status']}, Tc={reft.get('Tc_GeV')}, min_S3T={reft.get('min_S3T_2D')}")
        eft_compare.append(comp)

    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "grid1_counts": {
            "total": n_total, "T0_singlet_global": n_t0_fail,
            "no_2step_Tc": n_no_tc, "Tc_no_nuc": n_tc_no_nuc,
            "nucleating": len(nuc_points),
            "LISA_SNR_4yr_gt_10": sum(1 for x in nuc_points if x["LISA_SNR_4yr"] > 10.0),
            "DECIGO_SNR_4yr_gt_10": sum(1 for x in nuc_points if x["DECIGO_SNR_4yr"] > 10.0),
            "BBO_SNR_4yr_gt_10": sum(1 for x in nuc_points if x["BBO_SNR_4yr"] > 10.0),
        },
        "grid1_top_nucleating": sorted(nuc_points, key=lambda x: x["LISA_SNR_4yr"], reverse=True)[:15],
        "grid2_mu3_nucleating": sorted(nuc_mu3, key=lambda x: x["LISA_SNR_4yr"], reverse=True)[:15],
        "eft_comparison": eft_compare,
    }
    with open("w37_a6_scan_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    csv_cols = ["M_phi", "lam_Hp", "lam_p", "mu3", "status", "mu_p2", "Tc_GeV",
                "min_S3T_1D", "min_S3T_2D", "Tn_GeV", "v_n_over_T_n",
                "alpha_PT", "beta_over_H", "f_sw_Hz", "Omega_sw_h2_peak",
                "LISA_SNR_3yr", "LISA_SNR_4yr", "DECIGO_SNR_4yr", "BBO_SNR_4yr"]
    with open("w37_a6_grid1_full.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for row in all_rows:
            w.writerow(row)
    print(f"\nTotal runtime: {time.time() - t0:.2f}s. Saved w37_a6_scan_summary.json & w37_a6_grid1_full.csv", flush=True)
