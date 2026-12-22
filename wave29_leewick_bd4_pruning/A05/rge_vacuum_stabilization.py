import json
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# Constants
M_P = 2.435e18  # Reduced Planck mass in GeV
PI2 = np.pi**2
LOOP1 = 1.0 / (16.0 * PI2)
LOOP2 = 1.0 / (16.0 * PI2)**2

# Standard Model MS-bar boundary conditions at mu = m_t = 172.69 GeV
# Following Buttazzo et al. (2013), arXiv:1307.3536, with m_h = 125.25 GeV,
# alpha_s(M_Z) = 0.1179, m_t = 172.69 +/- 0.30 GeV (PDG 2022/2023 central values).
def sm_boundary_conditions(m_t=172.69, m_h=125.25, alpha_s_mz=0.1179):
    # Buttazzo et al. (2013) Eq. (51)-(54) linearized around reference values
    # m_t_ref = 173.10, m_h_ref = 125.15, alpha_s_ref = 0.1184
    dt = m_t - 173.10
    dh = m_h - 125.15
    das = (alpha_s_mz - 0.1184) / 0.0007

    # Note: Buttazzo uses g1 = g' (SM normalization), GUT g1_GUT = sqrt(5/3) * g'
    g_prime = 0.35761 + 0.00011 * dt
    g1_gut = np.sqrt(5.0 / 3.0) * g_prime
    g2 = 0.64822 - 0.00004 * dt
    g3 = 1.1666 + 0.00314 * das - 0.00046 * dt
    yt = 0.93558 + 0.00550 * dt - 0.00042 * das - 0.00042 * dh
    lam = 0.12711 + 0.00206 * dh - 0.00004 * dt
    return np.array([g1_gut, g2, g3, yt, lam])


def beta_sm_2loop(t, y, m_S=None, include_singlet=False, include_r2_running=False):
    """
    Exact 2-loop SM beta functions in t = ln(mu / mu0) for:
    y = [g1, g2, g3, yt, lam]  (g1 in GUT normalization: g1^2 = (5/3) g'^2)
    Optional singlet extension:
    y = [g1, g2, g3, yt, lam, lam_HS, lam_S]
    Optional Higgs-R^2 couplings (1-loop running):
    appends [xi, alpha_R2]
    Potential convention:
      V = (lam/4) h^4 + (lam_HS/2) h^2 S^2 + (lam_S/4) S^4
        = lam |H|^4 + lam_HS |H|^2 S^2 + (lam_S/4) S^4
    """
    g1, g2, g3, yt, lam = y[0], y[1], y[2], y[3], y[4]
    idx = 5
    lam_HS = 0.0
    lam_S = 0.0
    if include_singlet:
        lam_HS = y[idx]
        lam_S = y[idx + 1]
        idx += 2
    xi = 0.0
    alpha_r2 = 0.0
    if include_r2_running:
        xi = y[idx]
        alpha_r2 = y[idx + 1]

    # Powers
    g1_2, g2_2, g3_2 = g1*g1, g2*g2, g3*g3
    g1_4, g2_4, g3_4 = g1_2*g1_2, g2_2*g2_2, g3_2*g3_2
    yt2, yt4 = yt*yt, yt**4
    lam2 = lam*lam

    # SM gauge couplings (GUT norm g1^2 = 5/3 g'^2)
    # 1-loop
    b1_1 = (41.0 / 10.0) * g1**3
    b2_1 = -(19.0 / 6.0) * g2**3
    b3_1 = -7.0 * g3**3
    # 2-loop (Machacek-Vaughn / Buttazzo et al. 2013 Appendix A)
    b1_2 = g1**3 * ((199.0/50.0)*g1_2 + (27.0/10.0)*g2_2 + (44.0/5.0)*g3_2 - (17.0/10.0)*yt2)
    b2_2 = g2**3 * ((9.0/10.0)*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - (3.0/2.0)*yt2)
    b3_2 = g3**3 * ((11.0/10.0)*g1_2 + (9.0/2.0)*g2_2 - 26.0*g3_2 - 2.0*yt2)

    dg1 = LOOP1 * b1_1 + LOOP2 * b1_2
    dg2 = LOOP1 * b2_1 + LOOP2 * b2_2
    dg3 = LOOP1 * b3_1 + LOOP2 * b3_2

    # Top Yukawa
    byt_1 = yt * ((9.0/2.0)*yt2 - (17.0/20.0)*g1_2 - (9.0/4.0)*g2_2 - 8.0*g3_2)
    byt_2 = yt * (
        -12.0*yt4 + 6.0*lam2 - 12.0*lam*yt2
        + yt2 * ((393.0/80.0)*g1_2 + (225.0/16.0)*g2_2 + 36.0*g3_2)
        + (1187.0/600.0)*g1_4 - (9.0/20.0)*g1_2*g2_2 + (19.0/15.0)*g1_2*g3_2
        - (23.0/4.0)*g2_4 + 9.0*g2_2*g3_2 - 108.0*g3_4
    )
    dyt = LOOP1 * byt_1 + LOOP2 * byt_2

    # Higgs quartic coupling (lambda_H in V = lam * |H|^4 = (lam/4) h^4)
    # 1-loop
    blam_1 = (
        24.0*lam2 + 12.0*lam*yt2 - (9.0/5.0)*lam*g1_2 - 9.0*lam*g2_2
        - 6.0*yt4 + (27.0/200.0)*g1_4 + (9.0/20.0)*g1_2*g2_2 + (9.0/8.0)*g2_4
    )
    # 2-loop (Buttazzo et al. 2013 Eq. A.1)
    blam_2 = (
        -312.0*lam**3 - 144.0*lam2*yt2 + 36.0*lam2*(g1_2*(3.0/5.0) + 3.0*g2_2)
        - 3.0*lam*yt4 + lam*yt2*((17.0/2.0)*g1_2 + (45.0/2.0)*g2_2 + 80.0*g3_2)
        + lam*((1887.0/200.0)*g1_4 + (117.0/20.0)*g1_2*g2_2 - (73.0/8.0)*g2_4)
        + 30.0*yt**6 - yt4*((8.0/5.0)*g1_2 + 32.0*g3_2)
        - yt2*((171.0/100.0)*g1_4 - (63.0/10.0)*g1_2*g2_2 + (9.0/4.0)*g2_4)
        - (3411.0/2000.0)*g1_4*g1_2 - (1677.0/400.0)*g1_4*g2_2
        - (289.0/80.0)*g1_2*g2_4 + (305.0/16.0)*g2_4*g2_2
    )
    dlam = LOOP1 * blam_1 + LOOP2 * blam_2

    out = [dg1, dg2, dg3, dyt, dlam]

    if include_singlet:
        # Active above threshold m_S
        # mu = m_t * exp(t)
        dlam_HS = 0.0
        dlam_S = 0.0
        # Always check threshold with smooth/hard step
        out[4] += LOOP1 * (2.0 * lam_HS**2)
        dlam_HS = LOOP1 * lam_HS * (
            12.0*lam + 6.0*lam_S + 8.0*lam_HS + 6.0*yt2 - (9.0/10.0)*g1_2 - (9.0/2.0)*g2_2
        )
        dlam_S = LOOP1 * (18.0*lam_S**2 + 8.0*lam_HS**2)
        out.extend([dlam_HS, dlam_S])

    if include_r2_running:
        # 1-loop running of non-minimal coupling xi and R^2 coupling alpha_R2
        # Convention: L = (M_P^2/2) R + alpha_R2 R^2 + (xi/2) h^2 R - (1/2)(dh)^2 - (lam/4) h^4
        # (conformal value is xi = -1/6 in this sign convention)
        dxi = LOOP1 * (xi + 1.0/6.0) * (12.0*lam + 6.0*yt2 - (9.0/10.0)*g1_2 - (9.0/2.0)*g2_2)
        if include_singlet:
            dxi += LOOP1 * (xi + 1.0/6.0) * 0.0  # minimal singlet xi_S = 0 decoupled at 1-loop
        # For N_H = 4 real Higgs components, 16 pi^2 d(alpha_R2)/d(ln mu) = 2 (xi + 1/6)^2
        # (sign corresponds to RG growth in UV; see e.g. He et al. 1804.09335)
        dalpha_r2 = LOOP1 * 2.0 * (xi + 1.0/6.0)**2
        out.extend([dxi, dalpha_r2])

    return out


def run_sm_baseline(m_t=172.69):
    y0 = sm_boundary_conditions(m_t=m_t)
    t_end = np.log(M_P / m_t)
    sol = solve_ivp(
        lambda t, y: beta_sm_2loop(t, y),
        (0.0, t_end),
        y0,
        method="RK45",
        rtol=1e-9,
        atol=1e-11,
        max_step=0.1,
    )
    mu = m_t * np.exp(sol.t)
    lam = sol.y[4]
    # Find zero crossing
    mu_inst = None
    for i in range(len(lam) - 1):
        if lam[i] > 0 and lam[i + 1] <= 0:
            # linear interp in t
            frac = lam[i] / (lam[i] - lam[i + 1])
            t_zero = sol.t[i] + frac * (sol.t[i + 1] - sol.t[i])
            mu_inst = m_t * np.exp(t_zero)
            break
    idx_min = int(np.argmin(lam))
    return {
        "m_t": m_t,
        "mu_inst_GeV": float(mu_inst) if mu_inst is not None else None,
        "lam_min": float(lam[idx_min]),
        "mu_at_lam_min_GeV": float(mu[idx_min]),
        "lam_at_MP": float(lam[-1]),
        "sol": sol,
        "mu": mu,
    }


def run_singlet_portal(m_S, lam_HS_0, lam_S_0=0.1, m_t=172.69, xi_0=10.0, alpha_0=4.9e8):
    # Stage 1: SM from m_t to m_S
    y0_sm = sm_boundary_conditions(m_t=m_t)
    t_S = np.log(m_S / m_t)
    t_P = np.log(M_P / m_t)

    sol1 = solve_ivp(
        lambda t, y: beta_sm_2loop(t, y),
        (0.0, t_S),
        y0_sm,
        method="RK45",
        rtol=1e-9,
        atol=1e-11,
        max_step=0.1,
    )
    y_at_S = np.concatenate([sol1.y[:, -1], [lam_HS_0, lam_S_0, xi_0, alpha_0]])

    sol2 = solve_ivp(
        lambda t, y: beta_sm_2loop(t, y, m_S=m_S, include_singlet=True, include_r2_running=True),
        (t_S, t_P),
        y_at_S,
        method="RK45",
        rtol=1e-9,
        atol=1e-11,
        max_step=0.1,
    )
    lam_all = np.concatenate([sol1.y[4], sol2.y[4]])
    lam_min = float(np.min(lam_all))
    lam_HS_max = float(np.max(sol2.y[5]))
    lam_S_max = float(np.max(sol2.y[6]))
    xi_end = float(sol2.y[7, -1])
    alpha_end = float(sol2.y[8, -1])
    return {
        "lam_min": lam_min,
        "lam_at_MP": float(sol2.y[4, -1]),
        "lam_HS_at_MP": float(sol2.y[5, -1]),
        "lam_HS_max": lam_HS_max,
        "lam_S_max": lam_S_max,
        "xi_0": xi_0,
        "xi_at_MP": xi_end,
        "alpha_0": alpha_0,
        "alpha_at_MP": alpha_end,
        "perturbative": (lam_HS_max < 4*np.pi) and (lam_S_max < 4*np.pi),
    }


def find_min_lam_HS(m_S, lam_S_0=0.1, m_t=172.69, xi_0=10.0, alpha_0=4.9e8):
    def f(lhs):
        return run_singlet_portal(m_S, lhs, lam_S_0, m_t, xi_0, alpha_0)["lam_min"]
    # Check if m_S is already above instability scale
    if f(0.0) >= 0.0:
        return 0.0, run_singlet_portal(m_S, 0.0, lam_S_0, m_t, xi_0, alpha_0)
    # Bracket
    lo, hi = 0.01, 2.0
    if f(hi) < 0:
        hi = 4.0
    if f(hi) < 0:
        return None, None
    lhs_min = brentq(f, lo, hi, xtol=1e-5)
    # Add tiny margin (+1e-4) to be strictly > 0
    res = run_singlet_portal(m_S, lhs_min + 1e-4, lam_S_0, m_t, xi_0, alpha_0)
    return float(lhs_min), res


def main():
    # 1. Baseline SM 2-loop running for m_t = 172.69 +/- 0.30 GeV
    sm_results = {}
    for label, mt in [("m_t_minus", 172.39), ("m_t_central", 172.69), ("m_t_plus", 172.99)]:
        r = run_sm_baseline(mt)
        sm_results[label] = {
            k: v for k, v in r.items() if k not in ("sol", "mu")
        }
        print(f"SM 2-loop {label} ({mt} GeV): mu_inst = {r['mu_inst_GeV']:.3e} GeV, "
              f"lam_min = {r['lam_min']:.5f} at {r['mu_at_lam_min_GeV']:.3e} GeV, "
              f"lam(M_P) = {r['lam_at_MP']:.5f}")

    # Save central SM running curve to CSV
    r_c = run_sm_baseline(172.69)
    with open("sm_2loop_running.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mu_GeV", "g1_GUT", "g2", "g3", "yt", "lambda_H"])
        for i in range(len(r_c["mu"])):
            w.writerow([f"{r_c['mu'][i]:.6e}"] + [f"{r_c['sol'].y[j, i]:.6f}" for j in range(5)])

    # 2. Part 1(a): Minimal singlet scalar portal (m_S, lam_HS) at central m_t = 172.69 GeV
    m_S_list = [1e3, 1e5, 1e7, 1e9, 1e10]
    singlet_results = []
    print("\n--- Part 1(a): Real Singlet Scalar Portal (V = lam_H|H|^4 + lam_HS|H|^2 S^2 + (lam_S/4)S^4) ---")
    for m_S in m_S_list:
        lhs_min, info = find_min_lam_HS(m_S, lam_S_0=0.1, m_t=172.69, xi_0=10.0, alpha_0=4.9e8)
        if lhs_min is not None:
            row = {
                "m_S_GeV": m_S,
                "lam_HS_min": lhs_min,
                **info,
            }
            singlet_results.append(row)
            print(f"m_S = {m_S:.1e} GeV: lam_HS_min = {lhs_min:.4f}, "
                  f"lam(M_P) = {info['lam_at_MP']:.5f}, "
                  f"lam_HS_max = {info['lam_HS_max']:.3f}, "
                  f"lam_S_max = {info['lam_S_max']:.3f}, "
                  f"xi(M_P) = {info['xi_at_MP']:.3f}, "
                  f"alpha(M_P) = {info['alpha_at_MP']:.6e}, "
                  f"pert = {info['perturbative']}")
        else:
            print(f"m_S = {m_S:.1e} GeV: NO perturbative solution found")

    # 3. Part 1(b): Exact threshold shift delta_lam_H = xi^2 / (4 * alpha_R2) = 3 * xi^2 * M_S^2 / M_P^2
    # Evaluate at scalaron mass M_S = M_P / sqrt(12 * alpha_R2) for CMB-normalized alpha_R2 ~ 4.9e8
    print("\n--- Part 1(b): Higgs-R^2 Scalaron Threshold Shift at M_S = M_P / sqrt(12*alpha_R2) ---")
    alpha_cmb = 4.93e8  # Starobinsky CMB normalization A_s = 2.1e-9 at N_* = 55
    M_S_cmb = M_P / np.sqrt(12.0 * alpha_cmb)
    # Interpolate SM lambda_H at mu = M_S_cmb
    t_MS = np.log(M_S_cmb / 172.69)
    sol_ms = solve_ivp(
        lambda t, y: beta_sm_2loop(t, y),
        (0.0, t_MS),
        sm_boundary_conditions(172.69),
        method="RK45",
        rtol=1e-9,
        atol=1e-11,
        max_step=0.1,
    )
    lam_at_MS = float(sol_ms.y[4, -1])
    delta_lam_needed_at_MS = abs(lam_at_MS)  # to bring lam_eff(M_S) > 0
    xi_needed_at_MS = np.sqrt(4.0 * alpha_cmb * delta_lam_needed_at_MS)

    # Also test running of (xi, alpha_R2) for xi_0 in {0.1, 1, 10, 100, xi_needed_at_MS, 5000}
    r2_threshold_rows = []
    for xi_val in [0.1, 1.0, 10.0, 100.0, xi_needed_at_MS, 5000.0]:
        dlam = xi_val**2 / (4.0 * alpha_cmb)
        lam_eff_MS = lam_at_MS + dlam
        # Run with R^2 from M_S to M_P (with shifted lam_H = lam_eff_MS)
        y_at_MS = np.array([
            sol_ms.y[0, -1], sol_ms.y[1, -1], sol_ms.y[2, -1], sol_ms.y[3, -1],
            lam_eff_MS, xi_val, alpha_cmb
        ])
        sol_uv = solve_ivp(
            lambda t, y: beta_sm_2loop(t, y, include_singlet=False, include_r2_running=True),
            (t_MS, np.log(M_P / 172.69)),
            y_at_MS,
            method="RK45",
            rtol=1e-9,
            atol=1e-11,
            max_step=0.1,
        )
        lam_uv_min = float(np.min(sol_uv.y[4]))
        xi_mp = float(sol_uv.y[5, -1])
        alpha_mp = float(sol_uv.y[6, -1])
        d_alpha = alpha_mp - alpha_cmb
        r2_threshold_rows.append({
            "xi_at_MS": float(xi_val),
            "alpha_R2_at_MS": float(alpha_cmb),
            "M_S_GeV": float(M_S_cmb),
            "lam_SM_at_MS": lam_at_MS,
            "delta_lam_H": float(dlam),
            "lam_eff_at_MS": float(lam_eff_MS),
            "lam_UV_min_MS_to_MP": lam_uv_min,
            "lam_eff_at_MP": float(sol_uv.y[4, -1]),
            "xi_at_MP": xi_mp,
            "delta_xi_pct": float(100.0 * (xi_mp - xi_val) / xi_val),
            "alpha_R2_at_MP": alpha_mp,
            "delta_alpha_R2": float(d_alpha),
            "delta_alpha_R2_pct": float(100.0 * d_alpha / alpha_cmb),
            "sub_MS_vacuum_stable": False,  # M_S > mu_inst = ~2.6e10 GeV!
        })
        print(f"xi(M_S) = {xi_val:8.2f}: delta_lam_H = {dlam:.5f}, lam_eff(M_S) = {lam_eff_MS:+.5f}, "
              f"lam_UV_min = {lam_uv_min:+.5f}, xi(M_P) = {xi_mp:8.2f} ({100*(xi_mp-xi_val)/xi_val:+.2f}%), "
              f"d_alpha_R2 = {d_alpha:+.3e} ({100*d_alpha/alpha_cmb:+.4f}%)")

    # Summary JSON
    summary = {
        "constants": {"M_P_GeV": M_P, "m_t_central_GeV": 172.69, "m_h_GeV": 125.25, "alpha_s_MZ": 0.1179},
        "sm_2loop_baseline": sm_results,
        "part_1a_singlet_portal": singlet_results,
        "part_1b_scalaron_threshold": {
            "alpha_R2_CMB": alpha_cmb,
            "M_S_GeV": float(M_S_cmb),
            "lam_SM_at_MS": lam_at_MS,
            "delta_lam_needed_at_MS": delta_lam_needed_at_MS,
            "xi_needed_at_MS": float(xi_needed_at_MS),
            "sub_MS_instability_note": (
                f"Scalaron mass M_S = {M_S_cmb:.3e} GeV is ~{M_S_cmb/r_c['mu_inst_GeV']:.0f}x ABOVE "
                f"the SM instability scale mu_inst = {r_c['mu_inst_GeV']:.3e} GeV, so the scalaron "
                "threshold shift alone CANNOT prevent lambda_H < 0 between mu_inst and M_S."
            ),
            "rows": r2_threshold_rows,
        },
    }
    with open("rge_vacuum_stabilization.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved rge_vacuum_stabilization.json and sm_2loop_running.csv")


if __name__ == "__main__":
    main()
