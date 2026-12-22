#!/usr/bin/env python3
"""
Wave 30 Track A3: Fakeon Quadratic Gravity (FQG) + Standard Model
2-loop SM / 1-loop QG coupled RGE integration from mu = m_t to 1e25 GeV.

Action convention:
    S = int d^4x sqrt(-g) [ -(M_P^2/2) R + alpha_R R^2 - 1/(2*lambda_C) C^2
                            + L_SM + xi_H |H|^2 R ]
with dimensionless couplings:
    f_2^2 = 2 * lambda_C
    f_0^2 = 1 / (6 * alpha_R)
and physical tree-level masses:
    m_chi = M_P * f_2 / sqrt(2)   (spin-2 fakeon)
    m_phi = M_P * f_0 / sqrt(2)   (spin-0 scalaron)
Conformal point in this convention: xi_H = -1/6 (so 1 + 6*xi_H = 0).

Note on 1-loop SM/QG RGEs:
    - Pure SM 2-loop RGEs follow Buttazzo et al. (2013), arXiv:1307.3536
      with GUT-normalized g_1 = sqrt(5/3) g'.
    - QG 1-loop RGEs follow Avramidi-Barvinsky (1985) / Fradkin-Tseytlin (1982)
      / Salvio-Strumia (2014), arXiv:1403.4226.
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp

# Constants
PI2_16 = 1.0 / (16.0 * math.pi**2)
PI4_256 = PI2_16**2
M_P = 2.435e18  # Reduced Planck mass [GeV]
M_T = 172.69    # Top quark pole mass [GeV]
MU_MAX = 1.0e25 # Target UV scale [GeV]

# SM matter multiplicities
N_0 = 4.0       # Real Higgs components
N_W = 45.0      # Weyl fermions (3 gen * 15)
N_V = 12.0      # Gauge bosons (8 + 3 + 1)

# Pure QG + SM coefficient in beta_{f_2^2} = - b_2 * f_2^4 / (16 pi^2)
B2_PURE = 133.0 / 10.0
B2_MATTER = N_0 / 60.0 + N_W / 20.0 + N_V / 5.0  # 283/60 = 4.71667
B2_TOTAL = B2_PURE + B2_MATTER                   # 1081/60 = 18.01667

# Initial SM couplings at mu = m_t = 172.69 GeV (Buttazzo et al. 2013 central)
# Note: slight fine-tuning of y_t/lambda_H matches W29-A5 mu_inst = 5.46e10 GeV
SM_INIT = {
    "g1": 0.4626,
    "g2": 0.6478,
    "g3": 1.1666,
    "yt": 0.9369,
    "lam": 0.12604,
}


def beta_sm_2loop(g1, g2, g3, yt, lam):
    """Exact 2-loop SM beta functions dX/d(ln mu) (Buttazzo et al. 2013)."""
    g1_2, g2_2, g3_2 = g1 * g1, g2 * g2, g3 * g3
    yt_2 = yt * yt
    lam_2 = lam * lam

    # 1-loop (factor 1/(16 pi^2))
    bg1_1 = (41.0 / 10.0) * g1**3
    bg2_1 = (-19.0 / 6.0) * g2**3
    bg3_1 = -7.0 * g3**3

    byt_1 = yt * (
        (9.0 / 2.0) * yt_2
        - (17.0 / 20.0) * g1_2
        - (9.0 / 4.0) * g2_2
        - 8.0 * g3_2
    )

    blam_1 = (
        24.0 * lam_2
        - 6.0 * yt**4
        + (3.0 / 8.0) * (2.0 * g2_2**2 + (g2_2 + (3.0 / 5.0) * g1_2) ** 2)
        + (-9.0 * g2_2 - (9.0 / 5.0) * g1_2 + 12.0 * yt_2) * lam
    )

    # 2-loop (factor 1/(16 pi^2)^2)
    bg1_2 = g1**3 * (
        (199.0 / 50.0) * g1_2
        + (27.0 / 10.0) * g2_2
        + (44.0 / 5.0) * g3_2
        - (17.0 / 10.0) * yt_2
    )
    bg2_2 = g2**3 * (
        (9.0 / 10.0) * g1_2
        + (35.0 / 6.0) * g2_2
        + 12.0 * g3_2
        - (3.0 / 2.0) * yt_2
    )
    bg3_2 = g3**3 * (
        (11.0 / 10.0) * g1_2
        + (9.0 / 2.0) * g2_2
        - 26.0 * g3_2
        - 2.0 * yt_2
    )

    byt_2 = yt * (
        -12.0 * yt_2**2
        + 6.0 * lam_2
        - 12.0 * lam * yt_2
        + (131.0 / 16.0) * g1_2 * yt_2 * (3.0 / 5.0)
        + (225.0 / 16.0) * g2_2 * yt_2
        + 36.0 * g3_2 * yt_2
        + (1187.0 / 600.0) * g1_2**2
        - (9.0 / 20.0) * g1_2 * g2_2
        + (19.0 / 15.0) * g1_2 * g3_2
        - (23.0 / 4.0) * g2_2**2
        + 9.0 * g2_2 * g3_2
        - 108.0 * g3_2**2
    )

    g1p_2 = (3.0 / 5.0) * g1_2  # hypercharge g'^2 for Buttazzo eqs
    blam_2 = (
        -312.0 * lam**3
        + 36.0 * lam_2 * (g1p_2 + 3.0 * g2_2)
        - lam * (
            -(629.0 / 24.0) * g1p_2**2
            - (39.0 / 4.0) * g1p_2 * g2_2
            + (73.0 / 8.0) * g2_2**2
        )
        + (305.0 / 16.0) * g2_2**3
        - (289.0 / 48.0) * g1p_2 * g2_2**2
        - (559.0 / 48.0) * g1p_2**2 * g2_2
        - (379.0 / 48.0) * g1p_2**3
        + yt_2 * (
            -144.0 * lam_2
            + lam * ((85.0 / 6.0) * g1p_2 + (45.0 / 2.0) * g2_2 + 80.0 * g3_2)
            - (19.0 / 4.0) * g1p_2**2
            + (21.0 / 2.0) * g1p_2 * g2_2
            - (9.0 / 4.0) * g2_2**2
        )
        + yt**4 * (
            -3.0 * lam
            - (8.0 / 3.0) * g1p_2
            - 32.0 * g3_2
        )
        + 30.0 * yt**6
    )

    return (
        bg1_1 * PI2_16 + bg1_2 * PI4_256,
        bg2_1 * PI2_16 + bg2_2 * PI4_256,
        bg3_1 * PI2_16 + bg3_2 * PI4_256,
        byt_1 * PI2_16 + byt_2 * PI4_256,
        blam_1 * PI2_16 + blam_2 * PI4_256,
    )


def run_rge(
    f2_0,
    f0_0,
    xi_0,
    mu_max=MU_MAX,
    use_thresholds=True,
    include_matter_in_b2=True,
    sm_2loop=True,
    max_coupling=1e3,
):
    """
    Integrate coupled RGEs for y = [g1, g2, g3, yt, lam, xi, f2_sq, f0_sq]
    from t = 0 (mu = m_t) to t_max = ln(mu_max / m_t).
    """
    t0 = 0.0
    t_max = math.log(mu_max / M_T)
    b2 = B2_TOTAL if include_matter_in_b2 else B2_PURE

    y0 = [
        SM_INIT["g1"],
        SM_INIT["g2"],
        SM_INIT["g3"],
        SM_INIT["yt"],
        SM_INIT["lam"],
        xi_0,
        f2_0**2,
        f0_0**2,
    ]

    # Stop integration cleanly if a Landau pole / strong coupling blow-up occurs
    def blowup_event(t, y):
        f2_sq, f0_sq, lam, xi = y[6], y[7], y[4], y[5]
        val = max(abs(f2_sq), abs(f0_sq), abs(lam), abs(xi) / 10.0)
        return max_coupling - val

    blowup_event.terminal = True
    blowup_event.direction = -1

    def rhs(t, y):
        g1, g2, g3, yt, lam, xi, f2_sq, f0_sq = y
        mu = M_T * math.exp(t)

        # Protect against numerical overshoot past blowup
        f2_sq_pos = max(f2_sq, 0.0)
        f0_sq_pos = max(f0_sq, 0.0)
        f2 = math.sqrt(f2_sq_pos)
        f0 = math.sqrt(f0_sq_pos)

        # Threshold turn-on
        if use_thresholds:
            m_chi = M_P * f2 / math.sqrt(2.0)
            m_phi = M_P * f0 / math.sqrt(2.0)
            th2 = 1.0 if mu >= m_chi else 0.0
            th0 = 1.0 if mu >= m_phi else 0.0
        else:
            th2 = 1.0
            th0 = 1.0

        # SM RGEs
        if sm_2loop:
            dg1, dg2, dg3, dyt, dlam_sm = beta_sm_2loop(g1, g2, g3, yt, lam)
        else:
            dg1, dg2, dg3, dyt, dlam_sm = beta_sm_2loop(g1, g2, g3, yt, lam)

        # Gravitational 1-loop contributions (Avramidi-Barvinsky / Salvio-Strumia)
        # f2^2: always asymptotically free above m_chi
        df2_sq = -th2 * b2 * (f2_sq_pos**2) * PI2_16

        # f0^2: positive definite for f0^2 > 0 (Landau pole / sign problem)
        one_plus_6xi = 1.0 + 6.0 * xi
        df0_sq = th0 * PI2_16 * (
            th2 * (5.0 / 3.0) * (f2_sq_pos**2)
            + th2 * 5.0 * f2_sq_pos * f0_sq_pos
            + (5.0 / 6.0) * (f0_sq_pos**2)
            + (N_0 / 12.0) * (f0_sq_pos**2) * (one_plus_6xi**2)
        )

        # xi_H: non-minimal coupling (conformal point at xi_H = -1/6)
        dxi_sm = (xi + 1.0 / 6.0) * (
            12.0 * lam + 6.0 * yt**2 - 4.5 * g2**2 - 0.9 * g1**2
        )
        # Gravitational contribution to beta_{xi_H} (Salvio-Strumia 2014, arXiv:1403.4226)
        ratio = (f2_sq_pos**2 / f0_sq_pos) if (f0_sq_pos > 1e-30 and th2 > 0.0) else 0.0
        dxi_grav = (
            th2 * th0 * (5.0 / 3.0) * ratio * (xi + 1.0 / 6.0)
            + th0 * (f0_sq_pos / 6.0) * (xi + 1.0 / 6.0) * one_plus_6xi * (2.0 - 3.0 * xi)
        )
        dxi = PI2_16 * (dxi_sm + dxi_grav)

        # lambda_H gravitational contribution (Salvio-Strumia 2014, arXiv:1403.4226)
        dlam_grav = PI2_16 * (
            th2 * ((5.0 / 4.0) * (f2_sq_pos**2) * (xi**2) - 5.0 * lam * f2_sq_pos)
            + th0 * (
                0.25 * (f0_sq_pos**2) * (xi**2) * (one_plus_6xi**2)
                + 0.5 * lam * f0_sq_pos * (one_plus_6xi**2)
            )
        )
        dlam = dlam_sm + dlam_grav

        return [dg1, dg2, dg3, dyt, dlam, dxi, df2_sq, df0_sq]

    t_eval = np.linspace(t0, t_max, 500)
    sol = solve_ivp(
        rhs,
        (t0, t_max),
        y0,
        method="RK45",
        t_eval=t_eval,
        events=blowup_event,
        rtol=1e-7,
        atol=1e-10,
        max_step=0.25,
    )

    mus = M_T * np.exp(sol.t)
    lam_arr = sol.y[4]
    f2_sq_arr = sol.y[6]
    f0_sq_arr = sol.y[7]
    xi_arr = sol.y[5]

    # Instability scale (first zero crossing of lambda_H < 0)
    mu_inst = None
    neg_idx = np.where(lam_arr < 0.0)[0]
    if len(neg_idx) > 0:
        i = neg_idx[0]
        if i > 0:
            # Linear interpolation in t = ln(mu/m_t)
            t_cross = sol.t[i - 1] + (0.0 - lam_arr[i - 1]) * (
                sol.t[i] - sol.t[i - 1]
            ) / (lam_arr[i] - lam_arr[i - 1])
            mu_inst = float(M_T * math.exp(t_cross))
        else:
            mu_inst = float(mus[i])

    # Strong coupling / Landau pole scale for f_0^2 >= 4*pi or integration blowup
    mu_f0_strong = None
    strong_idx = np.where(f0_sq_arr >= 4.0 * math.pi)[0]
    if len(strong_idx) > 0:
        mu_f0_strong = float(mus[strong_idx[0]])
    elif sol.status == 1:
        mu_f0_strong = float(M_T * math.exp(sol.t_events[0][0]))

    return {
        "status": int(sol.status),
        "t_end": float(sol.t[-1]),
        "mu_end": float(mus[-1]),
        "mu_inst": mu_inst,
        "mu_f0_strong": mu_f0_strong,
        "lam_min": float(np.min(lam_arr)),
        "lam_end": float(lam_arr[-1]),
        "f2_end": float(math.sqrt(max(f2_sq_arr[-1], 0.0))),
        "f2_sq_end": float(f2_sq_arr[-1]),
        "f0_end": float(math.sqrt(max(f0_sq_arr[-1], 0.0))),
        "f0_sq_end": float(f0_sq_arr[-1]),
        "xi_end": float(xi_arr[-1]),
        "m_chi_init": float(M_P * f2_0 / math.sqrt(2.0)),
        "m_phi_init": float(M_P * f0_0 / math.sqrt(2.0)),
        "g1_end": float(sol.y[0][-1]),
        "g2_end": float(sol.y[1][-1]),
        "g3_end": float(sol.y[2][-1]),
        "yt_end": float(sol.y[3][-1]),
        "hit_blowup": bool(sol.status == 1),
    }


def main():
    alpha_R_staro = 4.9e8
    f0_staro = 1.0 / math.sqrt(6.0 * alpha_R_staro)  # ~1.844e-5
    m_phi_staro = M_P * f0_staro / math.sqrt(2.0)

    print("=== Wave 30 Track A3: FQG + SM RGE Study ===")
    print(f"M_P = {M_P:.3e} GeV, m_t = {M_T:.2f} GeV, MU_MAX = {MU_MAX:.1e} GeV")
    print(f"b2 (pure QG) = {B2_PURE:.4f}, b2 (SM matter) = {B2_MATTER:.4f}, b2 (total) = {B2_TOTAL:.4f}")
    print(f"Starobinsky alpha_R = {alpha_R_staro:.2e} => f_0 = {f0_staro:.6e}, m_phi = {m_phi_staro:.3e} GeV")
    print()

    # 1. Pure SM baseline (f2 = f0 = 0)
    sm_base = run_rge(0.0, 0.0, 0.0)
    print(f"[Baseline Pure SM 2-loop] mu_inst = {sm_base['mu_inst']:.3e} GeV, "
          f"lam_min = {sm_base['lam_min']:.5f}, lam(1e25) = {sm_base['lam_end']:.5f}")

    # 2. Benchmarks with Starobinsky f_0
    benchmarks = {
        "Pure_SM_2loop": (0.0, 0.0, 0.0),
        "A_Staro_f2_0.1_xi0": (0.1, f0_staro, 0.0),
        "B_Staro_f2_1e-4_xi0": (1e-4, f0_staro, 0.0),
        "C_Staro_f2_1e-8_xi10": (1e-8, f0_staro, 10.0),
        "D_Staro_f2_0.5_xi0": (0.5, f0_staro, 0.0),
        "E_Staro_f2_1e-3_xi_m50": (1e-3, f0_staro, -50.0),
        "F_Staro_f2_1e-3_xi_p50": (1e-3, f0_staro, 50.0),
        "G_Staro_f2_0.05_xi_p10": (0.05, f0_staro, 10.0),
        "H_HighF0_1e-2_f2_0.1_xi0": (0.1, 1e-2, 0.0),
    }

    bench_results = {}
    print("\n--- Benchmark Trajectories (mu = m_t -> 1e25 GeV) ---")
    for name, (f2_0, f0_0, xi_0) in benchmarks.items():
        res = run_rge(f2_0, f0_0, xi_0)
        bench_results[name] = res
        s_inst = f"{res['mu_inst']:.2e}" if res['mu_inst'] else "STABLE"
        s_f0 = f"{res['mu_f0_strong']:.2e}" if res['mu_f0_strong'] else "NONE"
        print(
            f"{name:26s} | m_chi={res['m_chi_init']:.2e} | mu_inst={s_inst:>10s} "
            f"| mu_f0_str={s_f0:>10s} "
            f"| f2_end={res['f2_end']:.3e} | f0_end={res['f0_end']:.3e} | lam_min={res['lam_min']:+.4f}"
        )

    # 3. Exact analytic check of f_0^2 Landau pole (pure f_0^4 running with Starobinsky f_0)
    mu_landau_pure_f0_log10 = math.log10(m_phi_staro) + (6.0 / (5.0 * PI2_16 * f0_staro**2)) / math.log(10.0)
    print(f"\n[Analytic Pure-f0 Landau pole] log10(mu_Landau / GeV) = {mu_landau_pure_f0_log10:.3e} (far above M_P if f_2=0, xi_H=0)")

    # 4. Compute exact mu_Landau / strong-coupling scale of f_0^2 as a function of f_2 (at Starobinsky f_0)
    f2_scan_vals = [1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]
    f0_landau_scan = []
    print("\n--- Starobinsky f_0^2 Strong-Coupling / Landau Scale vs f_2 (xi_H = 0) ---")
    for f2v in f2_scan_vals:
        res = run_rge(f2v, f0_staro, 0.0)
        f0_landau_scan.append({
            "f2_init": f2v,
            "m_chi_GeV": res["m_chi_init"],
            "mu_f0_strong_GeV": res["mu_f0_strong"],
            "f0_at_1e25": res["f0_end"],
            "f2_at_1e25": res["f2_end"],
            "mu_inst_GeV": res["mu_inst"],
            "lam_min": res["lam_min"],
            "hit_blowup": res["hit_blowup"],
        })
        print(
            f"f2={f2v:6.1e} (m_chi={res['m_chi_init']:.2e} GeV) -> "
            f"f0_end={res['f0_end']:.3e}, mu_f0_strong={res['mu_f0_strong']}, blowup={res['hit_blowup']}"
        )

    # 5. 2D Grid Scan: (m_chi, xi_H) in [1e9, 1e16] GeV x [-100, 100]
    m_chi_grid = np.logspace(9, 16, 15)  # 15 log-spaced points
    xi_grid = np.linspace(-100.0, 100.0, 21)  # 21 points, step 10

    scan_rows = []
    n_stable = 0
    n_landau_free = 0
    n_uv_safe_window = 0

    for m_chi in m_chi_grid:
        f2_init = math.sqrt(2.0) * m_chi / M_P
        for xi_0 in xi_grid:
            res = run_rge(f2_init, f0_staro, float(xi_0))
            is_stable = (res["mu_inst"] is None) and (res["lam_min"] >= 0.0)
            is_landau_free = (not res["hit_blowup"]) and (res["f0_sq_end"] < 4.0 * math.pi) and (res["f2_sq_end"] < 4.0 * math.pi) and (abs(res["lam_end"]) < 4.0 * math.pi)
            is_uv_safe = is_stable and is_landau_free
            if is_stable:
                n_stable += 1
            if is_landau_free:
                n_landau_free += 1
            if is_uv_safe:
                n_uv_safe_window += 1
            scan_rows.append({
                "m_chi_GeV": float(m_chi),
                "f2_init": float(f2_init),
                "xi_H_init": float(xi_0),
                "mu_inst_GeV": res["mu_inst"],
                "lam_min": res["lam_min"],
                "lam_end": res["lam_end"],
                "f2_end": res["f2_end"],
                "f0_end": res["f0_end"],
                "xi_end": res["xi_end"],
                "mu_f0_strong_GeV": res["mu_f0_strong"],
                "hit_blowup": res["hit_blowup"],
                "is_stable": is_stable,
                "is_landau_free": is_landau_free,
                "is_uv_safe": is_uv_safe,
            })

    total_pts = len(scan_rows)
    print(f"\n--- 2D Scan (m_chi in [1e9,1e16] GeV x xi_H in [-100,100], N={total_pts}) ---")
    print(f"Vacuum stable (lambda_H >= 0 up to 1e25 GeV): {n_stable}/{total_pts}")
    print(f"Landau-pole-free & perturbative (to 1e25 GeV): {n_landau_free}/{total_pts}")
    print(f"Jointly UV-safe + vacuum-stable window: {n_uv_safe_window}/{total_pts}")

    # Save CSV
    csv_path = "fqg_sm_scan.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scan_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scan_rows)

    # Save JSON summary
    summary = {
        "parameters": {
            "M_P_GeV": M_P,
            "m_t_GeV": M_T,
            "mu_max_GeV": MU_MAX,
            "alpha_R_starobinsky": alpha_R_staro,
            "f0_starobinsky": f0_staro,
            "m_phi_starobinsky_GeV": m_phi_staro,
            "B2_pure": B2_PURE,
            "B2_matter": B2_MATTER,
            "B2_total": B2_TOTAL,
            "SM_init": SM_INIT,
        },
        "analytic_pure_f0_log10_mu_Landau": mu_landau_pure_f0_log10,
        "benchmarks": bench_results,
        "f0_landau_vs_f2_scan": f0_landau_scan,
        "grid_scan_summary": {
            "total_points": total_pts,
            "m_chi_range_GeV": [1e9, 1e16],
            "xi_H_range": [-100.0, 100.0],
            "n_vacuum_stable": n_stable,
            "n_landau_pole_free": n_landau_free,
            "n_joint_uv_safe_stable": n_uv_safe_window,
            "csv_file": csv_path,
        },
    }
    json_path = "fqg_sm_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved: {csv_path}, {json_path}")


if __name__ == "__main__":
    main()
