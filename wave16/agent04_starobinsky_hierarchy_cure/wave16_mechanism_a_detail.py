#!/usr/bin/env python3
"""
Wave 16 Agent 4: Focused Mechanism (a) Analysis (Higgs-Starobinsky UV-IR Bridge)
================================================================================
Diagnoses why the naive un-suppressed 1-loop bare c_R flow blows up at large xi
(c_R runs through 0 into negative tachyon regime where omega = -1.5 c_R/c_W >> 1),
and computes the exact physical s-suppressed Higgs-Starobinsky UV-IR bridge:
  c_R^eff(k_inf) = c_R(k_inf) + xi(k_inf)^2 / (4 lambda_phi(k_inf))
across both standard SM Higgs and near-critical AS Higgs / dark scalar sectors.
"""

import json
import math
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

PI = math.pi
FOUR_PI_SQ = (4.0 * PI) ** 2
K_INF = 6.116e-6
T_INF = math.log(K_INF)
C_R_STAROB = 5.0e8


def starobinsky_observables(cR_eff, cW_inf=0.00756, N_star=55.0):
    M_eff = 1.0 / math.sqrt(12.0 * cR_eff)
    H_inf = M_eff / 2.0
    A_s = (N_star ** 2) / (288.0 * PI ** 2 * cR_eff)
    n_s = 1.0 - 2.0 / N_star - 1.5 / (N_star ** 2)
    r_starob = 12.0 / (N_star ** 2) / (1.0 - 2.0 / N_star)
    m2 = 1.0 / math.sqrt(2.0 * cW_inf)
    r_eff = r_starob / (1.0 + 2.0 * (H_inf / m2) ** 2)
    return {
        "M_eff_over_MPl": M_eff,
        "H_inf_over_MPl": H_inf,
        "m2_over_MPl": m2,
        "m2_over_H_inf": m2 / H_inf,
        "A_s": A_s,
        "n_s": n_s,
        "r_starob": r_starob,
        "r_eff": r_eff,
    }


def sm_xi_flow(t, y, g_star=0.12136, track_bare_cR="frozen_w15"):
    """
    y = [g1, g2, g3, yt, lam, xi, c_R, c_W]
    t = ln(k / M_Pl), integrating from 0 -> T_INF = -12.0046.
    """
    g1, g2, g3, yt, lam, xi, c_R, c_W = y
    g_grav = g_star * math.exp(2.0 * t)

    # 1-loop SM gauge couplings (GUT normalized g1)
    b1 = (41.0 / 10.0) * g1**3 / FOUR_PI_SQ
    b2 = -(19.0 / 6.0) * g2**3 / FOUR_PI_SQ
    b3 = -7.0 * g3**3 / FOUR_PI_SQ

    # Top Yukawa
    b_yt = yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - 0.85 * g1**2) / FOUR_PI_SQ

    # Higgs quartic + gravitational AS screening
    b_lam_sm = (
        24.0 * lam**2
        + 12.0 * lam * yt**2
        - 6.0 * yt**4
        - lam * (9.0 * g2**2 + 1.8 * g1**2)
        + 0.375 * (2.0 * g2**4 + (g2**2 + 0.6 * g1**2) ** 2)
    ) / FOUR_PI_SQ
    b_lam = b_lam_sm + (3.0 / (2.0 * PI)) * g_grav * lam

    # Non-minimal coupling xi (Salopek-Bond-Bardeen / Bezrukov-Shaposhnikov)
    b_xi = (xi - 1.0 / 6.0) * (
        12.0 * lam + 6.0 * yt**2 - 4.5 * g2**2 - 0.9 * g1**2
    ) / FOUR_PI_SQ - (0.5 / PI) * g_grav * xi

    # Bare curvature-squared running
    dcW_m = (4.0 + 6.0 * 22.5 + 12.0 * 12.0) / (240.0 * FOUR_PI_SQ)
    bW_1loop = (133.0 / 20.0) / FOUR_PI_SQ
    b_cW = bW_1loop + dcW_m

    if track_bare_cR == "frozen_w15":
        # Only SM minimally-coupled B_4 (matches Wave 15 bare flow c_R(k_inf) ~ 1.21e-2)
        b_cR = 0.0
    elif track_bare_cR == "xi_shift_only":
        # Isolates the Delta beta_{c_R}(xi) = 4*(xi-1/6)^2 / (4*(4pi)^2) term without omega pole
        b_cR = ((xi - 1.0 / 6.0) ** 2) / FOUR_PI_SQ
    else:
        # Full 1-loop pure-gravity omega term + xi shift
        omega = -1.5 * c_R / max(c_W, 1e-6)
        bR_1loop = ((5.0 + 60.0 * omega + 40.0 * omega**2) / 36.0) / FOUR_PI_SQ
        b_cR = bR_1loop + ((xi - 1.0 / 6.0) ** 2) / FOUR_PI_SQ

    return np.array([b1, b2, b3, b_yt, b_lam, b_xi, b_cR, b_cW])


def integrate_bridge(xi_uv, lam_uv, yt_uv=0.420, cR_uv=0.012084, cW_uv=0.006806, mode="frozen_w15"):
    y0 = np.array([0.562, 0.520, 0.502, yt_uv, lam_uv, xi_uv, cR_uv, cW_uv])
    sol = solve_ivp(
        lambda t, y: sm_xi_flow(t, y, g_star=0.12136, track_bare_cR=mode),
        (0.0, T_INF), y0, method="RK45", rtol=1e-9, atol=1e-11, max_step=0.25
    )
    if not sol.success:
        return None
    _, _, _, yt_f, lam_f, xi_f, cR_f, cW_f = sol.y[:, -1]
    if lam_f <= 0.0:
        return {"ok": False, "reason": "lam_inf <= 0", "lam_inf": float(lam_f), "xi_inf": float(xi_f), "cR_bare": float(cR_f)}
    mix = (xi_f ** 2) / (4.0 * lam_f)
    cR_eff = cR_f + mix
    return {
        "ok": True,
        "xi_uv": float(xi_uv),
        "lam_uv": float(lam_uv),
        "yt_uv": float(yt_uv),
        "yt_inf": float(yt_f),
        "lam_inf": float(lam_f),
        "xi_inf": float(xi_f),
        "cR_bare": float(cR_f),
        "cW_inf": float(cW_f),
        "xi_mix": float(mix),
        "cR_eff": float(cR_eff),
        "ratio_to_5e8": float(cR_eff / C_R_STAROB),
    }


def main():
    print("=" * 84)
    print("WAVE 16 AGENT 4: MECHANISM (a) DETAILED HIGGS-STAROBINSKY UV-IR BRIDGE")
    print("=" * 84)

    # First show the diagnostic of why the naive bare c_R flow with omega term breaks at xi >= 1
    print("\n[1] DIAGNOSTIC: NAIVE BARE c_R FLOW (WITH omega=-1.5 c_R/c_W POLE)")
    for xi0 in [0.0, 1.0/6.0, 0.5, 1.0, 5.0, 10.0]:
        r = integrate_bridge(xi0, 0.01, 0.420, cR_uv=0.009475, mode="full_omega")
        if r is None:
            print(f"  xi_*={xi0:6.3f}: FAILED (integration blow-up)")
        else:
            print(f"  xi_*={xi0:6.3f}: lam_inf={r['lam_inf']:+.4e}, xi_inf={r['xi_inf']:+.4f}, cR_bare={r['cR_bare']:+.4e}, cR_eff={r['cR_eff']:+.4e}")

    # Second, exact solutions using physical frozen Wave 15 bare c_R(k_inf) = 1.2084e-2
    # (and cross-check with pure xi-loop shift Delta beta_{c_R}(xi) = (xi-1/6)^2/(4pi)^2)
    print("\n[2] EXACT xi_* FOR c_R^eff(k_inf) = 5.0e8 (MODE: frozen_w15, c_R_bare=1.208e-2)")
    print(f"  {'Benchmark':26s} {'lam_inf':>9s} {'xi_*':>9s} {'xi_inf':>9s} {'d_cR(xi)':>10s} {'D_xi':>6s} {'D_lam':>6s} {'D_yt':>7s} {'m2/MPl':>7s} {'n_s':>7s} {'r_eff':>8s}")
    benchmarks = [
        ("SM generic (lam_UV=0.01)",   0.01,   0.420),
        ("SM near-crit (lam_UV=1e-3)", 1.0e-3, 0.420),
        ("SM (lam_UV=0, AS boundary)", 0.0,    0.420),
        ("Flat (lam_UV=1e-3, yt=.32)", 1.0e-3, 0.320),
        ("Flat (lam_UV=1e-4, yt=.32)", 1.0e-4, 0.320),
        ("Flat (lam_UV=1e-6, yt=.32)", 1.0e-6, 0.320),
        ("Flat (lam_UV=1e-8, yt=.32)", 1.0e-8, 0.320),
        ("Pure scalar (yt=0, l=1e-6)", 1.0e-6, 0.0),
        ("Pure scalar (yt=0, l=1e-8)", 1.0e-8, 0.0),
        ("Pure scalar (yt=0, l=1e-9)", 1.0e-9, 0.0),
    ]
    saved_rows = []
    for label, lam_uv, yt_uv in benchmarks:
        probe = integrate_bridge(10.0, lam_uv, yt_uv, mode="frozen_w15")
        if not probe["ok"]:
            print(f"  {label:26s} VACUUM UNSTABLE (lam_inf={probe['lam_inf']:+.3e})")
            continue
        def f(log_xi):
            r = integrate_bridge(10.0 ** log_xi, lam_uv, yt_uv, mode="frozen_w15")
            return r["cR_eff"] - C_R_STAROB
        log_xi_s = brentq(f, -0.5, 5.5, xtol=1e-7)
        xi_s = 10.0 ** log_xi_s
        sol = integrate_bridge(xi_s, lam_uv, yt_uv, mode="frozen_w15")
        # Also evaluate the xi-induced bare shift magnitude:
        sol_shift = integrate_bridge(xi_s, lam_uv, yt_uv, mode="xi_shift_only")
        d_cR_xi = sol_shift["cR_bare"] - 0.012084

        # Check cW_inf from Wave 15 SM Litim_TypeI (0.00756 -> m2=8.132 M_Pl)
        obs = starobinsky_observables(sol["cR_eff"], cW_inf=0.00756, N_star=55.0)

        # Barbieri-Giudice fine-tuning: |d ln cR_eff / d ln p_UV|
        eps = 1e-4
        sp = integrate_bridge(xi_s * (1.0 + eps), lam_uv, yt_uv, mode="frozen_w15")
        sm = integrate_bridge(xi_s * (1.0 - eps), lam_uv, yt_uv, mode="frozen_w15")
        D_xi = abs((math.log(sp["cR_eff"]) - math.log(sm["cR_eff"])) / (2.0 * eps))

        if lam_uv > 0.0:
            lp = integrate_bridge(xi_s, lam_uv * (1.0 + eps), yt_uv, mode="frozen_w15")
            lm = integrate_bridge(xi_s, lam_uv * (1.0 - eps), yt_uv, mode="frozen_w15")
            D_lam = abs((math.log(lp["cR_eff"]) - math.log(lm["cR_eff"])) / (2.0 * eps))
        else:
            D_lam = float("nan")

        if yt_uv > 0.0:
            yp = integrate_bridge(xi_s, lam_uv, yt_uv * (1.0 + eps), mode="frozen_w15")
            ym = integrate_bridge(xi_s, lam_uv, yt_uv * (1.0 - eps), mode="frozen_w15")
            D_yt = abs((math.log(yp["cR_eff"]) - math.log(ym["cR_eff"])) / (2.0 * eps))
        else:
            D_yt = 0.0

        print(
            f"  {label:26s} {sol['lam_inf']:9.2e} {xi_s:9.2f} {sol['xi_inf']:9.2f} "
            f"{d_cR_xi:+10.2e} {D_xi:6.2f} {D_lam:6.2f} {D_yt:7.2f} "
            f"{obs['m2_over_MPl']:7.3f} {obs['n_s']:7.4f} {obs['r_eff']:8.5f}"
        )
        saved_rows.append({
            "label": label,
            "lam_uv": lam_uv,
            "yt_uv": yt_uv,
            "xi_uv_star": xi_s,
            "xi_inf": sol["xi_inf"],
            "lam_inf": sol["lam_inf"],
            "d_cR_bare_xi": d_cR_xi,
            "cR_eff": sol["cR_eff"],
            "D_xi_BG": D_xi,
            "D_lam_BG": D_lam if math.isfinite(D_lam) else None,
            "D_yt_BG": D_yt,
            "obs_N55": obs,
        })

    # Third: Natural UV xi_* = 1 and xi_* = 10 predictions at SM lam_UV = 0.01
    print("\n[3] NATURAL UV xi_* PREDICTIONS AT GENERIC SM (lam_UV=0.01, yt_UV=0.420)")
    print(f"  {'xi_*':>8s} {'xi_inf':>8s} {'lam_inf':>10s} {'cR_bare':>10s} {'xi^2/4lam':>10s} {'cR_eff':>10s} {'ratio/5e8':>10s}")
    nat_rows = []
    for xi0 in [0.0, 1.0/6.0, 1.0, 10.0, 100.0, 1000.0, 4000.0, 6220.0]:
        r = integrate_bridge(xi0, 0.01, 0.420, mode="frozen_w15")
        print(
            f"  {xi0:8.3f} {r['xi_inf']:8.3f} {r['lam_inf']:10.3e} "
            f"{r['cR_bare']:+10.3e} {r['xi_mix']:10.3e} {r['cR_eff']:10.3e} {r['ratio_to_5e8']:10.2e}"
        )
        nat_rows.append(r)

    # Also compute exact (n_s, r) for N_* = 50, 55, 60
    print("\n[4] INFLATION OBSERVABLES AT c_R^eff = 5.0e8 (m_2 = 8.132 M_Pl, Litim_TypeI)")
    for N in (50.0, 55.0, 60.0):
        obs = starobinsky_observables(C_R_STAROB, cW_inf=0.00756, N_star=N)
        print(
            f"  N*={N:4.0f}: M_eff={obs['M_eff_over_MPl']:.3e} M_Pl, H_inf={obs['H_inf_over_MPl']:.3e} M_Pl, "
            f"m_2/H_inf={obs['m2_over_H_inf']:.2e}, A_s={obs['A_s']:.3e}, "
            f"n_s={obs['n_s']:.5f}, r_Starob={obs['r_starob']:.5f}, r_eff={obs['r_eff']:.5f}"
        )

    out_path = "/working_dir/c_0baf11c65f3a85fc/wave16_mechanism_a_detail.json"
    with open(out_path, "w") as f:
        json.dump({"exact_bridge": saved_rows, "natural_grid": nat_rows}, f, indent=2)
    print(f"\nSaved JSON to: {out_path}")


if __name__ == "__main__":
    main()
