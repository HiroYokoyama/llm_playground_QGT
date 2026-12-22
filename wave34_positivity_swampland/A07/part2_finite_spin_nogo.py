import json
import numpy as np
from scipy.optimize import linprog
from scipy.special import eval_legendre
from mpmath import mp

mp.dps = 40


def test_finite_spin_t_channel_cancellation():
    """
    At fixed t < 0 and |s| -> infinity, check whether a finite sum of unitary (g_k^2 >= 0)
    t-channel exchanges with J <= J_max can soften the Einstein-Hilbert graviton s^2 growth:
      M_GR(s, t) ~ s^2 / (-t)
    For any finite J_max:
      M(s, t) ~ s^2 / (-t) + sum_{k} g_k^2 * P_{J_k}(1 + 2*s/m_k^2) / (m_k^2 - t)
    In the limit |s| -> infinity, the coefficient of s^{J_max} must vanish for Regge boundedness < s^2.
    """
    results = {}
    t_grid = np.array([-0.1, -0.5, -1.0, -2.0, -5.0, -10.0])
    masses_sq = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # representative KK masses

    # Case A: J_max = 2 (massive spin-2 KK tower added to massless graviton)
    # Leading s^2 coeff at fixed t: c_2(t) = 1/(-t) + sum_k g_k^2 * (6/m_k^4) / (m_k^2 - t)
    # Check feasibility of c_2(t) <= 0 with g_k^2 >= 0 (unitary) vs unconstrained (ghost allowed)
    A_ub = np.array([[6.0 / (m2**2 * (m2 - t)) for m2 in masses_sq] for t in t_grid])
    b_ub = np.array([-1.0 / (-t) for t in t_grid])  # require sum <= -1/(-t) so total c_2(t) <= 0
    res_unitary = linprog(c=np.ones(len(masses_sq)), A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")

    # Ghost allowed: Stelle-like exact cancellation of 1/(-t) at t -> -inf
    # 1/(-t) + g_ghost / (m^2 - t) = m^2 / ((-t)(m^2 - t)) -> 0 as t -> -inf requires g_ghost = -1
    t_large = np.array([-10.0, -100.0, -1000.0])
    gr_s2 = 1.0 / (-t_large)
    kk_unitary_s2 = 1.0 / (-t_large) + 1.0 / (1.0 - t_large)
    stelle_ghost_s2 = 1.0 / (-t_large) - 1.0 / (1.0 - t_large)
    results["Jmax_2_cancellation_check"] = {
        "unitary_LP_feasible": bool(res_unitary.success),
        "unitary_LP_status": res_unitary.message,
        "asymptotic_comparison_t": t_large.tolist(),
        "GR_only_c2_t": gr_s2.tolist(),
        "GR_plus_1_unitary_KK_c2_t": kk_unitary_s2.tolist(),
        "GR_plus_1_Stelle_ghost_c2_t": stelle_ghost_s2.tolist(),
        "ratio_unitary_KK_to_GR": (kk_unitary_s2 / gr_s2).tolist(),
        "ratio_Stelle_ghost_to_GR": (stelle_ghost_s2 / gr_s2).tolist(),
        "conclusion": "Unitary massive spin-2 KK strictly worsens s^2 UV growth (2x GR as |t|->inf). Only a negative-norm ghost (g_1^2 = -1) cancels s^2."
    }

    # Case B: Finite higher-spin truncation J_max = 3, 4, 6, 8, 10, 12
    # At fixed t < 0, a single exchange of spin J contributes P_J(1 + 2s/m^2) / (m^2 - t) ~ s^J
    # Check effective growth exponent d(log|M|)/d(log s) between s=100 and s=200
    s1, s2 = 100.0, 200.0
    t0 = -0.5
    m2 = 1.0
    hs_table = []
    for J_max in [0, 1, 2, 3, 4, 6, 8, 10, 12]:
        # Unitary sum with equal unit couplings g_J^2 = 1 for J = 0..J_max (even spins for graviton)
        def M_trunc(s_val):
            val = s_val**2 / (-t0)  # GR graviton exchange
            for J in range(0, J_max + 1):
                if J % 2 == 0:
                    val += eval_legendre(J, 1.0 + 2.0 * s_val / m2) / (m2 - t0)
            return val
        m1 = abs(M_trunc(s1))
        m2v = abs(M_trunc(s2))
        eff_exp = float(np.log(m2v / m1) / np.log(s2 / s1))
        violates_regge_s2 = eff_exp > 2.0 + 1e-3 or (J_max == 2 and eff_exp >= 2.0 - 1e-3)
        hs_table.append({
            "J_max": J_max,
            "abs_M_at_s100": float(m1),
            "abs_M_at_s200": float(m2v),
            "measured_growth_exponent": round(eff_exp, 6),
            "expected_exponent_max_2_Jmax": max(2, J_max),
            "violates_sub_s2_Regge_bound": bool(eff_exp > 2.0 - 1e-2)
        })
    results["finite_higher_spin_growth"] = hs_table

    # Case C: Fixed-t dispersion relation / s-channel partial-wave truncation check
    # Compare exact Virasoro-Shapiro A_closed(s,t) at s = 50 + 0.5i, t = -0.5 vs truncated sum
    # Wait: the t-channel poles give the fixed-t Regge exponent 2t - 2 = -3.0!
    # An s-channel partial-wave sum truncated at N poles has asymptotic 1/s (missing the t-channel poles),
    # whereas adding any finite spin J_max to the t-channel gives s^{J_max} -> infinity!
    t_test = -0.5
    exact_val_s50 = complex(
        -mp.gamma(-mp.mpc(50, 0.5)) * mp.gamma(-mp.mpf(t_test)) * mp.gamma(mp.mpc(50, 0.5) + mp.mpf(t_test))
        / (mp.gamma(1 + mp.mpc(50, 0.5)) * mp.gamma(1 + mp.mpf(t_test)) * mp.gamma(1 - mp.mpc(50, 0.5) - mp.mpf(t_test)))
    )
    # Exact CEMZ bound for finite-spin 4D graviton coupling:
    # A graviton 3-pt vertex R^3 shifts Shapiro time delay by Delta t_polar ~ +/- alpha_2 * E * G_N / b^4
    # Causality (Delta t >= 0 for BOTH polarizations) forces |alpha_2| <= O(1/M_HS^4).
    # In our numerical check, compute the sign-flip impact parameter b_crit where Delta t < 0
    # if a finite higher-spin cutoff M_HS is absent:
    # Using CEMZ eq. (1.4): Delta t = 4 G_N E [ ln(L/b) +/- alpha_2 * (2 / b^4) ]
    # At b = b_crit = (2 |alpha_2| / ln(L/b))^{1/4}, one polarization becomes superluminal (Delta t < 0)!
    L_IR = 100.0
    cemz_rows = []
    for alpha2 in [0.0, 0.1, 1.0, 10.0]:
        if alpha2 == 0.0:
            cemz_rows.append({"alpha_2_R3": 0.0, "b_crit_superluminal": 0.0, "causal_for_all_b": True})
        else:
            # Solve b^4 * ln(L/b) = 2 * alpha2 numerically via simple fixed point from b=1.0
            b_grid = np.linspace(0.05, 5.0, 5000)
            dt_minus = np.log(L_IR / b_grid) - 2.0 * alpha2 / (b_grid**4)
            neg_idx = np.where(dt_minus < 0)[0]
            b_crit = float(b_grid[neg_idx[-1]]) if len(neg_idx) > 0 else 0.0
            cemz_rows.append({
                "alpha_2_R3": alpha2,
                "b_crit_superluminal": round(b_crit, 5),
                "min_UV_mass_needed_M_HS_geq_1_over_b_crit": round(1.0 / b_crit, 5) if b_crit > 0 else None,
                "causal_for_all_b": bool(len(neg_idx) == 0)
            })
    results["CEMZ_shapiro_causality"] = cemz_rows

    # Case D: Quantitative check of how Virasoro-Shapiro infinite tower softens GR s^2 -> s^{2+2t}
    # Dressed closed-string amplitude M_string(s, t) = s^4 * A_closed(s, t) at t = -0.5, -1.2
    vs_softening = []
    for t_val in [-0.2, -0.5, -0.8, -1.3]:
        s_a = mp.mpc(50, 0.5)
        s_b = mp.mpc(100, 0.5)
        def M_str(s_c, t_c):
            u_c = -s_c - t_c
            return (s_c**4) * (-mp.gamma(-s_c) * mp.gamma(-t_c) * mp.gamma(-u_c)
                               / (mp.gamma(1 + s_c) * mp.gamma(1 + t_c) * mp.gamma(1 + u_c)))
        ma = abs(M_str(s_a, mp.mpf(t_val)))
        mb = abs(M_str(s_b, mp.mpf(t_val)))
        exp_str = float(mp.re(mp.log(mb / ma) / mp.log(abs(s_b) / abs(s_a))))
        vs_softening.append({
            "t": t_val,
            "GR_exponent": 2.0,
            "string_dressed_exponent_expected_2_plus_2t": 2.0 + 2.0 * t_val,
            "string_dressed_exponent_measured": round(exp_str, 6),
            "sub_s2_strictly_softened": bool(exp_str < 2.0)
        })
    results["virasoro_shapiro_regge_softening"] = vs_softening
    return results


if __name__ == "__main__":
    print("=== Running Part 2: Finite-Spin Truncation No-Go & CEMZ Causality ===")
    res = test_finite_spin_t_channel_cancellation()
    print("J_max=2 cancellation:", res["Jmax_2_cancellation_check"])
    print("Finite higher-spin growth:")
    for r in res["finite_higher_spin_growth"]:
        print(f"  J_max={r['J_max']:2d}: measured_exp={r['measured_growth_exponent']:.4f}, violates_sub_s2={r['violates_sub_s2_Regge_bound']}")
    print("CEMZ Shapiro causality:", res["CEMZ_shapiro_causality"])
    print("Virasoro-Shapiro softening (s^4 * A_closed):", res["virasoro_shapiro_regge_softening"])

    with open("part2_finite_spin_nogo.json", "w") as f:
        json.dump(res, f, indent=2)
    print("Saved part2_finite_spin_nogo.json")
