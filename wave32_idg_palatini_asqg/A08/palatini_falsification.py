import json
import numpy as np
import sympy as sp


def palatini_exact_einstein_frame_derivation():
    """
    Symbolically verify Palatini R + alpha R^2 + xi h^2 R Einstein-frame reduction.
    Action: L_J = (M_P^2 / 2) * (1 + xi h^2 / M_P^2) * R + alpha * R^2 - 1/2 (dh)^2 - V(h)
    Introduce auxiliary field chi: R -> chi gives (M_P^2/2)*F*R + 2*alpha*chi*R - alpha*chi^2
    In Palatini formalism, Weyl rescaling g_munu -> Omega^2 g_munu changes R -> Omega^{-2} R
    with NO derivative terms for Omega!
    """
    Mp, xi, alpha, h, chi, V, X = sp.symbols("M_P xi alpha h chi V X", positive=True)
    F = 1 + xi * h**2 / Mp**2
    Omega2 = F + 4 * alpha * chi / Mp**2
    # Potential in Einstein frame before eliminating chi:
    # L_E = (M_P^2 / 2) R_E + X / Omega^2 - (V + alpha * chi^2) / Omega^4  (where X = -1/2 (dh)^2)
    U_raw = (V + alpha * chi**2) / Omega2**2
    # Kinetic term coefficient in front of X = -1/2 (dh)^2:
    # Solve d/dchi [ X / Omega^2 - (V + alpha chi^2) / Omega^4 ] = 0 for chi (with X = 0 for potential)
    dU_dchi = sp.simplify(sp.diff(U_raw, chi))
    chi_sol = sp.solve(sp.numer(dU_dchi), chi)[0]
    Omega2_sol = sp.simplify(Omega2.subs(chi, chi_sol))
    U_eff = sp.simplify(U_raw.subs(chi, chi_sol))
    # Now with X != 0, solve for chi to get higher-derivative (dh)^4 term!
    L_eff_chi = X / Omega2 - (V + alpha * chi**2) / Omega2**2
    dL_dchi = sp.simplify(sp.diff(L_eff_chi, chi))
    chi_sol_X = sp.solve(sp.numer(dL_dchi), chi)[0]
    L_eff_X = sp.simplify(L_eff_chi.subs(chi, chi_sol_X))
    # Expand L_eff_X in powers of X up to X^2
    L_series = sp.series(L_eff_X, X, 0, 3).removeO()
    coeff_X1 = sp.simplify(L_series.coeff(X, 1))
    coeff_X2 = sp.simplify(L_series.coeff(X, 2))
    return {
        "Omega2_at_X0": str(Omega2_sol),
        "U_eff_at_X0": str(U_eff),
        "kinetic_coeff_X1": str(coeff_X1),
        "higher_deriv_coeff_X2_dphi4": str(coeff_X2),
    }


def palatini_unitarity_and_inflation():
    """
    Quantify Palatini Higgs inflation (alpha=0) and Palatini R^2 Higgs inflation (alpha > 0).
    Uses reduced Planck mass M_P = 2.435e18 GeV.
    """
    M_P_GeV = 2.435e18
    A_s_obs = 2.10e-9
    ns_obs = 0.9743
    ns_err = 0.0034
    lam_H_inf = 0.01  # typical SM Higgs quartic at inflationary scale (before/near instability)

    # Pure Palatini Higgs inflation (alpha = 0):
    # A_s = lam * N^2 / (12 * pi^2 * xi)  => xi = lam * N^2 / (12 * pi^2 * A_s)
    # r = 2 / (xi * N^2)
    # Lambda_UV = M_P / sqrt(xi)
    # H_inf = sqrt(U_inf / (3 M_P^2)) where U_inf = lam * M_P^4 / (4 xi^2)
    results_alpha0 = []
    for N in [50, 55, 60, 65, 70, 75, 78]:
        xi = lam_H_inf * N**2 / (12 * np.pi**2 * A_s_obs)
        ns = 1.0 - 2.0 / N
        r = 2.0 / (xi * N**2)
        Lambda_UV_GeV = M_P_GeV / np.sqrt(xi)
        # Metric Higgs inflation comparison: Lambda_UV_metric = M_P / xi_metric
        # In metric: A_s = lam * N^2 / (72 * pi^2 * xi_m^2)
        xi_metric = np.sqrt(lam_H_inf * N**2 / (72 * np.pi**2 * A_s_obs))
        Lambda_UV_metric_GeV = M_P_GeV / xi_metric
        U_inf = lam_H_inf * M_P_GeV**4 / (4.0 * xi**2)
        H_inf_GeV = np.sqrt(U_inf / (3.0 * M_P_GeV**2))
        results_alpha0.append({
            "N_efolds": N,
            "xi_required": round(xi, 2),
            "ns": round(ns, 5),
            "ns_tension_sigma": round((ns_obs - ns) / ns_err, 2),
            "r": float(f"{r:.3e}"),
            "H_inf_GeV": float(f"{H_inf_GeV:.3e}"),
            "Lambda_UV_palatini_GeV": float(f"{Lambda_UV_GeV:.3e}"),
            "ratio_Lambda_UV_to_H_inf": round(Lambda_UV_GeV / H_inf_GeV, 2),
            "Lambda_UV_metric_GeV": float(f"{Lambda_UV_metric_GeV:.3e}"),
            "metric_ratio_Lambda_to_H": round(Lambda_UV_metric_GeV / (M_P_GeV / (np.sqrt(12) * xi_metric)), 2),
        })

    # Palatini R + alpha R^2 + xi h^2 R:
    # Effective quartic in U_eff = V / (F^2 + 8 alpha V / M_P^4) => plateau U_plat = M_P^4 / (8 alpha)
    # Slow-roll: A_s = N^2 / (12 * pi^2 * (xi / lam + 8 alpha))
    # r = 2 / (N^2 * (xi + 8 * alpha * lam))
    # Also higher-derivative (d phi)^4 coefficient: 2 * alpha / (M_P^4 * F^2) -> cutoff ~ M_P / alpha^{1/4}
    results_alpha_R2 = []
    for alpha_val in [1e5, 1e7, 1e8, 1e9, 1e10]:
        N = 55
        # Fix A_s by adjusting xi (if 8*alpha*lam < ...)
        # Note: A_s = lam * N^2 / (12 * pi^2 * (xi + 8 * alpha * lam))
        total_eff = lam_H_inf * N**2 / (12 * np.pi**2 * A_s_obs)
        xi_needed = total_eff - 8.0 * alpha_val * lam_H_inf
        r = 2.0 / (N**2 * total_eff) if xi_needed >= 0 else None
        Lambda_R2_cutoff_GeV = M_P_GeV / (alpha_val ** 0.25)
        Lambda_xi_cutoff_GeV = M_P_GeV / np.sqrt(xi_needed) if xi_needed > 0 else None
        results_alpha_R2.append({
            "alpha": float(f"{alpha_val:.1e}"),
            "xi_needed_for_As": round(xi_needed, 1) if xi_needed > 0 else "EXCEEDS_As_BOUND",
            "r_at_N55": float(f"{r:.3e}") if r is not None else None,
            "Lambda_R2_X2_cutoff_GeV": float(f"{Lambda_R2_cutoff_GeV:.3e}"),
            "Lambda_xi_cutoff_GeV": float(f"{Lambda_xi_cutoff_GeV:.3e}") if Lambda_xi_cutoff_GeV else None,
        })

    return {
        "palatini_alpha0": results_alpha0,
        "palatini_alpha_R2_N55": results_alpha_R2,
        "M_P_reduced_GeV": M_P_GeV,
        "lambda_H_assumed": lam_H_inf,
    }


def main():
    symb = palatini_exact_einstein_frame_derivation()
    quant = palatini_unitarity_and_inflation()
    result = {
        "candidate": "Palatini R + alpha R^2 + xi H^2 R",
        "symbolic_einstein_frame": symb,
        "inflation_and_uv_cutoff": quant,
        "parameters_k_eff": {
            "gravity_plus_nonminimal_params": ["alpha (R^2)", "xi (H^2 R)", "M_P (fixed)"],
            "hidden_EFT_infinite_tower": "Non-renormalizable above Lambda_UV; infinitely many higher-dim operators c_n O_n / Lambda_UV^{n-4}",
            "k_eff_action_level": 2,
            "k_eff_UV_complete": "infinity (EFT only, NOT UV complete)",
        },
        "ew_stability_and_fifth_force": {
            "ew_stability_solved_by_gravity_alone": False,
            "note": "Does not tame SM Higgs quartic beta_lambda < 0 unless supplemented by threshold/BSM effects; Palatini R^2 gives no extra propagating scalar DOF so no fifth force from scalaron.",
            "r_ratio_observability_2050": "r ~ 10^-11 to 10^-13 — COMPLETELY UNOBSERVABLE before 2050 (LiteBIRD/CMB-S4 sensitivity ~ 10^-3).",
        },
    }
    with open("palatini_falsification.json", "w") as f:
        json.dump(result, f, indent=2)
    print("Wrote palatini_falsification.json")
    print("Symbolic U_eff:", symb["U_eff_at_X0"])
    print("Symbolic X^2 (dphi^4) coeff:", symb["higher_deriv_coeff_X2_dphi4"])
    for row in quant["palatini_alpha0"]:
        if row["N_efolds"] in [55, 60, 78]:
            print(f"N={row['N_efolds']}: xi={row['xi_required']:.2e}, ns={row['ns']} ({row['ns_tension_sigma']} sigma), r={row['r']:.2e}, Lambda_UV={row['Lambda_UV_palatini_GeV']:.2e} GeV")


if __name__ == "__main__":
    main()
