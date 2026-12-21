"""
Wave 21 Agent 10: Grand Unified Action & Parameter-Count Parsimony Audit
of ICSF-HTN v9 vs. GR + LambdaCDM + Starobinsky.

PURE LOCAL Python (numpy/scipy only). No network calls.
Note on provenance:
  - Anchors explicitly cited from Waves 1-20 (v9) brief:
      * Bridge 3: z = +0.411, 0/20,085 Bekenstein violations
      * Bridge 6: xi = 0 hyperbolic alpha-attractor, 4.36 - 47.13 sigma vs R^2
      * Bridge 2: 5 - 6 sigma Schwarzschild Weyl detection
      * Bridge 4: exact deep-bulk Radiation-FLRW null purity
      * Bridge 1/5: 10-12 digit LD80 remnant invariants; Model III/IIb echoes
      * Discrete choices: chi = 4, M = 6
      * Falsified: xi_* routes, MSS lambda_L = 1.0, 25 Hz SGWB bounds
  - Dataset sensitivities, prior widths, and N_eff counts are explicitly
    tagged as parametric modeling assumptions for the 2026-2040 forecast.
"""

import json
import math
import numpy as np
from scipy import integrate, stats, linalg

# ==============================================================================
# 1. PARAMETER, DoF, AND DIMENSIONAL-REDUCTION REGISTRY (ALL 6 BRIDGES)
# ==============================================================================

PARAMETER_REGISTRY = [
    # --- Category (a): Derived / Fixed by UV Fixed Point, Symmetry, or Geometry ---
    {"bridge": "B1 (UV/Geom)", "symbol": "c, hbar", "class": "a_fixed", "mass_dim": 0,
     "value_or_range": "1, 1", "source": "Natural units / dimensional anchor", "k_cont": 0},
    {"bridge": "B1 (UV/Geom)", "symbol": "M_Pl (G_N^-1/2)", "class": "a_fixed", "mass_dim": 1,
     "value_or_range": "2.435e18 GeV", "source": "Shared scale anchor (same as GR)", "k_cont": 0},
    {"bridge": "B1 (UV/Geom)", "symbol": "g_*, lambda_*", "class": "a_fixed", "mass_dim": 0,
     "value_or_range": "UV fixed point", "source": "Fixed by RG beta_i=0 (0 free)", "k_cont": 0},
    {"bridge": "B1 (UV/Geom)", "symbol": "I_LD80 (remnant inv.)", "class": "a_fixed", "mass_dim": 0,
     "value_or_range": "10-12 digit", "source": "Output invariant of UV/remnant map", "k_cont": 0},
    {"bridge": "B2 (Weyl)", "symbol": "C_abcd^2 norm", "class": "a_fixed", "mass_dim": 0,
     "value_or_range": "Fixed by B1", "source": "Induced by Gauss-Bonnet/Weyl reduction", "k_cont": 0},
    {"bridge": "B3 (Bekenstein)", "symbol": "S_BH / A = 1/(4G)", "class": "a_fixed", "mass_dim": 0,
     "value_or_range": "1/4 (0/20,085 viol.)", "source": "Derived; z=+0.411 test statistic", "k_cont": 0},
    {"bridge": "B4 (Rad-FLRW)", "symbol": "w_rad", "class": "a_fixed", "mass_dim": 0,
     "value_or_range": "1/3", "source": "Exact conformal/null-purity symmetry", "k_cont": 0},
    {"bridge": "B4 (Rad-FLRW)", "symbol": "Purity P_null", "class": "a_fixed", "mass_dim": 0,
     "value_or_range": "1.0 (exact)", "source": "Deep-bulk Radiation-FLRW identity", "k_cont": 0},
    {"bridge": "B6 (Inflation)", "symbol": "xi", "class": "a_fixed", "mass_dim": 0,
     "value_or_range": "0", "source": "xi_* falsified; minimal coupling fixed", "k_cont": 0},
    {"bridge": "B6 (Inflation)", "symbol": "A_s (V_0)", "class": "a_fixed", "mass_dim": 4,
     "value_or_range": "2.1e-9 (norm)", "source": "Shared CMB normalization (same as R^2)", "k_cont": 0},

    # --- Category (b): Discrete Topological / Structural Choices ---
    {"bridge": "B1 (UV/Geom)", "symbol": "chi (Euler char.)", "class": "b_discrete", "mass_dim": 0,
     "value_or_range": "4", "source": "Topological choice (e.g. K3/S^4-class)", "cardinality": 4, "k_cont": 0},
    {"bridge": "B1 (UV/Geom)", "symbol": "M (internal/sector #)", "class": "b_discrete", "mass_dim": 0,
     "value_or_range": "6", "source": "Discrete structural multiplicity", "cardinality": 6, "k_cont": 0},
    {"bridge": "B5 (Echoes)", "symbol": "Branch (III vs IIb)", "class": "b_discrete", "mass_dim": 0,
     "value_or_range": "{III, IIb}", "source": "Discrete BC/horizon model choice", "cardinality": 2, "k_cont": 0},
    {"bridge": "B6 (Inflation)", "symbol": "Potential family", "class": "b_discrete", "mass_dim": 0,
     "value_or_range": "T/E hyperbolic", "source": "Discrete choice vs R^2 (2 families)", "cardinality": 2, "k_cont": 0},

    # --- Category (c): Irreducible Continuous Free Phenomenological Parameters ---
    {"bridge": "B6 (Inflation)", "symbol": "alpha", "class": "c_free", "mass_dim": 0,
     "value_or_range": "0.1 - 10 (log prior)", "source": "Poincare disk curvature; sets r=12a/N^2", "k_cont": 1},
    {"bridge": "B5 (Echoes)", "symbol": "eta_abs", "class": "c_free", "mass_dim": 0,
     "value_or_range": "0.0 - 1.0 (uniform)", "source": "Horizon absorption / reflectivity (1-|R|)", "k_cont": 1},
    {"bridge": "B5 (Echoes)", "symbol": "f_ov", "class": "c_free", "mass_dim": 0,
     "value_or_range": "0.01 - 1.0 (log/unif)", "source": "Self-healing chirp / overlap fraction", "k_cont": 1},
    {"bridge": "B2 (Weyl/Eff)", "symbol": "c_W (residual Weyl)", "class": "c_free", "mass_dim": -2,
     "value_or_range": "O(1) M_Pl^-2 or L^2", "source": "Effective Weyl coupling if unfixed by B1", "k_cont": 1},
    {"bridge": "B3 (Bekenstein)", "symbol": "gamma_B (log-area)", "class": "c_free", "mass_dim": 0,
     "value_or_range": "O(1)", "source": "Optional sub-leading log-area coeff.", "k_cont": 1},
]

# Effective differential parameter counts (relative to shared GR + LambdaCDM + A_s baseline)
# Baseline GR + LambdaCDM + Starobinsky R^2:
#   Shared nuisance params: Omega_b h^2, Omega_c h^2, H_0, tau, A_s (5)
#   Model-specific continuous params: N_* (efolds) is shared / weakly constrained in [50,60];
#   Starobinsky R^2 fixes alpha = 1 exactly -> delta k_cont = 0 relative to baseline!
#   (In absolute terms, GR+LCDM+Starobinsky has 6 standard LCDM params where n_s is predicted
#    from N_*, or 5+1=6 including N_*.)

BRANCHES = {
    "GR+LCDM+Starobinsky (Baseline)": {
        "k_cont_diff": 0,
        "k_disc_choices": 1,
        "disc_log_prior": 0.0,
        "description": "alpha=1 fixed (R^2), no echoes, GR Weyl, exact Bekenstein",
        "params": [],
    },
    "ICSF-HTN v9 Single-Channel (B6 alpha)": {
        "k_cont_diff": 1,
        "k_disc_choices": 2,  # T/E family
        "disc_log_prior": -math.log(2),
        "description": "Minimal inflation branch: free alpha (xi=0); B1-B5 fixed",
        "params": [
            {"name": "alpha", "prior_width": math.log(100.0), "log_param": True, "sigma_post_frac": 0.12},
        ],
    },
    "ICSF-HTN v9 Minimal 2-Param (alpha, eta_abs)": {
        "k_cont_diff": 2,
        "k_disc_choices": 2 * 2,  # {T/E} x {III, IIb}
        "disc_log_prior": -math.log(4),
        "description": "Inflation alpha + Echo absorption eta_abs; f_ov, c_W, gamma_B fixed",
        "params": [
            {"name": "alpha", "prior_width": math.log(100.0), "log_param": True, "sigma_post_frac": 0.12},
            {"name": "eta_abs", "prior_width": 1.0, "log_param": False, "sigma_post_abs": 0.08},
        ],
    },
    "ICSF-HTN v9 Core 3-Param (alpha, eta_abs, f_ov)": {
        "k_cont_diff": 3,
        "k_disc_choices": 4 * 6 * 2 * 2,  # chi, M, III/IIb, T/E
        "disc_log_prior": -math.log(96),
        "description": "Core phenomenological set + full discrete prior penalty",
        "params": [
            {"name": "alpha", "prior_width": math.log(100.0), "log_param": True, "sigma_post_frac": 0.12},
            {"name": "eta_abs", "prior_width": 1.0, "log_param": False, "sigma_post_abs": 0.08},
            {"name": "f_ov", "prior_width": math.log(100.0), "log_param": True, "sigma_post_frac": 0.15},
        ],
    },
    "ICSF-HTN v9 Full 6-Bridge (5 cont + discrete)": {
        "k_cont_diff": 5,
        "k_disc_choices": 4 * 6 * 2 * 2,  # 96 discrete configurations
        "disc_log_prior": -math.log(96),
        "description": "Conservative worst-case: alpha, eta_abs, f_ov, c_W, gamma_B + disc.",
        "params": [
            {"name": "alpha", "prior_width": math.log(100.0), "log_param": True, "sigma_post_frac": 0.12},
            {"name": "eta_abs", "prior_width": 1.0, "log_param": False, "sigma_post_abs": 0.08},
            {"name": "f_ov", "prior_width": math.log(100.0), "log_param": True, "sigma_post_frac": 0.15},
            {"name": "c_W", "prior_width": 10.0, "log_param": False, "sigma_post_abs": 0.9},
            {"name": "gamma_B", "prior_width": 10.0, "log_param": False, "sigma_post_abs": 1.5},
        ],
    },
}

# ==============================================================================
# 2. 2026-2040 MULTI-MESSENGER DATASET SCENARIOS
# ==============================================================================
# Effective degrees of freedom (N_eff) and projected delta_chi^2 vs Baseline

DATASETS = {
    "CMB-S4 + LiteBIRD (Low edge, 4.36 sigma)": {
        "N_eff": 1200,
        "dchi2_B6": 4.36 ** 2,     # 19.01 (prompt lower bound)
        "dchi2_B2": 0.0,
        "dchi2_B5": 0.0,
        "dchi2_B3": 0.0,
        "notes": "Prompt B6 lower bound (4.36 sigma vs R^2); CMB-only",
    },
    "CMB-S4 + LiteBIRD (High edge, 47.13 sigma)": {
        "N_eff": 1200,
        "dchi2_B6": 47.13 ** 2,    # 2221.24 (prompt upper bound)
        "dchi2_B2": 0.0,
        "dchi2_B5": 0.0,
        "dchi2_B3": 0.0,
        "notes": "Prompt B6 upper bound (47.13 sigma vs R^2); CMB-only",
    },
    "LVK O4/O5 (2026-2029, Echoes+SGWB)": {
        "N_eff": 450,
        "dchi2_B6": 0.0,
        "dchi2_B2": 2.0 ** 2,      # marginal 2 sigma Weyl
        "dchi2_B5": 2.5 ** 2,      # marginal 2.5 sigma echo hint
        "dchi2_B3": 0.0,
        "notes": "Pre-3G GW era; modeling assumption",
    },
    "Full 2026-2040 Combined (Conservative)": {
        "N_eff": 6500,             # CMB-S4+LB (1200) + LVK (450) + ET (2000) + CE (2000) + LISA (850)
        "dchi2_B6": 4.36 ** 2,     # 19.01 (prompt lower bound)
        "dchi2_B2": 5.0 ** 2,      # 25.00 (prompt 5 sigma Weyl lower bound)
        "dchi2_B5": 5.0 ** 2,      # 25.00 (conservative 2035+ echo/chirp threshold)
        "dchi2_B3": 0.411 ** 2,    # 0.17  (prompt z=+0.411 Bekenstein consistency)
        "notes": "Lower bounds of B6 (4.36s), B2 (5s), decisive B5 (5s)",
    },
    "Full 2026-2040 Combined (Nominal)": {
        "N_eff": 6500,
        "dchi2_B6": 15.0 ** 2,     # 225.00 (mid-range inside 4.36-47.13s)
        "dchi2_B2": 5.5 ** 2,      # 30.25 (mid-point of 5-6s Weyl)
        "dchi2_B5": 7.0 ** 2,      # 49.00 (decisive 2035+ ET/CE echoes & chirps)
        "dchi2_B3": 0.411 ** 2,    # 0.17
        "notes": "Mid-range B6 (15s), B2 (5.5s), strong B5 (7s)",
    },
    "Full 2026-2040 Combined (Optimistic)": {
        "N_eff": 6500,
        "dchi2_B6": 47.13 ** 2,    # 2221.24 (prompt upper bound)
        "dchi2_B2": 6.0 ** 2,      # 36.00 (prompt 6s Weyl upper bound)
        "dchi2_B5": 10.0 ** 2,     # 100.00 (high-SNR golden binary ET+CE+LISA)
        "dchi2_B3": 0.411 ** 2,    # 0.17
        "notes": "Upper bounds B6 (47.13s), B2 (6s), high-SNR B5 (10s)",
    },
}


def compute_branch_dchi2(branch_name, ds):
    """Map dataset bridge signals to the branch's active channels."""
    if branch_name.startswith("GR+LCDM"):
        return 0.0
    elif "Single-Channel" in branch_name:
        return ds["dchi2_B6"]
    elif "Minimal 2-Param" in branch_name:
        return ds["dchi2_B6"] + ds["dchi2_B5"]
    elif "Core 3-Param" in branch_name:
        return ds["dchi2_B6"] + ds["dchi2_B5"] + ds["dchi2_B2"]
    elif "Full 6-Bridge" in branch_name:
        return ds["dchi2_B6"] + ds["dchi2_B5"] + ds["dchi2_B2"] + ds["dchi2_B3"]
    return 0.0


def compute_occam_laplace(params):
    """
    Laplace-approximated log Occam factor:
      ln O = sum_i ln( sqrt(2*pi) * sigma_post_i / prior_width_i )
    Returns (ln_O_cont, per_param_details).
    """
    ln_O = 0.0
    details = []
    for p in params:
        sigma = p["sigma_post_frac"] if p["log_param"] else p["sigma_post_abs"]
        width = p["prior_width"]
        # Guard against posterior exceeding prior width (clipped to 1.0 max Occam factor)
        ratio = min(math.sqrt(2.0 * math.pi) * sigma / width, 1.0)
        lo = math.log(ratio)
        ln_O += lo
        details.append((p["name"], sigma, width, lo))
    return ln_O, details


def verify_occam_exact_1d(sigma=0.12, width=math.log(100.0)):
    """Compare Laplace approximation against exact 1D Gaussian-in-box integral."""
    # Integral of N(mu, sigma^2) over [mu - width/2, mu + width/2], divided by width
    half = width / 2.0
    exact_int, _ = integrate.quad(
        lambda x: (1.0 / width) * math.exp(-0.5 * (x / sigma) ** 2),
        -half, half, epsabs=1e-14, epsrel=1e-14
    )
    ln_O_exact = math.log(exact_int)
    ln_O_laplace = math.log(math.sqrt(2.0 * math.pi) * sigma / width)
    return ln_O_exact, ln_O_laplace, abs(ln_O_exact - ln_O_laplace)


def jeffreys_verdict(ln_B):
    """Jeffreys' scale on ln(B_10)."""
    if ln_B >= 5.0:
        return "Decisive FOR ICSF"
    elif ln_B >= 2.5:
        return "Strong FOR ICSF"
    elif ln_B >= 1.0:
        return "Moderate FOR ICSF"
    elif ln_B > -1.0:
        return "Inconclusive"
    elif ln_B > -2.5:
        return "Moderate FOR GR"
    elif ln_B > -5.0:
        return "Strong FOR GR"
    else:
        return "Decisive FOR GR"


# ==============================================================================
# 3. FINE-TUNING (BARBIERI-GIUDICE) & FISHER DEGENERACY AUDIT
# ==============================================================================

def fine_tuning_audit():
    """
    Barbieri-Giudice measure: Delta_BG = |d ln O / d ln theta|
    for key ICSF-HTN v9 observables.
    """
    results = []
    # 1. r = 12 * alpha / N_*^2
    #    d ln r / d ln alpha = 1.0; d ln r / d ln N_* = -2.0
    results.append(("r = 12*alpha / N_*^2", "alpha", 1.0, "Natural (O(1))"))
    results.append(("r = 12*alpha / N_*^2", "N_*", 2.0, "Natural (O(1))"))

    # 2. n_s = 1 - 2 / N_* (independent of alpha at leading order!)
    N_star = 55.0
    n_s = 1.0 - 2.0 / N_star
    # d ln n_s / d ln N_* = (2 / N_*) / (1 - 2/N_*)
    bg_ns = (2.0 / N_star) / n_s
    # d ln (1 - n_s) / d ln N_* = 1.0
    results.append(("1 - n_s = 2 / N_*", "N_*", 1.0, "Natural (O(1))"))
    results.append(("n_s (absolute)", "N_*", bg_ns, "Natural (<0.1)"))

    # 3. Echo delay time: Delta t_echo = 4 M ln(1 / eps_UV)
    #    where eps_UV = l_Pl / r_s ~ 10^-38 for stellar BH
    eps_uv = 1e-38
    ln_inv_eps = math.log(1.0 / eps_uv)  # ~87.5
    bg_dt_eps = 1.0 / ln_inv_eps
    results.append(("Delta t_echo ~ 4M ln(1/eps)", "eps_UV", bg_dt_eps, "Log-insensitive (0.011)"))
    results.append(("Delta t_echo ~ 4M ln(1/eps)", "M", 1.0, "Natural (O(1))"))

    # 4. Echo amplitude ratio: A_echo / A_ring ~ (1 - eta_abs) * f_ov
    eta_vals = [0.5, 0.9, 0.99]
    for eta in eta_vals:
        bg_eta = eta / (1.0 - eta)
        note = "Mild" if bg_eta <= 2 else ("Moderate" if bg_eta <= 15 else "FINE-TUNED!")
        results.append((f"A_echo ~ (1-eta_abs) at eta={eta}", "eta_abs", bg_eta, note))

    # 5. Deep-bulk Radiation-FLRW null purity & Bekenstein saturation
    results.append(("A_echo ~ f_ov", "f_ov", 1.0, "Natural (O(1))"))
    return results


def fisher_degeneracy_audit():
    """
    Construct representative normalized 2x2 Fisher matrix for the echo sector
    (eta_abs, f_ov) where amplitude A = (1 - eta_abs) * f_ov is strongly measured,
    while shape/phase weakly breaks the degeneracy (fractional correlation rho).
    """
    rhos = [0.0, 0.70, 0.90, 0.95, 0.99]
    out = []
    for rho in rhos:
        # Normalized correlation matrix
        F = np.array([[1.0, rho], [rho, 1.0]])
        evals = linalg.eigvalsh(F)
        cond = evals[-1] / evals[0]
        vif = 1.0 / (1.0 - rho ** 2)
        out.append((rho, evals[0], evals[1], cond, vif))
    return out


# ==============================================================================
# 4. MAIN REPORT GENERATION
# ==============================================================================

def main():
    print("=" * 88)
    print("WAVE 21 AGENT 10: ICSF-HTN v9 GRAND UNIFIED ACTION & PARSIMONY AUDIT")
    print("=" * 88)

    # --- PART 1: Parameter Count ---
    n_a = sum(1 for x in PARAMETER_REGISTRY if x["class"] == "a_fixed")
    n_b = sum(1 for x in PARAMETER_REGISTRY if x["class"] == "b_discrete")
    n_c = sum(1 for x in PARAMETER_REGISTRY if x["class"] == "c_free")
    disc_prod = math.prod(x["cardinality"] for x in PARAMETER_REGISTRY if x["class"] == "b_discrete")

    print("\n[1] PARAMETER & DoF CLASSIFICATION ACROSS ALL 6 BRIDGES")
    print(f"    (a) Derived / fixed (0 free continuous params): {n_a} symbols")
    print(f"    (b) Discrete topological / structural choices:  {n_b} choices (product |D| = {disc_prod}, log|D| = {math.log(disc_prod):.3f})")
    print(f"    (c) Irreducible continuous free params (max):   {n_c} params (3 core: alpha, eta_abs, f_ov + 2 optional: c_W, gamma_B)")
    print("-" * 88)
    print(f"{'Bridge':<16} {'Symbol':<24} {'Class':<12} {'Dim':>4}  {'Value / Range':<24}")
    print("-" * 88)
    for row in PARAMETER_REGISTRY:
        print(f"{row['bridge']:<16} {row['symbol']:<24} {row['class']:<12} {row['mass_dim']:>4}  {row['value_or_range']:<24}")

    # --- PART 1b: Exact vs Laplace Occam verification ---
    ln_O_ex, ln_O_lap, diff = verify_occam_exact_1d(sigma=0.12, width=math.log(100.0))
    print(f"\n[1b] OCCAM INTEGRAL VERIFICATION (1D alpha, log-prior [0.1,10], sigma_ln_alpha=0.12):")
    print(f"     Exact quad integral: ln O = {ln_O_ex:.10f}")
    print(f"     Laplace approx:      ln O = {ln_O_lap:.10f}")
    print(f"     Abs error:           |d|  = {diff:.3e}")

    # --- PART 2: AIC, BIC, Bayesian Occam Factor Table ---
    print("\n[2] EXACT dAIC, dBIC, AND BAYESIAN OCCAM PENALTIES (vs GR+LCDM+Starobinsky)")
    print("    Conventions: dAIC = 2*dk - dchi2  (< 0 favors ICSF)")
    print("                 dBIC = dk*ln(N) - dchi2  (< 0 favors ICSF)")
    print("                 ln B_10 = 0.5*dchi2 + ln O_cont + ln P_disc  (> 0 favors ICSF)")

    summary_rows = []
    for ds_name, ds in DATASETS.items():
        print("\n" + "-" * 88)
        print(f"DATASET: {ds_name}  [N_eff = {ds['N_eff']}]")
        print(f"  {ds['notes']}")
        print(f"{'Branch':<46} {'dk':>2} {'dchi2':>8} {'dAIC':>9} {'dBIC':>9} {'lnO_c':>7} {'lnP_d':>6} {'lnB10':>8}  {'Verdict'}")
        for b_name, br in BRANCHES.items():
            if b_name.startswith("GR+LCDM"):
                continue
            dk = br["k_cont_diff"]
            dchi2 = compute_branch_dchi2(b_name, ds)
            daic = 2.0 * dk - dchi2
            dbic = dk * math.log(ds["N_eff"]) - dchi2
            ln_O_c, _ = compute_occam_laplace(br["params"])
            ln_P_d = br["disc_log_prior"]
            ln_B = 0.5 * dchi2 + ln_O_c + ln_P_d
            verd = jeffreys_verdict(ln_B)
            print(f"{b_name:<46} {dk:>2} {dchi2:>8.2f} {daic:>9.2f} {dbic:>9.2f} {ln_O_c:>7.2f} {ln_P_d:>6.2f} {ln_B:>8.2f}  {verd}")
            summary_rows.append({
                "dataset": ds_name, "branch": b_name, "dk": dk,
                "dchi2": round(dchi2, 4), "dAIC": round(daic, 4),
                "dBIC": round(dbic, 4), "lnO_cont": round(ln_O_c, 4),
                "lnP_disc": round(ln_P_d, 4), "lnB10": round(ln_B, 4),
                "verdict": verd,
            })

    # --- PART 2b: Critical Threshold Analysis ---
    print("\n[2b] MINIMUM SIGNAL THRESHOLD (sigma_min) TO OVERCOME OCCAM PENALTY (ln B_10 >= 5.0)")
    print(f"{'Branch':<46} {'dk':>2} {'lnO_c':>7} {'lnP_d':>6} {'dchi2_min':>10} {'sigma_min':>10} {'dBIC=0 sig':>10}")
    for b_name, br in BRANCHES.items():
        if b_name.startswith("GR+LCDM"):
            continue
        dk = br["k_cont_diff"]
        ln_O_c, _ = compute_occam_laplace(br["params"])
        ln_P_d = br["disc_log_prior"]
        dchi2_min_B5 = 2.0 * (5.0 - ln_O_c - ln_P_d)
        sigma_min_B5 = math.sqrt(dchi2_min_B5)
        sigma_min_BIC = math.sqrt(dk * math.log(6500.0))
        print(f"{b_name:<46} {dk:>2} {ln_O_c:>7.2f} {ln_P_d:>6.2f} {dchi2_min_B5:>10.2f} {sigma_min_B5:>10.2f} {sigma_min_BIC:>10.2f}")

    # --- PART 3: Fine-Tuning & Degeneracy Audit ---
    print("\n[3] BARBIERI-GIUDICE FINE-TUNING MEASURE (Delta_BG = |d ln O / d ln theta|)")
    print(f"{'Observable':<36} {'Param':<10} {'Delta_BG':>10}  {'Assessment'}")
    for obs, par, bg, note in fine_tuning_audit():
        print(f"{obs:<36} {par:<10} {bg:>10.3f}  {note}")

    print("\n[3b] ECHO-SECTOR DEGENERACY AUDIT (eta_abs vs f_ov, A_echo = (1-eta_abs)*f_ov)")
    print(f"{'rho':>6} {'lambda_min':>12} {'lambda_max':>12} {'cond(F)':>10} {'VIF':>10}")
    for rho, lmin, lmax, cond, vif in fisher_degeneracy_audit():
        print(f"{rho:>6.2f} {lmin:>12.4f} {lmax:>12.4f} {cond:>10.2f} {vif:>10.2f}")

    # --- Save JSON output ---
    out_path = "/working_dir/c_869a3c89ea3ced09/wave21_parsimony_audit_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "parameter_counts": {"a_fixed": n_a, "b_discrete": n_b, "c_free_max": n_c, "disc_cardinality": disc_prod},
            "occam_verification_1d": {"exact": ln_O_ex, "laplace": ln_O_lap, "abs_err": diff},
            "model_comparison": summary_rows,
        }, f, indent=2)
    print(f"\nSaved numerical JSON summary to: {out_path}")


if __name__ == "__main__":
    main()
