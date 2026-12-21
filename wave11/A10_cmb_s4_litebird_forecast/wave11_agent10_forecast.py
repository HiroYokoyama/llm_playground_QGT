import os
import warnings
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ==============================================================================
# 1. EXACT f(R) GRAVITY SLOW-ROLL SOLVER (Einstein Frame, M = M_Pl-normalized)
# ==============================================================================
def compute_slow_roll_fR(f_func, fp_func, fpp_func, N_target=55.0, R_min_end=0.05, R_max_end=50.0, R_max_star=5000.0):
    """
    Exact Einstein-frame slow-roll observables (n_s, r, alpha_s) for any ghost-free f(R).
    Uses exact parametric relations in R (with F = f'(R) = exp(sqrt(2/3)*phi)):
      eps_V(R) = (1/3) * ((2f - R F) / (R F - f))^2
      V_,phi / V = sqrt(2/3) * (2f - R F) / (R F - f)
      dphi / dR = sqrt(3/2) * F' / F
      N_e(R_*) = (3/2) * int_{R_end}^{R_*} (F'/F) * (R F - f) / (2f - R F) dR
    """
    def g(r):
        f = f_func(r)
        fp = fp_func(r)
        denom = r * fp - f
        if abs(denom) < 1e-30:
            return np.inf
        return np.sqrt(2.0 / 3.0) * (2.0 * f - r * fp) / denom

    def eps_V(r):
        gv = g(r)
        return 0.5 * gv * gv

    def dphi_dR(r):
        return np.sqrt(1.5) * fpp_func(r) / fp_func(r)

    def dg_dphi(r):
        h = 1e-6 * max(1.0, abs(r))
        return ((g(r + h) - g(r - h)) / (2.0 * h)) / dphi_dR(r)

    def eta_V(r):
        return dg_dphi(r) + g(r)**2

    def xi2_V(r):
        h = 1e-4 * max(1.0, abs(r))
        d2g_dphi2 = ((dg_dphi(r + h) - dg_dphi(r - h)) / (2.0 * h)) / dphi_dR(r)
        gv = g(r)
        ev = dg_dphi(r) + gv**2
        return gv * (d2g_dphi2 + 3.0 * ev * gv - 2.0 * gv**3)

    # Locate R_end where eps_V(R_end) = 1
    R_end = brentq(lambda r: eps_V(r) - 1.0, R_min_end, R_max_end, xtol=1e-10)

    def integrand(r):
        f = f_func(r)
        fp = fp_func(r)
        fpp = fpp_func(r)
        return 1.5 * (fpp / fp) * (r * fp - f) / (2.0 * f - r * fp)

    def N_of_R(R_star):
        val, _ = quad(integrand, R_end, R_star, epsabs=1e-10, epsrel=1e-10, limit=200)
        return val

    # Bracket R_star adaptively
    R_lo = R_end * 1.05
    R_hi = max(R_end * 10.0, 200.0)
    while N_of_R(R_hi) < N_target and R_hi < R_max_star:
        R_hi *= 2.0
    if N_of_R(R_hi) < N_target:
        raise RuntimeError(f"Could not reach N_target={N_target} before R_max_star={R_max_star}")

    R_star = brentq(lambda r: N_of_R(r) - N_target, R_lo, R_hi, xtol=1e-9)
    ev = eps_V(R_star)
    etav = eta_V(R_star)
    xi2v = xi2_V(R_star)

    ns = 1.0 - 6.0 * ev + 2.0 * etav
    r_val = 16.0 * ev
    alpha_s = 16.0 * ev * etav - 24.0 * ev**2 - 2.0 * xi2v
    return {"R_end": R_end, "R_star": R_star, "ns": ns, "r": r_val, "alpha_s": alpha_s, "eps": ev, "eta": etav}


# ==============================================================================
# 2. MODEL DEFINITIONS
# ==============================================================================
def make_starobinsky():
    f = lambda R: R + R**2 / 6.0
    fp = lambda R: 1.0 + R / 3.0
    fpp = lambda R: 1.0 / 3.0
    return f, fp, fpp

def make_pade(a1, cp):
    """
    Non-polynomial Pade [1/1] f(R) resummation:
      f(R) = R + (R^2 / 6) * (1 + a1 * R) / (1 + cp * R)
    Small-R expansion: f(R) = R + R^2/6 + ((a1 - cp)/6) R^3 + O(R^4)
    For a1=0.1, cp=0.2686 => gamma_3^FRG = (a1 - cp)/6 = -2.810e-2.
    Ghost-free condition for all R >= 0 holds when a1 > 0, cp > 0 and f''(R) > 0.
    """
    def f(R):
        return R + (R**2 / 6.0) * (1.0 + a1 * R) / (1.0 + cp * R)
    def fp(R):
        num = 1.0 + a1 * R
        den = 1.0 + cp * R
        d_frac = (a1 - cp) / (den**2)
        return 1.0 + (R / 3.0) * (num / den) + (R**2 / 6.0) * d_frac
    def fpp(R):
        num = 1.0 + a1 * R
        den = 1.0 + cp * R
        d_frac = (a1 - cp) / (den**2)
        d2_frac = -2.0 * cp * (a1 - cp) / (den**3)
        return (1.0 / 3.0) * (num / den) + (2.0 * R / 3.0) * d_frac + (R**2 / 6.0) * d2_frac
    return f, fp, fpp

def make_log_rg(alpha_log):
    """
    Log-RG improved Starobinsky gravity:
      f(R) = R + (R^2 / 6) * (1 + alpha_log * ln(R))
    """
    def f(R):
        return R + (R**2 / 6.0) * (1.0 + alpha_log * np.log(R))
    def fp(R):
        return 1.0 + (R / 3.0) * (1.0 + alpha_log * np.log(R)) + (R / 6.0) * alpha_log
    def fpp(R):
        return (1.0 / 3.0) * (1.0 + alpha_log * np.log(R)) + 0.5 * alpha_log
    return f, fp, fpp

def make_poly_r3(gamma3):
    """
    Polynomial R^3 extension of Starobinsky:
      f(R) = R + R^2 / 6 + gamma3 * R^3
    """
    f = lambda R: R + R**2 / 6.0 + gamma3 * R**3
    fp = lambda R: 1.0 + R / 3.0 + 3.0 * gamma3 * R**2
    fpp = lambda R: 1.0 / 3.0 + 6.0 * gamma3 * R
    return f, fp, fpp


def is_ghost_free_pade(a1, cp, R_grid=None):
    if a1 <= 0.0 or cp <= 0.0:
        return False
    _, _, fpp = make_pade(a1, cp)
    if R_grid is None:
        R_grid = np.logspace(-2, 4, 300)
    vals = np.array([fpp(r) for r in R_grid])
    return np.all(vals > 0.0)


# ==============================================================================
# 3. EXPERIMENTS (Fisher diagonal covariance specifications from brief)
# ==============================================================================
EXPERIMENTS = [
    {"name": "Planck 2018 + BK18",   "sigma_ns": 0.0042, "sigma_r": 0.0180,  "sigma_alphas": 0.0067},
    {"name": "Simons Observatory",   "sigma_ns": 0.0025, "sigma_r": 0.0030,  "sigma_alphas": 0.0040},
    {"name": "LiteBIRD (alone)",     "sigma_ns": 0.0042, "sigma_r": 0.0010,  "sigma_alphas": 0.0067},
    {"name": "CMB-S4 (alone)",       "sigma_ns": 0.0020, "sigma_r": 0.00050, "sigma_alphas": 0.0020},
    {"name": "CMB-S4 + LiteBIRD",    "sigma_ns": 0.0018, "sigma_r": 0.00045, "sigma_alphas": 0.0020},
]

# Prompt Wave 10 Agent 2 reference values at N_e = 55
REF_N55 = {
    "Starobinsky": (0.964445, 0.003643),
    "Pade[1/1]":   (0.964156, 0.003719),
    "Poly R^3":    (0.972526, 0.004570),
}

# ==============================================================================
# 4. COMPUTE EXACT CURVES OVER N_e in [50, 60]
# ==============================================================================
Ne_grid = np.linspace(50.0, 60.0, 41)
models = {
    "Starobinsky":          make_starobinsky(),
    "Pade[1/1]":            make_pade(0.1, 0.2686),
    "Log-RG (+6e-3)":       make_log_rg(+6e-3),
    "Log-RG (-6e-3)":       make_log_rg(-6e-3),
    "Poly R^3 (-3.075e-6)": make_poly_r3(-3.075e-6),
}

curves = {}
print("=" * 90)
print("SECTION 1: EXACT SLOW-ROLL OBSERVABLES AT N_e = 50, 55, 60")
print("=" * 90)
print(f"{'Model':22s} | {'N_e':>4s} | {'n_s':>9s} | {'r':>9s} | {'alpha_s':>10s} | {'R_star':>8s}")
print("-" * 90)
for mname, funcs in models.items():
    ns_arr, r_arr, as_arr = [], [], []
    for Ne in Ne_grid:
        res = compute_slow_roll_fR(*funcs, N_target=Ne, R_max_star=10000.0)
        ns_arr.append(res["ns"])
        r_arr.append(res["r"])
        as_arr.append(res["alpha_s"])
        if Ne in (50.0, 55.0, 60.0):
            print(f"{mname:22s} | {Ne:4.0f} | {res['ns']:9.6f} | {res['r']:9.6f} | {res['alpha_s']:10.7f} | {res['R_star']:8.2f}")
    curves[mname] = {
        "Ne": Ne_grid,
        "ns": np.array(ns_arr),
        "r": np.array(r_arr),
        "alpha_s": np.array(as_arr),
    }

print("\nWave 10 Agent 2 Reference check at N_e = 55:")
for mname, (ns_ref, r_ref) in REF_N55.items():
    key = "Poly R^3 (-3.075e-6)" if mname == "Poly R^3" else mname
    idx55 = np.argmin(np.abs(Ne_grid - 55.0))
    ns_ex = curves[key]["ns"][idx55]
    r_ex = curves[key]["r"][idx55]
    print(f"  {mname:14s}: Ref=({ns_ref:.6f}, {r_ref:.6f}) | Exact eps_V=1=({ns_ex:.6f}, {r_ex:.6f}) | diff=({ns_ex-ns_ref:+.6f}, {r_ex-r_ref:+.6f})")

# ==============================================================================
# 5. FISHER / CHI^2 / BAYES FACTOR HELPERS
# ==============================================================================
def chi2_2d(ns1, r1, ns0, r0, s_ns, s_r):
    return ((ns1 - ns0) / s_ns)**2 + ((r1 - r0) / s_r)**2

def chi2_3d(ns1, r1, a1, ns0, r0, a0, s_ns, s_r, s_a):
    return ((ns1 - ns0) / s_ns)**2 + ((r1 - r0) / s_r)**2 + ((a1 - a0) / s_a)**2

def bayes_log_evidence_1d(data_ns, data_r, model_key, s_ns, s_r, data_as=None, s_as=None):
    """
    Exact marginal likelihood (evidence) over uniform prior N_e ~ U(50, 60):
      Z = (1/10) * int_{50}^{60} exp(-0.5 * chi2(M(N_e) | data)) dN_e
    Using trapezoidal integration on the 41-point grid (dNe = 0.25).
    """
    ns_m = curves[model_key]["ns"]
    r_m = curves[model_key]["r"]
    as_m = curves[model_key]["alpha_s"]
    c2 = chi2_2d(data_ns, data_r, ns_m, r_m, s_ns, s_r)
    if data_as is not None and s_as is not None:
        c2 = c2 + ((data_as - as_m) / s_as)**2
    # Log-sum-exp stabilization for trapezoidal integral
    c2_min = np.min(c2)
    weights = np.ones_like(Ne_grid)
    weights[0] = 0.5
    weights[-1] = 0.5
    dNe = Ne_grid[1] - Ne_grid[0]
    integral = np.sum(weights * np.exp(-0.5 * (c2 - c2_min))) * dNe / 10.0
    lnZ = -0.5 * c2_min + np.log(integral)
    idx_best = np.argmin(c2)
    return lnZ, c2_min, Ne_grid[idx_best]

def jeffreys_label(lnB):
    a = abs(lnB)
    if a < 1.0:
        return "Inconclusive"
    elif a < 2.5:
        return "Weak"
    elif a < 5.0:
        return "Moderate"
    else:
        return "Strong"

# ==============================================================================
# 6. EXACT SEPARATION: PADE [1/1] (N_e=55) vs COMPETING MODELS
# ==============================================================================
idx55 = np.argmin(np.abs(Ne_grid - 55.0))
ns_p55 = curves["Pade[1/1]"]["ns"][idx55]
r_p55 = curves["Pade[1/1]"]["r"][idx55]
as_p55 = curves["Pade[1/1]"]["alpha_s"][idx55]

print("\n" + "=" * 90)
print("SECTION 2: FIXED N_e = 55 SEPARATION (Delta chi^2, SNR = sqrt(Delta chi^2), ln B_10)")
print("  Fiducial truth = Pade [1/1] at (a1=0.1, cp=0.2686), N_e=55")
print(f"  Exact values: (n_s={ns_p55:.6f}, r={r_p55:.6f}, alpha_s={as_p55:.7f})")
print(f"  Ref values  : (n_s={REF_N55['Pade[1/1]'][0]:.6f}, r={REF_N55['Pade[1/1]'][1]:.6f})")
print("=" * 90)

comparisons = [
    ("Starobinsky", "Starobinsky"),
    ("Poly R^3 (-3.075e-6)", "Poly R^3"),
    ("Log-RG (+6e-3)", None),
    ("Log-RG (-6e-3)", None),
]

for comp_key, ref_key in comparisons:
    ns_c = curves[comp_key]["ns"][idx55]
    r_c = curves[comp_key]["r"][idx55]
    as_c = curves[comp_key]["alpha_s"][idx55]
    print(f"\n--- Pade [1/1] vs {comp_key} (fixed N_e = 55) ---")
    print(f"  Exact: d_ns={ns_p55-ns_c:+.6f}, d_r={r_p55-r_c:+.6f}, d_alpha_s={as_p55-as_c:+.7f}")
    if ref_key is not None:
        dns_ref = REF_N55["Pade[1/1]"][0] - REF_N55[ref_key][0]
        dr_ref = REF_N55["Pade[1/1]"][1] - REF_N55[ref_key][1]
        print(f"  Ref  : d_ns={dns_ref:+.6f}, d_r={dr_ref:+.6f}")
    print(f"  {'Experiment':22s} | {'dchi2(2D)':>9s} | {'SNR(2D)':>8s} | {'dchi2(ref)':>10s} | {'dchi2(+as)':>10s} | {'lnB_10(fix)':>11s}")
    print("  " + "-" * 82)
    for exp in EXPERIMENTS:
        c2 = chi2_2d(ns_p55, r_p55, ns_c, r_c, exp["sigma_ns"], exp["sigma_r"])
        c2_3 = chi2_3d(ns_p55, r_p55, as_p55, ns_c, r_c, as_c, exp["sigma_ns"], exp["sigma_r"], exp["sigma_alphas"])
        c2_ref_str = "   -   "
        if ref_key is not None:
            c2r = chi2_2d(REF_N55["Pade[1/1]"][0], REF_N55["Pade[1/1]"][1],
                          REF_N55[ref_key][0], REF_N55[ref_key][1],
                          exp["sigma_ns"], exp["sigma_r"])
            c2_ref_str = f"{c2r:10.4f}"
        lnB_fix = 0.5 * c2  # fixed-parameter log-likelihood ratio
        print(f"  {exp['name']:22s} | {c2:9.4f} | {np.sqrt(c2):7.3f}s | {c2_ref_str:>10s} | {c2_3:10.4f} | {lnB_fix:+11.4f}")

# Null hypothesis r = 0
print("\n--- Pade [1/1] vs r = 0 Null Hypothesis (detection of primordial tensors) ---")
print(f"  {'Experiment':22s} | {'dchi2(exact)':>12s} | {'SNR(exact)':>10s} | {'dchi2(ref)':>10s} | {'SNR(ref)':>8s} | {'lnB_10(SD)':>10s}")
print("  " + "-" * 82)
for exp in EXPERIMENTS:
    c2_ex = (r_p55 / exp["sigma_r"])**2
    c2_rf = (REF_N55["Pade[1/1]"][1] / exp["sigma_r"])**2
    # Savage-Dickey density ratio with flat prior r in [0, 0.05] (or [0, 0.1])
    # B_10 = P(r=0|M1) / P(r=0|D,M1) = (1/0.05) / N(0; r_hat, sigma_r)
    ln_prior = np.log(1.0 / 0.05)
    ln_post0 = -0.5 * np.log(2.0 * np.pi * exp["sigma_r"]**2) - 0.5 * c2_ex
    lnB_sd = ln_prior - ln_post0
    print(f"  {exp['name']:22s} | {c2_ex:12.4f} | {np.sqrt(c2_ex):9.2f}s | {c2_rf:10.4f} | {np.sqrt(c2_rf):7.2f}s | {lnB_sd:+10.3f}")

# ==============================================================================
# 7. MARGINALIZED OVER REHEATING N_e in [50, 60]
# ==============================================================================
print("\n" + "=" * 90)
print("SECTION 3: REHEATING-MARGINALIZED COMPARISON (N_e in [50, 60], uniform prior)")
print("  Data generated from fiducial Pade [1/1] at N_e = 55; competing model floats N_e in [50, 60]")
print("=" * 90)

for comp_key in ["Starobinsky", "Poly R^3 (-3.075e-6)", "Log-RG (+6e-3)", "Log-RG (-6e-3)"]:
    print(f"\n--- Pade [1/1](N_e=55) vs {comp_key}(N_e in [50,60]) ---")
    print(f"  {'Experiment':22s} | {'dchi2_prof':>10s} | {'SNR_prof':>8s} | {'best N_e':>8s} | {'ln B_10':>9s} | {'Jeffreys':>12s}")
    print("  " + "-" * 82)
    for exp in EXPERIMENTS:
        lnZ1, _, _ = bayes_log_evidence_1d(ns_p55, r_p55, "Pade[1/1]", exp["sigma_ns"], exp["sigma_r"])
        lnZ0, c2_prof, best_ne = bayes_log_evidence_1d(ns_p55, r_p55, comp_key, exp["sigma_ns"], exp["sigma_r"])
        lnB10 = lnZ1 - lnZ0
        print(f"  {exp['name']:22s} | {c2_prof:10.5f} | {np.sqrt(c2_prof):7.3f}s | {best_ne:8.2f} | {lnB10:+9.5f} | {jeffreys_label(lnB10):>12s}")

# Also test the reverse: CMB-S4 + LiteBIRD WITH alpha_s included
print("\n--- Effect of adding alpha_s (sigma(alpha_s)=0.002) at CMB-S4 + LiteBIRD ---")
s4lb = EXPERIMENTS[-1]
for comp_key in ["Starobinsky", "Poly R^3 (-3.075e-6)", "Log-RG (+6e-3)", "Log-RG (-6e-3)"]:
    lnZ1_3, _, _ = bayes_log_evidence_1d(ns_p55, r_p55, "Pade[1/1]", s4lb["sigma_ns"], s4lb["sigma_r"], as_p55, s4lb["sigma_alphas"])
    lnZ0_3, c2_prof_3, best_ne_3 = bayes_log_evidence_1d(ns_p55, r_p55, comp_key, s4lb["sigma_ns"], s4lb["sigma_r"], as_p55, s4lb["sigma_alphas"])
    print(f"  vs {comp_key:22s}: dchi2_prof(+as)={c2_prof_3:.5f} ({np.sqrt(c2_prof_3):.3f}s), best_Ne={best_ne_3:.2f}, lnB_10={lnZ1_3-lnZ0_3:+.5f}")

# Check exact Savage-Dickey / Laplace Bayes factor for nested Starobinsky vs Pade
print("\n--- Reheating Degeneracy Width vs Experimental Precision ---")
for mname in ["Starobinsky", "Pade[1/1]", "Poly R^3 (-3.075e-6)"]:
    c = curves[mname]
    print(f"  {mname:22s}: n_s in [{c['ns'].min():.6f}, {c['ns'].max():.6f}] (span {c['ns'].max()-c['ns'].min():.6f}), "
          f"r in [{c['r'].min():.6f}, {c['r'].max():.6f}] (span {c['r'].max()-c['r'].min():.6f})")
print(f"  Pade-Staro shift at N_e=55: d_ns={ns_p55-curves['Starobinsky']['ns'][idx55]:+.6f}, d_r={r_p55-curves['Starobinsky']['r'][idx55]:+.6f}")
print(f"  Equivalent Starobinsky N_e mimicking Pade(55): ", end="")
_, c2_eq, best_ne_eq = bayes_log_evidence_1d(ns_p55, r_p55, "Starobinsky", s4lb["sigma_ns"], s4lb["sigma_r"])
print(f"N_e = {best_ne_eq:.2f} (residual dchi2 = {c2_eq:.5f}, {np.sqrt(c2_eq):.3f} sigma)")

# ==============================================================================
# 8. PARAMETER-SPACE SCAN: WHERE DOES ICSF-HTN BECOME >3 SIGMA DISTINGUISHABLE?
# ==============================================================================
print("\n" + "=" * 90)
print("SECTION 4: 3-SIGMA DISCOVERY THRESHOLD AT CMB-S4 + LITEBIRD (sigma_ns=0.0018, sigma_r=0.00045)")
print("=" * 90)

# 8a. Log-RG alpha_log scan
print("\n[A] Log-RG alpha_log scan (exact slow-roll, fiducial N_e = 55):")
print(f"  {'alpha_log':>10s} | {'n_s(55)':>9s} | {'r(55)':>9s} | {'SNR(fix55)':>10s} | {'SNR(margNe)':>11s} | {'dchi2(marg)':>11s} | {'best N_e':>8s}")
print("  " + "-" * 80)

alpha_scan = np.array([-0.020, -0.015, -0.012, -0.010, -0.008, -0.006, -0.004, -0.002,
                       0.0, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.020])
staro_ns = curves["Starobinsky"]["ns"]
staro_r = curves["Starobinsky"]["r"]

log_results = []
for a in alpha_scan:
    try:
        res = compute_slow_roll_fR(*make_log_rg(a), N_target=55.0, R_max_star=10000.0)
        c2_fix = chi2_2d(res["ns"], res["r"], staro_ns[idx55], staro_r[idx55], s4lb["sigma_ns"], s4lb["sigma_r"])
        c2_all = chi2_2d(res["ns"], res["r"], staro_ns, staro_r, s4lb["sigma_ns"], s4lb["sigma_r"])
        ib = np.argmin(c2_all)
        c2_m = c2_all[ib]
        log_results.append((a, res["ns"], res["r"], np.sqrt(c2_fix), np.sqrt(c2_m), c2_m, Ne_grid[ib]))
        print(f"  {a:+10.4f} | {res['ns']:9.6f} | {res['r']:9.6f} | {np.sqrt(c2_fix):9.2f}s | {np.sqrt(c2_m):10.2f}s | {c2_m:11.3f} | {Ne_grid[ib]:8.2f}")
    except Exception as e:
        print(f"  {a:+10.4f} | failed: {e}")

# Interpolate exact 3-sigma threshold for Log-RG (both fixed and marginalized)
def find_alpha_3sigma(use_marg=True, side="pos"):
    sub = [x for x in log_results if (x[0] >= 0 if side == "pos" else x[0] <= 0)]
    if side == "neg":
        sub = list(reversed(sub))
    col = 4 if use_marg else 3
    for i in range(len(sub) - 1):
        if sub[i][col] < 3.0 <= sub[i + 1][col]:
            t = (3.0 - sub[i][col]) / (sub[i + 1][col] - sub[i][col])
            return sub[i][0] + t * (sub[i + 1][0] - sub[i][0])
    return None

print("\n  Exact 3-sigma thresholds for Log-RG at CMB-S4 + LiteBIRD:")
print(f"    Fixed N_e=55        : alpha_log >= {find_alpha_3sigma(False, 'pos'):+.5f}  or  alpha_log <= {find_alpha_3sigma(False, 'neg'):+.5f}")
a_pos_m = find_alpha_3sigma(True, 'pos')
a_neg_m = find_alpha_3sigma(True, 'neg')
print(f"    Marginalized [50,60]: alpha_log >= {f'{a_pos_m:+.5f}' if a_pos_m else 'N/A (beyond +0.020)'}  or  alpha_log <= {f'{a_neg_m:+.5f}' if a_neg_m else 'N/A (beyond -0.020)'}")

# If marginalized didn't cross 3 sigma within +/-0.020, scan wider!
if a_pos_m is None or a_neg_m is None:
    print("  Scanning wider alpha_log range to locate marginalized 3-sigma boundary...")
    for sign, label in [(+1, "positive"), (-1, "negative")]:
        found = None
        for a_abs in np.linspace(0.015, 0.08, 27):
            a = sign * a_abs
            try:
                res = compute_slow_roll_fR(*make_log_rg(a), N_target=55.0, R_max_star=10000.0)
                c2_all = chi2_2d(res["ns"], res["r"], staro_ns, staro_r, s4lb["sigma_ns"], s4lb["sigma_r"])
                c2_m = np.min(c2_all)
                if c2_m >= 9.0:
                    found = (a, np.sqrt(c2_m), res["ns"], res["r"])
                    break
            except Exception:
                continue
        if found:
            print(f"    Marginalized 3s ({label}): alpha_log ~ {found[0]:+.4f} (SNR={found[1]:.2f}s, ns={found[2]:.5f}, r={found[3]:.5f})")
        else:
            print(f"    Marginalized 3s ({label}): not reached up to |alpha_log|=0.08")

# 8b. Pade [1/1] (a1, cp) 2D scan!
# Recall gamma_3^FRG = (a1 - cp)/6 = -0.02810 => cp = a1 + 0.1686
print("\n[B] Pade [1/1] along the FRG-matched locus cp = a1 + 0.1686 (gamma_3^FRG = -2.810e-2):")
print(f"  {'a1':>10s} | {'cp':>10s} | {'n_s(55)':>9s} | {'r(55)':>9s} | {'SNR(fix55)':>10s} | {'SNR(margNe)':>11s} | {'dchi2(marg)':>11s}")
print("  " + "-" * 80)
for a1 in [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50]:
    cp = a1 + 0.1686
    gf = is_ghost_free_pade(a1, cp)
    if not gf:
        print(f"  {a1:10.4f} | {cp:10.4f} | NOT GHOST-FREE")
        continue
    try:
        res = compute_slow_roll_fR(*make_pade(a1, cp), N_target=55.0, R_max_end=200.0, R_max_star=1e6)
        c2_fix = chi2_2d(res["ns"], res["r"], staro_ns[idx55], staro_r[idx55], s4lb["sigma_ns"], s4lb["sigma_r"])
        c2_all = chi2_2d(res["ns"], res["r"], staro_ns, staro_r, s4lb["sigma_ns"], s4lb["sigma_r"])
        c2_m = np.min(c2_all)
        print(f"  {a1:10.4f} | {cp:10.4f} | {res['ns']:9.6f} | {res['r']:9.6f} | {np.sqrt(c2_fix):9.2f}s | {np.sqrt(c2_m):10.2f}s | {c2_m:11.3f}")
    except Exception as e:
        print(f"  {a1:10.4f} | {cp:10.4f} | failed: {e}")

# 8c. General Pade [1/1] (a1, cp) grid scan (allowing gamma_3 to vary too)
print("\n[C] General Pade [1/1] (a1, cp) small-a1 regime (where plateau distortion is largest):")
print(f"  {'a1':>10s} | {'cp':>10s} | {'g3=(a1-cp)/6':>12s} | {'n_s(55)':>9s} | {'r(55)':>9s} | {'SNR(fix55)':>10s} | {'SNR(margNe)':>11s}")
print("  " + "-" * 86)
for a1, cp in [
    (0.001, 0.002),
    (0.001, 0.005),
    (0.001, 0.010),
    (0.002, 0.010),
    (0.005, 0.020),
    (0.010, 0.050),
    (0.005, 0.001),
    (0.010, 0.002),
    (0.0002, 0.002),
    (0.0001, 0.001),
    (0.0001, 0.005),
]:
    gf = is_ghost_free_pade(a1, cp)
    if not gf:
        continue
    try:
        res = compute_slow_roll_fR(*make_pade(a1, cp), N_target=55.0, R_max_end=200.0, R_max_star=1e6)
        c2_fix = chi2_2d(res["ns"], res["r"], staro_ns[idx55], staro_r[idx55], s4lb["sigma_ns"], s4lb["sigma_r"])
        c2_all = chi2_2d(res["ns"], res["r"], staro_ns, staro_r, s4lb["sigma_ns"], s4lb["sigma_r"])
        c2_m = np.min(c2_all)
        print(f"  {a1:10.4f} | {cp:10.4f} | {(a1-cp)/6:12.5f} | {res['ns']:9.6f} | {res['r']:9.6f} | {np.sqrt(c2_fix):9.2f}s | {np.sqrt(c2_m):10.2f}s")
    except Exception as e:
        print(f"  {a1:10.4f} | {cp:10.4f} | {(a1-cp)/6:12.5f} | failed: {e}")

# 8d. Summary Verdict Calculation
_, c2_ps_marg, _ = bayes_log_evidence_1d(ns_p55, r_p55, "Starobinsky", s4lb["sigma_ns"], s4lb["sigma_r"])
lnZ_p, _, _ = bayes_log_evidence_1d(ns_p55, r_p55, "Pade[1/1]", s4lb["sigma_ns"], s4lb["sigma_r"])
lnZ_s, _, _ = bayes_log_evidence_1d(ns_p55, r_p55, "Starobinsky", s4lb["sigma_ns"], s4lb["sigma_r"])
_, c2_pr3_marg, _ = bayes_log_evidence_1d(ns_p55, r_p55, "Poly R^3 (-3.075e-6)", s4lb["sigma_ns"], s4lb["sigma_r"])
lnZ_r3, _, _ = bayes_log_evidence_1d(ns_p55, r_p55, "Poly R^3 (-3.075e-6)", s4lb["sigma_ns"], s4lb["sigma_r"])

print("\n" + "=" * 90)
print("SUMMARY VERDICT AT CMB-S4 + LITEBIRD")
print("=" * 90)
print(f"  1. Pade [1/1] vs r=0 null        : SNR = {r_p55/s4lb['sigma_r']:.2f}s (dchi2 = {(r_p55/s4lb['sigma_r'])**2:.2f}) -> DEFINITIVE DETECTION")
print(f"  2. Pade [1/1] vs Poly R^3(2s)    : marg dchi2 = {c2_pr3_marg:.2f} ({np.sqrt(c2_pr3_marg):.2f}s), ln B_10 = {lnZ_p - lnZ_r3:+.3f} -> DISTINGUISHABLE")
print(f"  3. Pade [1/1] vs Pure Starobinsky: fix55 dchi2 = {chi2_2d(ns_p55, r_p55, staro_ns[idx55], staro_r[idx55], s4lb['sigma_ns'], s4lb['sigma_r']):.5f} "
      f"({np.sqrt(chi2_2d(ns_p55, r_p55, staro_ns[idx55], staro_r[idx55], s4lb['sigma_ns'], s4lb['sigma_r'])):.3f}s)")
print(f"                                     marg  dchi2 = {c2_ps_marg:.5f} ({np.sqrt(c2_ps_marg):.3f}s), ln B_10 = {lnZ_p - lnZ_s:+.5f} -> INDISTINGUISHABLE")
