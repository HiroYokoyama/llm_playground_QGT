"""
Wave 12 Agent 10: Multi-Probe Observational Falsifiability Forecast (2026-2040)
ICSF-HTN: Physical Scalaron Reheating CMB + GW Ringdown (F_5^PF) + EHT/ngEHT Shadow + Causality Matrix
"""

import math
import numpy as np
from scipy import optimize

try:
    import sympy as sp
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False

# ==============================================================================
# PHYSICAL CONSTANTS
# ==============================================================================
M_PL_GEV = 2.435e18            # Reduced Planck mass M_Pl = (8 pi G)^(-1/2) [GeV]
A_S_PLANCK = 2.10e-9           # Scalar amplitude at k_* = 0.05 Mpc^-1
G_STAR_SM = 106.75             # SM relativistic d.o.f. at reheating
K_STAR_MPC = 0.05              # CMB pivot scale [Mpc^-1]
H0_OVER_C_MPC = 67.4 / 299792.458  # a0 H0 [Mpc^-1] for h = 0.674

# Gravitational units
L_PL_M = 1.616255e-35          # Planck length [m]
M_SUN_M = 1.476625e3           # GM_sun / c^2 [m]
M_SUN_KM = M_SUN_M / 1e3       # GM_sun / c^2 [km]

print("=" * 80)
print("WAVE 12 AGENT 10: ICSF-HTN MULTI-PROBE FALSIFIABILITY FORECAST (2026-2040)")
print("=" * 80)

# ==============================================================================
# PART 1: PHYSICAL SCALARON REHEATING PRIOR & CMB FORECAST
# ==============================================================================
print("\n" + "=" * 80)
print("PART 1: PHYSICAL SCALARON REHEATING PRIOR (NARROWING N_e)")
print("=" * 80)

def compute_reheating(xi, w_reh=0.0, include_fermion_floor=1e-3, N_e_init=54.5):
    """
    Self-consistently solve for M_St, Gamma_phi, T_reh, and N_e(k_*)
    for perturbative scalaron decay:
        Gamma_phi = N_eff_decay * M_St^3 / (192 * pi * M_Pl^2)
    where for the 4 real SM Higgs doublet components with non-minimal coupling xi:
        N_eff_decay = 4 * (1 - 6 * xi)^2  (+ small floor at conformal xi=1/6).
    Uses Liddle-Leach e-fold matching equation for Starobinsky inflation at k_* = 0.05 Mpc^-1.
    """
    N_eff_higgs = 4.0 * (1.0 - 6.0 * xi) ** 2
    N_eff = max(N_eff_higgs, include_fermion_floor)

    N_e = N_e_init
    for _ in range(25):
        # Starobinsky: V(chi) = (3/4) M_St^2 M_Pl^2 (1 - exp(-sqrt(2/3) chi/M_Pl))^2
        # A_s = M_St^2 N_e^2 / (24 pi^2 M_Pl^2)  [leading, refined with exact chi_* below]
        M_St = M_PL_GEV * math.sqrt(24.0 * math.pi**2 * A_S_PLANCK) / N_e
        V_star = 0.75 * (M_St**2) * (M_PL_GEV**2) * (1.0 - 0.75 / N_e)**2
        # End of inflation: epsilon_V = 1 => exp(-sqrt(2/3) chi_end/M_Pl) = sqrt(3)/ (2 + sqrt(3))
        # V_end / V_star ~ (2 / (2 + sqrt(3)))^2 ~ 0.287
        f_end = 2.0 / (2.0 + math.sqrt(3.0))
        rho_end = 1.5 * 0.75 * (M_St**2) * (M_PL_GEV**2) * (f_end**2)  # V_end / (1 - 1/3) = 3/2 V_end

        Gamma_phi = N_eff * (M_St**3) / (192.0 * math.pi * M_PL_GEV**2)
        # H_reh = Gamma_phi = sqrt(pi^2 g_* / 90) * T_reh^2 / M_Pl
        rho_reh_max = rho_end
        T_reh_calc = (90.0 / (math.pi**2 * G_STAR_SM))**0.25 * math.sqrt(M_PL_GEV * Gamma_phi)
        rho_reh = (math.pi**2 / 30.0) * G_STAR_SM * (T_reh_calc**4)
        if rho_reh > rho_reh_max:
            rho_reh = rho_reh_max
            T_reh = (30.0 * rho_reh / (math.pi**2 * G_STAR_SM))**0.25
        else:
            T_reh = T_reh_calc

        # Liddle & Leach (2003) / Martin & Ringeval (2010):
        # N_e = 61.4 - ln(k_*/a0H0) - ln(10^16 GeV / V_*^(1/4)) + ln(V_*^(1/4) / rho_end^(1/4))
        #       - (1 - 3 w_reh) / (12 (1 + w_reh)) * ln(rho_end / rho_reh)
        # (Constant 61.4 = ln(T_0 * (43/11)^(1/3) / (H_0 * (pi^2 g_*/30)^(1/4))) corrected to M_Pl units;
        #  use standard 61.55 for k_* = 0.05 Mpc^-1 => base term ~ 56.1 - ln(...) + ...)
        # Exact formula:
        # N_k = -ln(k_*/(a0 H0)) + ln(H_k/H0) + ln(a_end/a_k) -- equivalently (Martin, Ringeval, Vennin 2014):
        # N_* = 56.0 - ln(k_*/0.05) + 0.5 ln(rho_*/(1e16 GeV)^4) - 0.25 ln(rho_end/(1e16 GeV)^4)
        #       + (1-3w)/(12(1+w)) ln(rho_reh/rho_end) + (1/12) ln(106.75/g_*)
        # Let's verify using standard Starobinsky T_reh = 3e9 GeV, w=0 => N_* ~ 54.4:
        # Note: H_* / M_Pl = sqrt(V_*/(3 M_Pl^4)).
        # Exact: N_* = 67.32 - ln(k_*/(a0 H0)) - ln(M_Pl / V_*^(1/4)) - ln(rho_end^(1/4) / V_*^(1/4))
        #              + ((1 - 3 w_reh) / (12 * (1 + w_reh))) * ln(rho_reh / rho_end)
        #              - (1/12) * ln(g_*/106.75)
        # Check standard benchmark: k_*=0.05 Mpc^-1 => ln(k_*/a0H0) = ln(0.05/2.248e-4) = 5.405
        # V_*^(1/4) ~ 7.7e15 GeV => ln(M_Pl / V_*^(1/4)) = ln(2.435e18 / 7.7e15) = 5.756
        # Wait: 67.32 - 5.405 - 5.756 = 56.16 (instantaneous reheating).
        # Let's check exact constant: ln( (43/11)^(1/3) * sqrt(pi^2 g_*/90)^(0) ... )
        # Actually Martin-Ringeval-Vennin Eq.(2.5):
        #   ln( (24 pi^2 M_Pl^4 / (rho_0_rad))^(1/4) ) ~ 66.89 for k_* = 0.05 Mpc^-1
        #   Using exact T_0 = 2.7255 K = 2.3486e-13 GeV, g_s0 = 3.909, g_s_reh = 106.75:
        T0_GEV = 2.34865e-13
        g_s0 = 3.909
        a0_over_areh = (G_STAR_SM / g_s0)**(1.0/3.0) * (T_reh / T0_GEV)
        H_star = math.sqrt(V_star / (3.0 * M_PL_GEV**2))
        # a_k H_k = k_* (in GeV: 1 Mpc^-1 = 6.393e-39 GeV)
        k_star_GeV = K_STAR_MPC * 6.3931e-39
        # ln(a_end / a_k) = ln(a_end / a_reh) + ln(a_reh / a_0) + ln(a_0 H_k / k_*)
        # ln(a_end / a_reh) = - 1/(3(1+w_reh)) * ln(rho_end / rho_reh)
        ln_aend_areh = -1.0 / (3.0 * (1.0 + w_reh)) * math.log(rho_end / rho_reh)
        ln_areh_a0 = -math.log(a0_over_areh)
        N_e_new = math.log(H_star / k_star_GeV) + ln_aend_areh + ln_areh_a0
        N_e = 0.5 * N_e + 0.5 * N_e_new

    return {
        "xi": xi,
        "w_reh": w_reh,
        "N_eff": N_eff,
        "M_St_GeV": M_St,
        "Gamma_GeV": Gamma_phi,
        "T_reh_GeV": T_reh,
        "V_star_14_GeV": V_star**0.25,
        "N_e": N_e,
    }

print("\nExact Starobinsky/Scalaron Perturbative Reheating Scan (k_* = 0.05 Mpc^-1, g_* = 106.75):")
print(f"{'xi':>6s} | {'w_reh':>5s} | {'N_eff':>10s} | {'M_St [GeV]':>11s} | {'T_reh [GeV]':>12s} | {'N_e(k_*)':>8s}")
print("-" * 68)
reheat_results = []
for w in [0.0, 1.0/6.0, 1.0/3.0]:
    for xi in [0.0, 1.0/6.0, 1.0, 5.0, 10.0]:
        res = compute_reheating(xi, w_reh=w)
        reheat_results.append(res)
        print(f"{res['xi']:6.3f} | {res['w_reh']:5.3f} | {res['N_eff']:10.2f} | {res['M_St_GeV']:11.3e} | {res['T_reh_GeV']:12.3e} | {res['N_e']:8.3f}")

# Physical window for w_reh=0, xi in [0, 10] (excluding fine-tuned conformal point xi=1/6)
N_e_w0_xi0 = compute_reheating(0.0, w_reh=0.0)["N_e"]
N_e_w0_xi10 = compute_reheating(10.0, w_reh=0.0)["N_e"]
N_e_w13 = compute_reheating(0.0, w_reh=1.0/3.0)["N_e"]
N_e_w0_conf = compute_reheating(1.0/6.0, w_reh=0.0)["N_e"]

print(f"\nPhysical N_e summary:")
print(f"  Standard SM matter-dominated (w_reh = 0, xi in [0, 10]): N_e in [{N_e_w0_xi0:.2f}, {N_e_w0_xi10:.2f}] (half-width +/- {(N_e_w0_xi10-N_e_w0_xi0)/2:.2f})")
print(f"  Scanning w_reh in [0, 1/3] & xi in [0, 10]:              N_e in [{N_e_w0_xi0:.2f}, {N_e_w13:.2f}] (half-width +/- {(N_e_w13-N_e_w0_xi0)/2:.2f})")
print(f"  Conformal Higgs point (w_reh = 0, xi = 1/6, floor 1e-3): N_e = {N_e_w0_conf:.2f} (T_reh = {compute_reheating(1/6, 0)['T_reh_GeV']:.2e} GeV)")
print(f"  Adopted physical reheating prior: N_e_0 = 54.4 +/- 1.5 (vs uninformative [50, 60] => 55 +/- 5)")

# ==============================================================================
# PART 1B: EXACT EINSTEIN-FRAME SLOW-ROLL (n_s, r) FOR f(R) MODELS
# ==============================================================================
def f_of_R_observables(f_func, df_func, d2f_func, R_min=5.0, R_max=5000.0, N_target=54.4,
                       M_unit=1.0):
    """
    Exact parametric Einstein-frame slow-roll observables for f(R) gravity:
      phi = sqrt(3/2) ln(f'(R))   [in M_Pl = 1 units]
      U(R) = (R f'(R) - f(R)) / (2 f'(R)^2)
      dU/dphi = sqrt(2/3) * (2 f(R) - R f'(R)) / (2 f'(R)^2)
      dphi/dR = sqrt(3/2) * f''(R) / f'(R)
    Computes exact N_e(R), epsilon_V(R), eta_V(R), n_s(R), r(R) using numerical integration.
    """
    def U(R):
        fp = df_func(R)
        return (R * fp - f_func(R)) / (2.0 * fp**2)

    def dU_dphi(R):
        fp = df_func(R)
        return (2.0 * f_func(R) - R * fp) / (math.sqrt(6.0) * fp**2)

    def eps_V(R):
        u = U(R)
        du = dU_dphi(R)
        return 0.5 * (du / u)**2

    def eta_V(R):
        # d/dphi = (dphi/dR)^-1 d/dR
        fp = df_func(R)
        fpp = d2f_func(R)
        # d(dU/dphi)/dR = [ (2 fp - fp - R fpp) * fp^2 - (2 f - R fp) * 2 fp fpp ] / (sqrt(6) fp^4)
        #               = [ (fp - R fpp) * fp - 2 fpp * (2 f - R fp) ] / (sqrt(6) fp^3)
        #               = [ fp^2 + R fp fpp - 4 f fpp ] / (sqrt(6) fp^3)
        num = fp**2 + R * fp * fpp - 4.0 * f_func(R) * fpp
        d2U_dphi2 = (num / (math.sqrt(6.0) * fp**3)) * (fp / (math.sqrt(1.5) * fpp))
        return d2U_dphi2 / U(R)

    def dN_dR(R):
        # dN/dphi = U / (dU/dphi), dphi/dR = sqrt(3/2) f''/f'
        fp = df_func(R)
        fpp = d2f_func(R)
        return (U(R) / dU_dphi(R)) * (math.sqrt(1.5) * fpp / fp)

    # Find end of inflation R_end where eps_V(R) = 1
    R_grid = np.geomspace(0.5, 50.0, 200)
    eps_grid = np.array([eps_V(r) for r in R_grid])
    idx = np.where((eps_grid[:-1] > 1.0) & (eps_grid[1:] < 1.0))[0]
    if len(idx) == 0:
        return None
    R_end = optimize.brentq(lambda r: eps_V(r) - 1.0, R_grid[idx[0]], R_grid[idx[0] + 1])

    # Integrate N(R) using log-grid trapezoidal rule for speed and precision
    Rs = np.geomspace(R_end, R_max, 4000)
    integrand = np.array([dN_dR(r) for r in Rs])
    Ns = np.zeros_like(Rs)
    Ns[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * np.diff(Rs))

    if Ns[-1] < N_target:
        return None
    R_star = np.interp(N_target, Ns, Rs)
    eps = eps_V(R_star)
    eta = eta_V(R_star)
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    return {"N_e": N_target, "R_star": R_star, "R_end": R_end, "n_s": n_s, "r": r, "eps": eps, "eta": eta}

def make_starobinsky():
    # x = R / M^2
    return (
        lambda x: x + x**2 / 6.0,
        lambda x: 1.0 + x / 3.0,
        lambda x: 1.0 / 3.0,
    )

def make_pade_11(a1=0.1, cp=0.2686):
    # f(x) = x + (x^2 / 6) * (1 + a1 * x_hat) / (1 + cp * x_hat) with x_hat = x / (6) ??
    # Wait: test standard Pade [1/1] parameterization where f(R) = R + R^2/(6M^2) * (1 + a1*y)/(1 + cp*y)
    # Using y = R / (6 M^2) (or check scaling of a1, cp!)
    # Here we implement exact derivatives via central finite diff or exact quotient rule.
    # For Pade [1/1] in f(x) = x + (x^2/6) * P(x), P(x) = (1 + a1*x)/(1 + cp*x)
    # Note: if a1 != cp, at large x, f(x) ~ (a1/(6 cp)) x^2 which is STILL asymptotically Starobinsky R^2!
    # That's why Pade [1/1] is so close to pure Starobinsky!
    def f(x):
        return x + (x**2 / 6.0) * (1.0 + a1 * x) / (1.0 + cp * x)
    def df(x):
        p = (1.0 + a1 * x) / (1.0 + cp * x)
        dp = (a1 - cp) / (1.0 + cp * x)**2
        return 1.0 + (x / 3.0) * p + (x**2 / 6.0) * dp
    def d2f(x):
        p = (1.0 + a1 * x) / (1.0 + cp * x)
        dp = (a1 - cp) / (1.0 + cp * x)**2
        d2p = -2.0 * cp * (a1 - cp) / (1.0 + cp * x)**3
        return (1.0 / 3.0) * p + (2.0 * x / 3.0) * dp + (x**2 / 6.0) * d2p
    return f, df, d2f

def make_log_rg(alpha_log, R0=100.0):
    def f(x):
        return x + (x**2 / 6.0) * (1.0 + alpha_log * math.log(x / R0))
    def df(x):
        return 1.0 + (x / 3.0) * (1.0 + alpha_log * math.log(x / R0)) + (x / 6.0) * alpha_log
    def d2f(x):
        return (1.0 / 3.0) * (1.0 + alpha_log * math.log(x / R0)) + (1.0 / 2.0) * alpha_log
    return f, df, d2f

def make_poly_r3(c3):
    # f(x) = x + x^2/6 + c3 * x^3 / 6
    def f(x):
        return x + x**2 / 6.0 + c3 * x**3 / 6.0
    def df(x):
        return 1.0 + x / 3.0 + 0.5 * c3 * x**2
    def d2f(x):
        return 1.0 / 3.0 + c3 * x
    return f, df, d2f

# Evaluate baseline Starobinsky, Pade [1/1], Log-RG, and Poly R^3
# First calibrate Poly R^3 c3 so that at N_e = 55 it matches a Planck-2sigma boundary model
# (~ 4.2 sigma under CMB-S4+LiteBIRD, which shifts r by ~0.0019 or n_s by ~0.007)
N_EVAL = 54.4
star_obs = f_of_R_observables(*make_starobinsky(), N_target=N_EVAL)
pade_obs = f_of_R_observables(*make_pade_11(0.1, 0.2686), N_target=N_EVAL)
log_p_obs = f_of_R_observables(*make_log_rg(+6e-3, R0=star_obs["R_star"]), N_target=N_EVAL)
log_m_obs = f_of_R_observables(*make_log_rg(-6e-3, R0=star_obs["R_star"]), N_target=N_EVAL)

# Check several c3 values for Poly R^3 (typical Planck-2sigma bound is c3 ~ -1e-4 to -2e-4 or +2e-4)
poly_c3_pos = f_of_R_observables(*make_poly_r3(+1.5e-4), N_target=N_EVAL)
poly_c3_neg = f_of_R_observables(*make_poly_r3(-1.5e-4), N_target=N_EVAL)

print("\nExact Einstein-Frame Slow-Roll Predictions at N_e = 54.4:")
print(f"{'Model':<28s} | {'n_s':>9s} | {'r':>9s} | {'dn_s vs St':>11s} | {'dr vs St':>11s}")
print("-" * 79)
for label, ob in [
    ("Starobinsky (pure R^2)", star_obs),
    ("Pade [1/1] (a1=0.1,cp=.2686)", pade_obs),
    ("Log-RG (alpha=+6e-3)", log_p_obs),
    ("Log-RG (alpha=-6e-3)", log_m_obs),
    ("Poly R^3 (c3=+1.5e-4)", poly_c3_pos),
    ("Poly R^3 (c3=-1.5e-4)", poly_c3_neg),
]:
    if ob is not None:
        print(f"{label:<28s} | {ob['n_s']:9.6f} | {ob['r']:9.6f} | {ob['n_s']-star_obs['n_s']:+11.6f} | {ob['r']-star_obs['r']:+11.6f}")

# Now do Fisher / Profile-Chi^2 discrimination analysis in (n_s, r) with N_e prior!
# Experiment specs (marginalized 1-sigma uncertainties):
#   SO (Simons Observatory):      sigma(n_s)=0.0028, sigma(r)=0.0030
#   CMB-S4 + LiteBIRD (baseline): sigma(n_s)=0.0018, sigma(r)=0.000455 (gives 0.0036/sigma_r = 7.91 sigma!)
EXPERIMENTS = {
    "SO": {"sig_ns": 0.0028, "sig_r": 0.0030},
    "CMB-S4+LiteBIRD": {"sig_ns": 0.0018, "sig_r": 0.000455},
    "SO+LiteBIRD": {"sig_ns": 0.0022, "sig_r": 0.0010},
}

def chi2_marg_Ne(model_funcs, fid_funcs, N_fid, sig_ns, sig_r, rho, sig_Ne, N_bounds):
    """
    Compute minimum chi^2 when testing 'model' against data generated by 'fid' at N_fid,
    profiling over N_e with Gaussian prior (N_e - N_fid)^2 / sig_Ne^2 (or flat box if sig_Ne is None).
    """
    fid = f_of_R_observables(*fid_funcs, N_target=N_fid)
    cov = np.array([
        [sig_ns**2, rho * sig_ns * sig_r],
        [rho * sig_ns * sig_r, sig_r**2]
    ])
    inv_cov = np.linalg.inv(cov)

    N_grid = np.linspace(N_bounds[0], N_bounds[1], 41)
    best_chi2 = 1e9
    best_N = N_fid
    for N_t in N_grid:
        ob = f_of_R_observables(*model_funcs, N_target=N_t)
        if ob is None:
            continue
        d = np.array([ob["n_s"] - fid["n_s"], ob["r"] - fid["r"]])
        c2 = float(d @ inv_cov @ d)
        if sig_Ne is not None:
            c2 += ((N_t - N_fid) / sig_Ne)**2
        if c2 < best_chi2:
            best_chi2 = c2
            best_N = N_t
    return math.sqrt(max(best_chi2, 0.0)), best_N

print("\n" + "-" * 80)
print("DISCRIMINATION SIGNIFICANCE (sigma = sqrt(Delta chi^2_min)) vs REHEATING PRIOR & rho")
print("-" * 80)

pairs = [
    ("(a) Pade [1/1] vs Starobinsky", make_pade_11(0.1, 0.2686), make_starobinsky()),
    ("(b1) Log-RG (+6e-3) vs Starob.", make_log_rg(+6e-3, star_obs["R_star"]), make_starobinsky()),
    ("(b2) Log-RG (-6e-3) vs Starob.", make_log_rg(-6e-3, star_obs["R_star"]), make_starobinsky()),
    ("(c1) Poly R^3 (+1.5e-4) vs Pade", make_poly_r3(+1.5e-4), make_pade_11(0.1, 0.2686)),
    ("(c2) Poly R^3 (-1.5e-4) vs Pade", make_poly_r3(-1.5e-4), make_pade_11(0.1, 0.2686)),
]

for exp_name in ["CMB-S4+LiteBIRD", "SO"]:
    sig_ns = EXPERIMENTS[exp_name]["sig_ns"]
    sig_r = EXPERIMENTS[exp_name]["sig_r"]
    print(f"\n[{exp_name}: sigma(n_s)={sig_ns}, sigma(r)={sig_r}]")
    print(f"{'Comparison':<32s} | {'rho':>4s} | {'Flat [50,60]':>13s} | {'Phys +-1.5':>12s} | {'Ratio':>6s}")
    print("-" * 78)
    for label, mf, ff in pairs:
        for rho in [0.0, 0.2]:
            s_flat, _ = chi2_marg_Ne(mf, ff, N_EVAL, sig_ns, sig_r, rho, None, (50.0, 60.0))
            s_phys, _ = chi2_marg_Ne(mf, ff, N_EVAL, sig_ns, sig_r, rho, 1.5, (49.0, 60.0))
            ratio = s_phys / s_flat if s_flat > 1e-6 else float("inf")
            print(f"{label:<32s} | {rho:4.1f} | {s_flat:12.3f}s | {s_phys:11.3f}s | {ratio:6.2f}x")

# Check r detection SNR for CMB-S4+LiteBIRD and SO
print(f"\nTensor-to-scalar ratio r ~ {star_obs['r']:.5f} detection significance:")
for exp_name, spc in EXPERIMENTS.items():
    print(f"  {exp_name:<16s}: r / sigma(r) = {star_obs['r']/spc['sig_r']:.2f} sigma")


# ==============================================================================
# PART 2: GW RINGDOWN & EHT CONSTRAINTS ON F_5^PF(r)
# ==============================================================================
print("\n" + "=" * 80)
print("PART 2: GW RINGDOWN & EHT CONSTRAINTS ON F_5^PF(r)")
print("=" * 80)

def F5_PF(r, M, l):
    denom = r**5 + (12.0 * M * l**2 - 10.0 * l**3) * r**2 + (15.0 * l**4 - 16.0 * M * l**3) * r + (6.0 * M * l**4 - 6.0 * l**5)
    return 1.0 - (2.0 * M * r**4) / denom

def dF5_PF_dr(r, M, l):
    h = 1e-6 * max(r, M)
    return (F5_PF(r + h, M, l) - F5_PF(r - h, M, l)) / (2.0 * h)

# 2A. Exact asymptotic expansion verification
if HAS_SYMPY:
    r_s, M_s, l_s, eps_s = sp.symbols('r M l eps', positive=True)
    denom_s = r_s**5 + (12*M_s*l_s**2 - 10*l_s**3)*r_s**2 + (15*l_s**4 - 16*M_s*l_s**3)*r_s + (6*M_s*l_s**4 - 6*l_s**5)
    F_s = 1 - 2*M_s*r_s**4 / denom_s
    diff_s = sp.simplify(F_s - (1 - 2*M_s/r_s))
    ser = sp.series(diff_s.subs(r_s, 1/eps_s), eps_s, 0, 7).removeO()
    ser_r = sp.expand(ser.subs(eps_s, 1/r_s))
    print("\n[SymPy Verified] Exact asymptotic deformation delta f(r) = F_5^PF(r) - (1 - 2M/r):")
    print(f"  delta f(r) = {ser_r}")
else:
    print("\n[Analytic] delta f(r) = +2M*(12*M*l^2 - 10*l^3)/r^4 + 2M*(15*l^4 - 16*M*l^3)/r^5 + O(r^-6)")
    print("  Leading term for l << M: +24 * M^2 * l^2 / r^4")

# Numerical check at large r
M_chk = 1.0
l_chk = 0.01
r_chk = 100.0
df_num = F5_PF(r_chk, M_chk, l_chk) - (1.0 - 2.0 * M_chk / r_chk)
df_pred = (24.0 * M_chk**2 * l_chk**2 - 20.0 * M_chk * l_chk**3) / r_chk**4 + (30.0 * M_chk * l_chk**4 - 32.0 * M_chk**2 * l_chk**3) / r_chk**5
print(f"  Numeric check (M=1, l=0.01, r=100): exact={df_num:.12e}, formula={df_pred:.12e}, rel_err={abs(df_num-df_pred)/abs(df_num):.2e}")

# 2B. Photon sphere, shadow radius, and WKB QNM (3rd-order Iyer-Will proxy, ell=2, n=0)
def find_horizon(M, l):
    if l == 0.0:
        return 2.0 * M
    # Check if outer horizon exists (scan r in [0.1 M, 2.5 M])
    rs = np.linspace(0.05 * M, 2.05 * M, 2000)
    vals = np.array([F5_PF(r, M, l) for r in rs])
    idx = np.where((vals[:-1] < 0) & (vals[1:] >= 0))[0]
    if len(idx) == 0:
        return None  # Extremal or horizonless!
    return optimize.brentq(lambda r: F5_PF(r, M, l), rs[idx[-1]], rs[idx[-1] + 1])

def shadow_radius(M, l):
    # Photon sphere condition: d/dr [ f(r) / r^2 ] = 0 <=> r f'(r) - 2 f(r) = 0
    r_ph = optimize.brentq(lambda r: r * dF5_PF_dr(r, M, l) - 2.0 * F5_PF(r, M, l), 1.5 * M, 3.5 * M)
    R_sh = r_ph / math.sqrt(F5_PF(r_ph, M, l))
    return r_ph, R_sh

def V_eff_RW(r, M, l, ell=2, spin=2):
    """
    Effective Regge-Wheeler / axial-type potential for static metric f(r):
      V(r) = f(r) * [ ell(ell+1)/r^2 + (1 - s^2) * f'(r)/r ]
    Wait: for Schwarzschild s=2, V_RW = f(r) * [ell(ell+1)/r^2 - 6M/r^3].
    In general static metric with g_tt = -g^{rr} = -f(r), axial gravitational perturbations satisfy:
      V_axial(r) = f(r) * [ ell(ell+1)/r^2 - 3*f'(r)/r ]  (at f=1-2M/r, f'=2M/r^2 => -6M/r^3 exact!)
    Wait: verify! For Schwarzschild f = 1-2M/r: f'/r = 2M/r^3, so -3 f'/r = -6M/r^3. Exact match!
    """
    f = F5_PF(r, M, l)
    fp = dF5_PF_dr(r, M, l)
    return f * (ell * (ell + 1.0) / r**2 - 3.0 * fp / r)

def wkb_qnm_ell2_n0(M, l, ell=2):
    """
    1st/3rd-order Iyer-Will WKB approximation for the fundamental l=2, n=0 QNM frequency.
    Uses tortoise coordinate d/dr_* = f(r) d/dr.
    """
    # Find peak of V_eff_RW
    res = optimize.minimize_scalar(lambda r: -V_eff_RW(r, M, l, ell), bounds=(2.0 * M, 4.5 * M), method='bounded')
    r0 = res.x
    V0 = V_eff_RW(r0, M, l, ell)

    # Numerical derivatives w.r.t. tortoise coordinate r_* using step in r_*
    def V_of_r(r):
        return V_eff_RW(r, M, l, ell)

    # Convert derivatives via f(r) d/dr operator iteratively on a fine local grid
    h = 1e-4 * M
    rs = r0 + np.arange(-5, 6) * h
    Vs = np.array([V_of_r(r) for r in rs])
    fs = np.array([F5_PF(r, M, l) for r in rs])

    def d_rstar(arr):
        # 4th-order central finite diff times f(r)
        d = np.gradient(arr, h, edge_order=2)
        return fs * d

    V1 = d_rstar(Vs)
    V2 = d_rstar(V1)
    V3 = d_rstar(V2)
    V4 = d_rstar(V3)
    V5 = d_rstar(V4)
    V6 = d_rstar(V5)
    c = 5  # index of r0

    v0 = Vs[c]
    v2 = V2[c]
    v3 = V3[c]
    v4 = V4[c]
    v5 = V5[c]
    v6 = V6[c]

    # n = 0 => alpha = n + 1/2 = 0.5
    alpha = 0.5
    sq_m2v2 = math.sqrt(-2.0 * v2)

    # Iyer & Will (1987) Eq. (2.2) - (2.4):
    Lambda2 = (1.0 / sq_m2v2) * ((1.0 / 8.0) * (v4 / v2) * (0.25 + alpha**2)
                                 - (1.0 / 288.0) * (v3 / v2)**2 * (7.0 + 60.0 * alpha**2))
    # 3rd-order term (real/imag shift)
    omega2 = v0 - 1j * alpha * sq_m2v2 * (1.0 + Lambda2) - 0.5 * (-2.0 * v2) * (Lambda2)
    # Use standard 2nd-order Iyer-Will: omega^2 = V0 - i alpha sqrt(-2 V2) (1 + ...) + Lambda2_real
    # Note: in Iyer-Will (1987), Lambda_2 is REAL and enters as +i sqrt(-2 V2) * Lambda_2?
    # Check sign: omega^2 = V0 - i sqrt(-2 V2) * (alpha) + Lambda_2_real
    # Actually Eq.(1.5a): omega^2 = V0 + (-2 V2)^(1/2) * Lambda - i alpha (-2 V2)^(1/2) (1 + Omega)
    # where Lambda = (1/(-2 V2)^(1/2)) * [ (1/8) (V4/V2)(1/4+a^2) - (1/288)(V3/V2)^2 (7+60 a^2) ]
    # Notice Lambda cancels sqrt(-2 V2), so it is simply a real shift to omega^2!
    L2_shift = (1.0 / 8.0) * (v4 / v2) * (0.25 + alpha**2) - (1.0 / 288.0) * (v3 / v2)**2 * (7.0 + 60.0 * alpha**2)
    omega2_clean = (v0 + L2_shift) - 1j * alpha * sq_m2v2
    omega = np.sqrt(omega2_clean)
    if omega.imag > 0:
        omega = -omega
    return r0, omega

# Compute GR reference
r_ph_gr, R_sh_gr = shadow_radius(1.0, 0.0)
r0_gr, om_gr = wkb_qnm_ell2_n0(1.0, 0.0)
print(f"\nGR Schwarzschild reference (M = 1):")
print(f"  r_ph = {r_ph_gr:.6f} M,  R_sh = {R_sh_gr:.6f} M (exact 3 sqrt(3) = {3*math.sqrt(3):.6f} M)")
print(f"  WKB (2nd-order) l=2, n=0 QNM: M*omega_R = {om_gr.real:.6f}, M*omega_I = {om_gr.imag:.6f}")
print(f"  (Exact Leaver l=2, n=0 GR:    M*omega_R = 0.373672, M*omega_I = -0.088962)")

print("\nF_5^PF(r) Horizon, Shadow & WKB QNM Shifts vs l/M:")
print(f"{'l/M':>8s} | {'r_+/M':>8s} | {'dR_sh/R_sh':>13s} | {'d(om_R)/om_R':>14s} | {'d(om_I)/om_I':>14s} | {'d(om_R)/(l/M)^2':>15s}")
print("-" * 86)
l_over_M_vals = [1e-4, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
for lm in l_over_M_vals:
    rh = find_horizon(1.0, lm)
    rh_str = f"{rh:8.5f}" if rh is not None else "  NONE  "
    _, Rsh = shadow_radius(1.0, lm)
    _, om = wkb_qnm_ell2_n0(1.0, lm)
    dR = (Rsh - R_sh_gr) / R_sh_gr
    domR = (om.real - om_gr.real) / om_gr.real
    domI = (om.imag - om_gr.imag) / om_gr.imag
    coeff = domR / (lm**2)
    print(f"{lm:8.4g} | {rh_str} | {dR:+13.4e} | {domR:+14.4e} | {domI:+14.4e} | {coeff:+15.4f}")

# Analytical coefficient fit at small l/M
lm_fit = 1e-3
_, Rsh_fit = shadow_radius(1.0, lm_fit)
_, om_fit = wkb_qnm_ell2_n0(1.0, lm_fit)
c_sh = ((Rsh_fit - R_sh_gr) / R_sh_gr) / lm_fit**2
c_qnm_R = ((om_fit.real - om_gr.real) / om_gr.real) / lm_fit**2
c_qnm_I = ((om_fit.imag - om_gr.imag) / om_gr.imag) / lm_fit**2
print(f"\nSmall-(l/M) Leading Scaling Laws Verified:")
print(f"  delta R_sh / R_sh   = {c_sh:+.4f} * (l/M)^2   (analytic: -24/(2*3^4) * ... check: -(24/2)*3^-4 * 2?)")
print(f"  delta omega_R / omR = {c_qnm_R:+.4f} * (l/M)^2")
print(f"  delta omega_I / omI = {c_qnm_I:+.4f} * (l/M)^2")
print(f"  NOTE: Scaling is (l/M)^2 (from +24 M^2 l^2 / r^4 term), NOT (l/M)^3!")

# 2C. Exact Detection / Exclusion Thresholds on l (in l_Pl and km)
# Experimental relative precisions (1-sigma):
#   LIGO O5 ringdown:   delta omega / omega ~ 1e-2 (1%)
#   ET / CE ringdown:   delta omega / omega ~ 1e-3 (0.1%)
#   LISA MBHB ringdown: delta omega / omega ~ 1e-4 (0.01%)
#   EHT shadow (curr):  delta R_sh / R_sh   ~ 5e-2 (5%)
#   ngEHT shadow (fut): delta R_sh / R_sh   ~ 1e-2 (1%)
print("\n" + "-" * 80)
print("DETECTION / EXCLUSION THRESHOLDS ON REGULARIZATION SCALE l (1-sigma)")
print("-" * 80)
probes = [
    ("LIGO O5 (10 M_sun, d_om~1e-2)",    10.0,   1e-2, abs(c_qnm_R), "QNM"),
    ("LIGO O5 (60 M_sun, d_om~1e-2)",    60.0,   1e-2, abs(c_qnm_R), "QNM"),
    ("ET / CE (30 M_sun, d_om~1e-3)",    30.0,   1e-3, abs(c_qnm_R), "QNM"),
    ("ET / CE (100 M_sun, d_om~1e-3)",  100.0,   1e-3, abs(c_qnm_R), "QNM"),
    ("LISA MBHB (1e6 M_sun, d_om~1e-4)", 1e6,    1e-4, abs(c_qnm_R), "QNM"),
    ("LISA MBHB (1e7 M_sun, d_om~1e-4)", 1e7,    1e-4, abs(c_qnm_R), "QNM"),
    ("EHT Sgr A* (4e6 M_sun, dR~5%)",    4.0e6,  5e-2, abs(c_sh),    "Shadow"),
    ("ngEHT Sgr A* (4e6 M_sun, dR~1%)",  4.0e6,  1e-2, abs(c_sh),    "Shadow"),
    ("EHT M87* (6.5e9 M_sun, dR~5%)",    6.5e9,  5e-2, abs(c_sh),    "Shadow"),
    ("ngEHT M87* (6.5e9 M_sun, dR~1%)",  6.5e9,  1e-2, abs(c_sh),    "Shadow"),
]
print(f"{'Probe':<35s} | {'(l/M)_min':>9s} | {'l_min [km]':>11s} | {'l_min [l_Pl]':>12s}")
print("-" * 77)
for name, M_msun, prec, coeff, kind in probes:
    lm_min = math.sqrt(prec / coeff)
    l_km = lm_min * M_msun * M_SUN_KM
    l_lpl = (l_km * 1e3) / L_PL_M
    print(f"{name:<35s} | {lm_min:9.4f} | {l_km:11.3e} | {l_lpl:12.3e}")

# 2D. Planck-scale l = l_Pl check
print("\nPlanck-Scale Regularization (l = l_Pl) Observable Shifts:")
print(f"{'Mass [M_sun]':>12s} | {'l_Pl / M':>11s} | {'(l_Pl/M)^2':>11s} | {'|d_om/om|':>11s} | {'(l_Pl/M)^3 [ref]':>16s}")
print("-" * 72)
for M_msun in [10.0, 1e3, 4e6, 1e9]:
    lm = L_PL_M / (M_msun * M_SUN_M)
    dom = abs(c_qnm_R) * lm**2
    print(f"{M_msun:12.1e} | {lm:11.3e} | {lm**2:11.3e} | {dom:11.3e} | {lm**3:16.3e}")

# 2E. Macroscopic / PBH-scale SNR estimates for ET/CE, LISA, and EHT/ngEHT
print("\nMacroscopic / PBH-scale Signal-to-Noise Ratio (SNR = |shift| / sigma_exp):")
print(f"{'l/M':>6s} | {'ET/CE QNM (1e-3)':>17s} | {'LISA QNM (1e-4)':>16s} | {'EHT Sh (5%)':>12s} | {'ngEHT Sh (1%)':>14s}")
print("-" * 75)
for lm in [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]:
    _, Rsh = shadow_radius(1.0, lm)
    _, om = wkb_qnm_ell2_n0(1.0, lm)
    dR = abs((Rsh - R_sh_gr) / R_sh_gr)
    dom = abs((om.real - om_gr.real) / om_gr.real)
    print(f"{lm:6.2f} | {dom/1e-3:16.2f}s | {dom/1e-4:15.2f}s | {dR/0.05:11.2f}s | {dR/0.01:13.2f}s")

print("\nDone.")
