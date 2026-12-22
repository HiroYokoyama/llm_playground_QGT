import json
import csv
import math
import os
import numpy as np

WORKDIR = "/working_dir/c_e2ebb2c59ec1bd65"
os.makedirs(WORKDIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Exact 1-loop Threshold Functions for 4 Different Regulators
#    Phi_n^p(w) = (1/Gamma(n)) * int_0^inf dy y^(n-1) [r(y) - y r'(y)] / (y + r(y) + w)^p
#    Phi_tilde_n^p(w) = (1/Gamma(n)) * int_0^inf dy y^(n-1) r(y) / (y + r(y) + w)^p
# ---------------------------------------------------------------------------

def simpson_int(func, a, b, n=20000):
    if n % 2 == 1:
        n += 1
    x = np.linspace(a, b, n + 1)
    y = func(x)
    h = (b - a) / n
    return (h / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2]))

# Litim optimized regulator: r(y) = (1 - y) theta(1 - y)
def litim_Phi(n, p, w=0.0):
    return 1.0 / (math.gamma(n + 1) * ((1.0 + w) ** p))

def litim_Phi_tilde(n, p, w=0.0):
    return 1.0 / (math.gamma(n + 2) * ((1.0 + w) ** p))

# Generic smooth shape function r(y)
def make_exp_r(y):
    # r(y) = y / (exp(y) - 1), r'(y) = [exp(y)*(1 - y) - 1] / (exp(y) - 1)^2
    y_safe = np.maximum(y, 1e-12)
    ex = np.exp(np.minimum(y_safe, 500.0))
    denom = ex - 1.0
    r = np.where(y < 1e-8, 1.0 - y / 2.0 + y**2 / 12.0, y_safe / denom)
    # r(y) - y r'(y) = y^2 exp(y) / (exp(y) - 1)^2
    num = np.where(y < 1e-8, 1.0 - y**2 / 12.0, (y_safe**2) * ex / (denom**2))
    num = np.where(y > 500.0, 0.0, num)
    r = np.where(y > 500.0, 0.0, r)
    return r, num

def make_gaussian_r(y):
    # Gaussian/BD4-like smooth exponential regulator: r(y) = exp(-y)
    # r(y) - y r'(y) = (1 + y) exp(-y)
    r = np.exp(-np.minimum(y, 500.0))
    num = (1.0 + y) * r
    return r, num

def make_bd4_r(y):
    # BD4-like 4D Poisson-volume suppressed regulator: r(y) = exp(-y^2)
    # r'(y) = -2 y exp(-y^2) => r(y) - y r'(y) = (1 + 2 y^2) exp(-y^2)
    r = np.exp(-np.minimum(y**2, 500.0))
    num = (1.0 + 2.0 * y**2) * r
    return r, num

def eval_Phi(shape_fn, n, p, w=0.0, ymax=60.0):
    def integrand(y):
        r, num = shape_fn(y)
        return (y ** (n - 1)) * num / ((y + r + w) ** p)
    return simpson_int(integrand, 0.0, ymax, n=40000) / math.gamma(n)

def eval_Phi_tilde(shape_fn, n, p, w=0.0, ymax=60.0):
    def integrand(y):
        r, _ = shape_fn(y)
        return (y ** (n - 1)) * r / ((y + r + w) ** p)
    return simpson_int(integrand, 0.0, ymax, n=40000) / math.gamma(n)

regulators = {
    "Litim": {
        "Phi_1_1": litim_Phi(1, 1),
        "Phi_2_1": litim_Phi(2, 1),
        "Phi_2_2": litim_Phi(2, 2),
        "Phit_1_1": litim_Phi_tilde(1, 1),
        "Phit_2_1": litim_Phi_tilde(2, 1),
        "Phit_2_2": litim_Phi_tilde(2, 2),
    },
    "Exponential_Reuter": {
        "Phi_1_1": eval_Phi(make_exp_r, 1, 1),
        "Phi_2_1": eval_Phi(make_exp_r, 2, 1),
        "Phi_2_2": eval_Phi(make_exp_r, 2, 2),
        "Phit_1_1": eval_Phi_tilde(make_exp_r, 1, 1),
        "Phit_2_1": eval_Phi_tilde(make_exp_r, 2, 1),
        "Phit_2_2": eval_Phi_tilde(make_exp_r, 2, 2),
    },
    "Gaussian_exp_y": {
        "Phi_1_1": eval_Phi(make_gaussian_r, 1, 1),
        "Phi_2_1": eval_Phi(make_gaussian_r, 2, 1),
        "Phi_2_2": eval_Phi(make_gaussian_r, 2, 2),
        "Phit_1_1": eval_Phi_tilde(make_gaussian_r, 1, 1),
        "Phit_2_1": eval_Phi_tilde(make_gaussian_r, 2, 1),
        "Phit_2_2": eval_Phi_tilde(make_gaussian_r, 2, 2),
    },
    "BD4_Poisson_exp_y2": {
        "Phi_1_1": eval_Phi(make_bd4_r, 1, 1, ymax=30.0),
        "Phi_2_1": eval_Phi(make_bd4_r, 2, 1, ymax=30.0),
        "Phi_2_2": eval_Phi(make_bd4_r, 2, 2, ymax=30.0),
        "Phit_1_1": eval_Phi_tilde(make_bd4_r, 1, 1, ymax=30.0),
        "Phit_2_1": eval_Phi_tilde(make_bd4_r, 2, 1, ymax=30.0),
        "Phit_2_2": eval_Phi_tilde(make_bd4_r, 2, 2, ymax=30.0),
    },
}

# ---------------------------------------------------------------------------
# 2. Pure-Gravity Einstein-Hilbert FRG Beta Functions (d=4, harmonic gauge)
#    Reuter (1998) / Lauscher-Reuter (2002) / Codello-Percacci-Rahmede (2009)
#    B1(lambda) = (1/3pi) [ 5 Phi_1^1(-2lambda) - 18 Phi_2^2(-2lambda) - 4 Phi_1^1(0) - 6 Phi_2^2(0) ]
#    B2(lambda) = -(1/6pi) [ 5 Phit_1^1(-2lambda) - 18 Phit_2^2(-2lambda) ]
#    eta_N = g B1 / (1 - g B2)
#    beta_g = (2 + eta_N) g
#    beta_lambda = -(2 - eta_N) lambda + (g/(2pi)) [ 5 Phi_2^1(-2lambda) - 4 Phi_2^1(0) - (5/2) eta_N Phit_2^1(-2lambda) ]
# ---------------------------------------------------------------------------

def solve_eh_ngfp_litim():
    # Newton-Raphson in (g, lambda)
    def system(g, lam):
        w = -2.0 * lam
        B1 = (1.0 / (3.0 * math.pi)) * (
            5.0 * litim_Phi(1, 1, w)
            - 18.0 * litim_Phi(2, 2, w)
            - 4.0 * litim_Phi(1, 1, 0.0)
            - 6.0 * litim_Phi(2, 2, 0.0)
        )
        B2 = -(1.0 / (6.0 * math.pi)) * (
            5.0 * litim_Phi_tilde(1, 1, w)
            - 18.0 * litim_Phi_tilde(2, 2, w)
        )
        eta_N = g * B1 / (1.0 - g * B2)
        bg = (2.0 + eta_N) * g
        bl = -(2.0 - eta_N) * lam + (g / (2.0 * math.pi)) * (
            5.0 * litim_Phi(2, 1, w)
            - 4.0 * litim_Phi(2, 1, 0.0)
            - 2.5 * eta_N * litim_Phi_tilde(2, 1, w)
        )
        return bg, bl, eta_N, B1, B2

    # Note: with exact CPR/Reuter signs, solve beta_g = 0 (eta_N = -2) and beta_lambda = 0
    g, lam = 0.70, 0.19
    for _ in range(100):
        bg, bl, eta_N, B1, B2 = system(g, lam)
        eps = 1e-7
        bg_g, bl_g, *_ = system(g + eps, lam)
        bg_l, bl_l, *_ = system(g, lam + eps)
        J = np.array([
            [(bg_g - bg) / eps, (bg_l - bg) / eps],
            [(bl_g - bl) / eps, (bl_l - bl) / eps],
        ])
        delta = np.linalg.solve(J, np.array([-bg, -bl]))
        g += float(delta[0])
        lam += float(delta[1])
        if np.linalg.norm(delta) < 1e-12:
            break
    bg, bl, eta_N, B1, B2 = system(g, lam)
    # Stability matrix M_ij = d(beta_i)/d(g_j) -> critical exponents theta = -eigvals(M)
    eps = 1e-7
    bg_g, bl_g, *_ = system(g + eps, lam)
    bg_l, bl_l, *_ = system(g, lam + eps)
    M = np.array([
        [(bg_g - bg) / eps, (bg_l - bg) / eps],
        [(bl_g - bl) / eps, (bl_l - bl) / eps],
    ])
    eigs = np.linalg.eigvals(M)
    theta = -eigs
    return {
        "g_star": g,
        "lambda_star": lam,
        "product_g_lambda": g * lam,
        "eta_N_star": eta_N,
        "B1_star": B1,
        "B2_star": B2,
        "theta_1_real": float(theta[0].real),
        "theta_1_imag": float(abs(theta[0].imag)),
        "residual": float(math.hypot(bg, bl)),
    }

eh_ngfp = solve_eh_ngfp_litim()

# One-loop coefficients at lambda = 0 for every regulator
b1_by_reg = {}
for name, tf in regulators.items():
    b1_0 = (1.0 / (3.0 * math.pi)) * (
        5.0 * tf["Phi_1_1"]
        - 18.0 * tf["Phi_2_2"]
        - 4.0 * tf["Phi_1_1"]
        - 6.0 * tf["Phi_2_2"]
    )
    b1_0_grav_only = (1.0 / (3.0 * math.pi)) * (tf["Phi_1_1"] - 24.0 * tf["Phi_2_2"])
    # 1-loop NGFP at lambda=0: g_* = -2 / B1(0)
    g_star_1loop = -2.0 / b1_0
    # 1-loop cosmological constant coefficient: (1/(2pi)) * (5 - 4) Phi_2^1(0) = Phi_2^1(0)/(2pi)
    c_lam_0 = tf["Phi_2_1"] / (2.0 * math.pi)
    b1_by_reg[name] = {
        "B1_0": b1_0,
        "g_star_1loop_lam0": g_star_1loop,
        "c_lambda_0": c_lam_0,
        "b1_check_diff": abs(b1_0 - b1_0_grav_only),
    }

# ---------------------------------------------------------------------------
# 3. Exact 1-Loop Wilsonian Threshold Matching Shifts at k = ell_0^{-1} ~ M_P
#    Compare each regulator against Litim (FRG)
#    In 1-loop approximation:
#      1 / (16 pi G_eff(0)) = 1 / (16 pi G_bare(k_UV)) - (B1(0) / (32 pi)) k_UV^2
#    Equating the same IR Newton constant G_IR at k_UV = M_P gives the exact
#    threshold matching shift in the bare coupling G(k_UV):
#      1/G_FRG(k_UV) - 1/G_reg(k_UV) = (1/2) * (B1_FRG(0) - B1_reg(0)) * k_UV^2
#    With dimensionless g_0 = G_IR * k_UV^2 (benchmark g_0 = 1.0 at k_UV = M_P):
#      Delta(1/g) = (1/2) * (B1_FRG - B1_reg)
#      Delta G / G = (G_FRG - G_reg) / G_reg
# ---------------------------------------------------------------------------

def compute_matching_shifts(g_bare_ref=0.5, k_over_MP=1.0):
    b1_litim = b1_by_reg["Litim"]["B1_0"]
    results = {}
    for name, vals in b1_by_reg.items():
        b1_reg = vals["B1_0"]
        # Shift in dimensionless inverse Newton coupling at k = k_UV
        # From d/dt (1/(16 pi G_k)) = -eta_N/(16 pi G_k) = -B1(0)/(16 pi) * k^2
        # Integrating k: 0 -> k_UV gives factor 1/2 in front of k_UV^2
        delta_inv_g = 0.5 * (b1_litim - b1_reg) * (k_over_MP ** 2)
        # If G_reg(k_UV) has dimensionless g_reg = g_bare_ref:
        inv_g_reg = 1.0 / g_bare_ref
        inv_g_frg = inv_g_reg + delta_inv_g
        g_frg = 1.0 / inv_g_frg if inv_g_frg > 0 else float("inf")
        delta_G_over_G = (g_frg - g_bare_ref) / g_bare_ref

        # Also compute 1-loop threshold shift in alpha_{R^2}
        # Universal 1-loop log coeff for pure gravity + SM:
        # Pure gravity: gamma_4 = (1/(4pi)^2) * (419/1080)
        # SM matter (N_S=4, N_D=22.5, N_V=12): b_2^SM = (29*4 - 11*22.5 - 62*12)/2160
        gamma4_grav = (419.0 / 1080.0) / (16.0 * math.pi**2)
        b2_SM = (29.0 * 4.0 - 11.0 * 22.5 - 62.0 * 12.0) / 2160.0
        gamma4_SM = b2_SM / (16.0 * math.pi**2)
        gamma4_tot = gamma4_grav + gamma4_SM

        # Regulator-dependent finite shift in alpha_{R^2} from ln(Phi_1^1(reg) / Phi_1^1(Litim))
        # (standard Wilsonian matching scale shift k_eff^2 = Phi_1^1 * k^2)
        scale_ratio_sq = regulators[name]["Phi_1_1"] / regulators["Litim"]["Phi_1_1"]
        delta_alpha_R2_grav = gamma4_grav * math.log(scale_ratio_sq)
        delta_alpha_R2_tot = gamma4_tot * math.log(scale_ratio_sq)

        results[name] = {
            "delta_inv_g_at_MP": delta_inv_g,
            "g_matched_from_0p5": g_frg,
            "Delta_G_over_G_at_g0p5": delta_G_over_G,
            "Delta_G_over_G_pct_at_g0p5": 100.0 * delta_G_over_G,
            "effective_k_sq_ratio_Phi11": scale_ratio_sq,
            "Delta_alpha_R2_pure_grav": delta_alpha_R2_grav,
            "Delta_alpha_R2_SM_plus_grav": delta_alpha_R2_tot,
        }
    return results

matching_shifts = compute_matching_shifts(g_bare_ref=0.5, k_over_MP=1.0)
matching_shifts_g1 = compute_matching_shifts(g_bare_ref=1.0, k_over_MP=1.0)

# Exact pure-gravity & SM 1-loop R^2 coefficients
gamma4_grav = (419.0 / 1080.0) / (16.0 * math.pi**2)
b2_SM = (29.0 * 4.0 - 11.0 * 22.5 - 62.0 * 12.0) / 2160.0
gamma4_SM = b2_SM / (16.0 * math.pi**2)
gamma4_tot = gamma4_grav + gamma4_SM

# Starobinsky inflation requirement:
# V_0 = 3 M^2 M_P^2 / 4, R^2 term: alpha_R2 * R^2 with alpha_R2 = M_P^2 / (12 M^2)
# Using Planck 2018 scalar amplitude A_s = 2.1e-9, N_e = 55:
# A_s = (M / M_P)^2 * N_e^2 / (24 pi^2) => (M / M_P)^2 = 24 pi^2 A_s / N_e^2
A_s = 2.1e-9
N_e = 55.0
M_over_MP = math.sqrt(24.0 * math.pi**2 * A_s / (N_e**2))
alpha_R2_starobinsky = 1.0 / (12.0 * M_over_MP**2)  # in S = int sqrt(-g) [ (M_P^2/2) R + alpha_R2 R^2 ]
# Check n_s and r
n_s_55 = 1.0 - 2.0 / N_e
r_55 = 12.0 / (N_e**2)
n_s_60 = 1.0 - 2.0 / 60.0
r_60 = 12.0 / (60.0**2)

# Ratio of 1-loop threshold shift to Starobinsky alpha_R2:
delta_alpha_BD4_vs_Litim = abs(matching_shifts["BD4_Poisson_exp_y2"]["Delta_alpha_R2_SM_plus_grav"])
frac_shift_starobinsky = delta_alpha_BD4_vs_Litim / alpha_R2_starobinsky

# ---------------------------------------------------------------------------
# 4. Exact Loop Double-Counting Error (W26 vs True 1-Loop / Single UV Completion)
# ---------------------------------------------------------------------------
b1_litim = b1_by_reg["Litim"]["B1_0"]  # -11 / (3 pi)
# Note: 1-loop running of g(k) = G(k) k^2 with G(0) = M_P^{-2}:
#   1/G(k) = 1/G(0) + (|B1|/2) k^2   (since B1 < 0, anti-screening: G(k) decreases with k!)
#   g_true(k) = (k/M_P)^2 / (1 + (|B1|/2) (k/M_P)^2)
#   g_DC(k)   = (k/M_P)^2 / (1 +  |B1|    (k/M_P)^2)  <-- double-counts 1-loop graviton term!

abs_B1 = abs(b1_litim)
k_ratios = [0.01, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0]
dc_rows = []
for kr in k_ratios:
    x = kr ** 2
    g_true = x / (1.0 + 0.5 * abs_B1 * x)
    g_dc = x / (1.0 + 1.0 * abs_B1 * x)
    G_true = g_true / x
    G_dc = g_dc / x
    rel_err_pct = 100.0 * (G_dc - G_true) / G_true
    # Exact local RG slope d(ln g)/d(ln k) = 2 / (1 + c * x)
    slope_true = 2.0 / (1.0 + 0.5 * abs_B1 * x)
    slope_dc = 2.0 / (1.0 + 1.0 * abs_B1 * x)
    dc_rows.append({
        "k_over_MP": kr,
        "g_true_1loop": g_true,
        "g_double_counted": g_dc,
        "G_true_over_G0": G_true,
        "G_dc_over_G0": G_dc,
        "rel_error_G_pct": rel_err_pct,
        "dln_g_dln_k_true": slope_true,
        "dln_g_dln_k_dc": slope_dc,
        "delta_slope_dc": slope_dc - slope_true,
    })

# Statistical comparison with W26-A1 and W27-A2 measured slopes
w26_slope, w26_err = 1.581, 0.185
w27_slope, w27_err = 0.884, 0.169
slope_tests = {
    "W26_A1_passive_thinning": {
        "measured": w26_slope,
        "sigma": w26_err,
        "z_vs_AS_FP_0": (w26_slope - 0.0) / w26_err,
        "z_vs_Gaussian_2": (w26_slope - 2.0) / w26_err,
    },
    "W27_A2_dynamical_2D_MCRG": {
        "measured": w27_slope,
        "sigma": w27_err,
        "z_vs_AS_FP_0": (w27_slope - 0.0) / w27_err,
        "z_vs_Gaussian_2": (w27_slope - 2.0) / w27_err,
    },
    "shift_W27_minus_W26": {
        "delta": w27_slope - w26_slope,
        "sigma_comb": math.hypot(w26_err, w27_err),
        "z_shift": (w27_slope - w26_slope) / math.hypot(w26_err, w27_err),
    },
}

# Save outputs
summary = {
    "eh_ngfp_litim_d4": eh_ngfp,
    "regulators_threshold_functions": regulators,
    "one_loop_eh_coefficients_lam0": b1_by_reg,
    "matching_shifts_g0p5": matching_shifts,
    "matching_shifts_g1p0": matching_shifts_g1,
    "R2_one_loop_coefficients": {
        "gamma4_pure_grav": gamma4_grav,
        "b2_SM": b2_SM,
        "gamma4_SM": gamma4_SM,
        "gamma4_total": gamma4_tot,
    },
    "starobinsky_benchmarks": {
        "A_s_planck": A_s,
        "N_e": N_e,
        "M_scalaron_over_MP": M_over_MP,
        "alpha_R2_starobinsky": alpha_R2_starobinsky,
        "n_s_Ne55": n_s_55,
        "r_Ne55": r_55,
        "n_s_Ne60": n_s_60,
        "r_Ne60": r_60,
        "BD4_to_Litim_shift_over_alpha_Starobinsky": frac_shift_starobinsky,
    },
    "double_counting_W26_vs_true": dc_rows,
    "slope_tests_W26_W27": slope_tests,
}

with open(os.path.join(WORKDIR, "w28_a5_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

with open(os.path.join(WORKDIR, "w28_a5_double_counting.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(dc_rows[0].keys()))
    writer.writeheader()
    writer.writerows(dc_rows)

with open(os.path.join(WORKDIR, "w28_a5_regulator_matching.csv"), "w", newline="") as f:
    rows = []
    for name in regulators:
        r = {"regulator": name}
        r.update(regulators[name])
        r.update(b1_by_reg[name])
        r.update(matching_shifts[name])
        rows.append(r)
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("=== W28-A5 QUANTITATIVE SUMMARY ===")
print(f"EH NGFP (Litim, d=4, harmonic gauge): g* = {eh_ngfp['g_star']:.4f}, lambda* = {eh_ngfp['lambda_star']:.4f}, g*lam* = {eh_ngfp['product_g_lambda']:.4f}, eta_N* = {eh_ngfp['eta_N_star']:.4f}")
print(f"Critical exponents: theta = {eh_ngfp['theta_1_real']:.4f} +/- i*{eh_ngfp['theta_1_imag']:.4f} (residual = {eh_ngfp['residual']:.2e})")
print("\n--- Regulator Threshold Functions & B1(0) ---")
for name in regulators:
    tf = regulators[name]
    b1 = b1_by_reg[name]
    ms = matching_shifts[name]
    ms1 = matching_shifts_g1[name]
    print(f"{name:20s}: Phi_1^1={tf['Phi_1_1']:.4f}, Phi_2^1={tf['Phi_2_1']:.4f}, Phi_2^2={tf['Phi_2_2']:.4f} | B1(0)={b1['B1_0']:.4f} | g*(1L)={b1['g_star_1loop_lam0']:.4f} | dG/G(g=0.5)={ms['Delta_G_over_G_pct_at_g0p5']:+.2f}% | dG/G(g=1.0)={ms1['Delta_G_over_G_pct_at_g0p5']:+.2f}% | dAlpha_R2(tot)={ms['Delta_alpha_R2_SM_plus_grav']:+.4e}")
print("\n--- 1-Loop R^2 & Starobinsky Benchmarks ---")
print(f"gamma4_grav = {gamma4_grav:.6e}, b2_SM = {b2_SM:.6f}, gamma4_SM = {gamma4_SM:.6e}, gamma4_tot = {gamma4_tot:.6e}")
print(f"Starobinsky (N_e=55, A_s=2.1e-9): M/M_P = {M_over_MP:.4e}, alpha_R2 = {alpha_R2_starobinsky:.4e}, n_s = {n_s_55:.4f}, r = {r_55:.5f}")
print(f"Starobinsky (N_e=60): n_s = {n_s_60:.4f}, r = {r_60:.5f}")
print(f"|Delta alpha_R2 (BD4 vs Litim)| / alpha_R2(Starobinsky) = {frac_shift_starobinsky:.3e}")
print("\n--- W26 Double-Counting Error vs k/M_P ---")
for r in dc_rows:
    print(f"k/M_P={r['k_over_MP']:4.2f}: G_true/G0={r['G_true_over_G0']:.4f}, G_dc/G0={r['G_dc_over_G0']:.4f}, err={r['rel_error_G_pct']:+6.2f}% | slope_true={r['dln_g_dln_k_true']:.3f}, slope_dc={r['dln_g_dln_k_dc']:.3f}, dslope={r['delta_slope_dc']:+.3f}")
print("\n--- Slope Z-Tests ---")
for k, v in slope_tests.items():
    print(k, v)
