"""
Analyze BD4 discrete decimation RG flow, compare against exact 4D Wetterich FRG
(Reuter 1998, Litim 2004 optimized cutoff), and produce publication-quality plots.

Outputs:
  - wave26_agent1_summary.json
  - fig1_bd4_curvature_decimation.png
  - fig2_rg_flow_comparison.png
  - fig3_starobinsky_hierarchy.png
"""

import json
import math
import numpy as np
from scipy import integrate, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Exact 4D Pure-Gravity Wetterich FRG (Einstein-Hilbert truncation, Litim cutoff)
# ---------------------------------------------------------------------------
# Standard Litim (2004) / Reuter & Saueressig (2012) threshold functions in d = 4:
#   Phi^p_n(w) = [1 / Gamma(n+1)] * (1 / (1 + w)^p)
#   Phi~^p_n(w) = [1 / Gamma(n+2)] * (1 / (1 + w)^p)
# Specifically:
#   Phi^1_2(w) = 1 / (2 (1 + w)),   Phi^2_2(w) = 1 / (2 (1 + w)^2)
#   Phi~^1_2(w) = 1 / (6 (1 + w)),  Phi~^2_2(w) = 1 / (6 (1 + w)^2)
#   Phi^1_1(w) = 1 / (1 + w),       Phi^2_1(w) = 1 / (1 + w)^2
#   Phi~^1_1(w) = 1 / (2 (1 + w)),  Phi~^2_1(w) = 1 / (2 (1 + w)^2)
#
# In d = 4 pure gravity (Reuter 1998 / Lauscher-Reuter 2002 / Codello-Percacci-Rahmede 2009):
#   B1(lam) = (1 / (3 pi)) * [ 5 Phi^1_1(-2 lam) - 18 Phi^2_2(-2 lam) - 4 Phi^1_1(0) - 6 Phi^2_2(0) ]
#   B2(lam) = -(1 / (6 pi)) * [ 5 Phi~^1_1(-2 lam) - 18 Phi~^2_2(-2 lam) ]
#   eta_N(g, lam) = g * B1(lam) / (1 - g * B2(lam))
#   beta_g(g, lam) = (2 + eta_N) * g
#   beta_lam(g, lam) = (eta_N - 2) * lam
#                    + (g / (2 pi)) * [ 10 Phi^1_2(-2 lam) - 8 Phi^1_2(0) - 5 eta_N Phi~^1_2(-2 lam) ]

def Phi(n, p, w):
    return 1.0 / (math.gamma(n + 1.0) * (1.0 + w)**p)

def Phit(n, p, w):
    return 1.0 / (math.gamma(n + 2.0) * (1.0 + w)**p)

def frg_B1(lam):
    w = -2.0 * lam
    return (1.0 / (3.0 * math.pi)) * (
        5.0 * Phi(1, 1, w) - 18.0 * Phi(2, 2, w) - 4.0 * Phi(1, 1, 0.0) - 6.0 * Phi(2, 2, 0.0)
    )

def frg_B2(lam):
    w = -2.0 * lam
    return -(1.0 / (6.0 * math.pi)) * (
        5.0 * Phit(1, 1, w) - 18.0 * Phit(2, 2, w)
    )

def frg_eta_N(g, lam):
    denom = 1.0 - g * frg_B2(lam)
    if abs(denom) < 1e-12:
        return np.nan
    return g * frg_B1(lam) / denom

def frg_beta(g, lam):
    if 1.0 - 2.0 * lam <= 0.01:
        return np.nan, np.nan
    eta = frg_eta_N(g, lam)
    if np.isnan(eta):
        return np.nan, np.nan
    bg = (2.0 + eta) * g
    w = -2.0 * lam
    bl = (eta - 2.0) * lam + (g / (2.0 * math.pi)) * (
        10.0 * Phi(2, 1, w) - 8.0 * Phi(2, 1, 0.0) - 5.0 * eta * Phit(2, 1, w)
    )
    return bg, bl

def find_frg_ngfp():
    def res(x):
        bg, bl = frg_beta(x[0], x[1])
        return [bg, bl]
    sol = optimize.root(res, [0.7, 0.19], method="hybr")
    g_star, lam_star = float(sol.x[0]), float(sol.x[1])
    # Compute stability matrix M_ij = d beta_i / d g_j at NGFP
    eps = 1e-6
    J = np.zeros((2, 2))
    for j in range(2):
        xp = [g_star, lam_star]
        xm = [g_star, lam_star]
        xp[j] += eps
        xm[j] -= eps
        bp = frg_beta(xp[0], xp[1])
        bm = frg_beta(xm[0], xm[1])
        J[0, j] = (bp[0] - bm[0]) / (2.0 * eps)
        J[1, j] = (bp[1] - bm[1]) / (2.0 * eps)
    eigvals = -np.linalg.eigvals(J)  # critical exponents theta = -eigenvalues
    return g_star, lam_star, eigvals

# ---------------------------------------------------------------------------
# 2. Load data and extract discrete decimation RG couplings
# ---------------------------------------------------------------------------
def main():
    with open("bd4_analytic_results.json") as f:
        analytic = json.load(f)
    with open("bd4_decimation_results.json") as f:
        decim = json.load(f)

    g_star, lam_star, theta = find_frg_ngfp()
    print(f"Exact 4D Wetterich FRG NGFP (Litim): g_* = {g_star:.4f}, lam_* = {lam_star:.4f}")
    print(f"Critical exponents theta = {theta[0]:.4f}, {theta[1]:.4f}")

    st = decim["spacetimes"]
    mink = st["minkowski"]["results"]
    ds4 = st["ds4"]["results"]
    flrw = st["matter_flrw"]["results"]

    p_arr = np.array([r["p"] for r in ds4])
    k_ds = np.array([r["k_scale"] for r in ds4])
    k0_ds = k_ds[0]
    k_rel = k_ds / k0_ds  # p^(1/4)

    R_ds_sm = np.array([r["Rhat_smear"] for r in ds4])
    R_ds_se = np.array([r["Rhat_smear_se"] for r in ds4])
    R_ds_true = np.array([r["R_true"] for r in ds4])

    R_mink_sm = np.array([r["Rhat_smear"] for r in mink])
    R_mink_se = np.array([r["Rhat_smear_se"] for r in mink])

    R_flrw_sm = np.array([r["Rhat_smear"] for r in flrw])
    R_flrw_se = np.array([r["Rhat_smear_se"] for r in flrw])
    R_flrw_true = np.array([r["R_true"] for r in flrw])

    # Extract Z_R(k) = Rhat_smear(dS4) / R_true(dS4)
    Z_R = R_ds_sm / R_ds_true
    Z_R_se = R_ds_se / R_ds_true

    # Dimensionless couplings along discrete decimation trajectory (anchored at g_0 = g_* at k=k0 for shape comparison)
    # G_eff(k) = G_0 / Z_R(k)  =>  g(k) = G_eff(k) * k^2 = g_0 * (k / k_0)^2 / Z_R(k)
    g_0_ref = g_star
    g_decim = g_0_ref * (k_rel**2) / Z_R
    g_decim_se = g_decim * (Z_R_se / Z_R)
    # Also compute bare dimensionless G_eff(k) k^2 with G_0 = l_0^2 / (8 pi) => g_0 = 1/(8 pi)
    g_bare_0 = 1.0 / (8.0 * math.pi)
    g_decim_bare = g_bare_0 * (k_rel**2) / Z_R

    # Lambda_eff(k) from Minkowski residual: <B_smear(1)>_Mink / Z_R(k) = -0.5 * Rhat_mink / Z_R
    Lam_eff = -0.5 * R_mink_sm / Z_R
    Lam_eff_se = 0.5 * R_mink_se / Z_R
    lam_decim = Lam_eff / (k_ds**2)
    lam_decim_se = Lam_eff_se / (k_ds**2)

    # Fit log(g_decim) vs log(k_rel) to extract effective scaling dimension d_g = 2 + eta_eff
    # Weighted least squares using log error sigma_ln_g = g_se / g
    w_fit = 1.0 / ((g_decim_se / g_decim) ** 2)
    log_k = np.log(k_rel)
    log_g = np.log(g_decim)
    poly, cov = np.polyfit(log_k, log_g, 1, w=np.sqrt(w_fit), cov=True)
    slope_g = float(poly[0])
    slope_g_se = float(np.sqrt(cov[0, 0]))
    eta_eff = slope_g - 2.0

    # Also fit Z_R(k) vs k_rel
    poly_Z, cov_Z = np.polyfit(log_k, np.log(Z_R), 1, w=1.0 / (Z_R_se / Z_R), cov=True)
    slope_Z = float(poly_Z[0])
    slope_Z_se = float(np.sqrt(cov_Z[0, 0]))

    # Compare against FRG trajectory running DOWN in k from k_0 starting near (g_star, lam_star)
    # Using RK4 integration of dg/dt = beta_g, dlam/dt = beta_lam with t = ln(k/k0) <= 0
    def integrate_frg(g_init, lam_init, t_arr):
        g_out = np.zeros_like(t_arr)
        l_out = np.zeros_like(t_arr)
        g_cur, l_cur = g_init, lam_init
        g_out[0], l_out[0] = g_cur, l_cur
        for i in range(1, len(t_arr)):
            dt = t_arr[i] - t_arr[i - 1]
            # 10 substeps
            n_sub = 20
            h = dt / n_sub
            for _ in range(n_sub):
                k1g, k1l = frg_beta(g_cur, l_cur)
                k2g, k2l = frg_beta(g_cur + 0.5*h*k1g, l_cur + 0.5*h*k1l)
                k3g, k3l = frg_beta(g_cur + 0.5*h*k2g, l_cur + 0.5*h*k2l)
                k4g, k4l = frg_beta(g_cur + h*k3g, l_cur + h*k3l)
                g_cur += (h/6.0)*(k1g + 2*k2g + 2*k3g + k4g)
                l_cur += (h/6.0)*(k1l + 2*k2l + 2*k3l + k4l)
            g_out[i], l_out[i] = g_cur, l_cur
        return g_out, l_out

    # Sample FRG trajectory starting slightly below NGFP toward IR
    t_frg = np.linspace(0.0, float(log_k[-1]), 60)
    g_frg_near, l_frg_near = integrate_frg(0.95 * g_star, 0.90 * lam_star, t_frg)
    # And starting in the Gaussian regime (weak coupling)
    g_frg_gauss, l_frg_gauss = integrate_frg(0.15, 0.02, t_frg)

    print()
    print("=== Discrete Decimation RG Flow (dS4 normalized) ===")
    for i in range(len(p_arr)):
        print(f"p={p_arr[i]:.2f} | k/k0={k_rel[i]:.4f} | Z_R={Z_R[i]:.4f}+-{Z_R_se[i]:.4f} "
              f"| g_bare={g_decim_bare[i]:.5f} | g_norm={g_decim[i]:.4f}+-{g_decim_se[i]:.4f} "
              f"| lam={lam_decim[i]:.4f}+-{lam_decim_se[i]:.4f}")
    print(f"Log-log slope d(ln Z_R)/d(ln k) = {slope_Z:.3f} +- {slope_Z_se:.3f}")
    print(f"Log-log slope d(ln g)/d(ln k)   = {slope_g:.3f} +- {slope_g_se:.3f}  (Gaussian: 2.000, AS UV-FP: 0.000)")
    print(f"Effective anomalous dimension eta_eff = {eta_eff:.3f} +- {slope_g_se:.3f}  (Gaussian: 0.000, AS UV-FP: -2.000)")

    # -----------------------------------------------------------------------
    # Figure 1: Curvature Estimator vs Decimation Fraction p
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)

    ax = axes[0]
    ax.errorbar(p_arr, R_mink_sm, yerr=R_mink_se, fmt="o-", color="#1f77b4", lw=1.8, capsize=4, label=r"$\hat{R}_{\mathrm{smear}}$ ($\epsilon=0.15$)")
    ax.axhline(0.0, color="k", ls="--", lw=1.2, label=r"Exact $R=0$")
    ax.set_title("Minkowski ($R=0$ control)")
    ax.set_xlabel("Decimation fraction $p = \\rho/\\rho_0$")
    ax.set_ylabel(r"BD4 curvature $\hat{R}(p) = -2\langle B_\epsilon^{(4)}(1)\rangle$")
    ax.invert_xaxis()
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.errorbar(p_arr, R_ds_sm, yerr=R_ds_se, fmt="s-", color="#d62728", lw=1.8, capsize=4, label=r"$\hat{R}_{\mathrm{smear}}$ ($\epsilon=0.15$)")
    ax.axhline(12.0, color="k", ls="--", lw=1.2, label=r"Exact $R=12 H^2$")
    ax.set_title("de Sitter $\\mathrm{dS}_4$ ($R=12 H^2$)")
    ax.set_xlabel("Decimation fraction $p = \\rho/\\rho_0$")
    ax.invert_xaxis()
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    ax = axes[2]
    ax.errorbar(p_arr, R_flrw_sm, yerr=R_flrw_se, fmt="^-", color="#2ca02c", lw=1.8, capsize=4, label=r"$\hat{R}_{\mathrm{smear}}$ ($\epsilon=0.15$)")
    ax.axhline(np.mean(R_flrw_true), color="k", ls="--", lw=1.2, label=rf"Local $R(\eta)\approx {np.mean(R_flrw_true):.2f}$")
    ax.set_title("Matter-FLRW ($a=\\eta^2$, non-local lag)")
    ax.set_xlabel("Decimation fraction $p = \\rho/\\rho_0$")
    ax.invert_xaxis()
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    fig.suptitle("Wave 26 Agent 1: Smeared BD4 Curvature Estimator Under Discrete Poisson Decimation ($N=6{,}000$, 16×4)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("fig1_bd4_curvature_decimation.png", dpi=150)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: Discrete Decimation RG Flow vs Wetterich FRG
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=150)

    # Left: Phase portrait (lambda, g) with Wetterich FRG streamlines
    ax = axes[0]
    lam_grid = np.linspace(-0.15, 0.42, 40)
    g_grid = np.linspace(0.02, 1.15, 40)
    LL, GG = np.meshgrid(lam_grid, g_grid)
    U = np.zeros_like(LL)
    V = np.zeros_like(GG)
    for i in range(LL.shape[0]):
        for j in range(LL.shape[1]):
            bg, bl = frg_beta(GG[i, j], LL[i, j])
            if np.isnan(bg) or np.isnan(bl):
                U[i, j] = np.nan
                V[i, j] = np.nan
            else:
                # Flow toward IR (-beta) or UV (+beta); arrow points toward UV
                U[i, j] = bl
                V[i, j] = bg
    ax.streamplot(LL, GG, U, V, color="#999999", density=1.1, linewidth=0.7, arrowsize=0.8)
    ax.plot(lam_star, g_star, "*", color="#d62728", ms=15, zorder=5, label=rf"Wetterich NGFP ($g_*={g_star:.3f},\lambda_*={lam_star:.3f}$)")
    ax.plot(0.0, 0.0, "ko", ms=7, zorder=5, label="Gaussian FP (0, 0)")
    ax.errorbar(lam_decim, g_decim, xerr=lam_decim_se, yerr=g_decim_se, fmt="o-", color="#1f77b4", lw=2.2, capsize=3, zorder=4, label="BD4 decimation (anchored at $g_*$)")
    ax.plot(l_frg_near, g_frg_near, "--", color="#ff7f0e", lw=2.0, label="FRG IR flow from near NGFP")
    ax.set_xlim(-0.15, 0.42)
    ax.set_ylim(0.0, 1.15)
    ax.set_xlabel(r"Dimensionless cosmological constant $\lambda(k) = \Lambda_{\mathrm{eff}}(k)/k^2$")
    ax.set_ylabel(r"Dimensionless Newton coupling $g(k) = G_{\mathrm{eff}}(k) k^2$")
    ax.set_title("Phase Portrait: Wetterich FRG (arrows $\\to$ UV) vs BD4 Decimation")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.2)

    # Right: Log-log scaling g(k) vs k/k_0
    ax = axes[1]
    ax.errorbar(k_rel, g_decim, yerr=g_decim_se, fmt="o", color="#1f77b4", ms=7, capsize=4, label=rf"BD4 decimation (slope $= {slope_g:.2f}\pm {slope_g_se:.2f}$)")
    k_line = np.linspace(k_rel[-1]*0.95, 1.03, 50)
    ax.plot(k_line, g_0_ref * (k_line**2), "k--", lw=1.6, label=r"Canonical Gaussian $g(k)\propto k^2$ ($\eta_N=0$)")
    ax.plot(k_line, np.full_like(k_line, g_star), "r:", lw=2.0, label=r"AS UV Fixed Point $g(k)=g_*$ ($\eta_N=-2$)")
    ax.plot(np.exp(t_frg), g_frg_near, "--", color="#ff7f0e", lw=1.8, label="Wetterich FRG near NGFP")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Relative RG scale $k / k_0 = p^{1/4}$")
    ax.set_ylabel(r"Dimensionless $g(k) = G_{\mathrm{eff}}(k) k^2$")
    ax.set_title(rf"Scaling Test: $\eta_{{\mathrm{{eff}}}} = {eta_eff:.2f} \pm {slope_g_se:.2f}$ (NO AS Fixed Point)")
    ax.legend(fontsize=8.0, loc="lower right")
    ax.grid(True, which="both", alpha=0.25)

    fig.suptitle("Wave 26 Agent 1: Discrete Causal-Set Decimation RG vs 4D Wetterich FRG", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("fig2_rg_flow_comparison.png", dpi=150)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 3: Starobinsky alpha_{R^2} Hierarchy Test
    # -----------------------------------------------------------------------
    staro = analytic["starobinsky_hierarchy_test"]
    labels = [
        "BD4 ($l_0 = l_{\\mathrm{P}}$)\nfinite $c_{1,\\mathrm{fin}}$",
        "BD4 ($l_0 = l_{\\mathrm{P}}$)\n+ $\\ln(M_{\\mathrm{P}}/M)$",
        "Starobinsky\n(Planck 2018)",
    ]
    vals = [
        staro["bd4_alpha_R2_at_l0_eq_lP"],
        staro["bd4_alpha_R2_with_log_MP_over_M"],
        staro["starobinsky_alpha_R2"],
    ]
    colors = ["#1f77b4", "#ff7f0e", "#d62728"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    bars = ax.bar(labels, vals, color=colors, width=0.52, edgecolor="k", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 1e11)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, val * 1.8, f"{val:.2e}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.annotate(
        rf"Gap: {staro['hierarchy_gap_orders_of_magnitude']:.2f} orders of magnitude" "\n"
        rf"(needs $l_k/l_{{\mathrm{{P}}}} \approx {staro['required_lk_over_lP_for_starobinsky']:.2e}$, $\epsilon \approx {staro['required_epsilon_smearing_for_starobinsky']:.1e}$)",
        xy=(1.5, 1e4), xytext=(0.5, 2e6),
        fontsize=8.8, ha="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff4e5", ec="#d62728", lw=1.0),
    )
    ax.set_ylabel(r"Quadratic curvature coefficient $\alpha_{R^2}$ in $S = \int\sqrt{-g}(\frac{M_P^2}{2}R + \alpha_{R^2}R^2)$")
    ax.set_title("Wave 26 Agent 1: BD4 Coarse-Grained $\\alpha_{R^2}$ vs Starobinsky Inflation Hierarchy", fontsize=11, fontweight="bold")
    ax.grid(axis="y", which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig("fig3_starobinsky_hierarchy.png", dpi=150)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Save unified summary JSON
    # -----------------------------------------------------------------------
    summary = {
        "epistemic_verdict": "FAIL (for single-action derivation of AS UV fixed point & Starobinsky hierarchy); PARTIAL (exact continuum expansion & curvature recovery verified)",
        "frg_ngfp_litim_4d": {
            "g_star": g_star,
            "lambda_star": lam_star,
            "critical_exponents_theta": [complex(theta[0]).real, complex(theta[1]).real],
            "critical_exponents_imag": [complex(theta[0]).imag, complex(theta[1]).imag],
        },
        "decimation_rg_summary": {
            "p_values": p_arr.tolist(),
            "k_over_k0": k_rel.tolist(),
            "Z_R_ds4": Z_R.tolist(),
            "Z_R_ds4_se": Z_R_se.tolist(),
            "g_decim_bare": g_decim_bare.tolist(),
            "g_decim_anchored_gstar": g_decim.tolist(),
            "g_decim_anchored_se": g_decim_se.tolist(),
            "lambda_decim": lam_decim.tolist(),
            "lambda_decim_se": lam_decim_se.tolist(),
            "slope_ln_ZR_vs_ln_k": slope_Z,
            "slope_ln_ZR_vs_ln_k_se": slope_Z_se,
            "slope_ln_g_vs_ln_k": slope_g,
            "slope_ln_g_vs_ln_k_se": slope_g_se,
            "eta_eff": eta_eff,
            "eta_eff_se": slope_g_se,
            "generates_as_uv_fixed_point": False,
        },
        "analytic_summary": analytic["box_expansion_verification"],
        "starobinsky_hierarchy_test": staro,
    }
    with open("wave26_agent1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved wave26_agent1_summary.json and 3 plots.")

if __name__ == "__main__":
    main()
