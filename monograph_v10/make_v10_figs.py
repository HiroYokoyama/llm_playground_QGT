import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
})

NAVY = "#183E76"
TEAL = "#137A7F"
AMBER = "#C97B16"
CRIMSON = "#B8293D"
SLATE = "#5C6B7A"
PURPLE = "#6A3D9A"
GREEN = "#2A7F3E"

# =============================================================================
# FIG 27: UV / Inflation Resolution + Quadrupolar Weyl Triplet Petrov Classifier
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=300)

# Panel (a): Inflation alpha_eff resolution (W22-A6 + W23-A5)
mechs = [
    "1-Loop FRG\n(3 Gauges, W22-A6)",
    "BD4 Non-Local\n(Planckian, W23-A5)",
    "HTN RT Log\n(c_log=-2.36, W23-A5)",
    "Discrete {p,q,r}\n(Scale-Inv., W23-A5)"
]
y_pos = np.arange(len(mechs))
centers = [1.037, 1.000, 1.000, 1.000]
low_err = [1.037 - 0.922, 0.002, 0.002, 0.002]
high_err = [1.152 - 1.037, 0.002, 0.002, 0.002]

ax1.axvspan(0.922, 1.152, color=NAVY, alpha=0.10, label="W22-A6 1-Loop FRG Band [0.922, 1.152]")
ax1.axvline(1.0, color=GREEN, lw=2.0, ls="-", label=r"Canonical Starobinsky $\alpha = 1$ (Branch A)")
ax1.axvline(2/3, color=CRIMSON, lw=1.8, ls="--", label=r"Phenomenological $\alpha = 2/3$ (Falsified 1-Loop/Disc.)")

ax1.errorbar(centers[:3], y_pos[:3], xerr=[low_err[:3], high_err[:3]], fmt="o",
             color=NAVY, ecolor=NAVY, elinewidth=2.2, capsize=4.5, ms=7, zorder=4)
ax1.scatter([1.0], [3], marker="s", s=55, color=SLATE, zorder=4)
ax1.annotate("Scale-invariant:\nno unique $\\alpha$", xy=(1.01, 3), xytext=(1.04, 3.05),
             fontsize=7.8, color=SLATE, va="center")
ax1.annotate("Branch A wins\n$\\ln B_{AB} = +5.8$ to $+17.2$", xy=(0.99, 0.15), xytext=(0.72, 1.65),
             fontsize=8.0, fontweight="bold", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.3", fc="#EEF4FB", ec=NAVY, lw=0.8),
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0))

ax1.set_yticks(y_pos)
ax1.set_yticklabels(mechs)
ax1.invert_yaxis()
ax1.set_xlim(0.56, 1.24)
ax1.set_xlabel(r"Derived Effective Kähler Curvature Parameter $\alpha_{\mathrm{eff}}$")
ax1.set_title("(a) Inflation Fork Resolution: Canonical $\\alpha = 1$ (W22-A6, W23-A5)")
ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)
ax1.grid(axis="x", ls=":", alpha=0.5)

# Panel (b): Quadrupolar Weyl Triplet Q_sym vs Q_23 (W22-A1 + W23-A4)
geoms = [
    "dS4\n(N=5k)",
    "Rad FLRW\n(N=5k)",
    "Mat FLRW\n(N=5k)",
    "Rad H=0.75\n(130,321x)",
    "Mat H=0.85\n(3,835x)",
    "Schw. BH\n(Type D, 5k)",
    "pp-Wave GW\n(Type N, 3k)"
]
q_sym_t = [0.18, -0.85, -0.35, 0.14, -0.44, 14.83, 10.43]
q_23_t  = [-0.28, -0.07, 0.15, -0.18, 0.08, 1.97, 7.31]

x = np.arange(len(geoms))
w = 0.36
ax2.axhspan(-1.5, 1.5, color=GREEN, alpha=0.11, label=r"Null Purity Band $|t_{\mathrm{joint}}| < 1.5$")
ax2.axhline(0, color="black", lw=0.7)
ax2.bar(x - w/2, q_sym_t, width=w, color=NAVY, label=r"$Q_{\mathrm{sym}}$ (Electric Weyl Triplet)")
ax2.bar(x + w/2, q_23_t,  width=w, color=AMBER, label=r"$Q_{23} = \log(\lambda_2/\lambda_3)$ (Transverse Asym.)")

for idx, (qs, q2) in enumerate(zip(q_sym_t, q_23_t)):
    if abs(qs) > 3:
        ax2.text(idx - w/2, qs + 0.45, f"+{qs:.1f}$\\sigma$", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)
    if abs(q2) > 1.8:
        ax2.text(idx + w/2, q2 + 0.45, f"+{q2:.1f}$\\sigma$", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=AMBER)

ax2.annotate("6.4x Q_23 contrast:\nType N vs Type D!", xy=(6 + w/2, 7.31), xytext=(3.15, 11.2),
             fontsize=7.8, fontweight="bold", color=CRIMSON,
             bbox=dict(boxstyle="round,pad=0.3", fc="#FDF2F4", ec=CRIMSON, lw=0.8),
             arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0))

ax2.set_xticks(x)
ax2.set_xticklabels(geoms, fontsize=7.5)
ax2.set_ylim(-2.5, 17.5)
ax2.set_ylabel(r"Jointly Residualized Welch $t_{\mathrm{joint}}$ vs. Minkowski")
ax2.set_title("(b) Pure-Weyl Triplet: Zero FLRW & Petrov Type")
ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)
ax2.grid(axis="y", ls=":", alpha=0.5)

plt.tight_layout(pad=1.2)
plt.savefig(os.path.join(OUT_DIR, "fig27_w21_23_uv_inflation_and_weyl_petrov.png"), dpi=300)
plt.close()

# =============================================================================
# FIG 28: Exact Coupled 2x2 NED QNM Floor Removal + Full SM Greybody Dichotomy
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=300)

# Panel (a): ET-D SNR_crit(3sigma) Test-Field vs Coupled-Fluid Templates (W23-A3)
pts = [
    "a=0.0\n0.50", "a=0.0\n0.90", "a=0.0\n0.98",
    "a=0.7\n0.50", "a=0.7\n0.90", "a=0.7\n0.98",
    "a=0.9\n0.50", "a=0.9\n0.90", "a=0.9\n0.98"
]
x = np.arange(len(pts))
snr_test = [234.44, 170.23, 168.79, 280.0, 280.0, 280.0, 280.0, 280.0, 280.0] # capped at 280 for SYS FLOOR
is_floor = [False, False, False, True, True, True, True, True, True]
snr_k05  = [67.02, 67.02, 67.02, 67.23, 67.51, 68.14, 68.77, 70.82, 74.54]
snr_k10  = [67.02, 67.02, 67.02, 67.88, 69.06, 71.87, 74.97, 87.83, 138.55]

ax1.plot(x, snr_k05, "o-", color=GREEN, lw=2.0, ms=5.5, label=r"Coupled-Fluid Template ($\kappa_{\mathrm{rot}}=0.5$, 9/9 PASS)")
ax1.plot(x, snr_k10, "s-", color=NAVY, lw=2.0, ms=5.5, label=r"Coupled-Fluid Template ($\kappa_{\mathrm{rot}}=1.0$, 9/9 PASS)")
ax1.plot(x[:3], snr_test[:3], "^--", color=CRIMSON, lw=1.6, ms=6.0, label="Test-Field Template (W22-A8, hits SYS FLOOR)")
ax1.scatter(x[3:], [265]*6, marker="X", s=65, color=CRIMSON, zorder=5)
ax1.text(5.5, 240, "Test-Field: 3$\\sigma$ SYS FLOOR\n(all $a \\geq 0.70$, $\\mathrm{SNR}=\\infty$)",
         ha="center", va="top", fontsize=7.8, fontweight="bold", color=CRIMSON,
         bbox=dict(boxstyle="round,pad=0.3", fc="#FDF2F4", ec=CRIMSON, lw=0.8))
ax1.axhline(67.02, color=SLATE, ls=":", lw=1.1, label="W21-A8 Idealized Baseline (67.02)")

ax1.set_xticks(x)
ax1.set_xticklabels(pts, fontsize=7.4)
ax1.set_ylim(45, 290)
ax1.set_ylabel(r"ET-D Marginalized $\mathrm{SNR}_{\mathrm{crit}}(3\sigma)$")
ax1.set_xlabel(r"Spin $a$ and Compactness $\ell / \ell_{\max}$")
ax1.set_title("(a) Coupled 2x2 NED QNMs Eliminate High-Spin Floor (W23-A3)")
ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), frameon=True, framealpha=0.93, fontsize=7.2)
ax1.grid(axis="y", ls=":", alpha=0.5)

# Panel (b): Full SM Hawking Greybody Dephasing vs Exact TN Threshold (W22-A7, W23-A8)
M_arr = np.array([1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0])
p_grav = np.array([1.122e-4, 1.482e-4, 1.737e-4, 2.096e-4, 2.549e-4, 3.164e-4, 3.779e-4, 4.591e-4])
p_lsm  = np.array([1.638e-2, 2.162e-2, 2.535e-2, 3.059e-2, 3.720e-2, 4.617e-2, 5.514e-2, 6.700e-2])
p_bit  = np.array([2.122e-2, 1.245e-2, 8.210e-3, 4.404e-3, 1.928e-3, 5.982e-4, 1.786e-4, 3.472e-5])
p_sm120= np.array([0.2666, 0.3520, 0.4127, 0.4981, 0.6057, 0.7517, 0.8978, 1.0908])

ax2.axhspan(0.0817, 0.1468, color=AMBER, alpha=0.18, label=r"Exact TN $p_{\mathrm{deph}}^{\mathrm{crit}}(N=4..6)$ [0.082, 0.147]")
ax2.axhline(0.10187, color=AMBER, ls="--", lw=1.3)

ax2.loglog(M_arr, p_sm120, "s-", color=CRIMSON, lw=2.0, ms=5.5, label=r"Full SM Total Flux $\Gamma_{\mathrm{SM}120} t_{\mathrm{scr}}$ (FAIL)")
ax2.loglog(M_arr, p_lsm,   "^-", color=PURPLE, lw=1.7, ms=5.0, label=r"Light SM ($\gamma+3\nu+g_2$, $g=10$, PASS)")
ax2.loglog(M_arr, p_bit,   "o-", color=GREEN, lw=2.1, ms=5.5, label=r"Full SM Per-Bit $\Gamma_{\mathrm{SM}120} t_{\mathrm{scr}} / S_{\mathrm{BH}}$ (PASS)")
ax2.loglog(M_arr, p_grav,  "d:", color=NAVY, lw=1.6, ms=5.0, label=r"Graviton-Only ($s=2, g=2$, W22-A7 PASS)")

ax2.set_xlabel(r"Black Hole Remnant Mass $M / M_{\mathrm{P}}$")
ax2.set_ylabel(r"Scrambling-Time Dephasing $p_{\mathrm{deph}}$")
ax2.set_ylim(2e-5, 2.5)
ax2.set_title("(b) Full SM Hawking Channels: Per-Bit vs. Total Flux (W23-A8)")
ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.1)
ax2.grid(True, which="both", ls=":", alpha=0.4)

plt.tight_layout(pad=1.2)
plt.savefig(os.path.join(OUT_DIR, "fig28_w21_23_coupled_qnm_and_sm_greybody.png"), dpi=300)
plt.close()

# =============================================================================
# FIG 29: Continuous Stage-2 Extremal-Spin Echoes + Population Bayesian Stacking
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=300)

# Panel (a): W22 Fixed 3x3x3 vs W23 Continuous Stage-2 eps_OWA at a=0.98, 0.99 (W23-A2)
cfgs = [
    "ET-D\nIIb .98", "ET-D\nIIb .99",
    "CE\nIIb .98",   "CE\nIIb .99",
    "LISA\nIIb .98", "LISA\nIIb .99",
    "ET-D\nIII .98", "ET-D\nIII .99",
    "CE\nIII .98",   "CE\nIII .99",
    "LISA\nIII .98", "LISA\nIII .99",
]
eps_w22 = [0.1666, 0.1614, 0.1826, 0.1719, 0.2415, 0.1972, 0.1726, 0.1626, 0.2167, 0.1833, 0.2547, 0.2281]
eps_w23 = [0.3001, 0.2807, 0.3145, 0.3060, 0.3293, 0.3264, 0.2368, 0.1943, 0.2610, 0.2294, 0.2871, 0.2704]

x = np.arange(len(cfgs))
w = 0.38
ax1.axhline(0.25, color=GREEN, ls="--", lw=1.6, label=r"Target Threshold $\varepsilon_{\mathrm{OWA}} = 0.25$")
ax1.bar(x - w/2, eps_w22, width=w, color=SLATE, alpha=0.75, label="W22 Fixed 3x3x3 Zoom (1/12 PASS)")
ax1.bar(x + w/2, eps_w23, width=w, color=TEAL, label=r"W23 Continuous Stage-2 ($\beta=1$, 9/12 PASS)")

ax1.set_xticks(x)
ax1.set_xticklabels(cfgs, fontsize=6.8)
ax1.set_ylim(0.0, 0.38)
ax1.set_ylabel(r"Empirically Calibrated $\varepsilon_{\mathrm{OWA}}$")
ax1.set_title("(a) Extremal-Spin ($a=0.98, 0.99$) Continuous Echo Recovery (W23-A2)")
ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)
ax1.grid(axis="y", ls=":", alpha=0.5)

# Panel (b): Population-Stacked Hierarchical Bayesian Forecast (W23-A9)
nev_et = [1, 5, 10, 30, 100]
p5_et_joint = [4.0, 13.0, 27.8, 38.1, 57.2]
p5_et_echo  = [0.1, 4.9, 13.2, 25.0, 37.1]
p5_et_rd    = [1.4, 3.8, 22.3, 30.1, 51.8]

nev_lisa = [1, 3, 10, 20]
p5_lisa_joint = [27.4, 42.0, 83.2, 92.0]

ax2.semilogx(nev_et, p5_et_joint, "o-", color=NAVY, lw=2.2, ms=6.0, label="ET-D+CE Joint (All W22 Penalties ON)")
ax2.semilogx(nev_et, p5_et_rd,    "s--", color=AMBER, lw=1.6, ms=5.0, label="ET-D+CE Ringdown-Only")
ax2.semilogx(nev_et, p5_et_echo,  "^:", color=TEAL, lw=1.6, ms=5.0, label="ET-D+CE Echo-Only")
ax2.semilogx(nev_lisa, p5_lisa_joint, "D-", color=CRIMSON, lw=2.2, ms=6.0, label="LISA MBHB Joint (4 yr)")

ax2.axhline(85.6, color=GREEN, ls="-.", lw=1.6, label=r"Combined 2026--2040 ($\alpha=1$): 85.6% Occam")
ax2.axhline(77.0, color=SLATE, ls=":", lw=1.3, label=r"Adversarial Global Floor ($\alpha=1$): 77.0%")

ax2.annotate("Decisive $\\ln B \\geq 12.5$:\n7--11 ET+CE or 1--2 LISA",
             xy=(10, 27.8), xytext=(12, 6.5), fontsize=7.6, fontweight="bold", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.3", fc="#EEF4FB", ec=NAVY, lw=0.8),
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0))

ax2.set_xlabel(r"Number of High-SNR Events ($N_{\mathrm{ev}}$ or $N_{\mathrm{MBHB}}$)")
ax2.set_ylabel(r"Full-Occam 2D $5\sigma$ Discoverable Area $P(5\sigma)$ (%)")
ax2.set_ylim(-2, 102)
ax2.set_title("(b) 2026--2040 Population-Stacked Forecast (W23-A9)")
ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0)
ax2.grid(True, which="both", ls=":", alpha=0.4)

plt.tight_layout(pad=1.2)
plt.savefig(os.path.join(OUT_DIR, "fig29_w21_23_echo_opt_and_pop_bayes.png"), dpi=300)
plt.close()

print("Generated fig27, fig28, fig29 successfully.")
