"""
generate_plots.py
Generates 4 publication-quality diagnostic & summary figures for
Wave 24 Agent 7 (Bridge 4).
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gumbel_r

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

data = np.load("plot_data.npz")
with open("calibration_results.json") as fp:
    cal = json.load(fp)
with open("benchmark_12_configs.json") as fp:
    bench = json.load(fp)
with open("diagnostic_breakdown.json") as fp:
    ablation = json.load(fp)
with open("imr_injection_recovery.json") as fp:
    imr_sum = json.load(fp)


# -------------------------------------------------------------------------
# Fig 1: End-to-End Pure-Noise MC Calibration vs Gumbel beta=1 (N=1600)
# -------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
det_pairs = [("ETD", "ET-D"), ("CE", "CE"), ("LISA", "LISA")]
for ax, (dk, dn) in zip(axes, det_pairs):
    t_upg = np.sort(data[f"t_max_{dk}_upg"])
    n = len(t_upg)
    surv_emp = 1.0 - (np.arange(1, n + 1) - 0.5) / n
    grid = np.linspace(t_upg.min() - 0.3, t_upg.max() + 2.5, 300)

    c_u = cal[dn]["upgraded"]
    surv_b1 = 1.0 - gumbel_r.cdf(grid, loc=c_u["mu_beta1_mle"], scale=1.0)
    surv_free = 1.0 - gumbel_r.cdf(grid, loc=c_u["mu_free"], scale=c_u["beta_free"])

    ax.semilogy(t_upg, surv_emp, "o", ms=2.5, color="#1f77b4", alpha=0.65, label=f"MC empirical (N={n})")
    ax.semilogy(grid, surv_b1, "--", lw=1.8, color="#2ca02c",
                label=rf"Gumbel $\beta=1$ ($\mu$={c_u['mu_beta1_mle']:.2f})")
    ax.semilogy(grid, surv_free, "-", lw=1.8, color="#d62728",
                label=rf"Gumbel free ($\beta$={c_u['beta_free']:.2f}$\pm${c_u['beta_free_se']:.2f})")
    ax.set_title(f"{dn} (Upgraded Bank)\n" + rf"$\rho_{{5\sigma}}^{{\beta=1}}={c_u['rho_5sig_beta1']:.3f}$")
    ax.set_xlabel(r"$T_{\max} = \frac{1}{2}\,\max_\theta \rho^2(\theta)$")
    ax.set_ylim(3e-4, 1.2)
    ax.legend(loc="lower left", frameon=True)

axes[0].set_ylabel(r"Survival Probability $P(T_{\max} > T)$")
fig.suptitle("End-to-End Pure-Noise Stage-2 MC Calibration (Colored PSDs, Zero Analytical $N_{\\rm eff}$)", y=1.02)
plt.tight_layout()
plt.savefig("fig1_gumbel_calibration.png", bbox_inches="tight")
plt.close(fig)


# -------------------------------------------------------------------------
# Fig 2: 12-Config Extremal-Spin eps_OWA Benchmark (Baseline vs Upgraded)
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12.5, 4.8))
labels = [r["id"].replace("_", "\n") for r in bench]
x = np.arange(len(labels))
w = 0.36
eps_b = [r["eps_owa_base"] for r in bench]
eps_u = [r["eps_owa_upg"] for r in bench]

b1 = ax.bar(x - w / 2, eps_b, width=w, color="#8c96a0", edgecolor="k", lw=0.5,
            label="Baseline Single-Mode Stage-2 (6/12 PASS)")
b2 = ax.bar(x + w / 2, eps_u, width=w, color="#1f77b4", edgecolor="k", lw=0.5,
            label="Upgraded Multi-Harmonic + Dispersion Stage-2 (12/12 PASS)")
ax.axhline(0.25, color="#d62728", ls="--", lw=1.8, label=r"Pass Threshold $\epsilon_{\rm OWA} = 0.25$")
ax.axvline(5.5, color="#555555", ls=":", lw=1.2)
ax.text(2.5, 0.46, "Model IIb (Moderate-Q)", ha="center", fontweight="bold", color="#333")
ax.text(8.5, 0.46, "Model III (High-R Narrow Comb)", ha="center", fontweight="bold", color="#333")

for rect in b2:
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width() / 2, h + 0.008, f"{h:.2f}",
            ha="center", va="bottom", fontsize=7.5, color="#0d3b66")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel(r"$\epsilon_{\rm OWA} = (\rho_{\rm rec} - \rho_{5\sigma}^{\rm emp}) / \rho_{\rm opt}$")
ax.set_ylim(0, 0.50)
ax.set_title("Extremal-Spin ($a \\in \\{0.98, 0.99\\}$) 12-Config Benchmark: Baseline vs Upgraded Stage-2")
ax.legend(loc="lower left", frameon=True)
plt.tight_layout()
plt.savefig("fig2_eps_owa_12configs.png", bbox_inches="tight")
plt.close(fig)


# -------------------------------------------------------------------------
# Fig 3: Model III Diagnostic Ablation Waterfall
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10.5, 4.6))
m3_labels = [r["id"] for r in ablation]
y0 = [r["match_baseline"] for r in ablation]
y1 = [r["match_plus_bw"] for r in ablation]
y2 = [r["match_plus_disp"] for r in ablation]
y3 = [r["match_plus_dual33"] for r in ablation]

x = np.arange(len(m3_labels))
ax.plot(x, y0, "o-", lw=2, ms=7, color="#7f7f7f", label="0. Baseline single-mode (2,2), R=0.75, dphi=0")
ax.plot(x, y1, "s--", lw=2, ms=7, color="#d62728", label="1. + Comb BW match only (R=R_true, dphi=0)")
ax.plot(x, y2, "^-", lw=2, ms=7, color="#ff7f0e", label="2. + Phase dispersion dphi_n (2,2 only)")
ax.plot(x, y3, "D-", lw=2.2, ms=7, color="#2ca02c", label="3. + Dual-mode (2,2)+(3,3) stacking (Full)")

ax.set_xticks(x)
ax.set_xticklabels(m3_labels, rotation=12, fontsize=9)
ax.set_ylabel("Matched-Filter Overlap (Faithfulness)")
ax.set_ylim(0.15, 1.07)
ax.set_title("Narrow-Band Model III Diagnostic Ablation: Why Single-Mode Stage-2 Underperforms")
ax.legend(loc="lower left", frameon=True)
plt.tight_layout()
plt.savefig("fig3_model3_diagnostics.png", bbox_inches="tight")
plt.close(fig)


# -------------------------------------------------------------------------
# Fig 4: Time-Domain IMR + Echo Injection-Recovery (N_trials=80)
# -------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))

# Top-left: full IMR + echo waveform
ax = axes[0, 0]
t_ex = data["ex_t"]
ax.plot(t_ex, data["ex_h_tot"], lw=0.8, color="#1f77b4", label="IMR + echo")
ax.plot(t_ex, data["ex_h_echo"], lw=0.9, color="#d62728", alpha=0.8, label="Injected echo train")
ax.set_xlim(-0.08, 1.9)
ax.set_xlabel("Time since merger $t - t_0$ [s]")
ax.set_ylabel("Strain (norm.)")
ax.set_title("Example Time-Domain IMR + Echo")
ax.legend(loc="upper right")

# Top-middle: ringdown subtraction residual vs echo train
ax = axes[0, 1]
t_ec = data["ex_t_ec"]
ax.plot(t_ec, data["ex_rd_res"], lw=1.0, color="#ff7f0e", label="RD subtraction residual")
ax.set_xlim(0.025, 0.45)
ax.set_xlabel("Time since merger $t - t_0$ [s]")
ax.set_ylabel("Residual strain (norm.)")
rms_pct = imr_sum["mean_rd_res_rms_over_echo_peak"] * 100.0
ax.set_title(f"Imperfect RD Residual (RMS = {rms_pct:.1f}% of echo peak)")
ax.legend(loc="upper right")

# Histograms of recovered parameters
panels = [
    (axes[0, 2], data["rec_dt"], imr_sum["imperfect_ringdown_subtraction"]["Delta_t_echo_s"], r"$\Delta t_{\rm echo}$ [s]"),
    (axes[1, 0], data["rec_R"], imr_sum["imperfect_ringdown_subtraction"]["R_wall"], r"$R_{\rm wall}$"),
    (axes[1, 1], data["rec_M"], imr_sum["imperfect_ringdown_subtraction"]["M_f_Msun"], r"$M_f$ [$M_\odot$]"),
    (axes[1, 2], data["rec_a"], imr_sum["imperfect_ringdown_subtraction"]["a_f"], r"$a_f$"),
]
for ax, arr, stat, xlabel in panels:
    ax.hist(arr, bins=16, color="#1f77b4", alpha=0.72, edgecolor="white")
    ax.axvline(stat["true"], color="#2ca02c", ls="-", lw=2.0, label=f"True: {stat['true']:.4f}")
    ax.axvline(stat["mean_rec"], color="#d62728", ls="--", lw=1.8, label=f"Mean: {stat['mean_rec']:.4f}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Trials")
    ax.set_title(f"Bias: {stat['rel_bias_pct']:+.3f}% | RMSE: {stat['rmse']:.4f}")
    ax.legend(loc="upper right", fontsize=7.5)

fig.suptitle(
    f"Time-Domain IMR + Echo Injection-Recovery (N={imr_sum['n_trials']}, "
    f"RD SNR={imr_sum['rd_snr_true']:.0f}, Echo SNR={imr_sum['echo_snr_true']:.1f}, ET-D Colored Noise)",
    y=1.01,
)
plt.tight_layout()
plt.savefig("fig4_imr_injection_recovery.png", bbox_inches="tight")
plt.close(fig)
print("Generated all 4 figures successfully.")
