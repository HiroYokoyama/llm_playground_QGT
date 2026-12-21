import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE = "#183E76"
C_TEAL = "#1B7A78"
C_ORANGE = "#D96B27"
C_RED = "#B8292F"
C_PURPLE = "#6A3D9A"
C_GRAY = "#5A6570"

# =============================================================================
# FIG 13: Optimal-eps Bridge 2 BD (W14-A4) & Link-Matched Bridge 4 (W14-A8)
# =============================================================================
with open("/working_dir/c_bc050242e7966124/wave14_summary.json") as f:
    w14_a4 = json.load(f)
with open("/working_dir/c_8cc0c7a6525c8d65/wave14_agent8_strict_exp1.json") as f:
    w14_a8 = json.load(f)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

eps_keys = sorted(w14_a4["summary"].keys(), key=lambda s: float(s))
eps_vals = [float(k) for k in eps_keys]

def get_z(entry, pair_key):
    if pair_key in entry:
        d = entry[pair_key]
        for cand in ("z", "t", "t_stat", "welch_t", "z_score"):
            if cand in d:
                return float(d[cand])
    a, b = pair_key.split("_vs_")
    ma, sea = entry[a]["mean"], entry[a]["se"]
    mb, seb = entry[b]["mean"], entry[b]["se"]
    return (ma - mb) / np.sqrt(sea**2 + seb**2)

z_ds_mink = [get_z(w14_a4["summary"][k], "dS4_vs_mink") for k in eps_keys]
z_ds_kas  = [get_z(w14_a4["summary"][k], "dS4_vs_kasner") for k in eps_keys]
z_kas_mink = [get_z(w14_a4["summary"][k], "kasner_vs_mink") for k in eps_keys]

ax1.axhspan(-2, 2, color="#E8F5E9", alpha=0.6, label="Null band ($|z|<2$)")
ax1.axhline(3.0, color=C_GRAY, ls="--", lw=1.0, label=r"$3\sigma$ discovery threshold")
ax1.axhline(-3.0, color=C_GRAY, ls="--", lw=1.0)
ax1.plot(eps_vals, z_ds_mink, "o-", color=C_BLUE, lw=2.0, ms=5.5, label=r"$dS_4$ vs Minkowski")
ax1.plot(eps_vals, z_ds_kas, "s-", color=C_TEAL, lw=2.0, ms=5.5, label=r"$dS_4$ vs Kasner")
ax1.plot(eps_vals, z_kas_mink, "^--", color=C_ORANGE, lw=1.8, ms=5.5, label="Kasner vs Minkowski (null)")
ax1.axvline(0.040, color=C_RED, ls=":", lw=1.4)
ax1.annotate(r"Optimal $\epsilon=0.040$" + "\n" + r"$+10.04\sigma / +11.87\sigma$" + "\n" + r"null $-1.70\sigma$ (PASS)",
             xy=(0.040, 10.04), xytext=(0.062, 9.8),
             arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
             fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_RED, alpha=0.92))
ax1.set_xlabel(r"Smearing scale $\epsilon$")
ax1.set_ylabel(r"Welch separation $z$ ($\sigma$)")
ax1.set_title(r"(a) Wave 14 Agent 4: Optimal-$\epsilon$ 4D BD Curvature Recovery")
ax1.grid(True, alpha=0.25)
ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

best_by_metric = {}
for row in w14_a8["sig_rows"]:
    m = row["metric"]
    p_res = row.get("pt_res", row.get("pm_res", 1.0))
    if m not in best_by_metric or p_res < best_by_metric[m]["p_res"]:
        best_by_metric[m] = {
            "p_res": max(float(p_res), 1e-16),
            "r2_link": float(row.get("r2_link", 0.0)),
            "pair": row["pair"],
            "d_res": float(row.get("d_res", 0.0)),
        }

top_metrics = sorted(best_by_metric.items(), key=lambda kv: kv[1]["p_res"])[:8]
labels = [kv[0] for kv in top_metrics][::-1]
neglogp = [-np.log10(kv[1]["p_res"]) for kv in top_metrics][::-1]
r2s = [kv[1]["r2_link"] for kv in top_metrics][::-1]
colors = [C_TEAL if r2 < 0.15 else C_BLUE for r2 in r2s]

y_pos = np.arange(len(labels))
ax2.barh(y_pos, neglogp, color=colors, height=0.62, alpha=0.9)
ax2.axvline(-np.log10(0.0027), color=C_RED, ls="--", lw=1.2, label=r"$3\sigma$ ($p=2.7\times 10^{-3}$)")
for i, (val, r2) in enumerate(zip(neglogp, r2s)):
    ax2.text(val + 0.25, i, f"$R^2_{{\\mathrm{{link}}}}={r2:.3f}$", va="center", fontsize=7.6, color="#222222")
ax2.set_yticks(y_pos)
ax2.set_yticklabels(labels)
ax2.set_xlim(0, max(neglogp) * 1.35)
ax2.set_xlabel(r"Link-residualized significance $-\log_{10} p_{\mathrm{res}}$")
ax2.set_title(r"(b) Wave 14 Agent 8: Link-Matched Bridge 4 ($n_{\mathrm{links}}\approx 20.1$)")
ax2.grid(True, axis="x", alpha=0.25)
ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig13_wave14_bd_opt_eps_and_bridge4.png"))
plt.close()

# =============================================================================
# FIG 14: Kruskal-Compactified 4D Bounce (W14-A6) & Baby-Universe TN (W14-A9)
# =============================================================================
with open("/working_dir/c_345c70f98929c5ea/wave14_results.json") as f:
    w14_a6 = json.load(f)
with open("/working_dir/c_fcb37f0ec39a1fb0/wave14_agent9_part2_results.json") as f:
    w14_a9 = json.load(f)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

ms_runs = w14_a6["partD_mass_scaling"]["runs"]
M0_arr = [r["M_0"] for r in ms_runs]
rmin_arr = [r.get("r_min", r.get("r_min_global", np.nan)) for r in ms_runs]
Kmax_arr = [r.get("K_max", r.get("K_max_global", np.nan)) for r in ms_runs]

ax1_twin = ax1.twinx()
ax1_twin.spines["top"].set_visible(False)
l1 = ax1.plot(M0_arr, rmin_arr, "o-", color=C_BLUE, lw=2.0, ms=6, label=r"Universal core radius $r_{\min}$")
l2 = ax1_twin.plot(M0_arr, Kmax_arr, "s--", color=C_RED, lw=1.8, ms=5.5, label=r"Peak Kretschmann $K_{\max}$")
ax1.set_xlabel(r"Initial collapse mass $M_0$")
ax1.set_ylabel(r"Minimum radius $r_{\min}$", color=C_BLUE)
ax1_twin.set_ylabel(r"Peak Kretschmann $K_{\max}$", color=C_RED)
ax1.tick_params(axis="y", labelcolor=C_BLUE)
ax1_twin.tick_params(axis="y", labelcolor=C_RED)
ax1.set_ylim(0.95, 1.35)
ax1.set_title(r"(a) Wave 14 Agent 6: Kruskal-Compactified 4D MM Bounce")
ax1.grid(True, alpha=0.25)
ax1.text(0.04, 0.08,
         "Oscillating dS core (T->B->A->W->T)\n"
         "3-res conv (N=150,300,600):\n"
         "r_min: 0.076%, m_max: 0.009%, K_max: 0.132%",
         transform=ax1.transAxes, fontsize=7.5,
         bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C_BLUE, alpha=0.92))
lines = l1 + l2
ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, framealpha=0.9)

rows2 = w14_a9["tn2"]["rows_A"]
rows3 = w14_a9["tn3"]["rows_A"]
nr2 = [r["N_R"] for r in rows2]
sr2 = [r["S_R"] for r in rows2]
sh2 = [r["S_hor"] for r in rows2]
nr3 = [r["N_R"] for r in rows3]
sr3 = [r["S_R"] for r in rows3]
sh3 = [r["S_hor"] for r in rows3]

f2 = [x / max(nr2) for x in nr2]
f3 = [x / max(nr3) for x in nr3]

ax2.plot(f2, sr2, "o-", color=C_BLUE, lw=2.0, ms=5.5, label=r"$S(R)$ Radiation ($\chi=2$)")
ax2.plot(f2, sh2, "s--", color=C_TEAL, lw=1.8, ms=5.0, label=r"$S(R_{\mathrm{hor}})$ Horizon ($\chi=2$)")
ax2.plot(f3, sr3, "^-", color=C_ORANGE, lw=2.0, ms=5.5, label=r"$S(R)$ Radiation ($\chi=3$)")
ax2.plot(f3, sh3, "d--", color=C_PURPLE, lw=1.8, ms=5.0, label=r"$S(R_{\mathrm{hor}})$ Horizon ($\chi=3$)")
ax2.axhline(3.0, color=C_RED, ls=":", lw=1.3, label=r"Remnant Bekenstein bound ($\chi=2$: 3 bits)")
ax2.set_xlabel(r"Evaporation progress $N_R / N_{R,\max}$")
ax2.set_ylabel(r"Entanglement entropy (bits)")
ax2.set_title(r"(b) Wave 14 Agent 9: Baby-Universe Pinch-Off (100% PASS)")
ax2.grid(True, alpha=0.25)
ax2.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.4)
ax2.text(0.42, 0.08,
         "Total purity <= 6.66e-16\n"
         "Full-spacetime F_Petz = 1.000000\n"
         "Post-Page F_Petz >= 0.987 (chi=2), 0.979 (chi=3)",
         transform=ax2.transAxes, fontsize=7.3,
         bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C_TEAL, alpha=0.92))

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig14_wave14_kruskal_bounce_and_remnant.png"))
plt.close()

# =============================================================================
# FIG 15: Bridge 3B Universal No-Go (W13-A3/W14-A3) & F5-F7 PF Ori PDE (W14-A7)
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

# Panel (a): Strictly verified exact Bridge 3B bounds only
cats = [
    "Universal Im(F)\nHankel-J1 Sum Rule\n(Exact Thm.)",
    "128-Kernel\nDiscrete Floor\n(Wave 13 A3)",
    "Continuous\nGauss-tau K=5\n(Wave 14 A3)",
    "Ghost-Free Target\n(Ruled Out\nUniversally)"
]
vals = [0.50000, 0.3032, 0.18040, 0.0]
bcols_a = [C_BLUE, C_ORANGE, C_TEAL, C_RED]
x_k = np.arange(len(cats))
ax1.bar(x_k, vals, color=bcols_a, width=0.55, alpha=0.9)
ax1.axhline(0.3032, color=C_ORANGE, ls="--", lw=1.1, alpha=0.8)
for i, v in enumerate(vals):
    lbl = f"{v:.4f}" if v > 0 else "0 (NO-GO)"
    ax1.text(i, v + 0.015, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=bcols_a[i])
ax1.annotate("40.5% below discrete floor\n(1 LW pole; still > 0)",
             xy=(2, 0.18040), xytext=(1.55, 0.38),
             arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
             fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_TEAL, alpha=0.92))
ax1.set_xticks(x_k)
ax1.set_xticklabels(cats, fontsize=7.8)
ax1.set_ylim(0, 0.58)
ax1.set_ylabel(r"Negativity fraction $N_{\mathrm{neg}}$")
ax1.set_title(r"(a) Waves 13--14 Bridge 3B: Universal Positivity No-Go")
ax1.grid(True, axis="y", alpha=0.25)

# Panel (b): W14-A7 2D PDE Ori mass-inflation comparison (exact verified values)
logK = [np.log10(6.35e56), np.log10(2.36e18), np.log10(3.89e25), np.log10(9.76e28)]
x_m = np.arange(4)
bcols_b = [C_RED, C_TEAL, C_BLUE, C_PURPLE]
ax2.bar(x_m, logK, color=bcols_b, width=0.55, alpha=0.9)
for i, v in enumerate(logK):
    ax2.text(i, v + 1.2, f"$10^{{{v:.1f}}}$", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=bcols_b[i])
ax2.annotate(r"$>10^{38}\times$ suppression" + "\n" + r"($r_{\min}/r_- = 0.6819$, sweet spot)",
             xy=(1, logK[1]), xytext=(1.15, 42),
             arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
             fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_TEAL, alpha=0.92))
ax2.set_xticks(x_m)
ax2.set_xticklabels([r"$F_5^{\mathrm{DR}}$", r"$F_5^{\mathrm{PF}}$", r"$F_6^{\mathrm{PF}}$", r"$F_7^{\mathrm{PF}}$"], fontsize=9.0)
ax2.set_ylim(0, 65)
ax2.set_ylabel(r"Peak Kretschmann $\log_{10} K_{\max}$ (2D PDE)")
ax2.set_title(r"(b) Wave 14 Agent 7: Pole-Free Triple-Root Ori Stability")
ax2.grid(True, axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig15_wave14_bridge3b_and_f5pf_tradeoff.png"))
plt.close()

# =============================================================================
# FIG 16: 2026-2040 Falsifiability: Correlated CMB+LSS & Boltzmann Echoes (W14-A10)
# =============================================================================
with open("/working_dir/c_5faa9db46eb9148e/wave14_agent10_results.json") as f:
    w14_a10 = json.load(f)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

p1 = w14_a10["part1_cmb_lss"]
model_names = [k for k in p1.keys() if k != "Pure Starobinsky"]
z_uncorr, z_min, z_max, short_names = [], [], [], []
for k in model_names:
    grid = p1[k]["grid"]
    zs = [v["Z"] for v in grid.values()]
    zu = grid.get("rho_as=0.0,rho_r=0.0", {"Z": np.median(zs)})["Z"]
    z_uncorr.append(zu)
    z_min.append(min(zs))
    z_max.append(max(zs))
    short_names.append(k.replace("Log-RG ", "Log-RG\n").replace("Pade [1/1]", "Pade [1/1]"))

y_p = np.arange(len(model_names))
ax1.barh(y_p, z_uncorr, color=C_BLUE, height=0.52, alpha=0.88, label="Uncorrelated Fisher ($\\rho=0$)")
ax1.errorbar(z_uncorr, y_p,
             xerr=[np.array(z_uncorr) - np.array(z_min), np.array(z_max) - np.array(z_uncorr)],
             fmt="none", ecolor=C_ORANGE, elinewidth=2.2, capsize=4, label="Off-diag. correlation range")
ax1.axvline(3.0, color=C_TEAL, ls="--", lw=1.1, label=r"$3\sigma$ evidence")
ax1.axvline(5.0, color=C_RED, ls=":", lw=1.2, label=r"$5\sigma$ discovery")
ax1.set_yticks(y_p)
ax1.set_yticklabels(short_names, fontsize=8.0)
ax1.set_xlabel(r"Joint CMB-S4 + LiteBIRD + LSS significance $Z$ ($\sigma$)")
ax1.set_title("(a) Wave 14 Agent 10: Correlated CMB+LSS Discrimination")
ax1.grid(True, axis="x", alpha=0.25)
ax1.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.4)

p3 = w14_a10["part3_echo_snr"]
for det_key, col, mk, lbl in [
    ([k for k in p3.keys() if "LISA" in k][0], C_TEAL, "o-", "LISA (Boltzmann-damped)"),
    ([k for k in p3.keys() if "ET+CE" in k][0], C_BLUE, "s-", "ET+CE (Boltzmann-damped)"),
]:
    spins, r0_boltz, r0_const = [], [], []
    for sk, sv in sorted(p3[det_key].items(), key=lambda kv: float(kv[0].split("=")[1])):
        a_val = float(sk.split("=")[1])
        spins.append(a_val)
        r0_boltz.append(sv.get("R0_5sig_boltz", np.nan))
        r0_const.append(sv.get("R0_5sig_const", np.nan))
    sp_b = [s for s, r in zip(spins, r0_boltz) if r is not None and np.isfinite(r) and r <= 10.0]
    r_b  = [r for r in r0_boltz if r is not None and np.isfinite(r) and r <= 10.0]
    ax2.semilogy(sp_b, r_b, mk, color=col, lw=2.0, ms=5.5, label=lbl)
    ax2.semilogy(spins, r0_const, ":", color=col, lw=1.2, alpha=0.65, label=lbl.split(" ")[0] + " (const $R_0$)")

ax2.axhline(1.0, color=C_RED, ls="--", lw=1.3, label=r"Unitarity ceiling $R_0 = 1$")
ax2.fill_between([0, 0.98], 1.0, 12.0, color="#FFEBEE", alpha=0.45)
ax2.set_xlim(-0.02, 0.96)
ax2.set_ylim(0.004, 10.0)
ax2.set_xlabel(r"Black hole dimensionless spin $a/M$")
ax2.set_ylabel(r"Minimum $5\sigma$ reflectivity $R_0^{\min}$")
ax2.set_title("(b) Wave 14 Agent 10: Boltzmann-Damped GW Echoes")
ax2.grid(True, which="both", alpha=0.22)
ax2.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.2)
ax2.annotate("a/M=0.90 resonance:\nLISA R_0=0.030\nET+CE R_0=0.197",
             xy=(0.90, 0.030), xytext=(0.45, 0.012),
             arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
             fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_TEAL, alpha=0.92))

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig16_wave14_falsifiability_2026_2040.png"))
plt.close()

print("ALL_4_FIGURES_GENERATED_OK")
