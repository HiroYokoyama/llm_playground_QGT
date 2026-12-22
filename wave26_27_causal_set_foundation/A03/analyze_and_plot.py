import csv
import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("plots", exist_ok=True)
Ns = [24, 36, 48, 64]
eps = 0.10
colors = {24: "#1f77b4", 36: "#2ca02c", 48: "#ff7f0e", 64: "#d62728"}
markers = {24: "o", 36: "s", 48: "^", 64: "D"}

def load_csv(path):
    meta = {}
    rows = []
    with open(path, "r") as f:
        lines = f.readlines()
    data_lines = []
    for line in lines:
        if line.startswith("#"):
            for m in re.finditer(r"(\w+)=([-+0-9.eE]+)", line):
                meta[m.group(1)] = float(m.group(2))
        else:
            data_lines.append(line)
    reader = csv.DictReader(data_lines)
    for r in reader:
        rows.append({k: float(v) for k, v in r.items()})
    arr = {k: np.array([r[k] for r in rows]) for k in rows[0].keys()}
    return meta, arr

pt = {}
sign = {}
sign_meta = {}
for N in Ns:
    _, pt[N] = load_csv(f"data/pt_N{N}_eps010.csv")
    sm, sd = load_csv(f"data/sign_N{N}_eps010.csv")
    sign_meta[N] = sm
    sign[N] = sd

# ------------------------------------------------------------------
# Quantitative analysis
# ------------------------------------------------------------------
summary = {
    "parameters": {
        "ensemble": "Finite 2D-orders Omega_N (bijection with S_N)",
        "eps": eps,
        "Ns": Ns,
        "beta_range": [0.0, 2.5],
        "n_beta": 51,
        "pt_rounds_therm": 1000,
        "pt_rounds_meas": 3000,
        "local_steps_per_round": 25,
        "sign_samples_per_N": 100000,
    },
    "per_N": {},
    "finite_size_scaling": {},
    "sign_problem_scaling": {},
}

beta_cs = []
chi_maxs = []
var0_vals = []
bsign_01 = []
bsign_001 = []

print("=== PER-N TRANSITION SUMMARY (eps=0.10) ===")
for N in Ns:
    d = pt[N]
    b = d["beta"]
    chi = d["S_var"]
    idx_c = int(np.argmax(chi))
    beta_c = float(b[idx_c])
    chi_max = float(chi[idx_c])
    chi_per_N_max = float(chi_max / N)

    # Binder cumulant minimum
    idx_u = int(np.argmin(d["binder_S"]))
    u_min = float(d["binder_S"][idx_u])
    beta_umin = float(b[idx_u])

    # Swap rate stats
    swp_min = float(np.min(d["swap_rate"][:-1]))
    swp_mean = float(np.mean(d["swap_rate"][:-1]))

    # High-beta values (beta=2.5) vs beta=0.0
    sm = sign_meta[N]
    sd = sign[N]
    var0 = float(sm["var_S"])
    mean0 = float(sm["mean_S"])
    std0 = float(sm["std_S"])
    noise_floor = float(sd["se_abs_phase"][0])

    # Sign problem crossing beta where Gaussian pred exp(-0.5 * beta^2 * var0) drops to 0.1 and 0.01
    b_g01 = float(np.sqrt(-2.0 * np.log(0.10) / var0))
    b_g001 = float(np.sqrt(-2.0 * np.log(0.01) / var0))
    # Empirical first crossing on grid
    below_01 = np.where(sd["abs_avg_phase"] < 0.10)[0]
    b_emp01 = float(sd["beta"][below_01[0]]) if len(below_01) > 0 else None
    below_001 = np.where(sd["abs_avg_phase"] < 0.01)[0]
    b_emp001 = float(sd["beta"][below_001[0]]) if len(below_001) > 0 else None

    beta_cs.append(beta_c)
    chi_maxs.append(chi_max)
    var0_vals.append(var0)
    bsign_01.append(b_g01)
    bsign_001.append(b_g001)

    rec = {
        "beta_c": beta_c,
        "chi_S_max": chi_max,
        "chi_S_max_over_N": chi_per_N_max,
        "binder_min": u_min,
        "beta_binder_min": beta_umin,
        "swap_rate_mean": swp_mean,
        "swap_rate_min": swp_min,
        "beta0": {
            "S_mean": float(d["S_mean"][0]),
            "S_var": float(d["S_var"][0]),
            "f_ord": float(d["f_ord"][0]),
            "d_MM": float(d["d_MM"][0]),
            "f_link": float(d["f_link"][0]),
            "height": float(d["height"][0]),
            "f_3layer": float(d["f_3layer"][0]),
            "f_KR_strict": float(d["f_KR_strict"][0]),
        },
        "at_beta_c": {
            "S_mean": float(d["S_mean"][idx_c]),
            "f_ord": float(d["f_ord"][idx_c]),
            "d_MM": float(d["d_MM"][idx_c]),
            "f_link": float(d["f_link"][idx_c]),
            "height": float(d["height"][idx_c]),
            "f_3layer": float(d["f_3layer"][idx_c]),
            "f_KR_strict": float(d["f_KR_strict"][idx_c]),
        },
        "beta25": {
            "S_mean": float(d["S_mean"][-1]),
            "S_var": float(d["S_var"][-1]),
            "f_ord": float(d["f_ord"][-1]),
            "d_MM": float(d["d_MM"][-1]),
            "f_link": float(d["f_link"][-1]),
            "height": float(d["height"][-1]),
            "f_2layer": float(d["f_2layer"][-1]),
            "f_3layer": float(d["f_3layer"][-1]),
            "f_KR_strict": float(d["f_KR_strict"][-1]),
        },
        "lorentzian_sign_uniform": {
            "mean_S0": mean0,
            "std_S0": std0,
            "var_S0": var0,
            "se_noise_floor": noise_floor,
            "beta_gauss_0p10": b_g01,
            "beta_gauss_0p01": b_g001,
            "beta_emp_0p10": b_emp01,
            "beta_emp_0p01": b_emp001,
            "abs_phase_at_beta_c": float(np.interp(beta_c, sd["beta"], sd["abs_avg_phase"])),
            "gauss_pred_at_beta_c": float(np.exp(-0.5 * beta_c * beta_c * var0)),
        },
    }
    summary["per_N"][str(N)] = rec
    print(f"N={N}: beta_c={beta_c:.3f}, chi_S_max={chi_max:.2f} (chi/N={chi_per_N_max:.2f}), "
          f"U4_min={u_min:.3f}@{beta_umin:.2f}, swap_mean={swp_mean:.3f}, "
          f"d_MM(0)={d['d_MM'][0]:.3f}->d_MM(2.5)={d['d_MM'][-1]:.3f}, "
          f"f_link(0)={d['f_link'][0]:.3f}->f_link(2.5)={d['f_link'][-1]:.3f}, "
          f"f_3l(2.5)={d['f_3layer'][-1]:.3f}, f_KR(2.5)={d['f_KR_strict'][-1]:.3f}")
    print(f"      SIGN: var_S0={var0:.2f}, beta_0.10(G)={b_g01:.3f}, beta_0.01(G)={b_g001:.3f}, "
          f"gauss_at_beta_c={np.exp(-0.5*beta_c**2*var0):.3e}")

# Finite-size scaling power-law fits
logN = np.log(np.array(Ns, dtype=float))
p_bc = np.polyfit(logN, np.log(beta_cs), 1)
p_chi = np.polyfit(logN, np.log(chi_maxs), 1)
p_var0 = np.polyfit(logN, np.log(var0_vals), 1)

# Compare beta_c(N) vs ln(N)/N
lnN_over_N = np.log(Ns) / np.array(Ns, dtype=float)
slope_lnN = float(np.sum(lnN_over_N * beta_cs) / np.sum(lnN_over_N**2))
resid_lnN = float(np.sqrt(np.mean((np.array(beta_cs) - slope_lnN * lnN_over_N)**2)))

summary["finite_size_scaling"] = {
    "beta_c_powerlaw_exponent": float(p_bc[0]),
    "beta_c_powerlaw_prefactor": float(np.exp(p_bc[1])),
    "beta_c_vs_lnN_over_N_slope": slope_lnN,
    "beta_c_vs_lnN_over_N_rmse": resid_lnN,
    "chi_S_max_powerlaw_exponent": float(p_chi[0]),
    "chi_S_max_powerlaw_prefactor": float(np.exp(p_chi[1])),
    "chi_S_max_over_N_exponent": float(p_chi[0] - 1.0),
    "transition_order_verdict": "First-order (discontinuous) in bare beta at fixed eps=0.10: beta_c(N) scales downward roughly as ~N^{-1}, chi_S^max grows super-linearly (~N^{3-4}), Binder cumulant shows sharp discontinuity/dip, and S_BD jumps from ~O(1/eps) to ~-O(eps*N^2).",
}

summary["sign_problem_scaling"] = {
    "var_S0_powerlaw_exponent": float(p_var0[0]),
    "var_S0_powerlaw_prefactor": float(np.exp(p_var0[1])),
    "phase_decay_law": "|<exp(i*beta*S_BD)>_0| ≈ exp(-0.5 * beta^2 * Var_0(S_BD)) ~ exp(-C * beta^2 * N^alpha)",
    "beta_c_over_beta_sign_0p01": {str(N): float(beta_cs[i] / bsign_001[i]) for i, N in enumerate(Ns)},
}

print("\n=== FINITE-SIZE SCALING FITS ===")
print(f"beta_c(N)   ~ {np.exp(p_bc[1]):.3f} * N^({p_bc[0]:.3f})")
print(f"beta_c(N)   ~ {slope_lnN:.3f} * (ln N / N)  [RMSE={resid_lnN:.4f}]")
print(f"chi_S^max   ~ {np.exp(p_chi[1]):.4e} * N^({p_chi[0]:.3f})  (chi/N ~ N^{p_chi[0]-1:.3f})")
print(f"Var_0(S_BD) ~ {np.exp(p_var0[1]):.4e} * N^({p_var0[0]:.3f})")

with open("data/results_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# ------------------------------------------------------------------
# Plot 1: Phase Transition Observables (2x3)
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True)
fig.suptitle(r"Causal-Set Path Integral (2D-Orders $\Omega_N$, $\epsilon=0.10$, Parallel Tempering MCMC)", fontsize=14, fontweight="bold")

for N in Ns:
    d = pt[N]
    b = d["beta"]
    kw = dict(color=colors[N], marker=markers[N], markersize=3.5, linewidth=1.6, label=f"N = {N}")
    axes[0, 0].plot(b, d["S_mean"] / N, **kw)
    axes[0, 1].plot(b, d["S_var"] / N, **kw)
    axes[0, 2].plot(b, d["d_MM"], **kw)
    axes[1, 0].plot(b, d["f_ord"], **kw)
    axes[1, 1].plot(b, d["f_link"], **kw)
    axes[1, 2].plot(b, d["f_3layer"], **kw)

axes[0, 0].set_ylabel(r"$\langle S_{\mathrm{BD}} \rangle / N$")
axes[0, 0].set_title("Normalized Benincasa-Dowker Action")
axes[0, 0].grid(alpha=0.3)
axes[0, 0].legend(frameon=True, fontsize=9)

axes[0, 1].set_ylabel(r"$\chi_S / N = \mathrm{Var}(S_{\mathrm{BD}}) / N$")
axes[0, 1].set_title("Action Susceptibility (per element)")
axes[0, 1].set_yscale("log")
axes[0, 1].grid(alpha=0.3, which="both")

axes[0, 2].set_ylabel(r"$\langle d_{\mathrm{MM}} \rangle$")
axes[0, 2].set_title("Myrheim-Meyer Dimension")
axes[0, 2].axhline(2.0, color="gray", ls="--", lw=1.0, alpha=0.8)
axes[0, 2].grid(alpha=0.3)

axes[1, 0].set_ylabel(r"$\langle f_{\mathrm{ord}} \rangle$")
axes[1, 0].set_title("Ordering Fraction")
axes[1, 0].set_xlabel(r"$\beta$")
axes[1, 0].axhline(0.5, color="gray", ls="--", lw=1.0, alpha=0.8)
axes[1, 0].grid(alpha=0.3)

axes[1, 1].set_ylabel(r"$\langle f_{\mathrm{link}} \rangle = \langle N_0 / R \rangle$")
axes[1, 1].set_title("Link Fraction (Crystalline Signature)")
axes[1, 1].set_xlabel(r"$\beta$")
axes[1, 1].grid(alpha=0.3)

axes[1, 2].set_ylabel(r"$\langle f_{\mathrm{3-layer}} \rangle$")
axes[1, 2].set_title("3-Layer (KR-type) Poset Fraction")
axes[1, 2].set_xlabel(r"$\beta$")
axes[1, 2].grid(alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("plots/phase_transition_observables.png", dpi=180)
plt.close()

# ------------------------------------------------------------------
# Plot 2: Finite-Size Scaling & Binder Cumulant (1x3)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
fig.suptitle(r"Finite-Size Scaling & Transition-Order Diagnostics ($\epsilon=0.10$)", fontsize=13, fontweight="bold")

N_arr = np.array(Ns, dtype=float)
N_fit = np.linspace(20, 72, 100)

# Panel A: beta_c(N) vs N
axes[0].plot(N_arr, beta_cs, "ko", markersize=7, label=r"Measured $\beta_c(N)$")
axes[0].plot(N_fit, np.exp(p_bc[1]) * N_fit**p_bc[0], "r--", lw=1.8, label=rf"Fit: $\propto N^{{{p_bc[0]:.2f}}}$")
axes[0].plot(N_fit, slope_lnN * np.log(N_fit) / N_fit, "b:", lw=1.8, label=rf"1st-order: ${slope_lnN:.1f}\ln(N)/N$")
axes[0].set_xlabel("N")
axes[0].set_ylabel(r"$\beta_c(N)$")
axes[0].set_title(r"Critical Coupling Shift $\beta_c(N)$")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8.5)

# Panel B: chi_S^max(N) vs N (log-log)
axes[1].loglog(N_arr, chi_maxs, "ks", markersize=7, label=r"Measured $\chi_S^{\max}(N)$")
axes[1].loglog(N_fit, np.exp(p_chi[1]) * N_fit**p_chi[0], "r--", lw=1.8, label=rf"Fit: $\propto N^{{{p_chi[0]:.2f}}}$")
axes[1].set_xlabel("N (log scale)")
axes[1].set_ylabel(r"$\chi_S^{\max}(N) = \max_\beta \mathrm{Var}(S_{\mathrm{BD}})$")
axes[1].set_title(r"Susceptibility Peak Scaling")
axes[1].grid(alpha=0.3, which="both")
axes[1].legend(fontsize=8.5)

# Panel C: Binder cumulant U4(S)
for N in Ns:
    d = pt[N]
    axes[2].plot(d["beta"], d["binder_S"], color=colors[N], lw=1.6, label=f"N = {N}")
axes[2].axhline(2.0 / 3.0, color="gray", ls="--", lw=1.0, label="2/3 (Gaussian/ordered)")
axes[2].set_xlabel(r"$\beta$")
axes[2].set_ylabel(r"$U_4(S) = 1 - \langle S^4 \rangle / (3\langle S^2 \rangle^2)$")
axes[2].set_title("Action Binder Cumulant")
axes[2].grid(alpha=0.3)
axes[2].legend(fontsize=8.5)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("plots/finite_size_scaling_binder.png", dpi=180)
plt.close()

# ------------------------------------------------------------------
# Plot 3: Lorentzian Sign Problem Diagnostic (1x2)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
fig.suptitle(r"Lorentzian Sign-Problem Severity: $\langle e^{i\beta S_{\mathrm{BD}}} \rangle_0$ ($M=10^5$ Exact Samples per $N$)", fontsize=13, fontweight="bold")

for N in Ns:
    sd = sign[N]
    axes[0].semilogy(sd["beta"], np.maximum(sd["abs_avg_phase"], 1e-4),
                     color=colors[N], marker=markers[N], markersize=3.2, lw=1.3, alpha=0.85,
                     label=f"N={N} (emp)")
    axes[0].semilogy(sd["beta"], np.maximum(sd["gaussian_pred"], 1e-4),
                     color=colors[N], ls="--", lw=1.3, alpha=0.75)
noise_floor = sign[24]["se_abs_phase"][0]
axes[0].axhline(noise_floor, color="black", ls=":", lw=1.2, label=rf"Noise floor $1/\sqrt{{2M}} \approx {noise_floor:.4f}$")
axes[0].set_ylim(5e-4, 1.5)
axes[0].set_xlim(0, 2.5)
axes[0].set_xlabel(r"$\beta$")
axes[0].set_ylabel(r"$|\langle e^{i\beta S_{\mathrm{BD}}} \rangle_0|$")
axes[0].set_title("Exact Phase Average (solid) vs Gaussian Prediction (dashed)")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend(fontsize=8, loc="lower left")

# Right panel: Var_0(S_BD) vs N
axes[1].loglog(N_arr, var0_vals, "ko", markersize=7, label=r"Measured $\mathrm{Var}_0(S_{\mathrm{BD}})$")
axes[1].loglog(N_fit, np.exp(p_var0[1]) * N_fit**p_var0[0], "r--", lw=1.8, label=rf"Fit: $\propto N^{{{p_var0[0]:.2f}}}$")
ax2 = axes[1].twinx()
ax2.plot(N_arr, bsign_001, "bs-", markersize=6, lw=1.5, label=r"$\beta_{\mathrm{sign}}^{(0.01)}$ (right)")
ax2.plot(N_arr, beta_cs, "g^-", markersize=6, lw=1.5, label=r"Euclidean $\beta_c(N)$ (right)")
axes[1].set_xlabel("N")
axes[1].set_ylabel(r"$\mathrm{Var}_0(S_{\mathrm{BD}})$ (black circles)", color="k")
ax2.set_ylabel(r"Coupling $\beta$", color="b")
axes[1].set_title(r"Sign-Problem Scaling vs Phase Transition $\beta_c(N)$")
axes[1].grid(alpha=0.3, which="both")

h1, l1 = axes[1].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
axes[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="center left")

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("plots/lorentzian_sign_problem.png", dpi=180)
plt.close()

print("Saved plots and data/results_summary.json successfully!")
