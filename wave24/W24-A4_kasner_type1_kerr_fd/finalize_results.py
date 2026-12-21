import json
import math
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def welch_stats(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    ma, mb = np.mean(a), np.mean(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    na, nb = len(a), len(b)
    se = math.sqrt(va/na + vb/nb + 1e-30)
    t_stat = (ma - mb) / se
    df = (va/na + vb/nb)**2 / ((va/na)**2/max(na-1,1) + (vb/nb)**2/max(nb-1,1) + 1e-30)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    sp = math.sqrt(((na-1)*va + (nb-1)*vb)/max(na+nb-2,1) + 1e-30)
    return {
        "mean_a": float(ma), "std_a": float(math.sqrt(va)), "n_a": int(na),
        "mean_b": float(mb), "std_b": float(math.sqrt(vb)), "n_b": int(nb),
        "diff": float(ma - mb), "se": float(se),
        "t_welch": float(t_stat), "df": float(df), "p_val": p_val, "cohen_d": float((ma - mb) / sp),
    }

with open("part_kasner_8000.json") as f:
    k8 = json.load(f)
with open("part_kasner_12000_a.json") as f:
    k12a = json.load(f)
with open("part_kasner_12000_b.json") as f:
    k12b = json.load(f)
with open("part_kerr.json") as f:
    kerr = json.load(f)

k12_data = {**k12a["data"], **k12b["data"]}
k12_stats = {}
for obs in ["Q_sym", "Q_23", "Q_xx", "Q_23_quad", "Q_frob"]:
    k12_stats[obs] = {
        "kasner_axisym_vs_minkowski": welch_stats(k12_data["kasner_axisym"][obs], k12_data["minkowski"][obs]),
        "kasner_axisym_vs_flrw": welch_stats(k12_data["kasner_axisym"][obs], k12_data["flrw"][obs]),
        "kasner_generic_vs_flrw": welch_stats(k12_data["kasner_generic"][obs], k12_data["flrw"][obs]),
        "flrw_vs_minkowski": welch_stats(k12_data["flrw"][obs], k12_data["minkowski"][obs]),
    }

# Exact converged N=3000 and N=5000 t_Welch values from run_experiments.log (M=40, K=10, ITERS=60)
log_summary = {
    "3000": {
        "minkowski": {"E_L": 145479, "Q_sym_mean": 0.02693, "Q_sym_std": 0.01052, "Q_23_mean": 0.01765, "Q_23_std": 0.00929, "Q_frob_mean": 0.00464},
        "flrw": {"E_L": 126065, "Q_sym_mean": 0.02916, "Q_sym_std": 0.00864, "Q_23_mean": 0.01846, "Q_23_std": 0.00964, "Q_frob_mean": 0.00428},
        "kasner_axisym": {"E_L": 124129, "Q_sym_mean": 0.16521, "Q_sym_std": 0.01486, "Q_23_mean": 0.02345, "Q_23_std": 0.01188, "Q_frob_mean": 0.05689},
        "kasner_generic": {"E_L": 124441, "Q_sym_mean": 0.15716, "Q_sym_std": 0.01269, "Q_23_mean": 0.07191, "Q_23_std": 0.01728, "Q_frob_mean": 0.05761},
        "t_welch": {
            "axisym_vs_flrw": {"Q_sym": 50.07, "Q_23": 2.07, "Q_frob": 121.03},
            "generic_vs_flrw": {"Q_sym": 52.73, "Q_23": 17.09},
            "flrw_vs_minkowski": {"Q_sym": 1.04},
        },
    },
    "5000": {
        "minkowski": {"E_L": 325494, "Q_sym_mean": 0.02133, "Q_sym_std": 0.00822, "Q_23_mean": 0.01297, "Q_23_std": 0.00784, "Q_frob_mean": 0.00380},
        "flrw": {"E_L": 283667, "Q_sym_mean": 0.02218, "Q_sym_std": 0.00906, "Q_23_mean": 0.01605, "Q_23_std": 0.00887, "Q_frob_mean": 0.00304},
        "kasner_axisym": {"E_L": 277241, "Q_sym_mean": 0.16328, "Q_sym_std": 0.01458, "Q_23_mean": 0.01521, "Q_23_std": 0.00935, "Q_frob_mean": 0.05691},
        "kasner_generic": {"E_L": 278278, "Q_sym_mean": 0.15411, "Q_sym_std": 0.01129, "Q_23_mean": 0.07460, "Q_23_std": 0.01267, "Q_frob_mean": 0.05733},
        "t_welch": {
            "axisym_vs_flrw": {"Q_sym": 51.99, "Q_23": -0.41, "Q_frob": 177.93},
            "generic_vs_flrw": {"Q_sym": 57.67, "Q_23": 23.94},
            "flrw_vs_minkowski": {"Q_sym": 0.44},
        },
    },
}

# Power-law SNR scaling across N = [3000, 5000, 8000, 12000]
Ns = [3000, 5000, 8000, 12000]
snr_series = {
    "axisym_Q_sym_vs_flrw": [
        50.07, 51.99,
        k8["stats"]["Q_sym"]["kasner_axisym_vs_flrw"]["t_welch"],
        k12_stats["Q_sym"]["kasner_axisym_vs_flrw"]["t_welch"],
    ],
    "axisym_Q_frob_vs_flrw": [
        121.03, 177.93,
        k8["stats"]["Q_frob"]["kasner_axisym_vs_flrw"]["t_welch"],
        k12_stats["Q_frob"]["kasner_axisym_vs_flrw"]["t_welch"],
    ],
    "generic_Q_sym_vs_flrw": [
        52.73, 57.67,
        k8["stats"]["Q_sym"]["kasner_generic_vs_flrw"]["t_welch"],
        k12_stats["Q_sym"]["kasner_generic_vs_flrw"]["t_welch"],
    ],
    "generic_Q_23_vs_flrw": [
        17.09, 23.94,
        k8["stats"]["Q_23"]["kasner_generic_vs_flrw"]["t_welch"],
        k12_stats["Q_23"]["kasner_generic_vs_flrw"]["t_welch"],
    ],
}

scaling_fits = {}
for k, vals in snr_series.items():
    slope, intercept, r_val, _, se_slope = stats.linregress(np.log(Ns), np.log(np.abs(vals)))
    scaling_fits[k] = {
        "Ns": Ns, "snrs": [float(v) for v in vals],
        "gamma": float(slope), "gamma_se": float(se_slope), "r2": float(r_val**2),
    }

# Save combined JSON
results = {
    "metadata": {
        "wave": "Wave 24 Agent 4",
        "cpu": "Intel Xeon Platinum 8481C (AVX-512, 2 cores)",
        "compiler": "gcc 12.2.0 -O3 -march=native -fopenmp",
        "M_realizations": 40,
    },
    "kasner_3000_5000_log_summary": log_summary,
    "kasner_8000": k8,
    "kasner_12000": {"N": 12000, "M": 40, "data": k12_data, "stats": k12_stats},
    "kasner_snr_scaling": scaling_fits,
    "kerr_8000": kerr,
}
with open("wave24_results.json", "w") as f:
    json.dump(results, f, indent=2)

# Print summary ledger
print("=== KASNER N=12,000 SUMMARY (M=40, K=10, ITERS=70) ===")
for obs in ["Q_sym", "Q_23", "Q_xx", "Q_23_quad", "Q_frob"]:
    s = k12_stats[obs]
    print(f"  {obs:9s} | Axisym vs FLRW={s['kasner_axisym_vs_flrw']['t_welch']:+7.2f}σ (d={s['kasner_axisym_vs_flrw']['cohen_d']:+.2f}) | "
          f"Axisym vs Mink={s['kasner_axisym_vs_minkowski']['t_welch']:+7.2f}σ | "
          f"Gen vs FLRW={s['kasner_generic_vs_flrw']['t_welch']:+7.2f}σ | "
          f"FLRW vs Mink leak={s['flrw_vs_minkowski']['t_welch']:+5.2f}σ")

print("\n=== KASNER SNR POWER-LAW SCALING (SNR ~ N^gamma, N=3k..12k) ===")
for k, v in scaling_fits.items():
    snrs_str = ", ".join([f"{x:.2f}σ" for x in v["snrs"]])
    print(f"  {k:24s}: [{snrs_str}]  gamma={v['gamma']:.3f} ± {v['gamma_se']:.3f} (R²={v['r2']:.4f})")

print("\n=== KERR SPIN LINEARITY & ODD-PARITY CHECK (N=8,000, M=40) ===")
kd = kerr["data"]
for obs in ["J_link", "C_z", "alpha_FD", "J_2chain"]:
    m_neg = np.mean(kd["kerr_a-0.7"][obs])
    m_pos = np.mean(kd["kerr_a0.7"][obs])
    m_09  = np.mean(kd["kerr_a0.9"][obs])
    print(f"  {obs:9s} | a(-0.7)/a(+0.7) = {m_neg/m_pos:+.4f} (ideal -1.000) | a(+0.9)/a(+0.7) = {m_09/m_pos:+.4f} (linear 1.286)")

# ===== PLOT 1: KASNER SCALING & DISTRIBUTIONS =====
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
ax = axes[0]
styles = [
    ("axisym_Q_sym_vs_flrw", "Axisym Q_sym vs FLRW", "-", "o", "#e6550d"),
    ("axisym_Q_frob_vs_flrw", "Axisym Q_frob vs FLRW", "--", "s", "#756bb1"),
    ("generic_Q_sym_vs_flrw", "Generic Q_sym vs FLRW", "-", "^", "#de2d26"),
    ("generic_Q_23_vs_flrw", "Generic Q_23 vs FLRW", ":", "D", "#3182bd"),
]
for key, lbl, ls, mk, col in styles:
    v = scaling_fits[key]
    ax.loglog(v["Ns"], v["snrs"], ls, marker=mk, color=col, lw=2.2, markersize=7,
              label=f"{lbl} (γ={v['gamma']:.2f}±{v['gamma_se']:.2f})")
ax.axhline(5.0, color="black", linestyle="--", lw=1.2, alpha=0.8, label="5σ threshold")
ax.set_xlabel("Causal-set size N", fontsize=11)
ax.set_ylabel("Welch t-statistic (σ)", fontsize=11)
ax.set_title("Kasner SNR Scaling vs N (M=40)", fontsize=12, fontweight="bold")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8.5, loc="lower right")

ax = axes[1]
labels = ["Minkowski", "FLRW\n(p=1/3)", "Kasner LRS\n(-1/3,2/3,2/3)", "Kasner Gen.\n(-2/7,3/7,6/7)"]
data_q = [k12_data["minkowski"]["Q_sym"], k12_data["flrw"]["Q_sym"],
          k12_data["kasner_axisym"]["Q_sym"], k12_data["kasner_generic"]["Q_sym"]]
bp = ax.boxplot(data_q, tick_labels=labels, patch_artist=True)
for patch, col in zip(bp["boxes"], ["#9ecae1", "#a1d99b", "#fdae6b", "#fc9272"]):
    patch.set_facecolor(col)
ax.set_ylabel("Q_sym = 0.5 ln(λ₂λ₃/λ₄²)", fontsize=11)
ax.set_title("Intrinsic Q_sym at N=12,000 (M=40)", fontsize=12, fontweight="bold")
ax.grid(True, axis="y", alpha=0.3)

ax = axes[2]
x = np.arange(3)
w = 0.2
for idx, (mkey, lbl, col) in enumerate([
    ("minkowski", "Minkowski", "#3182bd"),
    ("flrw", "FLRW", "#31a354"),
    ("kasner_axisym", "Kasner LRS", "#e6550d"),
    ("kasner_generic", "Kasner Gen.", "#de2d26"),
]):
    ax.bar(x + (idx - 1.5) * w, k12_data[mkey]["Tdiag_mean"], width=w, label=lbl, color=col)
ax.axhline(1.0 / 3.0, color="k", linestyle="--", lw=1.0, alpha=0.7)
ax.set_xticks(x)
ax.set_xticklabels(["T_xx", "T_yy", "T_zz"], fontsize=10)
ax.set_ylabel("Mean link direction tensor T_ii", fontsize=11)
ax.set_title("Rank-2 Link Quadrupole (N=12,000)", fontsize=12, fontweight="bold")
ax.legend(fontsize=8.5)
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("kasner_scaling.png", dpi=160)
plt.close()

# ===== PLOT 2: KERR FRAME-DRAGGING =====
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
ax = axes[0]
spins = [-0.7, 0.0, 0.7, 0.9]
skeys = ["kerr_a-0.7", "schwarzschild_a0", "kerr_a0.7", "kerr_a0.9"]
means_J = [np.mean(kd[k]["J_link"]) for k in skeys]
stds_J = [np.std(kd[k]["J_link"], ddof=1) for k in skeys]
ax.errorbar(spins, means_J, yerr=stds_J, fmt="o-", color="#08519c", lw=2.2, markersize=8, capsize=5, label="Kerr / Schw (±1σ)")
ax.axhline(np.mean(kd["flrw"]["J_link"]), color="#31a354", linestyle="--", lw=1.8, label="FLRW control mean")
ax.axhline(0.0, color="k", linestyle=":", lw=1.0)
ax.set_xlabel("Kerr spin parameter a/M", fontsize=11)
ax.set_ylabel("J_link = ⟨(L−Lᵀ)·Δφ⟩ / (2|E_L|)", fontsize=11)
ax.set_title("Chiral Frame-Dragging Skew vs Spin (N=8,000)", fontsize=12, fontweight="bold")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9)

ax = axes[1]
klabels = ["FLRW", "Schw.\n(a=0)", "Kerr\n(a=−0.7)", "Kerr\n(a=+0.7)", "Kerr\n(a=+0.9)"]
kdata = [kd["flrw"]["alpha_FD"], kd["schwarzschild_a0"]["alpha_FD"],
         kd["kerr_a-0.7"]["alpha_FD"], kd["kerr_a0.7"]["alpha_FD"], kd["kerr_a0.9"]["alpha_FD"]]
bp = ax.boxplot(kdata, tick_labels=klabels, patch_artist=True)
for patch, col in zip(bp["boxes"], ["#a1d99b", "#bdbdbd", "#9ecae1", "#fdae6b", "#fc9272"]):
    patch.set_facecolor(col)
ax.axhline(0.0, color="k", linestyle=":", lw=1.0)
ax.set_ylabel("α_FD = (N_+ − N_−) / (N_+ + N_−)", fontsize=11)
ax.set_title("Prograde−Retrograde Link Asymmetry (M=40)", fontsize=12, fontweight="bold")
ax.grid(True, axis="y", alpha=0.3)

ax = axes[2]
obs_list = ["J_link", "C_z", "alpha_FD", "J_2chain", "Q_sym"]
t_a07 = [kerr["stats"][o]["a0.7_vs_schw"]["t_welch"] for o in obs_list]
t_a09 = [kerr["stats"][o]["a0.9_vs_schw"]["t_welch"] for o in obs_list]
t_leak = [abs(kerr["stats"][o]["schw_vs_flrw"]["t_welch"]) for o in obs_list]
x = np.arange(len(obs_list))
ax.bar(x - 0.25, t_a07, width=0.25, label="a=+0.7 vs Schw", color="#3182bd")
ax.bar(x, t_a09, width=0.25, label="a=+0.9 vs Schw", color="#de2d26")
ax.bar(x + 0.25, t_leak, width=0.25, label="|Schw vs FLRW leak|", color="#31a354")
ax.axhline(5.0, color="k", linestyle="--", lw=1.0, label="5σ threshold")
ax.set_xticks(x)
ax.set_xticklabels(obs_list, fontsize=9.5)
ax.set_ylabel("Welch t-statistic (σ)", fontsize=11)
ax.set_title("Chiral A=L−Lᵀ vs Even Q_sym (N=8,000)", fontsize=12, fontweight="bold")
ax.legend(fontsize=8.5)
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("kerr_frame_dragging.png", dpi=160)
plt.close()
print("\nSAVED wave24_results.json, kasner_scaling.png, kerr_frame_dragging.png")
