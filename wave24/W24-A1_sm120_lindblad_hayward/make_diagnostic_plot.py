"""
Wave 24 Agent 1 - Script 3:
Generate clean 3-panel publication-grade diagnostic plot summarizing:
  Panel A: Exact Holographic Code Reconstruction Fidelity F_rec(p) & Coherent Info I_c(p)
           across N=4,5,6 qubits and N=4,5 qutrits, highlighting p_crit in [0.082, 0.147]
           and SM120 local rate (0.0213).
  Panel B: Model (a) Local Monogamous vs Model (b) Global Collective F_rec at M=1 M_P
           for g_eff in {2, 10, 40, 120}.
  Panel C: Hayward (l=1 M_P) vs Schwarzschild (l=0) SM120 Flux * t_scr
           showing exact near-extremal cooling rescue window [1.299, 1.503-1.785] M_P
           and universal local per-bit pass across all M.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    with open("/working_dir/c_49fb33758285981b/holographic_lindblad_results.json") as f:
        holo = json.load(f)
    with open("/working_dir/c_49fb33758285981b/hayward_greybody_results.json") as f:
        hay = json.load(f)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "figure.dpi": 180,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

    # ---- Panel A: Exact Holographic Code F_rec(p) ----
    ax = axes[0]
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    for c, col in zip(holo["codes"], colors):
        label = f"{c['name']} ($p_{{c}}$={c['p_crit_local_Ic0']:.3f})"
        ax.plot(c["p_grid"], c["F_rec_local"], label=label, color=col, lw=2.0)

    ax.axvspan(0.082, 0.147, color="gold", alpha=0.22, label="Wave 22–23 $p_{\\rm crit} \\in [0.082, 0.147]$")
    ax.axvline(0.0213, color="navy", ls="--", lw=1.4, label="SM120 local (0.0213)")
    ax.axvline(0.2678, color="crimson", ls=":", lw=1.6, label="SM120 global (0.2678)")
    ax.set_xlabel("Local per-site depolarizing probability $p$")
    ax.set_ylabel("Petz reconstruction fidelity $F_{\\rm rec}$")
    ax.set_title("A. Finite-Size Holographic Code Reconstruction")
    ax.set_xlim(0.0, 0.40)
    ax.set_ylim(0.40, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=7.2)

    # ---- Panel B: Local vs Global Coupling at M = 1 M_P ----
    ax = axes[1]
    mc = holo["model_comparison_schwarzschild"]
    g_vals = [str(r["g_eff"]) for r in mc]
    f_loc = [r["F_rec_local_1MP"] for r in mc]
    f_glob = [r["F_rec_global_1MP"] for r in mc]
    x = np.arange(len(g_vals))
    w = 0.36
    b1 = ax.bar(x - w/2, f_loc, width=w, color="#1f77b4", edgecolor="black", lw=0.7,
                label="Model (a): Local monogamous ($\\Gamma_{\\rm tot}/S_{\\rm BH}$)")
    b2 = ax.bar(x + w/2, f_glob, width=w, color="#d62728", edgecolor="black", lw=0.7,
                label="Model (b): Global collective ($\\Gamma_{\\rm tot}$)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"$g_{{\\rm eff}}={g}$" for g in g_vals])
    ax.set_ylabel("Petz fidelity $F_{\\rm rec}$ at $M = 1\\,M_P$ ([[5,1,3]])")
    ax.set_title("B. Coupling Model Comparison ($M = 1\\,M_P$)")
    ax.set_ylim(0.55, 1.08)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=7.5)

    # ---- Panel C: Hayward Cooling Rescue vs Schwarzschild ----
    ax = axes[2]
    h_M = [r["M"] for r in hay["hayward_scan"]]
    h_G = [r["Gamma_tscr_global"] for r in hay["hayward_scan"]]
    h_L = [r["Gamma_tscr_local_per_bit"] for r in hay["hayward_scan"]]
    s_M = [r["M"] for r in hay["schwarzschild_scan"]]
    s_G = [r["Gamma_tscr_global"] for r in hay["schwarzschild_scan"]]
    s_L = [r["Gamma_tscr_local_per_bit"] for r in hay["schwarzschild_scan"]]

    ax.plot(h_M, h_G, "o-", color="#d62728", lw=2.0, ms=4, label="Hayward global $\\Gamma_{\\rm SM120} t_{\\rm scr}$")
    ax.plot(s_M, s_G, "--", color="#8c1515", lw=1.6, label="Schwarzschild global $\\Gamma_{\\rm SM120} t_{\\rm scr}$")
    ax.plot(h_M, h_L, "s-", color="#1f77b4", lw=2.0, ms=4, label="Hayward local $/S_{\\rm BH}$")
    ax.plot(s_M, s_L, ":", color="#0b3c5d", lw=1.8, label="Schwarzschild local $/S_{\\rm BH}$")

    ax.axhspan(0.082, 0.147, color="gold", alpha=0.22, label="$p_{\\rm crit} \\in [0.082, 0.147]$")
    ax.axvline(hay["M_min_hayward"], color="black", ls="-.", lw=1.2,
               label=f"$M_{{\\rm min}}={hay['M_min_hayward']:.3f}\\,M_P$")
    ax.axvspan(hay["M_min_hayward"], 1.5033, color="lightgreen", alpha=0.28,
               label="Global rescue ($p_c=0.082$)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, 100.0)
    ax.set_ylim(1e-5, 3.0)
    ax.set_xlabel("Black hole mass $M / M_P$")
    ax.set_ylabel("Dimensionless flux per scrambling time")
    ax.set_title("C. Hayward ($l=1\\,M_P$) Near-Extremal Cooling Rescue")
    ax.grid(which="both", alpha=0.2)
    ax.legend(loc="lower right", frameon=True, fontsize=6.9)

    fig.suptitle("Wave 24 Bridge 3: Microscopic Lindblad Coupling & Hayward SM120 Cooling Rescue",
                 fontsize=13, fontweight="bold")
    out_png = "/working_dir/c_49fb33758285981b/wave24_bridge3_diagnostics.png"
    fig.savefig(out_png, bbox_inches="tight")
    print(f"Saved {out_png}")

if __name__ == "__main__":
    main()
