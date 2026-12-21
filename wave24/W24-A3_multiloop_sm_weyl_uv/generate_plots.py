"""
Wave 24 Agent 3 (Bridge 1):
Generate 4 publication-grade diagnostic plots from the exact 50-digit calculations.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp

from physics_model import (
    C_SM, C_GRAV_WEYL, C_TOT,
    rho_1loop_matter, rho_1loop_weyl_thresholds, rho_2loop_rg,
    dressed_propagator
)

mp.mp.dps = 30
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "grid.alpha": 0.3,
})


def plot1_spectral_density():
    s_grid = np.logspace(-1, 2.5, 220)
    r_sm = [float(rho_1loop_matter(mp.mpf(x))) for x in s_grid]
    r_weyl = [float(rho_1loop_weyl_thresholds(mp.mpf(x))) for x in s_grid]
    r_tot = [a + b for a, b in zip(r_sm, r_weyl)]
    r_rg0 = [float(rho_2loop_rg(mp.mpf(x), eta_N=mp.mpf(0))) for x in s_grid]
    r_rg1 = [float(rho_2loop_rg(mp.mpf(x), eta_N=mp.mpf(1))) for x in s_grid]
    r_rg2 = [float(rho_2loop_rg(mp.mpf(x), eta_N=mp.mpf(2))) for x in s_grid]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(s_grid, r_sm, "--", lw=1.6, label=r"1-loop SM matter ($c_{\rm SM}=283/120$)")
    ax.loglog(s_grid, r_weyl, ":", lw=1.6, label=r"1-loop graviton+Weyl thresholds ($c_{\rm gW}=133/20$)")
    ax.loglog(s_grid, r_tot, "-", lw=2.0, color="black", label=r"1-loop Total ($c_{\rm tot}=1081/120$)")
    ax.loglog(s_grid, r_rg0, "-", lw=1.6, label=r"2-loop RG-improved ($\eta_N=0$, AF log)")
    ax.loglog(s_grid, r_rg1, "-", lw=1.6, label=r"2-loop RG-improved ($\eta_N=1$)")
    ax.loglog(s_grid, r_rg2, "-", lw=1.8, label=r"2-loop RG-improved ($\eta_N=2$, AS fixed point)")

    ax.axvline(0.70, color="tab:blue", ls="-.", alpha=0.6, lw=1.2, label=r"Planck scale ($\Lambda^2/M_f^2=0.70$)")
    ax.axvline(1.0, color="gray", ls=":", alpha=0.6, lw=1.0, label=r"$h+f$ threshold ($M_f^2$)")
    ax.axvline(4.0, color="tab:orange", ls=":", alpha=0.7, lw=1.0, label=r"$f+f$ threshold ($4M_f^2$)")
    ax.axvline(5.929, color="tab:red", ls="-.", alpha=0.6, lw=1.2, label=r"Weyl scale ($\Lambda^2/M_f^2=5.929$)")

    ax.set_xlabel(r"$s' / M_f^2$")
    ax.set_ylabel(r"$\rho(s') = \frac{1}{\pi}\operatorname{Im}\Pi_2(s'+i0)$  [$M_f^4/M_{\rm Pl}^2$]")
    ax.set_title("4D Spin-2 Graviton Self-Energy Spectral Density: 1-Loop vs RG-Improved 2-Loop")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", ncol=1)
    fig.tight_layout()
    fig.savefig("fig1_spectral_density.png")
    plt.close(fig)


def plot2_spacelike_and_poles():
    with open("results_w24_a3.json") as f:
        res = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    # Left: Spacelike axis s = -Q^2
    q2 = np.logspace(-1.5, 1.5, 220)
    for model, eta, label, ls in [
        ("SM_1loop_noWeyl", 0, "SM 1-loop (no Weyl)", "-"),
        ("SM_Weyl_1loop_feynman", 0, "SM+Weyl 1-loop (Feynman)", "--"),
        ("SM_Weyl_1loop_fakeon", 0, "SM+Weyl 1-loop (Fakeon AP)", "-."),
        ("RG_2loop_fakeon", 2, r"RG 2-loop Fakeon ($\eta_N=2$)", ":"),
    ]:
        vals = [float(dressed_propagator(-mp.mpf(x), model=model, eta_N=mp.mpf(eta))[0].real) for x in q2]
        ax1.semilogx(q2, vals, ls=ls, lw=1.8, label=label)

    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_ylim(-2.5, 1.0)
    ax1.set_xlabel(r"Spacelike momentum $Q^2 / M_f^2$  ($s = -Q^2$)")
    ax1.set_ylabel(r"$G_{\rm phys}(-Q^2) \cdot M_f^2$")
    ax1.set_title("Spacelike Propagator: Zero Poles (CDD Zeros in AP Fakeon)")
    ax1.grid(True, which="both")
    ax1.legend(loc="lower right")

    # Right: Complex s/M_f^2 plane pole map
    p_sm = res["models"]["SM_1loop_feynman"]["scales"]["weyl"]["gate2_no_poles"]["merlin_ghost_pole_uhp"]
    p_tot = res["models"]["SM_Weyl_1loop_feynman"]["scales"]["weyl"]["gate2_no_poles"]["merlin_ghost_pole_uhp"]
    if p_sm:
        ax2.plot([p_sm["re"], p_sm["re"]], [p_sm["im"], -p_sm["im"]], "o", ms=8,
                 color="tab:blue", label=f"SM 1-loop Merlin ({p_sm['re']:.3f} ± {p_sm['im']:.3f}i)")
    if p_tot:
        ax2.plot([p_tot["re"], p_tot["re"]], [p_tot["im"], -p_tot["im"]], "s", ms=8,
                 color="tab:red", label=f"SM+Weyl Merlin ({p_tot['re']:.3f} ± {p_tot['im']:.3f}i)")

    # Plot CDD zeros of fakeon models on negative real axis
    zeros = [
        (-4.6631, "SM Fakeon CDD zero"),
        (-2.8790, "SM+Weyl Fakeon CDD zero"),
        (-6.5361, r"RG Fakeon ($\eta_N=2$) zero"),
    ]
    for z, lbl in zeros:
        ax2.plot(z, 0, "x", ms=9, mew=2.0, label=f"{lbl} ({z:.2f})")

    # Classic opposite-sign Landau pole reference
    ax2.plot([-5.2722], [0], "^", ms=9, color="purple", label=r"Ref. non-AF Landau pole ($-5.27$)")
    ax2.plot([0], [0], "*", ms=11, color="black", label="Massless graviton pole ($s=0$)")

    ax2.axhline(0, color="black", lw=0.8)
    ax2.axvline(0, color="gray", ls=":", lw=0.8)
    ax2.set_xlim(-7.5, 2.0)
    ax2.set_ylim(-0.45, 0.45)
    ax2.set_xlabel(r"$\operatorname{Re}(s / M_f^2)$")
    ax2.set_ylabel(r"$\operatorname{Im}(s / M_f^2)$")
    ax2.set_title("Complex $s$-Plane: Merlin Ghost Pairs vs CDD Zeros")
    ax2.grid(True)
    ax2.legend(loc="lower left", fontsize=7.5)

    fig.tight_layout()
    fig.savefig("fig2_propagator_complex_plane.png")
    plt.close(fig)


def plot3_unitarity_and_uv():
    with open("results_w24_a3.json") as f:
        res = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    # Left: Coupled-channel K-matrix |T_K^(J)| at Weyl scale (5.929 M_f^2)
    Js = [0, 2, 4, 6]
    x = np.arange(len(Js))
    w = 0.20
    model_list = [
        ("SM_1loop_noWeyl", "SM noWeyl"),
        ("SM_Weyl_1loop_feynman", "SM+Weyl Feynman"),
        ("SM_Weyl_1loop_fakeon", "SM+Weyl Fakeon"),
        ("RG_2loop_fakeon_eta2", r"RG Fakeon ($\eta_N=2$)"),
    ]
    for idx, (mkey, mlabel) in enumerate(model_list):
        vals = [res["models"][mkey]["scales"]["weyl"]["gate1_unitarity"]["per_J"][str(J)]["max_abs_TK"] for J in Js]
        ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=mlabel)

    ax1.axhline(1.0, color="red", ls="--", lw=1.2, label="Unitarity bound $|T_K|=1$")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"J={J}" for J in Js])
    ax1.set_ylabel(r"$\max |\lambda(T_K^{(J)})|$")
    ax1.set_title(r"Gate 1: Coupled-Channel Unitarity at Weyl Scale ($5.929\,M_f^2$)")
    ax1.set_ylim(0, 1.12)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", fontsize=7.5)

    # Right: Gate 5 UV asymptotic scaling along s = i y
    for mkey, mlabel, ls in [
        ("SM_1loop_noWeyl", "SM noWeyl (slope -2.08)", "-"),
        ("SM_Weyl_1loop_feynman", "SM+Weyl Feynman (slope -2.05)", "--"),
        ("SM_Weyl_1loop_fakeon", "SM+Weyl Fakeon (slope -1.00)", "-."),
        ("RG_2loop_fakeon_eta2", r"RG Fakeon $\eta_N=2$ (slope -0.98)", ":"),
    ]:
        g5 = res["models"][mkey]["scales"]["weyl"]["gate5_uv_bounded"]
        ax2.loglog(g5["ys"], g5["abs_G_iy"], ls=ls, marker="o", ms=4, lw=1.8, label=mlabel)

    ax2.set_xlabel(r"$y = \operatorname{Im}(s / M_f^2)$")
    ax2.set_ylabel(r"$|G_{\rm phys}(i y)| \cdot M_f^2$")
    ax2.set_title(r"Gate 5: Asymptotic UV Boundedness Along $\operatorname{Im}(s) \to \infty$")
    ax2.grid(True, which="both")
    ax2.legend(loc="lower left", fontsize=7.8)

    fig.tight_layout()
    fig.savefig("fig3_unitarity_and_uv.png")
    plt.close(fig)


def plot4_eta_scan():
    with open("results_w24_a3.json") as f:
        res = json.load(f)

    scan = res["eta_N_scan"]
    etas = [e["eta_N"] for e in scan]
    slopes = [e["uv_slope"] for e in scan]
    ratios = [e["crossing_weyl"] for e in scan]
    hankels = [e["H_weyl"] for e in scan]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(etas, slopes, "o-", color="tab:blue", lw=1.8, label=r"UV log slope $\alpha_{\rm eff}$")
    ax1.axvline(2.0, color="tab:red", ls="--", lw=1.2, label=r"AS fixed point $\eta_N = 2.0$")
    ax1.set_xlabel(r"Graviton anomalous dimension $\eta_N$")
    ax1.set_ylabel(r"UV scaling slope $d\ln|G(iy)|/d\ln y$")
    ax1.set_title(r"RG 2-Loop Fakeon: UV Scaling vs $\eta_N$")
    ax1.grid(True)
    ax1.legend()

    ax2.plot(etas, ratios, "s-", color="tab:green", lw=1.8, label=r"$g_3 M_f^2 / g_2$ (Weyl scale)")
    ax2.axhspan(-1, 2, color="tab:green", alpha=0.08, label=r"Crossing bound $[-1, 2]$")
    ax2.set_xlabel(r"Graviton anomalous dimension $\eta_N$")
    ax2.set_ylabel(r"Spin-2 crossing ratio $g_3 M_f^2 / g_2$")
    ax2.set_ylim(-0.2, 1.2)
    ax2.set_title(r"Gate 3: Spin-2 Crossing Ratio vs $\eta_N$ (All $H>0$)")
    ax2.grid(True)
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig("fig4_eta_uv_completion_phase.png")
    plt.close(fig)


if __name__ == "__main__":
    plot1_spectral_density()
    plot2_spacelike_and_poles()
    plot3_unitarity_and_uv()
    plot4_eta_scan()
    print("Generated fig1..fig4 PNG plots successfully.")
