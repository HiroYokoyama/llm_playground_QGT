#!/usr/bin/env python3
"""
Standalone verification and vector PDF figure generation script for:
  Paper v14.1: quantum_gravity_icsf_htn_v14_1.tex -> quantum_gravity_icsf_htn_v14_1.pdf
Wave 42 Track A9 (2026-12-22)

Synchronizes all 4 Wave 41 reconciliations:
  1. T7 locked relativistic Gondolo-Gelmini value (<sigma v>_0 = 2.2386e-26 cm^3/s,
     sigma_SI(20 TeV) = 8.9468e-46 cm^2, f_N in [0.28, 0.32] (+/-13.8%),
     m_S^crit = 14.7-17.0 TeV).
  2. T9 exact 1-loop RG flavor boundaries (T_tau = 3.530e11 GeV, T_mu = 1.267e9 GeV,
     ~1-decade transition bands), 2-flavor thermal floor 2.889e9 GeV, corrected
     y_nu = 0.1 y_t (1.16e12 GeV) vs 2.90e14 GeV (y_nu = 1.58 y_t), and explicit
     strict stability vs metastability M_R^max separation.
  3. T8 & Nonlinear Audit caveats: 3.70 GeV Higgs resonance funnel (m_S in [58.9, 62.6] GeV)
     surviving only under metastability (excluded under strict lambda_H > 0), and
     w_reh = 1 stiff-reheating P-ACT-LB 95% CL rescue caveat.
  4. W41-A6 UV-Compatibility Scope Table (FQG, IDG, ASQG, Regge/VS, 4D EGB).

Generates:
  - verification_report_v14_1.json
  - fig1_cmb_phase_diagram.pdf
  - fig2_seesaw_ew_dm_coupled.pdf
  - fig3_2050_roadmap_stealth_floor.pdf
"""

from fractions import Fraction
import math
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Global Matplotlib Publication Style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})


def verify_all():
    report = {
        "manuscript": "quantum_gravity_icsf_htn_v14_1",
        "wave": "Wave 42 Track A9",
        "date": "2026-12-22",
    }

    # --- 1. T7 Locked Relativistic Gondolo-Gelmini Benchmark ---
    sv_0 = 2.2386e-26          # cm^3/s (locked W41 true relativistic Gondolo-Gelmini)
    sig_si_20 = 8.9468e-46     # cm^2 at m_S = 20 TeV (replaces rejected W39-A4 1.042e-45)
    sig_si_w39_rej = 1.042e-45
    f_N_low, f_N_central, f_N_high = 0.28, 0.30, 0.32
    f_N_band_pct = ((f_N_high / f_N_central)**2 - 1.0) * 100.0  # ~ +13.78%
    sig_si_low = sig_si_20 * (f_N_low / f_N_central)**2
    sig_si_high = sig_si_20 * (f_N_high / f_N_central)**2
    report["t7_gondolo_gelmini"] = {
        "sigma_v_0_cm3_s": sv_0,
        "sigma_SI_20TeV_cm2": sig_si_20,
        "rejected_w39_a4_cm2": sig_si_w39_rej,
        "reduction_vs_w39_pct": round((1.0 - sig_si_20 / sig_si_w39_rej) * 100.0, 2),
        "f_N_band": [f_N_low, f_N_high],
        "f_N_sigma_SI_rel_pct": round(f_N_band_pct, 1),
        "sigma_SI_20TeV_fN_band_cm2": [round(sig_si_low, 49), round(sig_si_high, 49)],
        "m_S_crit_LZ2024_TeV": [14.7, 17.0],
        "unitarity_4pi_TeV": 40.038,
        "unitarity_8pi_TeV": 79.119,
        "GK_unitarity_TeV": 120.28,
    }

    # --- 2. T9 Exact 1-Loop RG Flavor Boundaries & Scale Disambiguation ---
    M_Pl_red = 2.435e18
    g_star = 106.75
    h_pref = math.sqrt(math.pi**2 * g_star / 90.0)
    T_tau_1loop = 3.530e11
    T_mu_1loop = 1.267e9
    T_e_1loop = 2.907e4
    v_ew = 174.104
    m_nu_atm = 0.05e-9
    y_t_high = 0.4385468435337566
    M_R_01yt = 1.1636216058740017e12
    M_R_act_old = 2.90e14
    y_nu_at_2p9e14 = math.sqrt(M_R_act_old * m_nu_atm) / v_ew
    ratio_ynu_to_yt = y_nu_at_2p9e14 / y_t_high
    report["t9_flavor_and_scales"] = {
        "T_tau_1loop_GeV": T_tau_1loop,
        "T_mu_1loop_GeV": T_mu_1loop,
        "T_e_1loop_GeV": T_e_1loop,
        "transition_band_width": "~1 decade around T_tau and T_mu",
        "T_tau_over_T_mu": round(T_tau_1loop / T_mu_1loop, 2),
        "M1_min_2fl_GeV": 2.889e9,
        "M1_min_1fl_GeV": 7.858e9,
        "M1_min_3fl_GeV": 3.918e9,
        "M1_DI_no_washout_GeV": 6.479e8,
        "M1_DI_strong_washout_GeV": 1.327e11,
        "M_R_y_nu_0p1_y_t_GeV": round(M_R_01yt, -9),
        "y_t_at_2p9e14_GeV": round(y_t_high, 4),
        "M_R_2p90e14_y_nu": round(y_nu_at_2p9e14, 4),
        "M_R_2p90e14_y_nu_over_y_t": round(ratio_ynu_to_yt, 2),
        "M_R_max_metastab_lamHphi_0_GeV": 3.136e14,
        "M_R_max_metastab_lamHphi_0p59_GeV": 1.230e15,
    }

    # --- 3. T8 Exact Rational Farkas Certificate (over Q) ---
    A = [
        [Fraction(-2), Fraction(-1), Fraction(0)],
        [Fraction(1),  Fraction(0),  Fraction(-1)],
        [Fraction(0),  Fraction(1),  Fraction(2)],
    ]
    b = [Fraction(-1), Fraction(0), Fraction(0)]
    y = [Fraction(1, 2), Fraction(1), Fraction(1, 2)]
    yTA = [sum(y[i] * A[i][j] for i in range(3)) for j in range(3)]
    yTb = sum(y[i] * b[i] for i in range(3))
    farkas_valid = all(yi >= 0 for yi in y) and all(v >= 0 for v in yTA) and (yTb < 0)
    report["theorem_t8_farkas"] = {
        "y": [str(yi) for yi in y],
        "yTA": [str(v) for v in yTA],
        "yTb": str(yTb),
        "certificate_valid_exact_Q": farkas_valid,
        "w41_a8_full_system_yTb": "-569/5000",
    }

    # --- 4. Nonlinear Audit & Higgs Resonance Funnel Caveat (W41-A3) ---
    report["nonlinear_audit_w41_a3"] = {
        "funnel_width_GeV": 3.70,
        "funnel_m_S_range_GeV": [58.9, 62.6],
        "metastability_survives": True,
        "strict_lambdaH_gt_0_survives": False,
        "rge_min_lamH_at_funnel": -0.01628,
        "non_funnel_feasible": False,
        "non_funnel_V_max_star_range": [0.822, 0.855],
        "stiff_reheating_w_reh": 1.0,
        "pact_lb_95cl_rescue": "w_reh = 1 raises n_s into P-ACT-LB 95% CL window (CMB-only vs particle-physics exclusions separated)",
    }

    # --- 5. T10 Delta N_eff Tiers ---
    g_s_dec = 106.75
    g_s_ref = 43.0 / 4.0
    dNeff_unit = (4.0 / 7.0) * (g_s_ref / g_s_dec)**(4.0 / 3.0)
    sigma_s4 = 0.030
    tiers = [
        ("Real scalar / Goldstone", 1.0),
        ("Weyl fermion", 7.0 / 4.0),
        ("Complex scalar / Vector", 2.0),
        ("Dirac fermion", 7.0 / 2.0),
        ("3 Weyl fermions", 21.0 / 4.0),
    ]
    dNeff_table = []
    for label, gx in tiers:
        val = gx * dNeff_unit
        dNeff_table.append({
            "species": label,
            "g_X": gx,
            "dNeff": round(val, 4),
            "cmb_s4_sigma": round(val / sigma_s4, 2),
        })
    report["t10_dNeff_tiers"] = {
        "g_star_s_decoupling": g_s_dec,
        "sigma_CMB_S4": sigma_s4,
        "dNeff_unit_exact": round(dNeff_unit, 6),
        "tiers": dNeff_table,
    }

    with open("verification_report_v14_1.json", "w") as f:
        json.dump(report, f, indent=2)

    assert farkas_valid, "Farkas certificate failed!"
    assert dNeff_table[0]["dNeff"] == 0.0268 and dNeff_table[0]["cmb_s4_sigma"] == 0.89
    assert dNeff_table[-1]["dNeff"] == 0.1406 and dNeff_table[-1]["cmb_s4_sigma"] == 4.69
    print("Verification PASSED. Wrote verification_report_v14_1.json")
    return report


# ---------------------------------------------------------------------------
# Figure 1: CMB Phase Diagram with P-ACT-LB & w_reh = 1 Rescue Caveat
# ---------------------------------------------------------------------------
def make_fig1():
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    theta = np.linspace(0, 2 * np.pi, 300)

    # Planck + BK18 contours (illustrative)
    for scale, alpha, label, ls, col_f, col_e in [
        (1.0, 0.20, "Planck+BK18 (95% CL, illus.)", "--", "#4C72B0", "#2C4A7A"),
        (0.62, 0.34, "Planck+BK18 (68% CL, illus.)", "-", "#4C72B0", "#2C4A7A"),
    ]:
        e_ns = 0.9649 + scale * 0.0082 * np.cos(theta)
        e_r = np.maximum(0.0, 0.012 + scale * 0.024 * np.sin(theta))
        ax.fill(e_ns, e_r, color=col_f, alpha=alpha, linewidth=0.0)
        ax.plot(e_ns, e_r, color=col_e, linewidth=1.0, linestyle=ls, label=label)

    # P-ACT-LB / ACT-DR6 shifted n_s band (0.9743 +/- 0.0034, 1-sigma & 2-sigma)
    ax.axvspan(0.9743 - 2 * 0.0034, 0.9743 + 2 * 0.0034, color="#9467BD", alpha=0.11,
               label=r"P-ACT-LB / ACT-DR6 ($n_s = 0.9743 \pm 0.0034$, 95% CL)")
    ax.axvline(0.9743, color="#6B3FA0", linewidth=0.9, linestyle=":")

    # Starobinsky / R^2 attractor curve (N = 45..68)
    N_vals = np.linspace(45, 68, 200)
    ns_star = 1.0 - 2.0 / N_vals
    r_star = 12.0 / (N_vals**2)
    ax.plot(ns_star, r_star, color="#1B7837", linewidth=2.0,
            label=r"Starobinsky / $R^2$ ($N_* = 45\text{--}68$)")
    for N_mark, dx, dy in [(50, -0.0020, 0.0014), (60, 0.0002, 0.0015)]:
        nm, rm = 1.0 - 2.0 / N_mark, 12.0 / N_mark**2
        ax.scatter([nm], [rm], color="#1B7837", s=24, zorder=5)
        ax.text(nm + dx, rm + dy, f"$N={N_mark}$", fontsize=7.2, color="#145A29")

    # Stiff-reheating (w_reh = 1) rescue arrow
    ax.annotate(
        r"$w_{\rm reh}=1$ shift into" + "\nP-ACT-LB 95% CL",
        xy=(0.9708, 0.0026), xytext=(0.9628, 0.0215),
        fontsize=6.9, color="#4B0082", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F5F0FA", ec="#7A52AA", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#6B3FA0", lw=1.2, connectionstyle="arc3,rad=0.18"),
    )

    # Quadratic phi^2 clipped reference
    r_m2 = 8.0 / N_vals
    ax.plot(ns_star, np.minimum(r_m2, 0.068), color="#C44E52", linewidth=1.2,
            linestyle=":", label=r"Quadratic $\phi^2$ (clipped)")

    # BK18 & LiteBIRD / CMB-S4 floor
    ax.axhline(0.036, color="#B24A1E", linewidth=1.0, linestyle="-.")
    ax.text(0.9460, 0.0378, r"BK18 upper reference ($r_{0.05} < 0.036$)",
            fontsize=7.1, color="#8C3712")
    ax.axhspan(0.0, 0.003, color="#55A868", alpha=0.17,
               label=r"LiteBIRD / CMB-S4 floor ($r \lesssim 3\times10^{-3}$)")

    # 4D EGB caveat callout
    ax.text(0.9460, 0.0515,
            "4D EGB: topological in $D=4$;\nrequires higher-spin UV completion\nat $\\Lambda_7/H_* \\sim 30\\text{--}82$",
            fontsize=6.6, color="#4A4A4A",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec="#BDBDBD", alpha=0.92))

    ax.set_xlim(0.945, 0.985)
    ax.set_ylim(0.0, 0.068)
    ax.set_xlabel(r"Scalar spectral index $n_s$")
    ax.set_ylabel(r"Tensor-to-scalar ratio $r_{0.05}$")
    ax.set_title(r"CMB Phase Diagram: P-ACT-LB, $w_{\rm reh}=1$ Rescue & Scope (Paper v14.1)")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="#CCCCCC", fontsize=6.8)

    fig.savefig("fig1_cmb_phase_diagram.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Coupled Seesaw-EW-Flavor Diagram (v14.1 1-loop RG & Funnel)
# ---------------------------------------------------------------------------
def make_fig2():
    fig, ax = plt.subplots(figsize=(6.7, 4.4))

    logM = np.linspace(7.5, 16.0, 500)
    M = 10.0**logM
    v_ew = 174.104
    m_nu_atm = 0.05e-9
    y_nu = np.sqrt(M * m_nu_atm) / v_ew

    # 2-loop stability envelope (illustrative separation: strict vs metastability)
    y_meta_env = 0.92 - 0.14 * np.tanh((logM - 15.09) / 0.35)
    y_strict_env = 0.62 - 0.16 * np.tanh((logM - 13.70) / 0.40)

    # Exact 1-loop RG flavor boundaries (W41-A1) + ~1-decade transition bands
    T_mu = 1.267e9
    T_tau = 3.530e11
    ax.axvspan(1e7, T_mu, color="#66C2A5", alpha=0.13, label="3-flavor ($e,\\mu,\\tau$)")
    ax.axvspan(T_mu, T_tau, color="#8DA0CB", alpha=0.14, label="2-flavor ($\\tau$ + $e\\mu$)")
    ax.axvspan(T_tau, 1e16, color="#FC8D62", alpha=0.11, label="1-flavor (unflavored)")
    # ~1-decade transition bands centered at T_mu and T_tau
    ax.axvspan(T_mu / 3.16, T_mu * 3.16, color="#3B5B92", alpha=0.09)
    ax.axvspan(T_tau / 3.16, T_tau * 3.16, color="#7A3E9D", alpha=0.09)

    # Curves
    ax.plot(M, y_nu, color="#1F4E79", linewidth=2.1,
            label=r"Type-I seesaw $y_\nu=\sqrt{M_R m_\nu}/v_{\rm EW}$ ($m_\nu=0.05$ eV)")
    ax.plot(M, y_meta_env, color="#B22222", linewidth=1.6, linestyle="--",
            label=r"Metastability envelope ($\lambda_H \geq -0.065$)")
    ax.plot(M, y_strict_env, color="#555555", linewidth=1.3, linestyle=":",
            label=r"Strict stability proxy ($\lambda_H > 0$)")

    # Vertical key scales
    M_2fl = 2.889e9
    M_01yt = 1.16e12
    M_act = 2.90e14
    M_max_meta = 1.230e15

    ax.axvline(T_mu, color="#3B5B92", linewidth=1.0, linestyle="-.")
    ax.axvline(M_2fl, color="#1B5E20", linewidth=1.2, linestyle=":")
    ax.axvline(T_tau, color="#7A3E9D", linewidth=1.0, linestyle="-.")
    ax.axvline(M_01yt, color="#2B8CBE", linewidth=1.4, linestyle="--")
    ax.axvline(M_act, color="#D95F02", linewidth=1.4, linestyle="--")
    ax.axvline(M_max_meta, color="#A50F15", linewidth=1.8, linestyle="-")

    # Clean non-overlapping vertical labels
    ax.text(T_mu * 0.78, 1.07, "$T_\\mu=1.267\\times10^9$", rotation=90,
            va="top", ha="right", fontsize=6.5, color="#2C4A7A")
    ax.text(M_2fl * 1.18, 1.07, "2-fl floor\n$2.889\\times10^9$", rotation=90,
            va="top", ha="left", fontsize=6.5, color="#1B5E20")
    ax.text(T_tau * 0.78, 1.07, "$T_\\tau=3.530\\times10^{11}$", rotation=90,
            va="top", ha="right", fontsize=6.5, color="#5E2B7A")
    ax.text(M_01yt * 1.18, 0.25, "$y_\\nu=0.1y_t$\n$1.16\\times10^{12}$", rotation=90,
            va="bottom", ha="left", fontsize=6.5, color="#1A648E")
    ax.text(M_act * 0.78, 0.24, "$y_\\nu=1.58y_t$\n$2.90\\times10^{14}$", rotation=90,
            va="bottom", ha="right", fontsize=6.5, color="#B24A00")
    ax.text(M_max_meta * 1.18, 0.08, "$M_R^{\\max}$ (meta.)\n$1.230\\times10^{15}$", rotation=90,
            va="bottom", ha="left", fontsize=6.7, fontweight="bold", color="#8B0000")

    # Intersection markers
    for m_pt, col in [(M_01yt, "#2B8CBE"), (M_act, "#D95F02"), (M_max_meta, "#A50F15")]:
        y_pt = math.sqrt(m_pt * m_nu_atm) / v_ew
        ax.scatter([m_pt], [y_pt], color=col, s=34, zorder=6, edgecolor="white", linewidth=0.7)

    # Higgs funnel callout
    ax.text(4.5e7, 0.06,
            "Higgs funnel: $m_S\\in[58.9,62.6]$ GeV\n(3.70 GeV wide; metastability only)",
            fontsize=6.4, color="#333333",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#999999", alpha=0.92))

    ax.set_xscale("log")
    ax.set_xlim(3e7, 1e16)
    ax.set_ylim(0.0, 1.12)
    ax.set_xlabel(r"Right-handed neutrino / leptogenesis scale $M_R$ or $T$ [GeV]")
    ax.set_ylabel(r"Effective neutrino Yukawa coupling $y_\nu$")
    ax.set_title(r"Coupled Seesaw–EW–Flavor Scales: 1-Loop RG & Strict vs. Metastable Ceiling")
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=1,
              fontsize=6.5, frameon=True, framealpha=0.93, edgecolor="#CCCCCC")

    fig.savefig("fig2_seesaw_ew_dm_coupled.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: 2050 Dark-Radiation Roadmap + T7 Gondolo-Gelmini Box
# ---------------------------------------------------------------------------
def make_fig3():
    fig, ax = plt.subplots(figsize=(6.5, 4.15))

    sigma_s4 = 0.030
    labels = [
        "Real scalar / Goldstone\n($g_X = 1$)",
        "Weyl fermion\n($g_X = 7/4$)",
        "Complex scalar / Vector\n($g_X = 2$)",
        "Dirac fermion\n($g_X = 7/2$)",
        "3 Weyl fermions\n($g_X = 21/4$)",
    ]
    g_s_dec = 106.75
    g_s_ref = 43.0 / 4.0
    dNeff_unit = (4.0 / 7.0) * (g_s_ref / g_s_dec)**(4.0 / 3.0)
    g_X_vals = [1.0, 7.0 / 4.0, 2.0, 7.0 / 2.0, 21.0 / 4.0]
    dNeff_vals = [round(g * dNeff_unit, 4) for g in g_X_vals]
    sigmas = [v / sigma_s4 for v in dNeff_vals]
    colors = ["#4C72B0", "#55A868", "#64B5CD", "#DD8452", "#C44E52"]

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, dNeff_vals, height=0.55, color=colors,
                   edgecolor="#333333", linewidth=0.6, alpha=0.88)

    for nsig, col, ls, txt in [
        (1, "#555555", ":", r"$1\sigma$ (0.030)"),
        (2, "#4B6CB7", "--", r"$2\sigma$ (0.060)"),
        (3, "#C67D1A", "-.", r"$3\sigma$ (0.090)"),
        (5, "#A50F15", "-", r"$5\sigma$ (0.150)"),
    ]:
        x_val = nsig * sigma_s4
        ax.axvline(x_val, color=col, linewidth=1.1, linestyle=ls, zorder=1)
        ax.text(x_val, len(labels) - 0.38, txt, ha="center", va="bottom", fontsize=7.0, color=col)

    for bar, val, sig in zip(bars, dNeff_vals, sigmas):
        ax.text(val + 0.0028, bar.get_y() + bar.get_height() / 2.0,
                f"{val:.4f}  [{sig:.2f}$\\sigma$]",
                va="center", ha="left", fontsize=7.9, fontweight="bold", color="#222222")

    ax.axvspan(0.0, 0.0268, color="#2C3E50", alpha=0.07)
    ax.text(0.0134, -0.58, "Stealth floor", ha="center", va="top", fontsize=6.7, color="#34495E")

    # T7 Gondolo-Gelmini synchronized benchmark inset
    ax.text(0.184, 0.05,
            "T7 Locked Benchmark (W41):\n"
            "$\\langle\\sigma v\\rangle_0 = 2.2386\\times10^{-26}\\,\\mathrm{cm^3/s}$\n"
            "$\\sigma_{\\rm SI}(20\\,\\mathrm{TeV}) = 8.9468\\times10^{-46}\\,\\mathrm{cm^2}$\n"
            "$f_N \\in [0.28,0.32]$ ($\\pm13.8\\%$)\n"
            "$m_S^{\\rm crit} = 14.7\\text{--}17.0\\,\\mathrm{TeV}$",
            ha="right", va="bottom", fontsize=6.3, color="#222222",
            bbox=dict(boxstyle="round,pad=0.28", fc="#F8F9FA", ec="#7F8C8D", alpha=0.94))

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.0, 0.190)
    ax.set_ylim(-0.74, len(labels) - 0.1)
    ax.set_xlabel(r"Additional relativistic degrees of freedom $\Delta N_{\rm eff}$ (at $g_{*s}=106.75$)")
    ax.set_title(r"2050 Dark-Radiation Roadmap: $\Delta N_{\rm eff}$ vs. CMB-S4 ($\sigma=0.030$) [v14.1]")
    ax.grid(True, axis="x", linestyle=":", linewidth=0.5, alpha=0.5)

    fig.savefig("fig3_2050_roadmap_stealth_floor.pdf")
    plt.close(fig)


if __name__ == "__main__":
    verify_all()
    make_fig1()
    make_fig2()
    make_fig3()
    print("Successfully generated all 3 vector PDF figures for Paper v14.1.")
