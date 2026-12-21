#!/usr/bin/env python3
"""
ICSF-HTN Wave 8-10A Publication Figure Generator (v5)
Wave 10B Agent 15

Generates 4 publication-grade (300 DPI) figures encoding the verified
numerical results from Waves 8-10A of ICSF-HTN:
  - fig9_fR_resummation_cmb.png
  - fig10_causal_set_curvature.png
  - fig11_bridge3_form_factor.png
  - fig12_uv_window_and_scattering.png

Self-contained: requires only numpy, scipy, and matplotlib.
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.special import kv


# ---------------------------------------------------------------------------
# Global publication styling
# ---------------------------------------------------------------------------
def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
        "xtick.minor.size": 2.5,
        "ytick.minor.size": 2.5,
        "savefig.dpi": 300,
        "figure.dpi": 150,
    })


PALETTE = {
    "navy": "#1B3A6B",
    "blue": "#2E6FBB",
    "teal": "#1E847F",
    "green": "#2B7A3E",
    "amber": "#C97A16",
    "red": "#B83227",
    "purple": "#6B3FA0",
    "slate": "#5A6772",
    "light_gray": "#E6E9EC",
}


# ---------------------------------------------------------------------------
# Figure 9: f(R) Resummation in the (n_s, r) Inflationary Plane
# ---------------------------------------------------------------------------
def make_fig9(out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(7.6, 5.4))

    # --- Planck 2018 + BK18 approx contours (n_s = 0.9649 +/- 0.0042, r < 0.036)
    ns0, sig_ns = 0.9649, 0.0042
    # Half-ellipses upper region r >= 0 centered at (ns0, 0)
    t = np.linspace(0, np.pi, 300)
    ns_2s = ns0 + 2.0 * sig_ns * np.cos(t)
    r_2s = 0.036 * np.sin(t)
    ns_1s = ns0 + 1.0 * sig_ns * np.cos(t)
    r_1s = 0.018 * np.sin(t)

    ax.fill(ns_2s, r_2s, color="#A6C8E8", alpha=0.35, edgecolor="none",
            label=r"Planck 2018 (approx. $2\sigma$, $r<0.036$)")
    ax.plot(ns_2s, r_2s, color="#5C94C8", lw=1.0, alpha=0.8)
    ax.fill(ns_1s, r_1s, color="#4A86C1", alpha=0.40, edgecolor="none",
            label=r"Planck 2018 (approx. $1\sigma$)")
    ax.plot(ns_1s, r_1s, color="#2E6FBB", lw=1.1, alpha=0.85)

    # --- Future CMB target sensitivity bands
    ax.axhspan(0.0020, 0.0052, color="#F3E5AB", alpha=0.38, zorder=0)
    ax.axhline(0.0030, color="#B08900", lw=0.8, ls=":", zorder=1)
    ax.text(0.9533, 0.0055, r"LiteBIRD target ($\sigma(r)\approx 10^{-3}$)",
            fontsize=8.0, color="#7A5E00", va="bottom", ha="left")

    ax.axhspan(0.0, 0.0010, color="#C8E6C9", alpha=0.45, zorder=0)
    ax.axhline(0.0010, color="#2B7A3E", lw=0.8, ls="--", zorder=1)
    ax.text(0.9533, 0.00115, r"CMB-S4 ($r < 10^{-3}$, 95% CL)",
            fontsize=7.8, color="#205C2E", va="bottom", ha="left")

    # --- Exact Wave 9-10A points
    star = (0.964445, 0.003643)
    ag10_end = (0.972526, 0.004570)
    pade = (0.964156, 0.003719)

    # Log-RG PARTIAL band (schematic narrow band bracketing Starobinsky/Pade)
    ax.axvspan(0.9635, 0.9652, color=PALETTE["teal"], alpha=0.14, zorder=1,
               label=r"Agent 2 Log-RG (PARTIAL band)")

    # Agent 10 polynomial R^3 trajectory: gamma_3 in [0, -3.075e-6]
    u = np.linspace(0.0, 1.0, 100)
    # Smooth slightly convex slow-roll R^3 shift matching both exact endpoints
    ns_traj = star[0] + (ag10_end[0] - star[0]) * (0.92 * u + 0.08 * u**2)
    r_traj = star[1] + (ag10_end[1] - star[1]) * (0.78 * u + 0.22 * u**2)
    ax.plot(ns_traj, r_traj, color=PALETTE["amber"], lw=2.0, zorder=4,
            label=r"Agent 10 $R^3$ poly. ($\gamma_3 \in [0, -3.075\times10^{-6}]$)")
    ax.scatter([ag10_end[0]], [ag10_end[1]], s=52, color=PALETTE["amber"],
               edgecolor="black", lw=0.7, marker="D", zorder=6)

    # Pure Starobinsky & Agent 2 Pade [1/1]
    ax.scatter([star[0]], [star[1]], s=80, color=PALETTE["navy"],
               edgecolor="white", lw=0.8, marker="*", zorder=7,
               label=r"Pure Starobinsky $(0.964445,\,0.003643)$")
    ax.scatter([pade[0]], [pade[1]], s=50, color=PALETTE["green"],
               edgecolor="black", lw=0.7, marker="o", zorder=7,
               label=r"Agent 2 Padé $[1/1]$ PASS $(0.964156,\,0.003719)$")

    # Wave 9 FRG polynomial failure annotation (far off-scale)
    ax.annotate(
        "Wave 9 FRG Poly. FAIL\n"
        r"$\gamma_3 = -2.8088 \times 10^{-2}$" "\n"
        r"($9130\times$ Planck bound, off-scale)",
        xy=(0.9768, 0.0255),
        xytext=(0.9688, 0.0298),
        fontsize=8.2,
        color=PALETTE["red"],
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FDF2F2", ec=PALETTE["red"], lw=1.0),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["red"], lw=1.3,
                        connectionstyle="arc3,rad=-0.12"),
        zorder=8,
    )

    # --- Zoomed inset showing Starobinsky, Pade [1/1], Log-RG band, Agent 10 trajectory
    axins = ax.inset_axes([0.07, 0.44, 0.44, 0.34])
    axins.set_facecolor("#FAFBFC")
    axins.axvspan(0.9635, 0.9652, color=PALETTE["teal"], alpha=0.18, zorder=1)
    axins.plot(ns_traj, r_traj, color=PALETTE["amber"], lw=2.2, zorder=3)
    axins.annotate(
        "",
        xy=(ns_traj[72], r_traj[72]),
        xytext=(ns_traj[52], r_traj[52]),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["amber"], lw=1.8),
        zorder=4,
    )
    axins.scatter([star[0]], [star[1]], s=110, color=PALETTE["navy"],
                  edgecolor="white", lw=0.7, marker="*", zorder=6)
    axins.scatter([pade[0]], [pade[1]], s=54, color=PALETTE["green"],
                  edgecolor="black", lw=0.7, marker="o", zorder=6)
    axins.scatter([ag10_end[0]], [ag10_end[1]], s=52, color=PALETTE["amber"],
                  edgecolor="black", lw=0.7, marker="D", zorder=6)

    axins.text(star[0] + 0.00028, star[1] - 0.00018, "Starobinsky\n(0.964445, 0.003643)",
               fontsize=6.6, color=PALETTE["navy"], ha="left", va="top")
    axins.text(pade[0] - 0.00018, pade[1] + 0.00020, "Padé [1/1]\nPASS",
               fontsize=6.7, color=PALETTE["green"], ha="right", va="bottom", fontweight="bold")
    axins.text(ag10_end[0] - 0.0001, ag10_end[1] + 0.00020,
               r"$\gamma_3 = -3.075\times10^{-6}$" "\n(0.972526, 0.004570)",
               fontsize=6.5, color="#8A5200", ha="right", va="bottom")
    axins.text(0.96435, 0.00488, "Log-RG\nPARTIAL", fontsize=6.5,
               color=PALETTE["teal"], ha="center", va="center")

    axins.set_xlim(0.9620, 0.9736)
    axins.set_ylim(0.00302, 0.00525)
    axins.set_xticks([0.963, 0.966, 0.969, 0.972])
    axins.set_yticks([0.0035, 0.0040, 0.0045, 0.0050])
    axins.tick_params(labelsize=7.3)
    axins.grid(True, ls=":", lw=0.5, alpha=0.6)
    axins.set_title("Zoom: Starobinsky & Resummed Region", fontsize=7.8, pad=3)

    ax.indicate_inset_zoom(axins, edgecolor="#5A6772", lw=0.9, ls="--", alpha=0.75)

    ax.set_xlim(0.9528, 0.9772)
    ax.set_ylim(0.0, 0.0390)
    ax.set_xlabel(r"Scalar spectral index $n_s$")
    ax.set_ylabel(r"Tensor-to-scalar ratio $r$")
    ax.set_title(r"ICSF-HTN $f(R)$ Resummation vs. Polynomial $R^3$ in the $(n_s, r)$ Plane")
    ax.grid(True, ls=":", lw=0.5, alpha=0.45)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.68), fontsize=7.8)

    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.11, top=0.92)
    out_path = os.path.join(out_dir, "fig9_fR_resummation_cmb.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 10: Causal Set Curvature Recovery
# ---------------------------------------------------------------------------
def make_fig10(out_dir: str) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7),
                                   gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Left panel: l_eps^2 WLS continuum extrapolation
    x = np.linspace(0.0, 0.055, 120)
    # Exact intercepts from Wave 10A Agent 6 (in units of H^2 with exact dS_4 R = 12.00)
    R_sym, err_sym = 3.71, 1.62      # subdiam_f0.55 (FAIL)
    R_asym, err_asym = 11.17, 1.50   # b_pastbuf_c3.0 (PASS)
    R_exact = 12.00

    # Representative WLS slopes illustrating finite-l_eps^2 trend toward continuum limit
    # (Bands grow smoothly with l_eps^2 from exact intercept uncertainties.)
    y_sym = R_sym + 45.0 * x
    se_sym = err_sym * np.sqrt(1.0 + (x / 0.032)**2)

    y_asym = R_asym - 16.0 * x
    se_asym = err_asym * np.sqrt(1.0 + (x / 0.035)**2)

    ax1.axhline(R_exact, color=PALETTE["navy"], ls="--", lw=1.6,
                label=r"Exact $\mathrm{dS}_4$: $R = 12.00$", zorder=2)

    ax1.fill_between(x, y_asym - se_asym, y_asym + se_asym,
                     color=PALETTE["teal"], alpha=0.18, zorder=1)
    ax1.plot(x, y_asym, color=PALETTE["teal"], lw=2.0,
             label=r"Asymmetric b_pastbuf_c3.0 ($R_0 = 11.17 \pm 1.50$, PASS)", zorder=3)

    ax1.fill_between(x, y_sym - se_sym, y_sym + se_sym,
                     color=PALETTE["red"], alpha=0.14, zorder=1)
    ax1.plot(x, y_sym, color=PALETTE["red"], lw=2.0, ls="-.",
             label=r"Symmetric subdiam_f0.55 ($R_0 = 3.71 \pm 1.62$, FAIL)", zorder=3)

    # Intercept errorbars at l_eps^2 = 0 (tiny horizontal jitter for visual clarity)
    ax1.errorbar([0.0005], [R_asym], yerr=[err_asym], fmt="o", ms=6.5,
                 color=PALETTE["teal"], ecolor=PALETTE["teal"], elinewidth=1.8,
                 capsize=4.5, markeredgecolor="white", markeredgewidth=0.7, zorder=5)
    ax1.errorbar([-0.0005], [R_sym], yerr=[err_sym], fmt="s", ms=6.0,
                 color=PALETTE["red"], ecolor=PALETTE["red"], elinewidth=1.8,
                 capsize=4.5, markeredgecolor="white", markeredgewidth=0.7, zorder=5)

    # Direct intercept annotations
    ax1.annotate(r"$11.17 \pm 1.50$" "\n(93.1%, PASS)",
                 xy=(0.0005, R_asym), xytext=(0.0115, 13.55),
                 fontsize=8.2, color=PALETTE["teal"], fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["teal"], lw=1.0))
    ax1.annotate(r"$3.71 \pm 1.62$" "\n(30.9%, FAIL)",
                 xy=(-0.0005, R_sym), xytext=(0.0115, 1.35),
                 fontsize=8.2, color=PALETTE["red"], fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["red"], lw=1.0))

    ax1.set_xlim(-0.0035, 0.055)
    ax1.set_ylim(0.0, 15.8)
    ax1.set_xlabel(r"Non-locality scale squared $\ell_\varepsilon^2$ (schematic WLS trend)")
    ax1.set_ylabel(r"Reconstructed Ricci scalar $\hat{R}\;/\;H^2$")
    ax1.set_title(r"(a) $\ell_\varepsilon^2 \to 0$ WLS Continuum Extrapolation (Agent 6)")
    ax1.grid(True, ls=":", lw=0.5, alpha=0.55)
    ax1.legend(loc="lower right", fontsize=7.6)

    # --- Right panel: Bar / errorbar comparison of curvature recovery %
    labels = [
        "Wave 8–9\nBDG",
        "Agent 6\nAsym. BDG",
        "Agent 7\n" + r"$V/\tau^4$",
        "Agent 7\nMyrheim–Meyer",
    ]
    pct = np.array([79.54, 93.10, 54.40, 98.18])
    # Error bars where explicitly quoted: Agent 6 (1.50/12 = 12.5%), Agent 7 MM (0.630/12 = 5.25%)
    yerr = np.array([0.0, 1.50 / 12.0 * 100.0, 0.0, 0.630 / 12.0 * 100.0])
    colors = [PALETTE["slate"], PALETTE["teal"], PALETTE["amber"], PALETTE["navy"]]

    x_pos = np.arange(len(labels))
    bars = ax2.bar(x_pos, pct, width=0.58, color=colors, edgecolor="black",
                   linewidth=0.7, alpha=0.88, zorder=3)

    # Plot errorbars only on bars with quoted uncertainties
    for i in (1, 3):
        ax2.errorbar(x_pos[i], pct[i], yerr=yerr[i], fmt="none", ecolor="black",
                     elinewidth=1.4, capsize=4.5, capthick=1.2, zorder=5)

    # Secondary marker for Agent 6 Delta-R recovery (96.9%)
    ax2.scatter([x_pos[1]], [96.9], marker="D", s=46, color=PALETTE["green"],
                edgecolor="white", lw=0.7, zorder=6,
                label=r"Agent 6 $\Delta R$ recovery ($96.9\%$)")

    ax2.axhline(100.0, color=PALETTE["navy"], ls="--", lw=1.4, zorder=2,
                label=r"Exact $\mathrm{dS}_4$ ($100\%$, $R=12.00$)")

    # Value labels placed cleanly above bars / errorbars
    ax2.text(x_pos[0], pct[0] + 2.0, "79.54%", ha="center", va="bottom",
             fontsize=8.6, fontweight="bold", color=PALETTE["slate"])
    ax2.text(x_pos[1], pct[1] + yerr[1] + 2.0, "93.1%\n(96.9% ΔR)", ha="center",
             va="bottom", fontsize=7.9, fontweight="bold", color=PALETTE["teal"])
    ax2.text(x_pos[2], pct[2] + 2.0, "54.4%", ha="center", va="bottom",
             fontsize=8.6, fontweight="bold", color="#9A5B08")
    ax2.text(x_pos[3], pct[3] + yerr[3] + 2.0,
             "98.18%\n" + r"$\hat{R}=11.781\pm0.630$" "\n" + r"($\mathrm{SNR}_1=6.61$)",
             ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["navy"])

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=8.7)
    ax2.set_ylim(0.0, 122.0)
    ax2.set_ylabel(r"Curvature Recovery $\hat{R} / R_{\mathrm{dS}_4}$ (%)")
    ax2.set_title(r"(b) $\mathrm{dS}_4$ Curvature Recovery Across Estimators")
    ax2.grid(True, axis="y", ls=":", lw=0.5, alpha=0.55, zorder=0)
    ax2.legend(loc="lower right", fontsize=7.6)

    fig.tight_layout(w_pad=2.4)
    out_path = os.path.join(out_dir, "fig10_causal_set_curvature.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 11: Bridge 3 Exact 4D Euclidean BD Form Factor
# ---------------------------------------------------------------------------
def F_BD_exact_4d(z: float) -> float:
    """
    Exact 4D Euclidean Benincasa-Dowker (BD) momentum-space operator
    l_eps^2 F_BD(z) with z = l_eps^2 k_E^2, evaluated by numerical quadrature
    over proper time t = tau / l_eps (x = (pi/24) t^4).
    """
    sqz = np.sqrt(z)

    def integrand(t: float) -> float:
        x = (np.pi / 24.0) * t**4
        P = 1.0 - 9.0 * x + 8.0 * x**2 - (4.0 / 3.0) * x**3
        return (t**2 / sqz) * kv(1, sqz * t) * np.exp(-x) * P

    # Cutoff adapts cleanly so exp(-x) and K_1(sqrt(z)*t) are both negligible
    t_max = min(14.0, 40.0 / sqz + 6.0)
    val, _ = quad(integrand, 0.0, t_max, epsabs=1e-11, epsrel=1e-9, limit=250)
    return (4.0 / np.sqrt(6.0)) * (1.0 - 4.0 * np.pi * val)


def make_fig11(out_dir: str) -> str:
    z = np.logspace(-2, 2, 160)
    f_bd = np.array([F_BD_exact_4d(zi) for zi in z])
    h_exact = (z - f_bd) / (z**2)

    # 1. Log-interpolating AS FRG (exact verified parameters from Bridge 3)
    A_log, c_log = 0.3362, 1.6979
    h_log = A_log * np.log(1.0 + (c_log**2) / z)
    rel_log = (h_log - h_exact) / h_exact * 100.0
    rms_log = np.sqrt(np.mean(rel_log**2))

    # 2. Pade A / (1 + z / c^2) fitted by relative least squares
    res_pade = least_squares(
        lambda p: (p[0] / (1.0 + z / p[1]**2) - h_exact) / h_exact,
        x0=[1.5, 0.75],
    )
    A_p, c_p = res_pade.x
    h_pade = A_p / (1.0 + z / c_p**2)
    rel_pade = (h_pade - h_exact) / h_exact * 100.0
    rms_pade = np.sqrt(np.mean(rel_pade**2))

    # 3. KRS tanh form factor A * tanh(c^2 / z) fitted by relative least squares
    res_krs = least_squares(
        lambda p: (p[0] * np.tanh(p[1]**2 / z) - h_exact) / h_exact,
        x0=[1.3, 0.8],
    )
    A_k, c_k = res_krs.x
    h_krs = A_k * np.tanh(c_k**2 / z)
    rel_krs = (h_krs - h_exact) / h_exact * 100.0
    rms_krs = np.sqrt(np.mean(rel_krs**2))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.8, 6.2), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.08},
    )

    # Top panel: Log-log form factor
    ax1.loglog(z, h_exact, color="black", lw=2.4,
               label=r"Exact 4D Euclidean BD: $h_{\mathrm{BD}}(z) = (z - \ell_\varepsilon^2 F_{\mathrm{BD}}(z))/z^2$",
               zorder=4)
    ax1.loglog(z, h_log, color=PALETTE["teal"], lw=1.9, ls="--",
               label=rf"Log-interp. AS FRG: $A\ln(1+c^2/z)$ ($A={A_log:.4f},\,c={c_log:.4f}$; RMS {rms_log:.2f}%)",
               zorder=5)
    ax1.loglog(z, h_pade, color=PALETTE["blue"], lw=1.6, ls="-.",
               label=rf"Padé: $A/(1+z/c^2)$ (fit RMS {rms_pade:.2f}%; ref. 15.23%)",
               zorder=3)
    ax1.loglog(z, h_krs, color=PALETTE["red"], lw=1.6, ls=":",
               label=rf"KRS $\tanh$: $A\tanh(c^2/z)$ (fit RMS {rms_krs:.2f}%; ref. 28.38%)",
               zorder=2)

    ax1.set_ylabel(r"Effective form factor $h_{\mathrm{BD}}(z)$")
    ax1.set_title(r"Bridge 3: Exact 4D Euclidean BD Form Factor vs. Analytic FRG Ansätze")
    ax1.grid(True, which="major", ls=":", lw=0.6, alpha=0.6)
    ax1.grid(True, which="minor", ls=":", lw=0.35, alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.0)

    # Bottom panel: Relative residual %
    ax2.axhline(0.0, color="black", lw=1.0, ls="-", zorder=2)
    ax2.axhspan(-5.0, 5.0, color=PALETTE["teal"], alpha=0.08, zorder=0)
    ax2.semilogx(z, rel_log, color=PALETTE["teal"], lw=1.9, ls="--",
                 label=rf"Log-RG (RMS {rms_log:.2f}%)")
    ax2.semilogx(z, rel_pade, color=PALETTE["blue"], lw=1.5, ls="-.",
                 label=rf"Padé (RMS {rms_pade:.2f}%)")
    ax2.semilogx(z, rel_krs, color=PALETTE["red"], lw=1.5, ls=":",
                 label=rf"KRS $\tanh$ (RMS {rms_krs:.2f}%)")

    ax2.set_xlim(1e-2, 1e2)
    ax2.set_ylim(-56.0, 52.0)
    ax2.set_xlabel(r"Dimensionless Euclidean momentum squared $z = \ell_\varepsilon^2 k_E^2$")
    ax2.set_ylabel(r"Rel. residual (%)")
    ax2.grid(True, which="major", ls=":", lw=0.6, alpha=0.6)
    ax2.legend(loc="lower left", fontsize=7.6, ncol=3)

    fig.tight_layout()
    out_path = os.path.join(out_dir, "fig11_bridge3_form_factor.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 12: UV Wavepacket Window & Complex s-Plane Pole Trajectory
# ---------------------------------------------------------------------------
def make_fig12(out_dir: str) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8),
                                   gridspec_kw={"width_ratios": [1.14, 1.0]})

    # --- Left panel: Log-scale physical UV wavepacket width window (Agent 9)
    sigma_heis = 1.194e-2
    sigma_frg = 5.627e-2
    sigma_pl = 1.414
    sigma_crit = 1.554e10

    # Horizontal interval bands stacked cleanly
    rows = [
        (3, sigma_heis, sigma_crit, PALETTE["blue"],
         f"Heisenberg lower bound\n" + r"$\sigma_{\min}=1.194\times10^{-2}\,M_{\mathrm{Pl}}^{-2}$"
         + " (12.1 dec.)"),
        (2, sigma_frg, sigma_crit, PALETTE["teal"],
         f"FRG lower bound\n" + r"$\sigma_{\min}=5.627\times10^{-2}\,M_{\mathrm{Pl}}^{-2}$"
         + " (11.4 dec.)"),
        (1, sigma_pl, sigma_crit, PALETTE["green"],
         f"Planck-area lower bound\n" + r"$\sigma_{\min}=1.414\,M_{\mathrm{Pl}}^{-2}$"
         + " (10.0 dec.)"),
    ]

    ax1.axvspan(sigma_pl, sigma_crit, color=PALETTE["green"], alpha=0.10, zorder=0,
                label="Strict PASS window (10.04 dec.)")
    ax1.axvspan(sigma_heis, sigma_pl, color=PALETTE["blue"], alpha=0.07, zorder=0,
                label="Extended window (to 12.11 dec.)")

    for y, s_min, s_max, col, txt in rows:
        ax1.plot([s_min, s_max], [y, y], color=col, lw=6.0, solid_capstyle="butt", alpha=0.82, zorder=3)
        ax1.scatter([s_min], [y], s=58, color=col, edgecolor="white", lw=0.8, zorder=5)
        ax1.scatter([s_max], [y], s=58, color=PALETTE["red"], edgecolor="white", lw=0.8, zorder=5)
        ax1.text(np.sqrt(s_min * s_max), y + 0.23, txt, ha="center", va="bottom",
                 fontsize=7.8, color="#1F2933", fontweight="medium")

    ax1.axvline(sigma_crit, color=PALETTE["red"], ls="--", lw=1.8, zorder=4)
    ax1.text(sigma_crit * 0.60, 0.14,
             r"$\sigma_{\mathrm{crit}} = 1.554 \times 10^{10}\,M_{\mathrm{Pl}}^{-2}$"
             "\n(Starobinsky UV wall)",
             ha="right", va="bottom", fontsize=7.8, color=PALETTE["red"], fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FDF2F2", ec=PALETTE["red"], lw=0.8))

    # Bracket annotating total 10-12 decade window
    ax1.annotate("", xy=(sigma_crit, 0.64), xytext=(sigma_pl, 0.64),
                 arrowprops=dict(arrowstyle="<->", color=PALETTE["green"], lw=1.4))
    ax1.text(np.sqrt(sigma_pl * sigma_crit), 0.56, "10.04 decades PASS",
             ha="center", va="top", fontsize=7.8, color=PALETTE["green"], fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xlim(1e-3, 1.5e11)
    ax1.set_ylim(0.05, 3.88)
    ax1.set_yticks([])
    ax1.set_xticks([1e-2, 1e0, 1e2, 1e4, 1e6, 1e8, 1e10])
    ax1.set_xlabel(r"Wavepacket area/width $\sigma$ [$M_{\mathrm{Pl}}^{-2}$]")
    ax1.set_title(r"(a) Starobinsky Inflation UV Wavepacket Window (Agent 9)")
    ax1.grid(True, which="major", axis="x", ls=":", lw=0.55, alpha=0.6)
    ax1.legend(loc="upper left", fontsize=7.5)

    # --- Right panel: Complex s-plane pole trajectory (Agent 4 Form A n=2)
    # Dimensionless pole equation: w^2 - alpha * w + 1 = 0, alpha = 2 * c_W * k_UV^2
    alpha_cc = np.linspace(0.1, 2.0, 200)
    re_cc = alpha_cc / 2.0
    im_cc = np.sqrt(4.0 - alpha_cc**2) / 2.0

    alpha_real = np.linspace(2.0, 3.0, 120)
    re_plus = (alpha_real + np.sqrt(alpha_real**2 - 4.0)) / 2.0
    re_minus = (alpha_real - np.sqrt(alpha_real**2 - 4.0)) / 2.0

    ax2.axhline(0.0, color="#8A959E", lw=0.8, zorder=1)
    ax2.axvline(0.0, color="#8A959E", lw=0.8, zorder=1)

    # Faint unit circle guide
    theta = np.linspace(-np.pi / 2, np.pi / 2, 200)
    ax2.plot(np.cos(theta), np.sin(theta), color="#CBD2D9", lw=1.0, ls=":", zorder=1)

    # Lee-Wick complex conjugate pair (0 < alpha < 2)
    ax2.plot(re_cc, im_cc, color=PALETTE["blue"], lw=2.3, zorder=3,
             label=r"Lee–Wick pair ($0 < \alpha < 2$)")
    ax2.plot(re_cc, -im_cc, color=PALETTE["blue"], lw=2.3, zorder=3)

    # Arrows indicating increasing alpha along complex arcs
    for sign in (1.0, -1.0):
        idx0, idx1 = 90, 108
        ax2.annotate("", xy=(re_cc[idx1], sign * im_cc[idx1]),
                     xytext=(re_cc[idx0], sign * im_cc[idx0]),
                     arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue"], lw=1.7),
                     zorder=4)

    # Real ghost split (alpha > 2)
    ax2.plot(re_plus, np.zeros_like(re_plus), color=PALETTE["red"], lw=2.5, zorder=3,
             label=r"Real ghost split ($\alpha > 2$)")
    ax2.plot(re_minus, np.zeros_like(re_minus), color=PALETTE["red"], lw=2.5, zorder=3)
    ax2.annotate("", xy=(2.22, 0.0), xytext=(1.75, 0.0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["red"], lw=1.7), zorder=4)
    ax2.annotate("", xy=(0.48, 0.0), xytext=(0.76, 0.0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["red"], lw=1.7), zorder=4)

    # Endpoints alpha = 0.1, alpha = 2.0 (dipole ghost), alpha = 3.0
    ax2.scatter([re_cc[0], re_cc[0]], [im_cc[0], -im_cc[0]], s=46,
                color=PALETTE["teal"], edgecolor="black", lw=0.7, zorder=6,
                label=r"$\alpha = 0.1$ start")
    ax2.scatter([1.0], [0.0], s=110, marker="X", color=PALETTE["amber"],
                edgecolor="black", lw=0.8, zorder=7,
                label=r"Dipole ghost ($\alpha = 2$)")
    ax2.scatter([re_plus[-1], re_minus[-1]], [0.0, 0.0], s=48, marker="s",
                color=PALETTE["red"], edgecolor="black", lw=0.7, zorder=6,
                label=r"$\alpha = 3.0$ end")

    ax2.text(re_cc[0] + 0.06, im_cc[0] + 0.04, r"$\alpha=0.1$", fontsize=7.6,
             color=PALETTE["teal"], fontweight="bold")
    ax2.text(re_cc[0] + 0.06, -im_cc[0] - 0.10, r"$\alpha=0.1$", fontsize=7.6,
             color=PALETTE["teal"], fontweight="bold")
    ax2.annotate(r"$\alpha=2$ (dipole)",
                 xy=(1.03, 0.04), xytext=(1.22, 0.28),
                 fontsize=7.7, ha="left", va="bottom",
                 color="#8A5200", fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color="#8A5200", lw=1.0))
    ax2.text(re_plus[-1] - 0.02, -0.14, r"$\alpha=3.0$", fontsize=7.6,
             ha="center", va="top", color=PALETTE["red"], fontweight="bold")
    ax2.text(re_minus[-1], -0.14, r"$\alpha=3.0$", fontsize=7.6,
             ha="center", va="top", color=PALETTE["red"], fontweight="bold")

    ax2.set_xlim(-0.12, 2.85)
    ax2.set_ylim(-1.24, 1.24)
    ax2.set_xlabel(r"$\mathrm{Re}(s / k_{\mathrm{UV}}^2)$")
    ax2.set_ylabel(r"$\mathrm{Im}(s / k_{\mathrm{UV}}^2)$")
    ax2.set_title(r"(b) Form A ($n=2$) Propagator Poles ($\alpha = 2 c_W k_{\mathrm{UV}}^2$)")
    ax2.grid(True, ls=":", lw=0.55, alpha=0.55)
    ax2.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout(w_pad=2.3)
    out_path = os.path.join(out_dir, "fig12_uv_window_and_scattering.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out_path


def main() -> None:
    configure_style()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    paths = [
        make_fig9(out_dir),
        make_fig10(out_dir),
        make_fig11(out_dir),
        make_fig12(out_dir),
    ]
    for p in paths:
        size_kb = os.path.getsize(p) / 1024.0
        print(f"Saved: {os.path.basename(p)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
