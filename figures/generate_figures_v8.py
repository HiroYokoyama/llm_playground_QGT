import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = '/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate'
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.2,
    'axes.titlesize': 10.2,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.2,
    'xtick.labelsize': 8.2,
    'ytick.labelsize': 8.2,
    'legend.fontsize': 7.8,
    'figure.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
})

NAVY = '#1B365D'
TEAL = '#008080'
CORAL = '#D95F02'
CRIMSON = '#B22222'
SLATE = '#4A5568'
GOLD = '#C59B27'
PURPLE = '#6B46C1'
GREEN = '#2E7D32'

# =====================================================================
# FIG 21: chi=4 Chaotic Phase Coherence Cure & OWA Ergoregion Quenching
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

# Panel A: W18-A1 Inter-spin phase dispersion sigma_phi vs chaos ratio eta
eta_vals = [0.00, 0.05, 0.15, 0.25, 0.50, 0.75, 1.00]
sig_phi = [0.5670, 0.5351, 0.3617, 0.1143, 0.1142, 0.0970, 0.0521]

ax1.plot(eta_vals, sig_phi, marker='o', linewidth=2.2, markersize=6.8, color=NAVY, label='χ=4 Brickwork + BM (κ_rad=0.25)')
ax1.axhline(2.55, color=CRIMSON, linestyle='--', linewidth=1.3, label='Pure BM W17 (σ_φ = 2.55 rad, incoherent)')
ax1.axhspan(0.005, 0.202, color=GREEN, alpha=0.14, label='OWA coherence band [0.005, 0.202] rad')

ax1.annotate('95.5%–98.0% reduction!\nσ_φ = 0.052–0.114 rad\n(inside OWA window)',
             xy=(0.50, 0.1142), xytext=(0.32, 1.15),
             arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.2),
             fontsize=7.8, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', fc='#F0FFF4', ec=GREEN, lw=0.8))

ax1.set_xlabel('Intra-Shell Chaos Ratio η = σ_ch / ΔE_BM')
ax1.set_ylabel('Inter-Spin Phase Dispersion σ_φ (rad)')
ax1.set_ylim(-0.05, 2.85)
ax1.set_title('(a) Chaotic Level Repulsion Cures BM Dephasing (W18-A1)')
ax1.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=7.4)

# Panel B: W18-A2 Exact OWA Ergoregion Quenching & Stable+Observable Window
spins = ['a = 0.70', 'a = 0.90', 'a = 0.99']
x_s = np.arange(len(spins))
w = 0.26
r0_crit_owa = [1.0155, 1.0329, 1.1162]
r0_crit_flat = [0.9996, 0.9718, 0.8030]
r0_eff_obs = [0.1482, 0.4444, 0.3724]

b1 = ax2.bar(x_s - w, r0_crit_owa, width=w, color=GREEN, label='R₀,crit (OWA T_eff=T_H): >1 ⇒ 100% Stable')
b2 = ax2.bar(x_s, r0_crit_flat, width=w, color=SLATE, label='R₀,crit (Flat mirror T_eff=∞)')
b3 = ax2.bar(x_s + w, r0_eff_obs, width=w, color=NAVY, label='R₀,eff(ω_220) at R₀=1 (Stable + Observable)')

ax2.axhline(1.0, color=GREEN, linestyle=':', linewidth=1.1)
ax2.axhspan(0.0719, 0.0943, color=CORAL, alpha=0.22, label='5-yr ET+CE 5σ floor (0.072–0.094)')

for bars_g in (b1, b2, b3):
    for b in bars_g:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 0.02, f'{h:.3f}', ha='center', va='bottom', fontsize=7.2, fontweight='bold')

ax2.set_xticks(x_s)
ax2.set_xticklabels(spins)
ax2.set_ylabel('Reflectivity Amplitude R₀ / R₀,eff')
ax2.set_ylim(0, 1.32)
ax2.set_title('(b) OWA Ergoregion Quenching & ET+CE Window (W18-A2)')
ax2.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=7.2)

plt.tight_layout(pad=1.3)
plt.savefig(os.path.join(OUT_DIR, 'fig21_w18_chaos_echo_and_ergoregion.png'), dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# FIG 22: Exact Null-Geodesic Weyl Survival & Covariant Core Bianchi
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

# Panel A: W18-A5 Exact Null Geodesics vs Fermat-1 on Schwarzschild
taus = [1.50, 1.80, 2.00, 2.20, 2.40]
sym_ex = [0.16, -0.71, -2.08, -3.24, -4.09]
sym_f1 = [-1.84, -2.62, -4.33, -4.34, -7.11]
past_ex = [-0.93, -2.34, -1.39, -2.99, -4.68]

ax1.plot(taus, sym_ex, marker='o', linewidth=2.3, color=NAVY, label='Exact Null Rays: spec_sym (strictly monotonic)')
ax1.plot(taus, past_ex, marker='s', linewidth=2.0, linestyle='-.', color=TEAL, label='Exact Null Rays: spec_past (peaks -4.68σ)')
ax1.plot(taus, sym_f1, marker='^', linewidth=1.8, linestyle='--', color=CRIMSON, alpha=0.85, label='1-Mode Fermat: spec_sym (1.1–3.0σ bias)')
ax1.axhline(-3.0, color=CORAL, linestyle=':', linewidth=1.2, label='3σ threshold')

ax1.annotate('Exact survival:\n-4.09σ (sym), -4.68σ (past)\nmax LUT err = 0.0027%',
             xy=(2.40, -4.68), xytext=(1.56, -6.55),
             arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.1),
             fontsize=7.6, bbox=dict(boxstyle='round,pad=0.3', fc='#EBF8FF', ec=NAVY, lw=0.8))

ax1.set_xlabel('Proper Time τ (Strong-Tidal Schwarzschild M/ρ₀ = 0.40)')
ax1.set_ylabel('Jointly Residualized Welch t-statistic (σ)')
ax1.set_ylim(-7.8, 1.0)
ax1.set_title('(a) Exact Null Ray-Tracing 4D Weyl Detector (W18-A5)')
ax1.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=7.2)

# Panel B: W18-A6 Fully Covariant Core Bianchi Closure (N_v = 200, 400, 800)
Nvs = [200, 400, 800]
bv_bare_core = [4.905e-1, 4.747e-1, 4.673e-1]
bv_diff_core = [1.261e-3, 3.461e-4, 8.982e-5]
bv_int_core = [7.551e-4, 1.809e-4, 4.563e-5]
bv_int_all = [9.773e-5, 2.298e-5, 5.729e-6]

ax2.loglog(Nvs, bv_bare_core, marker='x', linewidth=2.0, linestyle='--', color=CRIMSON, label='Bare Core B_v (W17-A5, p=0.02)')
ax2.loglog(Nvs, bv_diff_core, marker='s', linewidth=2.0, color=TEAL, label='Diff Cov Core B_v (p=1.87, 1.95)')
ax2.loglog(Nvs, bv_int_core, marker='o', linewidth=2.3, color=NAVY, label='Int Cov Core B_v (p=2.06, 1.99)')
ax2.loglog(Nvs, bv_int_all, marker='D', linewidth=2.0, color=GREEN, label='Int Cov Global B_v (p=2.09, 2.00)')

# Reference N_v^-2 slope
ref_n = np.array([220, 750])
ref_y = 2.0e-5 * (ref_n / 400.0)**(-2.0)
ax2.loglog(ref_n, ref_y, color=SLATE, linestyle=':', linewidth=1.2, label='Exact O(N_v⁻²) slope')

ax2.annotate('10,241× reduction!\n99.81% was ∂_v Λ_eff(K)',
             xy=(800, 4.563e-5), xytext=(235, 1.2e-2),
             arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.1),
             fontsize=7.7, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', fc='#F0FFF4', ec=GREEN, lw=0.8))

ax2.set_xticks(Nvs)
ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax2.set_xlabel('Grid Resolution N_v')
ax2.set_ylabel('Normalized Bianchi Residual')
ax2.set_ylim(2e-6, 1.5)
ax2.set_title('(b) Fully Covariant Core Bianchi Closure (W18-A6)')
ax2.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=7.1)

plt.tight_layout(pad=1.3)
plt.savefig(os.path.join(OUT_DIR, 'fig22_w18_exact_weyl_and_cov_bianchi.png'), dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# FIG 23: Universal xi_* Naturalness No-Go & 2026-2040 Multi-Messenger Bayes
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

# Panel A: W18-A3 s-factor Self-Choking No-Go on xi_*
theta_xi = [0.000153, 0.01, 0.05, 0.10, 0.2191, 0.50, 1.00]
xi_bare = [10.48, 13.76, 41.57, 165.50, 4447.2, 1.045e7, 1.045e13]
xi_sfac = [10.44, 10.52, 10.82, 11.19, 12.02, 13.79, 16.49]

ax1.loglog(theta_xi, xi_bare, marker='s', linewidth=2.0, linestyle='--', color=CORAL, label='Bare s=1 (Hits c_R Landau pole)')
ax1.loglog(theta_xi, xi_sfac, marker='o', linewidth=2.4, color=NAVY, label='W17-A4 s-factor ON (Self-choked ≤ 16.5)')
ax1.axhspan(4261, 6121, color=GREEN, alpha=0.18, label='Required Higgs-Starobinsky ξ_* [4261, 6121]')

ax1.annotate('Even 1432× boost in θ_ξ\nis self-choked to ξ_IR ≈ 12\nby Landau-pole-curing s-factor!',
             xy=(0.2191, 12.02), xytext=(0.0005, 4e5),
             arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=1.1),
             fontsize=7.6, bbox=dict(boxstyle='round,pad=0.3', fc='#FFF5F5', ec=CRIMSON, lw=0.8))

ax1.set_xlabel('Gravitational Critical Exponent θ_ξ (W17-A4 = 1.53×10⁻⁴)')
ax1.set_ylabel('Achieved IR Coupling ξ(k_IR) from ξ(M_Pl)=10')
ax1.set_ylim(5, 1e14)
ax1.set_title('(a) Universal ξ_* Naturalness No-Go (W18-A3)')
ax1.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=7.2)

# Panel B: W18-A10 Joint 2026-2040 Multi-Messenger Log-Bayes Factors (capped display)
scenarios = ['S0: GR+Staro\n(R=0)', 'S1: ICSF Class.\n(R=0)', 'S2a: OWA\n(R₀=0.10)', 'S2b: OWA\n(R₀=0.30)', 'S3a: BM coh\n(g=0.2)']
lnB_10 = [-14.37, +14.37, +14.37, +14.37, +14.37]
lnB_21 = [-13.25, -13.25, +25.55, +60.0, -6.57]  # S2b actual +257.02 (annotated)
lnB_31 = [-0.13, -0.13, +7.34, +30.41, +0.55]

x_m = np.arange(len(scenarios))
w2 = 0.25
ax2.bar(x_m - w2, lnB_10, width=w2, color=TEAL, label='ln B₁₀ (ICSF Class. vs GR)')
ax2.bar(x_m, lnB_21, width=w2, color=NAVY, label='ln B₂₁ (OWA vs Class.)')
ax2.bar(x_m + w2, lnB_31, width=w2, color=PURPLE, label='ln B₃₁ (BM coh vs Class.)')

ax2.axhline(12.5, color=GREEN, linestyle='--', linewidth=1.1, label='±5σ Bayes threshold (±12.5)')
ax2.axhline(-12.5, color=CRIMSON, linestyle='--', linewidth=1.1)
ax2.axhline(0, color='#1A202C', linewidth=0.8)

ax2.text(3, 61.5, '+257.0\n(capped)', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=NAVY)
ax2.text(2, 26.8, '+25.6', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=NAVY)
ax2.text(0, -16.0, '-14.4 / -13.3', ha='center', va='top', fontsize=7.0, fontweight='bold', color=CRIMSON)

ax2.set_xticks(x_m)
ax2.set_xticklabels(scenarios, fontsize=7.6)
ax2.set_ylabel('Joint Log-Bayes Factor ln B_ij')
ax2.set_ylim(-25, 74)
ax2.set_title('(b) 2026–2040 Multi-Messenger Bayes Forecast (W18-A10)')
ax2.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=7.1)

plt.tight_layout(pad=1.3)
plt.savefig(os.path.join(OUT_DIR, 'fig23_w18_xi_nogo_and_bayes_matrix.png'), dpi=300, bbox_inches='tight')
plt.close()

print("Generated fig21..fig23 successfully.")
