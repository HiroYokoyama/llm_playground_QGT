import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT_DIR = '/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate'
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.0,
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
# FIG 17: Wave 15-17 Weyl Curvature Detection & Universal UV No-Go
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={'width_ratios': [1.08, 1.0]})

# Panel A: Zero-shear Schwarzschild & Kasner Weyl Detection SNR
labels_a = [
    'Weak Schw.\n(M/r0=0.20,\ncapped)',
    'Schw. Tidal\n(√K τ²=2.38,\nuncapped)',
    'Schw. Tidal\n(√K τ²=3.35,\nraw)',
    'Schw. Tidal\n(√K τ²=3.35,\njoint-res)',
    'Kasner\n(N=3000,\ncapped)',
    'Kasner\n(N=5000,\nuncapped)'
]
snrs_a = [1.30, 3.99, 6.31, 6.17, 5.52, 27.2]
errs_a = [0.0, 0.83, 0.0, 0.0, 0.0, 2.7]  # range indicator for 3.16-3.99 & 24.5-29.9
colors_a = [SLATE, TEAL, NAVY, NAVY, GOLD, GREEN]
x_a = np.arange(len(labels_a))

bars = ax1.bar(x_a, snrs_a, color=colors_a, width=0.62, edgecolor='white', linewidth=0.8)
ax1.axhline(3.0, color=CORAL, linestyle='--', linewidth=1.1, label='3σ detection threshold')
ax1.axhline(5.0, color=CRIMSON, linestyle=':', linewidth=1.2, label='5σ discovery threshold')

val_texts = ['1.30σ\n(null)', '3.16–3.99σ', '6.31σ\n(p=9e-9)', '6.17σ\n(p=1.5e-8)', '5.52σ\n(R²=0.916)', '24.5–29.9σ\n(R²≥0.978)']
for i, (b, txt) in enumerate(zip(bars, val_texts)):
    h = b.get_height()
    ax1.text(b.get_x() + b.get_width()/2, h + 0.65, txt, ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#1A202C')

ax1.set_xticks(x_a)
ax1.set_xticklabels(labels_a, fontsize=7.6)
ax1.set_ylabel('|t-statistic| (Detection Significance, σ)')
ax1.set_ylim(0, 33.5)
ax1.set_title('(a) 4D Causal-Set Weyl Detector (W15-A4, W16-A1, W17-A1)')
ax1.legend(loc='upper left', frameon=True, framealpha=0.9)

# Panel B: Universal UV No-Go Theorem for Smooth L1 Retarded Kernels (W16-A7, W17-A2)
Lam = np.logspace(0, 2.2, 120)
# Asymptotic 1-loop scaling P_raw(Lambda) normalized at Lambda=1
# Smooth L1 kernels have F_inf != 0 -> G_inf != 0 -> P_raw ~ c * Lambda^6
p_gt = 0.085 * (Lam**6)
p_m1 = 0.042 * (Lam**6)
p_m2 = 0.055 * (Lam**6)
# Discrete M=6 ASS kernel saturates to P_raw = 0.0797
p_ass = 0.0797 * (1.0 - np.exp(-0.35 * Lam**2))

ax2.loglog(Lam, p_gt, color=CRIMSON, linewidth=2.0, label='F_GT (G_∞=13/14): P_raw ∝ Λ⁶ (FAIL)')
ax2.loglog(Lam, p_m2, color=CORAL, linewidth=1.8, linestyle='--', label='Smooth L¹ (m=2, N_neg=0.321): ∝ Λ⁶ (FAIL)')
ax2.loglog(Lam, p_m1, color=PURPLE, linewidth=1.8, linestyle='-.', label='Smooth L¹ (m=1, a₄=-0.01): ∝ Λ⁶ (FAIL)')
ax2.loglog(Lam, p_ass, color=GREEN, linewidth=2.3, label='Discrete M=6 ASS: P_raw = 0.0797 (UV-finite)')
ax2.axhline(1.0, color=SLATE, linestyle=':', linewidth=1.2, label='Perturbativity bound P_raw = 1')

ax2.annotate('Universal No-Go:\nF_∞ = [4/(m+2)] Q(2)/Q(3) < ∞\n⇒ G_∞ ≠ 0 ⇒ Λ⁶ UV blow-up',
             xy=(18, 0.055 * 18**6), xytext=(2.2, 2e7),
             arrowprops=dict(arrowstyle='->', color=CRIMSON, lw=1.1),
             fontsize=7.8, bbox=dict(boxstyle='round,pad=0.3', fc='#FFF5F5', ec=CRIMSON, lw=0.8))

ax2.annotate('UV-finite saturation\n(0.0797, discrete ASS)',
             xy=(40, 0.0797), xytext=(12, 5e-3),
             arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.1),
             fontsize=7.8, bbox=dict(boxstyle='round,pad=0.3', fc='#F0FFF4', ec=GREEN, lw=0.8))

ax2.set_xlabel('UV Momentum Cutoff Λ / M_Pl')
ax2.set_ylabel('1-Loop Perturbativity Proxy P_raw(Λ)')
ax2.set_ylim(1e-3, 1e12)
ax2.set_title('(b) Universal UV No-Go for Smooth L¹ Kernels (W16-A7, W17-A2)')
ax2.legend(loc='lower right', frameon=True, framealpha=0.92, fontsize=7.3)

plt.tight_layout(pad=1.3)
plt.savefig(os.path.join(OUT_DIR, 'fig17_w15_17_weyl_and_uv_nogo.png'), dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# FIG 18: Evaporating MM Remnant Convergence & chi=4 Baby-Universe TN
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

# Panel A: Evaporating 4D Kruskal MM Remnant Convergence Orders (W17-A5)
obs_names = ['r_min\n(1.21723)', 'A_AH(48)\n(38.0437)', 'K_core(48)\n(5.20026)', 'B_v @ u_0\n(outer)', 'Global B_v\n(core r<2)']
orders = [2.03, 2.18, 1.84, 2.02, 0.70]
cols_o = [NAVY, NAVY, TEAL, GREEN, CORAL]
x_o = np.arange(len(obs_names))

bars_o = ax1.bar(x_o, orders, color=cols_o, width=0.58, edgecolor='white')
ax1.axhline(2.0, color=SLATE, linestyle='--', linewidth=1.2, label='Exact 2nd-order (p = 2.0)')
ax1.axhspan(1.8, 2.2, color=TEAL, alpha=0.08)

ann_o = ['p = 2.03\n(±0.005%)', 'p = 2.18\n(±0.003%)', 'p = 1.81–1.86\n(±0.014%)', 'p = 2.00–2.04\n(exact)', 'p = 0.42–0.97\n(∂_v G_eff core)']
for b, txt in zip(bars_o, ann_o):
    h = b.get_height()
    ax1.text(b.get_x() + b.get_width()/2, h + 0.06, txt, ha='center', va='bottom', fontsize=7.6, fontweight='bold')

ax1.set_xticks(x_o)
ax1.set_xticklabels(obs_names, fontsize=8.0)
ax1.set_ylabel('Observed Convergence Order p (N_v = 200, 400, 800)')
ax1.set_ylim(0, 2.65)
ax1.set_title('(a) Evaporating 4D Kruskal MM Remnant Convergence (W17-A5)')
ax1.legend(loc='upper right', frameon=True)

# Panel B: Dynamical Haar Baby-Universe TN Petz Fidelity & Bekenstein Audit (W15-A8, W16-A6, W17-A6)
stages = ['χ=2\n(1-stage,\nW15-A8)', 'χ=3\n(1-stage,\nW15-A8)', 'χ=4\n(1-stage,\nW15-A8)', 'χ=2,3\n(2–3 stage,\nW16-A6)', 'χ=4\n(2–3 stage,\nW17-A6)']
f_petz = [0.96325, 0.98623, 0.99446, 0.99620, 1.00000]
x_p = np.arange(len(stages))

ax2.plot(x_p, f_petz, marker='o', markersize=7.5, linewidth=2.2, color=NAVY, label='F_Petz(R ∪ R_hor)')
ax2.fill_between(x_p, [0.95]*len(x_p), f_petz, color=TEAL, alpha=0.12)
ax2.axhline(1.0, color=GREEN, linestyle=':', linewidth=1.1, label='Exact unitarity (F = 1.0)')

for xi, yi in zip(x_p, f_petz):
    offset = -0.0045 if xi == 4 else 0.0022
    va = 'top' if xi == 4 else 'bottom'
    ax2.text(xi, yi + offset, f'{yi:.5f}', ha='center', va=va, fontsize=8.0, fontweight='bold', color=NAVY)

ax2.text(0.04, 0.12,
         'Cumulative Bekenstein Audit:\n'
         '• 0 / 9,777 violations (W15–W17)\n'
         '• Global purity ≤ 2.8×10⁻¹⁵ (χ=4)\n'
         '• Super-additivity: I(R:B_all)/ΣI = 1.138\n'
         '• N=12 scrambling: γ_scr = 0.22–0.26',
         transform=ax2.transAxes, fontsize=7.8,
         bbox=dict(boxstyle='round,pad=0.35', fc='#F7FAFC', ec=NAVY, lw=0.8))

ax2.set_xticks(x_p)
ax2.set_xticklabels(stages, fontsize=7.8)
ax2.set_ylabel('Petz Interior Recovery Fidelity F_Petz')
ax2.set_ylim(0.950, 1.006)
ax2.set_title('(b) χ=4 Baby-Universe TN Unitarity & Petz Recovery (W15–W17)')
ax2.legend(loc='lower right', frameon=True)

plt.tight_layout(pad=1.3)
plt.savefig(os.path.join(OUT_DIR, 'fig18_w15_17_evap_mm_and_chi4_bu.png'), dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# FIG 19: Rotating F5^PF QNM/Ergoregion & FRG/Higgs-Starobinsky Gap
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

# Panel A: Rotating F5^PF QNM Shifts at a=0.99, 98% l_max (W16-A8 vs W17-A8)
cats_q = ['Re(ω) Shift\n(Eikonal\nW16-A8)', 'Re(ω) Shift\n(2+1D s=-2\nW17-A8)', 'Im(ω) Shift\n(Eikonal\nW16-A8)', 'Im(ω) Shift\n(2+1D s=-2\nW17-A8)']
vals_q = [8.08, 6.55, -77.58, -39.54]
cols_q = [TEAL, NAVY, CORAL, CRIMSON]
x_q = np.arange(len(cats_q))

bars_q = ax1.bar(x_q, vals_q, color=cols_q, width=0.56, edgecolor='white')
ax1.axhline(0, color='#1A202C', linewidth=0.9)

for b, v in zip(bars_q, vals_q):
    va = 'bottom' if v >= 0 else 'top'
    dy = 2.0 if v >= 0 else -2.5
    ax1.text(b.get_x() + b.get_width()/2, v + dy, f'{v:+.2f}%', ha='center', va=va, fontsize=8.2, fontweight='bold')

ax1.text(0.03, 0.06,
         'Rotating F5^PF Horizon & Ergoregion Bounds:\n'
         '• Extremal horizon limit at a=0.99: ℓ_max/M = 0.03018\n'
         '• Horizonless (ℓ/M=0.05, a=0.99): UNSTABLE\n'
         '  Im(ωM) = +1.24×10⁻⁵ ⇒ τ_inst ≈ 4.0 s (10 M_⊙)\n'
         '• Early echo train in 2+1D TD: Δt_echo = 9.0 M',
         transform=ax1.transAxes, fontsize=7.5,
         bbox=dict(boxstyle='round,pad=0.35', fc='#FFF5F5', ec=CRIMSON, lw=0.8))

ax1.set_xticks(x_q)
ax1.set_xticklabels(cats_q, fontsize=7.8)
ax1.set_ylabel('Fractional QNM Shift vs Kerr GR (%)')
ax1.set_ylim(-95, 22)
ax1.set_title('(a) Rotating F5^PF QNMs & Ergoregion Instability (W16–W17)')

# Panel B: FRG c_R(k_inf) Gap vs Starobinsky & Higgs-Starobinsky Coupling
models_f = ['SM R+R²+C²\n(3 schemes,\nW15-A1)', 'SM + 48 Gauge\n+ 17 BSM Max\n(W16-A4)', 'Starobinsky\nTarget c_R\n(5×10⁸)', 'Higgs-Starob.\nReq. ξ_*\n(W16/W17-A4)']
log_vals = [np.log10(0.0125), np.log10(0.0468), np.log10(5e8), np.log10(5190)]
cols_f = [SLATE, CORAL, GREEN, NAVY]
x_f = np.arange(len(models_f))

bars_f = ax2.bar(x_f, log_vals, color=cols_f, width=0.56, edgecolor='white')
ax2.axhline(0, color='#1A202C', linewidth=0.9)

f_labels = ['1.2–1.3×10⁻²\n(#rel=2)', '≤4.68×10⁻²\n(#rel=2)', '5.0×10⁸\n(10.7 dec gap)', '4261–6121\n(θ_ξ=1.5e-4)']
for b, lv, txt in zip(bars_f, log_vals, f_labels):
    va = 'bottom' if lv >= 0 else 'top'
    dy = 0.25 if lv >= 0 else -0.30
    ax2.text(b.get_x() + b.get_width()/2, lv + dy, txt, ha='center', va=va, fontsize=7.6, fontweight='bold')

ax2.annotate('Irreducible UV BC:\ns-factor cures Landau pole,\n(n_s, r) = (0.96314, 0.00412)\nm_2 = 1.236 M_Pl',
             xy=(3, np.log10(5190)), xytext=(1.55, 5.5),
             arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.1),
             fontsize=7.5, bbox=dict(boxstyle='round,pad=0.3', fc='#EBF8FF', ec=NAVY, lw=0.8))

ax2.set_xticks(x_f)
ax2.set_xticklabels(models_f, fontsize=7.7)
ax2.set_ylabel('log₁₀(Dimensionless Coupling Value)')
ax2.set_ylim(-3.6, 10.6)
ax2.set_title('(b) Non-Perturbative FRG c_R Gap & Higgs ξ_* (W15–W17)')

plt.tight_layout(pad=1.3)
plt.savefig(os.path.join(OUT_DIR, 'fig19_w16_17_rotating_f5pf_and_frg.png'), dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# FIG 20: Echo Sensitivity Floor (ET+CE / LISA) & 6-Sector Scale Bridge
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={'width_ratios': [1.08, 1.0]})

# Panel A: 5-yr ET+CE & LISA 5-sigma Population Reflectivity Floor R0^pop
echo_labels = [
    'ET+CE Ideal\nCoh. (Hier)',
    'ET+CE Ideal\nCoh. (Unim)',
    'ET+CE Net Bank\nIMR (Unim)',
    'ET+CE Net Bank\nIMR (Hier)',
    'ET+CE Blind\nIncoherent',
    'LISA Net\n(Hier)',
    'LISA Net\n(Unim)'
]
r0_vals = [0.0201, 0.0274, 0.07188, 0.09425, 0.1279, 0.1450, 0.2780]
cols_e = [TEAL, TEAL, NAVY, NAVY, GOLD, PURPLE, PURPLE]
x_e = np.arange(len(echo_labels))

bars_e = ax1.barh(x_e, r0_vals, color=cols_e, height=0.62, edgecolor='white')
ax1.axvline(0.10, color=CRIMSON, linestyle='--', linewidth=1.1, label='R₀ = 0.10 benchmark')

for b, v in zip(bars_e, r0_vals):
    ax1.text(v + 0.006, b.get_y() + b.get_height()/2, f'{v:.4f}', va='center', ha='left', fontsize=7.8, fontweight='bold')

ax1.text(0.45, 0.06,
         'Microscopic R₀ Mechanisms (W17-A10):\n'
         '• OWA Boltzmann (p=1): R₀ = 1.00 (detectable)\n'
         '• χ=4 BM (α₄=4 ln 4): |R|=e^(-πg), σ_φ=2.55 rad\n'
         '• Classical F5^PF bounce: R₀ ≡ 0 (FAIL)',
         transform=ax1.transAxes, fontsize=7.3,
         bbox=dict(boxstyle='round,pad=0.3', fc='#F7FAFC', ec=SLATE, lw=0.8))

ax1.set_yticks(x_e)
ax1.set_yticklabels(echo_labels, fontsize=7.8)
ax1.invert_yaxis()
ax1.set_xlabel('5σ Population Reflectivity Floor R₀^pop')
ax1.set_xlim(0, 0.355)
ax1.set_title('(a) ET+CE & LISA Echo Sensitivity Floors (W15–W17)')
ax1.legend(loc='upper right', frameon=True, fontsize=7.6)

# Panel B: 6-Sector Planck-Scale Bridge Consistency Audit (W16-A10)
bridges = [
    'B1: FRG m₂⁻¹\n(1.62 M_P)',
    'B2: Padé vs σ_crit\n(1.535×)',
    'B3: CSet ℓ_ε\n(1.034 ℓ_P)',
    'B4: ℓ_BH / ℓ_MM\n(1.558×)',
    'B5: χ=4 Petz vs MM\n(1.29 vs 1.31 ℓ_P)',
    'T1: FRG c_R Gap\n(10.66 decades)',
    'T2: Geom. R₀ Gap\n(37.5 decades)'
]
decades = [np.log10(1.616), np.log10(1.535), np.log10(1.034), np.log10(1.558), np.log10(1.31/1.286), 10.66, 37.5]
cols_b = [GREEN, GREEN, GREEN, GREEN, GREEN, CORAL, CRIMSON]
x_b = np.arange(len(bridges))

bars_b = ax2.barh(x_b, decades, color=cols_b, height=0.60, edgecolor='white')
ax2.axvline(1.0, color=SLATE, linestyle='--', linewidth=1.1, label='1-decade O(1) unification bound')

for b, d in zip(bars_b, decades):
    lbl = f'{d:.2f} dec' if d >= 1.0 else f'{10**d:.2f}× (O(1))'
    ax2.text(d + 0.6, b.get_y() + b.get_height()/2, lbl, va='center', ha='left', fontsize=7.6, fontweight='bold')

ax2.set_yticks(x_b)
ax2.set_yticklabels(bridges, fontsize=7.8)
ax2.invert_yaxis()
ax2.set_xlabel('Scale Discrepancy |log₁₀(Ratio)| (Decades)')
ax2.set_xlim(0, 46.5)
ax2.set_title('(b) 6-Sector Planck-Scale Bridge Audit (W16-A10)')
ax2.legend(loc='lower right', frameon=True, fontsize=7.6)

plt.tight_layout(pad=1.3)
plt.savefig(os.path.join(OUT_DIR, 'fig20_w16_17_echo_bank_and_scales.png'), dpi=300, bbox_inches='tight')
plt.close()

print("Generated fig17..fig20 successfully.")
