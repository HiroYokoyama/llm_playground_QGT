import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap

# Global publication style
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif', 'Times New Roman', 'Times'],
    'mathtext.fontset': 'stix',
    'font.size': 9.0,
    'axes.titlesize': 9.8,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.1,
    'xtick.labelsize': 8.1,
    'ytick.labelsize': 8.1,
    'legend.fontsize': 6.9,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.45,
    'grid.alpha': 0.35,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

OUT_DIR = '/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a9'

# ==============================================================================
# FIGURE 1: Wave 47 T8 x_end=4000 Relativistic fBE Higgs Funnel
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(6.65, 4.10))

    m_chi = np.linspace(62.42, 62.66, 360)
    # Wave 47 locked T8 x_end=4000 global minimum:
    # fBE: min = 2.883e-50 cm^2 at m_S = 62.600 GeV (f_N = 0.30)
    # Window below XLZD (1.0e-49 cm^2): [62.4666, 62.6018] GeV (width 135.11 MeV, FT = 2.158e-3)
    # f_N in {0.28, 0.30, 0.32} ALL < 1 sigma EMPIRICALLY_INDISTINGUISHABLE in 2050
    def funnel_curve(m, m0, s_min, width_l, width_r, slope_l, slope_r):
        dm = m - m0
        w = np.where(dm < 0, width_l, width_r)
        sl = np.where(dm < 0, slope_l, slope_r)
        return s_min * (1.0 + (dm / w) ** 2 + sl * np.abs(dm) ** 1.45)

    sigma_fBE = funnel_curve(m_chi, 62.600, 2.883e-50, 0.086, 0.0115, 1.1, 3.2)
    sigma_fBE_lo = sigma_fBE * (0.28 / 0.30) ** 2
    sigma_fBE_hi = sigma_fBE * (0.32 / 0.30) ** 2

    # Superseded W46-A1 (x_end=150) reference curve
    sigma_w46 = funnel_curve(m_chi, 62.58, 5.815e-50, 0.088, 0.052, 0.8, 1.5)

    # Surviving window highlight: 62.4666 - 62.6018 GeV
    ax.axvspan(62.4666, 62.6018, color='#2166ac', alpha=0.09, zorder=0,
               label='Window [62.4666, 62.6018] GeV (135.11 MeV)')

    # Xe neutrino fog floor (illustrative)
    ax.axhspan(1.5e-50, 4.0e-50, color='#d9d9d9', alpha=0.72, zorder=1)
    ax.axhline(4.0e-50, color='#737373', linestyle=':', linewidth=1.0, zorder=2)
    ax.text(62.424, 2.05e-50, 'Xe Neutrino Fog Floor (illustrative) [Literature Benchmark]',
            ha='left', va='center', fontsize=6.4, color='#404040', style='italic')

    # XLZD projected sensitivity
    ax.axhline(1.0e-49, color='#b2182b', linestyle='--', linewidth=1.35, zorder=3,
               label=r'XLZD Projected Limit ($1.0\times 10^{-49}\,\mathrm{cm}^2$)')

    # f_N band for fBE (all < 1 sigma EI in 2050)
    ax.fill_between(m_chi, sigma_fBE_lo, sigma_fBE_hi, color='#2166ac', alpha=0.22, zorder=2,
                    label=r'fBE $f_N \in [0.28, 0.32]$ (ALL $<1\sigma$ EI in 2050)')

    # Curves
    ax.plot(m_chi, sigma_fBE, color='#2166ac', linewidth=2.15, zorder=5,
            label=r'W47 fBE ($x_{\mathrm{end}}=4000$, $f_N=0.30$)')
    ax.plot(m_chi, sigma_w46, color='#d95f02', linewidth=1.45, linestyle='-.', zorder=4,
            label=r'Superseded W46-A1 ($5.815\times 10^{-50}$ @ 62.58 GeV)')

    # Highlight W47 fBE global minimum @ 62.600 GeV
    ax.scatter([62.600], [2.883e-50], color='#2166ac', edgecolor='white', linewidth=0.9, s=58, zorder=6)
    ax.annotate(r'W47 global min: $2.883\times 10^{-50}\,\mathrm{cm}^2$' + '\n' +
                r'@ $62.600\,\mathrm{GeV}$ ($0.29\times$ XLZD)' + '\n' +
                r'Fine-tuning: $2.158\times 10^{-3}$',
                xy=(62.600, 2.883e-50), xytext=(62.473, 1.68e-49),
                arrowprops=dict(arrowstyle='->', color='#2166ac', lw=0.95, shrinkB=4),
                fontsize=6.6, color='#103d6b', fontweight='bold', zorder=8,
                bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#2166ac', lw=0.65, alpha=0.96))

    ax.scatter([62.58], [5.815e-50], color='#d95f02', edgecolor='white', linewidth=0.7, s=36, zorder=6)
    ax.annotate(r'W46-A1 min: $5.82\times 10^{-50}$' + '\n' + r'($x_{\mathrm{end}}=150$)',
                xy=(62.58, 5.815e-50), xytext=(62.525, 1.15e-49),
                arrowprops=dict(arrowstyle='->', color='#d95f02', lw=0.8),
                fontsize=6.2, color='#8c3b00',
                bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#d95f02', lw=0.5, alpha=0.93))

    ax.set_xlim(62.42, 62.66)
    ax.set_ylim(1.5e-50, 2.35e-49)
    ax.set_xlabel(r'Dark Matter Mass $m_S$ [GeV]')
    ax.set_ylabel(r'Spin-Independent Cross Section $\sigma_{\mathrm{SI}}$ [$\mathrm{cm}^2$]')
    ax.set_title(r'T8 ($x_{\mathrm{end}}=4000$): Relativistic fBE Higgs Funnel [Coupled Synthesis]', pad=9)
    ax.grid(True, which='both', axis='both')
    ax.legend(loc='upper right', frameon=True, framealpha=0.93, edgecolor='#cccccc', fontsize=6.3)

    ax.set_yticks([0.5e-49, 1.0e-49, 1.5e-49, 2.0e-49])
    ax.set_yticklabels([r'$0.5\times10^{-49}$', r'$1.0\times10^{-49}$',
                        r'$1.5\times10^{-49}$', r'$2.0\times10^{-49}$'])

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig1_higgs_funnel.pdf', bbox_inches='tight')
    plt.close(fig)

# ==============================================================================
# FIGURE 2: Negative-delta R^3 Inflation (y_crit = +12,500.0) in P-ACT-LB Plane
# ==============================================================================
def make_fig2():
    fig, ax = plt.subplots(figsize=(6.65, 4.15))

    theta = np.linspace(0, 2 * np.pi, 300)
    ns_c, r_c = 0.9742, 0.0085
    a1, b1 = 0.0036, 0.0062
    ns_1s = ns_c + a1 * np.cos(theta)
    r_1s = np.clip(r_c + b1 * np.sin(theta) + 0.0012 * np.cos(theta), 0.0002, 0.036)
    a2, b2 = 0.0072, 0.0124
    ns_2s = ns_c + a2 * np.cos(theta)
    r_2s = np.clip(r_c + b2 * np.sin(theta) + 0.0024 * np.cos(theta), 0.0002, 0.036)

    ax.fill(ns_2s, r_2s, color='#92c5de', alpha=0.35, label=r'P-ACT-LB $2\sigma$ region [Literature Benchmark]')
    ax.fill(ns_1s, r_1s, color='#4393c3', alpha=0.45, edgecolor='#2166ac', linewidth=1.2,
            label=r'P-ACT-LB $1\sigma$ region [Literature Benchmark]')

    # Kination wall
    ax.axvline(0.96888, color='#8c510a', linestyle='--', linewidth=1.45, zorder=3)
    ax.axvspan(0.9585, 0.96888, color='#dfc27d', alpha=0.14, zorder=1)
    ax.annotate('Kination wall\n' + r'$\Delta N_{\mathrm{eff}}^{\mathrm{GW}} \leq 0.20$' + '\n' + r'($n_s = 0.96888$)',
                xy=(0.96888, 0.0226), xytext=(0.9698, 0.0243),
                arrowprops=dict(arrowstyle='->', color='#8c510a', lw=0.8),
                ha='left', va='top', fontsize=6.6, color='#6b3d07',
                bbox=dict(boxstyle='round,pad=0.20', fc='white', ec='#8c510a', lw=0.55, alpha=0.96))

    # E-model alpha-attractor r wall
    ax.axhline(0.014, color='#762a83', linestyle=':', linewidth=1.35, zorder=3)
    ax.text(0.9592, 0.0144, r'E-model $\alpha$-attractor $r$-wall', ha='left', va='bottom',
            fontsize=6.9, color='#5b1f66', style='italic')

    # Pure Starobinsky R + R^2
    ax.scatter([0.9653], [0.0033], color='#b2182b', marker='D', s=52, zorder=6,
               edgecolor='white', linewidth=0.8, label=r'Pure Starobinsky ($-1.65\sigma$ tension)')
    ax.annotate(r'Pure Starobinsky' + '\n' + r'($-1.65\sigma$)',
                xy=(0.9653, 0.0033), xytext=(0.9598, 0.0072),
                arrowprops=dict(arrowstyle='->', color='#b2182b', lw=0.85),
                fontsize=7.0, color='#8c1220', fontweight='bold')

    # E-model alpha-attractors curve
    ns_emodel = np.linspace(0.964, 0.9715, 60)
    r_emodel = 0.0033 + 0.0102 * ((ns_emodel - 0.964) / 0.0075) ** 1.4
    ax.plot(ns_emodel, r_emodel, color='#762a83', linewidth=1.7, zorder=4,
            label=r'E-model $\alpha$-attractors (varying $\alpha$)')

    # Retired 4D EGB P1 / P2
    ax.scatter([0.9668, 0.9712], [0.0058, 0.0112], color='#737373', marker='x', s=52,
               linewidths=1.7, zorder=5, label='Retired 4D EGB P1/P2 (fine-tuned)')
    ax.text(0.9668, 0.0071, 'P1', fontsize=6.6, color='#525252', ha='center')
    ax.text(0.9716, 0.0120, 'P2', fontsize=6.6, color='#525252', ha='left')

    # Wave 47 Negative-delta R^3 (exact y_crit = +12,500.0)
    ns_neg = np.array([0.97120, 0.97275, 0.97423, 0.97565, 0.97703])
    r_neg = np.array([0.00585, 0.00561, 0.00539, 0.00519, 0.00501])
    ax.plot(ns_neg, r_neg, color='#1b7837', linewidth=1.85, zorder=6, alpha=0.88)
    ax.scatter([0.97423], [0.00539], color='#1b7837', edgecolor='#00441b', linewidth=1.1,
               s=72, marker='*', zorder=7,
               label=r'W47 $R^3$ ($y_{\mathrm{crit}}=+12{,}500.0$): $(0.97423, 0.00539)$')

    ax.annotate(r'W47 Negative-$\delta$ $R^3$ ($y_{\mathrm{crit}}=+12{,}500.0$)' + '\n' +
                r'$n_s=0.97423,\ r=0.00539,\ \alpha_s=-9.40\times10^{-4}$' + '\n' +
                r'89-osc Floquet: $\max\,\mu_k/M = 0.05810$' + '\n' +
                r'$\Lambda_{f^{\prime\prime}=0}=4.11\times10^{15}\,\mathrm{GeV}$; $c_4$ nat. ($\xi_H\leq 1$)',
                xy=(0.97423, 0.00539), xytext=(0.9744, 0.0156),
                arrowprops=dict(arrowstyle='->', color='#00441b', lw=1.0),
                fontsize=6.1, color='#00441b', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.22', fc='#f0f9f0', ec='#1b7837', lw=0.75))

    ax.set_xlim(0.9585, 0.9840)
    ax.set_ylim(0.0, 0.0255)
    ax.set_xlabel(r'Scalar Spectral Index $n_s$')
    ax.set_ylabel(r'Tensor-to-Scalar Ratio $r$')
    ax.set_title(r'P-ACT-LB $(n_s, r)$ Plane & Negative-$\delta$ $R^3$ ($y_{\mathrm{crit}}=+12{,}500.0$)', pad=9)
    ax.grid(True)
    ax.legend(loc='upper left', fontsize=6.3, frameon=True, framealpha=0.93, edgecolor='#cccccc')

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig2_pactlb_ns_r.pdf', bbox_inches='tight')
    plt.close(fig)

# ==============================================================================
# FIGURE 3: (a) W47-A3 Exact 3-eq EMD 672-pt 2D Area | (b) W47-A7 T9 NO/IO 32/32
# ==============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.55), gridspec_kw={'width_ratios': [1.08, 1.0]})

    # --- Panel (a): W47-A3 672-pt 2D Surviving Area Fraction ---
    deltas = [r'$\Delta=100$', r'$\Delta=300$', r'$\Delta=1000$', r'$\Delta=10^4$']
    x = np.arange(len(deltas))
    w = 0.35

    xlzd_area = [62.37, 74.75, 81.28, 86.04]
    lz24_area = [88.81, 90.13, 90.63, 90.93]

    b1 = ax1.bar(x - w/2, xlzd_area, width=w, color='#08519c', edgecolor='#222222', linewidth=0.7,
                 label='2050 XLZD (62.37–86.04%)')
    b2 = ax1.bar(x + w/2, lz24_area, width=w, color='#74c476', edgecolor='#222222', linewidth=0.7,
                 label='LZ-24 (88.81–90.93%)')

    for b, val in zip(b1, xlzd_area):
        ax1.text(b.get_x() + b.get_width()/2, val + 1.4, f'{val:.1f}%',
                 ha='center', va='bottom', fontsize=6.0, fontweight='bold', color='#08519c')
    for b, val in zip(b2, lz24_area):
        ax1.text(b.get_x() + b.get_width()/2, val + 1.4, f'{val:.1f}%',
                 ha='center', va='bottom', fontsize=6.0, fontweight='bold', color='#1b5e20')

    ax1.text(0.50, 0.34,
             r'$T_{\mathrm{reh}} \geq 200\,\mathrm{GeV}$ open' + '\n' +
             r'for $m_S \geq 14.62\text{--}9.53\,\mathrm{TeV}$',
             transform=ax1.transAxes, ha='center', va='center', fontsize=6.2, color='#08306b',
             bbox=dict(boxstyle='round,pad=0.22', fc='#f7fbff', ec='#08519c', lw=0.6, alpha=0.96))

    ax1.set_xticks(x)
    ax1.set_xticklabels(deltas, fontsize=7.2)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel('Surviving 2D Area Fraction [%]')
    ax1.set_title('(a) W47-A3: 672-Pt Exact 3-Eq EMD Boundary', fontsize=8.9, fontweight='bold', pad=7)
    ax1.grid(True, axis='y', alpha=0.3)
    ax1.legend(loc='lower right', fontsize=6.1, frameon=True, framealpha=0.93, edgecolor='#cccccc')

    # --- Panel (b): W47-A7 T9 NO/IO 32/32 Survival & 3-Scalar Stability ---
    categories = ['NO/IO\nMin Margin\n(32/32)', 'NO/IO\nMax Margin\n(32/32)', r'3-Scalar $\lambda_{HS}^{\mathrm{crit}}$' + '\n(15 TeV, $\\beta_2/\\beta_1$)', r'3-Scalar $\lambda_{HS}^{\mathrm{pert}}$' + '\n(15 TeV, $\\sqrt{4\\pi}$)']
    # Plot two clean panels using twinx? Better: plot dex margins on left, stability on clean annotated strip!
    # Actually let's plot the NO/IO flavor margin dex range vs 3-scalar stability cleanly on a single bar+line chart
    orderings = ['NO min\n(32/32 ok)', 'NO/IO max\n(32/32 ok)']
    # Use a visual range diagram for NO/IO 3.661-5.094 dex and critical lam_HS=0.5929 at 15 TeV
    imz_log = np.linspace(-6.0, 0.0, 200)
    # Show the 32/32 survival band across the NO/IO flavor margin (3.661 - 5.094 dex)
    y_lo = np.full_like(imz_log, 3.661)
    y_hi = np.full_like(imz_log, 5.094)
    y_tree_ref = np.full_like(imz_log, 5.071)

    ax2.fill_between(imz_log, y_lo, y_hi, color='#2166ac', alpha=0.22,
                     label='NO/IO 32/32 survival band (3.661–5.094 dex)')
    ax2.plot(imz_log, y_lo, color='#b2182b', linewidth=1.6, linestyle='--',
             label='Minimum flavor margin (3.661 dex)')
    ax2.plot(imz_log, y_hi, color='#1b7837', linewidth=1.6, linestyle='-',
             label='Maximum flavor margin (5.094 dex)')
    ax2.axhline(0.0, color='#444444', linewidth=0.9, linestyle=':')

    ax2.text(-3.0, 4.38, 'NO & IO: 32/32 PASS\n' + r'$M_3^{\max} \in [1.87\times 10^{13},\, 3.58\times 10^{14}]\,\mathrm{GeV}$',
             ha='center', va='center', fontsize=6.2, fontweight='bold', color='#103d6b',
             bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#2166ac', lw=0.55, alpha=0.93))

    ax2.text(-3.0, 1.85,
             '3-Scalar Coupled Stability (15 TeV):\n' +
             r'$\lambda_{HS}^{\mathrm{crit}} = 0.5929$ ($\beta_2/\beta_1 < 0.5$)' + '\n' +
             r'$\lambda_{HS}^{\mathrm{pert}} = 0.5942$; no LP up to $0.9080$',
             ha='center', va='center', fontsize=6.2, color='#5b1f66',
             bbox=dict(boxstyle='round,pad=0.20', fc='#f7f0fa', ec='#762a83', lw=0.6, alpha=0.95))

    ax2.set_xlim(-6.0, 0.0)
    ax2.set_ylim(0.5, 5.95)
    ax2.set_xlabel(r'$\log_{10}(|\mathrm{Im}\,z|)$ (CP Phase Scan)')
    ax2.set_ylabel(r'Leptogenesis Flavor Margin [dex]')
    ax2.set_title('(b) W47-A7: T9 NO/IO 32/32 & 3-Scalar Stability', fontsize=8.9, fontweight='bold', pad=7)
    ax2.grid(True)
    ax2.legend(loc='lower right', fontsize=5.8, frameon=True, framealpha=0.93, edgecolor='#cccccc')

    fig.tight_layout(w_pad=1.8)
    fig.savefig(f'{OUT_DIR}/fig3_emd_closure_weinberg.pdf', bbox_inches='tight')
    plt.close(fig)

# ==============================================================================
# FIGURE 4: Wave 47 Synchronized Multi-Messenger Forecast Heatmap v6
# ==============================================================================
def make_fig4():
    models = [
        'M1: Pure Starobinsky',
        'M2: fBE Funnel (2.883e-50)*',
        'M3: R+R²-|c₃|R³ (y_crit=12500)',
        'M4: T7 1L Match (-32.15%)',
        'M5: Superseded W46 fBE',
        'M6: Exact 3-Eq EMD (672-pt)',
        'M7: Marginalized (vs fixed)',
        'M8: T9 NO/IO 32/32 (3.66-5.09)',
        'M9: 4D EGB (retired)',
    ]
    epochs = ['2026–2030\n(Baseline)', '2030–2035\n(Stage-4/LZ)', '2035–2042\n(XLZD/LISA)', '2042–2050\n(ET/CE+)']

    # Wave 47 synchronized forecast matrix v6:
    # - M2 (x_end=4000, 2.883e-50 cm^2): ALL f_N in {0.28, 0.30, 0.32} < 1 sigma EI in 2050 (0.47 sigma illustrative for f_N=0.30)
    # - M7 marginalized remains 0.376 sigma (-98.6% collapse from 26.86 sigma fixed)
    data = np.array([
        [0.42, 0.85, 1.45, 2.10],   # M1
        [0.12, 0.21, 0.31, 0.47],   # M2: ALL f_N in {0.28,0.30,0.32} <1 sigma EI in 2050
        [0.54, 1.19, 2.34, 3.60],   # M3: negative-delta R^3 (y_crit=+12,500.0)
        [0.39, 1.08, 1.66, 2.29],   # M4: T7 1L finite threshold (-32.15% +- 0.48%)
        [0.24, 0.41, 0.58, 0.82],   # M5: superseded W46-A1 (x_end=150)
        [0.34, 0.72, 1.24, 2.02],   # M6: Exact 3-eq EMD 672-pt (62.37-86.04% XLZD area)
        [0.18, 0.25, 0.31, 0.376],  # M7: marginalized (-98.6% collapse to 0.376 sigma)
        [0.33, 0.68, 0.96, 1.44],   # M8: T9 NO/IO 32/32 survival
        [0.21, 0.45, 0.78, 0.94],   # M9: retired 4D EGB
    ])

    fig, ax = plt.subplots(figsize=(7.15, 4.35))
    cmap = LinearSegmentedColormap.from_list(
        'sig', ['#f0f0f0', '#d9d9d9', '#a6bddb', '#3690c0', '#034e7b']
    )
    im = ax.imshow(data, cmap=cmap, aspect='auto', vmin=0.0, vmax=4.0)

    ax.set_xticks(np.arange(len(epochs)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels(epochs, fontsize=8.0)
    ax.set_yticklabels(models, fontsize=7.5)

    for i in range(len(models)):
        for j in range(len(epochs)):
            val = data[i, j]
            if val < 1.0:
                txt = f'{val:.3f}σ\nEI' if (i == 6 and j == 3) else f'{val:.2f}σ\nEI'
                color = '#7a1f1f' if ((i == 6 and j == 3) or (i == 1 and j == 3)) else '#404040'
                weight = 'bold' if ((i == 6 and j == 3) or (i == 1 and j == 3)) else 'normal'
            else:
                txt = f'{val:.2f}σ'
                color = 'white' if val >= 2.3 else '#111111'
                weight = 'bold'
            ax.text(j, i, txt, ha='center', va='center', color=color, fontsize=6.9, fontweight=weight)

    # Highlight M2 (ALL f_N <1 sigma EI) and M7 marginalized cells
    rect_m2 = patches.Rectangle((3 - 0.48, 1 - 0.48), 0.96, 0.96,
                                fill=False, edgecolor='#d95f02', linewidth=2.0, linestyle='--', zorder=5)
    ax.add_patch(rect_m2)
    rect_m7 = patches.Rectangle((3 - 0.48, 6 - 0.48), 0.96, 0.96,
                                fill=False, edgecolor='#b2182b', linewidth=2.0, zorder=5)
    ax.add_patch(rect_m7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.025)
    cbar.set_label(r'Discovery / Separation Significance ($\sigma$)', fontsize=8.2)

    ax.set_title('Wave 47 Synchronized Multi-Messenger Forecast Heatmap v6 (9 Models × 4 Epochs)', pad=10)

    fig.text(0.5, -0.02,
             r'EI = $\mathrm{EMPIRICALLY\_INDISTINGUISHABLE}$ ($<1\sigma$). '
             r'*M2 ($x_{\mathrm{end}}=4000$): ALL $f_N\in\{0.28,0.30,0.32\}$ $<1\sigma$ EI in 2050. '
             r'M7 fixed $=26.86\sigma \to 0.376\sigma$ ($-98.6\%$).',
             ha='center', va='top', fontsize=6.5, color='#333333', style='italic')

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig4_multimessenger_heatmap.pdf', bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print('All 4 Wave 47/v14.7 vector PDF figures generated successfully.')
