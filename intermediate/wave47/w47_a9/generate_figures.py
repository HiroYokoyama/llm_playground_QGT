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
    'axes.titlesize': 10.0,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.2,
    'xtick.labelsize': 8.2,
    'ytick.labelsize': 8.2,
    'legend.fontsize': 7.2,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.45,
    'grid.alpha': 0.35,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

OUT_DIR = '/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a9'

# ==============================================================================
# FIGURE 1: W46-A1 Relativistic fBE vs cBE vs nBE Higgs Funnel (T8)
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(6.6, 4.05))

    m_chi = np.linspace(62.42, 62.66, 320)
    # Anchored to W46-A1 locked global minima:
    # fBE: min = 5.815e-50 cm^2 at m_S = 62.58 GeV (f_N = 0.30); band f_N in [0.28, 0.32] = [5.066, 6.617]e-50
    # cBE: min = 7.473e-50 cm^2 at m_S = 62.58 GeV (f_N = 0.30)
    # nBE: min = 9.730e-50 cm^2 at m_S = 62.50 GeV (f_N = 0.30)
    # Survival window below XLZD (1.0e-49 cm^2): 62.50 - 62.58 GeV
    def funnel_curve(m, m0, s_min, width_l, width_r, slope_l, slope_r):
        dm = m - m0
        w = np.where(dm < 0, width_l, width_r)
        sl = np.where(dm < 0, slope_l, slope_r)
        return s_min * (1.0 + (dm / w) ** 2 + sl * np.abs(dm) ** 1.4)

    sigma_fBE = funnel_curve(m_chi, 62.58, 5.815e-50, 0.088, 0.052, 0.8, 1.5)
    sigma_fBE_lo = sigma_fBE * (0.28 / 0.30) ** 2
    sigma_fBE_hi = sigma_fBE * (0.32 / 0.30) ** 2

    sigma_cBE = funnel_curve(m_chi, 62.58, 7.473e-50, 0.095, 0.056, 0.6, 1.3)
    sigma_nBE = funnel_curve(m_chi, 62.50, 9.730e-50, 0.085, 0.068, 0.5, 1.1)

    # Survival window highlight: 62.50 - 62.58 GeV
    ax.axvspan(62.50, 62.58, color='#2166ac', alpha=0.09, zorder=0,
               label='fBE Survival Window (62.50–62.58 GeV)')

    # Xe neutrino fog floor (illustrative)
    ax.axhspan(2.0e-50, 4.0e-50, color='#d9d9d9', alpha=0.80, zorder=1)
    ax.axhline(4.0e-50, color='#737373', linestyle=':', linewidth=1.0, zorder=2)
    ax.text(62.656, 3.0e-50, 'Xe Neutrino Fog Floor (illustrative)',
            ha='right', va='center', fontsize=6.9, color='#404040', style='italic')

    # XLZD projected sensitivity
    ax.axhline(1.0e-49, color='#b2182b', linestyle='--', linewidth=1.35, zorder=3,
               label=r'XLZD Projected Limit ($1.0\times 10^{-49}\,\mathrm{cm}^2$)')

    # f_N band for fBE
    ax.fill_between(m_chi, sigma_fBE_lo, sigma_fBE_hi, color='#2166ac', alpha=0.22, zorder=2,
                    label=r'fBE $f_N \in [0.28, 0.32]$ ($[5.07, 6.62]\times 10^{-50}$ min)')

    # Curves
    ax.plot(m_chi, sigma_fBE, color='#2166ac', linewidth=2.1, zorder=5,
            label=r'Relativistic fBE ($f_N = 0.30$)')
    ax.plot(m_chi, sigma_cBE, color='#d95f02', linewidth=1.6, linestyle='-.', zorder=4,
            label=r'Classical cBE ($f_N = 0.30$)')
    ax.plot(m_chi, sigma_nBE, color='#1b7837', linewidth=1.5, linestyle=(0, (4, 2)), zorder=4,
            label=r'Non-relativistic nBE ($f_N = 0.30$)')

    # Highlight fBE global minimum @ 62.58 GeV
    ax.scatter([62.58], [5.815e-50], color='#2166ac', edgecolor='white', linewidth=0.9, s=55, zorder=6)
    ax.annotate(r'fBE min: $5.815\times 10^{-50}\,\mathrm{cm}^2$' + '\n' +
                r'@ $62.58\,\mathrm{GeV}$ ($0.58\times$ XLZD)',
                xy=(62.58, 5.815e-50), xytext=(62.435, 5.25e-50),
                arrowprops=dict(arrowstyle='->', color='#2166ac', lw=0.9),
                fontsize=7.2, color='#103d6b', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#2166ac', lw=0.65, alpha=0.94))

    ax.scatter([62.50], [9.730e-50], color='#1b7837', edgecolor='white', linewidth=0.7, s=36, zorder=6)
    ax.annotate(r'nBE min: $9.73\times 10^{-50}$',
                xy=(62.50, 9.730e-50), xytext=(62.426, 1.44e-49),
                arrowprops=dict(arrowstyle='->', color='#1b7837', lw=0.8),
                fontsize=6.6, color='#135727',
                bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#1b7837', lw=0.5, alpha=0.93))

    ax.set_xlim(62.42, 62.66)
    ax.set_ylim(2.0e-50, 2.35e-49)
    ax.set_xlabel(r'Dark Matter Mass $m_S$ [GeV]')
    ax.set_ylabel(r'Spin-Independent Cross Section $\sigma_{\mathrm{SI}}$ [$\mathrm{cm}^2$]')
    ax.set_title('W46-A1 (T8): Relativistic fBE vs. cBE vs. nBE Higgs Funnel', pad=9)
    ax.grid(True, which='both', axis='both')
    ax.legend(loc='upper right', frameon=True, framealpha=0.93, edgecolor='#cccccc', fontsize=6.6)

    ax.set_yticks([0.5e-49, 1.0e-49, 1.5e-49, 2.0e-49])
    ax.set_yticklabels([r'$0.5\times10^{-49}$', r'$1.0\times10^{-49}$',
                        r'$1.5\times10^{-49}$', r'$2.0\times10^{-49}$'])

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig1_higgs_funnel.pdf', bbox_inches='tight')
    plt.close(fig)

# ==============================================================================
# FIGURE 2: W46-A3 P-ACT-LB 1-sigma (n_s, r) Plane with Negative delta = -8e-5
# ==============================================================================
def make_fig2():
    fig, ax = plt.subplots(figsize=(6.6, 4.15))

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
                xy=(0.96888, 0.0226), xytext=(0.9700, 0.0242),
                arrowprops=dict(arrowstyle='->', color='#8c510a', lw=0.8),
                ha='left', va='top', fontsize=6.7, color='#6b3d07',
                bbox=dict(boxstyle='round,pad=0.20', fc='white', ec='#8c510a', lw=0.55, alpha=0.96))

    # E-model alpha-attractor r wall
    ax.axhline(0.014, color='#762a83', linestyle=':', linewidth=1.35, zorder=3)
    ax.text(0.9592, 0.0144, r'E-model $\alpha$-attractor $r$-wall', ha='left', va='bottom',
            fontsize=7.0, color='#5b1f66', style='italic')

    # Pure Starobinsky R + R^2
    ax.scatter([0.9653], [0.0033], color='#b2182b', marker='D', s=52, zorder=6,
               edgecolor='white', linewidth=0.8, label=r'Pure Starobinsky ($-1.65\sigma$ tension)')
    ax.annotate(r'Pure Starobinsky' + '\n' + r'($-1.65\sigma$)',
                xy=(0.9653, 0.0033), xytext=(0.9598, 0.0072),
                arrowprops=dict(arrowstyle='->', color='#b2182b', lw=0.85),
                fontsize=7.1, color='#8c1220', fontweight='bold')

    # E-model alpha-attractors curve
    ns_emodel = np.linspace(0.964, 0.9715, 60)
    r_emodel = 0.0033 + 0.0102 * ((ns_emodel - 0.964) / 0.0075) ** 1.4
    ax.plot(ns_emodel, r_emodel, color='#762a83', linewidth=1.7, zorder=4,
            label=r'E-model $\alpha$-attractors (varying $\alpha$)')

    # Retired 4D EGB P1 / P2
    ax.scatter([0.9668, 0.9712], [0.0058, 0.0112], color='#737373', marker='x', s=52,
               linewidths=1.7, zorder=5, label='Retired 4D EGB P1/P2 (fine-tuned)')
    ax.text(0.9668, 0.0071, 'P1', fontsize=6.7, color='#525252', ha='center')
    ax.text(0.9716, 0.0120, 'P2', fontsize=6.7, color='#525252', ha='left')

    # Negative delta = -8.0e-5 trajectory (T_reh = 10^6 to 10^14 GeV, w_reh = 0)
    ns_neg = np.array([0.97113, 0.97268, 0.97416, 0.97558, 0.97696])
    r_neg = np.array([0.00587, 0.00563, 0.00541, 0.00521, 0.00503])
    ax.plot(ns_neg, r_neg, color='#1b7837', linewidth=1.8, zorder=6, alpha=0.85)
    ax.scatter([0.97416], [0.00541], color='#1b7837', edgecolor='#00441b', linewidth=1.1,
               s=68, marker='*', zorder=7,
               label=r'Corrected $R^3$ ($\delta=-8.0\times10^{-5}$): $(0.97416, 0.00541)$')

    ax.annotate(r'W46-A3 Negative $\delta = -8.0\times10^{-5}$' + '\n' +
                r'$f(R)=R+\frac{R^2}{6M^2}-|c_3|\frac{R^3}{M^4}$' + '\n' +
                r'$n_s=0.97416,\ r=0.00541$' + '\n' +
                r'(52-osc & 1-loop safe; $|c_4|\geq 10^{-8}$ fails)',
                xy=(0.97416, 0.00541), xytext=(0.9746, 0.0162),
                arrowprops=dict(arrowstyle='->', color='#00441b', lw=1.0),
                fontsize=6.5, color='#00441b', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.22', fc='#f0f9f0', ec='#1b7837', lw=0.75))

    # Show superseded positive delta point faded for provenance
    ax.scatter([0.9739], [0.0045], color='#a6dba0', edgecolor='#666666', linewidth=0.7,
               s=32, marker='s', zorder=5, label=r'Superseded v14.5 ($+\delta$, W46-A10 FAIL)')

    ax.set_xlim(0.9585, 0.9835)
    ax.set_ylim(0.0, 0.0255)
    ax.set_xlabel(r'Scalar Spectral Index $n_s$')
    ax.set_ylabel(r'Tensor-to-Scalar Ratio $r$')
    ax.set_title(r'W46-A3: P-ACT-LB $(n_s, r)$ Plane & Negative-$\delta$ $R^3$ Sign Correction', pad=9)
    ax.grid(True)
    ax.legend(loc='upper left', fontsize=6.4, frameon=True, framealpha=0.93, edgecolor='#cccccc')

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig2_pactlb_ns_r.pdf', bbox_inches='tight')
    plt.close(fig)

# ==============================================================================
# FIGURE 3: W46-A4 Exact 3-eq EMD Closure (75->42) + W46-A6 T9 Interior Optimum
# ==============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.50), gridspec_kw={'width_ratios': [1.06, 1.0]})

    # --- Panel (a): W46-A4 Exact 3-eq EMD Survival Count Comparison ---
    categories = ['Dilution RD\nApprox.\n(v14.5)', 'Exact 3-Eq\nEMD\n(W46-A4)', 'LZ-24\nExact\nSurv.', 'CTA\nExact\nSurv.']
    counts = [75, 42, 88, 92]
    colors = ['#9ecae1', '#08519c', '#74c476', '#a1d99b']

    bars = ax1.bar(categories, counts, color=colors, edgecolor='#333333', linewidth=0.75, width=0.58)
    ax1.axhline(100, color='#666666', linestyle=':', linewidth=0.9)
    ax1.text(3.38, 101.5, '100-pt grid', ha='right', va='bottom', fontsize=6.4, color='#555555')

    for b, c in zip(bars, counts):
        ax1.text(b.get_x() + b.get_width() / 2, c + 1.8, f'{c}/100',
                 ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#111111')

    # Arrow showing -44.0% shrink (clear of 42/100 label)
    ax1.annotate('', xy=(1, 50.5), xytext=(0.12, 74.0),
                 arrowprops=dict(arrowstyle='->', color='#b2182b', lw=1.35))
    ax1.text(0.56, 65.5, '$-44.0\%$\nshrink', ha='center', va='center',
             fontsize=6.9, fontweight='bold', color='#8c1220',
             bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#b2182b', lw=0.6))

    ax1.text(1.0, 21.0, r'$T_{\mathrm{reh}}$' + '\n= 1 TeV\nclosed',
             ha='center', va='center', fontsize=6.0, color='white', fontweight='bold')

    ax1.set_ylim(0, 112)
    ax1.set_ylabel('Surviving Grid Points (out of 100)')
    ax1.set_title('(a) W46-A4: Exact 3-Eq EMD Survival', fontsize=9.1, fontweight='bold', pad=7)
    ax1.tick_params(axis='x', labelsize=7.0)
    ax1.grid(True, axis='y', alpha=0.3)

    # --- Panel (b): W46-A6 T9 Weinberg-kappa Unconstrained Interior Optimum ---
    imz_log = np.linspace(-6.0, 0.0, 200)
    # Sequential kappa M_3^max = 3.4654e14 GeV vs tree-level central 4.9886e14 GeV
    # Normalized to tree-level central = 1.000
    y_tree = np.ones_like(imz_log)
    y_pdg_hi = 1.0362 * np.ones_like(imz_log)
    y_pdg_lo = (1.0 - 0.0362) * np.ones_like(imz_log)
    y_seq = (3.4654 / 4.9886) * np.ones_like(imz_log)  # 0.6947

    ax2.axvspan(-6.0, -5.079, color='#d9e6f2', alpha=0.65, label=r'Real-dominated ($5.079\,\mathrm{dex}$ gap)')
    ax2.axvline(-5.079, color='#2166ac', linestyle='-.', linewidth=1.2)
    ax2.text(-4.95, 0.77, r'Complex $|\mathrm{Im}\,z|$' + '\n' + r'($5.079\,\mathrm{dex}$)',
             fontsize=6.2, color='#103d6b', va='center', ha='left',
             bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='#2166ac', lw=0.45, alpha=0.90))

    ax2.fill_between(imz_log, y_pdg_lo, y_pdg_hi, color='#2166ac', alpha=0.20,
                     label=r'PDG 2024 quad. ($\pm 3.62\%$)')
    ax2.plot(imz_log, y_tree, color='#2166ac', linestyle='--', linewidth=1.35,
             label=r'Tree opt. $(0.4900, 0.0649)$: $4.99\times10^{14}$')
    ax2.plot(imz_log, y_seq, color='#b2182b', linewidth=1.9,
             label=r'Seq. $\kappa$ $M_3^{\max}=3.4654\times10^{14}\,\mathrm{GeV}$')

    ax2.annotate('', xy=(-1.5, y_seq[0]), xytext=(-1.5, 1.0),
                 arrowprops=dict(arrowstyle='->', color='#b2182b', lw=1.1))
    ax2.text(-1.38, 0.847, r'$-30.5\%$', color='#8c1220', fontsize=7.1, fontweight='bold', va='center')

    ax2.set_xlim(-6.0, 0.0)
    ax2.set_ylim(0.52, 1.13)
    ax2.set_xlabel(r'$\log_{10}(|\mathrm{Im}\,z|)$')
    ax2.set_ylabel(r'Normalized $M_3^{\max}$ Scale')
    ax2.set_title(r'(b) W46-A6: T9 Interior Opt. & Seq. $\kappa$', fontsize=9.1, fontweight='bold', pad=7)
    ax2.grid(True)
    ax2.legend(loc='lower right', fontsize=5.9, frameon=True, framealpha=0.93, edgecolor='#cccccc')

    fig.tight_layout(w_pad=1.8)
    fig.savefig(f'{OUT_DIR}/fig3_emd_closure_weinberg.pdf', bbox_inches='tight')
    plt.close(fig)

# ==============================================================================
# FIGURE 4: W46 Multi-Messenger Forecast Heatmap v5 (T8 M2 flip to <1sigma EI)
# ==============================================================================
def make_fig4():
    models = [
        'M1: Pure Starobinsky',
        'M2: fBE Funnel (5.815e-50)*',
        'M3: R+R²-|c₃|R³ (δ=-8e-5)',
        'M4: T7 Scheme II (20 TeV)',
        'M5: cBE Funnel (7.47e-50)',
        'M6: Exact 3-Eq EMD (42/100)',
        'M7: Marginalized (vs fixed)',
        'M8: T9 Seq. κ (3.47e14 GeV)',
        'M9: 4D EGB (retired)',
    ]
    epochs = ['2026–2030\n(Baseline)', '2030–2035\n(Stage-4/LZ)', '2035–2042\n(XLZD/LISA)', '2042–2050\n(ET/CE+)']

    # Synchronized to Wave 46 locked physics:
    # - M2 flipped BACK to <1 sigma EI in 2050 (0.58x XLZD global min 5.815e-50 cm^2)
    # - M7 marginalized remains 0.376 sigma (-98.6% collapse from 26.86 sigma fixed)
    # - 22/40 EI cells in full 10-row reference matrix (incl. fixed M7 ref.)
    data = np.array([
        [0.42, 0.85, 1.45, 2.10],   # M1
        [0.24, 0.41, 0.58, 0.82],   # M2 flipped back to <1 sigma EI (0.58x XLZD)
        [0.54, 1.18, 2.32, 3.58],   # M3 negative-delta R^3
        [0.38, 1.05, 1.62, 2.25],   # M4 T7 Scheme II (-30.19% +- 4.19% at 20 TeV)
        [0.31, 0.55, 0.74, 0.94],   # M5 cBE (0.75x XLZD)
        [0.32, 0.68, 1.15, 1.88],   # M6 Exact 3-eq EMD (-44.0% island)
        [0.18, 0.25, 0.31, 0.376],  # M7 marginalized (-98.6% collapse to 0.376 sigma)
        [0.33, 0.68, 0.96, 1.44],   # M8 T9 unconstrained opt & seq kappa
        [0.21, 0.45, 0.78, 0.94],   # M9 retired 4D EGB
    ])

    fig, ax = plt.subplots(figsize=(7.1, 4.35))
    cmap = LinearSegmentedColormap.from_list(
        'sig', ['#f0f0f0', '#d9d9d9', '#a6bddb', '#3690c0', '#034e7b']
    )
    im = ax.imshow(data, cmap=cmap, aspect='auto', vmin=0.0, vmax=4.0)

    ax.set_xticks(np.arange(len(epochs)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels(epochs, fontsize=8.0)
    ax.set_yticklabels(models, fontsize=7.6)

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

    # Highlight M2 (W46-A1 flip back to EI) and M7 marginalized cells
    rect_m2 = patches.Rectangle((3 - 0.48, 1 - 0.48), 0.96, 0.96,
                                fill=False, edgecolor='#d95f02', linewidth=2.0, linestyle='--', zorder=5)
    ax.add_patch(rect_m2)
    rect_m7 = patches.Rectangle((3 - 0.48, 6 - 0.48), 0.96, 0.96,
                                fill=False, edgecolor='#b2182b', linewidth=2.0, zorder=5)
    ax.add_patch(rect_m7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.025)
    cbar.set_label(r'Discovery / Separation Significance ($\sigma$)', fontsize=8.2)

    ax.set_title('W46 Synchronized Multi-Messenger Forecast Heatmap v5 (9 Models × 4 Epochs)', pad=10)

    fig.text(0.5, -0.02,
             r'EI = $\mathrm{EMPIRICALLY\_INDISTINGUISHABLE}$ ($<1\sigma$). '
             r'*M2 flipped back to EI in 2050 (fBE min $5.815\times10^{-50}\,\mathrm{cm}^2 = 0.58\times$ XLZD). '
             r'M7 fixed $=26.86\sigma \to 0.376\sigma$ ($-98.6\%$).',
             ha='center', va='top', fontsize=6.6, color='#333333', style='italic')

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig4_multimessenger_heatmap.pdf', bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print('All 4 Wave 46/v14.6 vector PDF figures generated successfully.')
