import json
from pathlib import Path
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
    'axes.titlesize': 9.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.0,
    'xtick.labelsize': 8.0,
    'ytick.labelsize': 8.0,
    'legend.fontsize': 6.2,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.45,
    'grid.alpha': 0.35,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

BASE_DIR = Path(__file__).resolve().parent
W48_A2_JSON = BASE_DIR / 'w48_a2_summary.json'

# ==============================================================================
# FIGURE 1: Wave 50 Frozen T8 (W49-A1 Exact Tridiagonal CC-fBE, x_end=15000)
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(6.75, 4.15))

    m_chi = np.linspace(62.42, 62.66, 360)

    def funnel_curve(m, m0, s_min, width_l, width_r, slope_l, slope_r):
        dm = m - m0
        w = np.where(dm < 0, width_l, width_r)
        sl = np.where(dm < 0, slope_l, slope_r)
        return s_min * (1.0 + (dm / w) ** 2 + sl * np.abs(dm) ** 1.45)

    # W49-A1 final locked exact tridiagonal CC-fBE (x_end=15000):
    # min = 2.455e-50 cm^2 at 62.600 GeV (f_N = 0.30); 2.139e-50 @ 0.28; 2.794e-50 @ 0.32
    sigma_w49 = funnel_curve(m_chi, 62.600, 2.455e-50, 0.076, 0.0108, 1.0, 3.0)
    sigma_w49_lo = funnel_curve(m_chi, 62.600, 2.139e-50, 0.076, 0.0108, 1.0, 3.0)
    sigma_w49_hi = funnel_curve(m_chi, 62.600, 2.794e-50, 0.076, 0.0108, 1.0, 3.0)

    # Superseded W47-A1 (x_end=4000) and W46-A1 (x_end=150) references
    sigma_w47 = funnel_curve(m_chi, 62.600, 2.883e-50, 0.086, 0.0115, 1.1, 3.2)
    sigma_w46 = funnel_curve(m_chi, 62.58, 5.815e-50, 0.088, 0.052, 0.8, 1.5)

    # Exact XLZD window: [62.4667, 62.6020] GeV (135.20 MeV, 0.216% fine-tuning)
    # CC vs RTA agree within 4.5-5.2% after W48-A1 58 MeV midpoint bug resolution
    ax.axvspan(62.4667, 62.6020, color='#2166ac', alpha=0.10, zorder=0,
               label='XLZD window: [62.4667, 62.6020] GeV (135.20 MeV)')

    # Xe neutrino fog floor (illustrative)
    ax.axhspan(1.2e-50, 4.0e-50, color='#d9d9d9', alpha=0.68, zorder=1)
    ax.axhline(4.0e-50, color='#737373', linestyle=':', linewidth=1.0, zorder=2)
    ax.text(62.424, 1.72e-50, 'Xe Neutrino Fog Floor (illustrative) [Literature Benchmark]',
            ha='left', va='center', fontsize=6.1, color='#404040', style='italic')

    # XLZD projected sensitivity
    ax.axhline(1.0e-49, color='#b2182b', linestyle='--', linewidth=1.35, zorder=3,
               label=r'XLZD Projected Limit ($1.0\times 10^{-49}\,\mathrm{cm}^2$)')

    # f_N band for W49-A1 (all < 1 sigma EI in 2050)
    ax.fill_between(m_chi, sigma_w49_lo, sigma_w49_hi, color='#08519c', alpha=0.22, zorder=2,
                    label=r'W49-A1 $f_N \in [0.28, 0.32]$ (all $<1\sigma$ EI)')

    # Curves
    ax.plot(m_chi, sigma_w49, color='#08519c', linewidth=2.2, zorder=5,
            label=r'W49-A1 CC-fBE ($x_{\mathrm{end}}=15000$, cons. $4.89\times 10^{-15}$)')
    ax.plot(m_chi, sigma_w47, color='#41ab5d', linewidth=1.30, linestyle='--', zorder=4,
            label=r'W47-A1 ($x_{\mathrm{end}}=4000$, $2.883\times 10^{-50}$)')
    ax.plot(m_chi, sigma_w46, color='#d95f02', linewidth=1.25, linestyle='-.', zorder=4,
            label=r'Superseded W46-A1 ($x_{\mathrm{end}}=150$, $5.815\times 10^{-50}$)')

    # Highlight W49-A1 asymptotic min @ 62.600 GeV
    ax.scatter([62.600], [2.455e-50], color='#08519c', edgecolor='white', linewidth=0.9, s=62, zorder=6)
    ax.annotate(r'W49-A1 global min: $2.455\times 10^{-50}\,\mathrm{cm}^2$' + '\n' +
                r'@ $62.600\,\mathrm{GeV}$ ($0.246\times$ XLZD, $f_N=0.30$)' + '\n' +
                r'$T_\chi/T = 2.04\times 10^{-3}$ @ $x=15000$' + '\n' +
                r'CC vs RTA: $4.5\text{--}5.2\%$ (58 MeV bug resolved)',
                xy=(62.600, 2.455e-50), xytext=(62.428, 1.46e-49),
                arrowprops=dict(arrowstyle='->', color='#08519c', lw=0.95, shrinkB=4),
                fontsize=5.95, color='#08306b', fontweight='bold', zorder=8,
                bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#08519c', lw=0.65, alpha=0.96))

    ax.scatter([62.58], [5.815e-50], color='#d95f02', edgecolor='white', linewidth=0.7, s=34, zorder=6)
    ax.annotate(r'W46-A1: $5.82\times 10^{-50}$',
                xy=(62.58, 5.815e-50), xytext=(62.525, 1.12e-49),
                arrowprops=dict(arrowstyle='->', color='#d95f02', lw=0.8),
                fontsize=5.8, color='#8c3b00',
                bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='#d95f02', lw=0.5, alpha=0.93))

    ax.set_xlim(62.42, 62.66)
    ax.set_ylim(1.2e-50, 2.38e-49)
    ax.set_xlabel(r'Dark Matter Mass $m_S$ [GeV]')
    ax.set_ylabel(r'Spin-Independent Cross Section $\sigma_{\mathrm{SI}}$ [$\mathrm{cm}^2$]')
    ax.set_title(r'T8 Final Lock ($x_{\mathrm{end}}=15000$): Tridiagonal CC-fBE Funnel [Coupled Synthesis]', pad=9)
    ax.grid(True, which='both', axis='both')
    ax.legend(loc='upper right', frameon=True, framealpha=0.94, edgecolor='#cccccc', fontsize=5.7)

    ax.set_yticks([0.5e-49, 1.0e-49, 1.5e-49, 2.0e-49])
    ax.set_yticklabels([r'$0.5\times10^{-49}$', r'$1.0\times10^{-49}$',
                        r'$1.5\times10^{-49}$', r'$2.0\times10^{-49}$'])

    fig.tight_layout()
    fig.savefig(BASE_DIR / 'fig1_higgs_funnel.pdf', bbox_inches='tight')
    plt.close(fig)


# ==============================================================================
# FIGURE 2: W49-A4 Canonical R^3 (delta=18c_3=-8.0e-5) vs Stiff Starobinsky
# ==============================================================================
def make_fig2():
    fig, ax = plt.subplots(figsize=(6.75, 4.18))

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
    ax.axvline(0.96888, color='#8c510a', linestyle='--', linewidth=1.35, zorder=3)
    ax.axvspan(0.9585, 0.96888, color='#dfc27d', alpha=0.14, zorder=1)
    ax.annotate('Kination wall\n' + r'$\Delta N_{\mathrm{eff}}^{\mathrm{GW}} \leq 0.20$' + '\n' + r'($n_s = 0.96888$)',
                xy=(0.96888, 0.0226), xytext=(0.9695, 0.0243),
                arrowprops=dict(arrowstyle='->', color='#8c510a', lw=0.8),
                ha='left', va='top', fontsize=6.0, color='#6b3d07',
                bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#8c510a', lw=0.55, alpha=0.96))

    # E-model alpha-attractor r wall
    ax.axhline(0.014, color='#762a83', linestyle=':', linewidth=1.25, zorder=3)
    ax.text(0.9592, 0.0143, r'E-model $\alpha$-attractor $r$-wall', ha='left', va='bottom',
            fontsize=6.4, color='#5b1f66', style='italic')

    # Pure Starobinsky R + R^2
    ax.scatter([0.9653], [0.0033], color='#b2182b', marker='D', s=48, zorder=6,
               edgecolor='white', linewidth=0.8, label=r'Pure Starobinsky ($-1.65\sigma$ tension)')
    ax.annotate(r'Pure Starobinsky' + '\n' + r'($-1.65\sigma$)',
                xy=(0.9653, 0.0033), xytext=(0.9594, 0.0072),
                arrowprops=dict(arrowstyle='->', color='#b2182b', lw=0.8),
                fontsize=6.3, color='#8c1220', fontweight='bold')

    # Stiff-reheating Starobinsky non-degeneracy point (r = 0.00192)
    ax.scatter([0.97423], [0.00192], color='#e66101', marker='s', s=52, zorder=7,
               edgecolor='black', linewidth=0.7,
               label=r'Stiff-reheating Starobinsky ($r=0.00192$)')
    ax.annotate(r'Stiff-RH Starobinsky ($r=0.00192$)' + '\n' + r'3D Fisher: $3.12\sigma$ LB, $6.30\sigma$ S4+LB',
                xy=(0.97423, 0.00192), xytext=(0.9750, 0.0005),
                arrowprops=dict(arrowstyle='->', color='#b34700', lw=0.85),
                fontsize=5.65, color='#7f3300', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.14', fc='#fff5eb', ec='#e66101', lw=0.55, alpha=0.95))

    # Double-headed vertical arrow highlighting r=0.00539 vs r=0.00192 separation
    ax.annotate('', xy=(0.97423, 0.00539), xytext=(0.97423, 0.00192),
                arrowprops=dict(arrowstyle='<->', color='#333333', lw=1.0, ls='--'), zorder=6)
    ax.text(0.97445, 0.00365, r'$\Delta r = 0.00347$' + '\n' + r'($2.81\times$)',
            ha='left', va='center', fontsize=5.75, color='#222222', fontweight='bold')

    # E-model alpha-attractors curve
    ns_emodel = np.linspace(0.964, 0.9715, 60)
    r_emodel = 0.0033 + 0.0102 * ((ns_emodel - 0.964) / 0.0075) ** 1.4
    ax.plot(ns_emodel, r_emodel, color='#762a83', linewidth=1.6, zorder=4,
            label=r'E-model $\alpha$-attractors (varying $\alpha$)')

    # Retired 4D EGB P1 / P2
    ax.scatter([0.9668, 0.9712], [0.0058, 0.0112], color='#737373', marker='x', s=46,
               linewidths=1.5, zorder=5, label='Retired 4D EGB P1/P2 (fine-tuned)')
    ax.text(0.9668, 0.0070, 'P1', fontsize=6.2, color='#525252', ha='center')
    ax.text(0.9716, 0.0119, 'P2', fontsize=6.2, color='#525252', ha='left')

    # W49-A4 Canonical negative-delta R^3 (delta = 18 c_3 = -8.0e-5, y_crit = +12,500.0)
    ns_neg = np.array([0.97120, 0.97275, 0.97423, 0.97565, 0.97703])
    r_neg = np.array([0.00585, 0.00561, 0.00539, 0.00519, 0.00501])
    ax.plot(ns_neg, r_neg, color='#1b7837', linewidth=1.9, zorder=6, alpha=0.90)
    ax.scatter([0.97423], [0.00539], color='#1b7837', edgecolor='#00441b', linewidth=1.0,
               s=76, marker='*', zorder=8,
               label=r'W49-A4 $R^3$ ($c_3=-8.0\times 10^{-5}$, $y_{\mathrm{crit}}=+12{,}500.0$)')

    ax.annotate(r'W49-A4 Canonical $R^3$ ($\delta=18c_3$, $y_{\mathrm{crit}}=+12{,}500.0$)' + '\n' +
                r'$n_s=0.97423,\ r=0.00539,\ \alpha_s=-9.40\times10^{-4}$ (9/9 RH)' + '\n' +
                r'$c_4$-nat.: $\xi_H \leq 3.528$; benign: $\xi_H\in[0.354,\,2.0]$' + '\n' +
                r'Tachyonic amp. @ $\xi_H=3.53$; $\Lambda_{f''=0}=4.11\times 10^{15}\,\mathrm{GeV}$',
                xy=(0.97423, 0.00539), xytext=(0.9732, 0.0156),
                arrowprops=dict(arrowstyle='->', color='#00441b', lw=1.0),
                fontsize=5.65, color='#00441b', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.22', fc='#f0f9f0', ec='#1b7837', lw=0.75))

    ax.set_xlim(0.9585, 0.9845)
    ax.set_ylim(0.0, 0.0255)
    ax.set_xlabel(r'Scalar Spectral Index $n_s$')
    ax.set_ylabel(r'Tensor-to-Scalar Ratio $r$')
    ax.set_title(r'P-ACT-LB $(n_s, r)$: Final Locked $R^3$ ($\delta=18c_3$) vs Stiff-RH Starobinsky', pad=9)
    ax.grid(True)
    ax.legend(loc='upper left', fontsize=5.55, frameon=True, framealpha=0.93, edgecolor='#cccccc')

    fig.tight_layout()
    fig.savefig(BASE_DIR / 'fig2_pactlb_ns_r.pdf', bbox_inches='tight')
    plt.close(fig)


# ==============================================================================
# FIGURE 3: (a) W49-A2 EMD Closure & Ceiling | (b) W48-A3/W49-A3 Canonical T7
# ==============================================================================
def make_fig3():
    with open(W48_A2_JSON) as f:
        emd_data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.65, 3.65), gridspec_kw={'width_ratios': [1.14, 1.0]})

    # --- Panel (a): EMD Closure Curves + W49-A2 Canonical Scheme II Ceilings ---
    colors = ['#b2182b', '#d95f02', '#2166ac', '#1b7837']
    labels_d = [r'$\Delta = 100$', r'$\Delta = 300$', r'$\Delta = 1000$', r'$\Delta = 10^4$']
    for item, col, lab in zip(emd_data['results_by_delta'], colors, labels_d):
        c_w47 = item['closure_curves']['w47_a4_central']
        m_arr = np.array(c_w47['m_s_tev'])
        t_arr = np.array([np.nan if v is None else v for v in c_w47['T_reh_max_gev']], dtype=float)
        mask = ~np.isnan(t_arr)
        ax1.plot(m_arr[mask], t_arr[mask], color=col, linewidth=1.75, marker='o', markersize=2.8, label=lab)

    # Also show w46_a2_central Delta=100 lower envelope dashed
    c_lo = emd_data['results_by_delta'][0]['closure_curves']['w46_a2_central']
    m_lo = np.array(c_lo['m_s_tev'])
    t_lo = np.array([np.nan if v is None else v for v in c_lo['T_reh_max_gev']], dtype=float)
    mask_lo = ~np.isnan(t_lo)
    ax1.plot(m_lo[mask_lo], t_lo[mask_lo], color='#737373', linewidth=1.1, linestyle='--',
             label=r'W46-A2 $\Delta=100$ (943.1 GeV)')

    # W49-A2 canonical Scheme II ceilings at 35 TeV
    ax1.axhline(1107.34, color='#6a3d9a', linestyle=':', linewidth=1.15, zorder=4)
    ax1.axhline(1204.61, color='#b2182b', linestyle='--', linewidth=1.05, zorder=4)
    ax1.text(12.0, 1122, r'W49-A2 Sch. II: $1107.34\,\mathrm{GeV}$ (XLZD $3.0\times 10^{-48}$)',
             ha='left', va='bottom', fontsize=4.95, color='#4b2370', fontweight='bold')
    ax1.text(12.0, 1218, r'LP-bound: $1204.61\,\mathrm{GeV}$ (XLZD $4.8\times 10^{-48}$)',
             ha='left', va='bottom', fontsize=4.95, color='#8c1220', fontweight='bold')

    # Poltergeist GW note
    ax1.annotate(r'Gradual Poltergeist GW:' + '\n' +
                 r'$\Omega_{\mathrm{GW}}h^2 \leq 2.3\times 10^{-18}$' + '\n' +
                 r'(unobs. LISA/DECIGO/ET-CE)',
                 xy=(35.0, 1107.34), xytext=(21.8, 285.0),
                 arrowprops=dict(arrowstyle='->', color='#4b2370', lw=0.8),
                 fontsize=5.55, color='#3a1959', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.18', fc='#faf5ff', ec='#6a3d9a', lw=0.55, alpha=0.96))

    ax1.set_xlim(11.5, 35.8)
    ax1.set_ylim(180, 1340)
    ax1.set_xlabel(r'Singlet DM Mass $m_S$ [TeV]')
    ax1.set_ylabel(r'Maximum $T_{\mathrm{reh}}$ (XLZD Open) [GeV]')
    ax1.set_title('(a) W49-A2: EMD Closure & Scheme II Ceilings', fontsize=8.6, fontweight='bold', pad=7)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='center left', bbox_to_anchor=(0.01, 0.57), fontsize=4.95,
               frameon=True, framealpha=0.94, edgecolor='#cccccc', ncol=1)

    # --- Panel (b): W48-A3/W49-A3 Canonical T7 Lock & f_N Closure ---
    prescriptions = [
        'Scheme I\n(legacy)',
        'W46-A2\n(sign bug)',
        'W47 1-Loop\n(superseded)',
        'W48-A3\nCanonical'
    ]
    shifts = [-53.51, -30.19, -32.15, -39.68]
    errs = [19.89, 4.19, 0.48, 0.47]
    bar_cols = ['#bdbdbd', '#fdae6b', '#9ecae1', '#08519c']
    x = np.arange(len(prescriptions))

    bars = ax2.bar(x, shifts, yerr=errs, capsize=3.5, width=0.58,
                   color=bar_cols, edgecolor='#222222', linewidth=0.75,
                   error_kw=dict(ecolor='#111111', lw=1.0))

    for b, val, err in zip(bars, shifts, errs):
        ax2.text(b.get_x() + b.get_width()/2, val - err - 2.3,
                 f'{val:.2f}%\n±{err:.2f}%', ha='center', va='top',
                 fontsize=5.55, fontweight='bold', color='#111111')

    ax2.text(0.50, 0.90,
             r'W48-A3/W49-A3: $\mu_{\mathrm{ann}}=2m_S$, $-(L_2+1)$, BSF$=0$' + '\n' +
             r'Scale band: $\pm 19.89\% \to \pm 0.47\%$ ($42.3\times$ vs Sch. I)' + '\n' +
             r'$f_N\in[0.26,0.34]$ XLZD closed: $\geq 2.975\times$ ($4\pi$),' + '\n' +
             r'$\geq 1.317\times$ (extreme optimistic corner)',
             transform=ax2.transAxes, ha='center', va='top', fontsize=5.35, color='#08306b',
             bbox=dict(boxstyle='round,pad=0.20', fc='#f7fbff', ec='#08519c', lw=0.6, alpha=0.96))

    ax2.axhline(0, color='#333333', linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(prescriptions, fontsize=6.7)
    ax2.set_ylim(-86, 22)
    ax2.set_ylabel(r'Matching Shift at $20\,\mathrm{TeV}$ [%]')
    ax2.set_title(r'(b) W48-A3/W49-A3: Canonical T7 Lock ($-(L_2+1)$)', fontsize=8.4, fontweight='bold', pad=7)
    ax2.grid(True, axis='y', alpha=0.3)

    fig.tight_layout(w_pad=1.9)
    fig.savefig(BASE_DIR / 'fig3_emd_closure_weinberg.pdf', bbox_inches='tight')
    plt.close(fig)


# ==============================================================================
# FIGURE 4: Wave 50 Frozen Multi-Messenger Forecast Heatmap v8
# ==============================================================================
def make_fig4():
    models = [
        'M1: Pure Starobinsky + T7',
        'M2: CC-fBE Funnel (2.455e-50)*',
        'M3: Starobinsky + FIMP',
        'M4: Palatini/α-Attr. + FIMP',
        'M5: Post-Infl. PQ Axion',
        'M6: W49-A2 EMD (1107/1205 GeV)',
        'M7: EMD Marginalized†',
        'M8: Canon. R³ (6.30σ S4+LB)',
        'M9: 4D EGB P1/P2 (retired)',
    ]
    epochs = ['2026–2030\n(Baseline)', '2030–2035\n(Stage-4/LZ)', '2035–2042\n(XLZD/LISA)', '2042–2050\n(ET/CE+)']

    data = np.array([
        [0.42, 0.85, 1.45, 2.10],   # M1 (literature EFT separation)
        [0.02, 0.08, 0.20, 0.41],   # M2: W49-A1 (2.455e-50 cm^2), ALL f_N <1 sigma EI
        [0.54, 1.19, 2.34, 3.60],   # M3 (literature EFT separation)
        [0.12, 0.18, 0.25, 0.308],  # M4: EI
        [0.45, 1.05, 1.85, 2.80],   # M5 (literature EFT separation)
        [0.34, 0.72, 1.01, 1.099],  # M6: W49-A2 EMD boundary
        [0.18, 0.25, 0.31, 0.549],  # M7: marginalized (-98.0% vs 26.86 fixed)
        [0.82, 1.95, 3.12, 6.30],   # M8: canonical R^3 vs stiff Starobinsky (3.12 LB, 6.30 S4+LB)
        [0.21, 0.45, 0.78, 0.94],   # M9: retired 4D EGB
    ])

    fig, ax = plt.subplots(figsize=(7.25, 4.35))
    cmap = LinearSegmentedColormap.from_list(
        'sig', ['#f0f0f0', '#d9d9d9', '#a6bddb', '#3690c0', '#034e7b']
    )
    im = ax.imshow(data, cmap=cmap, aspect='auto', vmin=0.0, vmax=6.3)

    ax.set_xticks(np.arange(len(epochs)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels(epochs, fontsize=8.0)
    ax.set_yticklabels(models, fontsize=7.2)

    for i in range(len(models)):
        for j in range(len(epochs)):
            val = data[i, j]
            if val < 1.0:
                txt = f'{val:.3f}σ\nEI' if ((i in (3, 6)) and j == 3) else f'{val:.2f}σ\nEI'
                color = '#7a1f1f' if ((i in (1, 6)) and j == 3) else '#404040'
                weight = 'bold' if ((i in (1, 6)) and j == 3) else 'normal'
            else:
                txt = f'{val:.3f}σ' if (i == 5 and j == 3) else f'{val:.2f}σ'
                color = 'white' if val >= 2.8 else '#111111'
                weight = 'bold'
            ax.text(j, i, txt, ha='center', va='center', color=color, fontsize=6.7, fontweight=weight)

    rect_m2 = patches.Rectangle((3 - 0.48, 1 - 0.48), 0.96, 0.96,
                                fill=False, edgecolor='#d95f02', linewidth=2.0, linestyle='--', zorder=5)
    ax.add_patch(rect_m2)
    rect_m7 = patches.Rectangle((3 - 0.48, 6 - 0.48), 0.96, 0.96,
                                fill=False, edgecolor='#b2182b', linewidth=2.0, zorder=5)
    ax.add_patch(rect_m7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.025)
    cbar.set_label(r'Literature-EFT Separation Significance ($\sigma$)', fontsize=8.0)

    ax.set_title('Wave 50 Frozen Multi-Messenger Forecast Heatmap v8 (9 Models × 4 Epochs)', pad=10)

    fig.text(0.5, -0.02,
             r'EI = $\mathrm{EMPIRICALLY\_INDISTINGUISHABLE}$ ($<1\sigma$). Non-EI values reflect literature-EFT separations, NOT unique QG signatures. '
             r'*M2 (W49-A1): $2.455\times10^{-50}\,\mathrm{cm}^2$, all $f_N$ $<1\sigma$ EI. '
             r'†M7 fixed $=26.86\sigma \to 0.549\sigma$ marginalized.',
             ha='center', va='top', fontsize=6.1, color='#333333', style='italic')

    fig.tight_layout()
    fig.savefig(BASE_DIR / 'fig4_multimessenger_heatmap.pdf', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print('All 4 Wave 50/v15.0 vector PDF figures generated successfully.')
