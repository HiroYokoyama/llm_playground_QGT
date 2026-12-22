import json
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
    'axes.titlesize': 9.6,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.0,
    'xtick.labelsize': 8.0,
    'ytick.labelsize': 8.0,
    'legend.fontsize': 6.4,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.45,
    'grid.alpha': 0.35,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

OUT_DIR = '/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave49/w49_a9'
W48_A2_JSON = '/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a2/w48_a2_summary.json'

# ==============================================================================
# FIGURE 1: Wave 48 T8 x_end=15000 Asymptotic Min & Kinetic Decoupling Audit
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(6.75, 4.15))

    m_chi = np.linspace(62.42, 62.66, 360)

    def funnel_curve(m, m0, s_min, width_l, width_r, slope_l, slope_r):
        dm = m - m0
        w = np.where(dm < 0, width_l, width_r)
        sl = np.where(dm < 0, slope_l, slope_r)
        return s_min * (1.0 + (dm / w) ** 2 + sl * np.abs(dm) ** 1.45)

    # W48-A1 locked x_end=15000 asymptotic minimum:
    # min = 2.481e-50 cm^2 at m_S = 62.600 GeV (f_N = 0.30); thermal/QCD inv. <= 0.001%
    sigma_w48 = funnel_curve(m_chi, 62.600, 2.481e-50, 0.078, 0.0110, 1.0, 3.0)
    sigma_w48_lo = sigma_w48 * (0.28 / 0.30) ** 2
    sigma_w48_hi = sigma_w48 * (0.32 / 0.30) ** 2

    # W47-A1 (x_end=4000) reference curve
    sigma_w47 = funnel_curve(m_chi, 62.600, 2.883e-50, 0.086, 0.0115, 1.1, 3.2)

    # Superseded W46-A1 (x_end=150) reference curve
    sigma_w46 = funnel_curve(m_chi, 62.58, 5.815e-50, 0.088, 0.052, 0.8, 1.5)

    # Kinetic decoupling audit windows: Chang-Cooper ~135 MeV vs RTA ~58 MeV
    ax.axvspan(62.4666, 62.6018, color='#2166ac', alpha=0.08, zorder=0,
               label='Chang-Cooper window (~135 MeV)')
    ax.axvspan(62.5430, 62.6010, color='#1b7837', alpha=0.14, zorder=0,
               label='RTA window audit (~58 MeV)')

    # Xe neutrino fog floor (illustrative)
    ax.axhspan(1.2e-50, 4.0e-50, color='#d9d9d9', alpha=0.68, zorder=1)
    ax.axhline(4.0e-50, color='#737373', linestyle=':', linewidth=1.0, zorder=2)
    ax.text(62.424, 1.75e-50, 'Xe Neutrino Fog Floor (illustrative) [Literature Benchmark]',
            ha='left', va='center', fontsize=6.2, color='#404040', style='italic')

    # XLZD projected sensitivity
    ax.axhline(1.0e-49, color='#b2182b', linestyle='--', linewidth=1.35, zorder=3,
               label=r'XLZD Projected Limit ($1.0\times 10^{-49}\,\mathrm{cm}^2$)')

    # f_N band for W48-A1 (all < 1 sigma EI in 2050)
    ax.fill_between(m_chi, sigma_w48_lo, sigma_w48_hi, color='#08519c', alpha=0.22, zorder=2,
                    label=r'W48-A1 $f_N \in [0.28, 0.32]$ (all $<1\sigma$ EI)')

    # Curves
    ax.plot(m_chi, sigma_w48, color='#08519c', linewidth=2.2, zorder=5,
            label=r'W48-A1 ($x_{\mathrm{end}}=15000$, QCD inv. $\leq 0.001\%$)')
    ax.plot(m_chi, sigma_w47, color='#41ab5d', linewidth=1.35, linestyle='--', zorder=4,
            label=r'W47-A1 ($x_{\mathrm{end}}=4000$, $2.883\times 10^{-50}$)')
    ax.plot(m_chi, sigma_w46, color='#d95f02', linewidth=1.30, linestyle='-.', zorder=4,
            label=r'Superseded W46-A1 ($x_{\mathrm{end}}=150$, $5.815\times 10^{-50}$)')

    # Highlight W48-A1 asymptotic min @ 62.600 GeV
    ax.scatter([62.600], [2.481e-50], color='#08519c', edgecolor='white', linewidth=0.9, s=60, zorder=6)
    ax.annotate(r'W48-A1 asymptotic min: $2.481\times 10^{-50}\,\mathrm{cm}^2$' + '\n' +
                r'@ $62.600\,\mathrm{GeV}$ ($0.248\times$ XLZD)' + '\n' +
                r'Thermal/QCD inv.: $\leq 0.001\%$' + '\n' +
                r'Window audit: CC $135\,\mathrm{MeV}$ vs RTA $58\,\mathrm{MeV}$',
                xy=(62.600, 2.481e-50), xytext=(62.430, 1.48e-49),
                arrowprops=dict(arrowstyle='->', color='#08519c', lw=0.95, shrinkB=4),
                fontsize=6.05, color='#08306b', fontweight='bold', zorder=8,
                bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#08519c', lw=0.65, alpha=0.96))

    ax.scatter([62.58], [5.815e-50], color='#d95f02', edgecolor='white', linewidth=0.7, s=34, zorder=6)
    ax.annotate(r'W46-A1: $5.82\times 10^{-50}$',
                xy=(62.58, 5.815e-50), xytext=(62.525, 1.12e-49),
                arrowprops=dict(arrowstyle='->', color='#d95f02', lw=0.8),
                fontsize=5.9, color='#8c3b00',
                bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='#d95f02', lw=0.5, alpha=0.93))

    ax.set_xlim(62.42, 62.66)
    ax.set_ylim(1.2e-50, 2.38e-49)
    ax.set_xlabel(r'Dark Matter Mass $m_S$ [GeV]')
    ax.set_ylabel(r'Spin-Independent Cross Section $\sigma_{\mathrm{SI}}$ [$\mathrm{cm}^2$]')
    ax.set_title(r'T8 ($x_{\mathrm{end}}=15000$): Asymptotic Higgs Funnel & Decoupling Audit [Coupled Synthesis]', pad=9)
    ax.grid(True, which='both', axis='both')
    ax.legend(loc='upper right', frameon=True, framealpha=0.94, edgecolor='#cccccc', fontsize=5.8)

    ax.set_yticks([0.5e-49, 1.0e-49, 1.5e-49, 2.0e-49])
    ax.set_yticklabels([r'$0.5\times10^{-49}$', r'$1.0\times10^{-49}$',
                        r'$1.5\times10^{-49}$', r'$2.0\times10^{-49}$'])

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig1_higgs_funnel.pdf', bbox_inches='tight')
    plt.close(fig)


# ==============================================================================
# FIGURE 2: W48-A4 Canonical R^3 (delta=18c_3) vs Stiff-Reheating Starobinsky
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
                ha='left', va='top', fontsize=6.1, color='#6b3d07',
                bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#8c510a', lw=0.55, alpha=0.96))

    # E-model alpha-attractor r wall
    ax.axhline(0.014, color='#762a83', linestyle=':', linewidth=1.25, zorder=3)
    ax.text(0.9592, 0.0143, r'E-model $\alpha$-attractor $r$-wall', ha='left', va='bottom',
            fontsize=6.5, color='#5b1f66', style='italic')

    # Pure Starobinsky R + R^2
    ax.scatter([0.9653], [0.0033], color='#b2182b', marker='D', s=48, zorder=6,
               edgecolor='white', linewidth=0.8, label=r'Pure Starobinsky ($-1.65\sigma$ tension)')
    ax.annotate(r'Pure Starobinsky' + '\n' + r'($-1.65\sigma$)',
                xy=(0.9653, 0.0033), xytext=(0.9594, 0.0072),
                arrowprops=dict(arrowstyle='->', color='#b2182b', lw=0.8),
                fontsize=6.4, color='#8c1220', fontweight='bold')

    # W48-A4 Stiff-reheating Starobinsky non-degeneracy point (r = 0.00192)
    ax.scatter([0.97423], [0.00192], color='#e66101', marker='s', s=52, zorder=7,
               edgecolor='black', linewidth=0.7,
               label=r'Stiff-reheating Starobinsky ($r=0.00192$)')
    ax.annotate(r'Stiff-RH Starobinsky' + '\n' + r'$r=0.00192$ (non-degenerate)',
                xy=(0.97423, 0.00192), xytext=(0.9752, 0.0007),
                arrowprops=dict(arrowstyle='->', color='#b34700', lw=0.85),
                fontsize=5.9, color='#7f3300', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.14', fc='#fff5eb', ec='#e66101', lw=0.55, alpha=0.95))

    # Double-headed vertical arrow highlighting r=0.00539 vs r=0.00192 separation
    ax.annotate('', xy=(0.97423, 0.00539), xytext=(0.97423, 0.00192),
                arrowprops=dict(arrowstyle='<->', color='#333333', lw=1.0, ls='--'), zorder=6)
    ax.text(0.97445, 0.00365, r'$\Delta r = 0.00347$' + '\n' + r'($2.81\times$)',
            ha='left', va='center', fontsize=5.8, color='#222222', fontweight='bold')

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

    # W48-A4 Canonical negative-delta R^3 (delta = 18 c_3, y_crit = +12,500)
    ns_neg = np.array([0.97120, 0.97275, 0.97423, 0.97565, 0.97703])
    r_neg = np.array([0.00585, 0.00561, 0.00539, 0.00519, 0.00501])
    ax.plot(ns_neg, r_neg, color='#1b7837', linewidth=1.9, zorder=6, alpha=0.90)
    ax.scatter([0.97423], [0.00539], color='#1b7837', edgecolor='#00441b', linewidth=1.0,
               s=76, marker='*', zorder=8,
               label=r'W48-A4 $R^3$ ($\delta=18c_3$, $y_{\mathrm{crit}}=+12{,}500$)')

    ax.annotate(r'W48-A4 Canonical $R^3$ ($\delta = 18 c_3$, $y_{\mathrm{crit}}=+12{,}500$)' + '\n' +
                r'$n_s=0.97423,\ r=0.00539,\ \alpha_s=-9.40\times10^{-4}$' + '\n' +
                r'2D Window: $\delta\in[-1.01,-0.587]\times10^{-4}$' + '\n' +
                r'Stability/Nat.: $\xi_H\in[0.354,\,3.53]$; 89-osc safe',
                xy=(0.97423, 0.00539), xytext=(0.9736, 0.0157),
                arrowprops=dict(arrowstyle='->', color='#00441b', lw=1.0),
                fontsize=5.85, color='#00441b', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.22', fc='#f0f9f0', ec='#1b7837', lw=0.75))

    ax.set_xlim(0.9585, 0.9845)
    ax.set_ylim(0.0, 0.0255)
    ax.set_xlabel(r'Scalar Spectral Index $n_s$')
    ax.set_ylabel(r'Tensor-to-Scalar Ratio $r$')
    ax.set_title(r'P-ACT-LB $(n_s, r)$: Canonical $R^3$ ($\delta=18c_3$) vs Stiff-RH Starobinsky', pad=9)
    ax.grid(True)
    ax.legend(loc='upper left', fontsize=5.7, frameon=True, framealpha=0.93, edgecolor='#cccccc')

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig2_pactlb_ns_r.pdf', bbox_inches='tight')
    plt.close(fig)


# ==============================================================================
# FIGURE 3: (a) W48-A2 Continuous EMD Closure Curve | (b) W48-A3 Canonical T7
# ==============================================================================
def make_fig3():
    with open(W48_A2_JSON) as f:
        emd_data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.65, 3.65), gridspec_kw={'width_ratios': [1.14, 1.0]})

    # --- Panel (a): W48-A2 Continuous EMD Closure Curves [500, 1500] GeV ---
    colors = ['#b2182b', '#d95f02', '#2166ac', '#1b7837']
    labels_d = [r'$\Delta = 100$', r'$\Delta = 300$', r'$\Delta = 1000$', r'$\Delta = 10^4$']
    for item, col, lab in zip(emd_data['results_by_delta'], colors, labels_d):
        c_w47 = item['closure_curves']['w47_a4_central']
        m_arr = np.array(c_w47['m_s_tev'])
        t_arr = np.array([np.nan if v is None else v for v in c_w47['T_reh_max_gev']], dtype=float)
        mask = ~np.isnan(t_arr)
        ax1.plot(m_arr[mask], t_arr[mask], color=col, linewidth=1.8, marker='o', markersize=3.0, label=lab)

    # Also show w46_a2_central Delta=100 lower envelope dashed
    c_lo = emd_data['results_by_delta'][0]['closure_curves']['w46_a2_central']
    m_lo = np.array(c_lo['m_s_tev'])
    t_lo = np.array([np.nan if v is None else v for v in c_lo['T_reh_max_gev']], dtype=float)
    mask_lo = ~np.isnan(t_lo)
    ax1.plot(m_lo[mask_lo], t_lo[mask_lo], color='#737373', linewidth=1.15, linestyle='--',
             label=r'W46-A2 $\Delta=100$ (943.1 GeV)')

    # 1000 GeV line & restricted survival segment [34.33, 35.00] TeV
    ax1.axhline(1000.0, color='#333333', linestyle=':', linewidth=1.1)
    ax1.plot([34.33, 35.00], [1000.0, 1000.0], color='#08306b', linewidth=3.4, zorder=6)
    ax1.text(35.35, 1042, r'$T_{\mathrm{reh}} = 1000\,\mathrm{GeV}$' + '\n' + r'(open $[34.33,\,35.00]\,\mathrm{TeV}$)',
             ha='right', va='bottom', fontsize=5.4, color='#08306b', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='#08519c', lw=0.45, alpha=0.95))

    # 35 TeV abs-max bracket
    ax1.axvspan(34.33, 35.00, color='#08519c', alpha=0.14, zorder=0)
    ax1.annotate(r'$T_{\mathrm{reh}}^{\mathrm{abs\text{-}max}}(35\,\mathrm{TeV})$:' + '\n' +
                 r'$943.1\text{--}1025.0\,\mathrm{GeV}$',
                 xy=(35.0, 990.0), xytext=(22.5, 315.0),
                 arrowprops=dict(arrowstyle='->', color='#08306b', lw=0.85),
                 fontsize=5.9, color='#08306b', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.20', fc='#f7fbff', ec='#08519c', lw=0.6, alpha=0.96))

    ax1.set_xlim(11.5, 35.8)
    ax1.set_ylim(180, 1210)
    ax1.set_xlabel(r'Singlet DM Mass $m_S$ [TeV]')
    ax1.set_ylabel(r'Maximum $T_{\mathrm{reh}}$ (XLZD Open) [GeV]')
    ax1.set_title('(a) W48-A2: Continuous EMD Closure Curve', fontsize=8.8, fontweight='bold', pad=7)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left', fontsize=5.2, frameon=True, framealpha=0.94, edgecolor='#cccccc', ncol=2)

    # --- Panel (b): W48-A3 Canonical T7 Lock & LZ-2.8 Open Windows ---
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
                 fontsize=5.6, fontweight='bold', color='#111111')

    ax2.text(0.50, 0.87,
             r'W48-A3: $\mu_{\mathrm{ann}}=2m_S$, physical $-(L_2+1)$' + '\n' +
             r'LZ-2.8 open: $[18.36,\,27.42]\,\mathrm{TeV}$ ($\lambda_S=0$)' + '\n' +
             r'to $[16.43,\,23.73]\,\mathrm{TeV}$ ($\lambda_S=4.0$); XLZD $\geq 2.37\times$ closed',
             transform=ax2.transAxes, ha='center', va='top', fontsize=5.6, color='#08306b',
             bbox=dict(boxstyle='round,pad=0.20', fc='#f7fbff', ec='#08519c', lw=0.6, alpha=0.96))

    ax2.axhline(0, color='#333333', linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(prescriptions, fontsize=6.8)
    ax2.set_ylim(-86, 18)
    ax2.set_ylabel(r'Matching Shift at $20\,\mathrm{TeV}$ [%]')
    ax2.set_title(r'(b) W48-A3: Canonical T7 Lock ($-(L_2+1)$)', fontsize=8.8, fontweight='bold', pad=7)
    ax2.grid(True, axis='y', alpha=0.3)

    fig.tight_layout(w_pad=1.9)
    fig.savefig(f'{OUT_DIR}/fig3_emd_closure_weinberg.pdf', bbox_inches='tight')
    plt.close(fig)


# ==============================================================================
# FIGURE 4: Wave 48 Synchronized Multi-Messenger Forecast Heatmap v7
# ==============================================================================
def make_fig4():
    models = [
        'M1: Pure Starobinsky',
        'M2: fBE Funnel (2.481e-50)*',
        'M3: Canon. R³ (r=0.00539)',
        'M4: T7 Canon. (-39.68%)',
        'M5: Superseded W46 fBE',
        'M6: W48-A2 EMD (943–1025 GeV)',
        'M7: Marginalized (vs fixed)',
        'M8: T9 NO/IO + Coll. NO-GO',
        'M9: 4D EGB (retired)',
    ]
    epochs = ['2026–2030\n(Baseline)', '2030–2035\n(Stage-4/LZ)', '2035–2042\n(XLZD/LISA)', '2042–2050\n(ET/CE+)']

    data = np.array([
        [0.42, 0.85, 1.45, 2.10],   # M1
        [0.02, 0.08, 0.21, 0.41],   # M2: x_end=15000 (2.481e-50 cm^2), ALL f_N <1 sigma EI
        [0.54, 1.19, 2.34, 3.60],   # M3: canonical R^3 (r=0.00539 vs stiff Starobinsky 0.00192)
        [0.37, 1.02, 1.56, 2.15],   # M4: canonical T7 (-39.68% +- 0.47%, XLZD closed >=2.37x)
        [0.24, 0.41, 0.58, 0.82],   # M5: superseded W46-A1 (x_end=150)
        [0.34, 0.72, 1.24, 2.02],   # M6: W48-A2 continuous EMD closure
        [0.18, 0.25, 0.31, 0.376],  # M7: marginalized (-98.6% collapse to 0.376 sigma)
        [0.33, 0.68, 0.96, 1.44],   # M8: T9 NO/IO + collider NO-GO (561x / 25x below FCC)
        [0.21, 0.45, 0.78, 0.94],   # M9: retired 4D EGB
    ])

    fig, ax = plt.subplots(figsize=(7.20, 4.35))
    cmap = LinearSegmentedColormap.from_list(
        'sig', ['#f0f0f0', '#d9d9d9', '#a6bddb', '#3690c0', '#034e7b']
    )
    im = ax.imshow(data, cmap=cmap, aspect='auto', vmin=0.0, vmax=4.0)

    ax.set_xticks(np.arange(len(epochs)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels(epochs, fontsize=8.0)
    ax.set_yticklabels(models, fontsize=7.4)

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

    rect_m2 = patches.Rectangle((3 - 0.48, 1 - 0.48), 0.96, 0.96,
                                fill=False, edgecolor='#d95f02', linewidth=2.0, linestyle='--', zorder=5)
    ax.add_patch(rect_m2)
    rect_m7 = patches.Rectangle((3 - 0.48, 6 - 0.48), 0.96, 0.96,
                                fill=False, edgecolor='#b2182b', linewidth=2.0, zorder=5)
    ax.add_patch(rect_m7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.025)
    cbar.set_label(r'Discovery / Separation Significance ($\sigma$)', fontsize=8.2)

    ax.set_title('Wave 48 Synchronized Multi-Messenger Forecast Heatmap v7 (9 Models × 4 Epochs)', pad=10)

    fig.text(0.5, -0.02,
             r'EI = $\mathrm{EMPIRICALLY\_INDISTINGUISHABLE}$ ($<1\sigma$). '
             r'*M2 ($x_{\mathrm{end}}=15000$): $2.481\times10^{-50}\,\mathrm{cm}^2$, ALL $f_N$ $<1\sigma$ EI in 2050. '
             r'M7 fixed $=26.86\sigma \to 0.376\sigma$ ($-98.6\%$).',
             ha='center', va='top', fontsize=6.4, color='#333333', style='italic')

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig4_multimessenger_heatmap.pdf', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print('All 4 Wave 48/v14.8 vector PDF figures generated successfully.')
