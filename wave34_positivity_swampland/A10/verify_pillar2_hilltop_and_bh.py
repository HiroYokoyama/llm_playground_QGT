import json
import csv
import math
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
import sympy as sp

# ==============================================================================
# PART A: Inverse-Power-Law Hilltop (q=1, 2) Slow-Roll & eta-Problem Attack
# V(phi) = V0 * [1 - (mu / phi)^q]   (M_Pl = 1)
# Note: Also check classic hilltop V(phi) = V0 * [1 - (phi/mu)^p] for contrast
# ==============================================================================
def ipl_V_norm(phi, mu, q):
    return 1.0 - (mu / phi) ** q

def ipl_dV_norm(phi, mu, q):
    return q * (mu ** q) / (phi ** (q + 1))

def ipl_d2V_norm(phi, mu, q):
    return -q * (q + 1) * (mu ** q) / (phi ** (q + 2))

def ipl_slow_roll(phi, mu, q, c_H=0.0, dlam=0.0):
    # Include Hubble-induced mass perturbation Delta V / V0 = 0.5 * c_H * phi^2
    # (since 3 H^2 = V0 in slow roll, 0.5 * c_H * 3 H^2 * phi^2 = 0.5 * c_H * V0 * phi^2)
    # and quartic perturbation Delta V / V0 = 0.25 * dlam * phi^4
    v = ipl_V_norm(phi, mu, q) + 0.5 * c_H * phi**2 + 0.25 * dlam * phi**4
    dv = ipl_dV_norm(phi, mu, q) + c_H * phi + dlam * phi**3
    d2v = ipl_d2V_norm(phi, mu, q) + c_H + 3.0 * dlam * phi**2
    if v <= 0:
        return None
    eps = 0.5 * (dv / v) ** 2
    eta = d2v / v
    return v, dv, d2v, eps, eta

def solve_ipl_case(mu, q, N_target=55.0, c_H=0.0, dlam=0.0):
    # Find phi_end where eps_V = 1 on the left side (near mu)
    phi_min = mu * 1.0001
    def eps_minus_1(phi):
        res = ipl_slow_roll(phi, mu, q, c_H, dlam)
        return 1e9 if res is None else res[3] - 1.0

    # Find bracket for phi_end
    grid = np.geomspace(mu * 1.001, max(10.0, mu * 50.0), 400)
    vals = [eps_minus_1(g) for g in grid]
    phi_end = None
    for i in range(len(vals) - 1):
        if vals[i] > 0 and vals[i+1] < 0:
            phi_end = brentq(eps_minus_1, grid[i], grid[i+1])
            break
    if phi_end is None:
        return None

    def efolds(phi_star):
        def integrand(p):
            res = ipl_slow_roll(p, mu, q, c_H, dlam)
            if res is None or res[1] <= 0:
                return np.nan
            return res[0] / res[1]
        val, _ = quad(integrand, phi_end, phi_star, limit=200)
        return val

    # Search upward for phi_star giving N_target (stop if dv <= 0)
    def find_dv_zero():
        for p in np.geomspace(phi_end * 1.01, 200.0, 500):
            res = ipl_slow_roll(p, mu, q, c_H, dlam)
            if res is None or res[1] <= 0:
                return p
        return 200.0

    phi_max = find_dv_zero() * 0.999
    if phi_max <= phi_end * 1.001:
        return None
    N_max = efolds(phi_max)
    if np.isnan(N_max) or N_max < N_target:
        return {"failed": True, "reason": "Insufficient e-folds before dV=0", "N_max": float(N_max) if not np.isnan(N_max) else 0.0}

    phi_star = brentq(lambda p: efolds(p) - N_target, phi_end * 1.001, phi_max)
    v, dv, d2v, eps, eta = ipl_slow_roll(phi_star, mu, q, c_H, dlam)
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    # Scale of inflation from A_s = 2.1e-9: V_* / (24 pi^2 eps) = A_s
    A_s = 2.1e-9
    V_star_Mpl4 = 24.0 * math.pi**2 * A_s * eps
    V_quarter_GeV = (V_star_Mpl4 ** 0.25) * 2.435e18
    H_star_GeV = math.sqrt(V_star_Mpl4 / 3.0) * 2.435e18
    return {
        "failed": False,
        "mu_Mpl": mu,
        "q": q,
        "N": N_target,
        "c_H": c_H,
        "dlam": dlam,
        "phi_end_Mpl": round(phi_end, 4),
        "phi_star_Mpl": round(phi_star, 4),
        "eps_V": eps,
        "eta_V": eta,
        "n_s": round(ns, 5),
        "r": round(r, 6),
        "V_star_quarter_GeV": V_quarter_GeV,
        "H_star_GeV": H_star_GeV,
    }

ipl_baseline = []
for q in [1, 2]:
    for mu in [0.1, 0.5, 1.0, 2.0]:
        for N in [50.0, 55.0, 60.0]:
            res = solve_ipl_case(mu, q, N_target=N)
            if res and not res["failed"]:
                ipl_baseline.append(res)

# eta-problem sweep: find critical |c_H| pushing n_s outside P-ACT-LB 1-sigma [0.971, 0.977]
# (assuming N=55, mu=0.5 M_Pl)
eta_tuning = {}
for q in [1, 2]:
    base = solve_ipl_case(0.5, q, N_target=55.0, c_H=0.0)
    # Positive c_H increases n_s by +2*c_H (roughly)
    c_H_pos_crit = None
    for ch in np.geomspace(1e-5, 5e-2, 200):
        r = solve_ipl_case(0.5, q, N_target=55.0, c_H=ch)
        if r is None or r.get("failed") or r["n_s"] > 0.977:
            c_H_pos_crit = float(ch)
            break
    c_H_neg_crit = None
    for ch in np.geomspace(1e-5, 5e-2, 200):
        r = solve_ipl_case(0.5, q, N_target=55.0, c_H=-ch)
        if r is None or r.get("failed") or r["n_s"] < 0.971:
            c_H_neg_crit = float(-ch)
            break
    # Quartic dlam sensitivity (dlam > 0 kills plateau / shifts eta by +3*dlam*phi^2)
    dlam_crit = None
    for dl in np.geomspace(1e-7, 1e-2, 200):
        r = solve_ipl_case(0.5, q, N_target=55.0, dlam=dl)
        if r is None or r.get("failed") or r["n_s"] > 0.977:
            dlam_crit = float(dl)
            break
    eta_tuning[f"q={q}_mu=0.5_N=55"] = {
        "base_n_s": base["n_s"],
        "base_r": base["r"],
        "base_phi_star_Mpl": base["phi_star_Mpl"],
        "base_V_quarter_GeV": base["V_star_quarter_GeV"],
        "c_H_pos_crit_1sigma": c_H_pos_crit,
        "c_H_neg_crit_1sigma": c_H_neg_crit,
        "dlam_pos_crit_1sigma": dlam_crit,
        "delta_lambda_physical_H4_crit": dlam_crit * base["V_star_quarter_GeV"]**4 / (2.435e18**4) if dlam_crit else None,
        "dlam_physical_quartic_coupling_crit": dlam_crit * (base["V_star_quarter_GeV"] / 2.435e18)**4 if dlam_crit else None,
    }

# Also check super-Planckian excursion Delta_phi for standard mu=0.1, 0.5, 1.0
# and check small-field classic hilltop V = V0 [1 - (phi/mu)^4] for comparison
def classic_hilltop_eta_crit(mu=0.1, p=4):
    # At N=55, phi_* << mu: N ~ mu^p / (p*(p-2)*phi_*^(p-2)) for p>2
    phi_star = (mu**p / (p * (p - 2) * 55.0)) ** (1.0 / (p - 2))
    eps_star = 0.5 * (p * phi_star**(p-1) / mu**p)**2
    eta_star = -p * (p - 1) * phi_star**(p-2) / mu**p
    ns = 1.0 - 6 * eps_star + 2 * eta_star
    r = 16 * eps_star
    return {"mu_Mpl": mu, "p": p, "phi_star_Mpl": phi_star, "n_s": ns, "r": r,
            "c_H_1sigma_shift_bound": 0.0015}  # 2*c_H < 0.003 => |c_H| < 1.5e-3

classic_ht = [classic_hilltop_eta_crit(mu=0.1, p=4), classic_hilltop_eta_crit(mu=0.5, p=4)]

# ==============================================================================
# PART B: Simpson-Visser Black-Bounce Exact SymPy GR Verification
# ds^2 = -f(r) dt^2 + f(r)^-1 dr^2 + h(r)^2 dOmega^2
# f(r) = 1 - 2M / sqrt(r^2 + a^2),  h(r) = sqrt(r^2 + a^2)
# ==============================================================================
r, t, th, ph = sp.symbols('r t theta phi', real=True)
M, a = sp.symbols('M a', positive=True)
h = sp.sqrt(r**2 + a**2)
f = 1 - 2*M / h

# Metric g_{mu nu}
coords = [t, r, th, ph]
g = sp.diag(-f, 1/f, h**2, h**2 * sp.sin(th)**2)
g_inv = g.inv()

# Christoffel symbols Gamma^lam_{mu nu}
dim = 4
Gamma = [[[sp.Integer(0) for _ in range(dim)] for _ in range(dim)] for _ in range(dim)]
for lam in range(dim):
    for mu in range(dim):
        for nu in range(dim):
            s = sp.Integer(0)
            for sig in range(dim):
                s += sp.Rational(1, 2) * g_inv[lam, sig] * (
                    sp.diff(g[sig, nu], coords[mu])
                    + sp.diff(g[sig, mu], coords[nu])
                    - sp.diff(g[mu, nu], coords[sig])
                )
            Gamma[lam][mu][nu] = sp.simplify(s)

# Ricci tensor R_{mu nu} (only diagonal components needed by spherical symmetry)
R_diag = []
for mu in range(dim):
    val = sp.Integer(0)
    for lam in range(dim):
        term1 = sp.diff(Gamma[lam][mu][mu], coords[lam])
        term2 = sp.diff(Gamma[lam][mu][lam], coords[mu])
        term3 = sum(Gamma[lam][lam][sig] * Gamma[sig][mu][mu] for sig in range(dim))
        term4 = sum(Gamma[lam][mu][sig] * Gamma[sig][lam][mu] for sig in range(dim))
        val += term1 - term2 + term3 - term4
    R_diag.append(sp.simplify(val))

# Mixed Ricci R^mu_nu and Ricci scalar R
R_mix = [sp.simplify(g_inv[mu, mu] * R_diag[mu]) for mu in range(dim)]
R_scalar = sp.simplify(sum(R_mix))
# Mixed Einstein tensor G^mu_nu = R^mu_nu - 1/2 delta^mu_nu R
G_mix = [sp.simplify(R_mix[mu] - sp.Rational(1, 2) * R_scalar) for mu in range(dim)]

# In signature (-,+,+,+): G^t_t = -8pi rho, G^r_r = 8pi p_r, G^th_th = 8pi p_t
# Radial NEC: rho + p_r = (G^r_r - G^t_t) / (8pi)
# Tangential NEC: rho + p_t = (G^th_th - G^t_t) / (8pi)
nec_radial_8pi = sp.simplify(G_mix[1] - G_mix[0])
nec_tang_8pi = sp.simplify(G_mix[2] - G_mix[0])

nec_radial_throat = sp.simplify(nec_radial_8pi.subs(r, 0))
nec_tang_throat = sp.simplify(nec_tang_8pi.subs(r, 0))

# Null geodesic effective potential V_eff(r) = f(r) / h(r)^2
V_eff = f / h**2
dV_eff = sp.simplify(sp.diff(V_eff, r))
d2V_eff_throat = sp.simplify(sp.diff(V_eff, r, 2).subs(r, 0))

# Check photon spheres: dV_eff = 0 => r * (sqrt(r^2+a^2) - 3M) = 0
# => r = 0 (always extremum) and r = +/- sqrt(9M^2 - a^2) when a < 3M
# Verify numerically across branches: a=0.5M (regular BH), a=2M (extremal), a=2.5M (wormhole w/ 3 rings), a=4M (wormhole w/ 1 stable ring)
sv_branches = []
for a_over_M in [0.5, 1.5, 2.0, 2.5, 3.0, 4.0]:
    necr_0 = float(nec_radial_throat.subs({M: 1.0, a: a_over_M}))
    nect_0 = float(nec_tang_throat.subs({M: 1.0, a: a_over_M}))
    d2v_0 = float(d2V_eff_throat.subs({M: 1.0, a: a_over_M}))
    if a_over_M < 2.0:
        branch = "Regular BH (2 horizons)"
    elif a_over_M == 2.0:
        branch = "Extremal one-way bounce (r=0 horizon)"
    elif a_over_M < 3.0:
        branch = "Horizonless wormhole (stable ring r=0 + 2 unstable rings)"
    else:
        branch = "Horizonless wormhole (1 stable ring at r=0)"
    sv_branches.append({
        "a_over_M": a_over_M,
        "branch": branch,
        "8pi_rho_plus_pr_at_r0": round(necr_0, 6),
        "8pi_rho_plus_pt_at_r0": round(nect_0, 6),
        "NEC_violated_at_throat": necr_0 < 0,
        "d2Veff_dr2_at_r0": round(d2v_0, 6),
        "stable_light_ring_at_r0": d2v_0 > 0,  # minimum of V_eff = stable circular null orbit!
        "unstable_outer_ring_r_over_M": round(math.sqrt(9.0 - a_over_M**2), 4) if a_over_M < 3.0 else None,
    })

# ==============================================================================
# PART C: Inner-Extremal (kappa_- = 0) Regular BH Toy Instability Verification
# f(r) = (r - r_+) * (r - r_-)^2 / (r^3 + c1*r^2 + c2*r + c3)
# Match Schwarzschild 1 - 2M/r at infinity: numerator ~ r^3 - (r_+ + 2r_-)r^2 + ...
# Let c1 = 2M - (r_+ + 2r_-), choose positive denom for r >= r_-
# ==============================================================================
r_sym = sp.Symbol('r', real=True, positive=True)
# Explicit numerical inner-extremal metric: M=1, r_+=1.6, r_-=0.5, c1=2-2.6=-0.6, c2=0.8, c3=0.1
rp, rm = 1.6, 0.5
M_ie = 1.0
c1_ie = 0.0  # Use denominator = (r + l)^3 with l chosen, or direct rational:
# Better exact asymptotically flat inner-extremal:
# f(r) = (r - r_+)*(r - r_-)^2 / (r^3 + (2M - r_+ - 2r_-)*r^2 + d*r + e)
# Ensure denominator > 0 for all r >= 0 and f(0) = 1 (de Sitter-like regular core!):
# f(0) = -r_+ * r_-^2 / e => choose e = -r_+ * r_-^2 < 0? No, for even p or f(0)=1:
# Use p=2 with negative inner factor? No, sign of f(r):
#   r > r_+: f > 0
#   r_- < r < r_+: f < 0
#   r < r_- (with (r-r_-)^2 double root): f < 0! Wait: to be regular BH with dS core f(0)=1,
#   a DEGENERATE inner horizon (kappa_- = 0) requires f(r) to cross from <0 (r>r_-) to >0 (r<r_-)
#   with f'(r_-)=0 => TRIPLE root (r - r_-)^3!
# Let's verify that fundamental fact!
# For dS core (f>0 for r<r_-), trapped region (f<0 for r_-<r<r_+), exterior (f>0 for r>r_+):
# f(r) = (r - r_+)*(r - r_-)^3 / (r^4 + c1*r^3 + c2*r^2 + c3*r + c4)
rp_ie, rm_ie = 1.6, 0.6
c4_ie = rp_ie * rm_ie**3  # ensures f(0) = (-rp)*(-rm)^3 / c4 = +1 (regular dS core!)
c1_ie = 2.0 * M_ie - (rp_ie + 3.0 * rm_ie)  # ensures f(r) = 1 - 2M/r + O(1/r^2)
c2_ie = 2.0
c3_ie = 1.0
f_ie = (r_sym - rp_ie) * (r_sym - rm_ie)**3 / (r_sym**4 + c1_ie*r_sym**3 + c2_ie*r_sym**2 + c3_ie*r_sym + c4_ie)
# Ensure denominator > 0 for all r >= 0
denom_ie_min = min(float((r_sym**4 + c1_ie*r_sym**3 + c2_ie*r_sym**2 + c3_ie*r_sym + c4_ie).subs(r_sym, x)) for x in np.linspace(0, 5, 500))
df_ie = sp.diff(f_ie, r_sym)
d2f_ie = sp.diff(f_ie, r_sym, 2)
d3f_ie = sp.diff(f_ie, r_sym, 3)

ie_summary = {
    "metric_type": "Asymptotically flat regular dS-core inner-extremal BH (triple root at r_-)",
    "M": M_ie, "r_plus": rp_ie, "r_minus": rm_ie,
    "denom_min_on_r_ge_0": round(denom_ie_min, 5),
    "f_at_0": round(float(f_ie.subs(r_sym, 0)), 6),
    "kappa_minus": round(0.5 * float(df_ie.subs(r_sym, rm_ie)), 10),
    "f_double_prime_at_rm": round(float(d2f_ie.subs(r_sym, rm_ie)), 10),
    "f_triple_prime_at_rm": round(float(d3f_ie.subs(r_sym, rm_ie)), 6),
    "kappa_plus": round(0.5 * float(df_ie.subs(r_sym, rp_ie)), 6),
    "non_generic_tuning_required": "Triple root requires 2 exact algebraic constraints (f(r_-)=0, f'(r_-)=0) -> measure-zero in (M, l) parameter space",
    "mass_inflation_exponential": False,
    "polynomial_aretakis_instability": "Carballo-Rubio et al. (2024) / Aretakis mechanism: degenerate horizon suppresses e^{kappa_- v} but leaves non-zero power-law growth v^k of transverse derivatives (psi_r ~ v^k) along H_-"
}

# ==============================================================================
# PART D: Linear Warm Little Inflaton (c=1) Quick Consistency Check
# Upsilon = C_T * T  (linear in T, Bastero-Gil et al. 2016)
# Q = Upsilon / (3 H),  T/H = (C_T / (3 Q))^(?) -- from energy balance:
#   3 H rho_r = Upsilon * dot_phi^2,  rho_r = (pi^2/30) g_* T^4
#   dot_phi^2 ~ V'2 / (9 H^2 (1+Q)^2) = (2/3) eps_V V / (1+Q)^2
# ==============================================================================
def wli_check(Q, g_star=106.75, eps_V=0.01, A_s=2.1e-9):
    # Warm power spectrum approximation for linear WLI (Bastero-Gil et al. 2016):
    # P_R = (H^2 / (8 pi^2 M_Pl^2 eps_V)) * (1+Q)^2 * (1 + 2 n_BE + 2*pi*Q*T/(sqrt(3)*H*(1+4*pi*Q/3)))
    # In strong/moderate dissipative regime (T > H, n_BE ~ T/H):
    # r_warm ~ r_cold / ((1+Q)^2 * (T/H) * F(Q))
    # Approximate T/H scaling for fixed C_T and Q:
    # From rho_r = (3/4) * (Q/(1+Q)^2) * (2/3) eps_V V = (1/2) (Q/(1+Q)^2) eps_V * 3 H^2 M_Pl^2
    # Wait: 4 H rho_r = Upsilon dot_phi^2 = 3 H Q dot_phi^2 => rho_r = (3/4) Q dot_phi^2
    # And dot_phi = -V'/(3H(1+Q)) => dot_phi^2 = 2 eps_V H^2 M_Pl^2 / (3 (1+Q)^2)
    # => rho_r = (1/2) (Q / (1+Q)^2) eps_V H^2 M_Pl^2
    # => T^4 / H^4 = (15 / pi^2 g_*) * (Q / (1+Q)^2) * eps_V * (M_Pl / H)^2
    # At typical warm inflation scale H ~ 1e12 - 1e13 GeV (M_Pl/H ~ 2e5 - 2e6):
    M_Pl_over_H = 1e6  # illustrative sub-Planckian scale (r << 10^-3)
    T_over_H = ((15.0 / (math.pi**2 * g_star)) * (Q / (1.0 + Q)**2) * eps_V * (M_Pl_over_H**2)) ** 0.25
    # Required C_T = Upsilon / T = 3 * Q * (H / T)
    C_T = 3.0 * Q / T_over_H
    return {
        "Q": Q,
        "M_Pl_over_H_assumed": M_Pl_over_H,
        "eps_V": eps_V,
        "T_over_H": round(T_over_H, 2),
        "C_T_required": round(C_T, 4),
        "warm_condition_T_gt_H": T_over_H > 1.0,
        "growing_mode_warning": "Linear WLI (c=1) avoids the strong T^3 growing mode (G(Q) ~ 1 + 0.0185 Q^2.315 + 0.335 Q^1.364 is mild), still requires Z_2-symmetric fermion pair to cancel thermal mass"
    }

wli_results = [wli_check(Q) for Q in [0.1, 1.0, 10.0, 50.0, 100.0]]

output = {
    "ipl_hilltop_baseline": ipl_baseline,
    "ipl_eta_problem_tuning": eta_tuning,
    "classic_hilltop_comparison": classic_ht,
    "simpson_visser_symbolic": {
        "8pi_rho_plus_pr": str(sp.factor(nec_radial_8pi)),
        "8pi_rho_plus_pt": str(sp.factor(nec_tang_8pi)),
        "8pi_rho_plus_pr_throat": str(sp.factor(nec_radial_throat)),
        "d2Veff_dr2_throat": str(sp.factor(d2V_eff_throat)),
    },
    "simpson_visser_branches": sv_branches,
    "inner_extremal_regular_bh": ie_summary,
    "warm_little_inflaton_c1": wli_results,
}

with open("pillar2_hilltop_and_bh.json", "w") as f:
    json.dump(output, f, indent=2)

# Print concise high-signal summary
print("=== PILLAR 2A: INVERSE-POWER-LAW HILLTOP (V = V0[1-(mu/phi)^q]) ===")
print(f"{'q':>1} | {'mu':>4} | {'N':>4} | {'phi*':>6} | {'n_s':>7} | {'r':>8} | {'V*^(1/4) GeV':>12}")
print("-" * 60)
for row in ipl_baseline:
    if row["N"] == 55.0:
        print(f"{row['q']:>1} | {row['mu_Mpl']:>4.1f} | {row['N']:>4.0f} | {row['phi_star_Mpl']:>6.2f} | {row['n_s']:>7.5f} | {row['r']:>8.6f} | {row['V_star_quarter_GeV']:>12.3e}")

print("\n=== PILLAR 2A-bis: ETA-PROBLEM FINE-TUNING (mu=0.5 M_Pl, N=55, P-ACT-LB 1-sigma [0.971, 0.977]) ===")
for k, v in eta_tuning.items():
    print(f"  {k}: base n_s={v['base_n_s']}, phi*={v['base_phi_star_Mpl']} M_Pl, r={v['base_r']}")
    print(f"    |c_H| crit (+): {v['c_H_pos_crit_1sigma']:.2e}, (-): {v['c_H_neg_crit_1sigma']:.2e}")
    print(f"    dlam crit (in V0*dlam*phi^4/4): {v['dlam_pos_crit_1sigma']:.2e} -> physical lambda_4 crit = {v['dlam_physical_quartic_coupling_crit']:.2e}")

print("\n=== PILLAR 2B: SIMPSON-VISSER BLACK-BOUNCE EXACT SYMPY RESULTS ===")
print("  8pi*(rho + p_r) =", sp.factor(nec_radial_8pi))
print("  8pi*(rho + p_r) at r=0 =", sp.factor(nec_radial_throat))
print("  d^2 V_eff / dr^2 at r=0 =", sp.factor(d2V_eff_throat))
for b in sv_branches:
    print(f"  a/M={b['a_over_M']}: NEC(r=0)={b['8pi_rho_plus_pr_at_r0']:+.4f} (violated={b['NEC_violated_at_throat']}), d2V_eff(0)={b['d2Veff_dr2_at_r0']:+.5f} (stable_ring={b['stable_light_ring_at_r0']}), outer_unstable_r/M={b['unstable_outer_ring_r_over_M']}")

print("\n=== PILLAR 2C: INNER-EXTREMAL (kappa_-=0) REGULAR BH ===")
print(f"  M={ie_summary['M']}, r_+={ie_summary['r_plus']}, r_-={ie_summary['r_minus']}, f(0)={ie_summary['f_at_0']}, denom_min={ie_summary['denom_min_on_r_ge_0']}")
print(f"  kappa_- = {ie_summary['kappa_minus']}, f''(r_-) = {ie_summary['f_double_prime_at_rm']}, f'''(r_-) = {ie_summary['f_triple_prime_at_rm']}, kappa_+ = {ie_summary['kappa_plus']}")

print("\n=== PILLAR 2D: LINEAR WARM LITTLE INFLATON (c=1) ===")
for w in wli_results:
    print(f"  Q={w['Q']:>5.1f}: T/H={w['T_over_H']:>6.2f}, C_T={w['C_T_required']:.4f}, T>H={w['warm_condition_T_gt_H']}")
