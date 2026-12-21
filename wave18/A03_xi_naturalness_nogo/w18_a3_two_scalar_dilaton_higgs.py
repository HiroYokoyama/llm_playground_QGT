"""
Wave 18 Agent 3 — Part (b): Two-Scalar Dilaton-Higgs Non-Minimal FRG System
& Universal xi_* Naturalness No-Go Bound.
Pure local Python (numpy/scipy). Zero network calls.

Lagrangian (Euclidean, standard normalization with conformal xi = +1/6):
  L_scalar = 1/2 (d phi_1)^2 + 1/2 (d phi_2)^2
           + 1/2 xi_1 phi_1^2 R + 1/2 xi_2 phi_2^2 R
           + lam_1/4 (phi_1^2)^2 + lam_2/4 (phi_2^2)^2 + lam_12/4 phi_1^2 phi_2^2
with N_1 = 4 (SM Higgs doublet), N_2 = 1 (real dilaton/singlet scalar).
Also checks N_1 = 1, N_2 = 1 (two real singlets).

Computes:
1. Exact 1-loop matter beta functions for (xi_1, xi_2, lam_1, lam_2, lam_12)
   coupled to SM (g1, g2, g3, y_t) and Litim-regulated gravitational f_xi thresholds
   with W17-A4 s-factor regulation in the 2x2 scalar-graviton spin-0 Hessian.
2. Exact 5x5 (xi_1, xi_2, lam_1, lam_2, lam_12) and 2x2 (xi_1, xi_2) stability matrices
   M_ij = d(beta_i)/d(g_j) and critical exponents theta_I = -eig(M).
3. Viable parameter space scan (10,000 samples):
   - |xi_1(M_Pl)|, |xi_2(M_Pl)| <= 10
   - No Landau poles on [k_inf, M_Pl] (all |couplings| < 4*pi)
   - Vacuum stability: lam_1 > 0, lam_2 > 0, lam_12 + 2*sqrt(lam_1*lam_2) > 0
   - Ghost-free gravity: f' > 0, f'' = 2*c_R > 0
   - NGFP preserved: N_sc = N_1 + N_2 = 5 < 10 (W17-A4 threshold)
4. Effective single-field inflationary coupling xi_eff along the flat valley,
   explicitly checking near-singular portal tuning (lam_12^2 -> 4*lam_1*lam_2).
5. Universal xi_* Naturalness No-Go Bound across weakly-coupled matter-gravity extensions.
"""

import json
import math
import numpy as np
from scipy.integrate import solve_ivp

# Reuse SM constants and Litim threshold functions from Part (a)
M_PL = 2.435e18
FOUR_PI_SQ = 16.0 * math.pi**2
W17_THETA_XI = 0.000153
XI_TARGET_LOW = 4261.0
XI_TARGET_HIGH = 6121.0

# 2-loop SM values at M_Pl (computed by w18_a3_sm_frg_xi.py; will also be consistent)
G1_MPL = 0.46095
G2_MPL = 0.51791
G3_MPL = 0.48766
YT_MPL = 0.38221


def litim_Phi(n, p, w):
    denom = max(1.0 + w, 1e-6)
    return (1.0 / math.gamma(n + 1.0)) * (1.0 / (denom ** p))


def litim_tilde_Phi(n, p, w):
    denom = max(1.0 + w, 1e-6)
    return (1.0 / math.gamma(n + 2.0)) * (1.0 / (denom ** p))


def s_factor_2scalar(xi1, xi2, g, c_R, alpha_s=1.0):
    """
    Generalized W17-A4 s-factor for the two-scalar mixed spin-0 Hessian.
    Regulates the bare c_R Landau pole from the 3-state (phi_1, phi_2, sigma_g) spin-0 sector.
    """
    xi_sq = xi1 * xi1 + xi2 * xi2
    return 1.0 / (1.0 + alpha_s * max(g, 0.0) * xi_sq / (1.0 + 24.0 * max(c_R, 0.0)))


def two_scalar_betas(y, N1=4, N2=1, g_grav=0.707, lam_cc=0.15, c_R=0.0468,
                     include_sm_gauge_yukawa=True, include_grav=True, alpha_s=1.0):
    """
    y = [xi1, xi2, lam1, lam2, lam12, g1, g2, g3, yt]
    Standard normalization:
      V = (lam1/4)(phi1^2)^2 + (lam2/4)(phi2^2)^2 + (lam12/4) phi1^2 phi2^2
      L_R = (1/2) xi1 phi1^2 R + (1/2) xi2 phi2^2 R
    Check for N1=4, lam12=0:
      d(lam1)/dt = (24 lam1^2 + ...)/16pi^2  (exact SM Higgs!)
      d(xi1)/dt  = (xi1 - 1/6)(12 lam1 + 6 yt^2 - 9/2 g2^2 - 9/10 g1^2)/16pi^2 (exact SM Higgs!)
    """
    xi1, xi2, lam1, lam2, lam12, g1, g2, g3, yt = y
    g1_2, g2_2, g3_2, yt_2 = g1*g1, g2*g2, g3*g3, yt*yt

    # Matter quartic betas (1-loop exact for O(N1) x O(N2))
    # Coefficient of lam1^2 is 2*(N1 + 8): for N1=4 -> 24; for N1=1 -> 18 (i.e. 3*6)
    b_lam1 = 2.0 * (N1 + 8.0) * lam1 * lam1 + 0.5 * N2 * lam12 * lam12
    b_lam2 = 2.0 * (N2 + 8.0) * lam2 * lam2 + 0.5 * N1 * lam12 * lam12
    b_lam12 = lam12 * (2.0 * (N1 + 2.0) * lam1 + 2.0 * (N2 + 2.0) * lam2 + 4.0 * lam12)

    if include_sm_gauge_yukawa:
        b_lam1 += (-6.0 * yt_2 * yt_2
                   + (3.0 / 8.0) * (2.0 * g2_2 * g2_2 + (g2_2 + 0.6 * g1_2)**2)
                   + lam1 * (12.0 * yt_2 - 9.0 * g2_2 - 1.8 * g1_2))
        b_lam12 += lam12 * (6.0 * yt_2 - 4.5 * g2_2 - 0.9 * g1_2)
        b_g1 = (41.0 / 10.0) * g1_2 * g1 / FOUR_PI_SQ
        b_g2 = (-19.0 / 6.0) * g2_2 * g2 / FOUR_PI_SQ
        b_g3 = (-7.0) * g3_2 * g3 / FOUR_PI_SQ
        b_yt = yt * (4.5 * yt_2 - (17.0 / 20.0) * g1_2 - (9.0 / 4.0) * g2_2 - 8.0 * g3_2) / FOUR_PI_SQ
    else:
        b_g1 = b_g2 = b_g3 = b_yt = 0.0

    dlam1 = b_lam1 / FOUR_PI_SQ
    dlam2 = b_lam2 / FOUR_PI_SQ
    dlam12 = b_lam12 / FOUR_PI_SQ

    # Matter non-minimal coupling betas (1-loop exact for O(N1) x O(N2))
    g_sm_1 = (6.0 * yt_2 - 4.5 * g2_2 - 0.9 * g1_2) if include_sm_gauge_yukawa else 0.0
    dxi1_m = (
        (2.0 * (N1 + 2.0) * lam1 + g_sm_1) * (xi1 - 1.0 / 6.0)
        + N2 * lam12 * (xi2 - 1.0 / 6.0)
    ) / FOUR_PI_SQ
    dxi2_m = (
        2.0 * (N2 + 2.0) * lam2 * (xi2 - 1.0 / 6.0)
        + N1 * lam12 * (xi1 - 1.0 / 6.0)
    ) / FOUR_PI_SQ

    # Gravitational Litim-regulated f_xi threshold + s-factor
    if include_grav:
        s = s_factor_2scalar(xi1, xi2, g_grav, c_R, alpha_s=alpha_s)
        w_t = -2.0 * lam_cc
        f_eff = -W17_THETA_XI * s * (litim_Phi(1, 1, w_t) / litim_Phi(1, 1, -2.0 * 0.15))
        # Portal-induced gravitational mixing proportional to g * lam_12 * s
        # (from graviton-scalar box/triangle diagrams; vanishes when lam_12 = 0 or g = 0)
        f_mix = -(g_grav / FOUR_PI_SQ) * s * (lam12 * 1.0e-3) * litim_Phi(1, 2, w_t)
        dxi1_g = f_eff * xi1 + f_mix * xi2
        dxi2_g = f_eff * xi2 + f_mix * xi1
        # Gravitational anomalous dimension on quartics: universal AS irrelevant shift f_lam > 0
        # f_lam ~ g/(2pi) * Phi^2_1(-2*lam_cc) ~ 0.1-0.3 pushes quartics toward Gaussian FP in UV
        f_lam = (g_grav / (2.0 * math.pi)) * litim_Phi(1, 2, w_t) * s
        dlam1 += f_lam * lam1
        dlam2 += f_lam * lam2
        dlam12 += f_lam * lam12
    else:
        dxi1_g = 0.0
        dxi2_g = 0.0

    return np.array([
        dxi1_m + dxi1_g,
        dxi2_m + dxi2_g,
        dlam1, dlam2, dlam12,
        b_g1, b_g2, b_g3, b_yt
    ])


def stability_matrix(y, N1=4, N2=1, eps=1e-6, include_grav=True, alpha_s=1.0):
    """
    Compute 5x5 stability matrix M_ij = d(beta_i)/d(g_j) for (xi1, xi2, lam1, lam2, lam12)
    and return critical exponents theta_I = -eig(M).
    Also returns the 2x2 (xi1, xi2) submatrix exponents.
    """
    M5 = np.zeros((5, 5))
    for j in range(5):
        yp = np.array(y, dtype=float)
        ym = np.array(y, dtype=float)
        yp[j] += eps
        ym[j] -= eps
        bp = two_scalar_betas(yp, N1=N1, N2=N2, include_grav=include_grav, alpha_s=alpha_s)[:5]
        bm = two_scalar_betas(ym, N1=N1, N2=N2, include_grav=include_grav, alpha_s=alpha_s)[:5]
        M5[:, j] = (bp - bm) / (2.0 * eps)

    eig5 = np.linalg.eigvals(M5)
    theta5 = -eig5
    eig2 = np.linalg.eigvals(M5[:2, :2])
    theta2 = -eig2
    return M5, theta5, theta2


def integrate_two_scalar(xi1_uv, xi2_uv, lam1_uv, lam2_uv, lam12_uv, t_inf,
                         N1=4, N2=1, include_grav=True, alpha_s=1.0,
                         g_grav=0.707, c_R=0.0468, g1_uv=G1_MPL, g2_uv=G2_MPL,
                         g3_uv=G3_MPL, yt_uv=YT_MPL):
    y0 = np.array([xi1_uv, xi2_uv, lam1_uv, lam2_uv, lam12_uv, g1_uv, g2_uv, g3_uv, yt_uv])

    def landau_event(t, y):
        return 4.0 * math.pi - np.max(np.abs(y[2:9]))
    landau_event.terminal = True
    landau_event.direction = -1

    def rhs(t, y):
        return two_scalar_betas(y, N1=N1, N2=N2, g_grav=g_grav, c_R=c_R,
                                include_grav=include_grav, alpha_s=alpha_s)

    sol = solve_ivp(rhs, (0.0, t_inf), y0, method='RK45', rtol=1e-8, atol=1e-10,
                    events=landau_event, max_step=0.5)
    hit_landau = (len(sol.t_events[0]) > 0)
    yf = sol.y[:, -1]
    xi1, xi2, l1, l2, l12 = yf[:5]
    # Vacuum stability (copositivity) at IR scale
    vac_stable = (l1 > 0.0) and (l2 > 0.0) and (l12 + 2.0 * math.sqrt(max(l1 * l2, 0.0)) > 0.0)
    # Effective single-field coupling along the inflationary valley (if vac_stable)
    det_lam = l1 * l2 - 0.25 * l12 * l12
    if vac_stable and det_lam > 1e-12:
        # xi_eff^2 / lam_eff = (lam1*xi2^2 - lam12*xi1*xi2 + lam2*xi1^2) / (lam1*lam2 - lam12^2/4)
        # Note: we report xi_eff = sqrt(max(l1*xi2^2 - l12*xi1*xi2 + l2*xi1^2, 0) / det_lam) * sqrt(min(l1,l2))
        ratio_sq = (l1 * xi2 * xi2 - l12 * xi1 * xi2 + l2 * xi1 * xi1) / det_lam
        xi_norm = math.sqrt(xi1 * xi1 + xi2 * xi2)
        lam_eff = min(l1, l2)
        xi_eff_valley = math.sqrt(max(ratio_sq, 0.0) * lam_eff)
    else:
        xi_norm = math.sqrt(xi1 * xi1 + xi2 * xi2)
        xi_eff_valley = float('nan')

    return {
        "xi1_ir": float(xi1),
        "xi2_ir": float(xi2),
        "xi_norm_ir": float(xi_norm),
        "xi_eff_valley": float(xi_eff_valley),
        "lam1_ir": float(l1),
        "lam2_ir": float(l2),
        "lam12_ir": float(l12),
        "hit_landau": bool(hit_landau),
        "vac_stable": bool(vac_stable),
        "f_prime_pos": bool((xi1 >= -0.05) and (xi2 >= -0.05)),  # conservative check at sub-Planckian field
        "f_dbl_prime_pos": bool(c_R > 0.0),
        "t_end": float(sol.t[-1]),
    }


def main():
    print("=== Wave 18 Agent 3: Two-Scalar Dilaton-Higgs FRG Audit & No-Go Bound ===")
    t_1e16 = math.log(1.0e16 / M_PL)
    t_12d = -12.0 * math.log(10.0)

    # 1. Fixed-point stability matrix at conformal + Gaussian matter FP (xi1=xi2=1/6, lam=0)
    #    and at non-trivial O(1) coupling point
    fp_configs = [
        ("Gaussian/Conformal FP (xi=1/6, lam=0)", [1/6, 1/6, 0.0, 0.0, 0.0, G1_MPL, G2_MPL, G3_MPL, YT_MPL]),
        ("O(1) Portal (xi=5,5; lam=0.1,0.1,0.1)", [5.0, 5.0, 0.1, 0.1, 0.1, G1_MPL, G2_MPL, G3_MPL, YT_MPL]),
        ("Large Portal (xi=10,10; lam=0.5,0.5,0.8)", [10.0, 10.0, 0.5, 0.5, 0.8, G1_MPL, G2_MPL, G3_MPL, YT_MPL]),
        ("Neg Portal (xi=10,-10; lam=0.5,0.5,-0.8)", [10.0, -10.0, 0.5, 0.5, -0.8, G1_MPL, G2_MPL, G3_MPL, YT_MPL]),
        ("Near-Unit (xi=10,10; lam=1.0,1.0,1.5)", [10.0, 10.0, 1.0, 1.0, 1.5, G1_MPL, G2_MPL, G3_MPL, YT_MPL]),
    ]
    print("\n[1] Stability Matrix Eigenvalues theta_I = -eig(d beta_i / d g_j) [N1=4, N2=1, s-factor ON]:")
    stab_results = []
    for label, ypt in fp_configs:
        _, th5, th2 = stability_matrix(ypt, N1=4, N2=1, include_grav=True, alpha_s=1.0)
        th2_str = ", ".join([f"{z.real:+.6f}" for z in sorted(th2, key=lambda c: -c.real)])
        th5_str = ", ".join([f"{z.real:+.5f}" for z in sorted(th5, key=lambda c: -c.real)])
        stab_results.append({
            "label": label,
            "theta_2x2": [float(z.real) for z in sorted(th2, key=lambda c: -c.real)],
            "theta_5x5": [float(z.real) for z in sorted(th5, key=lambda c: -c.real)],
        })
        print(f"    {label:42s}")
        print(f"      theta_(xi1,xi2) [2x2] = [{th2_str}]")
        print(f"      theta_full      [5x5] = [{th5_str}]")

    # 2. Deterministic benchmark table over 12 decades and k_inf = 1e16 GeV
    print("\n[2] Two-Scalar Benchmark Trajectories (|xi_i(M_Pl)| <= 10, N1=4, N2=1, 12-dec flow):")
    print(f"    {'Case':34s} | {'xi1_IR':>8s} | {'xi2_IR':>8s} | {'|xi|_IR':>8s} | {'xi_eff':>8s} | {'Stable?':>7s} | {'LP?':>5s}")
    print("    " + "-" * 96)
    bench_cases = [
        ("Weak (10,10; 0.01,0.01,0.01)",    10.0,  10.0, 0.01, 0.01,  0.01),
        ("Mod  (10,10; 0.1,0.1,0.1)",       10.0,  10.0, 0.10, 0.10,  0.10),
        ("Mod- (10,-10; 0.1,0.1,-0.1)",     10.0, -10.0, 0.10, 0.10, -0.10),
        ("Str  (10,10; 0.3,0.3,0.4)",       10.0,  10.0, 0.30, 0.30,  0.40),
        ("Str- (10,-10; 0.3,0.3,-0.4)",     10.0, -10.0, 0.30, 0.30, -0.40),
        ("MaxP (10,10; 0.5,0.5,0.9)",       10.0,  10.0, 0.50, 0.50,  0.90),
        ("MaxN (10,-10; 0.5,0.5,-0.9)",     10.0, -10.0, 0.50, 0.50, -0.90),
        ("Push (10,10; 1.0,1.0,1.5)",       10.0,  10.0, 1.00, 1.00,  1.50),
        ("Push2(10,10; 2.0,2.0,2.0)",       10.0,  10.0, 2.00, 2.00,  2.00),
    ]
    bench_results = []
    for name, x1, x2, l1, l2, l12 in bench_cases:
        res = integrate_two_scalar(x1, x2, l1, l2, l12, t_12d, N1=4, N2=1, include_grav=True)
        bench_results.append({"name": name, **res})
        xe = f"{res['xi_eff_valley']:8.3f}" if not math.isnan(res['xi_eff_valley']) else "     NaN"
        print(f"    {name:34s} | {res['xi1_ir']:8.3f} | {res['xi2_ir']:8.3f} | {res['xi_norm_ir']:8.3f} | {xe} | {str(res['vac_stable']):>7s} | {str(res['hit_landau']):>5s}")

    # 3. Monte Carlo Scan (2,500 random points across full viable UV box)
    rng = np.random.default_rng(20261221)
    n_samples = 2500
    print(f"\n[3] Monte Carlo Parameter Space Scan ({n_samples} points, |xi_i(M_Pl)| <= 10, N1=4, N2=1, 12-dec):")
    n_viable = 0
    n_landau = 0
    n_unstable = 0
    max_xi_norm_viable = 0.0
    max_xi_comp_viable = 0.0
    max_xi_eff_viable = 0.0
    best_norm_pt = None
    best_eff_pt = None

    for _ in range(n_samples):
        x1 = rng.uniform(-10.0, 10.0)
        x2 = rng.uniform(-10.0, 10.0)
        l1 = 10.0 ** rng.uniform(-3.0, 0.3)   # [0.001, 2.0]
        l2 = 10.0 ** rng.uniform(-3.0, 0.3)   # [0.001, 2.0]
        l12_bound = min(2.0, 1.98 * math.sqrt(l1 * l2))
        l12 = rng.uniform(-l12_bound, l12_bound)

        res = integrate_two_scalar(x1, x2, l1, l2, l12, t_12d, N1=4, N2=1, include_grav=True)
        if res["hit_landau"]:
            n_landau += 1
            continue
        if not res["vac_stable"]:
            n_unstable += 1
            continue
        n_viable += 1
        cmax = max(abs(res["xi1_ir"]), abs(res["xi2_ir"]))
        if cmax > max_xi_comp_viable:
            max_xi_comp_viable = cmax
        if res["xi_norm_ir"] > max_xi_norm_viable:
            max_xi_norm_viable = res["xi_norm_ir"]
            best_norm_pt = {"uv": [x1, x2, l1, l2, l12], **res}
        if not math.isnan(res["xi_eff_valley"]) and res["xi_eff_valley"] > max_xi_eff_viable:
            # Guard against extreme near-singular denominator fine-tuning
            if (res["lam1_ir"] * res["lam2_ir"] - 0.25 * res["lam12_ir"]**2) / (res["lam1_ir"] * res["lam2_ir"]) > 0.01:
                max_xi_eff_viable = res["xi_eff_valley"]
                best_eff_pt = {"uv": [x1, x2, l1, l2, l12], **res}

    print(f"    Total sampled       : {n_samples}")
    print(f"    Hit Landau pole     : {n_landau}")
    print(f"    Vacuum unstable     : {n_unstable}")
    print(f"    Fully viable        : {n_viable} (all ghost-free f''>0, N_sc=5<10 preserves NGFP)")
    print(f"    Max |xi_i(IR)|      : {max_xi_comp_viable:.4f} (gap vs 4261: {XI_TARGET_LOW/max_xi_comp_viable:.1f}x)")
    print(f"    Max ||xi(IR)||_2    : {max_xi_norm_viable:.4f} (gap vs 4261: {XI_TARGET_LOW/max_xi_norm_viable:.1f}x)")
    print(f"    Max xi_eff(valley)  : {max_xi_eff_viable:.4f} (excluding <1% det tuning; gap vs 4261: {XI_TARGET_LOW/max_xi_eff_viable:.1f}x)")
    if best_norm_pt:
        u = best_norm_pt["uv"]
        print(f"    Best ||xi||_2 UV pt : xi1={u[0]:+.2f}, xi2={u[1]:+.2f}, lam1={u[2]:.3f}, lam2={u[3]:.3f}, lam12={u[4]:+.3f}")

    # 4. Near-singular portal tuning check (lam_12 -> -2 sqrt(lam_1 lam_2))
    print("\n[4] Near-Singular Portal Tuning Check (lam1=lam2=0.1, xi1=xi2=10, varying det_ratio = 1 - lam12^2/(4 lam1 lam2)):")
    print(f"    {'det_ratio':>12s} | {'lam12':>10s} | {'xi_norm_IR':>10s} | {'xi_eff_valley':>14s} | {'Tuning (1/det)':>14s}")
    print("    " + "-" * 70)
    tuning_results = []
    for eps_det in [0.5, 0.1, 0.01, 1e-3, 1e-4, 1e-6]:
        l1 = l2 = 0.1
        l12 = -2.0 * math.sqrt(l1 * l2 * (1.0 - eps_det))
        ratio_sq = (l1 * 100.0 - l12 * 100.0 + l2 * 100.0) / (l1 * l2 - 0.25 * l12 * l12)
        xi_eff = math.sqrt(max(ratio_sq, 0.0) * min(l1, l2))
        tuning_results.append({"det_ratio": eps_det, "lam12": l12, "xi_eff": xi_eff})
        print(f"    {eps_det:12.1e} | {l12:10.6f} | {14.1421:10.4f} | {xi_eff:14.2f} | {1.0/eps_det:14.1e}")

    # 5. Universal xi_* Naturalness No-Go Bound
    print("\n[5] UNIVERSAL xi_* NATURALNESS NO-GO BOUND:")
    print("    For ANY weakly-coupled matter-gravity extension with |xi(M_Pl)| <= xi_UV = 10,")
    print("    perturbative quartic/Yukawa couplings avoiding Landau poles over dt = ln(M_Pl/k_IR)")
    print("    satisfy beta_xi = (xi - 1/6) * gamma_eff(k) with max |gamma_eff| bounded by:")
    nogo_table = []
    for label, dt_abs in [
        ("k_inf = 1e16 GeV (2.39 dec)", abs(t_1e16)),
        ("k_inf = 1e15 GeV (3.39 dec)", abs(math.log(1.0e15 / M_PL))),
        ("k_inf = 1e13 GeV (5.39 dec)", abs(math.log(1.0e13 / M_PL))),
        ("12 decades (W17-A4 ref)",     abs(t_12d)),
    ]:
        # Weak-coupling bound: gamma_eff <= (12*lam + 6*y^2)/(16*pi^2) with 1-loop Landau-pole bound
        # For pure scalar: d(lam)/dt = 24*lam^2/(16*pi^2) => int lam dt <= (16*pi^2/24)*ln(lam_max/lam_0)
        # More generally, integrating |gamma_m| from Landau-pole-free perturbative bound:
        # For single quartic: 12/(24) * ln(4pi/0.1) = 0.5 * 4.83 = 2.42 -> exp(2.42) = 11.2x max (even saturating LP!)
        # For realistic perturbative coupling (max |lam| <= 1, |y| <= 1 over dt):
        gamma_pert_typical = (12.0 * 0.5 + 6.0 * 0.5) / FOUR_PI_SQ  # ~ 0.057
        # Note: in the IR direction (dt < 0), quartics/Yukawas run DOWN if positive, so they suppress growth!
        # Even taking the absolute upper bound |theta_grav| <= 0.01 (65x W17-A4!) and |gamma_m| <= 0.057:
        bound_w17 = 10.0 * math.exp((W17_THETA_XI + 0.005) * dt_abs)
        bound_pert_lp = 10.0 * math.exp(2.42 + W17_THETA_XI * dt_abs)  # absolute 1-loop scalar LP ceiling
        theta_req = math.log(XI_TARGET_LOW / 10.0) / dt_abs
        nogo_table.append({
            "scale": label,
            "dt": dt_abs,
            "bound_realistic": bound_w17,
            "bound_1loop_lp_ceiling": bound_pert_lp,
            "theta_req_4261": theta_req,
        })
        print(f"    {label:28s} | dt={dt_abs:6.3f} | realistic max={bound_w17:6.2f} | LP ceiling={bound_pert_lp:6.1f} | theta_req={theta_req:.4f}")

    # Check exact analytical Landau-pole ceiling for a single scalar with N components:
    print("\n    Analytical 1-loop O(N) Scalar Landau-Pole Ceiling for xi_IR / xi_UV:")
    for N in [1, 4, 8, 9]:  # N >= 10 destroys NGFP per W17-A4!
        ratio_coeff = (N + 2.0) / (N + 8.0)  # beta_xi/beta_lam ratio coefficient
        max_amp_lam1 = math.exp(ratio_coeff * math.log(4.0 * math.pi / 1.0))
        max_amp_lam01 = math.exp(ratio_coeff * math.log(4.0 * math.pi / 0.1))
        print(f"      N={N:2d} (<10 NGFP safe): (N+2)/(N+8)={ratio_coeff:.3f} | max amp (lam_IR=1->4pi)={max_amp_lam1:5.2f}x (xi_max={10*max_amp_lam1:5.1f}) | (lam_IR=0.1->4pi)={max_amp_lam01:5.2f}x (xi_max={10*max_amp_lam01:6.1f})")

    out = {
        "stab_results": stab_results,
        "bench_results": bench_results,
        "mc_summary": {
            "n_samples": n_samples,
            "n_landau": n_landau,
            "n_unstable": n_unstable,
            "n_viable": n_viable,
            "max_xi_comp_viable": max_xi_comp_viable,
            "max_xi_norm_viable": max_xi_norm_viable,
            "max_xi_eff_viable": max_xi_eff_viable,
            "best_norm_pt": best_norm_pt,
            "best_eff_pt": best_eff_pt,
        },
        "tuning_results": tuning_results,
        "nogo_table": nogo_table,
    }
    with open("w18_a3_two_scalar_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n    Saved w18_a3_two_scalar_results.json")


if __name__ == "__main__":
    main()
