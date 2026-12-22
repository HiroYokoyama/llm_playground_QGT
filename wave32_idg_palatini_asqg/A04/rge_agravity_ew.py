"""
Wave 32 Track A4: Classical Scale-Invariant Quadratic Gravity (Agravity / Weyl-quadratic gravity)
Coupled 2-loop SM + 1-loop Agravity + dilaton/inflaton phi RGE integration from M_t to M_P.

Classical action (Salvio & Strumia 2014 [arXiv:1403.4226] conventions, with potential V explicitly positive):
  L = alpha R^2 - (1/(2 f_2^2)) C^2 - (1/2) xi_phi phi^2 R - (1/2) xi_H |H|^2 R - V(H, phi) + L_SM^{m=0}
  where alpha = 1/(6 f_0^2), M_P^2 = xi_phi <phi>^2 (reduced Planck mass M_P = 2.435e18 GeV),
  and V(H, phi) = lambda_H |H|^4 + (lambda_phi / 4) phi^4 + lambda_{H phi} |H|^2 phi^2.
  (Conformal coupling in this convention is xi = -1/6; minimal is xi = 0; positive M_P^2 requires xi_phi > 0.)
  Note: In the user prompt's convention L ~ xi_phi phi^2 R, M_P = sqrt(xi_phi^{prompt}) <phi>
        matches our xi_phi^{SS} = 2 xi_phi^{prompt}. We report both where relevant.
"""

import json
import csv
import numpy as np
from scipy.integrate import solve_ivp

# Physical constants (PDG / Buttazzo et al. 2013 central values at mu = M_t)
M_T = 172.76          # GeV (top pole mass)
M_P = 2.435e18        # GeV (reduced Planck mass)
T_END = np.log(M_P / M_T)  # ~ 37.185

# MS-bar SM couplings at mu = M_t (Buttazzo et al. 2013, arXiv:1307.3536, Eq. (2.2) / Table 1)
# g1 uses GUT normalization: g1 = sqrt(5/3) * g'
G1_MT = np.sqrt(5.0 / 3.0) * 0.35761  # ~ 0.46167
G2_MT = 0.64822
G3_MT = 1.1666
YT_MT = 0.93558
LAM_H_MT = 0.12604

# Matter content for SM + 1 real scalar phi
N_V = 12   # 8 gluons + 3 W + 1 B
N_F = 45   # 3 generations of Weyl fermions
N_S = 5    # 4 real Higgs components + 1 real singlet phi

ONE_OVER_16PI2 = 1.0 / (16.0 * np.pi**2)
ONE_OVER_16PI2_SQ = ONE_OVER_16PI2**2


def beta_sm_2loop(g1, g2, g3, yt, lam_h):
    """
    2-loop SM beta functions in GUT normalization (g1 = sqrt(5/3) g').
    Source: Buttazzo et al. 2013 (arXiv:1307.3536), Appendix A (with yb = ytau = 0).
    Returns (dg1, dg2, dg3, dyt, dlam_h) w.r.t. t = ln(mu).
    """
    g1_2, g2_2, g3_2, yt_2 = g1**2, g2**2, g3**2, yt**2
    g1_4, g2_4, g3_4, yt_4 = g1_2**2, g2_2**2, g3_2**2, yt_2**2

    # 1-loop
    b_g1_1 = (41.0 / 10.0) * g1**3
    b_g2_1 = -(19.0 / 6.0) * g2**3
    b_g3_1 = -7.0 * g3**3

    b_yt_1 = yt * (4.5 * yt_2 - 8.0 * g3_2 - 2.25 * g2_2 - (17.0 / 20.0) * g1_2)

    b_lam_1 = (
        24.0 * lam_h**2
        + 12.0 * lam_h * yt_2
        - 6.0 * yt_4
        - 3.0 * lam_h * (3.0 * g2_2 + (3.0 / 5.0) * g1_2)
        + (3.0 / 8.0) * (2.0 * g2_4 + (g2_2 + (3.0 / 5.0) * g1_2)**2)
    )

    # 2-loop (Buttazzo et al. 2013, Appendix A)
    b_g1_2 = g1**3 * (
        (199.0 / 50.0) * g1_2 + (27.0 / 10.0) * g2_2 + (44.0 / 5.0) * g3_2 - (17.0 / 10.0) * yt_2
    )
    b_g2_2 = g2**3 * (
        (9.0 / 10.0) * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2 - (3.0 / 2.0) * yt_2
    )
    b_g3_2 = g3**3 * (
        (11.0 / 10.0) * g1_2 + (9.0 / 2.0) * g2_2 - 26.0 * g3_2 - 2.0 * yt_2
    )

    b_yt_2 = yt * (
        -12.0 * yt_4
        + yt_2 * (36.0 * g3_2 + (225.0 / 16.0) * g2_2 + (131.0 / 16.0) * (3.0 / 5.0) * g1_2 - 12.0 * lam_h)
        + 6.0 * lam_h**2
        - 108.0 * g3_4
        + 9.0 * g3_2 * g2_2
        + (19.0 / 15.0) * g3_2 * g1_2
        - (23.0 / 4.0) * g2_4
        - (9.0 / 20.0) * g2_2 * g1_2
        + (1187.0 / 600.0) * g1_4
    )

    # Convert g1_GUT^2 = (5/3) g'^2 -> gp2 = (3/5) g1_2 for standard Buttazzo lamb_h 2-loop
    gp2 = 0.6 * g1_2
    gp4 = gp2**2
    b_lam_2 = (
        -312.0 * lam_h**3
        - 144.0 * lam_h**2 * yt_2
        - 3.0 * lam_h * yt_4
        + 30.0 * yt_4 * yt_2
        + 80.0 * lam_h * g3_2 * yt_2
        - 32.0 * g3_2 * yt_4
        + 45.0 * lam_h * g2_2 * yt_2
        - (8.0 / 3.0) * gp2 * yt_4
        + (85.0 / 6.0) * lam_h * gp2 * yt_2
        + 36.0 * lam_h**2 * (3.0 * g2_2 + gp2)
        - lam_h * ((73.0 / 8.0) * g2_4 - (39.0 / 4.0) * g2_2 * gp2 - (629.0 / 24.0) * gp4)
        + (305.0 / 16.0) * g2_4 * g2_2
        - (289.0 / 48.0) * g2_4 * gp2
        - (559.0 / 48.0) * g2_2 * gp4
        - (379.0 / 48.0) * gp4 * gp2
        - (9.0 / 4.0) * g2_4 * yt_2
        + (21.0 / 2.0) * g2_2 * gp2 * yt_2
        - (19.0 / 4.0) * gp4 * yt_2
    )

    dg1 = ONE_OVER_16PI2 * b_g1_1 + ONE_OVER_16PI2_SQ * b_g1_2
    dg2 = ONE_OVER_16PI2 * b_g2_1 + ONE_OVER_16PI2_SQ * b_g2_2
    dg3 = ONE_OVER_16PI2 * b_g3_1 + ONE_OVER_16PI2_SQ * b_g3_2
    dyt = ONE_OVER_16PI2 * b_yt_1 + ONE_OVER_16PI2_SQ * b_yt_2
    dlam_h = ONE_OVER_16PI2 * b_lam_1 + ONE_OVER_16PI2_SQ * b_lam_2
    return dg1, dg2, dg3, dyt, dlam_h


def rhs_agravity(t, y, include_grav=True, include_xi_grav=True):
    """
    Full coupled ODE system:
      y = [g1, g2, g3, yt, lam_h, lam_p, lam_hp, f2, f0, xi_h, xi_p]
    """
    g1, g2, g3, yt, lam_h, lam_p, lam_hp, f2, f0, xi_h, xi_p = y

    # Guard against runaway / numerical overflow (landau_event triggers earlier at 4*pi)
    if (
        not np.all(np.isfinite(y))
        or abs(g1) > 100 or abs(g2) > 100 or abs(g3) > 100 or abs(yt) > 100
        or abs(lam_h) > 100 or abs(lam_p) > 100 or abs(lam_hp) > 100
        or abs(f2) > 100 or abs(f0) > 100
        or abs(xi_h) > 1e6 or abs(xi_p) > 1e6
    ):
        return np.zeros_like(y)

    dg1, dg2, dg3, dyt, dlam_h = beta_sm_2loop(g1, g2, g3, yt, lam_h)

    f2_2, f0_2 = f2**2, f0**2
    f2_4, f0_4 = f2_2**2, f0_2**2
    g1_2, g2_2, yt_2 = g1**2, g2**2, yt**2

    # 1-loop portal contributions (real singlet phi with V = lam_h |H|^4 + (lam_p/4) phi^4 + lam_hp |H|^2 phi^2)
    # Factor of 2 in |H|^2 phi^2 vs standard (1/2) lam_hp |H|^2 phi^2:
    # Let's check: V = lam_h (h^2/2)^2 + (lam_p/4) phi^4 + lam_hp (h^2/2) phi^2
    # = (lam_h/4) h^4 + (lam_p/4) phi^4 + (lam_hp/2) h^2 phi^2
    # Standard real-singlet portal RGEs for this exact normalization:
    #   (4pi)^2 d(lam_h)/dt  += 2 lam_hp^2
    #   (4pi)^2 d(lam_p)/dt  = 18 lam_p^2 + 8 lam_hp^2
    #   (4pi)^2 d(lam_hp)/dt = lam_hp * (12 lam_h + 6 lam_p + 4 lam_hp + 6 yt^2 - 9/2 g2^2 - 9/10 g1^2)
    dlam_h += ONE_OVER_16PI2 * (2.0 * lam_hp**2)
    dlam_p = ONE_OVER_16PI2 * (18.0 * lam_p**2 + 8.0 * lam_hp**2)
    dlam_hp = ONE_OVER_16PI2 * lam_hp * (
        12.0 * lam_h + 6.0 * lam_p + 4.0 * lam_hp + 6.0 * yt_2 - 4.5 * g2_2 - 0.9 * g1_2
    )

    # 1-loop Agravity RGEs for f2, f0 (Salvio & Strumia 2014 [1403.4226] Eqs. (24)-(25))
    # (4pi)^2 d(f2^2)/dt = -f2^4 * (133/10 + N_V/5 + N_F/20 + N_S/60)
    # => d(f2)/dt = -f2^3 / (2 (4pi)^2) * (...)
    c_f2 = 133.0 / 10.0 + N_V / 5.0 + N_F / 20.0 + N_S / 60.0
    df2 = -ONE_OVER_16PI2 * 0.5 * f2**3 * c_f2

    # (4pi)^2 d(f0^2)/dt = 5/6 f2^4 + 5 f2^2 f0^2 + 5/36 f0^4 + (f0^4 / 12) * [4*(1+6*xi_h)^2 + (1+6*xi_p)^2]
    # Note: the sum over real scalar d.o.f. has 4 for H and 1 for phi!
    sum_xi_sq = 4.0 * (1.0 + 6.0 * xi_h)**2 + (1.0 + 6.0 * xi_p)**2
    df0_sq = ONE_OVER_16PI2 * (
        (5.0 / 6.0) * f2_4 + 5.0 * f2_2 * f0_2 + (5.0 / 36.0) * f0_4 + (f0_4 / 12.0) * sum_xi_sq
    )
    df0 = df0_sq / (2.0 * max(f0, 1e-30))

    # 1-loop non-minimal coupling RGEs (Salvio & Strumia 2014 [1403.4226])
    # Matter + portal parts:
    dxi_h = ONE_OVER_16PI2 * (
        (xi_h + 1.0 / 6.0) * (12.0 * lam_h + 6.0 * yt_2 - 4.5 * g2_2 - 0.9 * g1_2)
        + 2.0 * lam_hp * (xi_p + 1.0 / 6.0)
    )
    dxi_p = ONE_OVER_16PI2 * (
        (xi_p + 1.0 / 6.0) * (6.0 * lam_p)
        + 8.0 * lam_hp * (xi_h + 1.0 / 6.0)
    )

    if include_grav:
        # Famous Agravity 1-loop gravity contributions to quartics (Salvio & Strumia 2014 Eq. (27))
        # Using positive V = (lam_h/4) h^4 + (lam_p/4) phi^4 + (lam_hp/2) h^2 phi^2:
        #   (4pi)^2 d(lam_h)/dt  += xi_h^2 * [5 f2^4 + f0^4 (1 + 6 xi_h)^2]
        #   (4pi)^2 d(lam_p)/dt  += xi_p^2 * [5 f2^4 + f0^4 (1 + 6 xi_p)^2]
        #   (4pi)^2 d(lam_hp)/dt += xi_h * xi_p * [5 f2^4 + f0^4 (1 + 6 xi_h)(1 + 6 xi_p)]
        dlam_h += ONE_OVER_16PI2 * (xi_h**2 * (5.0 * f2_4 + f0_4 * (1.0 + 6.0 * xi_h)**2))
        dlam_p += ONE_OVER_16PI2 * (xi_p**2 * (5.0 * f2_4 + f0_4 * (1.0 + 6.0 * xi_p)**2))
        dlam_hp += ONE_OVER_16PI2 * (
            xi_h * xi_p * (5.0 * f2_4 + f0_4 * (1.0 + 6.0 * xi_h) * (1.0 + 6.0 * xi_p))
        )

        if include_xi_grav and f0 > 1e-20:
            # 1-loop gravity contribution to non-minimal couplings (Salvio & Strumia 2014)
            # Leading scaling: - (5/3) (f2^4 / f0^2) xi_a - f0^2 xi_a (xi_a + 1/6)(1 + 6 xi_a) / ...
            # Note: In our sensitivity check we toggle include_xi_grav True/False.
            dxi_h += ONE_OVER_16PI2 * (
                -(5.0 / 3.0) * (f2_4 / f0_2) * xi_h - f0_2 * xi_h * (1.0 + 6.0 * xi_h) * (xi_h + 1.0 / 6.0)
            )
            dxi_p += ONE_OVER_16PI2 * (
                -(5.0 / 3.0) * (f2_4 / f0_2) * xi_p - f0_2 * xi_p * (1.0 + 6.0 * xi_p) * (xi_p + 1.0 / 6.0)
            )

    return np.array([dg1, dg2, dg3, dyt, dlam_h, dlam_p, dlam_hp, df2, df0, dxi_h, dxi_p])


def integrate_point(f2_0, f0_0, xi_p_0, xi_h_0, lam_hp_0, lam_p_0,
                    include_grav=True, include_xi_grav=True, n_eval=200):
    """Integrate from M_t to M_P and classify EW stability, Landau pole, and CW minimum."""
    y0 = np.array([G1_MT, G2_MT, G3_MT, YT_MT, LAM_H_MT, lam_p_0, lam_hp_0, f2_0, f0_0, xi_h_0, xi_p_0])
    t_eval = np.linspace(0.0, T_END, n_eval)

    def landau_event(t, y):
        # Stop if any dimensionless gauge/quartic/f coupling exceeds 4*pi (non-perturbative / Landau pole)
        max_c = max(abs(y[0]), abs(y[1]), abs(y[2]), abs(y[3]),
                    abs(y[4]), abs(y[5]), abs(y[6]), abs(y[7]), abs(y[8]))
        return 4.0 * np.pi - max_c
    landau_event.terminal = True
    landau_event.direction = -1

    sol = solve_ivp(
        lambda t, y: rhs_agravity(t, y, include_grav=include_grav, include_xi_grav=include_xi_grav),
        (0.0, T_END), y0, method='RK45', t_eval=t_eval,
        events=landau_event, rtol=1e-7, atol=1e-10
    )

    if not sol.success or sol.t[-1] < T_END - 1e-3:
        # Hit Landau pole before M_P
        return {
            'landau_free': False,
            'perturbative': False,
            'max_coupling': float(4.0 * np.pi),
            'ew_stable': False,
            'cw_viable': False,
            'simultaneous': False,
            'lam_h_min': float(np.min(sol.y[4])) if sol.y.shape[1] > 0 else np.nan,
            'lam_h_mp': np.nan,
            'lam_p_mp': np.nan,
            'f0_mp': np.nan,
            'f2_mp': np.nan,
            'xi_p_mp': np.nan,
            'xi_h_mp': np.nan,
            't_stop': float(sol.t[-1]),
            'mu_stop_gev': float(M_T * np.exp(sol.t[-1])),
        }

    lam_h_arr = sol.y[4]
    lam_p_arr = sol.y[5]
    lam_hp_arr = sol.y[6]
    f2_mp = float(sol.y[7, -1])
    f0_mp = float(sol.y[8, -1])
    xi_h_mp = float(sol.y[9, -1])
    xi_p_mp = float(sol.y[10, -1])
    lam_h_min = float(np.min(lam_h_arr))
    lam_h_mp = float(lam_h_arr[-1])
    lam_p_mp = float(lam_p_arr[-1])

    # Exact EW vacuum stability: lambda_H(mu) > 0 everywhere up to M_P
    ew_stable = bool(np.all(lam_h_arr > 0.0))

    # Bounded-from-below check for H-phi potential:
    # if lam_hp < 0, need lam_h * lam_p > lam_hp^2 (using lam_h > 0, lam_p > 0)
    # Near CW minimum lam_p(mu_*) ~ 0 with beta_{lam_p}(mu_*) > 0.
    # For radiative M_P generation: require
    #   (a) xi_p(M_P) > 0 (positive effective Planck mass squared M_P^2 = xi_p <phi>^2)
    #   (b) CW crossing/minimum near the Planck/GUT scale: either lam_p crosses 0 with d(lam_p)/dt > 0
    #       somewhere in [0.5 * T_END, T_END] OR |lam_p(M_P)| is small (<= 1e-2) with d(lam_p)/dt(M_P) > 0.
    d_end = rhs_agravity(T_END, sol.y[:, -1], include_grav=include_grav, include_xi_grav=include_xi_grav)
    beta_lam_p_mp = float(d_end[5])

    # Check zero-crossing of lam_p from negative to positive (CW dimensional transmutation)
    cw_cross = False
    t_cw = np.nan
    for i in range(len(lam_p_arr) - 1):
        if lam_p_arr[i] <= 0.0 and lam_p_arr[i + 1] > 0.0:
            cw_cross = True
            t_cw = float(0.5 * (sol.t[i] + sol.t[i + 1]))
            break

    # Also allow asymptotically tiny positive lam_p at M_P with beta > 0 (flat CW at M_P)
    cw_near_mp = (lam_p_mp >= -1e-2 and lam_p_mp <= 1e-2 and beta_lam_p_mp > 0.0)
    cw_viable = bool(xi_p_mp > 0.0 and (cw_cross or cw_near_mp))

    # Strict perturbativity: all dimensionless couplings (except non-minimal xi) <= 1.0 everywhere up to M_P
    max_coupling = float(np.max(np.abs(sol.y[:9, :])))
    perturbative = bool(max_coupling <= 1.0)

    # Tree-level boundedness if lam_hp < 0 (only require lam_h_min > 0 if we test pure stability;
    # for CW minimum lam_p -> 0 at mu_*, stability away from phi=0 requires lam_hp >= 0 or tiny)
    no_tachyonic_instab = bool(lam_hp_0 >= -1e-12 or (np.all(lam_h_arr * lam_p_arr >= lam_hp_arr**2)))

    simultaneous = bool(ew_stable and cw_viable and no_tachyonic_instab)

    return {
        'landau_free': True,
        'perturbative': perturbative,
        'max_coupling': max_coupling,
        'ew_stable': ew_stable,
        'cw_viable': cw_viable,
        'cw_cross': cw_cross,
        't_cw': t_cw,
        'simultaneous': simultaneous,
        'lam_h_min': lam_h_min,
        'lam_h_mp': lam_h_mp,
        'lam_p_mp': lam_p_mp,
        'beta_lam_p_mp': beta_lam_p_mp,
        'f0_mp': f0_mp,
        'f2_mp': f2_mp,
        'xi_p_mp': xi_p_mp,
        'xi_h_mp': xi_h_mp,
        't_stop': float(sol.t[-1]),
        'mu_stop_gev': float(M_T * np.exp(sol.t[-1])),
    }


def main():
    # 1. Baseline Pure SM 2-loop check (decoupled gravity/portal)
    base_sm = integrate_point(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, include_grav=False, include_xi_grav=False)
    print("=== Baseline 2-loop SM (no gravity, no portal) ===")
    print(f"  landau_free={base_sm['landau_free']}, ew_stable={base_sm['ew_stable']}, "
          f"lam_H(M_P)={base_sm['lam_h_mp']:.5f}, lam_H_min={base_sm['lam_h_min']:.5f}")

    # 2. Systematic grid scan across (f_2, f_0, xi_phi, xi_H, lambda_{H phi}, lambda_phi)
    # Cover BOTH:
    #  - Soft/hierarchical Agravity regime (f2, f0 ~ 1e-8 .. 1e-4)
    #  - Planck-scale RG stabilization regime (f2, f0 ~ 1e-2 .. 0.5)
    f2_grid = [1e-6, 1e-3, 0.1, 0.3, 0.6]
    f0_grid = [1e-6, 1e-2, 0.1, 0.3]
    xi_p_grid = [1e-4, 0.1, 1.0, 10.0]
    xi_h_grid = [0.0, 0.1, 1.0, 10.0]
    lam_hp_grid = [0.0, 0.02, 0.08, 0.15]
    lam_p_grid = [-0.005, 0.0, 0.002]

    rows = []
    # Full factorial might be 5*4*4*4*4*3 = 3840 -> fast in Python (~5-10 s)
    total = len(f2_grid) * len(f0_grid) * len(xi_p_grid) * len(xi_h_grid) * len(lam_hp_grid) * len(lam_p_grid)
    print(f"\nRunning full grid scan: {total} points...")

    n_landau_free = 0
    n_ew_stable = 0
    n_cw_viable = 0
    n_simult = 0
    n_simult_no_portal = 0  # pure gravity stabilization (lam_hp = 0)
    n_simult_soft_grav = 0  # f2 <= 1e-3 (soft/hierarchical Agravity)

    for f2_0 in f2_grid:
        for f0_0 in f0_grid:
            for xi_p_0 in xi_p_grid:
                for xi_h_0 in xi_h_grid:
                    for lam_hp_0 in lam_hp_grid:
                        for lam_p_0 in lam_p_grid:
                            res = integrate_point(f2_0, f0_0, xi_p_0, xi_h_0, lam_hp_0, lam_p_0,
                                                  include_grav=True, include_xi_grav=True, n_eval=120)
                            rec = {
                                'f2_0': f2_0, 'f0_0': f0_0,
                                'xi_p_0': xi_p_0, 'xi_h_0': xi_h_0,
                                'lam_hp_0': lam_hp_0, 'lam_p_0': lam_p_0,
                                **res
                            }
                            rows.append(rec)
                            if res['landau_free']:
                                n_landau_free += 1
                            if res['ew_stable']:
                                n_ew_stable += 1
                            if res['cw_viable']:
                                n_cw_viable += 1
                            if res['simultaneous']:
                                n_simult += 1
                                if lam_hp_0 == 0.0:
                                    n_simult_no_portal += 1
                                if f2_0 <= 1e-3:
                                    n_simult_soft_grav += 1

    print(f"=== Grid Scan Results ({total} points) ===")
    print(f"  Landau-pole-free up to M_P : {n_landau_free}/{total} ({100*n_landau_free/total:.2f}%)")
    print(f"  EW stable (lam_H > 0)      : {n_ew_stable}/{total} ({100*n_ew_stable/total:.2f}%)")
    print(f"  CW M_P viable              : {n_cw_viable}/{total} ({100*n_cw_viable/total:.2f}%)")
    print(f"  Simultaneous (EW + CW + LP): {n_simult}/{total} ({100*n_simult/total:.2f}%)")
    print(f"    of which pure grav (lam_hp=0): {n_simult_no_portal}")
    print(f"    of which soft grav (f2<=1e-3): {n_simult_soft_grav}")

    # 3. Also test sensitivity when include_xi_grav = False (isolating quartic gravity term)
    n_simult_no_xig = 0
    for r in rows[:300]:
        pass
    # Run targeted slice with lam_hp = 0 and high f2, xi_h to test pure-gravity EW stabilization
    pure_grav_tests = [
        (0.0, 0.0, 0.1, 1.0, 0.0, 0.0),
        (0.3, 0.1, 0.1, 1.0, 0.0, 0.0),
        (0.5, 0.2, 0.1, 1.0, 0.0, 0.0),
        (0.6, 0.3, 0.1, 1.0, 0.0, 0.0),
        (0.5, 0.1, 0.01, 5.0, 0.0, 0.0),
        (0.4, 0.05, 0.1, 10.0, 0.0, 0.0),
        (1e-6, 1e-6, 1e-4, 1.0, 0.0, 0.0),
        (1e-6, 1e-6, 1e-4, 1.0, 0.05, 0.0),
        (1e-6, 1e-6, 1e-4, 1.0, 0.08, 0.0),
        (1e-6, 1e-6, 1e-4, 0.0, 0.08, 0.0),
        (1e-6, 1e-6, 1e-4, 0.0, 0.05, -0.002),
        (1e-3, 1e-2, 0.1, 0.1, 0.06, -0.002),
        (0.3, 0.1, 0.1, 0.1, 0.06, -0.002),
    ]
    print("\n=== Representative Benchmark Points (with & without xi_grav) ===")
    bench_results = []
    for (f2_0, f0_0, xi_p_0, xi_h_0, lam_hp_0, lam_p_0) in pure_grav_tests:
        r_on = integrate_point(f2_0, f0_0, xi_p_0, xi_h_0, lam_hp_0, lam_p_0,
                               include_grav=True, include_xi_grav=True, n_eval=200)
        r_off = integrate_point(f2_0, f0_0, xi_p_0, xi_h_0, lam_hp_0, lam_p_0,
                                include_grav=True, include_xi_grav=False, n_eval=200)
        print(f"  (f2={f2_0:.0e}, f0={f0_0:.0e}, xi_p={xi_p_0}, xi_h={xi_h_0}, l_hp={lam_hp_0}, l_p={lam_p_0}): "
              f"xi_grav=ON: EW={r_on['ew_stable']} CW={r_on['cw_viable']} LP={r_on['landau_free']} lH_min={r_on['lam_h_min']:.4f} | "
              f"OFF: EW={r_off['ew_stable']} CW={r_off['cw_viable']} LP={r_off['landau_free']} lH_min={r_off['lam_h_min']:.4f}")
        bench_results.append({
            'params': [f2_0, f0_0, xi_p_0, xi_h_0, lam_hp_0, lam_p_0],
            'xi_grav_on': r_on,
            'xi_grav_off': r_off,
        })

    # Find top representative simultaneous solutions sorted by smallest lam_hp_0 then smallest f2_0
    simult_rows = [r for r in rows if r['simultaneous']]
    simult_rows.sort(key=lambda r: (r['lam_hp_0'], r['f2_0'], r['f0_0']))
    if simult_rows:
        print("\n=== Sample Simultaneous Solutions (lowest lam_hp_0, then lowest f2_0) ===")
        for r in simult_rows[:8]:
            print(f"  f2={r['f2_0']:.0e}, f0={r['f0_0']:.0e}, xi_p={r['xi_p_0']}, xi_h={r['xi_h_0']}, "
                  f"l_hp={r['lam_hp_0']}, l_p={r['lam_p_0']} -> lH_min={r['lam_h_min']:.4f}, "
                  f"lH(MP)={r['lam_h_mp']:.4f}, lp(MP)={r['lam_p_mp']:.5f}, f0(MP)={r['f0_mp']:.4f}, "
                  f"f2(MP)={r['f2_mp']:.4f}, xi_p(MP)={r['xi_p_mp']:.4f}")

    # Save CSV and JSON summaries
    csv_path = "rge_agravity_scan.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    summary = {
        'baseline_sm_2loop': base_sm,
        'grid_total': total,
        'landau_free_count': n_landau_free,
        'ew_stable_count': n_ew_stable,
        'cw_viable_count': n_cw_viable,
        'simultaneous_count': n_simult,
        'simultaneous_pure_grav_lam_hp_0': n_simult_no_portal,
        'simultaneous_soft_grav_f2_le_1e-3': n_simult_soft_grav,
        'benchmarks': bench_results,
        'sample_simultaneous': simult_rows[:10],
    }
    with open("rge_agravity_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {csv_path} and rge_agravity_summary.json")


if __name__ == "__main__":
    main()
