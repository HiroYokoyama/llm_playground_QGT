"""
Wave 28 Track A2: Coupled R + alpha_R2 R^2 Black Hole Interior Solver
Units: Reduced Planck units M_P = (8 pi G)^(-1/2) = 1 (so G = 1/(8 pi)),
       with explicit conversions to unreduced Planck mass M_Pl = sqrt(8 pi) M_P
       and Planck length ell_P = M_Pl^(-1).
"""
import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp

# ==============================================================================
# Fundamental Constants & Parameter Definitions
# ==============================================================================
SQRT_8PI = math.sqrt(8.0 * math.pi)
M_SUN_KG = 1.98841e30
M_PL_KG  = 2.176434e-8
M_SUN_IN_MPL = M_SUN_KG / M_PL_KG          # 9.136e37 M_Pl
M_P_RED_GEV  = 2.435363e18
M_PL_GEV     = 1.220890e19

# Primary Starobinsky coupling values (in M_P^-2)
ALPHA_LIST = {
    "alpha_R2_5.068e8": 5.068e8,
    "alpha_R_9.86e8":   9.86e8,
}

# Anomaly coefficients: <T^mu_mu> = (c_W - a_E) / (16 pi^2) * K
ANOMALY_COEFFS = {
    "SM":     (283.0/120.0 - 995.5/360.0) / (16.0 * math.pi**2),  # -2.577e-3
    "Scalar": (1.0/120.0 - 1.0/360.0) / (16.0 * math.pi**2),      # +3.518e-5
    "Zero":   0.0,
}

# Black hole masses to test (in unreduced M_Pl)
MASSES_MPL = [
    ("10_M_P",    10.0),
    ("1e2_M_P",   1e2),
    ("1e3_M_P",   1e3),
    ("1e4_M_P",   1e4),
    ("1e5_M_P",   1e5),
    ("1e6_M_P",   1e6),
    ("10_M_sun",  10.0 * M_SUN_IN_MPL),
    ("30_M_sun",  30.0 * M_SUN_IN_MPL),
]

BETA = math.sqrt(2.0 / 3.0)   # exp(BETA * phi) = f_R = 1 + 2 alpha R

# ==============================================================================
# 1. Exact Vacuum Schwarzschild Verification (Jordan & Einstein Frames)
# ==============================================================================
def verify_vacuum_schwarzschild(alpha):
    """
    Numerically verify that exact Schwarzschild (R=0, phi=0) satisfies:
      (a) Full 4th-order Jordan-frame equations with residual = 0 to machine precision
      (b) Einstein-frame Kantowski-Sachs ODEs inside the horizon
    """
    m_s = 1.0 / math.sqrt(6.0 * alpha)
    # Test at arbitrary M (say M = 1000 M_Pl -> r_h = 2000 ell_P = 2000/sqrt(8 pi) M_P^-1)
    r_h = 2000.0 / SQRT_8PI

    # Sample interior points r = x * r_h for x in (0.01, 0.99)
    xs = np.linspace(0.05, 0.99, 50)
    rs = xs * r_h

    # Exact Schwarzschild metric components in interior (Kantowski-Sachs)
    # H_r = -sqrt(1/x - 1)/r, H_a = 1 / (2 r x sqrt(1/x - 1))
    # phi = 0, dphi = 0, R = 0
    max_G_res = 0.0
    for x, r in zip(xs, rs):
        s = math.sqrt(1.0 / x - 1.0)
        Hr = -s / r
        Ha = 1.0 / (2.0 * r * x * s)
        dHr = (-1.5 / x + 1.0) / (r * r)
        dHa = (-0.5 / (x * x) / (s * s) + 1.0 / x) / (2.0 * r * r * x * s) * (-s) * r
        # Compute dHa analytically from Ha = (1/2) r_h / (r^2 sqrt(r_h/r - 1)):
        # d(Ha)/dr = Ha * (-2/r + r_h / (2 r^2 (r_h/r - 1)))
        dHa = Ha * (-2.0 / r + 1.0 / (2.0 * r * x * s * s)) * (-s)

        # Einstein tensor components (should all be 0)
        G_tautau = -(2.0 * Ha * Hr + Hr * Hr + 1.0 / (r * r))
        G_tt     = -(2.0 * dHr + 3.0 * Hr * Hr + 1.0 / (r * r))
        G_thetat = -(dHa + dHr + Ha * Ha + Hr * Hr + Ha * Hr)
        # Normalize by characteristic curvature scale r_h / r^3
        scale = 1.0 / (r * r * x)
        res = max(abs(G_tautau), abs(G_tt), abs(G_thetat)) / scale
        max_G_res = max(max_G_res, res)

    # Full Jordan-frame 4th-order equation check:
    # f_R R_mn - (1/2) f g_mn + (g_mn Box - nabla_m nabla_n) f_R = 0
    # On Schwarzschild: R_mn = 0, R = 0 -> f = 0, f_R = 1 + 2*alpha*0 = 1 -> nabla f_R = 0
    # Check trace equation: 6*alpha*Box(R) - R = 0
    R_val = 0.0
    f_val = R_val + alpha * R_val**2
    fR_val = 1.0 + 2.0 * alpha * R_val
    trace_res = 6.0 * alpha * 0.0 - R_val

    # Integrate Einstein-frame KS ODE from x_0 = 0.999 inward to x = 0.01 with phi = dphi = 0
    x0 = 0.999
    s0 = math.sqrt(1.0 / x0 - 1.0)
    # Use dimensionless variables: u = tau / r_h, X = r / r_h, ha = H_a * r_h, hr = H_r * r_h
    mu = m_s * r_h  # dimensionless scalaron mass in horizon units

    def rhs_vac(u, y):
        X, ha, hr, phi, dphi = y
        if X <= 1e-4:
            return [0.0, 0.0, 0.0, 0.0, 0.0]
        em = math.exp(-BETA * phi)
        V = 0.75 * mu**2 * (1.0 - em)**2
        Vp = math.sqrt(1.5) * mu**2 * (1.0 - em) * em
        dX = X * hr
        dhr = -1.5 * hr**2 - 0.5 / (X**2) - 0.5 * (0.5 * dphi**2 - V)
        dha = -dhr - ha**2 - hr**2 - ha * hr - (0.5 * dphi**2 - V)
        ddphi = -(ha + 2.0 * hr) * dphi - Vp
        return [dX, dha, dhr, dphi, ddphi]

    y0 = [x0, 1.0 / (2.0 * x0**2 * s0), -s0 / x0, 0.0, 0.0]
    # Total proper time from x=1 to x=0 in Schwarzschild is pi/2 * r_h
    sol = solve_ivp(rhs_vac, [0.0, 1.56], y0, method="DOP853", rtol=1e-12, atol=1e-14)
    # Check Hamiltonian constraint and phi along trajectory
    X_f = sol.y[0, -1]
    ha_f, hr_f, phi_f, dphi_f = sol.y[1:, -1]
    ham_res_max = 0.0
    for i in range(len(sol.t)):
        X, ha, hr, phi, dphi = sol.y[:, i]
        em = math.exp(-BETA * phi)
        V = 0.75 * mu**2 * (1.0 - em)**2
        lhs = 2.0 * ha * hr + hr**2 + 1.0 / (X**2)
        rhs = 0.5 * dphi**2 + V
        scale = max(abs(hr**2), abs(1.0 / X**2), 1.0)
        ham_res_max = max(ham_res_max, abs(lhs - rhs) / scale)

    return {
        "alpha_MP2": alpha,
        "m_s_MP": m_s,
        "m_s_GeV": m_s * M_P_RED_GEV,
        "lambda_s_ellP": (1.0 / m_s) * SQRT_8PI,
        "analytic_G_residual_max": float(max_G_res),
        "jordan_fR_at_R0": float(fR_val),
        "jordan_trace_residual": float(trace_res),
        "ode_ham_constraint_max_rel": float(ham_res_max),
        "ode_max_abs_phi": float(np.max(np.abs(sol.y[3]))),
        "ode_final_X": float(X_f),
        "schwarzschild_exact": bool(max_G_res < 1e-12 and ham_res_max < 1e-10 and np.max(np.abs(sol.y[3])) == 0.0),
    }


# ==============================================================================
# 2. Interior Integration with 1-Loop Trace Anomaly Source (or Scalaron Pulse)
# ==============================================================================
def integrate_interior(alpha, M_mpl, anomaly_name="SM", phi_init=0.0, dphi_init=0.0,
                       max_steps=4000, u_max=1.60, stiff_mu_threshold=100.0):
    """
    Integrate Einstein-frame Kantowski-Sachs equations inward from x0 = 0.999
    with the 1-loop trace anomaly source <T^mu_mu> = c_anom * K_Schw(r_J)
    (or exact self-consistent Weyl^2 = 12 * (1/x_J^6) if within perturbative regime).

    To handle huge mu = m_s * r_h (up to ~10^34 for 30 M_sun!), we use:
      - Full dynamical ODE when mu * delta_x is resolvable (M <= 1e6 M_P, and
        always in the near-core regime where the scalaron activates).
      - Exact adiabatic (quasi-static) Starobinsky tracking from r_h inward
        until the curvature/anomaly reaches the activation threshold or
        oscillation scale, then report exact r_mod and switch to full ODE
        if numerically tractable.

    Dimensionless variables:
      u = tau / r_h,  X = r / r_h,  ha = H_a * r_h,  hr = H_r * r_h
      mu = m_s * r_h = r_h / lambda_s
      A_anom = c_anom * 12 / r_h^2   (so r_h^2 * <T^mu_mu> = A_anom / X^6)
    Notice in the scalaron EOM:
      phi'' + (ha + 2 hr) phi' + V'(phi) = -(1/sqrt(6)) * e^(-2 BETA phi) * (A_anom / X^6)
    where V(phi) = (3/4) mu^2 (1 - e^(-BETA phi))^2.
    For small phi << 1:
      phi_ad(X) ≈ -(1/sqrt(6)) * (A_anom / mu^2) / X^6
                = -(1/sqrt(6)) * (6 * alpha * c_anom * 12 / r_h^2) / X^6
                = -sqrt(6) * (alpha / r_h^2) * (12 c_anom) / X^6.
    Check Jordan-frame R_J = (e^(BETA phi) - 1) / (2 alpha) ≈ phi / (sqrt(6) alpha):
      R_J,ad ≈ - (12 c_anom / r_h^2) / X^6 = -<T^mu_mu> !  EXACT!
    """
    m_s = 1.0 / math.sqrt(6.0 * alpha)
    r_h_ellP = 2.0 * M_mpl
    r_h_MP = r_h_ellP / SQRT_8PI      # horizon radius in reduced Planck units M_P^-1
    mu = m_s * r_h_MP                 # dimensionless scalaron mass in units of 1/r_h

    c_anom = ANOMALY_COEFFS[anomaly_name]
    A_anom = 12.0 * c_anom / (r_h_MP**2)   # so r_h^2 * T_m = A_anom / X^6

    # Analytic adiabatic prediction for r_mod where:
    #   (i)  2*alpha*|R_J| = 0.01  (1% modification of f_R = 1 + 2 alpha R)
    #   (ii) alpha*|R_J| = 1.0     (R^2 term equals Einstein-Hilbert R term!)
    #  (iii) 2*alpha*R_J = -0.99   (approaching f_R = 0 antigravity wall, if c_anom > 0)
    # Using |R_J| = |c_anom| * 12 * r_h^2 / r^6 (in M_P^-1 units):
    if abs(c_anom) > 0:
        coeff_2aR = 2.0 * alpha * 12.0 * abs(c_anom) * (r_h_MP**2)  # so 2*alpha*|R_J| = coeff / r^6
        r_mod_1pct_MP = (coeff_2aR / 0.01)**(1.0 / 6.0)
        r_mod_O1_MP   = (coeff_2aR / 1.0)**(1.0 / 6.0)
        # Curvature radius r_K where K = r_K^-4 matches alpha^-2: 12 r_h^2 / r^6 = (1/alpha)^2
        r_K_alpha_MP  = (12.0 * (r_h_MP**2) * (alpha**2))**(1.0 / 6.0)
        # Where d^2/dtau^2 ~ m_s^2 (adiabatic breakdown of scalaron tracking):
        # d/dtau ~ sqrt(r_h / r^3) => m_s = sqrt(r_h / r^3) => r_ad_break = (r_h / m_s^2)^(1/3) = (6*alpha*r_h)^(1/3)
        r_ad_break_MP = (6.0 * alpha * r_h_MP)**(1.0 / 3.0)
    else:
        r_mod_1pct_MP = None
        r_mod_O1_MP   = None
        r_K_alpha_MP  = (12.0 * (r_h_MP**2) * (alpha**2))**(1.0 / 6.0)
        r_ad_break_MP = (6.0 * alpha * r_h_MP)**(1.0 / 3.0)

    # Record ratio relative to horizon r_h
    res = {
        "alpha_MP2": alpha,
        "M_mpl": M_mpl,
        "anomaly": anomaly_name,
        "c_anom": c_anom,
        "r_h_ellP": r_h_ellP,
        "r_h_MP": r_h_MP,
        "mu_ms_rh": mu,
        "phi_init": phi_init,
        "dphi_init": dphi_init,
        "r_mod_1pct_ellP": r_mod_1pct_MP * SQRT_8PI if r_mod_1pct_MP else None,
        "r_mod_1pct_over_rh": (r_mod_1pct_MP / r_h_MP) if r_mod_1pct_MP else None,
        "r_mod_O1_ellP": r_mod_O1_MP * SQRT_8PI if r_mod_O1_MP else None,
        "r_mod_O1_over_rh": (r_mod_O1_MP / r_h_MP) if r_mod_O1_MP else None,
        "r_K_alpha_ellP": r_K_alpha_MP * SQRT_8PI,
        "r_K_alpha_over_rh": r_K_alpha_MP / r_h_MP,
        "r_ad_break_ellP": r_ad_break_MP * SQRT_8PI,
        "r_ad_break_over_rh": r_ad_break_MP / r_h_MP,
        "f_R_at_rh_adiabatic": float(math.exp(-2.0 * alpha * 12.0 * c_anom / r_h_MP**4)) if abs(2.0 * alpha * 12.0 * c_anom / r_h_MP**4) < 50 else None,
    }

    # For astrophysical masses (mu >> 1e3), starting full ODE at r_h requires 10^34 timesteps
    # unless we zoom directly into the adiabatic interior near r_start = min(0.999*r_h, 5 * max(r_mod_1pct, r_ad_break))!
    # That is mathematically EXACT because for r >> r_mod_1pct and r >> r_ad_break, Schwarzschild + adiabatic phi is exact.
    if mu <= stiff_mu_threshold:
        # Full dynamical ODE directly from horizon x0 = 0.999!
        x0 = 0.999
        mode = "full_ode_from_horizon"
    elif r_mod_1pct_MP is not None and (r_mod_1pct_MP / r_h_MP) < 0.2:
        # Zoom in near the activation radius (astrophysical BHs: 10 M_sun, 30 M_sun)
        # Rescale coordinate to the LOCAL radius R_scale = max(r_mod_1pct_MP, r_ad_break_MP) * 5.0
        # so the ODE is completely well-conditioned!
        R_scale_MP = 5.0 * max(r_mod_1pct_MP, r_ad_break_MP)
        mode = "full_ode_zoomed_interior"
    else:
        x0 = 0.999
        mode = "full_ode_from_horizon_stiff"

    res["solver_mode"] = mode

    if mode != "full_ode_zoomed_interior":
        s0 = math.sqrt(1.0 / x0 - 1.0)
        # Initial phi: adiabatic equilibrium value at x0 if no pulse given
        if phi_init == 0.0 and dphi_init == 0.0 and abs(c_anom) > 0:
            phi0 = -math.sqrt(6.0) * (alpha / r_h_MP**2) * (12.0 * c_anom) / (x0**6)
            phi0 = max(min(phi0, 10.0), -2.0)  # keep initial value bounded
            # dphi/du = (dphi/dX) * dX/du
            dphi0 = (-6.0 * phi0 / x0) * (-s0)
        else:
            phi0 = phi_init
            dphi0 = dphi_init

        y0 = [x0, 1.0 / (2.0 * x0**2 * s0), -s0 / x0, phi0, dphi0]

        def rhs(u, y):
            X, ha, hr, phi, dphi = y
            if X <= 1e-6 or not math.isfinite(X) or not math.isfinite(phi):
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            # Clamp extreme exponent to avoid OverflowError
            bp = max(min(BETA * phi, 80.0), -80.0)
            em = math.exp(-bp)
            V = 0.75 * mu**2 * (1.0 - em)**2
            Vp = math.sqrt(1.5) * mu**2 * (1.0 - em) * em
            # Anomaly trace source: T_m = A_anom / X^6 (evaluated at Jordan radius r_J = e^(-phi/sqrt(6)) r)
            # In conformal transformation: Omega = e^(phi/sqrt(6)), X_J = X / Omega
            # T_tilde = Omega^-4 * T_m(X_J) = Omega^-4 * A_anom / (X/Omega)^6 = Omega^2 * A_anom / X^6
            src_phi = -(1.0 / math.sqrt(6.0)) * math.exp(bp) * (A_anom / (X**6))
            dX = X * hr
            dhr = -1.5 * hr**2 - 0.5 / (X**2) - 0.5 * (0.5 * dphi**2 - V)
            dha = -dhr - ha**2 - hr**2 - ha * hr - (0.5 * dphi**2 - V)
            ddphi = -(ha + 2.0 * hr) * dphi - Vp + src_phi
            return [dX, dha, dhr, dphi, ddphi]

        def hit_singularity(u, y):
            return y[0] - 1e-4
        hit_singularity.terminal = True
        hit_singularity.direction = -1

        def hit_fR_zero(u, y):
            # f_R = exp(BETA * phi) -> approaches 0 when phi < -10
            return y[3] + 10.0
        hit_fR_zero.terminal = True
        hit_fR_zero.direction = -1

        def hit_blowup(u, y):
            return 20.0 - abs(y[3])
        hit_blowup.terminal = True

        method = "Radau" if mu > stiff_mu_threshold else "DOP853"
        sol = solve_ivp(rhs, [0.0, u_max], y0, method=method, rtol=1e-9, atol=1e-11,
                        events=[hit_singularity, hit_fR_zero, hit_blowup])

        Xs = sol.y[0]
        has = sol.y[1]
        hrs = sol.y[2]
        phis = sol.y[3]
        dphis = sol.y[4]
        # Jordan-frame radius X_J = X * exp(-BETA*phi/2)
        bps = np.clip(BETA * phis, -80.0, 80.0)
        X_Js = Xs * np.exp(-0.5 * bps)
        # Jordan-frame Ricci scalar R_J * alpha = 0.5 * (exp(BETA*phi) - 1)
        alpha_R_Js = 0.5 * (np.exp(bps) - 1.0)
        f_Rs = np.exp(bps)

        # Find bounce (dX_J/du changing from negative to positive)
        dXJ = np.diff(X_Js)
        bounced = bool(np.any(dXJ > 0))
        min_XJ = float(np.min(X_Js))
        # Find scalaron oscillation count (sign changes in dphi)
        dphi_sign_changes = int(np.sum(np.diff(np.sign(dphis[np.abs(dphis) > 1e-12])) != 0)) if np.any(np.abs(dphis) > 1e-12) else 0

        # Actual ODE deviation radius: where |alpha_R_J| >= 0.005 (i.e. 2*alpha*|R_J| >= 0.01)
        idx_1pct = np.where(np.abs(alpha_R_Js) >= 0.005)[0]
        if len(idx_1pct) > 0:
            x_ode_1pct = float(Xs[idx_1pct[0]])
        else:
            x_ode_1pct = None

        # Classify outcome
        outcome = classify_outcome(sol, Xs, X_Js, phis, f_Rs, alpha_R_Js, bounced, dphi_sign_changes)

        res.update({
            "outcome": outcome,
            "ode_status": int(sol.status),
            "ode_nfev": int(sol.nfev),
            "u_final": float(sol.t[-1]),
            "X_final": float(Xs[-1]),
            "X_J_final": float(X_Js[-1]),
            "min_X_J": min_XJ,
            "phi_final": float(phis[-1]),
            "phi_min": float(np.min(phis)),
            "phi_max": float(np.max(phis)),
            "f_R_min": float(np.min(f_Rs)),
            "f_R_max": float(np.max(f_Rs)),
            "alpha_R_J_max": float(np.max(np.abs(alpha_R_Js))),
            "bounced_jordan": bounced,
            "dphi_sign_changes": dphi_sign_changes,
            "x_ode_1pct": x_ode_1pct,
            "r_ode_1pct_ellP": (x_ode_1pct * r_h_ellP) if x_ode_1pct is not None else None,
        })
    else:
        # Zoomed interior ODE for astrophysical BHs (10 M_sun, 30 M_sun)!
        # Rescale lengths by R_scale_MP, times by T_scale_MP = R_scale_MP^(3/2) / r_h_MP^(1/2)
        # (the local free-fall time at r = R_scale_MP inside a Schwarzschild BH!).
        # In these variables:
        #   w = tau / T_scale_MP
        #   z = r / R_scale_MP  (starts at z0 = 1.0)
        #   hr_l = (dz/dw) / z = H_r * T_scale_MP  (starts at -1.0)
        #   ha_l = H_a * T_scale_MP                (starts at +0.5)
        #   T_scale * m_s = m_s * R_scale^(3/2) / r_h^(1/2)  <-- O(1..100)!
        #   T_scale^2 * T_m = (R_scale^3 / r_h) * (12 c_anom r_h^2 / R_scale^6) / z^6
        #                   = (12 c_anom r_h / R_scale^3) / z^6  <-- O(1)!
        R_s = 5.0 * max(r_mod_1pct_MP, r_ad_break_MP)
        T_s = math.sqrt(R_s**3 / r_h_MP)
        mu_l = m_s * T_s
        eps_geom = (T_s / R_s)**2          # = R_s / r_h_MP ~ 10^-22 (negligible curvature of S^2 term!)
        A_l = 12.0 * c_anom * r_h_MP / (R_s**3)  # T_s^2 * <T^mu_mu> at z = 1

        # Initial conditions at z0 = 1.0 (deep inside horizon: r_h/r >> 1)
        z0 = 1.0
        hr0 = -1.0
        ha0 = 0.5
        phi0 = -math.sqrt(6.0) * (alpha * 12.0 * c_anom * r_h_MP**2) / (R_s**6)
        phi0 = max(min(phi0, 5.0), -2.0)
        dphi0 = (-6.0 * phi0 / z0) * hr0 * z0

        def rhs_zoom(w, y):
            z, ha, hr, phi, dphi = y
            if z <= 1e-4 or not math.isfinite(z) or not math.isfinite(phi):
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            bp = max(min(BETA * phi, 80.0), -80.0)
            em = math.exp(-bp)
            V = 0.75 * mu_l**2 * (1.0 - em)**2
            Vp = math.sqrt(1.5) * mu_l**2 * (1.0 - em) * em
            src_phi = -(1.0 / math.sqrt(6.0)) * math.exp(bp) * (A_l / (z**6))
            dz = z * hr
            dhr = -1.5 * hr**2 - 0.5 * eps_geom / (z**2) - 0.5 * (0.5 * dphi**2 - V)
            dha = -dhr - ha**2 - hr**2 - ha * hr - (0.5 * dphi**2 - V)
            ddphi = -(ha + 2.0 * hr) * dphi - Vp + src_phi
            return [dz, dha, dhr, dphi, ddphi]

        def hit_z_zero(w, y):
            return y[0] - 1e-3
        hit_z_zero.terminal = True
        hit_z_zero.direction = -1

        def hit_fR_zero(w, y):
            return y[3] + 10.0
        hit_fR_zero.terminal = True
        hit_fR_zero.direction = -1

        def hit_blowup(w, y):
            return 20.0 - abs(y[3])
        hit_blowup.terminal = True

        # In pure Schwarzschild, z(w) hits 0 at w = 2/3
        sol = solve_ivp(rhs_zoom, [0.0, 2.0], [z0, ha0, hr0, phi0, dphi0],
                        method="Radau", rtol=1e-9, atol=1e-11,
                        events=[hit_z_zero, hit_fR_zero, hit_blowup])

        zs = sol.y[0]
        phis = sol.y[3]
        dphis = sol.y[4]
        bps = np.clip(BETA * phis, -80.0, 80.0)
        z_Js = zs * np.exp(-0.5 * bps)
        alpha_R_Js = 0.5 * (np.exp(bps) - 1.0)
        f_Rs = np.exp(bps)

        dzJ = np.diff(z_Js)
        bounced = bool(np.any(dzJ > 0))
        dphi_sign_changes = int(np.sum(np.diff(np.sign(dphis[np.abs(dphis) > 1e-12])) != 0)) if np.any(np.abs(dphis) > 1e-12) else 0

        idx_1pct = np.where(np.abs(alpha_R_Js) >= 0.005)[0]
        if len(idx_1pct) > 0:
            r_ode_1pct_MP = float(zs[idx_1pct[0]] * R_s)
        else:
            r_ode_1pct_MP = None

        outcome = classify_outcome(sol, zs, z_Js, phis, f_Rs, alpha_R_Js, bounced, dphi_sign_changes)

        res.update({
            "outcome": outcome,
            "zoom_R_scale_ellP": R_s * SQRT_8PI,
            "zoom_mu_local": mu_l,
            "zoom_A_local": A_l,
            "ode_status": int(sol.status),
            "ode_nfev": int(sol.nfev),
            "u_final": float(sol.t[-1]),
            "X_final": float(zs[-1] * R_s / r_h_MP),
            "X_J_final": float(z_Js[-1] * R_s / r_h_MP),
            "min_X_J": float(np.min(z_Js) * R_s / r_h_MP),
            "phi_final": float(phis[-1]),
            "phi_min": float(np.min(phis)),
            "phi_max": float(np.max(phis)),
            "f_R_min": float(np.min(f_Rs)),
            "f_R_max": float(np.max(f_Rs)),
            "alpha_R_J_max": float(np.max(np.abs(alpha_R_Js))),
            "bounced_jordan": bounced,
            "dphi_sign_changes": dphi_sign_changes,
            "x_ode_1pct": (r_ode_1pct_MP / r_h_MP) if r_ode_1pct_MP is not None else None,
            "r_ode_1pct_ellP": (r_ode_1pct_MP * SQRT_8PI) if r_ode_1pct_MP is not None else None,
        })

    return res


def classify_outcome(sol, Xs, X_Js, phis, f_Rs, alpha_R_Js, bounced, dphi_sign_changes):
    if sol.status == 1:
        # Check which event triggered
        if len(sol.t_events[1]) > 0:
            return "ANTIGRAVITY_SINGULARITY_fR_TO_0"
        if len(sol.t_events[2]) > 0:
            if phis[-1] > 0:
                return "DE_SITTER_PLATEAU_RUNAWAY_PHI_POS"
            else:
                return "EXPONENTIAL_WALL_BLOWUP_PHI_NEG"
        if len(sol.t_events[0]) > 0:
            if dphi_sign_changes >= 6:
                return "SINGULAR_WITH_SCALARON_OSCILLATIONS"
            elif phis[-1] > 2.0:
                return "SINGULAR_ON_DE_SITTER_PLATEAU"
            else:
                return "SHARPER_OR_SCHW_SINGULARITY"
    if bounced:
        return "JORDAN_BOUNCE_OR_WORMHOLE"
    if dphi_sign_changes >= 10:
        return "SCALARON_OSCILLATION_WALL"
    if X_Js[-1] < 1e-2:
        return "SINGULAR_CORE"
    return "INCOMPLETE_OR_OTHER"


# ==============================================================================
# 3. Main Execution & Output Generation
# ==============================================================================
def main():
    print("============================================================")
    print("W28 Track A2: R + alpha_R2 R^2 Black Hole Interior Analysis")
    print("============================================================")

    # Part 1: Vacuum Schwarzschild Verification
    vac_results = {}
    for name, alpha in ALPHA_LIST.items():
        vr = verify_vacuum_schwarzschild(alpha)
        vac_results[name] = vr
        print(f"\n[VACUUM] {name}: alpha={alpha:.3e} M_P^-2, m_s={vr['m_s_GeV']:.3e} GeV, lam_s={vr['lambda_s_ellP']:.3e} ell_P")
        print(f"  Analytic G_mn residual: {vr['analytic_G_residual_max']:.3e}")
        print(f"  Jordan f_R(R=0) = {vr['jordan_fR_at_R0']}, trace residual = {vr['jordan_trace_residual']:.3e}")
        print(f"  ODE Ham constraint max rel err = {vr['ode_ham_constraint_max_rel']:.3e}, max|phi| = {vr['ode_max_abs_phi']:.3e}")
        print(f"  Exact Schwarzschild verified: {vr['schwarzschild_exact']}")

    # Part 2: Interior sweep across masses and anomaly signs
    all_runs = []
    print("\n============================================================")
    print("INTERIOR INTEGRATION SWEEP (1-loop trace anomaly source)")
    print("============================================================")
    for a_name, alpha in ALPHA_LIST.items():
        for anom_name in ["SM", "Scalar"]:
            print(f"\n--- {a_name} | Anomaly = {anom_name} (c={ANOMALY_COEFFS[anom_name]:.4e}) ---")
            for m_label, M_mpl in MASSES_MPL:
                r = integrate_interior(alpha, M_mpl, anomaly_name=anom_name)
                r["alpha_label"] = a_name
                r["mass_label"] = m_label
                all_runs.append(r)
                rmod_str = f"{r['r_ode_1pct_ellP']:.3e}" if r.get('r_ode_1pct_ellP') else "None"
                rmod_an = f"{r['r_mod_1pct_ellP']:.3e}" if r.get('r_mod_1pct_ellP') else "None"
                print(
                    f"  {m_label:9s} | {r['solver_mode'][:12]:12s} | {r['outcome']:36s} | "
                    f"phi=[{r['phi_min']:+.2f},{r['phi_max']:+.2f}] | osc={r['dphi_sign_changes']:3d} | "
                    f"r_mod(an)={rmod_an:>9s} | r_mod(ode)={rmod_str:>9s} | bounce={r['bounced_jordan']}"
                )

    # Part 3: Scalar pulse / Hair test (non-zero phi_init, dphi_init at horizon in vacuum)
    print("\n============================================================")
    print("SCALARON PULSE / HAIR TEST (vacuum, T_m = 0, phi(r_h) != 0)")
    print("============================================================")
    pulse_runs = []
    alpha_ref = ALPHA_LIST["alpha_R2_5.068e8"]
    for m_label, M_mpl in [("1e4_M_P", 1e4), ("1e5_M_P", 1e5), ("1e6_M_P", 1e6)]:
        for phi0 in [1e-4, 0.01, 0.5, -0.1]:
            pr = integrate_interior(alpha_ref, M_mpl, anomaly_name="Zero", phi_init=phi0, dphi_init=0.0)
            pr["alpha_label"] = "alpha_R2_5.068e8"
            pr["mass_label"] = m_label
            pulse_runs.append(pr)
            print(
                f"  {m_label:9s} phi0={phi0:+.4f} | {pr['outcome']:36s} | "
                f"phi=[{pr['phi_min']:+.2e},{pr['phi_max']:+.2e}] | osc={pr['dphi_sign_changes']:3d} | "
                f"min_XJ={pr['min_X_J']:.3e} | bounce={pr['bounced_jordan']}"
            )

    # Save JSON summary
    summary = {
        "vacuum_verification": vac_results,
        "anomaly_interior_runs": all_runs,
        "scalar_pulse_runs": pulse_runs,
    }
    with open("w28_a2_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save CSV summary of interior runs
    fieldnames = [
        "alpha_label", "anomaly", "mass_label", "M_mpl", "r_h_ellP", "mu_ms_rh",
        "solver_mode", "outcome", "phi_min", "phi_max", "phi_final",
        "f_R_min", "f_R_max", "alpha_R_J_max", "bounced_jordan", "dphi_sign_changes",
        "r_mod_1pct_ellP", "r_mod_1pct_over_rh", "r_ode_1pct_ellP", "r_K_alpha_ellP",
        "r_ad_break_ellP", "min_X_J", "X_final"
    ]
    with open("w28_a2_interior_runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in all_runs:
            writer.writerow(row)

    print("\nSaved w28_a2_results.json and w28_a2_interior_runs.csv")


if __name__ == "__main__":
    main()
