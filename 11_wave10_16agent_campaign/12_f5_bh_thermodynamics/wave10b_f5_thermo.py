"""
Wave 10B Agent 12: Regular BH Thermodynamics & Evaporation Lifecycle
Exact algebraic and numerical comparison of:
  1. F_5(r) inner-extremal (fixed r_- = l, kappa_- = 0)
       f_5(r) = 1 - 2*M*r^4 / (r^5 + a_2*r^2 + a_0)
  2. Hayward f_H(r) = 1 - 2*M*r^2 / (r^3 + 2*M*l^2)
  3. Schwarzschild f_S(r) = 1 - 2*M/r
All lengths, masses, and times in natural units (G = c = hbar = k_B = 1),
scaled by l (setting l = 1 without loss of generality).
"""

import json
import math
import numpy as np
import sympy as sp
from scipy import optimize, integrate

SIGMA_EFF = math.pi**2 / 60.0  # Stefan-Boltzmann constant in natural units
L_UNIT = 1.0

# ==============================================================================
# PART 0: Exact Symbolic Analysis
# ==============================================================================
def symbolic_analysis():
    r, M, l, a2, a0, rm = sp.symbols('r M l a_2 a_0 r_m', positive=True)

    P5 = r**5 - 2*M*r**4 + a2*r**2 + a0
    P5p = sp.diff(P5, r)
    P5pp = sp.diff(P5p, r)

    # Solve P5(l) = 0, P5'(l) = 0 for a2(M,l), a0(M,l)
    sol_fixed_l = sp.solve([P5.subs(r, l), P5p.subs(r, l)], [a2, a0], dict=True)[0]
    a2_expr = sp.simplify(sol_fixed_l[a2])
    a0_expr = sp.simplify(sol_fixed_l[a0])

    # Asymptotic expansion of f_5(r) as r -> infty
    f5_expr = 1 - 2*M*r**4 / (r**5 + a2_expr*r**2 + a0_expr)
    f5_asym = sp.series(f5_expr.subs(r, 1/sp.Symbol('u', positive=True)),
                        sp.Symbol('u', positive=True), 0, 7).removeO()
    f5_asym_r = f5_asym.subs(sp.Symbol('u', positive=True), 1/r)

    # Triple root condition: P5''(l) = 0
    P5pp_l = sp.factor(P5pp.subs(r, l).subs(sol_fixed_l))
    M_crit_5 = sp.solve(P5pp_l, M)[0]

    # Quotient Q(r) = P5(r) / (r - l)^2
    Q5, rem5 = sp.div(P5.subs(sol_fixed_l), (r - l)**2, r)
    assert sp.simplify(rem5) == 0

    # Near-extremal expansion of T_H for F_5: M = M_crit + dM
    dM = sp.symbols('dM', positive=True)
    Q5_crit = sp.expand(Q5.subs(M, M_crit_5 + dM))
    Q5_val_l = sp.simplify(Q5_crit.subs(r, l))
    Q5_der_l = sp.simplify(sp.diff(Q5_crit, r).subs(r, l))
    Q5_der2_l = sp.simplify(sp.diff(Q5_crit, r, 2).subs(r, l))

    # Near-extremal r_+ - l = -Q(l)/Q'(l) + O(dM^2)
    # P5'(r_+) = (r_+ - l)^2 * Q'(l) + O(dM^3)
    # D5(l) = 2*M_crit*l^4
    drp_lead = sp.simplify(-Q5_val_l / Q5_der_l)
    P5p_lead = sp.simplify(drp_lead**2 * Q5_der_l)
    D5_crit_l = sp.simplify(2 * M_crit_5 * l**4)
    TH5_lead = sp.simplify(P5p_lead / (4 * sp.pi * D5_crit_l))

    # Hayward symbolic
    PH = r**3 - 2*M*r**2 + 2*M*l**2
    sol_H = sp.solve([PH, sp.diff(PH, r)], [r, M], dict=True)
    sol_H_pos = [s for s in sol_H if s[r].is_positive is not False][0]
    M_crit_H = sp.simplify(sol_H_pos[M])
    r_crit_H = sp.simplify(sol_H_pos[r])
    fH_expr = 1 - 2*M*r**2 / (r**3 + 2*M*l**2)
    u = sp.Symbol('u', positive=True)
    fH_asym = sp.series(fH_expr.subs(r, 1/u), u, 0, 7).removeO().subs(u, 1/r)

    print("=== PART 0: EXACT SYMBOLIC ALGEBRA ===")
    print(f"F_5(r) = 1 - 2*M*r^4 / (r^5 + a_2*r^2 + a_0)")
    print(f"  a_2(M, l) = {sp.expand(a2_expr)} = {sp.factor(a2_expr)}")
    print(f"  a_0(M, l) = {sp.expand(a0_expr)} = {sp.factor(a0_expr)}")
    print(f"  Scaling form c_2 = a_2/(M*l^2) = {sp.simplify(a2_expr/(M*l**2))}")
    print(f"  Scaling form c_0 = a_0/(M*l^4) = {sp.simplify(a0_expr/(M*l**4))}")
    print(f"  Asymptotics f_5(r) = {f5_asym_r} + O(1/r^7)")
    print(f"  Exact factorization P_5(r) = (r - l)^2 * ({sp.collect(sp.expand(Q5), r)})")
    print(f"  Triple root condition P_5''(l) = {P5pp_l} = 0")
    print(f"  M_crit(F_5) = {M_crit_5} = {float(M_crit_5.subs(l, 1)):.10f} l")
    print(f"  r_crit(F_5) = l = 1.0000000000 l")
    print(f"  a_2(M_crit) = {sp.simplify(a2_expr.subs(M, M_crit_5))}")
    print(f"  a_0(M_crit) = {sp.simplify(a0_expr.subs(M, M_crit_5))}  <-- NEGATIVE! Pole in (0, l)!")
    print(f"  Near-extremal r_+ - l = {drp_lead} + O(dM^2)")
    print(f"  Near-extremal T_H(F_5) = {TH5_lead} + O(dM^3)")
    print(f"  Near-extremal T_H(F_5) coeff = {float(TH5_lead.subs({dM: 1, l: 1})):.10f} * (dM/l)^2 / l")
    print(f"\nHayward f_H(r) = 1 - 2*M*r^2 / (r^3 + 2*M*l^2)")
    print(f"  Asymptotics f_H(r) = {fH_asym} + O(1/r^7)")
    print(f"  M_crit(H) = {M_crit_H} = {float(M_crit_H.subs(l, 1)):.10f} l")
    print(f"  r_crit(H) = {r_crit_H} = {float(r_crit_H.subs(l, 1)):.10f} l")

    # Near-extremal Hayward: P_H(r_crit + dr, M_crit + dM) = 0
    # 1/2 P''(r_c) dr^2 + (dP/dM) dM = 0
    PHpp_c = sp.simplify(sp.diff(PH, r, 2).subs({r: r_crit_H, M: M_crit_H}))
    PH_M_c = sp.simplify(sp.diff(PH, M).subs({r: r_crit_H, M: M_crit_H}))
    dr_H = sp.simplify(sp.sqrt(-2 * PH_M_c * dM / PHpp_c))
    DH_c = sp.simplify(2 * M_crit_H * r_crit_H**2)
    TH_H_lead = sp.simplify(PHpp_c * dr_H / (4 * sp.pi * DH_c))
    print(f"  Near-extremal r_+ - r_c = {dr_H} = {float(dr_H.subs({dM:1, l:1})):.10f} * sqrt(dM/l) * l")
    print(f"  Near-extremal T_H(H) = {TH_H_lead} = {float(TH_H_lead.subs({dM:1, l:1})):.10f} * sqrt(dM/l) / l")

    return {
        "M_crit_5": float(M_crit_5.subs(l, 1)),
        "r_crit_5": 1.0,
        "M_crit_H": float(M_crit_H.subs(l, 1)),
        "r_crit_H": float(r_crit_H.subs(l, 1)),
        "TH5_lead_coeff": float(TH5_lead.subs({dM: 1, l: 1})),
        "THH_lead_coeff": float(TH_H_lead.subs({dM: 1, l: 1})),
    }


# ==============================================================================
# Metric helper functions (l = 1)
# ==============================================================================
M_CRIT_5 = 15.0 / 16.0
M_CRIT_H = 3.0 * math.sqrt(3.0) / 4.0
R_CRIT_H = math.sqrt(3.0)

# --- F_5 (inner-extremal, r_- = 1) ---
def f5_params(M):
    a2 = 0.5 * (8.0 * M - 5.0)
    a0 = -0.5 * (4.0 * M - 3.0)
    return a2, a0

def f5_Q_coeffs(M):
    # Q(r) = r^3 + (2 - 2M)r^2 + (3 - 4M)r + (1.5 - 2M)
    return [1.0, 2.0 - 2.0*M, 3.0 - 4.0*M, 1.5 - 2.0*M]

def f5_rplus(M):
    if M <= M_CRIT_5:
        return 1.0
    roots = np.roots(f5_Q_coeffs(M))
    real_ge_1 = [rt.real for rt in roots if abs(rt.imag) < 1e-10 and rt.real >= 1.0 - 1e-12]
    return float(max(real_ge_1))

def f5_pole(M):
    a2, a0 = f5_params(M)
    roots = np.roots([1.0, 0.0, 0.0, a2, 0.0, a0])
    pos_real = sorted([rt.real for rt in roots if abs(rt.imag) < 1e-10 and rt.real > 0])
    return float(pos_real[0]) if pos_real else None

def f5_TH(M):
    if M <= M_CRIT_5:
        return 0.0
    rp = f5_rplus(M)
    a2, a0 = f5_params(M)
    # P(rp) = 0 => f'(rp) = P'(rp) / D(rp), D(rp) = 2*M*rp^4
    Pp = 5.0*rp**4 - 8.0*M*rp**3 + 2.0*a2*rp
    D = 2.0*M*rp**4
    return Pp / (4.0 * math.pi * D)

def f5_kappa_minus(M):
    # Always identically 0 by construction
    return 0.0

def f5_dTH_dM(M, eps=1e-6):
    # Central finite difference (accurate away from M_crit)
    h = min(eps * max(M, 1.0), 0.1 * (M - M_CRIT_5))
    return (f5_TH(M + h) - f5_TH(M - h)) / (2.0 * h)

# --- Hayward (l = 1) ---
def h_horizons(M):
    if M < M_CRIT_H:
        return None, None
    if M == M_CRIT_H:
        return R_CRIT_H, R_CRIT_H
    roots = np.roots([1.0, -2.0*M, 0.0, 2.0*M])
    pos_real = sorted([rt.real for rt in roots if abs(rt.imag) < 1e-10 and rt.real > 0])
    return float(pos_real[-1]), float(pos_real[0])

def h_TH(M):
    if M <= M_CRIT_H:
        return 0.0
    rp, _ = h_horizons(M)
    Pp = 3.0*rp**2 - 4.0*M*rp
    D = 2.0*M*rp**2
    return Pp / (4.0 * math.pi * D)

def h_kappa_minus(M):
    if M <= M_CRIT_H:
        return 0.0
    _, rm = h_horizons(M)
    Pp = 3.0*rm**2 - 4.0*M*rm
    D = 2.0*M*rm**2
    return Pp / (2.0 * D)

def h_dTH_dM(M, eps=1e-6):
    h = min(eps * max(M, 1.0), 0.1 * (M - M_CRIT_H))
    return (h_TH(M + h) - h_TH(M - h)) / (2.0 * h)

# --- Schwarzschild ---
def s_TH(M):
    return 1.0 / (8.0 * math.pi * M)

def s_rplus(M):
    return 2.0 * M


# ==============================================================================
# PART 1 & 2: Horizons, T_H, T_{H,max}, M_peak, S_1st vs S_BH, C_V
# ==============================================================================
def thermo_analysis():
    print("\n=== PART 1: HORIZONS, HAWKING TEMPERATURE & EXTREMAL LIMITS ===")

    # Find M_peak and T_{H,max}
    res5 = optimize.minimize_scalar(lambda M: -f5_TH(M), bounds=(M_CRIT_5 + 1e-6, 10.0), method='bounded',
                                    options={'xatol': 1e-12})
    M_peak_5 = res5.x
    T_max_5 = -res5.fun
    rp_peak_5 = f5_rplus(M_peak_5)

    resH = optimize.minimize_scalar(lambda M: -h_TH(M), bounds=(M_CRIT_H + 1e-6, 10.0), method='bounded',
                                    options={'xatol': 1e-12})
    M_peak_H = resH.x
    T_max_H = -resH.fun
    rp_peak_H, rm_peak_H = h_horizons(M_peak_H)

    print(f"F_5 (inner-extremal, r_- = l):")
    print(f"  M_crit / l = {M_CRIT_5:.10f} (= 15/16), r_crit / l = 1.0000000000")
    print(f"  r_pole(M_crit) / l = {f5_pole(M_CRIT_5):.10f} (singularity inside r_-!)")
    print(f"  M_peak / l = {M_peak_5:.10f}, r_+(M_peak) / l = {rp_peak_5:.10f}")
    print(f"  T_{{H,max}} * l = {T_max_5:.10f}")
    print(f"  1 / (8*pi*M_peak) = {1.0/(8*math.pi*M_peak_5):.10f} (ratio T_max / T_S(M_peak) = {T_max_5/(1/(8*math.pi*M_peak_5)):.6f})")

    print(f"\nHayward (l = 1):")
    print(f"  M_crit / l = {M_CRIT_H:.10f} (= 3*sqrt(3)/4), r_crit / l = {R_CRIT_H:.10f} (= sqrt(3))")
    print(f"  M_peak / l = {M_peak_H:.10f}, r_+(M_peak) / l = {rp_peak_H:.10f}, r_-(M_peak) / l = {rm_peak_H:.10f}")
    print(f"  T_{{H,max}} * l = {T_max_H:.10f}")
    print(f"  1 / (8*pi*M_peak) = {1.0/(8*math.pi*M_peak_H):.10f} (ratio T_max / T_S(M_peak) = {T_max_H/(1/(8*math.pi*M_peak_H)):.6f})")

    # Print sample table of horizons & temperatures
    Ms = [0.95, 1.0, 1.1, 1.25, 1.35, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]
    print("\n--- Horizons, Temperatures, Specific Heat Table (l = 1) ---")
    print(f"{'M/l':>6} | {'r+(F5)':>8} {'r_pole':>8} {'TH(F5)':>10} {'CV(F5)':>11} | {'r+(H)':>8} {'r-(H)':>8} {'TH(H)':>10} {'CV(H)':>11} | {'TH(S)':>10} {'CV(S)':>11}")
    table_rows = []
    for M in Ms:
        rp5 = f5_rplus(M)
        pole5 = f5_pole(M)
        th5 = f5_TH(M)
        dth5 = f5_dTH_dM(M)
        cv5 = 1.0 / dth5 if abs(dth5) > 1e-14 else float('inf')

        if M > M_CRIT_H:
            rpH, rmH = h_horizons(M)
            thH = h_TH(M)
            dthH = h_dTH_dM(M)
            cvH = 1.0 / dthH if abs(dthH) > 1e-14 else float('inf')
        else:
            rpH = rmH = thH = cvH = float('nan')

        thS = s_TH(M)
        cvS = -8.0 * math.pi * M**2

        print(f"{M:6.2f} | {rp5:8.5f} {pole5:8.5f} {th5:10.6f} {cv5:11.3f} | "
              f"{rpH:8.5f} {rmH:8.5f} {thH:10.6f} {cvH:11.3f} | {thS:10.6f} {cvS:11.3f}")
        table_rows.append({
            "M": M, "rp5": rp5, "pole5": pole5, "th5": th5, "cv5": cv5,
            "rpH": None if math.isnan(rpH) else rpH,
            "rmH": None if math.isnan(rmH) else rmH,
            "thH": None if math.isnan(thH) else thH,
            "cvH": None if math.isnan(cvH) else cvH,
            "thS": thS, "cvS": cvS,
        })

    # === PART 2: First-law Entropy S_1st vs Bekenstein-Hawking S_BH ===
    print("\n=== PART 2: FIRST-LAW ENTROPY S_1st VS BEKENSTEIN-HAWKING S_BH ===")

    # Exact note:
    # For Hayward: T_H ~ c_H * (M - M_crit)^(1/2) => S_1st(M) = int_{M_crit}^M dM'/T_H(M') CONVERGES!
    # For F_5:     T_H ~ c_5 * (M - M_crit)^2     => S_1st(M) = int_{M_crit}^M dM'/T_H(M') DIVERGES as 1/(M - M_crit)!
    # We compute:
    #   (a) Hayward: exact S_1st(M) from M_crit^H to M (using substitution M' = M_crit + u^2 to remove integrable sqrt singularity)
    #   (b) F_5:     S_1st(M; eps) from M_crit^5 + eps to M (showing exact 1/eps divergence!)
    #                AND differential deviation dS_1st/dM - dS_BH/dM = 1/T_H - 2*pi*r_+(dr_+/dM)
    def h_S1st(M):
        u_max = math.sqrt(M - M_CRIT_H)
        val, _ = integrate.quad(lambda u: 2.0 * u / h_TH(M_CRIT_H + u**2), 0.0, u_max,
                                epsabs=1e-10, epsrel=1e-10, limit=200)
        return val

    def f5_S1st_from(M_low, M_high):
        val, _ = integrate.quad(lambda m: 1.0 / f5_TH(m), M_low, M_high,
                                epsabs=1e-9, epsrel=1e-9, limit=200)
        return val

    # Test F_5 divergence as eps -> 0 (fixing M_high = 2.0)
    print("\nF_5 First-Law Entropy IR Divergence at M_crit (M_high = 2.0 l):")
    # Leading coeff: T_H ~ (24/(5*pi)) * dM^2  -> integral ~ (5*pi/24) / eps
    c5_lead = 1.0 / (24.0 / (5.0 * math.pi)) # check exact coeff from symbolic output
    for eps in [1e-1, 1e-2, 1e-3, 1e-4]:
        s_val = f5_S1st_from(M_CRIT_5 + eps, 2.0)
        print(f"  eps = {eps:.0e}: S_1st(M_c+eps -> 2) = {s_val:12.4f},  eps * S_1st = {eps*s_val:.6f}")

    # Compare S_1st (anchored at M_ref = 10.0) and S_BH at M = 10.0, and check Delta S / S_BH
    print("\nFirst-Law Entropy S_1st vs Bekenstein-Hawking S_BH = pi*r_+^2:")
    print("  (For F_5, anchored with S_1st(M_0) = S_BH(M_0) at M_0 = 10 l; for Hayward, integrated from M_crit^H.)")
    S_BH_5_10 = math.pi * f5_rplus(10.0)**2
    print(f"{'M/l':>6} | {'S_BH(F5)':>10} {'S_1st(F5)*':>11} {'dS/S_BH(F5)':>12} | {'S_BH(H)':>10} {'S_1st(H)':>10} {'dS/S_BH(H)':>12} | {'S_BH(S)':>10}")
    entropy_rows = []
    for M in [1.0, 1.1, 1.35, 1.5, 2.0, 3.0, 5.0, 10.0]:
        sbh5 = math.pi * f5_rplus(M)**2
        s1_5 = S_BH_5_10 - f5_S1st_from(M, 10.0)
        ds_frac_5 = (s1_5 - sbh5) / sbh5

        if M > M_CRIT_H:
            rpH, _ = h_horizons(M)
            sbhH = math.pi * rpH**2
            s1_H = h_S1st(M)
            ds_frac_H = (s1_H - sbhH) / sbhH
        else:
            sbhH = s1_H = ds_frac_H = float('nan')

        sbhS = 4.0 * math.pi * M**2
        print(f"{M:6.2f} | {sbh5:10.4f} {s1_5:11.4f} {ds_frac_5:+12.6f} | "
              f"{sbhH:10.4f} {s1_H:10.4f} {ds_frac_H:+12.6f} | {sbhS:10.4f}")
        entropy_rows.append({
            "M": M, "sbh5": sbh5, "s1_5_anchored10": s1_5, "ds_frac_5": ds_frac_5,
            "sbhH": None if math.isnan(sbhH) else sbhH,
            "s1_H": None if math.isnan(s1_H) else s1_H,
            "ds_frac_H": None if math.isnan(ds_frac_H) else ds_frac_H,
            "sbhS": sbhS,
        })

    # Large-M check: difference S_1st(10) - S_1st(2) vs S_BH(10) - S_BH(2)
    dS1_5 = f5_S1st_from(2.0, 10.0)
    dSBH_5 = math.pi * (f5_rplus(10.0)**2 - f5_rplus(2.0)**2)
    dS1_H = h_S1st(10.0) - h_S1st(2.0)
    dSBH_H = math.pi * (h_horizons(10.0)[0]**2 - h_horizons(2.0)[0]**2)
    print(f"\nFinite-interval entropy test [M=2 -> M=10]:")
    print(f"  F_5:     Delta S_1st = {dS1_5:.6f}, Delta S_BH = {dSBH_5:.6f}, diff = {dS1_5 - dSBH_5:+.6f} ({(dS1_5-dSBH_5)/dSBH_5:+.4%})")
    print(f"  Hayward: Delta S_1st = {dS1_H:.6f}, Delta S_BH = {dSBH_H:.6f}, diff = {dS1_H - dSBH_H:+.6f} ({(dS1_H-dSBH_H)/dSBH_H:+.4%})")

    # Also compute Hayward entropy offset at M_crit: S_1st(M_crit) = 0, S_BH(M_crit) = pi*3 = 9.424778
    print(f"  Hayward S_BH(M_crit) = {math.pi * R_CRIT_H**2:.6f}, whereas S_1st(M_crit) = 0.")

    # Check entropy consistency with exact logarithmic / power-law form for Hayward at large M:
    # For Hayward, S_1st(M) = pi*r_+^2 + const*ln(r_+) + ...; check S_1st(10) - S_BH(10)
    print(f"  Hayward S_1st(10) - S_BH(10) = {h_S1st(10.0) - math.pi*h_horizons(10.0)[0]**2:+.6f}")
    print(f"  Hayward S_1st(5)  - S_BH(5)  = {h_S1st(5.0)  - math.pi*h_horizons(5.0)[0]**2:+.6f}")

    return {
        "M_peak_5": M_peak_5, "T_max_5": T_max_5, "rp_peak_5": rp_peak_5,
        "M_peak_H": M_peak_H, "T_max_H": T_max_H, "rp_peak_H": rp_peak_H,
        "table_rows": table_rows,
        "entropy_rows": entropy_rows,
    }


# ==============================================================================
# PART 3: Stefan-Boltzmann Evaporation ODE & Page Time
# ==============================================================================
def evaporation_analysis(sym_info):
    print("\n=== PART 3: STEFAN-BOLTZMANN EVAPORATION ODE & PAGE TIME ===")
    # dM/dt = -sigma_eff * (4*pi*r_+^2) * T_H(M)^4, sigma_eff = pi^2 / 60

    def rate_5(M):
        rp = f5_rplus(M)
        T = f5_TH(M)
        return SIGMA_EFF * (4.0 * math.pi * rp**2) * T**4

    def rate_H(M):
        rp, _ = h_horizons(M)
        T = h_TH(M)
        return SIGMA_EFF * (4.0 * math.pi * rp**2) * T**4

    def rate_S(M):
        return SIGMA_EFF * (16.0 * math.pi * M**2) * (1.0 / (8.0 * math.pi * M))**4

    # Exact Schwarzschild lifetime from M_0:
    # dM/dt = -1 / (15360 * pi * M^2) => t_evap = 5120 * pi * M_0^3
    M0 = 10.0
    t_evap_S_exact = 5120.0 * math.pi * M0**3
    t_evap_S_num, _ = integrate.quad(lambda M: 1.0 / rate_S(M), 0.0, M0)
    print(f"Schwarzschild from M_0 = {M0} l:")
    print(f"  Exact rate coefficient: 1/(15360*pi*M^2), verify SIGMA_EFF*16*pi/(8*pi)^4 = {SIGMA_EFF*16*math.pi/(8*math.pi)**4:.12e} vs {1/(15360*math.pi):.12e}")
    print(f"  t_evap(S) exact = 5120*pi*M_0^3 = {t_evap_S_exact:.4e} l  (num: {t_evap_S_num:.4e} l)")

    # Time to reach M_crit + eps from M_0 = 10.0
    print(f"\nEvaporation time t(M_0={M0} -> M_crit + eps) [in units of l]:")
    print(f"{'eps/l':>8} | {'t(F_5)':>14} {'t(Hayward)':>14} | {'t(F_5)/t_S':>12} {'t(H)/t_S':>12}")
    eps_list = [1e-1, 1e-2, 1e-3, 1e-4]
    evap_rows = []
    for eps in eps_list:
        t5, _ = integrate.quad(lambda M: 1.0 / rate_5(M), M_CRIT_5 + eps, M0,
                               epsabs=1e-6, epsrel=1e-8, limit=300)
        tH, _ = integrate.quad(lambda M: 1.0 / rate_H(M), M_CRIT_H + eps, M0,
                               epsabs=1e-6, epsrel=1e-8, limit=300)
        print(f"{eps:8.0e} | {t5:14.4e} {tH:14.4e} | {t5/t_evap_S_exact:12.4e} {tH/t_evap_S_exact:12.4e}")
        evap_rows.append({"eps": eps, "t5": t5, "tH": tH})

    # Analytical late-time asymptotic scaling M(t) - M_crit ~ A * t^{-alpha}
    # For F_5: T_H ~ C5 * dM^2, r_+ -> 1
    #   rate ~ K5 * dM^8,  K5 = SIGMA_EFF * 4*pi * 1^2 * C5^4
    #   d(dM)/dt = -K5 * dM^8 => (1/7) dM^{-7} = K5 * t => dM(t) = (7*K5*t)^{-1/7}
    C5 = sym_info["TH5_lead_coeff"]
    K5 = SIGMA_EFF * 4.0 * math.pi * (1.0**2) * (C5**4)
    alpha_5 = 1.0 / 7.0
    A5 = (7.0 * K5)**(-1.0 / 7.0)

    # For Hayward: T_H ~ CH * dM^{1/2}, r_+ -> sqrt(3)
    #   rate ~ KH * dM^2, KH = SIGMA_EFF * 4*pi * 3 * CH^4
    #   d(dM)/dt = -KH * dM^2 => dM^{-1} = KH * t => dM(t) = (KH*t)^{-1}
    CH = sym_info["THH_lead_coeff"]
    KH = SIGMA_EFF * 4.0 * math.pi * (R_CRIT_H**2) * (CH**4)
    alpha_H = 1.0
    AH = KH**(-1.0)

    print("\nLate-time asymptotic scaling M(t) - M_crit ~ A * t^{-alpha}:")
    print(f"  F_5:     dM/dt ~ -{K5:.6e} * dM^8  =>  alpha = 1/7 = {alpha_5:.6f},  A = {A5:.6f}  (ETERNAL / t_evap = inf)")
    print(f"  Hayward: dM/dt ~ -{KH:.6e} * dM^2  =>  alpha = 1   = {alpha_H:.6f},  A = {AH:.6f}  (ETERNAL / t_evap = inf)")
    print(f"  Schwarz: dM/dt = -1/(15360*pi*M^2) =>  M(t) = (t_evap - t)^(1/3)/(5120*pi)^(1/3) (FINITE t_evap)")

    # Verify late-time scaling numerically using log-log slope of t(eps) vs eps
    eps_small = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
    t5_s = [integrate.quad(lambda M: 1.0 / rate_5(M), M_CRIT_5 + e, M0, epsrel=1e-8, limit=300)[0] for e in eps_small]
    tH_s = [integrate.quad(lambda M: 1.0 / rate_H(M), M_CRIT_H + e, M0, epsrel=1e-8, limit=300)[0] for e in eps_small]
    slope5 = np.polyfit(np.log(t5_s[-3:]), np.log(eps_small[-3:]), 1)[0]
    slopeH = np.polyfit(np.log(tH_s[-3:]), np.log(eps_small[-3:]), 1)[0]
    print(f"  Numerical verification (log-log slope d(ln eps)/d(ln t) over eps in [1e-4, 1e-3]):")
    print(f"    F_5:     -alpha_num = {slope5:.6f}  (exact -1/7 = {-1/7:.6f})")
    print(f"    Hayward: -alpha_num = {slopeH:.6f}  (exact -1.0 = {-1.0:.6f})")

    # Page time t_Page from M_0 = 10.0
    # Definition A (adiabatic area): S_rad = S_BH(M_0) - S_BH(M) = S_BH(M) => S_BH(M_Page) = 0.5 * S_BH(M_0)
    #   i.e., r_+(M_Page) = r_+(M_0) / sqrt(2)
    # Definition B (thermal 1-way blackbody emission with 4/3 factor):
    #   S_rad(M) = (4/3) * int_M^{M_0} dM' / T_H(M') = S_BH(M)
    print(f"\nPage Time t_Page (from M_0 = {M0} l):")

    # Schwarzschild Page times
    M_page_S_A = M0 / math.sqrt(2.0)
    t_page_S_A = 5120.0 * math.pi * (M0**3 - M_page_S_A**3)
    # Thermal 4/3: S_rad = (4/3) * 4*pi*(M0^2 - M^2) = 4*pi*M^2 => (7/3)*M^2 = (4/3)*M0^2 => M = sqrt(4/7)*M0
    M_page_S_B = math.sqrt(4.0 / 7.0) * M0
    t_page_S_B = 5120.0 * math.pi * (M0**3 - M_page_S_B**3)
    print(f"  Schwarzschild:")
    print(f"    Def A (S_BH(M0)-S_BH(M)=S_BH(M)): M_Page = {M_page_S_A:.4f} l, t_Page = {t_page_S_A:.4e} l ({t_page_S_A/t_evap_S_exact:.4f} t_evap^S)")
    print(f"    Def B (4/3 thermal S_rad=S_BH):   M_Page = {M_page_S_B:.4f} l, t_Page = {t_page_S_B:.4e} l ({t_page_S_B/t_evap_S_exact:.4f} t_evap^S)")

    # F_5 Page times
    SBH0_5 = math.pi * f5_rplus(M0)**2
    M_page_5_A = optimize.brentq(lambda M: math.pi * f5_rplus(M)**2 - 0.5 * SBH0_5, M_CRIT_5 + 1e-6, M0)
    t_page_5_A, _ = integrate.quad(lambda M: 1.0 / rate_5(M), M_page_5_A, M0, epsrel=1e-9, limit=200)

    def Srad_5_B(M):
        return (4.0/3.0) * integrate.quad(lambda m: 1.0 / f5_TH(m), M, M0, epsrel=1e-8, limit=200)[0]
    M_page_5_B = optimize.brentq(lambda M: Srad_5_B(M) - math.pi * f5_rplus(M)**2, M_CRIT_5 + 1e-3, M0)
    t_page_5_B, _ = integrate.quad(lambda M: 1.0 / rate_5(M), M_page_5_B, M0, epsrel=1e-9, limit=200)
    print(f"  F_5:")
    print(f"    Def A (S_BH(M0)-S_BH(M)=S_BH(M)): M_Page = {M_page_5_A:.4f} l, t_Page = {t_page_5_A:.4e} l ({t_page_5_A/t_evap_S_exact:.4f} t_evap^S)")
    print(f"    Def B (4/3 thermal S_rad=S_BH):   M_Page = {M_page_5_B:.4f} l, t_Page = {t_page_5_B:.4e} l ({t_page_5_B/t_evap_S_exact:.4f} t_evap^S)")

    # Hayward Page times
    SBH0_H = math.pi * h_horizons(M0)[0]**2
    M_page_H_A = optimize.brentq(lambda M: math.pi * h_horizons(M)[0]**2 - 0.5 * SBH0_H, M_CRIT_H + 1e-6, M0)
    t_page_H_A, _ = integrate.quad(lambda M: 1.0 / rate_H(M), M_page_H_A, M0, epsrel=1e-9, limit=200)

    def Srad_H_B(M):
        return (4.0/3.0) * integrate.quad(lambda m: 1.0 / h_TH(m), M, M0, epsrel=1e-8, limit=200)[0]
    M_page_H_B = optimize.brentq(lambda M: Srad_H_B(M) - math.pi * h_horizons(M)[0]**2, M_CRIT_H + 1e-3, M0)
    t_page_H_B, _ = integrate.quad(lambda M: 1.0 / rate_H(M), M_page_H_B, M0, epsrel=1e-9, limit=200)
    print(f"  Hayward:")
    print(f"    Def A (S_BH(M0)-S_BH(M)=S_BH(M)): M_Page = {M_page_H_A:.4f} l, t_Page = {t_page_H_A:.4e} l ({t_page_H_A/t_evap_S_exact:.4f} t_evap^S)")
    print(f"    Def B (4/3 thermal S_rad=S_BH):   M_Page = {M_page_H_B:.4f} l, t_Page = {t_page_H_B:.4e} l ({t_page_H_B/t_evap_S_exact:.4f} t_evap^S)")

    return {
        "t_evap_S_exact": t_evap_S_exact,
        "evap_rows": evap_rows,
        "K5": K5, "A5": A5, "alpha_5": alpha_5, "alpha_5_num": -slope5,
        "KH": KH, "AH": AH, "alpha_H": alpha_H, "alpha_H_num": -slopeH,
        "page_times": {
            "S": {"M_A": M_page_S_A, "t_A": t_page_S_A, "M_B": M_page_S_B, "t_B": t_page_S_B},
            "F5": {"M_A": M_page_5_A, "t_A": t_page_5_A, "M_B": M_page_5_B, "t_B": t_page_5_B},
            "H": {"M_A": M_page_H_A, "t_A": t_page_H_A, "M_B": M_page_H_B, "t_B": t_page_H_B},
        },
    }


if __name__ == "__main__":
    sym = symbolic_analysis()
    thermo = thermo_analysis()
    evap = evaporation_analysis(sym)

    out = {"symbolic": sym, "thermo": thermo, "evaporation": evap}
    with open("/working_dir/c_38b3f9e22fcd53f7/wave10b_f5_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results to /working_dir/c_38b3f9e22fcd53f7/wave10b_f5_results.json")
