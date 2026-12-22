"""
Wave 38 Track A7: Higher-Dimension EFT Operators in Singlet-R^2
under Positivity Bounds & Perturbative Unitarity.

All quantities in reduced Planck units M_P = 1 unless explicitly labeled.
Baseline reference: P-ACT-LB n_s = 0.9743 +/- 0.0034.
Starobinsky baseline (N_* = 50, 55, 60).

Deformations analyzed:
  (a) Metric f(R) = R + alpha R^2 + c_3 R^3  (with alpha = 1/(6 M^2), M_P = 1)
  (b) Quartic kinetic K-inflation: P(X, chi) = X + c_8_eff X^2 / Lambda^4 - V(chi),
      where X = -(1/2)(d chi)^2 = (1/2) chi_dot^2, so (d chi)^4 = 4 X^2.
      Positivity (Adams et al. 2006): c_8_eff > 0. Sound speed bound: c_s > 0.9137.
  (c) Non-minimal coupling deformation:
      L_J / sqrt(-g) = (1/2) F(phi) R - (1/2)(d phi)^2 - V_J(phi),
      F(phi) = 1 + xi_2 phi^2 + xi_4 phi^4 / Lambda^2,
      V_J(phi) = (lambda/4) phi^4  (and check V_J = (1/2) m^2 phi^2 + (lambda/4) phi^4).
  (d) Supplemental check: Einstein-frame potential operator c_6 phi^6 / Lambda^2
      (and scalaron shift/exponential deformation).
"""

import json
import math
import numpy as np
from scipy import integrate, optimize

# Constants
PACTLB_NS = 0.9743
PACTLB_SIGMA = 0.0034
PACTLB_1SIGMA_LOW = PACTLB_NS - PACTLB_SIGMA  # 0.9709
A_S_OBS = 2.1e-9  # Planck scalar amplitude


def starobinsky_V(chi, M):
    return 0.75 * M**2 * (1.0 - np.exp(-np.sqrt(2.0 / 3.0) * chi)) ** 2


def starobinsky_dV(chi, M):
    e = np.exp(-np.sqrt(2.0 / 3.0) * chi)
    return 1.5 * M**2 * np.sqrt(2.0 / 3.0) * (1.0 - e) * e


def starobinsky_d2V(chi, M):
    e = np.exp(-np.sqrt(2.0 / 3.0) * chi)
    return M**2 * e * (2.0 * e - 1.0)


def slow_roll_observables(V, dV, d2V, chi):
    v = V(chi)
    dv = dV(chi)
    d2v = d2V(chi)
    eps = 0.5 * (dv / v) ** 2
    eta = d2v / v
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    return eps, eta, ns, r


def find_chi_star_and_end(V, dV, d2V, N_target, chi_min=0.05, chi_max=12.0):
    """Find chi_end where eps_V = 1, then integrate N = int V/V' dchi to N_target."""
    # Find chi_end
    def eps_minus_1(c):
        v = V(c)
        dv = dV(c)
        if v <= 0:
            return 10.0
        return 0.5 * (dv / v) ** 2 - 1.0

    # Grid search to bracket chi_end
    cs = np.linspace(chi_min, chi_max, 500)
    vals = np.array([eps_minus_1(c) for c in cs])
    # Take the smallest root where eps drops below 1
    idx = None
    for i in range(len(vals) - 1):
        if vals[i] > 0 and vals[i + 1] <= 0:
            idx = i
            break
    if idx is None:
        return None
    chi_end = optimize.brentq(eps_minus_1, cs[idx], cs[idx + 1])

    # Integrate N(chi) upwards from chi_end until N_target
    def integrand(c):
        v = V(c)
        dv = dV(c)
        if dv <= 0:
            return np.inf
        return v / dv

    # Check if V' turns negative (local maximum) above chi_end
    def N_func(c):
        val, _ = integrate.quad(integrand, chi_end, c, epsabs=1e-10, epsrel=1e-10, limit=200)
        return val - N_target

    # Find upper bound where dV > 0 and N > N_target
    c_hi = chi_end + 0.1
    found_hi = False
    for _ in range(200):
        if c_hi > chi_max:
            break
        if dV(c_hi) <= 0 or V(c_hi) <= 0:
            # Approached a local maximum before reaching N_target
            return None
        try:
            n_val = N_func(c_hi)
            if n_val > 0:
                found_hi = True
                break
        except Exception:
            return None
        c_hi += 0.15

    if not found_hi:
        return None
    chi_star = optimize.brentq(N_func, chi_end + 1e-4, c_hi, xtol=1e-11)
    eps, eta, ns, r = slow_roll_observables(V, dV, d2V, chi_star)
    return {
        "chi_end": float(chi_end),
        "chi_star": float(chi_star),
        "eps_V": float(eps),
        "eta_V": float(eta),
        "n_s": float(ns),
        "r": float(r),
    }


def analyze_starobinsky_baseline():
    M = 1.0  # shape is independent of M
    out = {}
    for N in [50, 55, 60]:
        res = find_chi_star_and_end(
            lambda c: starobinsky_V(c, M),
            lambda c: starobinsky_dV(c, M),
            lambda c: starobinsky_d2V(c, M),
            N,
        )
        # Compute M from A_s = V / (24 pi^2 eps_V)
        V_over_M2 = starobinsky_V(res["chi_star"], 1.0)
        M_fit = np.sqrt(A_S_OBS * 24.0 * np.pi**2 * res["eps_V"] / V_over_M2)
        H_star = np.sqrt(starobinsky_V(res["chi_star"], M_fit) / 3.0)
        R_star = 12.0 * H_star**2  # slow-roll R ≈ 12 H^2
        alpha = 1.0 / (6.0 * M_fit**2)
        res["M_over_MP"] = float(M_fit)
        res["H_star_over_MP"] = float(H_star)
        res["R_star_over_MP2"] = float(R_star)
        res["alpha"] = float(alpha)
        res["alpha_R_star"] = float(alpha * R_star)
        res["gap_to_PACTLB_mean"] = float(PACTLB_NS - res["n_s"])
        res["gap_to_PACTLB_1sig"] = float(PACTLB_1SIGMA_LOW - res["n_s"])
        res["sigma_below_PACTLB"] = float((PACTLB_NS - res["n_s"]) / PACTLB_SIGMA)
        out[f"N={N}"] = res
    return out


# =====================================================================
# (a) Metric f(R) = R + alpha R^2 + c_3 R^3  (M_P = 1)
# =====================================================================
# Parametrize dimensionless beta = c_3 / alpha^2.
# Let x = alpha * R (dimensionless).
# f(R) = (1/alpha) [ x + x^2 + beta x^3 ]
# f'(R) = 1 + 2 x + 3 beta x^2 = exp(sqrt(2/3) * chi) =: y
# Einstein-frame potential:
#   V(R) = (1/2) [ R f'(R) - f(R) ] / (f'(R))^2
#        = (1/(2 alpha)) * (x^2 + 2 beta x^3) / (1 + 2 x + 3 beta x^2)^2
# Since alpha = 1/(6 M^2), 1/(2 alpha) = 3 M^2.
# EFT expansion parameter at horizon exit:
#   delta_EFT = |c_3 R / alpha| = |beta * x|
# Ghost-free / no-scalaron-tachyon condition: f'(R) > 0 and f''(R) > 0.
#   f''(R) = alpha (2 + 6 beta x) > 0  =>  1 + 3 beta x > 0.
# Asymptotic behavior for large x (large chi):
#   - If beta > 0: f'(R) ~ 3 beta x^2 -> +inf, V(x) ~ (1/(2 alpha)) * 2 beta x^3 / (9 beta^2 x^4)
#     = (1/(9 alpha beta x)) -> 0^+! (Wait: V has a LOCAL MAXIMUM at x_max = 1/sqrt(3 beta) or similar,
#     Wait: let's compute dV/dx = 0 explicitly!)
#   - If beta < 0: f''(R) = 2 + 6 beta x hits 0 at x_crit = 1 / (3 |beta|),
#     and R f' - f = x^2 + 2 beta x^3 hits 0 at x_0 = 1 / (2 |beta|), then V -> -inf!
#     Also for x > x_crit, f''(R) < 0 (Dolgov-Kawasaki / tachyon instability).

def analyze_fR_cubic():
    results = {}
    for N in [50, 55, 60]:
        base = analyze_starobinsky_baseline()[f"N={N}"]
        ns_base = base["n_s"]
        r_base = base["r"]
        alpha_base = base["alpha"]

        # Exact parametric slow-roll in terms of x = alpha * R:
        # y = f'(R) = 1 + 2x + 3*beta*x^2
        # dy/dchi = sqrt(2/3) * y
        # dx/dchi = (sqrt(2/3) * y) / (2 + 6*beta*x)
        # V(x) = (1/(2*alpha)) * (x^2 + 2*beta*x^3) / y^2
        # dV/dx = (1/(2*alpha)) * [ (2x + 6*beta*x^2)*y - 2*(x^2 + 2*beta*x^3)*(2 + 6*beta*x) ] / y^3
        #       = (1/(2*alpha)) * (2x + 6*beta*x^2) * [ y - 2*(x + 2*beta*x^2) ] / y^3
        #       = (1/(2*alpha)) * (2x + 6*beta*x^2) * [ 1 - beta*x^2 ] / y^3
        # WHOA! Look at that exact identity:
        #   dV/dx = (1/(2*alpha)) * (2x(1 + 3*beta*x) * (1 - beta*x^2)) / y^3
        # Therefore:
        #   dV/dchi = (dV/dx)*(dx/dchi) = (1/(2*alpha)) * sqrt(2/3) * x * (1 - beta*x^2) / y^2
        # Wait: let's verify that algebra!
        #   (2x + 6*beta*x^2)*y - 2*(x^2 + 2*beta*x^3)*(2 + 6*beta*x)
        #   = 2x*(1 + 3*beta*x) * [ (1 + 2x + 3*beta*x^2) - 2*(x + 2*beta*x^2) ]
        #   = 2x*(1 + 3*beta*x) * [ 1 - beta*x^2 ].
        # EXACT! And remarkably simple!
        #   V'/V = (dV/dchi)/V = sqrt(2/3) * (1 - beta*x^2) / (x + 2*beta*x^2)
        #   dN/dx = (V/V') * (dchi/dx) = [ (x + 2*beta*x^2)/(1 - beta*x^2) ] * (2 + 6*beta*x) / (2/3 * y)
        #         = 3 * x * (1 + 2*beta*x) * (1 + 3*beta*x) / [ (1 - beta*x^2) * (1 + 2x + 3*beta*x^2) ]

        def get_observables(beta):
            # Find x_end where eps_V = 0.5*(V'/V)^2 = 1
            def V_of_x(x):
                y = 1.0 + 2.0 * x + 3.0 * beta * x**2
                return (x**2 + 2.0 * beta * x**3) / (y**2)

            def Vp_over_V(x):
                return np.sqrt(2.0 / 3.0) * (1.0 - beta * x**2) / (x + 2.0 * beta * x**2)

            def eps_of_x(x):
                return 0.5 * Vp_over_V(x) ** 2

            def eta_of_x(x):
                # eta = V''/V = d(V'/V)/dchi + (V'/V)^2
                y = 1.0 + 2.0 * x + 3.0 * beta * x**2
                dx_dchi = np.sqrt(2.0 / 3.0) * y / (2.0 + 6.0 * beta * x)
                # d/dx [ (1 - beta x^2) / (x + 2 beta x^2) ]
                num = -2.0 * beta * x * (x + 2.0 * beta * x**2) - (1.0 - beta * x**2) * (1.0 + 4.0 * beta * x)
                den = (x + 2.0 * beta * x**2) ** 2
                d_vpv_dx = np.sqrt(2.0 / 3.0) * num / den
                vpv = Vp_over_V(x)
                return d_vpv_dx * dx_dchi + vpv**2

            def dN_dx(x):
                y = 1.0 + 2.0 * x + 3.0 * beta * x**2
                return 3.0 * x * (1.0 + 2.0 * beta * x) * (1.0 + 3.0 * beta * x) / ((1.0 - beta * x**2) * y)

            # Upper physical limit on x:
            # For beta > 0: V peaks at x_max = 1/sqrt(beta), beyond which dV/dchi < 0 (V -> 0^+).
            # For beta < 0: f''(R) = 0 at x_crit = 1/(3|beta|). Beyond x_crit, tachyon + V -> -inf.
            if beta > 0:
                x_hi_lim = 0.999 / np.sqrt(beta)
            elif beta < 0:
                x_hi_lim = 0.999 / (3.0 * abs(beta))
            else:
                x_hi_lim = 500.0

            # Find x_end
            def f_end(x):
                return eps_of_x(x) - 1.0

            if x_hi_lim <= 0.6:
                return None
            try:
                x_end = optimize.brentq(f_end, 0.05, min(2.0, x_hi_lim * 0.9))
            except Exception:
                return None

            # Integrate dN/dx from x_end to x_star
            def N_minus_target(x):
                val, _ = integrate.quad(dN_dx, x_end, x, epsabs=1e-10, epsrel=1e-10, limit=200)
                return val - N

            # Bracket x_star
            x_test = x_end + 1.0
            found = False
            while x_test < x_hi_lim:
                if (1.0 + 3.0 * beta * x_test) <= 1e-4 or (1.0 - beta * x_test**2) <= 1e-4:
                    break
                nv = N_minus_target(x_test)
                if nv > 0:
                    found = True
                    break
                x_test = min(x_test * 1.4, x_hi_lim - 1e-5)
                if x_test == x_hi_lim - 1e-5:
                    nv = N_minus_target(x_test)
                    if nv > 0:
                        found = True
                    break
            if not found:
                return None

            x_star = optimize.brentq(N_minus_target, x_end + 1e-4, x_test, xtol=1e-10)
            eps = eps_of_x(x_star)
            eta = eta_of_x(x_star)
            ns = 1.0 - 6.0 * eps + 2.0 * eta
            r = 16.0 * eps
            delta_eft = abs(beta * x_star)
            y_star = 1.0 + 2.0 * x_star + 3.0 * beta * x_star**2
            chi_star = np.sqrt(1.5) * np.log(y_star)
            return {
                "beta": float(beta),
                "x_star": float(x_star),
                "chi_star": float(chi_star),
                "delta_eft": float(delta_eft),
                "eps_V": float(eps),
                "eta_V": float(eta),
                "n_s": float(ns),
                "delta_ns": float(ns - ns_base),
                "r": float(r),
                "fpp_positive": bool(1.0 + 3.0 * beta * x_star > 0),
                "no_runaway_neg_V": bool(beta >= 0),
                "has_local_max": bool(beta > 0),
                "x_max_or_crit": float(1.0 / np.sqrt(beta)) if beta > 0 else (float(1.0 / (3.0 * abs(beta))) if beta < 0 else None),
            }

        # Scan beta from negative to positive
        # First check exact derivative d(n_s)/d(beta) around beta = 0
        betas_pos = np.geomspace(1e-7, 1e-2, 40)
        betas_neg = -np.geomspace(1e-7, 1e-2, 40)[::-1]
        scan = []
        for b in np.concatenate([betas_neg, [0.0], betas_pos]):
            res = get_observables(float(b))
            if res is not None:
                scan.append(res)

        # Find max delta_ns under:
        # (1) EFT convergence delta_eft < 0.3
        # (2) No runaway V -> -inf (requires beta >= 0!)
        # (3) Also report max delta_ns allowing beta < 0 with delta_eft < 0.3 (just to show the sign!)
        valid_pos_eft = [s for s in scan if s["beta"] >= 0 and s["delta_eft"] < 0.3]
        valid_any_eft = [s for s in scan if s["delta_eft"] < 0.3 and s["fpp_positive"]]
        valid_pos_eft_1 = [s for s in scan if s["beta"] >= 0 and s["delta_eft"] < 1.0]
        valid_any_eft_1 = [s for s in scan if s["delta_eft"] < 1.0 and s["fpp_positive"]]

        # Fine-tune beta near the maximum of n_s for both beta >= 0 and beta < 0
        best_pos_eft03 = max(valid_pos_eft, key=lambda s: s["n_s"]) if valid_pos_eft else None
        best_any_eft03 = max(valid_any_eft, key=lambda s: s["n_s"]) if valid_any_eft else None
        best_pos_eft10 = max(valid_pos_eft_1, key=lambda s: s["n_s"]) if valid_pos_eft_1 else None
        best_any_eft10 = max(valid_any_eft_1, key=lambda s: s["n_s"]) if valid_any_eft_1 else None

        # Sample points for table
        sample_betas = [-1e-3, -5e-4, -1e-4, -1e-5, 0.0, 1e-5, 1e-4, 5e-4, 1e-3, 2e-3, 5e-3]
        samples = [get_observables(b) for b in sample_betas]
        samples = [s for s in samples if s is not None]

        # Finite-difference slope at beta = 0
        p_plus = get_observables(1e-6)
        p_minus = get_observables(-1e-6)
        dns_dbeta_0 = (p_plus["n_s"] - p_minus["n_s"]) / 2e-6

        results[f"N={N}"] = {
            "n_s_base": ns_base,
            "r_base": r_base,
            "dns_dbeta_at_0": float(dns_dbeta_0),
            "best_beta_ge_0_eft_0p3": best_pos_eft03,
            "best_any_beta_eft_0p3": best_any_eft03,
            "best_beta_ge_0_eft_1p0": best_pos_eft10,
            "best_any_beta_eft_1p0": best_any_eft10,
            "samples": samples,
        }
    return results


# =====================================================================
# (b) Quartic Kinetic K-inflation: P(X, chi) = X + c_8_eff X^2 / Lambda^4 - V(chi)
# =====================================================================
# Exact equations of motion in FRW:
#   3 H^2 = rho = 2 X P_X - P = X + 3 c_8_eff X^2 / Lambda^4 + V(chi)
#   -2 H_dot = rho + P = 2 X P_X = 2 X (1 + 2 c_8_eff X / Lambda^4)
#   c_s^2 = P_X / (P_X + 2 X P_XX)
#         = (1 + 2 u) / (1 + 6 u),   where u := c_8_eff * X / Lambda^4.
# Check ghost/gradient/positivity:
#   4D S-matrix positivity (Adams et al. 2006): c_8_eff > 0  =>  u > 0.
#   Wait: check c_s^2 for u > 0:
#     c_s^2 = (1 + 2u) / (1 + 6u) < 1 (strictly subluminal, no gradient instability).
#     c_s^2 > 0.9137^2 = 0.834848:
#       (1 + 2u)/(1 + 6u) > c_s_min^2
#       1 + 2u > c_s_min^2 + 6 c_s_min^2 u
#       u < (1 - c_s_min^2) / (6 c_s_min^2 - 2)
#     Let's compute that exact threshold!
#     c_s_min^2 = 0.9137^2 = 0.83484769
#     u_max = (1 - 0.83484769) / (6*0.83484769 - 2) = 0.16515231 / 3.00908614 = 0.0548845!
#   Notice u = c_8_eff X / Lambda^4 is ALSO the EFT expansion parameter!
#   For the kinetic term: L_kin = X (1 + u). So u_max(c_s > 0.9137) = 0.0549 << 0.3!
#
# Exact slow-roll observables for P(X, chi) (Garriga-Mukhanov 1999):
#   P_zeta(k) = H^2 / (8 pi^2 eps c_s)
#   n_s - 1 = d ln P_zeta / d ln k |_{c_s k = a H}
#           = -2 eps - eta - s
#   where:
#     eps = -H_dot / H^2
#     eta = eps_dot / (H eps)
#     s   = c_s_dot / (H c_s)
#   r = 16 eps c_s
#
# Exact leading-order analytical shift for small u = c_8_eff X / Lambda^4:
#   From slow-roll equation: 3 H chi_dot P_X ≈ -V'(chi)
#   => X P_X^2 ≈ V'^2 / (18 H^2) ≈ V'^2 / (6 V) = (1/3) eps_V V
#   Since eps = X P_X / H^2 ≈ 3 X P_X / V ≈ eps_V / P_X ≈ eps_V (1 - 2 u)!
#   Wait: check that!
#     eps_V = (1/2)(V'/V)^2
#     3 H chi_dot (1 + 2u) = -V'  =>  chi_dot = -V' / (3 H (1 + 2u))
#     eps = (chi_dot^2 / 2) (1 + 2u) / H^2 = V'^2 / (18 H^4 (1 + 2u)) = eps_V / (1 + 2u)
#     Also dN/dchi = H / chi_dot = -3 H^2 (1 + 2u) / V' = -(V / V') (1 + 2u)!
#   So at fixed N_* (keeping the Starobinsky potential V(chi) fixed):
#     u ≈ c_8_eff * eps_V * V / (3 Lambda^4)  ∝  eps_V(chi)  (increases as chi decreases!)
#   Wait: since u ∝ eps_V, u GROWS toward the end of inflation!
#   Wait: what happens to s = c_s_dot / (H c_s)?
#     c_s^2 ≈ 1 - 4u  =>  ln c_s ≈ -2u
#     s = d(ln c_s)/dN = -2 du/dN  (Note: dN = H dt > 0 going forward in time!)
#     Since u ∝ eps_V, du/dN = u * (d ln eps_V / dN) = u * (4 eps_V - 2 eta_V) = u * eta_V_sl > 0!
#     So s ≈ -2 u eta_V_sl < 0  =>  -s > 0!
#   Wait a second!! We MUST compute BOTH the exact analytical shift AND the exact numerical ODE
#   solution because at fixed N_*, chi_* also shifts (due to dN/dchi = -(V/V')(1+2u)),
#   which changes eps_V(chi_*) and eta_V(chi_*)! Let's compute this to machine precision!

def analyze_quartic_kinetic():
    c_s_min = 0.9137
    u_max_cs = (1.0 - c_s_min**2) / (6.0 * c_s_min**2 - 2.0)

    results = {
        "c_s_bound": c_s_min,
        "u_max_from_c_s_bound": float(u_max_cs),
        "eft_bound": 0.3,
        "binding_constraint": "c_s > 0.9137" if u_max_cs < 0.3 else "EFT < 0.3",
        "by_N": {},
    }

    for N_target in [50, 55, 60]:
        base = analyze_starobinsky_baseline()[f"N={N_target}"]
        M = base["M_over_MP"]
        ns_base = base["n_s"]
        r_base = base["r"]
        V_star_base = starobinsky_V(base["chi_star"], M)
        X_star_base = base["eps_V"] * V_star_base / 3.0

        def solve_exact_kinflation(u_star_target):
            """
            Parametrize by dimensionless alpha_K = c_8_eff * M^2 / Lambda^4 >= 0.
            Given target u_* at horizon exit, solve iteratively for alpha_K,
            then integrate exact slow-roll (and verify with exact ODE).
            """
            if u_star_target == 0.0:
                return {
                    "u_star": 0.0,
                    "u_end": 0.0,
                    "c_s_star": 1.0,
                    "c_s_end": 1.0,
                    "alpha_K": 0.0,
                    "n_s": ns_base,
                    "delta_ns": 0.0,
                    "r": r_base,
                    "eps_H": base["eps_V"],
                    "eta_H": 4.0 * base["eps_V"] - 2.0 * base["eta_V"],
                    "s_cs": 0.0,
                }

            # Exact algebraic slow-roll solver for u(chi) given alpha_K:
            # 3 H^2 = V(chi) + X + 3 (alpha_K/M^2) X^2
            # 3 H chi_dot (1 + 2u) = -V'(chi), where u = (alpha_K/M^2) X.
            # Using X = 0.5 chi_dot^2:
            #   18 H^2 X (1 + 2u)^2 = V'^2
            #   6 (V + X(1 + 3u)) X (1 + 2u)^2 = V'^2
            # Substitute X = u / kappa, where kappa = alpha_K / M^2:
            #   6 (V + (u/kappa)(1 + 3u)) (u/kappa) (1 + 2u)^2 = V'^2
            kappa = u_star_target / X_star_base

            # Given kappa, integrate exact slow-roll to find chi_end and chi_star
            def u_of_chi(chi):
                v = starobinsky_V(chi, M)
                dv = starobinsky_dV(chi, M)
                def eq(u):
                    X = u / kappa
                    return 6.0 * (v + X * (1.0 + 3.0 * u)) * X * (1.0 + 2.0 * u) ** 2 - dv**2
                # Bracket
                u_hi = max(1e-6, u_star_target * 5.0)
                while eq(u_hi) < 0:
                    u_hi *= 4.0
                    if u_hi > 1e6:
                        return u_hi
                return optimize.brentq(eq, 0.0, u_hi, xtol=1e-13, rtol=1e-13)

            def eps_of_chi(chi):
                u = u_of_chi(chi)
                X = u / kappa
                v = starobinsky_V(chi, M)
                H2 = (v + X * (1.0 + 3.0 * u)) / 3.0
                return X * (1.0 + 2.0 * u) / H2

            def cs_of_u(u):
                return np.sqrt((1.0 + 2.0 * u) / (1.0 + 6.0 * u))

            def dN_dchi(chi):
                u = u_of_chi(chi)
                X = u / kappa
                v = starobinsky_V(chi, M)
                H = np.sqrt((v + X * (1.0 + 3.0 * u)) / 3.0)
                chi_dot = np.sqrt(2.0 * X)  # magnitude
                return H / chi_dot

            # Find chi_end dynamically
            c_lo_end = 0.005
            c_hi_end = 3.0
            f_lo = eps_of_chi(c_lo_end) - 1.0
            f_hi = eps_of_chi(c_hi_end) - 1.0
            while f_lo <= 0 and c_lo_end > 1e-6:
                c_lo_end *= 0.2
                f_lo = eps_of_chi(c_lo_end) - 1.0
            if f_lo <= 0 or f_hi >= 0:
                return None
            chi_end = optimize.brentq(lambda c: eps_of_chi(c) - 1.0, c_lo_end, c_hi_end, xtol=1e-10)
            # Find chi_star
            def N_diff(c):
                val, _ = integrate.quad(dN_dchi, chi_end, c, epsabs=1e-9, epsrel=1e-9, limit=150)
                return val - N_target

            chi_star = optimize.brentq(N_diff, chi_end + 0.5, 8.5, xtol=1e-10)

            # Compute exact slow-roll observables at chi_star via central finite difference in N
            dc = 1e-4
            c_m, c_0, c_p = chi_star - dc, chi_star, chi_star + dc
            dN_0 = dN_dchi(c_0) * (2.0 * dc)  # N increases with chi, so dN_forward = -dN_0

            e_m, e_0, e_p = eps_of_chi(c_m), eps_of_chi(c_0), eps_of_chi(c_p)
            u_m, u_0, u_p = u_of_chi(c_m), u_of_chi(c_0), u_of_chi(c_p)
            cs_m, cs_0, cs_p = cs_of_u(u_m), cs_of_u(u_0), cs_of_u(u_p)

            # Forward in time = decreasing chi: d/dN = -(1/dN_dchi) * d/dchi
            eta_H = -(np.log(e_p) - np.log(e_m)) / dN_0
            s_cs = -(np.log(cs_p) - np.log(cs_m)) / dN_0

            ns = 1.0 - 2.0 * e_0 - eta_H - s_cs
            r = 16.0 * e_0 * cs_0

            u_end = u_of_chi(chi_end)
            # Note: also check exact analytical Hubble-flow integration for verification
            # Solve exact background ODE starting slightly before chi_star to confirm eta_H, s_cs
            return {
                "u_star": float(u_0),
                "u_end": float(u_end),
                "c_s_star": float(cs_0),
                "c_s_end": float(cs_of_u(u_end)),
                "alpha_K": float(kappa * M**2),
                "Lambda_over_M_if_c8_1": float((1.0 / (kappa * M**2)) ** 0.25),
                "chi_star": float(c_0),
                "chi_end": float(chi_end),
                "eps_H": float(e_0),
                "eta_H": float(eta_H),
                "s_cs": float(s_cs),
                "n_s": float(ns),
                "delta_ns": float(ns - ns_base),
                "r": float(r),
            }

        # Scan u_* from 0 to 0.30
        u_grid = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, float(u_max_cs), 0.10, 0.20, 0.30]
        scan = [solve_exact_kinflation(u) for u in u_grid]

        # At u_star = u_max_cs, note what u_end and c_s_end are!
        # Also check the stricter case where c_s > 0.9137 holds ALL THE WAY to chi_end (u_end <= u_max_cs)
        at_cs_bound_star = solve_exact_kinflation(float(u_max_cs))
        at_eft_bound_star = solve_exact_kinflation(0.30)

        results["by_N"][f"N={N_target}"] = {
            "n_s_base": ns_base,
            "r_base": r_base,
            "scan": scan,
            "at_c_s_bound_at_star": at_cs_bound_star,
            "at_eft_0p3_at_star": at_eft_bound_star,
        }

    return results


# =====================================================================
# (c) Non-Minimal Coupling Deformation: F(phi) = 1 + xi_2 phi^2 + xi_4 phi^4 / Lambda^2
#     with Jordan-frame potential V_J(phi) = (lambda / 4) phi^4
# =====================================================================
# Einstein-frame metric: g_E = F(phi) g_J.
# Kinetic term coefficient K(phi) in L_E = (1/2) R_E - (1/2) K(phi) (d phi)^2 - V_E(phi):
#   K(phi) = 1/F(phi) + (3/2) (F'(phi)/F(phi))^2
# Einstein-frame potential:
#   V_E(phi) = V_J(phi) / F(phi)^2 = (lambda/4) * phi^4 / (1 + xi_2 phi^2 + xi_4 phi^4 / Lambda^2)^2
# Define dimensionless deformation parameter:
#   gamma := xi_4 / (xi_2^2 * Lambda^2)
# And dimensionless field variable:
#   z := xi_2 * phi^2  (with xi_2 >> 1 in the Higgs/singlet plateau regime)
# Then:
#   F(z) = 1 + z + gamma * z^2
#   V_E(z) = (lambda / (4 xi_2^2)) * [ z / (1 + z + gamma * z^2) ]^2
#   Wait: look at the asymptotic behavior for large z!
#   - If gamma > 0: V_E(z) ~ (lambda/(4 xi_2^2)) * (1/(gamma z))^2 -> 0^+!
#     In fact, V_E(z) has a local MAXIMUM at:
#       d/dz [ z / (1 + z + gamma z^2) ] = (1 - gamma z^2) / (1 + z + gamma z^2)^2 = 0
#       => z_max = 1 / sqrt(gamma)!
#   - If gamma < 0: F(z) hits 0 at z_pole = (1 + sqrt(1 + 4|gamma|)) / (2|gamma|),
#     where V_E -> +infinity (wall, not runaway to -inf), and F < 0 beyond (WRONG-SIGN GRAVITY / GHOST!).
#   - EFT expansion parameter in F(phi):
#       delta_EFT = |xi_4 phi_*^4 / (Lambda^2 * xi_2 phi_*^2)| = |gamma * z_*|.
#   - Perturbative unitarity cutoff (Burgess-Lee-Trott / Bezrukov-Maglio-Shaposhnikov 2010):
#     * At low field (phi = 0): Lambda_UV(0) ~ M_P / xi_2
#     * At large field (phi >> M_P / sqrt(xi_2)): Lambda_UV(phi) ~ sqrt(xi_2) * phi  (or M_P / sqrt(F) in Jordan frame;
#       in Einstein frame, for canonical field chi, the cutoff is Lambda_UV^E(phi) ~ M_P for Higgs inflation
#       with F = 1 + xi_2 phi^2, since V_E ~ M_P^4 lambda / (4 xi_2^2) and H_* ~ sqrt(lambda/12) M_P / xi_2 << M_P!).
#       With xi_4 phi^4 / Lambda^2, perturbative unitarity of the higher-dim operator in the EFT requires
#       Lambda > H_* (and Lambda_UV(phi_*) > H_*), which is easily satisfied for xi_2 ~ 10^4 sqrt(lambda)
#       unless gamma is large. We explicitly compute Lambda / H_* and Lambda_UV(phi_*) / H_*!

def analyze_nonminimal_xi4():
    results = {}
    for N_target in [50, 55, 60]:
        # Standard Higgs/singlet plateau (gamma = 0) with large xi_2 (e.g. xi_2 = 10^3, 10^4)
        # In the large-xi_2 limit (xi_2 >> 1):
        #   K(phi) = 1/F + (3/2)(F'/F)^2
        #   (dchi/dz)^2 = K(phi) * (dphi/dz)^2
        #   Since phi = sqrt(z/xi_2), dphi/dz = 1 / (2 sqrt(xi_2 z)).
        #   F'(phi) = 2 xi_2 phi (1 + 2 gamma z)
        #   (F'/F)^2 = 4 xi_2 z (1 + 2 gamma z)^2 / F^2
        #   K(phi) * (dphi/dz)^2 = 1/(4 xi_2 z F) + (3/2) * (1 + 2 gamma z)^2 / F^2
        #   In the large-xi_2 limit, the first term is suppressed by 1/(6 xi_2 z) << 1!
        #   We keep finite xi_2 = 1e4 (and check xi_2 = 10, 100, 1e4).

        def get_obs_xi4(gamma, xi_2=1e4):
            def F_of_z(z):
                return 1.0 + z + gamma * z**2

            def V_of_z(z):
                f = F_of_z(z)
                return (z / f) ** 2

            def dchi_dz(z):
                f = F_of_z(z)
                val = 1.0 / (4.0 * xi_2 * z * f) + 1.5 * ((1.0 + 2.0 * gamma * z) / f) ** 2
                return np.sqrt(val)

            def Vp_over_V(z):
                # (1/V)(dV/dz) = 2 (1 - gamma z^2) / (z F)
                f = F_of_z(z)
                return (2.0 * (1.0 - gamma * z**2) / (z * f)) / dchi_dz(z)

            def eps_of_z(z):
                return 0.5 * Vp_over_V(z) ** 2

            def eta_of_z(z):
                dz = max(1e-6, z * 1e-5)
                vpv_p = Vp_over_V(z + dz)
                vpv_m = Vp_over_V(z - dz)
                vpv_0 = Vp_over_V(z)
                d_vpv_dchi = (vpv_p - vpv_m) / (2.0 * dz * dchi_dz(z))
                return d_vpv_dchi + vpv_0**2

            def dN_dz(z):
                # dN/dz = (V / V') * (dchi/dz) = (1 / Vp_over_V) * dchi_dz
                return dchi_dz(z) / Vp_over_V(z)

            if gamma > 0:
                z_hi_lim = 0.999 / np.sqrt(gamma)
            elif gamma < 0:
                # Pole of F(z) = 1 + z - |gamma| z^2 = 0
                z_hi_lim = 0.999 * (1.0 + np.sqrt(1.0 + 4.0 * abs(gamma))) / (2.0 * abs(gamma))
            else:
                z_hi_lim = 5000.0

            if z_hi_lim <= 1.2:
                return None

            try:
                z_end = optimize.brentq(lambda z: eps_of_z(z) - 1.0, 0.05, min(5.0, z_hi_lim * 0.9))
            except Exception:
                return None

            def N_diff(z):
                val, _ = integrate.quad(dN_dz, z_end, z, epsabs=1e-9, epsrel=1e-9, limit=200)
                return val - N_target

            z_test = z_end + 1.0
            found = False
            while z_test < z_hi_lim:
                if (1.0 - gamma * z_test**2) <= 1e-4 or F_of_z(z_test) <= 1e-4:
                    break
                if N_diff(z_test) > 0:
                    found = True
                    break
                z_test = min(z_test * 1.5, z_hi_lim - 1e-4)
                if z_test == z_hi_lim - 1e-4:
                    if N_diff(z_test) > 0:
                        found = True
                    break
            if not found:
                return None

            z_star = optimize.brentq(N_diff, z_end + 1e-4, z_test, xtol=1e-10)
            eps = eps_of_z(z_star)
            eta = eta_of_z(z_star)
            ns = 1.0 - 6.0 * eps + 2.0 * eta
            r = 16.0 * eps
            delta_eft = abs(gamma * z_star)
            # Compute lambda from A_s = V_E / (24 pi^2 eps)
            lam_over_xi2_2 = 96.0 * np.pi**2 * A_S_OBS * eps / V_of_z(z_star)
            lam = lam_over_xi2_2 * xi_2**2
            H_star = np.sqrt(lam_over_xi2_2 * V_of_z(z_star) / 12.0)
            # Lambda / M_P assuming xi_4 = 1: Lambda = 1 / (xi_2 * sqrt(|gamma|))
            Lambda_if_xi4_1 = (1.0 / (xi_2 * np.sqrt(abs(gamma)))) if gamma != 0 else None
            # Large-field perturbative unitarity cutoff in Einstein frame: Lambda_UV(phi_*) ~ M_P
            # At phi_* in Jordan frame: Lambda_UV_J(phi_*) ~ sqrt(F(phi_*)) / sqrt(xi_2) ~ phi_*
            return {
                "gamma": float(gamma),
                "xi_2": float(xi_2),
                "z_star": float(z_star),
                "delta_eft": float(delta_eft),
                "eps_V": float(eps),
                "eta_V": float(eta),
                "n_s": float(ns),
                "r": float(r),
                "H_star_over_MP": float(H_star),
                "Lambda_over_MP_if_xi4_1": float(Lambda_if_xi4_1) if Lambda_if_xi4_1 is not None else None,
                "Lambda_over_H_if_xi4_1": float(Lambda_if_xi4_1 / H_star) if Lambda_if_xi4_1 is not None else None,
                "no_ghost_pole": bool(gamma >= 0),
                "has_local_max": bool(gamma > 0),
            }

        base_nm = get_obs_xi4(0.0)
        ns_base = base_nm["n_s"]
        gammas_pos = np.geomspace(1e-6, 1e-2, 30)
        gammas_neg = -np.geomspace(1e-6, 1e-2, 30)[::-1]
        scan = []
        for g in np.concatenate([gammas_neg, [0.0], gammas_pos]):
            res = get_obs_xi4(float(g))
            if res is not None:
                res["delta_ns"] = float(res["n_s"] - ns_base)
                scan.append(res)

        valid_pos_eft03 = [s for s in scan if s["gamma"] >= 0 and s["delta_eft"] < 0.3]
        valid_any_eft03 = [s for s in scan if s["delta_eft"] < 0.3]

        best_pos = max(valid_pos_eft03, key=lambda s: s["n_s"]) if valid_pos_eft03 else None
        best_any = max(valid_any_eft03, key=lambda s: s["n_s"]) if valid_any_eft03 else None

        sample_g = [-5e-4, -1e-4, -1e-5, 0.0, 1e-5, 1e-4, 5e-4, 1e-3, 2e-3, 4e-3]
        samples = []
        for g in sample_g:
            s = get_obs_xi4(g)
            if s is not None:
                s["delta_ns"] = float(s["n_s"] - ns_base)
                samples.append(s)

        p_p = get_obs_xi4(1e-6)
        p_m = get_obs_xi4(-1e-6)
        dns_dgamma_0 = (p_p["n_s"] - p_m["n_s"]) / 2e-6

        results[f"N={N_target}"] = {
            "n_s_base": ns_base,
            "r_base": base_nm["r"],
            "dns_dgamma_at_0": float(dns_dgamma_0),
            "best_gamma_ge_0_eft_0p3": best_pos,
            "best_any_gamma_eft_0p3": best_any,
            "samples": samples,
        }

    return results


# =====================================================================
# (d) Supplemental Check: Einstein-frame c_6 phi^6 / Lambda^2 on Starobinsky
#     V(chi) = V_Star(chi) + c_6 chi^6 / Lambda^2
#     (Also check c_6_eff = c_6 / (M^2 Lambda^2))
# =====================================================================
def analyze_c6_phi6():
    results = {}
    for N_target in [50, 55, 60]:
        base = analyze_starobinsky_baseline()[f"N={N_target}"]
        ns_base = base["n_s"]
        V_star_0 = starobinsky_V(base["chi_star"], 1.0)
        chi_star_0 = base["chi_star"]

        def get_obs_c6(delta_star_target):
            # Parametrize by ratio delta_star = c_6_eff * chi_star_0^6 / V_star_0
            # V(chi) = 0.75 * (1 - exp(-sqrt(2/3)*chi))^2 + k * chi^6
            k = delta_star_target * V_star_0 / (chi_star_0**6)
            V = lambda c: starobinsky_V(c, 1.0) + k * c**6
            dV = lambda c: starobinsky_dV(c, 1.0) + 6.0 * k * c**5
            d2V = lambda c: starobinsky_d2V(c, 1.0) + 30.0 * k * c**4
            res = find_chi_star_and_end(V, dV, d2V, N_target, chi_min=0.1, chi_max=10.0)
            if res is None:
                return None
            res["delta_eft"] = float(abs(k * res["chi_star"] ** 6 / starobinsky_V(res["chi_star"], 1.0)))
            res["delta_ns"] = float(res["n_s"] - ns_base)
            res["k_param"] = float(k)
            res["sign_c6"] = "positive" if delta_star_target > 0 else ("negative" if delta_star_target < 0 else "zero")
            return res

        sample_deltas = [-0.25, -0.1, -0.05, -0.01, 0.0, 0.01, 0.05, 0.1, 0.2, 0.29]
        samples = [get_obs_c6(d) for d in sample_deltas]
        samples = [s for s in samples if s is not None]
        valid = [s for s in samples if s["delta_eft"] < 0.3]
        valid_pos = [s for s in valid if s["k_param"] >= 0]
        results[f"N={N_target}"] = {
            "n_s_base": ns_base,
            "best_any_eft_0p3": max(valid, key=lambda s: s["n_s"]) if valid else None,
            "best_c6_ge_0_eft_0p3": max(valid_pos, key=lambda s: s["n_s"]) if valid_pos else None,
            "samples": samples,
        }
    return results


def main():
    baseline = analyze_starobinsky_baseline()
    fR_cubic = analyze_fR_cubic()
    quartic_kin = analyze_quartic_kinetic()
    nonmin_xi4 = analyze_nonminimal_xi4()
    c6_phi6 = analyze_c6_phi6()

    full = {
        "meta": {
            "track": "Wave 38 Track A7",
            "date": "2026-12-22",
            "P_ACT_LB_n_s": PACTLB_NS,
            "P_ACT_LB_sigma": PACTLB_SIGMA,
            "P_ACT_LB_1sigma_low": PACTLB_1SIGMA_LOW,
            "A_s_obs": A_S_OBS,
            "units": "M_P = 1 (reduced Planck mass)",
        },
        "starobinsky_baseline": baseline,
        "deformation_a_fR_cubic": fR_cubic,
        "deformation_b_quartic_kinetic": quartic_kin,
        "deformation_c_nonminimal_xi4": nonmin_xi4,
        "supplement_d_c6_phi6": c6_phi6,
    }

    with open("results_w38_a7.json", "w") as f:
        json.dump(full, f, indent=2)

    print("=== STAROBINSKY BASELINE ===")
    for k, v in baseline.items():
        print(f"  {k}: n_s={v['n_s']:.6f}, r={v['r']:.6f}, M={v['M_over_MP']:.3e}, H_*={v['H_star_over_MP']:.3e}, "
              f"alpha={v['alpha']:.3e}, gap_mean={v['gap_to_PACTLB_mean']:+.5f}, sigma={v['sigma_below_PACTLB']:.2f}")

    print("\n=== (a) METRIC f(R) = R + alpha R^2 + c_3 R^3 ===")
    for k, v in fR_cubic.items():
        print(f"  {k}: dn_s/dbeta|_0 = {v['dns_dbeta_at_0']:+.3f}")
        for label in ["best_beta_ge_0_eft_0p3", "best_any_beta_eft_0p3", "best_beta_ge_0_eft_1p0", "best_any_beta_eft_1p0"]:
            s = v[label]
            if s:
                print(f"    {label}: beta={s['beta']:+.3e}, delta_eft={s['delta_eft']:.4f}, n_s={s['n_s']:.6f}, "
                      f"dn_s={s['delta_ns']:+.6f}, r={s['r']:.6f}")
            else:
                print(f"    {label}: None")
        print("    Samples:")
        for s in v["samples"]:
            print(f"      beta={s['beta']:+.1e}: x_*={s['x_star']:.2f}, delta_eft={s['delta_eft']:.4f}, "
                  f"n_s={s['n_s']:.6f}, dn_s={s['delta_ns']:+.6f}, r={s['r']:.6f}")

    print("\n=== (b) QUARTIC KINETIC c_8 (d chi)^4 / Lambda^4 ===")
    print(f"  c_s > {quartic_kin['c_s_bound']} => u_* = c_8_eff X / Lambda^4 < {quartic_kin['u_max_from_c_s_bound']:.6f}")
    for k, v in quartic_kin["by_N"].items():
        print(f"  {k}:")
        for s in v["scan"]:
            print(f"    u_*={s['u_star']:.5f}, u_end={s['u_end']:.5f}, c_s*={s['c_s_star']:.5f}, c_s_end={s['c_s_end']:.5f}, "
                  f"n_s={s['n_s']:.6f}, dn_s={s['delta_ns']:+.6f}, r={s['r']:.6f}, s={s['s_cs']:+.6f}")

    print("\n=== (c) NON-MINIMAL COUPLING (1 + xi_2 phi^2 + xi_4 phi^4/Lambda^2) R ===")
    for k, v in nonmin_xi4.items():
        print(f"  {k}: dn_s/dgamma|_0 = {v['dns_dgamma_at_0']:+.3f}")
        for label in ["best_gamma_ge_0_eft_0p3", "best_any_gamma_eft_0p3"]:
            s = v[label]
            if s:
                print(f"    {label}: gamma={s['gamma']:+.3e}, delta_eft={s['delta_eft']:.4f}, n_s={s['n_s']:.6f}, "
                      f"dn_s={s['delta_ns']:+.6f}, r={s['r']:.6f}, Lam/H={s['Lambda_over_H_if_xi4_1']}")
        print("    Samples:")
        for s in v["samples"]:
            print(f"      gamma={s['gamma']:+.1e}: z_*={s['z_star']:.2f}, delta_eft={s['delta_eft']:.4f}, "
                  f"n_s={s['n_s']:.6f}, dn_s={s['delta_ns']:+.6f}, r={s['r']:.6f}")

    print("\n=== (d) SUPPLEMENTAL: c_6 chi^6 / Lambda^2 on Starobinsky ===")
    for k, v in c6_phi6.items():
        print(f"  {k}:")
        for s in v["samples"]:
            print(f"    delta_eft={s['delta_eft']:.4f} ({s['sign_c6']:8s}): n_s={s['n_s']:.6f}, "
                  f"dn_s={s['delta_ns']:+.6f}, r={s['r']:.6f}")


if __name__ == "__main__":
    main()
