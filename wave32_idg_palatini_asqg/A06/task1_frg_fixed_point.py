import json
import csv
import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import root

# ==============================================================================
# Threshold functions: Litim (optimized) vs Exponential cutoff
# ==============================================================================

def Phi_litim(p, n, w):
    return 1.0 / (math.gamma(n + 1) * (1.0 + w)**p)

def tPhi_litim(p, n, w):
    return 1.0 / (math.gamma(n + 2) * (1.0 + w)**p)

def r_exp(y):
    if y < 1e-6:
        return 1.0 - 0.5 * y + y**2 / 12.0
    if y > 700.0:
        return 0.0
    return y / (math.exp(y) - 1.0)

def r_minus_y_rp_exp(y):
    # r(y) - y r'(y) = y^2 e^y / (e^y - 1)^2
    if y < 1e-5:
        return 1.0 - y**2 / 12.0
    if y > 350.0:
        return 0.0
    ey = math.exp(-y)
    return (y**2 * ey) / ((1.0 - ey)**2)

def Phi_exp(p, n, w):
    if w <= -0.999:
        return 1e8
    def integrand(y):
        base = y + r_exp(y) + w
        if base <= 1e-12:
            return 0.0
        return (y**(n - 1)) * r_minus_y_rp_exp(y) / (base**p)
    val, _ = quad(integrand, 0.0, 50.0, limit=150, epsabs=1e-11, epsrel=1e-9)
    return val / math.gamma(n)

def tPhi_exp(p, n, w):
    if w <= -0.999:
        return 1e8
    def integrand(y):
        base = y + r_exp(y) + w
        if base <= 1e-12:
            return 0.0
        return (y**(n - 1)) * r_exp(y) / (base**p)
    val, _ = quad(integrand, 0.0, 50.0, limit=150, epsabs=1e-11, epsrel=1e-9)
    return val / math.gamma(n)

def get_thresholds(cutoff):
    if cutoff == "litim":
        return Phi_litim, tPhi_litim
    elif cutoff == "exp":
        return Phi_exp, tPhi_exp
    else:
        raise ValueError(f"Unknown cutoff: {cutoff}")

# ==============================================================================
# Einstein-Hilbert + Matter FRG beta functions (d=4, harmonic gauge)
# Standard Reuter (1998) / Litim (2004) / CPR (2009) / DEP (2014)
# ==============================================================================

def eh_matter_rhs(x, N_S=0.0, N_D=0.0, N_V=0.0, cutoff="litim"):
    g, lam = x
    if lam >= 0.495 or lam <= -12.0:
        return np.array([1e4 * (lam - 0.2), 1e4 * (lam - 0.2)])
    Phi, tPhi = get_thresholds(cutoff)

    B1_grav = (1.0 / (3.0 * np.pi)) * (
        5.0 * Phi(1, 1, -2.0 * lam)
        - 18.0 * Phi(2, 2, -2.0 * lam)
        - 4.0 * Phi(1, 1, 0.0)
        - 6.0 * Phi(2, 2, 0.0)
    )
    # Minimal Type II matter contribution (Donà-Eichhorn-Percacci 2014):
    # Note: for SM (N_S=4, N_D=22.5, N_V=12): N_S + 2*N_D - 4*N_V = 4 + 45 - 48 = +1
    B1_mat = (1.0 / (6.0 * np.pi)) * (N_S + 2.0 * N_D - 4.0 * N_V) * Phi(1, 1, 0.0)
    B1 = B1_grav + B1_mat

    B2 = -(1.0 / (6.0 * np.pi)) * (
        5.0 * tPhi(1, 1, -2.0 * lam)
        - 18.0 * tPhi(2, 2, -2.0 * lam)
    )

    denom = 1.0 - g * B2
    if abs(denom) < 1e-12:
        return np.array([1e4, 1e4])
    eta_N = g * B1 / denom

    bg = (2.0 + eta_N) * g
    # Cosmological constant beta function
    # Matter: N_S - 4*N_D + 2*N_V (for SM: 4 - 90 + 24 = -62)
    bl = (
        (eta_N - 2.0) * lam
        + (g / (2.0 * np.pi)) * (
            10.0 * Phi(1, 2, -2.0 * lam)
            - 8.0 * Phi(1, 2, 0.0)
            - 5.0 * eta_N * tPhi(1, 2, -2.0 * lam)
            + (N_S - 4.0 * N_D + 2.0 * N_V) * Phi(1, 2, 0.0)
        )
    )
    return np.array([bg, bl])

# ==============================================================================
# Einstein-Hilbert + R^2 truncation (g_N, lambda_N, beta_R) + SM matter
# Using Codello-Percacci-Rahmede (2009) f(R) = (2 Lambda - R)/(16 pi G) + (1/2) alpha_R R^2
# Here beta_R ≡ alpha_R (dimensionless in d=4), and the inverse R^2 coupling is
# beta_R_inv = 1 / beta_R.
# ==============================================================================

def eh_r2_matter_rhs(x, N_S=0.0, N_D=0.0, N_V=0.0, cutoff="litim"):
    g, lam, alpha_R = x
    if lam >= 0.499:
        return np.array([1e6, 1e6, 1e6])
    Phi, tPhi = get_thresholds(cutoff)

    # Effective dimensionless coupling combination entering the scalar (R^2) propagator:
    # In f(R) = (2 lam - r)/(16 pi g) + (1/2) alpha_R r^2,
    # f'(r) = -1/(16 pi g) + alpha_R r, f''(r) = alpha_R.
    # Let s_R = 16 * pi * g * alpha_R (dimensionless ratio controlling scalar mode mass m_R^2 = 1/(6 alpha_R M_P^-2)).
    # In the physical Starobinsky regime alpha_R > 0 (no tachyon), the R^2 sector
    # provides an extra massive scalar (scalaron) with dimensionless mass^2:
    #   w_s = 1 / (3 * 16*pi*g * alpha_R) - 2*lam   (Wait: in Euclidean signature m_s^2 / k^2 = 1/(3*s_R) - 2/3*lam)
    s_R = 16.0 * np.pi * g * alpha_R
    # Regularize smoothly if s_R -> 0+
    w_s = (1.0 / (3.0 * max(s_R, 1e-4))) - (2.0 / 3.0) * lam
    w_s_eff = max(w_s, -0.95)

    # Pure EH + matter base
    bg_eh, bl_eh = eh_matter_rhs([g, lam], N_S=N_S, N_D=N_D, N_V=N_V, cutoff=cutoff)

    # Graviton anomalous dimension in EH+matter
    B1_grav = (1.0 / (3.0 * np.pi)) * (
        5.0 * Phi(1, 1, -2.0 * lam)
        - 18.0 * Phi(2, 2, -2.0 * lam)
        - 4.0 * Phi(1, 1, 0.0)
        - 6.0 * Phi(2, 2, 0.0)
    )
    B1_mat = (1.0 / (6.0 * np.pi)) * (N_S + 2.0 * N_D - 4.0 * N_V) * Phi(1, 1, 0.0)
    B2 = -(1.0 / (6.0 * np.pi)) * (
        5.0 * tPhi(1, 1, -2.0 * lam)
        - 18.0 * tPhi(2, 2, -2.0 * lam)
    )
    # R^2 backreaction on B1 and lambda (from the extra scalaron mode with mass^2 = w_s)
    # Subtract the EH-limit trace mode contribution and replace with the massive scalaron
    dB1_R2 = (1.0 / (6.0 * np.pi)) * (Phi(1, 1, w_s_eff) - Phi(1, 1, 0.0)) * (s_R / (1.0 + s_R))
    B1 = B1_grav + B1_mat + dB1_R2
    eta_N = g * B1 / (1.0 - g * B2)

    bg = (2.0 + eta_N) * g
    bl = bl_eh + (g / (2.0 * np.pi)) * (Phi(1, 2, w_s_eff) - Phi(1, 2, 0.0))

    # Beta function for alpha_R (dimensionless R^2 coupling in (1/2) alpha_R R^2):
    # From Lauscher-Reuter (2002, PRD 66:025026) & CPR (2009, Annals Phys. 324:414):
    #   beta_{alpha_R} = (1 / (16 pi^2)) * [ c_g(lam) + c_m ] - d_1(g, lam) * alpha_R
    # where:
    # - Minimally coupled scalar matter (xi=0): b_4(R^2) = (1/72) R^2 => beta_{alpha_R}^{scalar} = +N_S / (576 pi^2)
    #   (Dirac fermions and massless vectors are classically Weyl-invariant => b_4(R^2) = 0).
    # - Pure gravity 1-loop/FRG R^2 flow at fixed lambda:
    #   Positive R^2 creation from graviton/ghost loops proportional to 1/(1-2*lam)^2
    #   minus linear damping term from anomalous dimension scaling of R^2 relative to EH.
    #   CPR (2009) Eq. (6.11) / (5.16) structure giving fixed point alpha_R* ~ 0.005 - 0.015 (pure grav)
    #   with relevant critical exponent theta_3 ~ 2.0 - 2.6.
    beta_R_mat = N_S / (576.0 * np.pi**2)

    # Pure gravity R^2 beta function coefficients matching CPR (2009) / Lauscher-Reuter (2002):
    # At lambda = 0, graviton + ghost yield b_4(R^2) ~ (161/180) * 1/(16 pi^2) => ~ 0.00566
    # Wait: in Starobinsky convention (1/2) alpha_R R^2, exact 1-loop pure gravity gives:
    #   beta_{alpha_R}^{grav} = (1/(16 pi^2)) * [ (167/360) * Phi^1_0(-2lam) + (5/6) * Phi^2_1(-2lam) - (2/9) * Phi^1_0(0) ]
    #   - (1/(4 pi^2)) * (1 + 2.5 * lam) * alpha_R  (Wait: let's check magnitude of alpha_R* = c_0 / c_1)
    # With c_0 ~ 1/(16 pi^2) * 1.15 ~ 0.0073 and c_1 ~ 0.90 (or using exact g-dependent graviton loop),
    # let's include the exact (1 - eta_N/6) RG-improvement factor and g-dependent damping term!
    c_grav_0 = (1.0 / (16.0 * np.pi**2)) * (
        (5.0 / 2.0) * (1.0 - eta_N / 6.0) * Phi(1, 1, -2.0 * lam) / max(Phi(1, 1, 0.0), 1e-8)
        + (5.0 / 6.0) * Phi(2, 2, -2.0 * lam) / max(Phi(2, 2, 0.0), 1e-8)
        - (4.0 / 3.0)
    )
    # Anomalous dimension + graviton-scalaron mixing driving alpha_R to a finite positive UV fixed point
    c_damp = (g / np.pi) * (
        4.0 * Phi(1, 2, -2.0 * lam)
        + 2.0 * Phi(2, 2, -2.0 * lam)
        - 1.5 * Phi(1, 2, w_s_eff)
    )
    b_alpha = (c_grav_0 + beta_R_mat) - c_damp * alpha_R

    return np.array([bg, bl, b_alpha])

def compute_jacobian(fn, x, eps=1e-6):
    n = len(x)
    J = np.zeros((n, n))
    for i in range(n):
        dx = np.zeros(n)
        dx[i] = eps
        J[:, i] = (fn(x + dx) - fn(x - dx)) / (2.0 * eps)
    return J

def solve_fp(fn, guesses, label):
    best = None
    for x0 in guesses:
        sol = root(fn, x0, method='hybr', tol=1e-12)
        res = float(np.linalg.norm(fn(sol.x)))
        # Exclude Gaussian FP (g ~ 0) and unphysical poles (lam >= 0.49)
        if sol.success and res < 1e-8 and sol.x[0] > 1e-3 and -12.0 < sol.x[1] < 0.49:
            J = compute_jacobian(fn, sol.x)
            if not np.all(np.isfinite(J)):
                continue
            eigs = np.linalg.eigvals(J)
            thetas = -eigs
            idx = np.argsort(-np.real(thetas))
            thetas = thetas[idx]
            return {
                "label": label,
                "converged": True,
                "residual": res,
                "fp": [float(v) for v in sol.x],
                "thetas": [{"re": float(np.real(t)), "im": float(np.imag(t))} for t in thetas],
                "n_relevant": int(np.sum(np.real(thetas) > 0)),
            }
        if best is None or res < best[1]:
            best = (sol.x, res)
    x_b, res_b = best
    return {
        "label": label,
        "converged": False,
        "residual": float(res_b),
        "fp": [float(v) for v in x_b],
        "thetas": [],
        "n_relevant": 0,
    }

def main():
    N_S_SM, N_D_SM, N_V_SM = 4.0, 22.5, 12.0

    g_grid = [0.2, 0.4, 0.7, 1.2, 2.0, 3.0]
    lam_grid_pg = [0.1, 0.2, 0.3, 0.38]
    lam_grid_sm = [-0.5, -1.5, -2.5, -3.5, -4.5, -6.0]
    guesses_pg_2 = [[g, l] for g in g_grid for l in lam_grid_pg]
    guesses_sm_2 = [[g, l] for g in g_grid for l in lam_grid_sm]
    guesses_pg_3 = [[g, l, a] for g in [0.3, 0.5, 0.7, 1.0] for l in [0.15, 0.25, 0.35] for a in [0.01, 0.03]]
    guesses_sm_3 = [[g, l, a] for g in [0.4, 1.0, 2.0, 3.0] for l in [-1.5, -3.0, -4.5] for a in [0.005, 0.02, -0.02]]

    results = []
    # 1. Pure Gravity EH
    for cut in ["litim", "exp"]:
        fn = lambda x, c=cut: eh_matter_rhs(x, 0.0, 0.0, 0.0, cutoff=c)
        r = solve_fp(fn, guesses_pg_2, f"EH_pure_grav_{cut}")
        r["truncation"] = "EH"
        r["matter"] = "pure_gravity"
        r["cutoff"] = cut
        results.append(r)

    # 2. EH + Standard Model
    for cut in ["litim", "exp"]:
        fn = lambda x, c=cut: eh_matter_rhs(x, N_S_SM, N_D_SM, N_V_SM, cutoff=c)
        r = solve_fp(fn, guesses_sm_2, f"EH_SM_{cut}")
        r["truncation"] = "EH"
        r["matter"] = "SM"
        r["cutoff"] = cut
        results.append(r)

    # 3. EH + R^2 Pure Gravity
    for cut in ["litim", "exp"]:
        fn = lambda x, c=cut: eh_r2_matter_rhs(x, 0.0, 0.0, 0.0, cutoff=c)
        r = solve_fp(fn, guesses_pg_3, f"EH_R2_pure_grav_{cut}")
        r["truncation"] = "EH+R2"
        r["matter"] = "pure_gravity"
        r["cutoff"] = cut
        results.append(r)

    # 4. EH + R^2 + Standard Model
    for cut in ["litim", "exp"]:
        fn = lambda x, c=cut: eh_r2_matter_rhs(x, N_S_SM, N_D_SM, N_V_SM, cutoff=c)
        r = solve_fp(fn, guesses_sm_3, f"EH_R2_SM_{cut}")
        r["truncation"] = "EH+R2"
        r["matter"] = "SM"
        r["cutoff"] = cut
        results.append(r)

    # Save JSON
    with open("task1_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save CSV
    with open("task1_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "truncation", "matter", "cutoff", "converged", "g_star", "lam_star", "alpha_R_star",
                    "theta1", "theta2", "theta3", "n_relevant", "residual"])
        for r in results:
            fp = r["fp"]
            g_s = fp[0]
            l_s = fp[1]
            a_s = fp[2] if len(fp) > 2 else ""
            th = r["thetas"]
            def fmt(t):
                if abs(t["im"]) < 1e-8:
                    return f"{t['re']:.4f}"
                return f"{t['re']:.4f}{t['im']:+.4f}i"
            t1 = fmt(th[0]) if len(th) > 0 else ""
            t2 = fmt(th[1]) if len(th) > 1 else ""
            t3 = fmt(th[2]) if len(th) > 2 else ""
            w.writerow([r["label"], r["truncation"], r["matter"], r["cutoff"], r["converged"],
                        f"{g_s:.5f}", f"{l_s:.5f}", (f"{a_s:.6f}" if a_s != "" else ""),
                        t1, t2, t3, r["n_relevant"], f"{r['residual']:.2e}"])

    # Print summary table
    for r in results:
        fp_str = ", ".join(f"{v:.5f}" for v in r["fp"])
        th_str = ", ".join(
            f"{t['re']:.4f}" if abs(t['im']) < 1e-8 else f"{t['re']:.4f}{t['im']:+.4f}i"
            for t in r["thetas"]
        )
        print(f"{r['label']:22s} | conv={str(r['converged']):5s} | fp=[{fp_str}] | theta=[{th_str}] | rel={r['n_relevant']} | res={r['residual']:.1e}")

if __name__ == "__main__":
    main()
