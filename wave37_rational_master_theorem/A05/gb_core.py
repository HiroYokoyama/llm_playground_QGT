"""
Exact Einstein-scalar-Gauss-Bonnet (EsGB) inflation solver in e-fold time N.

Action (M_P = 1):
  S = int d^4x sqrt(-g) [ R/2 - (1/2) (dphi)^2 - V(phi) - (1/8) xi(phi) R_GB^2 ]

Exact horizon-flow parameters:
  eps1 = -H'/H = -dH/(H^2 dt)
  eps2 = eps1'/eps1
  del1 = 4 H dot{xi} = 4 H^2 xi_phi x   (where x = phi' = dphi/dN)
  del2 = del1'/del1
"""
import numpy as np
from scipy.integrate import solve_ivp


class StarobinskyPotential:
    """Einstein-frame Starobinsky potential: V(phi) = V0 (1 - exp(-a*phi))^2, a = sqrt(2/3)."""
    def __init__(self, V0=1.0):
        self.V0 = float(V0)
        self.a = np.sqrt(2.0 / 3.0)

    def val(self, phi):
        e = np.exp(-self.a * phi)
        return self.V0 * (1.0 - e) ** 2

    def d1(self, phi):
        e = np.exp(-self.a * phi)
        return 2.0 * self.V0 * self.a * e * (1.0 - e)

    def d2(self, phi):
        e = np.exp(-self.a * phi)
        return 2.0 * self.V0 * self.a**2 * e * (2.0 * e - 1.0)


class ExpCoupling:
    """String-motivated dilaton-GB coupling: xi(phi) = alpha * exp(-gamma * phi),
    where alpha = c_GB * (M_P / M_s)^2."""
    def __init__(self, alpha, gamma):
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def val(self, phi):
        return self.alpha * np.exp(-self.gamma * phi)

    def d1(self, phi):
        return -self.gamma * self.val(phi)

    def d2(self, phi):
        return (self.gamma ** 2) * self.val(phi)


class PolyCoupling:
    """Polynomial GB coupling: xi(phi) = alpha * phi^p."""
    def __init__(self, alpha, p):
        self.alpha = float(alpha)
        self.p = float(p)

    def val(self, phi):
        return self.alpha * (phi ** self.p)

    def d1(self, phi):
        return self.alpha * self.p * (phi ** (self.p - 1.0))

    def d2(self, phi):
        return self.alpha * self.p * (self.p - 1.0) * (phi ** (self.p - 2.0))


class TanhCoupling:
    """Hyperbolic/plateau-matched GB coupling: xi(phi) = alpha * tanh(gamma * phi)."""
    def __init__(self, alpha, gamma):
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def val(self, phi):
        return self.alpha * np.tanh(self.gamma * phi)

    def d1(self, phi):
        t = np.tanh(self.gamma * phi)
        return self.alpha * self.gamma * (1.0 - t * t)

    def d2(self, phi):
        t = np.tanh(self.gamma * phi)
        return -2.0 * self.alpha * (self.gamma ** 2) * t * (1.0 - t * t)


def solve_H2_branch(phi, x, pot, coup):
    """Solve First Friedmann quadratic: 3 xi_p x H^4 - (3 - 0.5 x^2) H^2 + V = 0.
    Returns H^2 on the branch connected to GR (3 H^2 = V as xi -> 0)."""
    V = pot.val(phi)
    A = 3.0 * coup.d1(phi) * x
    B = -(3.0 - 0.5 * x * x)
    C = V
    if abs(A) < 1e-30:
        if B >= 0:
            return np.nan
        return -C / B
    disc = B * B - 4.0 * A * C
    if disc < 0:
        return np.nan
    s = np.sqrt(disc)
    # Branch connected to -C/B as A -> 0: 2C / (-B + s)
    denom = -B + s
    if denom <= 0:
        return np.nan
    return 2.0 * C / denom


def compute_eps1_xp(phi, x, H2, pot, coup):
    """Solve exact 2x2 linear system for (eps1, x' = d^2 phi / dN^2)."""
    xi1 = coup.d1(phi)
    xi2 = coup.d2(phi)
    V1 = pot.d1(phi)
    a11 = -2.0 + 3.0 * H2 * xi1 * x
    a12 = -H2 * xi1
    a21 = -(x + 3.0 * H2 * xi1)
    a22 = 1.0
    rhs1 = -x * x + H2 * (xi2 * x * x - xi1 * x)
    rhs2 = -3.0 * x - V1 / H2 - 3.0 * H2 * xi1
    det = a11 * a22 - a12 * a21
    if det == 0.0 or not np.isfinite(det):
        return np.nan, np.nan
    eps1 = (rhs1 * a22 - a12 * rhs2) / det
    xp = (a11 * rhs2 - rhs1 * a21) / det
    return eps1, xp


def compute_perturbations(phi, x, H2, pot, coup, eps1, xp):
    """Compute exact (Q_T, F_T, c_T^2, Q_S, c_S^2, del1, del2, eps2)."""
    H = np.sqrt(H2)
    xi1 = coup.d1(phi)
    xi2 = coup.d2(phi)
    dxi = xi1 * H * x
    ddxi = H2 * (xi2 * x * x + xi1 * (xp - eps1 * x))
    del1 = 4.0 * H * dxi  # = 4 H^2 xi_phi x

    w1 = 1.0 - H * dxi
    w2 = 2.0 * H - 3.0 * H2 * dxi
    w3 = -9.0 * H2 + 1.5 * H2 * x * x + 18.0 * H**3 * dxi
    w4 = 1.0 - ddxi

    dH = -eps1 * H2
    dw1 = -dH * dxi - H * ddxi
    dw2 = 2.0 * dH - 6.0 * H * dH * dxi - 3.0 * H2 * ddxi

    Q_T = w1
    F_T = w4
    c_T2 = F_T / Q_T if Q_T != 0 else np.nan

    denom_QS = 4.0 * w1 * w3 + 9.0 * w2 * w2
    Q_S = w1 * denom_QS / (3.0 * w2 * w2) if w2 != 0 else np.nan
    num_cS2 = 3.0 * (2.0 * w1 * w1 * w2 * H - w2 * w2 * w4 + 4.0 * w1 * w2 * dw1 - 2.0 * w1 * w1 * dw2)
    c_S2 = num_cS2 / (w1 * denom_QS) if (w1 * denom_QS) != 0 else np.nan

    # del2 = d(ln|del1|)/dN = ddxi/(H*dxi) - eps1
    if abs(dxi) > 1e-30:
        del2 = ddxi / (H * dxi) - eps1
    else:
        del2 = 0.0

    P_zeta = H2 / (8.0 * np.pi**2 * Q_S * (c_S2 ** 1.5)) if (Q_S > 0 and c_S2 > 0) else np.nan
    P_T = 2.0 * H2 / (np.pi**2 * Q_T * (c_T2 ** 1.5)) if (Q_T > 0 and c_T2 > 0) else np.nan

    return {
        "Q_T": Q_T,
        "F_T": F_T,
        "c_T2": c_T2,
        "Q_S": Q_S,
        "c_S2": c_S2,
        "del1": del1,
        "del2": del2,
        "eps1": eps1,
        "P_zeta": P_zeta,
        "P_T": P_T,
    }


def integrate_inflation(pot, coup, phi_ini=6.0, N_max=200.0, N_star=55.0):
    """Integrate exact background ODEs from slow-roll initial conditions at phi_ini
    until eps1 = 1 (end of inflation). Returns summary dict including exact CMB
    observables at N_star e-folds before end of inflation."""
    # Initial slow-roll guess for x = phi'
    H2_0 = pot.val(phi_ini) / 3.0
    x_0 = -(pot.d1(phi_ini) / pot.val(phi_ini) + (pot.val(phi_ini) / 3.0) * coup.d1(phi_ini))
    # Refine x_0 and H2_0 with a few fixed-point steps
    for _ in range(5):
        H2_try = solve_H2_branch(phi_ini, x_0, pot, coup)
        if not np.isfinite(H2_try) or H2_try <= 0:
            return {"ok": False, "reason": "invalid_H2_init"}
        H2_0 = H2_try
        x_0 = -(pot.d1(phi_ini) / (3.0 * H2_0) + H2_0 * coup.d1(phi_ini))

    H2_0 = solve_H2_branch(phi_ini, x_0, pot, coup)
    if not np.isfinite(H2_0) or H2_0 <= 0:
        return {"ok": False, "reason": "invalid_H2_init"}

    y0 = [phi_ini, x_0, 0.5 * np.log(H2_0)]

    def rhs(N, y):
        phi, x, lnH = y
        H2 = np.exp(2.0 * lnH)
        eps1, xp = compute_eps1_xp(phi, x, H2, pot, coup)
        if not (np.isfinite(eps1) and np.isfinite(xp)):
            return [0.0, 0.0, 0.0]
        return [x, xp, -eps1]

    def end_event(N, y):
        phi, x, lnH = y
        H2 = np.exp(2.0 * lnH)
        eps1, _ = compute_eps1_xp(phi, x, H2, pot, coup)
        return eps1 - 1.0
    end_event.terminal = True
    end_event.direction = 1

    def unstable_event(N, y):
        phi, x, lnH = y
        H2 = np.exp(2.0 * lnH)
        eps1, xp = compute_eps1_xp(phi, x, H2, pot, coup)
        if not (np.isfinite(eps1) and np.isfinite(xp)):
            return -1.0
        p = compute_perturbations(phi, x, H2, pot, coup, eps1, xp)
        if not (np.isfinite(p["Q_T"]) and np.isfinite(p["Q_S"])):
            return -1.0
        # Stop if Q_T or Q_S drops below 0
        return min(p["Q_T"], p["Q_S"])
    unstable_event.terminal = True
    unstable_event.direction = -1

    def stop_phi_event(N, y):
        # Stop if field runs away to very large phi (de Sitter trap / backward roll)
        return 12.0 - y[0]
    stop_phi_event.terminal = True
    stop_phi_event.direction = -1

    def nonpert_event(N, y):
        # Abort if |H^2 * xi_phi * x| gets huge (strong coupling / non-perturbative GB)
        phi, x, lnH = y
        H2 = np.exp(2.0 * lnH)
        return 0.5 - abs(H2 * coup.d1(phi) * x)  # |del1| < 2.0
    nonpert_event.terminal = True
    nonpert_event.direction = -1

    sol = solve_ivp(
        rhs,
        (0.0, N_max),
        y0,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
        dense_output=True,
        events=[end_event, unstable_event, stop_phi_event, nonpert_event],
    )

    if len(sol.t_events[0]) == 0:
        if len(sol.t_events[1]) > 0:
            return {"ok": False, "reason": "ghost_instability"}
        if len(sol.t_events[2]) > 0:
            return {"ok": False, "reason": "de_sitter_trap"}
        if len(sol.t_events[3]) > 0:
            return {"ok": False, "reason": "nonperturbative_del1"}
        return {"ok": False, "reason": "no_end_of_inflation"}

    N_end = sol.t_events[0][0]
    if N_end < N_star + 2.0:
        return {"ok": False, "reason": f"too_short_N={N_end:.1f}"}

    N_target = N_end - N_star

    # Sample trajectory across inflation using dense_output
    N_grid = np.linspace(0.0, N_end, 150)
    Y_dense = sol.sol(N_grid)

    # Check Friedmann residual and stability along the entire inflationary trajectory
    max_fried_err = 0.0
    min_cT2 = np.inf
    max_cT2 = -np.inf
    min_cS2 = np.inf
    max_cS2 = -np.inf
    min_QT = np.inf
    min_QS = np.inf
    max_abs_del1 = 0.0

    for i in range(len(N_grid)):
        phi, x, lnH = Y_dense[:, i]
        H2 = np.exp(2.0 * lnH)
        eps1, xp = compute_eps1_xp(phi, x, H2, pot, coup)
        p = compute_perturbations(phi, x, H2, pot, coup, eps1, xp)
        V = pot.val(phi)
        resid = abs(3.0 * H2 - 0.5 * H2 * x * x - V - 3.0 * H2 * H2 * coup.d1(phi) * x) / (3.0 * H2)
        max_fried_err = max(max_fried_err, resid)
        min_cT2 = min(min_cT2, p["c_T2"])
        max_cT2 = max(max_cT2, p["c_T2"])
        min_cS2 = min(min_cS2, p["c_S2"])
        max_cS2 = max(max_cS2, p["c_S2"])
        min_QT = min(min_QT, p["Q_T"])
        min_QS = min(min_QS, p["Q_S"])
        max_abs_del1 = max(max_abs_del1, abs(p["del1"]))

    # High-precision evaluation around N_target for exact spectral indices and running
    hN = 2e-2
    pts_N = [N_target - 2*hN, N_target - hN, N_target, N_target + hN, N_target + 2*hN]
    Y_pts = sol.sol(pts_N)
    if Y_pts.shape[1] != 5:
        return {"ok": False, "reason": "horizon_eval_failed"}

    perts = []
    lnk_S = []
    lnk_T = []
    lnPs = []
    lnPt = []
    eps1s = []
    del1s = []
    for j in range(5):
        Nj = pts_N[j]
        phi, x, lnH = Y_pts[:, j]
        H2 = np.exp(2.0 * lnH)
        eps1, xp = compute_eps1_xp(phi, x, H2, pot, coup)
        p = compute_perturbations(phi, x, H2, pot, coup, eps1, xp)
        perts.append(p)
        eps1s.append(eps1)
        del1s.append(p["del1"])
        if not (np.isfinite(p["P_zeta"]) and np.isfinite(p["P_T"]) and p["c_S2"] > 0 and p["c_T2"] > 0):
            return {"ok": False, "reason": "nonfinite_or_unstable_at_Nstar"}
        lnk_S.append(Nj + lnH - 0.5 * np.log(p["c_S2"]))
        lnk_T.append(Nj + lnH - 0.5 * np.log(p["c_T2"]))
        lnPs.append(np.log(p["P_zeta"]))
        lnPt.append(np.log(p["P_T"]))

    # Central finite differences for n_s, n_T, alpha_s
    # d(ln P)/d(ln k) at index 2
    ns_m1 = (lnPs[1] - lnPs[0]) / (lnk_S[1] - lnk_S[0])
    ns_p1 = (lnPs[4] - lnPs[3]) / (lnk_S[4] - lnk_S[3])
    n_s = 1.0 + (lnPs[3] - lnPs[1]) / (lnk_S[3] - lnk_S[1])
    alpha_s = (ns_p1 - ns_m1) / (0.5 * (lnk_S[4] + lnk_S[3]) - 0.5 * (lnk_S[1] + lnk_S[0]))
    n_T = (lnPt[3] - lnPt[1]) / (lnk_T[3] - lnk_T[1])

    p_star = perts[2]
    phi_star, x_star, lnH_star = Y_pts[:, 2]
    H2_star = np.exp(2.0 * lnH_star)
    r = p_star["P_T"] / p_star["P_zeta"]
    eps2_star = (eps1s[3] - eps1s[1]) / (2.0 * hN * eps1s[2])
    del2_star = p_star["del2"]
    consistency_ratio = r / (-8.0 * n_T) if n_T != 0 else np.nan

    # Normalize V0 so that P_zeta(N_star) = 2.1e-9 (note exact scaling: if we rescale V0 -> lambda V0
    # and xi -> xi / lambda, then H2 -> lambda H2, and ALL dimensionless parameters are invariant!)
    As_target = 2.1e-9
    scale = As_target / p_star["P_zeta"]
    H_star_MP = np.sqrt(H2_star * scale)
    V_star_14_MP = (pot.val(phi_star) * scale) ** 0.25

    return {
        "ok": True,
        "N_end": float(N_end),
        "phi_star": float(phi_star),
        "x_star": float(x_star),
        "H_star_MP": float(H_star_MP),
        "V_star_14_MP": float(V_star_14_MP),
        "n_s": float(n_s),
        "r": float(r),
        "n_T": float(n_T),
        "alpha_s": float(alpha_s),
        "consistency_ratio": float(consistency_ratio),
        "eps1_star": float(p_star["eps1"]),
        "eps2_star": float(eps2_star),
        "del1_star": float(p_star["del1"]),
        "del2_star": float(del2_star),
        "c_S2_star": float(p_star["c_S2"]),
        "c_T2_star": float(p_star["c_T2"]),
        "Q_S_star": float(p_star["Q_S"]),
        "Q_T_star": float(p_star["Q_T"]),
        "min_cT2": float(min_cT2),
        "max_cT2": float(max_cT2),
        "min_cS2": float(min_cS2),
        "max_cS2": float(max_cS2),
        "min_QT": float(min_QT),
        "min_QS": float(min_QS),
        "max_abs_del1": float(max_abs_del1),
        "max_fried_err": float(max_fried_err),
        # Also return the physical alpha = c_GB (M_P/M_s)^2 after As normalization:
        # Since H2 * xi_phi is invariant under (V0 -> s V0, xi -> xi/s):
        "alpha_phys": float(coup.alpha / scale) if hasattr(coup, "alpha") else 0.0,
    }


if __name__ == "__main__":
    pot = StarobinskyPotential(V0=1.0)
    coup0 = ExpCoupling(alpha=0.0, gamma=1.0)
    res = integrate_inflation(pot, coup0, phi_ini=6.2, N_star=55.0)
    print("Baseline Starobinsky (alpha=0, N*=55):")
    for k, v in res.items():
        print(f"  {k}: {v}")
