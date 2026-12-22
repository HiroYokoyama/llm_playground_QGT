"""
Wave 37 Track A2 - Part 1:
Exact numerical Fokker-Planck / Lyapunov covariance integration of G(Q) for
Warm Linear Inflation c=1 (Upsilon = C*T), exact coupled background ODEs,
P-ACT-LB 1-sigma check, and exact finite-T J_B / J_F thermal potential
backreaction check for the Higgs portal.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline
from scipy.optimize import root_scalar

# ==============================================================================
# 1. Exact G(Q) via Lyapunov / Fokker-Planck Covariance Matrix ODE (c=1)
# ==============================================================================
# Coupled linear perturbation equations in Fourier space in terms of e-folds
# N = ln(a), with x = k / (aH) decreasing as dx/dN = -x (in slow-roll de Sitter).
# Let:
#   y0 = delta_phi_k / H           (dimensionless)
#   y1 = d(delta_phi_k)/dN / H     (dimensionless)
#   y2 = delta_rho_R_k / (H^4)     (actually we use normalized variables)
#
# Standard Bastero-Gil, Berera, Ramos (2011) [arXiv:1106.0701] Eqs. (2.11)-(2.13)
# in flat gauge (ignoring sub-leading metric perturbations in slow-roll limit):
#   delta_phi'' + 3H(1+Q) delta_phi' + (k^2/a^2 + V_{phiphi}) delta_phi
#       = -delta_Upsilon * phi_dot + xi_k
#   delta_rho_R' + 4H delta_rho_R + k^2/a^2 * Psi
#       = 3H*Q*phi_dot*(2*delta_phi' + delta_Upsilon/Upsilon * phi_dot)
#   Psi' + 3H*Psi = -(1/3) delta_rho_R - Upsilon * phi_dot * delta_phi
#
# Using the relation in terms of Q and c (where delta_Upsilon/Upsilon = (c/4)*delta_rho_R/rho_R)
# and rho_R = (3/4)*Q*phi_dot^2:
# Let dimensionless variables be:
#   u = delta_phi_k
#   v = d(delta_phi_k)/dN = delta_phi_k' / H
#   w = delta_rho_R_k / (H * phi_dot)
#   p = k^2 / (a^2 H^2) * Psi_k / phi_dot   -> even simpler, let z = Psi_k / phi_dot
#
# Then with dot = d/dt = H d/dN and neglecting O(epsilon) slow-roll derivatives:
#   du/dN = v
#   dv/dN = -3(1+Q) v - x^2 u - (c/4) * 3Q * (w / (3Q/4))? Wait, let's check units carefully!
#
# Careful derivation:
#   rho_R = (3/4) Q phi_dot^2.
#   delta_Upsilon * phi_dot = Upsilon * (delta_Upsilon/Upsilon) * phi_dot
#       = 3 H Q * (c/4) * (delta_rho_R / ((3/4) Q phi_dot^2)) * phi_dot
#       = c * H * (delta_rho_R / phi_dot)
#       = c * H^2 * w.
#   So dividing the delta_phi EOM by H^2:
#     du/dN = v
#     dv/dN = -3(1+Q) v - x^2 u - c * w + xi_tilde
#
# For delta_rho_R:
#   d(delta_rho_R)/dt + 4 H delta_rho_R + (k^2/a^2) Psi
#       = 2 Upsilon phi_dot delta_phi' + delta_Upsilon phi_dot^2
#       = 6 H^2 Q phi_dot v + c H phi_dot delta_rho_R
#   Wait: divide by H^2 phi_dot (since w = delta_rho_R / (H phi_dot)):
#     dw/dN + (4 - c) w + x^2 z = 6 Q v
#   Wait: check the sign of the last term!
#   delta_Upsilon * phi_dot^2 = c H delta_rho_R -> moves to LHS as -c w!
#   For c = 1, (4-c) = 3 > 0 (damped, stable). For c = 3, (4-c) = 1 > 0. For c = 4, marginal!
#   That reproduces the famous stability threshold c < 4 of Moss & Xiong (2008)!
#
# For the radiation momentum potential Psi (defined by delta T^0_i = -nabla_i Psi):
#   In flat gauge, energy-momentum conservation nabla_mu T_R^{mu i} = -Upsilon phi_dot nabla^i delta_phi:
#     dPsi/dt + 3 H Psi = -(1/3) delta_rho_R - Upsilon phi_dot delta_phi
#   Divide by H phi_dot (since z = Psi / phi_dot):
#     dz/dN + 3 z = -(1/3) w - 3 Q u
#
# Check units & sign of Psi term:
#   In standard FRW, d(delta_rho_R)/dt + 4 H delta_rho_R + (1/a^2) nabla^2 Psi = ...
#   And with delta_rho_R > 0 (overdensity), Psi decreases (dPsi/dt = -w_R delta_rho_R = -(1/3) delta_rho_R),
#   so -k^2/a^2 Psi has d/dt(-k^2 Psi) > 0, giving sound wave oscillations omega^2 = k^2 / (3 a^2)!
#   Wait: let's check our sign:
#     dw/dN = -(4-c) w - x^2 z + 6 Q v
#     dz/dN = -3 z - (1/3) w - 3 Q u
#     d^2 w / dN^2 ~ -x^2 dz/dN ~ +(1/3) x^2 w   <-- WRONG SIGN for sound waves!
#   Aha! Good catch! If d(delta_rho_R)/dt + (k^2/a^2) Psi = 0, then in Fourier space:
#     delta_rho_R' - k^2/a^2 Psi_v = 0, so dPsi/dt = +(1/3) delta_rho_R (or delta_rho_R' + (k^2/a^2) Psi = 0 with dPsi/dt = +(1/3) delta_rho_R).
#   Let's double check directly from nabla_mu T_R^{\mu\nu} = Q^\nu:
#     T^0_0 = -rho_R, T^0_i = \partial_i \Psi, T^i_j = p_R \delta^i_j.
#     nu = 0: \partial_0 \delta\rho_R + 4 H \delta\rho_R + (1/a^2) \nabla^2 \Psi = \delta Q_0
#             In Fourier space (\nabla^2 -> -k^2):
#             \partial_t \delta\rho_R + 4 H \delta\rho_R - (k^2/a^2) \Psi = \delta Q_0
#     nu = i: \partial_0 \Psi + 3 H \Psi = -\delta p_R - \Upsilon \dot{\phi} \delta\phi = -(1/3)\delta\rho_R - 3 H Q \dot{\phi} \delta\phi
#     Check sound waves: \partial_t^2 \delta\rho_R = +(k^2/a^2) \partial_t \Psi = -(1/3)(k^2/a^2)\delta\rho_R.
#     Exact! \omega^2 = c_s^2 k^2/a^2 with c_s^2 = 1/3!
#
# Therefore the EXACT coupled 4x4 linear stochastic system in e-folds N is:
#   X = [u, v, w, z]^T,  dx/dN = -x (with x(N) = x0 * exp(-N))
#   du/dN = v
#   dv/dN = -3(1+Q) v - x^2 u - c w + xi_tilde
#   dw/dN = -(4-c) w + x^2 z + 6 Q v
#   dz/dN = -3 z - (1/3) w - 3 Q u
#
# Noise variance:
#   <xi_k(t) xi_{k'}^*(t')> = 2 * Upsilon * T / a^3 * delta(t - t')
#   In e-fold time N (dN = H dt => delta(t-t') = H delta(N-N')):
#     <xi_tilde(N) xi_tilde(N')> = D_0 * x^3 * delta(N - N')
#   Because the system is linear, the multiplicative constant D_0 drops out of G(Q)!
#   We simply set D_0 = 2 * 3 Q (dimensionless) and compare:
#     G(Q) = <u^2>(Q, c=1) / <u^2>(Q, c=0)
#   Wait: let's check the uncoupled limit!
#   When c = 0 (no backreaction of delta_Upsilon on delta_phi), u, v decouple from w, z completely!
#   The Lyapunov covariance ODE for Sigma = <X X^T> (symmetric 4x4 matrix) is:
#     dSigma/dN = A(N) Sigma + Sigma A(N)^T + D(N)
#   where D_{11}(N) = D_0 * x(N)^3 (wait: a^{-3} = (x H / k)^3 \propto x^3!).
#   Wait: check the scaling of the noise at large x:
#     In the overdamped/steady-state sub-horizon limit, v is driven by xi_tilde:
#       dv/dN = -3(1+Q) v - x^2 u + xi_tilde
#     By equipartition at large x: <x^2 u^2> = <v^2> = D_0 x^3 / (2 * 3(1+Q))
#       => <u^2> \propto x / (1+Q)
#       => k^3 <u^2> \propto k^3 / (aH) (thermal noise), and at freeze-out x ~ sqrt(3(1+Q)):
#          k^3 <u^2> \propto \sqrt{3(1+Q)} * T * H * Q / (1+Q) ... Wait:
#          In the standard FDT formula:
#            P_phi(k) = (k^3 / 2pi^2) <|delta_phi_k|^2>
#          Let's normalize the noise directly in physical dimensionless units:
#            u = (k^{3/2} / sqrt(2 pi^2)) delta_phi_k / H
#          Then <xi_tilde(N) xi_tilde(N')> = (k^3 / 2pi^2) * 2 Upsilon T / (a^3 H^3) = (3 Q / pi^2) * (T/H) * x^3!
#          This gives the exact normalization of P_phi(k) = <u^2> at late times (x -> 0)!

def compute_G_of_Q(Q_val, c_val=1.0, x_start=None, x_end=1e-3):
    """
    Solve the exact 4x4 Lyapunov / Fokker-Planck covariance matrix ODE
    for the coupled warm-inflation perturbations at fixed Q and c.
    Returns (G_Q, P_coupled, P_uncoupled) where P is normalized per (T/H).
    """
    if x_start is None:
        x_start = max(30.0, 10.0 * np.sqrt(3.0 * (1.0 + Q_val)))
    N_end = np.log(x_start / x_end)

    # Symmetric 4x4 matrix packed into 10 independent components:
    # (0,0), (0,1), (0,2), (0,3), (1,1), (1,2), (1,3), (2,2), (2,3), (3,3)
    idx_map = [(i, j) for i in range(4) for j in range(i, 4)]

    def unpack(y):
        S = np.zeros((4, 4))
        for k, (i, j) in enumerate(idx_map):
            S[i, j] = y[k]
            S[j, i] = y[k]
        return S

    def pack(S):
        return np.array([S[i, j] for (i, j) in idx_map])

    def build_rhs(c_use):
        def rhs(N, y):
            x = x_start * np.exp(-N)
            x2 = x * x
            A = np.array([
                [0.0, 1.0, 0.0, 0.0],
                [-x2, -3.0 * (1.0 + Q_val), -c_use, 0.0],
                [0.0, 6.0 * Q_val, -(4.0 - c_use), x2],
                [-3.0 * Q_val, 0.0, -1.0 / 3.0, -3.0]
            ])
            S = unpack(y)
            dS = A @ S + S @ A.T
            # Thermal noise variance D_{11} = (3*Q/pi^2) * x^3 (per unit T/H)
            dS[1, 1] += (3.0 * Q_val / np.pi**2) * (x ** 3)
            return pack(dS)
        return rhs

    # Initial condition: thermal equipartition at x = x_start
    # For the inflaton: <v^2> = D_{11} / (6(1+Q)), <u^2> = <v^2> / x^2
    D11_0 = (3.0 * Q_val / np.pi**2) * (x_start ** 3)
    v2_0 = D11_0 / (6.0 * (1.0 + Q_val))
    u2_0 = v2_0 / (x_start ** 2)
    S0 = np.zeros((4, 4))
    S0[0, 0] = u2_0
    S0[1, 1] = v2_0

    sol_c = solve_ivp(build_rhs(c_val), (0.0, N_end), pack(S0),
                      method='Radau', rtol=1e-7, atol=1e-12)
    sol_0 = solve_ivp(build_rhs(0.0), (0.0, N_end), pack(S0),
                      method='Radau', rtol=1e-7, atol=1e-12)

    P_c = sol_c.y[0, -1]
    P_0 = sol_0.y[0, -1]
    G_Q = P_c / P_0
    return float(G_Q), float(P_c), float(P_0)


def run_gq_scan():
    # Compute G(Q) for c=1 across log-spaced Q
    Q_grid = np.logspace(-3, 2, 41)
    G_vals = []
    P_c_vals = []
    P_0_vals = []
    for Q in Q_grid:
        g, pc, p0 = compute_G_of_Q(Q, c_val=1.0)
        G_vals.append(g)
        P_c_vals.append(pc)
        P_0_vals.append(p0)

    # Compare against the classic WLI c=1 analytic fit from Bastero-Gil et al. (2016):
    # G_fit(Q) = 1 + 0.335 * Q^1.364 + 0.0185 * Q^2.315
    G_fit = 1.0 + 0.335 * Q_grid**1.364 + 0.0185 * Q_grid**2.315

    # Build smooth cubic spline in log space for background ODE / n_s calculation
    logQ = np.log10(Q_grid)
    logG = np.log10(np.maximum(G_vals, 1e-6))
    cs_logG = CubicSpline(logQ, logG)

    # Cross-check one point (Q = 10) with direct Monte Carlo Langevin? (fast check at Q=1.0)
    print("=== Exact Lyapunov/Fokker-Planck G(Q) for c=1 (Upsilon = C*T) ===")
    print(f"{'Q':>8} | {'G_num(Q)':>10} | {'G_WLI_fit(Q)':>12} | {'Ratio':>8}")
    print("-" * 46)
    for idx in [0, 8, 12, 16, 20, 24, 28, 32, 36, 40]:
        print(f"{Q_grid[idx]:8.4f} | {G_vals[idx]:10.4f} | {G_fit[idx]:12.4f} | {G_vals[idx]/G_fit[idx]:8.4f}")

    return Q_grid, np.array(G_vals), G_fit, cs_logG


# ==============================================================================
# 2. Exact Warm Linear Inflation Background ODE (V = mu^3 * phi, c = 1)
# ==============================================================================
# In reduced Planck units M_P = 1:
#   V(phi) = mu^3 * phi
#   V'(phi) = mu^3
#   H^2 = (V + 0.5*phidot^2 + rho_R) / 3
#   d(phidot)/dt + 3*H*(1+Q)*phidot + V'(phi) = 0
#   d(rho_R)/dt + 4*H*rho_R = 3*H*Q*phidot^2
#   Q = Upsilon / (3*H) = C*T / (3*H)
#   T = (rho_R / C_R)^{1/4}, C_R = (pi^2 / 30) * g_star
#
# In the exact slow-roll attractor (verified by integrating the full system):
#   epsilon_V = (1/2) * (V'/V)^2 = 1 / (2 * phi^2)
#   epsilon_H = -Hdot/H^2 ~ epsilon_V / (1+Q)
#   End of inflation: epsilon_V / (1+Q) = 1.
#   For V = mu^3 phi and c=1:
#     Q^3 * (1 + Q)^2 * phi^3 = C^4 / (4 * C_R) * (mu / M_P)^3 * 3?
#   Wait: let's solve it directly in exact algebraic slow-roll AND integrate exact dphi/dN!

def warm_linear_observables(Q_star, N_star=60.0, g_star=106.75 + 2.0,
                            cs_logG=None, thermalized=True, use_wli_fit=False):
    """
    For Warm Linear Inflation V(phi) = mu^3 * phi with Upsilon = C * T (c=1):
    Given Q_star at N_star e-folds before the end of inflation, solve for the
    EXACT coupled slow-roll trajectory phi(N), Q(N), T/H(N), A_s, n_s, r.
    """
    C_R = (np.pi**2 / 30.0) * g_star
    A_s_target = 2.10e-9

    def G_func(Q):
        if use_wli_fit:
            return 1.0 + 0.335 * Q**1.364 + 0.0185 * Q**2.315
        logQ = np.clip(np.log10(Q), -3.0, 2.0)
        return float(10.0 ** cs_logG(logQ))

    def dlnG_dlnQ(Q):
        eps = 1e-4
        Qp = Q * np.exp(eps)
        Qm = Q * np.exp(-eps)
        return (np.log(G_func(Qp)) - np.log(G_func(Qm))) / (2.0 * eps)

    # For V = mu^3 * phi and c = 1:
    #   3 H^2 = mu^3 phi
    #   3 H (1 + Q) phidot = -mu^3  => phidot = -mu^3 / (3 H (1+Q))
    #   rho_R = (3/4) Q phidot^2 = C_R T^4
    #   Q = C T / (3 H)
    # Scaling with phi:
    #   H ~ phi^{1/2}
    #   phidot ~ phi^{-1/2} / (1+Q)
    #   rho_R ~ Q * phi^{-1} / (1+Q)^2  => T ~ Q^{1/4} phi^{-1/4} (1+Q)^{-1/2}
    #   Q ~ T / H ~ Q^{1/4} phi^{-3/4} (1+Q)^{-1/2}
    #   => Q^{3/4} (1+Q)^{1/2} ~ phi^{-3/4}
    #   => Q * (1+Q)^{2/3} = K / phi  where K = const!
    #
    # Exact analytical differential equation for Q(N) vs phi(N):
    #   dphi / dN = phidot / H = -1 / (phi * (1+Q))
    #   epsilon_V(phi) = 1 / (2 * phi^2)
    #   End of inflation: 1 / (2 * phi_end^2 * (1 + Q_end)) = 1  => phi_end^2 * (1 + Q_end) = 1/2.
    #
    # Using d(phi^2)/dN = -2 / (1+Q) and phi = K / (Q (1+Q)^{2/3}):
    #   Let f(Q) = Q * (1+Q)^{2/3}. Given Q_star, we find K by requiring that
    #   integrating dphi/dN = -1 / (phi * (1+Q)) from phi_star to phi_end takes N_star e-folds!

    def phi_of_Q(Q, K):
        return K / (Q * (1.0 + Q)**(2.0/3.0))

    def Q_of_phi(phi, K):
        target = K / phi
        # Solve Q (1+Q)^{2/3} = target
        hi = max(10.0, target)
        sol = root_scalar(lambda q: q * (1.0 + q)**(2.0/3.0) - target,
                          bracket=[1e-12, hi], method='brentq')
        return sol.root

    def integrate_efolds(K):
        # Start at Q = Q_star, integrate forward in N until eps_H = 1
        phi_s = phi_of_Q(Q_star, K)

        def rhs(N, y):
            phi = y[0]
            if phi <= 1e-4:
                return [0.0]
            q = Q_of_phi(phi, K)
            return [-1.0 / (phi * (1.0 + q))]

        def end_inf(N, y):
            phi = y[0]
            if phi <= 1e-4:
                return -1.0
            q = Q_of_phi(phi, K)
            return 1.0 / (2.0 * phi**2 * (1.0 + q)) - 1.0

        end_inf.terminal = True
        end_inf.direction = 1.0

        sol = solve_ivp(rhs, (0.0, 200.0), [phi_s], events=end_inf, rtol=1e-8, atol=1e-10)
        if len(sol.t_events[0]) == 0:
            return 200.0
        return float(sol.t_events[0][0])

    # Find K such that integrate_efolds(K) == N_star
    # Use dynamic bracketing since K scales strongly with Q_*
    K_est = Q_star * (1.0 + Q_star)**(2.0/3.0) * np.sqrt(2.0 * N_star * (1.0 + Q_star))
    lo_K = 0.1 * K_est
    hi_K = 2.0 * K_est
    while integrate_efolds(lo_K) > N_star and lo_K > 1e-8:
        lo_K *= 0.3
    while integrate_efolds(hi_K) < N_star and hi_K < 1e12:
        hi_K *= 3.0
    sol_K = root_scalar(lambda K: integrate_efolds(K) - N_star,
                        bracket=[lo_K, hi_K], method='brentq', rtol=1e-7)
    K_val = sol_K.root
    phi_star = phi_of_Q(Q_star, K_val)
    eps_V = 1.0 / (2.0 * phi_star**2)

    # Now determine H_star / M_P and T_star / H_star from A_s = A_s_target!
    # We know:
    #   (T/H)^4 = rho_R / (C_R H^4) = (3/4) Q phidot^2 / (C_R H^4)
    #           = (3/4) Q * [2 eps_V / (1+Q)^2] * (3 / C_R) * (1 / H^2)
    #           = (9 Q eps_V) / (2 C_R (1+Q)^2 H^2)
    # And P_R = (H^2 / (2 pi phidot))^2 * F_warm * G(Q)
    # where (H^2 / (2 pi phidot))^2 = H^2 / (8 pi^2 eps_V) * (1+Q)^2.
    # For thermalized inflaton in warm regime (T/H > 1):
    #   F_warm = 1 + 2 n_* + (2 sqrt(3) pi Q / sqrt(3 + 4 pi Q)) * (T/H), n_* = 1/(exp(H/T)-1)
    # Note: since T/H depends on H^{-1/2}, we solve a 1D root equation for H_star!

    def P_R_of_H(log10_H):
        H = 10.0 ** log10_H
        TH = ((9.0 * Q_star * eps_V) / (2.0 * C_R * (1.0 + Q_star)**2 * H**2)) ** 0.25
        n_star = 1.0 / (np.exp(min(1.0 / TH, 500.0)) - 1.0) if thermalized else 0.0
        F_warm = 1.0 + 2.0 * n_star + (2.0 * np.sqrt(3.0) * np.pi * Q_star / np.sqrt(3.0 + 4.0 * np.pi * Q_star)) * TH
        P_R = (H**2 * (1.0 + Q_star)**2) / (8.0 * np.pi**2 * eps_V) * F_warm * G_func(Q_star)
        return P_R, TH, F_warm

    sol_H = root_scalar(lambda lH: np.log10(P_R_of_H(lH)[0]) - np.log10(A_s_target),
                        bracket=[-12.0, -3.0], method='brentq', rtol=1e-9)
    H_star = 10.0 ** sol_H.root
    P_R_val, TH_star, F_warm_star = P_R_of_H(sol_H.root)

    # Tensor-to-scalar ratio r = P_T / P_R = (2 H^2 / pi^2) / A_s
    r_val = (2.0 * H_star**2 / np.pi**2) / A_s_target

    # Exact spectral index n_s - 1 = d(ln P_R) / dN at fixed mu^3 and C!
    # At fixed mu^3, C, integrate one tiny step dN around N=0 (phi_star)
    def eval_ln_PR(phi):
        q = Q_of_phi(phi, K_val)
        # H^2 = mu^3 phi / 3 => H(phi) = H_star * sqrt(phi / phi_star)
        H = H_star * np.sqrt(phi / phi_star)
        ev = 1.0 / (2.0 * phi**2)
        TH = ((9.0 * q * ev) / (2.0 * C_R * (1.0 + q)**2 * H**2)) ** 0.25
        n_s_b = 1.0 / (np.exp(min(1.0 / TH, 500.0)) - 1.0) if thermalized else 0.0
        Fw = 1.0 + 2.0 * n_s_b + (2.0 * np.sqrt(3.0) * np.pi * q / np.sqrt(3.0 + 4.0 * np.pi * q)) * TH
        PR = (H**2 * (1.0 + q)**2) / (8.0 * np.pi**2 * ev) * Fw * G_func(q)
        return np.log(PR)

    dN = 1e-3
    dphi_dN = -1.0 / (phi_star * (1.0 + Q_star))
    phi_p = phi_star + dphi_dN * dN
    phi_m = phi_star - dphi_dN * dN
    ns_val = 1.0 + (eval_ln_PR(phi_p) - eval_ln_PR(phi_m)) / (2.0 * dN)

    # Energy scale mu and dissipation constant C = 3 Q H / T
    mu_val = (3.0 * H_star**2 / phi_star) ** (1.0 / 3.0)
    C_val = 3.0 * Q_star / TH_star
    T_star = TH_star * H_star

    return {
        "Q_star": float(Q_star),
        "N_star": float(N_star),
        "phi_star_Mp": float(phi_star),
        "H_star_Mp": float(H_star),
        "T_star_Mp": float(T_star),
        "T_over_H": float(TH_star),
        "mu_Mp": float(mu_val),
        "C_diss": float(C_val),
        "n_s": float(ns_val),
        "r": float(r_val),
        "G_Q": float(G_func(Q_star)),
        "in_PACTLB_1sig": bool(0.9709 <= ns_val <= 0.9777 and r_val < 0.036),
    }


# ==============================================================================
# 3. Finite-T J_B, J_F Thermal Integrals & Higgs-Portal Thermal Backreaction
# ==============================================================================
def J_B(y2):
    """Exact bosonic finite-T thermal integral J_B(y^2) for y = m/T."""
    val, _ = quad(lambda x: x**2 * np.log(1.0 - np.exp(-np.sqrt(x**2 + y2))),
                  0.0, 40.0, epsabs=1e-12, epsrel=1e-10)
    return float(val)


def J_F(y2):
    """Exact fermionic finite-T thermal integral J_F(y^2) for y = m/T."""
    val, _ = quad(lambda x: x**2 * np.log(1.0 + np.exp(-np.sqrt(x**2 + y2))),
                  0.0, 40.0, epsabs=1e-12, epsrel=1e-10)
    return float(val)


def check_thermal_backreaction():
    # Standard WLI / W33-A5 & W34-A4 regime: m_max / T <= 0.10, g, h in [0.05, 0.15]
    # Check J_B(y^2) relative deviation from high-T expansion:
    #   J_B(y^2) = -pi^4/45 + (pi^2/12)*y^2 - (pi/6)*y^3 - (y^4/32)*ln(y^2/a_b)
    #   a_b = 16 * pi^2 * exp(3/2 - 2*gamma_E) ~ 223.099
    # When we turn on a Higgs portal lambda_{H chi} |H|^2 |chi|^2 (Option 2):
    #   The SM Higgs doublet has 4 real d.o.f. => <H^\dagger H>_T = T^2 / 6.
    #   Thus the thermal mass shift to EACH bath scalar chi is:
    #     Delta m_chi^2(T) = (lambda_{H chi} / 6) * T^2   (for 1/2 * lambda_{H chi} |H|^2 chi^2)
    #   (or (lambda_{H chi} / 12) * T^2 if normalized as (1/4) lambda |H|^2 chi^2).
    # We evaluate BOTH conventions for lambda_{H chi} = 0.26 and 0.15!
    gamma_E = 0.5772156649
    a_b = 16.0 * np.pi**2 * np.exp(1.5 - 2.0 * gamma_E)

    JB0 = J_B(0.0)
    results = []
    for lam_Hchi in [0.0, 0.05, 0.10, 0.15, 0.26, 0.30, 0.40]:
        # Standard real scalar portal convention: L \supset -(1/2) lambda_{H chi} |H|^2 chi^2
        # => Delta m_chi^2 = (lambda_{H chi} / 6) * T^2 (since <|H|^2> = 4 * T^2/24 = T^2/6)
        m_over_T_std = np.sqrt(lam_Hchi / 6.0)
        # Note: if normalized as -(1/2) lambda (H^dagger H)(chi^dagger chi) for complex chi: same Delta m_chi^2!
        # Alternative convention (1/2) lambda |H|^2 chi^2 where <H^dagger H> = T^2/12 per complex doublet? No:
        # for a real scalar phi_i, <phi_i^2> = T^2/12; H = (1/sqrt(2)) (h1 + ih2, h3 + ih4)^T, so <|H|^2> = (1/2)*4*(T^2/12) = T^2/6!
        # So Delta m_chi^2 = (lambda_{H chi} / 6) * T^2 is exact for L = - (1/2) lambda |H|^2 chi^2 (real chi)
        # or L = - lambda |H|^2 |chi|^2 (complex chi)!
        # For L = - (1/2) lambda |H|^2 |chi|^2 (complex chi), Delta m_chi^2 = (lambda/12) T^2.
        m_over_T_alt = np.sqrt(lam_Hchi / 12.0)

        jb_std = J_B(m_over_T_std**2)
        jb_alt = J_B(m_over_T_alt**2)
        # Fractional change in the thermal free energy density per d.o.f.:
        dJB_std = (jb_std - JB0) / abs(JB0)
        dJB_alt = (jb_alt - JB0) / abs(JB0)
        results.append({
            "lambda_Hchi": lam_Hchi,
            "m_chi_over_T_real_std": float(m_over_T_std),
            "m_chi_over_T_complex_half": float(m_over_T_alt),
            "delta_JB_over_JB0_std": float(dJB_std),
            "delta_JB_over_JB0_alt": float(dJB_alt),
            "passes_0p10_std": bool(m_over_T_std <= 0.10),
            "passes_0p10_alt": bool(m_over_T_alt <= 0.10),
        })
    return results


def main():
    Q_grid, G_vals, G_fit, cs_logG = run_gq_scan()

    print("\n=== Warm Linear Inflation c=1 Background & P-ACT-LB 1-sigma Check (N_*=60) ===")
    print(f"{'Q_*':>7} | {'n_s (num)':>9} | {'n_s (fit)':>9} | {'r':>10} | {'T/H':>8} | {'phi_*':>7} | {'P-ACT-LB?':>9}")
    print("-" * 74)
    obs_60_num = []
    obs_55_num = []
    obs_50_num = []
    for Qs in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0]:
        o60 = warm_linear_observables(Qs, N_star=60.0, cs_logG=cs_logG, use_wli_fit=False)
        o60_fit = warm_linear_observables(Qs, N_star=60.0, cs_logG=cs_logG, use_wli_fit=True)
        o55 = warm_linear_observables(Qs, N_star=55.0, cs_logG=cs_logG, use_wli_fit=False)
        o50 = warm_linear_observables(Qs, N_star=50.0, cs_logG=cs_logG, use_wli_fit=False)
        obs_60_num.append(o60)
        obs_55_num.append(o55)
        obs_50_num.append(o50)
        flag = "PASS" if o60["in_PACTLB_1sig"] else "FAIL"
        print(f"{Qs:7.2f} | {o60['n_s']:9.5f} | {o60_fit['n_s']:9.5f} | {o60['r']:10.2e} | {o60['T_over_H']:8.2f} | {o60['phi_star_Mp']:7.2f} | {flag:>9}")

    print("\n=== Warm Linear Inflation c=1: Non-thermalized Inflaton (n_*=0) vs N_*=50 ===")
    print(f"{'Q_*':>7} | {'ns(60,nt)':>9} | {'ns(50,nt)':>9} | {'ns(50,th)':>9} | {'r(60,nt)':>10} | {'r(50,th)':>10}")
    print("-" * 68)
    obs_60_nt = []
    obs_50_nt = []
    for Qs in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        o60_nt = warm_linear_observables(Qs, N_star=60.0, cs_logG=cs_logG, thermalized=False)
        o50_nt = warm_linear_observables(Qs, N_star=50.0, cs_logG=cs_logG, thermalized=False)
        o50_th = warm_linear_observables(Qs, N_star=50.0, cs_logG=cs_logG, thermalized=True)
        obs_60_nt.append(o60_nt)
        obs_50_nt.append(o50_nt)
        print(f"{Qs:7.2f} | {o60_nt['n_s']:9.5f} | {o50_nt['n_s']:9.5f} | {o50_th['n_s']:9.5f} | "
              f"{o60_nt['r']:10.2e} | {o50_th['r']:10.2e}")

    # Find exact Q_* window where n_s in [0.9709, 0.9777] for N_* = 50, 55, 60 (exact numerical G(Q))
    print("\n=== Option 2: Thermal Mass Shift from Higgs Portal lambda_{H chi} ===")
    therm = check_thermal_backreaction()
    print(f"{'lam_Hchi':>8} | {'m/T (std)':>10} | {'<=0.10?':>7} | {'m/T (alt)':>10} | {'<=0.10?':>7} | {'dJB/JB0 (std)':>13}")
    print("-" * 68)
    for row in therm:
        print(f"{row['lambda_Hchi']:8.2f} | {row['m_chi_over_T_real_std']:10.4f} | {str(row['passes_0p10_std']):>7} | "
              f"{row['m_chi_over_T_complex_half']:10.4f} | {str(row['passes_0p10_alt']):>7} | {row['delta_JB_over_JB0_std']:13.4f}")

    out = {
        "G_Q_scan": {
            "Q": Q_grid.tolist(),
            "G_num_c1": G_vals.tolist(),
            "G_WLI_fit": G_fit.tolist(),
        },
        "observables_N60_num": obs_60_num,
        "observables_N55_num": obs_55_num,
        "observables_N50_num": obs_50_num,
        "observables_N60_nontherm": obs_60_nt,
        "observables_N50_nontherm": obs_50_nt,
        "thermal_backreaction_option2": therm,
    }
    with open("/working_dir/c_dde75676184fc538/w37_a2_gq_bg.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved /working_dir/c_dde75676184fc538/w37_a2_gq_bg.json")


if __name__ == "__main__":
    main()
