"""
Find exact W37-A5 inverted-gamma and phi^p Gauss-Bonnet inflationary trajectories
on the Starobinsky potential V(phi) = V0 * (1 - exp(-sqrt(2/3)*phi))^2.

Action (M_P = 1):
    S = int d^4x sqrt(-g) [ (1/2) R - (1/2)(nabla phi)^2 - V(phi) - (1/8) xi(phi) G ]
Note: In this convention, delta_1^GS = 4 H xi_dot_alt = H xi_dot (where xi = 4 xi_alt).
Let's check both signs of c_GB and match P-ACT-LB n_s = 0.9709.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

A_STAR = np.sqrt(2.0 / 3.0)
A_S_OBS = 2.1e-9


def V_star(phi, V0):
    e = np.exp(-A_STAR * phi)
    V = V0 * (1.0 - e) ** 2
    Vp = 2.0 * V0 * A_STAR * e * (1.0 - e)
    Vpp = 2.0 * V0 * A_STAR**2 * e * (2.0 * e - 1.0)
    return V, Vp, Vpp


def xi_func(phi, mode, param, c_gb):
    if mode == "exp":
        # xi = c_gb * exp(-gamma * phi), here param = gamma (< 0 for growing)
        val = c_gb * np.exp(-param * phi)
        return val, -param * val, param**2 * val, -(param**3) * val
    elif mode == "pow":
        # xi = c_gb * phi^p, here param = p
        p = param
        val = c_gb * phi**p
        xip = c_gb * p * phi**(p - 1) if p >= 1 else 0.0
        xipp = c_gb * p * (p - 1) * phi**(p - 2) if p >= 2 else 0.0
        xippp = c_gb * p * (p - 1) * (p - 2) * phi**(p - 3) if p >= 3 else 0.0
        return val, xip, xipp, xippp
    raise ValueError(mode)


def solve_H_from_friedmann(phi, phidot, V0, mode, param, c_gb):
    """Solve 3 H^2 - 3 H^3 xi_dot - (phidot^2/2 + V) = 0 for the physical GR-connected root."""
    V, _, _ = V_star(phi, V0)
    _, xip, _, _ = xi_func(phi, mode, param, c_gb)
    xidot = xip * phidot
    rho = 0.5 * phidot**2 + V
    H0 = np.sqrt(rho / 3.0)
    if abs(xidot * H0) < 1e-12:
        return H0
    # Newton iteration starting from H0
    H = H0
    for _ in range(15):
        f = 3.0 * H**2 - 3.0 * H**3 * xidot - rho
        fp = 6.0 * H - 9.0 * H**2 * xidot
        if abs(fp) < 1e-30:
            break
        dH = -f / fp
        H += dH
        if abs(dH) < 1e-14 * abs(H):
            break
    return H


def egb_rhs(N, y, V0, mode, param, c_gb):
    """
    Integrate exact background in e-folds N (dN = H dt):
      y = [phi, u] where u = dphi/dN = phidot / H.
    Exact algebraic system for (Hdot/H^2, d^2phi/dN^2):
      Let w = Hdot/H^2 = -eps_H, v = phiddot/H^2 = u_N + w * u.
      (1) -2 w (1 - H^2 xip u) = u^2 - (H^2 xipp u^2 + H^2 xip v - H^2 xip u)
          => -2 (1 - H^2 xip u) w + (H^2 xip) v = u^2 - H^2 xipp u^2 + H^2 xip u
      (2) v + 3 u + V'/H^2 + 3 H^2 xip (1 + w) = 0
          => (3 H^2 xip) w + v = -3 u - V'/H^2 - 3 H^2 xip
    Solve 2x2 linear system for (w, v)!
    """
    phi, u = y
    V, Vp, _ = V_star(phi, V0)
    _, xip, xipp, _ = xi_func(phi, mode, param, c_gb)

    # Solve Friedmann for H^2:
    # 3 H^2 (1 - H^2 xip u) = (1/2) H^2 u^2 + V
    # => 3 xip u H^4 - (3 - u^2/2) H^2 + V = 0  (exact quadratic in H^2!)
    a_q = 3.0 * xip * u
    b_q = -(3.0 - 0.5 * u**2)
    c_q = V
    if abs(a_q) < 1e-18:
        H2 = -c_q / b_q
    else:
        disc = b_q**2 - 4.0 * a_q * c_q
        if disc < 0.0:
            return [np.nan, np.nan]
        # GR-connected root: as a_q -> 0, (-b_q - sqrt(b_q^2 - 4 a_q c_q))/(2 a_q) -> c_q/(-b_q)
        H2 = 2.0 * c_q / (-b_q + np.sqrt(disc))
    if H2 <= 0.0:
        return [np.nan, np.nan]

    q = H2 * xip
    qp = H2 * xipp

    # 2x2 matrix A * [w, v]^T = rhs
    A11 = -2.0 * (1.0 - q * u)
    A12 = q
    r1 = u**2 - qp * u**2 + q * u

    A21 = 3.0 * q
    A22 = 1.0
    r2 = -3.0 * u - Vp / H2 - 3.0 * q

    det = A11 * A22 - A12 * A21
    if abs(det) < 1e-30:
        return [np.nan, np.nan]
    w = (r1 * A22 - r2 * A12) / det
    v = (A11 * r2 - A21 * r1) / det

    u_N = v - w * u
    return [u, u_N]


def sr_observables_exact(phi, u, V0, mode, param, c_gb):
    """Compute exact background + KYY stability + slow-roll/horizon-flow observables."""
    V, Vp, Vpp = V_star(phi, V0)
    xi, xip, xipp, xippp = xi_func(phi, mode, param, c_gb)

    a_q = 3.0 * xip * u
    b_q = -(3.0 - 0.5 * u**2)
    c_q = V
    if abs(a_q) < 1e-18:
        H2 = -c_q / b_q
    else:
        disc = b_q**2 - 4.0 * a_q * c_q
        H2 = 2.0 * c_q / (-b_q + np.sqrt(disc))
    H = np.sqrt(H2)
    phidot = H * u
    xidot = xip * phidot

    q = H2 * xip
    qp = H2 * xipp
    A11 = -2.0 * (1.0 - q * u)
    A12 = q
    r1 = u**2 - qp * u**2 + q * u
    A21 = 3.0 * q
    A22 = 1.0
    r2 = -3.0 * u - Vp / H2 - 3.0 * q
    det = A11 * A22 - A12 * A21
    w = (r1 * A22 - r2 * A12) / det
    v = (A11 * r2 - A21 * r1) / det

    eps_H = -w
    phiddot = H2 * v
    xiddot = xipp * phidot**2 + xip * phiddot

    delta1 = H * xidot  # = H xi_dot (in -1/8 xi G action)
    delta2 = xiddot / (H * xidot) if abs(xidot) > 1e-30 else 0.0

    G_T = 1.0 - delta1
    F_T = 1.0 - delta1 * delta2
    c_T2 = F_T / G_T

    Theta = H * (1.0 - 1.5 * delta1)
    G_S = (G_T**2 / Theta**2) * (0.5 * phidot**2) + 0.75 * G_T * (H * delta1)**2 / Theta**2

    # Compute d(ln (G_T^2 / Theta))/dN analytically via finite difference on trajectory
    return {
        "H": H, "H2": H2, "V": V, "u": u, "phidot": phidot, "phiddot": phiddot,
        "w": w, "v": v, "eps_H": eps_H, "xi": xi, "xip": xip, "xipp": xipp, "xippp": xippp,
        "xidot": xidot, "xiddot": xiddot, "delta1": delta1, "delta2": delta2,
        "G_T": G_T, "F_T": F_T, "c_T2": c_T2, "G_S": G_S, "Theta": Theta,
    }


def compute_trajectory_observables(phi_init, V0, mode, param, c_gb, N_star=55.0):
    """
    Integrate from phi_init until eps_H = 1, find phi_* at N_star before end,
    and compute exact P_S, P_T, n_s, r, n_T, c_T^2, c_s^2 using KYY quadratic action!
    """
    # Slow-roll initial velocity
    V, Vp, _ = V_star(phi_init, V0)
    _, xip, _, _ = xi_func(phi_init, mode, param, c_gb)
    H2_0 = V / 3.0
    u_0 = -(Vp / V + H2_0 * xip)
    if abs(u_0) > 1.0:
        return None

    def eps_event(N, y):
        if y[0] < 0.05 or np.isnan(y[0]):
            return -1.0
        o = sr_observables_exact(y[0], y[1], V0, mode, param, c_gb)
        return o["eps_H"] - 1.0

    eps_event.terminal = True
    eps_event.direction = 1

    sol = solve_ivp(
        lambda N, y: egb_rhs(N, y, V0, mode, param, c_gb),
        (0.0, 120.0), [phi_init, u_0],
        events=eps_event, rtol=1e-10, atol=1e-12, max_step=0.2,
    )
    if not sol.success or len(sol.t_events[0]) == 0:
        return None
    N_end = sol.t_events[0][0]
    if N_end < N_star + 5.0:
        return None

    # Evaluate dense grid around N_* = N_end - N_star for derivatives
    Ns = N_end - N_star
    dN = 0.05
    N_grid = np.linspace(Ns - 2*dN, Ns + 2*dN, 5)
    sol2 = solve_ivp(
        lambda N, y: egb_rhs(N, y, V0, mode, param, c_gb),
        (0.0, Ns + 2*dN), [phi_init, u_0],
        t_eval=N_grid, rtol=1e-11, atol=1e-13, max_step=0.05,
    )
    obs = [sr_observables_exact(sol2.y[0, i], sol2.y[1, i], V0, mode, param, c_gb) for i in range(5)]
    c = obs[2]

    # Compute F_S = (1/a) d/dt (a G_T^2 / Theta) - F_T = (H/Theta) G_T^2 + H d/dN (G_T^2 / Theta) - F_T
    f_arr = np.array([o["G_T"]**2 / o["Theta"] for o in obs])
    df_dN = (-f_arr[4] + 8*f_arr[3] - 8*f_arr[1] + f_arr[0]) / (12.0 * dN)
    F_S = c["H"] * f_arr[2] + c["H"] * df_dN - c["F_T"]
    c_s2 = F_S / c["G_S"]

    # Power spectra at horizon crossing (exact KYY leading order)
    def power_specs(i):
        o = obs[i]
        # Need F_S at i=1,2,3
        if i == 0:
            df = (f_arr[1] - f_arr[0]) / dN
        elif i == 4:
            df = (f_arr[4] - f_arr[3]) / dN
        else:
            df = (f_arr[i+1] - f_arr[i-1]) / (2.0 * dN)
        fs = o["H"] * f_arr[i] + o["H"] * df - o["F_T"]
        cs2 = fs / o["G_S"]
        PS = o["H2"] / (8.0 * np.pi**2 * o["G_S"] * max(cs2, 1e-30)**1.5)
        PT = 2.0 * o["H2"] / (np.pi**2 * o["G_T"] * max(o["c_T2"], 1e-30)**1.5)
        return PS, PT, fs, cs2

    PS_m, PT_m, _, _ = power_specs(1)
    PS_0, PT_0, _, _ = power_specs(2)
    PS_p, PT_p, _, _ = power_specs(3)

    # d ln k / dN = 1 - eps_H (at constant c_s, c_T)
    dlnk_dN = 1.0 - c["eps_H"]
    ns = 1.0 + (np.log(PS_p) - np.log(PS_m)) / (2.0 * dN * dlnk_dN)
    nT = (np.log(PT_p) - np.log(PT_m)) / (2.0 * dN * dlnk_dN)
    r = PT_0 / PS_0
    xi_loc = abs(c["xi"]) * np.sqrt(c["V"])

    return {
        "N_end": N_end, "phi_star": sol2.y[0, 2], "u_star": sol2.y[1, 2],
        "ns": ns, "nT": nT, "r": r, "ratio": r / (-8.0 * nT),
        "c_T2": c["c_T2"], "c_s2": c_s2, "delta1": c["delta1"], "delta2": c["delta2"],
        "eps_H": c["eps_H"], "xi_loc": xi_loc, "H_star": c["H"],
        "PS": PS_0, "PT": PT_0, "G_T": c["G_T"], "F_T": c["F_T"],
        "G_S": c["G_S"], "F_S": F_S,
    }


if __name__ == "__main__":
    # Quick scan on Starobinsky V0 = 1e-10 (fixed later to match A_s = 2.1e-9)
    V0 = 1e-10
    print("=== Pure Starobinsky baseline (N_*=55, 60) ===")
    for Ns in [55.0, 60.0]:
        res = compute_trajectory_observables(5.55, V0, "exp", -1.5, 0.0, N_star=Ns)
        print(f"N_*={Ns:.0f}: phi_*={res['phi_star']:.3f}, ns={res['ns']:.5f}, r={res['r']:.5f}, "
              f"nT={res['nT']:.6f}, r/(-8nT)={res['ratio']:.4f}, PS={res['PS']:.3e}")

    print("\n=== Scanning inverted-gamma exp(-gamma*phi) = exp(+|gamma|*phi) at N_*=60 ===")
    for gamma in [-1.5, -2.0, -3.0]:
        # Test c_gb > 0 vs c_gb < 0 (in units where V0 = 1e-10, so c_gb ~ O(1e3) to O(1e5))
        scale = 1.0 / (np.sqrt(V0) * np.exp(-gamma * 5.37))
        for sign in [+1.0, -1.0]:
            c_test = sign * 500.0 * scale
            res = compute_trajectory_observables(5.55, V0, "exp", gamma, c_test, N_star=60.0)
            if res is not None:
                print(f"gamma={gamma:4.1f}, sign={sign:+.0f}, c*={c_test*np.sqrt(V0)*np.exp(-gamma*5.37):+6.0f}: "
                      f"ns={res['ns']:.5f}, r={res['r']:.5f}, cT2={res['c_T2']:.6f}, "
                      f"cs2={res['c_s2']:.6f}, d1={res['delta1']:.2e}, d2={res['delta2']:.2f}, "
                      f"r/(-8nT)={res['ratio']:.3f}, xi_loc={res['xi_loc']:.1f}")
            else:
                print(f"gamma={gamma:4.1f}, sign={sign:+.0f}: failed")
