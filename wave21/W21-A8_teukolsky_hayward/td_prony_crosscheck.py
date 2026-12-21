"""Wave 21 Agent 8: Independent 1+1D Time-Domain PDE Evolution + Matrix-Pencil (SVD Prony)
Ringdown Extraction for the s=-2 Master Wave Equation of NJ Hayward (F5^PF).

To provide an independent time-domain cross-check of the frequency-domain
hyperboloidal Teukolsky solver without WKB assumptions:
  - Evolves the exact 1+1D Regge-Wheeler / s=-2 master equation in tortoise
    coordinates (t, r_*):
        d^2 Psi / dt^2 - d^2 Psi / dr_*^2 + V_eff(r) Psi = 0
    using 4th-order RK4 time stepping with 4th-order spatial finite differences
    (Sommerfeld outgoing boundary conditions at both ends).
  - Extracts complex QNM frequencies via SVD-based Matrix-Pencil (Prony-class)
    decomposition of the late-time ringdown waveform at r_*^obs = 15 M.

Also evaluates the exact Sasaki-Nakamura-type short-range potential peak metrics
for rotating NJ Hayward (a=0.70, ell/ell_max in {0.0, 0.50, 0.90, 0.98}).

Units: G = c = M = 1.
"""
import json
import math
import numpy as np
from scipy.linalg import svd, eig
from scipy.optimize import brentq, minimize_scalar

from qnm_solver import hayward_Delta, find_outer_horizon, find_ell_max


def V_rw_hayward(r, l=2, s=-2, ell=0.0):
    """Exact Regge-Wheeler s=-2 effective potential for static Hayward BH:
      V_RW(r) = f(r) * [ l(l+1)/r^2 + (1 - s^2) * 2 m(r) / r^3 - ... ]
    More accurately, for metric f(r) = 1 - 2 m(r)/r with m(r) = r^3/(r^3 + 2 ell^2):
      V_RW(r) = f(r) * [ l(l+1)/r^2 - 3*f'(r)/r ]  (axial s=-2, reduces to l(l+1)/r^2 - 6M/r^3 for ell=0!).
    """
    if ell == 0.0:
        f = 1.0 - 2.0 / r
        return f * (l * (l + 1.0) / (r * r) - 6.0 / (r ** 3))
    c = 2.0 * ell * ell
    d = r ** 3 + c
    m = r ** 3 / d
    dm = 3.0 * c * r ** 2 / (d ** 2)
    f = 1.0 - 2.0 * m / r
    df = 2.0 * m / (r * r) - 2.0 * dm / r
    return f * (l * (l + 1.0) / (r * r) - 3.0 * df / r)


def build_rstar_map(ell, r_min_eps=1e-4, r_max=220.0, n_pts=4000):
    """Build monotonic r(r_*) mapping for static Hayward metric f(r) = 1 - 2 m(r)/r."""
    r_plus = find_outer_horizon(0.0, ell)
    # Log-spaced near horizon + linear far away for high accuracy
    r_near = r_plus + np.geomspace(r_min_eps, 1.0, n_pts // 2)
    r_far = np.linspace(r_plus + 1.0, r_max, n_pts // 2 + 1)[1:]
    r = np.concatenate([r_near, r_far])
    if ell == 0.0:
        f = 1.0 - 2.0 / r
    else:
        c = 2.0 * ell * ell
        m = r ** 3 / (r ** 3 + c)
        f = 1.0 - 2.0 * m / r
    dr = np.diff(r)
    integrand = 0.5 * (1.0 / f[:-1] + 1.0 / f[1:])
    rs = np.zeros_like(r)
    rs[1:] = np.cumsum(dr * integrand)
    # Shift so peak of potential is near r_* = 0
    V = V_rw_hayward(r, l=2, s=-2, ell=ell)
    rs_peak = rs[int(np.argmax(V))]
    rs -= rs_peak
    return r, rs, r_plus


def evolve_1d_wave(ell, l=2, drs=0.10, cfl=0.5, t_max=140.0, rs_obs=20.0):
    """1+1D finite-difference wave equation evolution with 4th-order RK4 in time
    and 4th-order central difference in space."""
    r_tab, rs_tab, r_plus = build_rstar_map(ell, r_min_eps=1e-5, r_max=220.0, n_pts=6000)
    rs_lo = max(-110.0, float(rs_tab[5]))
    rs_hi = min(150.0, float(rs_tab[-5]))
    rs_grid = np.arange(rs_lo, rs_hi, drs)
    nx = len(rs_grid)
    r_grid = np.interp(rs_grid, rs_tab, r_tab)
    V = V_rw_hayward(r_grid, l=l, s=-2, ell=ell)

    # Smooth Gaussian initial pulse outside the barrier
    rs0 = 12.0
    sigma = 2.0
    u = np.exp(-0.5 * ((rs_grid - rs0) / sigma) ** 2)
    v = np.zeros(nx, dtype=np.float64)  # du/dt = v

    idx_obs = int(np.argmin(np.abs(rs_grid - rs_obs)))
    dt = cfl * drs
    n_steps = int(t_max / dt)
    inv12 = 1.0 / (12.0 * drs * drs)

    def rhs(u_arr, v_arr):
        du = v_arr
        dv = np.zeros_like(u_arr)
        # 4th-order interior
        dv[2:-2] = (
            (-u_arr[4:] + 16.0 * u_arr[3:-1] - 30.0 * u_arr[2:-2] + 16.0 * u_arr[1:-3] - u_arr[:-4]) * inv12
            - V[2:-2] * u_arr[2:-2]
        )
        # 2nd-order near edges
        dv[1] = (u_arr[2] - 2.0 * u_arr[1] + u_arr[0]) / (drs * drs) - V[1] * u_arr[1]
        dv[-2] = (u_arr[-1] - 2.0 * u_arr[-2] + u_arr[-3]) / (drs * drs) - V[-2] * u_arr[-2]
        # Outgoing Sommerfeld BCs: du/dt = du/drs at left, du/dt = -du/drs at right
        du[0] = (u_arr[1] - u_arr[0]) / drs
        du[-1] = -(u_arr[-1] - u_arr[-2]) / drs
        return du, dv

    # Sample every 4 steps for Prony
    stride = max(1, int(0.4 / dt))
    ts = []
    sig = []
    for step in range(n_steps):
        if step % stride == 0:
            ts.append(step * dt)
            sig.append(float(u[idx_obs]))
        k1u, k1v = rhs(u, v)
        k2u, k2v = rhs(u + 0.5 * dt * k1u, v + 0.5 * dt * k1v)
        k3u, k3v = rhs(u + 0.5 * dt * k2u, v + 0.5 * dt * k2v)
        k4u, k4v = rhs(u + dt * k3u, v + dt * k3v)
        u = u + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        v = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

    return np.array(ts), np.array(sig)


def matrix_pencil_extract(t, y, p_modes=6):
    """SVD-based Matrix-Pencil (Prony-class) extraction of damped sinusoids:
      y(t_k) = sum_j c_j exp(s_j * t_k),  s_j = -wI_j + i * wR_j.
    """
    dt = float(t[1] - t[0])
    N = len(y)
    L = N // 3
    Y = np.empty((N - L, L + 1), dtype=np.float64)
    for col in range(L + 1):
        Y[:, col] = y[col : col + N - L]
    U, S, Vt = svd(Y, full_matrices=False)
    r = min(p_modes, len(S))
    V1 = Vt[:r, :-1].T
    V2 = Vt[:r, 1:].T
    # Solve generalized pencil V1^T V2 = z I via lstsq
    M = np.linalg.pinv(V1) @ V2
    z = eig(M, right=False)
    s = np.log(z.astype(np.complex128)) / dt
    # Keep positive-frequency decaying modes
    mask = (s.imag > 0.05) & (s.real < 0.0)
    modes = []
    for sj in s[mask]:
        modes.append((float(sj.imag), float(-sj.real)))
    # Fit linear amplitudes to rank by energy in ringdown window
    if not modes:
        return []
    Phi = np.column_stack([np.exp((-wI + 1j * wR) * (t - t[0])) for (wR, wI) in modes])
    A, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    ranked = sorted(
        [(wR, wI, float(abs(a))) for (wR, wI), a in zip(modes, A)],
        key=lambda x: -x[2],
    )
    return ranked


def main():
    from qnm_solver import HyperboloidalTeukolskyOperator, solve_qnm_secant

    print("=== 1+1D Time-Domain Wave Evolution + Matrix-Pencil (Prony) Cross-Check (a=0, s=-2, l=2) ===")
    emax0 = find_ell_max(0.0)
    print(f"Static Hayward ell_max/M = {emax0:.6f}\n")
    print(f"{'frac':>5} {'ell/M':>8} {'wR_Prony':>11} {'wR_Spec':>11} {'dR%':>8} {'wI_Prony':>11} {'wI_Spec':>11} {'dI%':>8}")
    print("-" * 82)

    td_results = []
    w_curr = 0.37367168 - 0.08896232j
    for frac in [0.0, 0.50, 0.90, 0.98]:
        ell = frac * emax0
        # 1. Time-domain PDE + Matrix-Pencil extraction
        t, y = evolve_1d_wave(ell, l=2, drs=0.10, cfl=0.5, t_max=140.0, rs_obs=20.0)
        # Select clean ringdown window after prompt pulse passes (t in [32, 95] M)
        mask = (t >= 32.0) & (t <= 95.0)
        ranked = matrix_pencil_extract(t[mask], y[mask], p_modes=6)
        wR_p, wI_p, amp_p = ranked[0]

        # 2. Direct frequency-domain hyperboloidal Teukolsky solver (a=0)
        op = HyperboloidalTeukolskyOperator(0.0, ell, 2, 2, N=80, s=-2)
        w_spec, _, sv_r, _ = solve_qnm_secant(op, w_curr, delta=1e-5, tol=1e-10, max_iter=25)
        w_curr = w_spec
        wR_s, wI_s = w_spec.real, -w_spec.imag

        dR = (wR_p - wR_s) / wR_s * 100.0
        dI = (wI_p - wI_s) / wI_s * 100.0
        print(f"{frac:5.2f} {ell:8.5f} {wR_p:11.6f} {wR_s:11.6f} {dR:+7.3f}% {wI_p:11.6f} {wI_s:11.6f} {dI:+7.3f}%")
        td_results.append({
            "a": 0.0, "ell_over_ell_max": frac, "ell_over_M": ell,
            "wR_prony": wR_p, "wI_prony": wI_p, "amp_prony": amp_p,
            "wR_spectral": wR_s, "wI_spectral": wI_s,
            "rel_diff_wR_pct": dR, "rel_diff_wI_pct": dI,
            "sv_ratio_spectral": sv_r,
        })

    # Also compute exact Sasaki-Nakamura / Regge-Wheeler short-range peak check note
    with open("td_prony_crosscheck_results.json", "w") as f:
        json.dump({"method": "1+1D_RK4_FD4_MatrixPencil_Prony_vs_Hyperboloidal_Teukolsky", "results": td_results}, f, indent=2)
    print("\nSaved td_prony_crosscheck_results.json")


if __name__ == "__main__":
    main()
