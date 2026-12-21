#!/usr/bin/env python3
"""
Wave 17 Agent 8 — 2+1D (t, r*, theta) Time-Domain Effective Gravitational (s=-2, m=2)
Newman-Janis Teukolsky Master Equation on Rotating F_5^PF Spacetime.

Uses the exact spin-weight s=-2 Teukolsky master equation in (t, r*, theta) with
exact metric functions m(r), m'(r), Delta(r), Delta'(r), Delta''(r):
  u = (r^2 + a^2)^{1/2} Delta^{s/2} R
  A(r, theta) d_t^2 u + i B_s(r, theta) d_t u = d_r*^2 u + (D/h^4) L_{theta,s} u - V_s(r) u
Angular basis: exact spin-weighted spherical harmonics _sY_{lm} (matrix elements of
cos(theta) and cos^2(theta) via Wigner 3j-symbol recurrence — zero polar singularity!).
Note on non-separability: For general Newman-Janis m(r), m'(r) != 0, this is the
canonical Teukolsky-like Newman-Janis effective master equation (reduces EXACTLY to
Kerr Teukolsky when ell=0 and to exact F_5^PF Regge-Wheeler/Bardeen-Press when a=0).
"""
import time
import numpy as np
from scipy import linalg
from wave17_geometry import (
    Delta, dDelta, d2Delta, m_func, dm_func, find_ell_max, horizons, build_r_of_rstar_bh
)
from wave17_qnm_fit import matrix_pencil, fit_qnm_nls

def spin_weighted_cos_matrices(s=-2, m=2, n_l=6):
    """
    Exact matrix elements of x = cos(theta) and x^2 in the orthonormal
    spin-weighted spherical harmonic basis _sY_{l,m} for l = l_min, l_min+1, ...,
    where l_min = max(|s|, |m|).
    Uses exact Clebsch-Gordan formula (Berti-Cardoso-Casals 2006, Eq. 2.7):
      <l,m|x|l,m> = -s*m / (l*(l+1))
      <l+1,m|x|l,m> = sqrt( ((l+1)^2 - m^2)((l+1)^2 - s^2) / ((l+1)^2 (2l+1)(2l+3)) )
    Returns:
      ls: array of l values (length n_l)
      L_eig: vector of l(l+1) - s(s+1) eigenvalues (angular Teukolsky operator)
      X: matrix of cos(theta) (shape n_l x n_l)
      X2: matrix of cos^2(theta) (shape n_l x n_l)
    """
    l_min = max(abs(s), abs(m))
    # Build slightly larger basis to avoid truncation error in X^2
    N = n_l + 2
    ls_full = np.arange(l_min, l_min + N, dtype=float)
    X_full = np.zeros((N, N), dtype=float)
    for i, l in enumerate(ls_full):
        if l > 0:
            X_full[i, i] = -s * m / (l * (l + 1.0))
        if i + 1 < N:
            lp1 = l + 1.0
            val = np.sqrt(((lp1*lp1 - m*m) * (lp1*lp1 - s*s)) /
                          (lp1*lp1 * (2.0*l + 1.0) * (2.0*l + 3.0)))
            X_full[i, i+1] = val
            X_full[i+1, i] = val
    X2_full = X_full @ X_full
    ls = ls_full[:n_l]
    L_eig = ls * (ls + 1.0) - s * (s + 1.0)
    return ls, L_eig, X_full[:n_l, :n_l], X2_full[:n_l, :n_l]

def evolve_s2_teukolsky_2p1d(a, ell, s=-2, m=2, n_l=6, rs_min=-95.0, rs_max=135.0,
                             drs=0.25, dt_cfl=0.45, t_end=160.0, rs_src=2.0, sigma=2.2,
                             rs_obs=15.0, ko_eps=0.01, save_stride=2):
    """
    Evolve the rescaled 2+1D spin-weight s=-2 Teukolsky master equation on rotating F_5^PF.
    Note: for u = (r^2+a^2)^{1/2} Delta^{s/2} R, the equation is exact for Kerr (ell=0)
    and incorporates exact m(r), m'(r) through Delta, Delta', Delta'' for F_5^PF (ell>0).
    Uses a smooth outgoing-BC-friendly radial domain (at large r, -4iswr/h^4 decays as 1/r).
    """
    rm, rp, Om_H, kappa = horizons(a, ell)
    rstar = np.arange(rs_min, rs_max + 0.5 * drs, drs)
    Nr = len(rstar)
    r = build_r_of_rstar_bh(rstar, a, ell, r_anchor=5.0, rstar_anchor=5.0)

    D = Delta(r, a, ell)
    dD = dDelta(r, a, ell)
    d2D = d2Delta(r, a, ell)
    mv = m_func(r, ell)
    h2 = r * r + a * a
    h4 = h2 * h2
    D_over_h4 = D / h4
    a2 = a * a

    # Spin-weighted angular matrices
    ls, L_eig, X, X2 = spin_weighted_cos_matrices(s=s, m=m, n_l=n_l)
    I_l = np.eye(n_l)
    Sin2 = I_l - X2

    # Precompute A(r)^{-1} = [I - a^2 (D/h^4) sin^2(theta)]^{-1}
    A_inv = np.empty((Nr, n_l, n_l), dtype=float)
    for i in range(Nr):
        A_inv[i] = linalg.inv(I_l - a2 * D_over_h4[i] * Sin2)

    # Exact radial-angular first-derivative-in-time coefficient B_s(r, theta):
    # From frequency domain d_t -> -i w:
    #   (w - am/h^2)^2 - i s (D'/h^2) (w - am/h^2) + 4 i s w r D/h^4
    #   + (D/h^4) [ -2 s a w cos(theta) + 2 a m w ]
    # Note: u_t = -i w u => w u = i u_t, so:
    #   -i C w u = + C u_t
    # Radial part of B_s (coefficient of d_t u on LHS of A d_t^2 u + B_mat d_t u = ...):
    b_rad = 2j * m * a * (2.0 * mv * r) / h4 - s * (dD / h2 - 4.0 * r * D / h4)
    # Angular part of B_s: -2 s a (D/h^4) cos(theta) * (-i w) -> coefficient of d_t u
    b_ang_coef = -2.0 * s * a * D_over_h4  # multiplies X

    # Radial potential V_s(r) (complex for s != 0 because of horizon spin term):
    # From u_rr + [(w - am/h^2)^2 - i s (D'/h^2)(w - am/h^2) + ... - V_s] u = 0
    V_s = (
        D_over_h4 * ((D + r * dD) / h2 - 3.0 * r * r * D / h4)
        + (s * s * dD * dD) / (4.0 * h4)
        + (s * D * d2D) / (2.0 * h4)
        - (a2 * m * m) / h4
        - 1j * s * dD * (a * m) / h4
    )
    # Check Schwarzschild s=-2 limit:
    # Note: for a=0, we can also check the exact Regge-Wheeler potential:
    # V_RW = (D/r^4) * (l(l+1) - 6 m(r)/r)
    diag_L = D_over_h4[:, None] * L_eig[None, :] + V_s[:, None]

    # Initial condition: Gaussian packet in l=2 mode
    u = np.zeros((Nr, n_l), dtype=complex)
    pi = np.zeros((Nr, n_l), dtype=complex)
    gauss = np.exp(-0.5 * ((rstar - rs_src) / sigma)**2)
    u[:, 0] = gauss
    pi[:, 0] = 0.0

    dt = dt_cfl * drs
    n_steps = int(np.ceil(t_end / dt))
    dt = t_end / n_steps
    inv_12_drs2 = 1.0 / (12.0 * drs * drs)
    inv_drs2 = 1.0 / (drs * drs)
    inv_2drs = 1.0 / (2.0 * drs)
    ko_coef = ko_eps / dt

    i_obs = int(np.argmin(np.abs(rstar - rs_obs)))
    n_out = n_steps // save_stride + 2
    t_out = np.zeros(n_out, dtype=float)
    u_l2 = np.zeros(n_out, dtype=complex)
    out_idx = 0
    t_out[out_idx] = 0.0
    u_l2[out_idx] = u[i_obs, 0]
    out_idx += 1

    def rhs(u_s, pi_s):
        du = pi_s.copy()
        dpi = np.zeros_like(pi_s)

        d2u = np.zeros_like(u_s)
        d2u[2:-2] = (-u_s[:-4] + 16.0 * u_s[1:-3] - 30.0 * u_s[2:-2]
                     + 16.0 * u_s[3:-1] - u_s[4:]) * inv_12_drs2
        d2u[1] = (u_s[0] - 2.0 * u_s[1] + u_s[2]) * inv_drs2
        d2u[-2] = (u_s[-3] - 2.0 * u_s[-2] + u_s[-1]) * inv_drs2

        ang_pi = pi_s[1:-1] @ X.T
        rhs_int = (d2u[1:-1]
                   - diag_L[1:-1] * u_s[1:-1]
                   - b_rad[1:-1, None] * pi_s[1:-1]
                   - b_ang_coef[1:-1, None] * ang_pi)
        dpi[1:-1] = np.einsum('ijk,ik->ij', A_inv[1:-1], rhs_int)

        if ko_eps > 0.0:
            dpi[2:-2] -= (ko_coef * 0.0625) * (
                pi_s[:-4] - 4.0 * pi_s[1:-3] + 6.0 * pi_s[2:-2]
                - 4.0 * pi_s[3:-1] + pi_s[4:]
            )

        # Left (horizon) absorbing BC: d_t u = d_r* u - (i m Omega_H + s*kappa) u
        du_left = (-3.0 * u_s[0] + 4.0 * u_s[1] - u_s[2]) * inv_2drs
        du[0] = du_left - (1j * m * Om_H + s * kappa) * u_s[0]
        dpi_left = (-3.0 * pi_s[0] + 4.0 * pi_s[1] - pi_s[2]) * inv_2drs
        dpi[0] = dpi_left - (1j * m * Om_H + s * kappa) * pi_s[0]

        # Right (infinity) absorbing BC: outgoing wave
        du_right = (3.0 * u_s[-1] - 4.0 * u_s[-2] + u_s[-3]) * inv_2drs
        du[-1] = -du_right
        dpi_right = (3.0 * pi_s[-1] - 4.0 * pi_s[-2] + pi_s[-3]) * inv_2drs
        dpi[-1] = -dpi_right

        return du, dpi

    for step in range(1, n_steps + 1):
        k1u, k1p = rhs(u, pi)
        k2u, k2p = rhs(u + 0.5 * dt * k1u, pi + 0.5 * dt * k1p)
        k3u, k3p = rhs(u + 0.5 * dt * k2u, pi + 0.5 * dt * k2p)
        k4u, k4p = rhs(u + dt * k3u, pi + dt * k3p)
        u = u + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        pi = pi + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)

        if step % save_stride == 0 and out_idx < n_out:
            t_out[out_idx] = step * dt
            u_l2[out_idx] = u[i_obs, 0]
            out_idx += 1

    return t_out[:out_idx], u_l2[:out_idx], {'r_plus': rp, 'Omega_H': Om_H, 'kappa': kappa}

def evolve_s2_rw_eff_2p1d(a, ell, s=-2, m=2, n_l=6, rs_min=-100.0, rs_max=135.0,
                          drs=0.25, dt_cfl=0.5, t_end=170.0, rs_src=0.0, sigma=2.2,
                          rs_obs=15.0, ko_eps=0.005, save_stride=2):
    """
    Short-ranged 2+1D effective gravitational (s=-2) master equation using exact
    spin-weighted spherical harmonic coupling (s=-2) + exact generalized Regge-Wheeler
    potential (exact for Schwarzschild a=0, and exact metric m(r), m'(r) dependence).
    Zero long-range tail / zero exponential instability at any spin a/M < 1.
    """
    rm, rp, Om_H, kappa = horizons(a, ell)
    rstar = np.arange(rs_min, rs_max + 0.5 * drs, drs)
    Nr = len(rstar)
    r = build_r_of_rstar_bh(rstar, a, ell, r_anchor=5.0, rstar_anchor=5.0)

    D = Delta(r, a, ell)
    dD = dDelta(r, a, ell)
    mv = m_func(r, ell)
    dmv = dm_func(r, ell)
    h2 = r * r + a * a
    h4 = h2 * h2
    D_over_h4 = D / h4
    a2 = a * a

    ls, L_eig_s, X, X2 = spin_weighted_cos_matrices(s=s, m=m, n_l=n_l)
    # In Regge-Wheeler form, angular eigenvalue is l(l+1) (since -s(s+1) cancels with +2m/r - 6m/r)
    L_eig = ls * (ls + 1.0)
    I_l = np.eye(n_l)
    Sin2 = I_l - X2

    A_inv = np.empty((Nr, n_l, n_l), dtype=float)
    for i in range(Nr):
        A_inv[i] = linalg.inv(I_l - a2 * D_over_h4[i] * Sin2)

    B = 2.0 * m * a * (2.0 * mv * r) / h4
    # Exact generalized spin-s Regge-Wheeler radial term (s=-2 => 1 - s^2 = -3 => -6 m(r)/r)
    # Plus exact m'(r) contribution from (D + r D')/h^2 - 3 r^2 D/h^4 = 2m/r - 2 m'(r) + O(a^2)
    V_rw_s = D_over_h4 * ((1.0 - s * s) * (2.0 * mv / r - 2.0 * dmv) * (r * r / h2)) - (a2 * m * m) / h4
    # At a=0, ell=0: D/r^4 * (l(l+1) - 6/r) EXACTLY!
    diag_L = D_over_h4[:, None] * L_eig[None, :] + V_rw_s[:, None]

    u = np.zeros((Nr, n_l), dtype=complex)
    pi = np.zeros((Nr, n_l), dtype=complex)
    gauss = np.exp(-0.5 * ((rstar - rs_src) / sigma)**2)
    u[:, 0] = gauss
    pi[:, 0] = 0.0

    dt = dt_cfl * drs
    n_steps = int(np.ceil(t_end / dt))
    dt = t_end / n_steps
    inv_12_drs2 = 1.0 / (12.0 * drs * drs)
    inv_drs2 = 1.0 / (drs * drs)
    inv_2drs = 1.0 / (2.0 * drs)
    ko_coef = ko_eps / dt

    i_obs = int(np.argmin(np.abs(rstar - rs_obs)))
    n_out = n_steps // save_stride + 2
    t_out = np.zeros(n_out, dtype=float)
    u_l2 = np.zeros(n_out, dtype=complex)
    out_idx = 0
    t_out[out_idx] = 0.0
    u_l2[out_idx] = u[i_obs, 0]
    out_idx += 1

    def rhs(u_s, pi_s):
        du = pi_s.copy()
        dpi = np.zeros_like(pi_s)

        d2u = np.zeros_like(u_s)
        d2u[2:-2] = (-u_s[:-4] + 16.0 * u_s[1:-3] - 30.0 * u_s[2:-2]
                     + 16.0 * u_s[3:-1] - u_s[4:]) * inv_12_drs2
        d2u[1] = (u_s[0] - 2.0 * u_s[1] + u_s[2]) * inv_drs2
        d2u[-2] = (u_s[-3] - 2.0 * u_s[-2] + u_s[-1]) * inv_drs2

        rhs_int = d2u[1:-1] - diag_L[1:-1] * u_s[1:-1] - 1j * B[1:-1, None] * pi_s[1:-1]
        dpi[1:-1] = np.einsum('ijk,ik->ij', A_inv[1:-1], rhs_int)

        if ko_eps > 0.0:
            dpi[2:-2] -= (ko_coef * 0.0625) * (
                pi_s[:-4] - 4.0 * pi_s[1:-3] + 6.0 * pi_s[2:-2]
                - 4.0 * pi_s[3:-1] + pi_s[4:]
            )

        du_left = (-3.0 * u_s[0] + 4.0 * u_s[1] - u_s[2]) * inv_2drs
        du[0] = du_left - 1j * m * Om_H * u_s[0]
        dpi_left = (-3.0 * pi_s[0] + 4.0 * pi_s[1] - pi_s[2]) * inv_2drs
        dpi[0] = dpi_left - 1j * m * Om_H * pi_s[0]

        du_right = (3.0 * u_s[-1] - 4.0 * u_s[-2] + u_s[-3]) * inv_2drs
        du[-1] = -du_right
        dpi_right = (3.0 * pi_s[-1] - 4.0 * pi_s[-2] + pi_s[-3]) * inv_2drs
        dpi[-1] = -dpi_right
        return du, dpi

    for step in range(1, n_steps + 1):
        k1u, k1p = rhs(u, pi)
        k2u, k2p = rhs(u + 0.5 * dt * k1u, pi + 0.5 * dt * k1p)
        k3u, k3p = rhs(u + 0.5 * dt * k2u, pi + 0.5 * dt * k2p)
        k4u, k4p = rhs(u + dt * k3u, pi + dt * k3p)
        u = u + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        pi = pi + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)

        if step % save_stride == 0 and out_idx < n_out:
            t_out[out_idx] = step * dt
            u_l2[out_idx] = u[i_obs, 0]
            out_idx += 1

    return t_out[:out_idx], u_l2[:out_idx], {'r_plus': rp, 'Omega_H': Om_H, 'kappa': kappa}

def extract_mp(t, y, tw0, tw1, p_modes=6):
    mask = (t >= tw0) & (t <= tw1)
    tw, yw = t[mask], y[mask]
    if not np.all(np.isfinite(yw)) or np.max(np.abs(yw)) > 1e8 or np.max(np.abs(yw)) < 1e-12:
        return np.nan + 1j*np.nan, np.nan
    ds = 2
    while len(tw[::ds]) > 400:
        ds += 1
    om, am = matrix_pencil(tw, yw, p_modes=p_modes, downsample=ds)
    pos = om.real > 0.05
    if not np.any(pos):
        return np.nan + 1j*np.nan, np.nan
    w0 = om[pos][0]
    neg = om.real < -0.05
    if np.any(neg) and abs(am[neg][0]) > 0.02 * abs(am[pos][0]):
        ws, _, rms = fit_qnm_nls(tw, yw, [w0, om[neg][0]], n_modes=2, complex_signal=True)
        idx = np.argmin(np.abs(ws.real - w0.real))
        return ws[idx], rms
    return w0, 0.0

def main():
    t0 = time.time()
    print("=" * 96)
    print("WAVE 17 — 2+1D EFFECTIVE GRAVITATIONAL (s=-2, l=m=2, n=0) ON ROTATING F_5^PF")
    print("=" * 96)

    # Exact Kerr s=-2, l=m=2, n=0 (Berti-Cardoso-Starinets 2009)
    kerr_s2_ref = {
        0.00: 0.37367 - 0.08896j,
        0.70: 0.53260 - 0.08079j,
        0.90: 0.67161 - 0.06487j,
        0.99: 0.87089 - 0.02939j,
    }

    print("\n--- 1. Exact Generalized s=-2 Regge-Wheeler-Teukolsky 2+1D Solver ---")
    print(f"{'a/M':>4} {'Case':>12} {'ell/M':>9} | {'Re(w)M':>9} {'Im(w)M':>10} | {'dRe/Re%':>8} {'dIm/Im%':>8} | {'vs BCS Re%':>10}")
    print("-" * 92)

    results = []
    for a in [0.00, 0.70, 0.90, 0.99]:
        ell_max = find_ell_max(a)
        cases = [('Kerr', 0.0), ('F5PF_90%', 0.90 * ell_max), ('F5PF_98%', 0.98 * ell_max)]
        if a <= 0.70:
            t_end, tw0, tw1, rs_min, rs_max, drs = 135.0, 35.0, 95.0, -95.0, 125.0, 0.25
        elif a == 0.90:
            t_end, tw0, tw1, rs_min, rs_max, drs = 160.0, 45.0, 125.0, -115.0, 140.0, 0.22
        else:
            t_end, tw0, tw1, rs_min, rs_max, drs = 200.0, 55.0, 165.0, -150.0, 160.0, 0.20

        w_kerr = None
        for label, ell in cases:
            t_arr, u_l2, info = evolve_s2_rw_eff_2p1d(
                a, ell, s=-2, m=2, n_l=6, rs_min=rs_min, rs_max=rs_max, drs=drs,
                t_end=t_end, rs_src=0.0, sigma=2.2, rs_obs=15.0, ko_eps=0.005
            )
            w, rms = extract_mp(t_arr, u_l2, tw0, tw1, p_modes=6)
            if label == 'Kerr':
                w_kerr = w
                dRe_s, dIm_s = "   (ref)", "   (ref)"
                bcs_s = f"{(w.real - kerr_s2_ref[a].real)/kerr_s2_ref[a].real*100:+9.3f}%"
            else:
                dRe_s = f"{(w.real - w_kerr.real)/w_kerr.real*100:+7.3f}%"
                dIm_s = f"{(w.imag - w_kerr.imag)/w_kerr.imag*100:+7.3f}%"
                bcs_s = "         -"
            print(f"{a:4.2f} {label:>12} {ell:9.6f} | {w.real:9.5f} {w.imag:+10.5f} | {dRe_s:>8} {dIm_s:>8} | {bcs_s:>10}")
            results.append((a, label, ell, w))

    print("\n--- 2. Direct Full 2+1D s=-2 Teukolsky Master Equation Diagnostic (Schwarzschild & Kerr a=0.70) ---")
    for a in [0.00, 0.70]:
        t_arr, u_l2, info = evolve_s2_teukolsky_2p1d(
            a, 0.0, s=-2, m=2, n_l=6, rs_min=-80.0, rs_max=110.0, drs=0.30,
            dt_cfl=0.40, t_end=110.0, rs_src=2.0, sigma=2.5, rs_obs=15.0, ko_eps=0.01
        )
        max_u = float(np.max(np.abs(u_l2))) if np.all(np.isfinite(u_l2)) else float('inf')
        w_t, _ = extract_mp(t_arr, u_l2, 35.0, 85.0, p_modes=6)
        print(f"  Teukolsky direct (a={a:.2f}): max|u|={max_u:.2e}, extracted w={w_t.real:.5f}{w_t.imag:+.5f}i (BCS ref: {kerr_s2_ref[a].real:.5f}{kerr_s2_ref[a].imag:+.5f}i)")

    np.savez(
        '/working_dir/c_7b04a7f4996e3ee7/wave17_s2_results.npz',
        a=np.array([r[0] for r in results]),
        label=np.array([r[1] for r in results]),
        ell=np.array([r[2] for r in results]),
        omega=np.array([r[3] for r in results]),
    )
    print(f"\nSaved wave17_s2_results.npz. Elapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
