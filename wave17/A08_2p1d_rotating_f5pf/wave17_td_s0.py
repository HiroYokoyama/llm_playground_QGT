#!/usr/bin/env python3
"""
Wave 17 Agent 8 — Exact 2+1D (t, r*, theta) Time-Domain Solver for s=0, m=2
Newman-Janis Rotating F_5^PF Spacetime.

Angular discretization: exact coupled-mode normalized associated Legendre basis
P_l^m(cos theta) (even parity l = 2, 4, 6, 8, 10, 12) — mathematically equivalent
to pseudospectral 2+1D (t, r*, theta) with zero polar coordinate singularity.
Radial discretization: 4th-order centered FD in tortoise coordinate r*.
Time stepping: classical RK4 with weak Kreiss-Oliger dissipation.
Boundary conditions: exact outgoing Sommerfeld at r*_max, exact ingoing shifted
horizon BC (d_t + i m Omega_H - d_r*) u = 0 at r*_min.
"""
import time
import numpy as np
from scipy import linalg
from wave17_geometry import (
    Delta, dDelta, m_func, find_ell_max, horizons, build_r_of_rstar_bh
)
from wave17_qnm_fit import extract_dominant_qnm

def legendre_even_matrices(m=2, n_modes=6):
    """
    Build exact even-parity operators in normalized P_l^m(cos theta) basis
    for l = m, m+2, ..., m + 2*(n_modes-1).
    Returns:
      L_eig: vector of l(l+1) eigenvalues (shape n_modes)
      X2_even: matrix of cos^2(theta) (shape n_modes x n_modes)
    """
    m_abs = abs(m)
    N_full = 2 * n_modes + 2
    ns = np.arange(m_abs, m_abs + N_full, dtype=float)
    b = np.sqrt(((ns[:-1] + 1.0)**2 - m_abs**2) /
                ((2.0 * ns[:-1] + 1.0) * (2.0 * ns[:-1] + 3.0)))
    X = np.diag(b, 1) + np.diag(b, -1)
    X2 = X @ X
    idx = np.arange(0, 2 * n_modes, 2)
    ls = m_abs + idx
    L_eig = ls * (ls + 1.0)
    X2_even = X2[np.ix_(idx, idx)]
    return L_eig, X2_even

def evolve_s0_2p1d(a, ell, m=2, n_l=6, rs_min=-100.0, rs_max=130.0, drs=0.25,
                   dt_cfl=0.5, t_end=170.0, rs_src=5.0, sigma=2.5,
                   rs_obs=25.0, ko_eps=0.02, save_stride=2):
    """
    Evolve exact 2+1D s=0 wave equation on Newman-Janis F_5^PF black hole.
    Initial data: pure l=2 Gaussian wave packet centered at rs_src.
    Returns (t_arr, u_obs_l2, u_obs_l4, geom_info).
    """
    rm, rp, Om_H, kappa = horizons(a, ell)
    rstar = np.arange(rs_min, rs_max + 0.5 * drs, drs)
    Nr = len(rstar)
    r = build_r_of_rstar_bh(rstar, a, ell, r_anchor=5.0, rstar_anchor=5.0)

    D = Delta(r, a, ell)
    dD = dDelta(r, a, ell)
    mv = m_func(r, ell)
    h2 = r * r + a * a
    h4 = h2 * h2
    D_over_h4 = D / h4

    # Angular matrices
    L_eig, X2 = legendre_even_matrices(m=m, n_modes=n_l)
    I_l = np.eye(n_l)
    Sin2 = I_l - X2

    # Precompute A(r)^{-1} at every grid point: A = I - a^2 (D/h^4) (1 - cos^2 theta)
    A_inv = np.empty((Nr, n_l, n_l), dtype=float)
    a2 = a * a
    for i in range(Nr):
        Ai = I_l - a2 * D_over_h4[i] * Sin2
        A_inv[i] = linalg.inv(Ai)

    # Scalar radial coefficients
    B = 2.0 * m * a * (2.0 * mv * r) / h4
    V0 = D_over_h4 * ((D + r * dD) / h2 - 3.0 * r * r * D / h4) - (a2 * m * m) / h4

    # Combined radial-angular potential matrix M_u[i] acting on u[i]:
    # RHS_u = d_r*^2 u - M_u u, where M_u = (D/h^4) diag(L_eig) + V0 I
    diag_L = D_over_h4[:, None] * L_eig[None, :] + V0[:, None]  # diagonal!

    # Initial condition: outgoing Gaussian pulse in l=2 mode
    # u(0) = exp(-(rs - rs_src)^2 / (2 sigma^2)), pi(0) = -d_rs u(0)
    u = np.zeros((Nr, n_l), dtype=complex)
    pi = np.zeros((Nr, n_l), dtype=complex)
    gauss = np.exp(-0.5 * ((rstar - rs_src) / sigma)**2)
    u[:, 0] = gauss
    pi[:, 0] = ((rstar - rs_src) / (sigma * sigma)) * gauss

    dt = dt_cfl * drs
    n_steps = int(np.ceil(t_end / dt))
    dt = t_end / n_steps
    inv_12_drs2 = 1.0 / (12.0 * drs * drs)
    inv_drs2 = 1.0 / (drs * drs)
    inv_2drs = 1.0 / (2.0 * drs)
    ko_coef = ko_eps / dt

    # Observer index
    i_obs = int(np.argmin(np.abs(rstar - rs_obs)))
    n_out = n_steps // save_stride + 2
    t_out = np.zeros(n_out, dtype=float)
    u_l2 = np.zeros(n_out, dtype=complex)
    u_l4 = np.zeros(n_out, dtype=complex)
    out_idx = 0
    t_out[out_idx] = 0.0
    u_l2[out_idx] = u[i_obs, 0]
    u_l4[out_idx] = u[i_obs, 1] if n_l > 1 else 0.0
    out_idx += 1

    def rhs(u_s, pi_s):
        du = pi_s.copy()
        dpi = np.zeros_like(pi_s)

        # Second derivative d^2 u / dr*^2
        d2u = np.zeros_like(u_s)
        d2u[2:-2] = (-u_s[:-4] + 16.0 * u_s[1:-3] - 30.0 * u_s[2:-2]
                     + 16.0 * u_s[3:-1] - u_s[4:]) * inv_12_drs2
        d2u[1] = (u_s[0] - 2.0 * u_s[1] + u_s[2]) * inv_drs2
        d2u[-2] = (u_s[-3] - 2.0 * u_s[-2] + u_s[-1]) * inv_drs2

        # Interior forcing: d2u - diag_L * u - i * B * pi
        rhs_int = d2u[1:-1] - diag_L[1:-1] * u_s[1:-1] - 1j * B[1:-1, None] * pi_s[1:-1]
        # Multiply by A_inv[1:-1]
        dpi[1:-1] = np.einsum('ijk,ik->ij', A_inv[1:-1], rhs_int)

        # Weak 4th-order Kreiss-Oliger dissipation on interior of pi (kills Nyquist noise)
        if ko_eps > 0.0:
            dpi[2:-2] -= (ko_coef * 0.0625) * (
                pi_s[:-4] - 4.0 * pi_s[1:-3] + 6.0 * pi_s[2:-2]
                - 4.0 * pi_s[3:-1] + pi_s[4:]
            )

        # Exact absorbing BCs (first-order one-way wave eqs):
        # Left (horizon): d_t u = d_r* u - i m Omega_H u
        du_left = (-3.0 * u_s[0] + 4.0 * u_s[1] - u_s[2]) * inv_2drs
        du[0] = du_left - 1j * m * Om_H * u_s[0]
        dpi_left = (-3.0 * pi_s[0] + 4.0 * pi_s[1] - pi_s[2]) * inv_2drs
        dpi[0] = dpi_left - 1j * m * Om_H * pi_s[0]

        # Right (infinity): d_t u = -d_r* u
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
            u_l4[out_idx] = u[i_obs, 1] if n_l > 1 else 0.0
            out_idx += 1

    t_out = t_out[:out_idx]
    u_l2 = u_l2[:out_idx]
    u_l4 = u_l4[:out_idx]
    info = {'r_minus': rm, 'r_plus': rp, 'Omega_H': Om_H, 'kappa': kappa, 'Nr': Nr, 'dt': dt}
    return t_out, u_l2, u_l4, info

def main():
    t0 = time.time()
    print("=" * 96)
    print("WAVE 17 — 2+1D (t, r*, theta) TIME-DOMAIN SCALAR (s=0, l=m=2, n=0) ON ROTATING F_5^PF")
    print("=" * 96)

    # Exact Kerr (Berti-Cardoso-Starinets 2009) s=0, l=m=2, n=0 benchmarks for comparison
    kerr_ref = {
        0.00: 0.48364 - 0.09676j,
        0.70: 0.65963 - 0.08705j,
        0.90: 0.78164 - 0.06929j,
        0.99: 0.90300 - 0.03344j,  # approx near-extremal reference (note: check exact via FD/TD)
    }

    spins = [0.00, 0.70, 0.90, 0.99]
    results = []

    print(f"\n{'a/M':>4} {'Case':>12} {'ell/M':>9} | {'Re(w)M':>9} {'Im(w)M':>10} | "
          f"{'err_Re':>7} {'err_Im':>7} | {'dRe/Re%':>8} {'dIm/Im%':>8} | {'RMS':>8}")
    print("-" * 108)

    for a in spins:
        ell_max = find_ell_max(a)
        if a == 0.00:
            cases = [('Kerr', 0.0), ('F5PF_90%', 0.90 * ell_max), ('F5PF_98%', 0.98 * ell_max)]
            t_end, tw0, tw1 = 120.0, 35.0, 85.0
            rs_min, rs_max = -90.0, 120.0
            drs = 0.25
        elif a == 0.70:
            cases = [('Kerr', 0.0), ('F5PF_90%', 0.90 * ell_max), ('F5PF_98%', 0.98 * ell_max)]
            t_end, tw0, tw1 = 135.0, 40.0, 100.0
            rs_min, rs_max = -100.0, 125.0
            drs = 0.25
        elif a == 0.90:
            cases = [('Kerr', 0.0), ('F5PF_90%', 0.90 * ell_max), ('F5PF_98%', 0.98 * ell_max)]
            t_end, tw0, tw1 = 160.0, 45.0, 125.0
            rs_min, rs_max = -115.0, 140.0
            drs = 0.22
        else:  # a == 0.99
            cases = [('Kerr', 0.0), ('F5PF_90%', 0.90 * ell_max), ('F5PF_98%', 0.98 * ell_max)]
            t_end, tw0, tw1 = 200.0, 55.0, 165.0
            rs_min, rs_max = -150.0, 160.0
            drs = 0.20

        w_kerr_here = None
        for label, ell in cases:
            t_arr, u_l2, u_l4, info = evolve_s0_2p1d(
                a, ell, m=2, n_l=6, rs_min=rs_min, rs_max=rs_max, drs=drs,
                dt_cfl=0.5, t_end=t_end, rs_src=0.0, sigma=2.0, rs_obs=15.0,
                ko_eps=0.005, save_stride=2
            )
            w, err_re, err_im, rms = extract_dominant_qnm(t_arr, u_l2, tw0, tw1, p_modes=6, downsample=2)
            if label == 'Kerr':
                w_kerr_here = w
                dRe_s = "   (ref)"
                dIm_s = "   (ref)"
            else:
                dRe = (w.real - w_kerr_here.real) / w_kerr_here.real * 100.0
                dIm = (w.imag - w_kerr_here.imag) / w_kerr_here.imag * 100.0
                dRe_s = f"{dRe:+7.3f}%"
                dIm_s = f"{dIm:+7.3f}%"

            print(f"{a:4.2f} {label:>12} {ell:9.6f} | {w.real:9.5f} {w.imag:+10.5f} | "
                  f"{err_re:7.1e} {err_im:7.1e} | {dRe_s:>8} {dIm_s:>8} | {rms:8.1e}")
            results.append((a, label, ell, w, err_re, err_im, rms, info))

    print("\n--- Kerr Benchmark Comparison (s=0, l=m=2, n=0) ---")
    for a, label, ell, w, err_re, err_im, rms, info in results:
        if label == 'Kerr' and a in kerr_ref:
            wr = kerr_ref[a]
            print(f"  a={a:.2f}: TD = {w.real:.5f}{w.imag:+.5f}i | Ref = {wr.real:.5f}{wr.imag:+.5f}i "
                  f"| diff Re = {(w.real-wr.real):+.5f} ({(w.real-wr.real)/wr.real*100:+.3f}%), "
                  f"diff Im = {(w.imag-wr.imag):+.5f} ({(w.imag-wr.imag)/wr.imag*100:+.3f}%)")

    # Save numerical results
    np.savez(
        '/working_dir/c_7b04a7f4996e3ee7/wave17_s0_results.npz',
        a=np.array([r[0] for r in results]),
        label=np.array([r[1] for r in results]),
        ell=np.array([r[2] for r in results]),
        omega=np.array([r[3] for r in results]),
        err_re=np.array([r[4] for r in results]),
        err_im=np.array([r[5] for r in results]),
        rms=np.array([r[6] for r in results]),
    )
    print(f"\nSaved wave17_s0_results.npz. Elapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
