#!/usr/bin/env python3
"""
Wave 17 Agent 8 — 2+1D Time-Domain Horizonless Ergoregion Instability Evolution
Newman-Janis over-spinning F_5^PF: a/M = 0.99, ell/M = 0.05 (a_max = 0.975, Delta > 0 everywhere).

Boundary conditions:
  - Regular center at r = 0 (r* = 0): Dirichlet u(0) = 0 and Neumann d_r* u(0) = 0
  - Outgoing Sommerfeld absorbing BC at r*_max
Evolves a localized Gaussian packet inside the ergoregion cavity for T = 800 M
with minimal dissipation to directly observe trapped ergoregion ringing / echo train,
extract Re(omega)*M (cross-check Wave 16 Agent 8: 0.795 - 0.803), and measure/bound
the late-time growth rate Im(omega)*M.
"""
import time
import numpy as np
from scipy import linalg, signal
from wave17_geometry import Delta, dDelta, m_func, build_r_of_rstar_horizonless
from wave17_td_s0 import legendre_even_matrices
from wave17_qnm_fit import matrix_pencil

def evolve_ergoregion_2p1d(a=0.99, ell=0.05, bc='dirichlet', m=2, n_l=6,
                           drs=0.15, r_max_target=250.0, dt_cfl=0.45, t_end=800.0,
                           r_src=1.2, sigma=0.5, r_obs=10.0, ko_eps=0.0, save_stride=2):
    rstar, r = build_r_of_rstar_horizonless(a, ell, drs=drs, r_max_target=r_max_target)
    Nr = len(rstar)
    D = Delta(r, a, ell)
    dD = dDelta(r, a, ell)
    mv = m_func(r, ell)
    h2 = r * r + a * a
    h4 = h2 * h2
    D_over_h4 = D / h4
    a2 = a * a

    L_eig, X2 = legendre_even_matrices(m=m, n_modes=n_l)
    I_l = np.eye(n_l)
    Sin2 = I_l - X2

    A_inv = np.empty((Nr, n_l, n_l), dtype=float)
    for i in range(Nr):
        A_inv[i] = linalg.inv(I_l - a2 * D_over_h4[i] * Sin2)

    B = 2.0 * m * a * (2.0 * mv * r) / h4
    V0 = D_over_h4 * ((D + r * dD) / h2 - 3.0 * r * r * D / h4) - (a2 * m * m) / h4
    diag_L = D_over_h4[:, None] * L_eig[None, :] + V0[:, None]

    # Initial packet centered inside the ergoregion cavity
    rs_src = float(np.interp(r_src, r, rstar))
    u = np.zeros((Nr, n_l), dtype=complex)
    pi = np.zeros((Nr, n_l), dtype=complex)
    gauss = np.exp(-0.5 * ((rstar - rs_src) / sigma)**2)
    if bc == 'dirichlet':
        # Enforce u(0)=0 cleanly
        gauss[0] = 0.0
    u[:, 0] = gauss

    dt = dt_cfl * drs
    n_steps = int(np.ceil(t_end / dt))
    dt = t_end / n_steps
    inv_12_drs2 = 1.0 / (12.0 * drs * drs)
    inv_drs2 = 1.0 / (drs * drs)
    inv_2drs = 1.0 / (2.0 * drs)
    ko_coef = ko_eps / dt

    i_obs = int(np.argmin(np.abs(r - r_obs)))
    n_out = n_steps // save_stride + 2
    t_out = np.zeros(n_out, dtype=float)
    u_obs = np.zeros(n_out, dtype=complex)
    out_idx = 0
    t_out[out_idx] = 0.0
    u_obs[out_idx] = u[i_obs, 0]
    out_idx += 1

    # Also track energy inside r < 5 M to diagnose trapping vs leakage
    i_cav = int(np.argmin(np.abs(r - 5.0)))
    E_cav = np.zeros(n_out, dtype=float)
    E_cav[0] = float(np.sum(np.abs(u[:i_cav])**2))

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

        # Left boundary at r = 0 (regular horizonless center)
        if bc == 'dirichlet':
            du[0] = 0.0
            dpi[0] = 0.0
        else:  # neumann: d_r* u(0) = 0 => ghost u[-1] = u[1]
            d2u0 = 2.0 * (u_s[1] - u_s[0]) * inv_drs2
            rhs0 = d2u0 - diag_L[0] * u_s[0] - 1j * B[0] * pi_s[0]
            dpi[0] = A_inv[0] @ rhs0

        # Right absorbing outgoing BC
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
            u_obs[out_idx] = u[i_obs, 0]
            E_cav[out_idx] = float(np.sum(np.abs(u[:i_cav])**2))
            out_idx += 1

    return t_out[:out_idx], u_obs[:out_idx], E_cav[:out_idx], {'rstar_max': float(rstar[-1]), 'Nr': Nr, 'dt': dt}

def main():
    t0 = time.time()
    print("=" * 92)
    print("WAVE 17 — 2+1D TIME-DOMAIN HORIZONLESS ERGOREGION EVOLUTION (a/M=0.99, ell/M=0.05)")
    print("Cross-check vs Wave 16 Agent 8: Re(w)*M ~ 0.795 - 0.803, tau_inst ~ 8.1e4 M")
    print("=" * 92)

    for bc in ['dirichlet', 'neumann']:
        t_arr, u_obs, E_cav, info = evolve_ergoregion_2p1d(
            a=0.99, ell=0.05, bc=bc, m=2, n_l=6,
            drs=0.15, r_max_target=250.0, dt_cfl=0.45, t_end=600.0,
            r_src=1.2, sigma=0.5, r_obs=10.0, ko_eps=0.0005, save_stride=2
        )
        print(f"\n--- BC = {bc.upper()} (Nr={info['Nr']}, r*_max={info['rstar_max']:.1f}, dt={info['dt']:.4f}) ---")
        # Late-time trapped signal analysis (t in [150, 580])
        mask = (t_arr >= 150.0) & (t_arr <= 580.0)
        tw, yw = t_arr[mask], u_obs[mask]
        dt_s = tw[1] - tw[0]
        # FFT peak frequency (Hann windowed)
        win = np.hanning(len(yw))
        spec = np.fft.fft(yw * win, n=16384)
        freqs = np.fft.fftfreq(16384, d=dt_s) * 2.0 * np.pi
        # For y ~ exp(-i w t), peak is at freq = -w (positive w -> negative FFT bin)
        mag = np.abs(spec)
        # Check both signs for clarity
        pos_mask = freqs > 0.1
        neg_mask = freqs < -0.1
        w_fft_pos = freqs[pos_mask][np.argmax(mag[pos_mask])]
        w_fft_neg = -freqs[neg_mask][np.argmax(mag[neg_mask])]
        print(f"  FFT peak: |w|(+bin)={w_fft_pos:.5f}, |w|(-bin, exp(-iwt))={w_fft_neg:.5f}")

        # Matrix Pencil on late-time trapped ring
        om, am = matrix_pencil(tw, yw, p_modes=8, downsample=4)
        print("  Top 4 Matrix Pencil modes in t in [150, 580]:")
        for k in range(min(4, len(om))):
            print(f"    mode {k}: w = {om[k].real:+.6f} {om[k].imag:+.6e}i   |amp| = {abs(am[k]):.3e}")

        # Cavity energy ratio growth check over late time (t in [250, 550])
        m1 = (t_arr >= 250.0) & (t_arr <= 300.0)
        m2 = (t_arr >= 500.0) & (t_arr <= 550.0)
        E1 = float(np.mean(E_cav[m1]))
        E2 = float(np.mean(E_cav[m2]))
        dt_e = 250.0
        # E ~ exp(2 * Im(w) * t)
        im_w_est = np.log(max(E2, 1e-30) / max(E1, 1e-30)) / (2.0 * dt_e)
        print(f"  Trapped cavity energy (r<5M): E[250-300]={E1:.4e}, E[500-550]={E2:.4e}, "
              f"ratio={E2/max(E1,1e-30):.5f} => eff Im(w)M = {im_w_est:+.3e}")

        # Early-time echo peaks in |u_obs|
        peaks, _ = signal.find_peaks(np.abs(u_obs[:int(len(t_arr)*0.5)]), height=1e-4, distance=int(8.0 / dt_s))
        if len(peaks) >= 2:
            t_pks = t_arr[peaks[:6]]
            dt_pks = np.diff(t_pks)
            print(f"  Early echo peaks t/M: {[round(float(x), 1) for x in t_pks]}")
            print(f"  Echo spacing dt_echo/M: {[round(float(x), 1) for x in dt_pks]} (mean={np.mean(dt_pks):.1f} M)")

        np.savez(
            f'/working_dir/c_7b04a7f4996e3ee7/wave17_ergo_{bc}.npz',
            t=t_arr, u_obs=u_obs, E_cav=E_cav
        )

    print(f"\nElapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
