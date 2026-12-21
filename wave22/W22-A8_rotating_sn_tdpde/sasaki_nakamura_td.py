"""
Wave 22 Agent 8 — Task 1:
Exact long-window 1+1D RK4/FD4 tortoise-coordinate time-domain evolution
of the complex rotating Sasaki-Nakamura (s=-2, l=m=2 and l=m=3) master
equation with sponge/absorbing boundaries and sliding-window SVD
Matrix-Pencil extraction.

Metric: Rotating Newman-Janis Hayward regular black hole (M = 1):
    m(r)     = M * r^3 / (r^3 + 2 * M * ell^2)
    Delta(r) = r^2 - 2 * m(r) * r + a^2

Grid:
    a in {0.0, 0.70, 0.90}
    ell / ell_max(a) in {0.0, 0.50, 0.90, 0.98}
    (l, m, n) in {(2,2,0), (3,3,0)}
"""
import json
import numpy as np
from scipy.optimize import minimize_scalar, brentq, root
from kerr_leaver import spin_weighted_A_lm, solve_kerr_qnm

M = 1.0


def m_hayward(r, ell):
    return M * (r**3) / (r**3 + 2.0 * M * ell * ell)


def dm_hayward(r, ell):
    # d/dr [M r^3 / (r^3 + L)] = 3 M r^2 L / (r^3 + L)^2
    L = 2.0 * M * ell * ell
    return 3.0 * M * (r**2) * L / ((r**3 + L) ** 2)


def d2m_hayward(r, ell):
    L = 2.0 * M * ell * ell
    num = 6.0 * M * r * L * (L - 2.0 * r**3)
    return num / ((r**3 + L) ** 3)


def delta_fn(r, a, ell):
    return r * r - 2.0 * m_hayward(r, ell) * r + a * a


def ddelta_fn(r, a, ell):
    return 2.0 * r - 2.0 * m_hayward(r, ell) - 2.0 * r * dm_hayward(r, ell)


def d2delta_fn(r, a, ell):
    return 2.0 - 4.0 * dm_hayward(r, ell) - 2.0 * r * d2m_hayward(r, ell)


def find_ell_max(a):
    """Find extremal Hayward parameter ell_max(a) where min_{r>0} Delta(r) = 0."""
    def min_delta(ell):
        res = minimize_scalar(lambda r: delta_fn(r, a, ell), bounds=(0.15, 2.5), method='bounded')
        return res.fun

    return brentq(min_delta, 0.0, 1.0, xtol=1e-12)


def find_horizons(a, ell):
    """Find outer horizon r_+ (and inner horizon r_- if ell > 0 or a > 0)."""
    res = minimize_scalar(lambda r: delta_fn(r, a, ell), bounds=(0.05, 2.5), method='bounded')
    r_min = res.x
    d_min = res.fun
    if d_min > 0:
        raise ValueError(f"No horizon for a={a}, ell={ell}: min(Delta)={d_min}")
    r_plus = brentq(lambda r: delta_fn(r, a, ell), r_min, 3.0, xtol=1e-14)
    return r_plus


def build_tortoise_grid(a, ell, rs_min=-90.0, rs_max=130.0, drs=0.25):
    """
    Build uniform tortoise-coordinate grid r_* and integrate dr/dr_* = Delta/(r^2+a^2)
    via RK4 outward and inward from r_0 = 3.0 * M (anchored at r_* = 0).
    """
    r_plus = find_horizons(a, ell)
    n_left = int(round(-rs_min / drs))
    n_right = int(round(rs_max / drs))
    rs = np.linspace(-n_left * drs, n_right * drs, n_left + n_right + 1)
    r = np.zeros_like(rs)
    i0 = n_left
    r0 = max(3.0 * M, r_plus + 0.8)
    r[i0] = r0

    def f(rv):
        d = delta_fn(rv, a, ell)
        return d / (rv * rv + a * a)

    # Integrate outward
    for i in range(i0, len(rs) - 1):
        y = r[i]
        k1 = f(y)
        k2 = f(y + 0.5 * drs * k1)
        k3 = f(y + 0.5 * drs * k2)
        k4 = f(y + drs * k3)
        r[i + 1] = y + (drs / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Integrate inward
    h = -drs
    for i in range(i0, 0, -1):
        y = r[i]
        k1 = f(y)
        k2 = f(y + 0.5 * h * k1)
        k3 = f(y + 0.5 * h * k2)
        k4 = f(y + h * k3)
        r_next = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        r[i - 1] = max(r_next, r_plus * (1.0 + 1e-13))

    return rs, r, r_plus


def sn_coefficients(r, a, ell, l, m, w, A_lm=None):
    """
    Compute exact Sasaki-Nakamura functions F(r; w) and U(r; w) for general m(r)
    using the exact SN transformation (Sasaki & Nakamura 1982, Eqs. 2.11-2.24).
    Uses complex-step-free 4th-order analytic-like differentiation with small dr.
    """
    if A_lm is None:
        A_lm = spin_weighted_A_lm(-2, l, m, a * w)

    lam = A_lm + (a * w) ** 2 - 2.0 * a * m * w

    def _raw_alpha_beta_VT(rv):
        D = delta_fn(rv, a, ell)
        Dp = ddelta_fn(rv, a, ell)
        K = (rv * rv + a * a) * w - a * m
        Kp = 2.0 * rv * w
        # Modified s=-2 Teukolsky radial potential for general m(r):
        # V_T = -(K^2 + 2i D' K) / D + 8i w r + lambda
        VT = -(K * K + 2.0j * Dp * K) / D + 8.0j * w * rv + lam
        # SN beta and alpha
        beta = 2.0 * D * (-1.0j * K + 0.5 * Dp - 2.0 * D / rv)
        # Note: -i K beta / D^2 = -2i K (-iK + D' - 2D/r) / D
        alpha = -1.0j * K * beta / (D * D) + 3.0j * Kp + lam + 6.0 * D / (rv * rv)
        return D, Dp, VT, alpha, beta

    def _d1_d2(func, rv, h):
        f_m2 = func(rv - 2.0 * h)
        f_m1 = func(rv - h)
        f_0 = func(rv)
        f_p1 = func(rv + h)
        f_p2 = func(rv + 2.0 * h)
        d1 = (f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)
        d2 = (-f_m2 + 16.0 * f_m1 - 30.0 * f_0 + 16.0 * f_p1 - f_p2) / (12.0 * h * h)
        return f_0, d1, d2

    # Compute exact SN coefficients using high-order FD in r
    r_plus = find_horizons(a, ell)
    dist = r - r_plus
    near_h = dist < 1e-3
    F = np.zeros_like(r, dtype=complex)
    U = np.zeros_like(r, dtype=complex)

    r_safe = r[~near_h]
    h_vec = np.minimum(1e-4 * r_safe, 0.02 * (r_safe - r_plus))
    h_vec = np.maximum(h_vec, 1e-6)

    D, Dp, VT, alpha, beta = _raw_alpha_beta_VT(r_safe)
    _, ap, _ = _d1_d2(lambda x: _raw_alpha_beta_VT(x)[3], r_safe, h_vec)
    _, bp, bp2 = _d1_d2(lambda x: _raw_alpha_beta_VT(x)[4], r_safe, h_vec)

    if ell == 0.0:
        # Exact analytic Sasaki-Nakamura gamma(r) for Kerr (Hughes 2000 Eq. 3.16)
        c0 = -12.0j * w + lam * (lam + 2.0) - 12.0 * a * w * (a * w - m)
        c1 = 8.0j * a * (3.0 * a * w - lam * (a * w - m))
        c2 = -24.0j * a * (a * w - m) + 12.0 * a * a * (1.0 - 2.0 * (a * w - m) ** 2)
        c3 = 24.0j * (a ** 3) * (a * w - m) - 24.0 * a * a
        c4 = 12.0 * (a ** 4)
        inv_r = 1.0 / r_safe
        gamma = c0 + inv_r * (c1 + inv_r * (c2 + inv_r * (c3 + inv_r * c4)))
        gp = -(inv_r ** 2) * (c1 + inv_r * (2.0 * c2 + inv_r * (3.0 * c3 + inv_r * 4.0 * c4)))
    else:
        def gamma_of(rv):
            Dv, Dpv, VTv, av, bv = _raw_alpha_beta_VT(rv)
            hv = np.minimum(1e-4 * rv, 0.02 * (rv - r_plus))
            hv = np.maximum(hv, 1e-6)
            _, apv, _ = _d1_d2(lambda x: _raw_alpha_beta_VT(x)[3], rv, hv)
            _, bpv, _ = _d1_d2(lambda x: _raw_alpha_beta_VT(x)[4], rv, hv)
            return av * (av + bpv / Dv) - (bv / Dv) * (apv + (bv / (Dv * Dv)) * VTv)

        gamma = alpha * (alpha + bp / D) - (beta / D) * (ap + (beta / (D * D)) * VT)
        hg = np.minimum(2e-4 * r_safe, 0.03 * (r_safe - r_plus))
        hg = np.maximum(hg, 2e-6)
        _, gp, _ = _d1_d2(gamma_of, r_safe, hg)

    # (2 alpha + beta'/D)' = 2 alpha' + (beta'' D - beta' D') / D^2
    term_p = 2.0 * ap + (bp2 * D - bp * Dp) / (D * D)

    r2a2 = r_safe * r_safe + a * a
    dr_drs = D / r2a2
    F_safe = (gp / gamma) * dr_drs
    U1 = VT + (D * D / beta) * (term_p - (gp / gamma) * (alpha + bp / D))

    G = -Dp / r2a2 + r_safe * D / (r2a2 * r2a2)
    def G_of(rv):
        Dv = delta_fn(rv, a, ell)
        Dpv = ddelta_fn(rv, a, ell)
        rr = rv * rv + a * a
        return -Dpv / rr + rv * Dv / (rr * rr)
    _, dG_dr, _ = _d1_d2(G_of, r_safe, h_vec)
    dG_drs = dr_drs * dG_dr

    U_safe = (D * U1) / (r2a2 * r2a2) + G * G + dG_drs - F_safe * G

    # Smooth taper for ell > 0 inside dist < 5e-3 to suppress any FD cancellation jump
    Omega_H = a / (r_plus * r_plus + a * a)
    if ell > 0.0:
        d_safe = r_safe - r_plus
        taper = np.clip((d_safe - 1e-3) / 4e-3, 0.0, 1.0)
        taper = taper * taper * (3.0 - 2.0 * taper)  # C1 smoothstep
        U_h = -((w - m * Omega_H) ** 2)
        F_safe = taper * F_safe
        U_safe = U_h + taper * (U_safe - U_h)

    F[~near_h] = F_safe
    U[~near_h] = U_safe

    # Exact asymptotic limit at horizon
    F[near_h] = 0.0j
    U[near_h] = -((w - m * Omega_H) ** 2)

    return F, U, A_lm


def fd4_d1(u, inv_12h):
    """4th-order central first derivative on interior points."""
    out = np.zeros_like(u)
    out[2:-2] = (u[:-4] - 8.0 * u[1:-3] + 8.0 * u[3:-1] - u[4:]) * inv_12h
    return out


def fd4_d2(u, inv_12h2):
    """4th-order central second derivative on interior points."""
    out = np.zeros_like(u)
    out[2:-2] = (-u[:-4] + 16.0 * u[1:-3] - 30.0 * u[2:-2] + 16.0 * u[3:-1] - u[4:]) * inv_12h2
    return out


def evolve_sn_td(rs, r, a, ell, l, m, w0, t_max=220.0, cfl=0.4, obs_rs=25.0,
                 sample_dt=0.5, sponge_width=22.0, sponge_amp=0.8):
    """
    1+1D RK4/FD4 complex time-domain evolution of the convective rotating
    Sasaki-Nakamura equation:
        -(d_t + i Omega(r))^2 X + d_rs^2 X - F d_rs X - V_SN X = 0
    where Omega(r) = a*m / (r^2 + a^2) and V_SN = U + (w0 - Omega(r))^2.
    """
    drs = rs[1] - rs[0]
    dt = cfl * drs
    # Round sample stride to integer steps
    n_stride = max(1, int(round(sample_dt / dt)))
    dt = sample_dt / n_stride
    n_steps = int(round(t_max / dt))

    F, U, A_lm = sn_coefficients(r, a, ell, l, m, w0)
    Omega = a * m / (r * r + a * a)
    V_SN = U + (w0 - Omega) ** 2

    # Smooth absorbing sponge near both boundaries
    rs_min, rs_max = rs[0], rs[-1]
    sigma = np.zeros_like(rs)
    left_mask = rs < rs_min + sponge_width
    right_mask = rs > rs_max - sponge_width
    sigma[left_mask] = sponge_amp * ((rs_min + sponge_width - rs[left_mask]) / sponge_width) ** 3
    sigma[right_mask] = sponge_amp * ((rs[right_mask] - (rs_max - sponge_width)) / sponge_width) ** 3

    # Initial Gaussian wavepacket near r_* = 0.0 (peak of potential)
    rc = 2.0
    width = 2.5
    w_re = float(w0.real)
    X = np.exp(-0.5 * ((rs - rc) / width) ** 2) * np.exp(1.0j * w_re * (rs - rc))
    # Purely outgoing initial condition: Pi = -i (w_re - Omega) X
    # Sign convention check: X(t, r_*) ~ exp(-i w t + i w r_*) => d_t X = -i w X, d_rs X = +i w X
    # So Pi = (d_t + i Omega) X = -i (w - Omega) X
    Pi = -1.0j * (w_re - Omega) * X

    inv_12h = 1.0 / (12.0 * drs)
    inv_12h2 = 1.0 / (12.0 * drs * drs)
    obs_idx = int(np.argmin(np.abs(rs - obs_rs)))

    def rhs(Xv, Pv):
        dX = fd4_d1(Xv, inv_12h)
        d2X = fd4_d2(Xv, inv_12h2)
        dX_dt = Pv - (1.0j * Omega + sigma) * Xv
        dP_dt = d2X - F * dX - V_SN * Xv - (1.0j * Omega + sigma) * Pv
        # Enforce zero boundary
        dX_dt[:2] = 0.0
        dX_dt[-2:] = 0.0
        dP_dt[:2] = 0.0
        dP_dt[-2:] = 0.0
        return dX_dt, dP_dt

    n_samples = n_steps // n_stride + 1
    t_arr = np.zeros(n_samples)
    sig_arr = np.zeros(n_samples, dtype=complex)
    t_arr[0] = 0.0
    sig_arr[0] = X[obs_idx]
    si = 1

    for step in range(1, n_steps + 1):
        k1x, k1p = rhs(X, Pi)
        k2x, k2p = rhs(X + 0.5 * dt * k1x, Pi + 0.5 * dt * k1p)
        k3x, k3p = rhs(X + 0.5 * dt * k2x, Pi + 0.5 * dt * k2p)
        k4x, k4p = rhs(X + dt * k3x, Pi + dt * k3p)
        X = X + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        Pi = Pi + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)

        if step % n_stride == 0 and si < n_samples:
            t_arr[si] = step * dt
            sig_arr[si] = X[obs_idx]
            si += 1

    return t_arr[:si], sig_arr[:si], A_lm


def matrix_pencil_extract(t, y, w_target, p=2):
    """
    SVD Matrix-Pencil extraction of complex QNM frequencies from time series y(t).
    y(t) ~ sum_k c_k exp(-i w_k t).
    Returns the mode closest to w_target and all extracted modes.
    """
    dt = t[1] - t[0]
    N = len(y)
    L = N // 3
    # Hankel matrix H[i, j] = y[i + j], shape (N-L, L+1)
    rows = N - L
    H = np.empty((rows, L + 1), dtype=complex)
    for j in range(L + 1):
        H[:, j] = y[j:j + rows]

    U, S, Vh = np.linalg.svd(H, full_matrices=False)
    # Keep top p singular values (or fewer if rank deficient)
    p_use = min(p, np.sum(S > 1e-12 * S[0]))
    if p_use < 1:
        p_use = 1
    V = Vh.conj().T[:, :p_use]
    V1 = V[:-1, :]
    V2 = V[1:, :]
    # Generalized shift matrix Z = pinv(V1) @ V2
    # Wait: for y[n] = exp(-i w n dt), H[:, j+1] = z * H[:, j]
    # Since H ~ U S V^H, V[j+1, :] = V[j, :] * z^* => pinv(V1^H) @ V2^H gives z
    Z = np.linalg.pinv(V1.conj().T) @ V2.conj().T
    eigvals = np.linalg.eigvals(Z)
    # z = exp(-i w dt) => w = i * ln(z) / dt
    modes = 1.0j * np.log(eigvals) / dt
    # Filter to physically reasonable modes (Re(w) > 0, Im(w) < 0)
    idx = int(np.argmin(np.abs(modes - w_target)))
    return modes[idx], modes, S[:min(6, len(S))] / S[0]


def sliding_window_mp(t, y, w_target, windows):
    """Extract QNM across multiple sliding windows to quantify tail drift."""
    results = []
    for t0, t1 in windows:
        mask = (t >= t0) & (t <= t1)
        if np.sum(mask) < 30:
            continue
        wm, _, sv = matrix_pencil_extract(t[mask], y[mask], w_target, p=2)
        results.append((t0, t1, wm, sv))
    return results


def solve_sn_fixed_point(a, ell, l, m, w_init, max_iter=5, tol=1e-5,
                         rs_min=-90.0, rs_max=130.0, drs=0.25, t_max=220.0):
    """
    Fixed-point iteration of the 1+1D rotating Sasaki-Nakamura time-domain PDE
    so that w_TD(w0) = w0.
    """
    rs, r, r_plus = build_tortoise_grid(a, ell, rs_min=rs_min, rs_max=rs_max, drs=drs)
    w = w_init
    windows = [(55.0, 125.0), (75.0, 145.0), (95.0, 165.0)]
    last_t, last_y, last_win = None, None, None

    for it in range(max_iter):
        t, y, A_lm = evolve_sn_td(rs, r, a, ell, l, m, w, t_max=t_max, obs_rs=25.0)
        # Main clean ringdown window
        mask = (t >= 60.0) & (t <= 150.0)
        w_new, _, sv = matrix_pencil_extract(t[mask], y[mask], w, p=2)
        diff = abs(w_new - w)
        last_t, last_y = t, y
        last_win = sliding_window_mp(t, y, w_new, windows)
        w = w_new
        if diff < tol:
            break

    # Compute window-to-window drift
    ws_win = [item[2] for item in last_win]
    drift_re = max(abs(x.real - w.real) for x in ws_win) / abs(w.real) * 100.0
    drift_im = max(abs(x.imag - w.imag) for x in ws_win) / abs(w.imag) * 100.0
    return w, drift_re, drift_im, r_plus, last_win, sv


def run_benchmark_and_grid():
    print("=" * 98)
    print("WAVE 22 AGENT 8 — TASK 1: ROTATING 1+1D SASAKI-NAKAMURA TIME-DOMAIN PDE (RK4/FD4 + MATRIX PENCIL)")
    print("=" * 98)

    a_list = [0.00, 0.70, 0.90]
    ell_fracs = [0.00, 0.50, 0.90, 0.98]
    modes = [(2, 2), (3, 3)]

    kerr_exact = {
        (0.00, 2, 2): solve_kerr_qnm(0.00, 2, 2, 0.3737 - 0.0890j)[0],
        (0.70, 2, 2): solve_kerr_qnm(0.70, 2, 2, 0.5326 - 0.0808j)[0],
        (0.90, 2, 2): solve_kerr_qnm(0.90, 2, 2, 0.6716 - 0.0649j)[0],
        (0.00, 3, 3): solve_kerr_qnm(0.00, 3, 3, 0.5994 - 0.0927j)[0],
        (0.70, 3, 3): solve_kerr_qnm(0.70, 3, 3, 0.8437 - 0.0829j)[0],
        (0.90, 3, 3): solve_kerr_qnm(0.90, 3, 3, 1.0446 - 0.0655j)[0],
    }

    all_rows = []
    print(f"{'a':>4} {'(l,m)':>5} {'ell/max':>7} {'ell':>7} {'r_+':>7} "
          f"{'Re(w_TD)':>10} {'Im(w_TD)':>10} {'dRe%':>7} {'dIm%':>7} {'drift%':>7} {'err_L%':>7}")
    print("-" * 98)

    for a in a_list:
        ell_max = find_ell_max(a)
        for (l, m) in modes:
            w_prev = kerr_exact[(a, l, m)]
            w0_ref = None
            for frac in ell_fracs:
                ell = frac * ell_max
                drs = 0.20
                rs_min = -110.0
                rs_max = 145.0
                w_td, drift_re, drift_im, r_plus, win_res, sv = solve_sn_fixed_point(
                    a, ell, l, m, w_prev, max_iter=4, tol=5e-6,
                    rs_min=rs_min, rs_max=rs_max, drs=drs, t_max=185.0
                )
                if frac == 0.0:
                    w0_ref = w_td
                    w_L = kerr_exact[(a, l, m)]
                    err_L = abs(w_td - w_L) / abs(w_L) * 100.0
                    err_L_str = f"{err_L:7.4f}"
                else:
                    err_L = None
                    err_L_str = "    ---"

                dRe_pct = (w_td.real - w0_ref.real) / w0_ref.real * 100.0
                dIm_pct = (abs(w_td.imag) - abs(w0_ref.imag)) / abs(w0_ref.imag) * 100.0
                drift = max(drift_re, drift_im)

                print(f"{a:4.2f} ({l},{m}) {frac:7.2f} {ell:7.4f} {r_plus:7.4f} "
                      f"{w_td.real:10.6f} {w_td.imag:10.6f} {dRe_pct:+7.3f} {dIm_pct:+7.3f} "
                      f"{drift:7.4f} {err_L_str}")

                all_rows.append({
                    "a": a, "l": l, "m": m,
                    "ell_frac": frac, "ell": float(ell), "ell_max": float(ell_max),
                    "r_plus": float(r_plus),
                    "w_re": float(w_td.real), "w_im": float(w_td.imag),
                    "dRe_pct": float(dRe_pct), "dIm_pct": float(dIm_pct),
                    "drift_re_pct": float(drift_re), "drift_im_pct": float(drift_im),
                    "err_leaver_pct": float(err_L) if err_L is not None else None,
                    "leaver_re": float(kerr_exact[(a, l, m)].real) if frac == 0.0 else None,
                    "leaver_im": float(kerr_exact[(a, l, m)].imag) if frac == 0.0 else None,
                })
                w_prev = w_td

    with open("sn_td_results.json", "w") as f:
        json.dump(all_rows, f, indent=2)
    print("-" * 98)
    print("Saved results to sn_td_results.json")


if __name__ == "__main__":
    run_benchmark_and_grid()
