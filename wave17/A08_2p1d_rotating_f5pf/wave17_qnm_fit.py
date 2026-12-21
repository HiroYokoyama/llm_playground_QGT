#!/usr/bin/env python3
"""
Wave 17 Agent 8 — Complex QNM Frequency Extraction Suite
Implements:
  1. Matrix Pencil method (Hua & Sarkar 1990) with SVD rank selection
  2. Multi-mode damped-sinusoid nonlinear least-squares polish (scipy.optimize.least_squares)
  3. Sliding-window stability check to quantify extraction uncertainty
"""
import numpy as np
from scipy import linalg, optimize

def matrix_pencil(t, y, p_modes=6, pencil_frac=0.4, downsample=1):
    """
    Extract complex frequencies omega_k (convention y(t) ~ sum c_k exp(-i omega_k t))
    from uniformly sampled complex (or real) signal y(t).
    Returns array of (omega, amp) sorted by |amp| descending.
    """
    t = np.asarray(t[::downsample], dtype=float)
    y = np.asarray(y[::downsample], dtype=complex)
    dt = t[1] - t[0]
    N = len(y)
    L = int(pencil_frac * N)
    L = max(p_modes + 2, min(L, N - p_modes - 2))

    # Build Hankel matrix H of shape (N-L, L+1)
    M = N - L
    H = linalg.hankel(y[:M], y[M-1:])
    U, s, Vh = linalg.svd(H, full_matrices=False)

    # Keep singular values up to p_modes (or above noise floor)
    tol = 1e-10 * s[0] if s[0] > 0 else 1e-14
    rank = min(p_modes, int(np.sum(s > tol)))
    rank = max(rank, 1)

    V = Vh[:rank, :].conj().T  # shape (L+1, rank)
    V1 = V[:-1, :]
    V2 = V[1:, :]
    # Solve V1^H V2 z = z? Actually generalized eigenvalue of (V2^T, V1^T)
    # Using least-squares matrix A = pinv(V1) @ V2 -> wait: Vh = V^H, so V_1 = Vh[:, :-1], V_2 = Vh[:, 1:]
    Vh_r = Vh[:rank, :]
    A = Vh_r[:, 1:] @ linalg.pinv(Vh_r[:, :-1])
    z = linalg.eigvals(A)

    # z = exp(-i * omega * dt) => omega = i * ln(z) / dt
    # Filter out exact zero or huge spurious poles
    valid = (np.abs(z) > 1e-12) & (np.abs(z) < 1e4)
    z = z[valid]
    omegas = 1j * np.log(z) / dt

    # Compute complex amplitudes via linear least squares
    tau = t - t[0]
    Phi = np.exp(-1j * np.outer(tau, omegas))
    amps, _, _, _ = linalg.lstsq(Phi, y)

    order = np.argsort(-np.abs(amps))
    return omegas[order], amps[order]

def fit_qnm_nls(t, y, omega_init, n_modes=1, complex_signal=True):
    """
    Polish dominant complex QNM frequency (or sum of n_modes) via nonlinear least squares.
    Model: y(t) = sum_k (a_k + i b_k) exp(-i (wr_k + i wi_k) (t - t0)).
    For complex_signal=True, fits both Re(y) and Im(y).
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=complex)
    tau = t - t[0]
    scale = max(np.max(np.abs(y)), 1e-30)
    ys = y / scale

    w0s = np.atleast_1d(omega_init)[:n_modes]
    # Linear LS for initial amplitudes
    Phi0 = np.exp(-1j * np.outer(tau, w0s))
    c0, _, _, _ = linalg.lstsq(Phi0, ys)

    p0 = []
    for k in range(len(w0s)):
        p0.extend([w0s[k].real, w0s[k].imag, c0[k].real, c0[k].imag])
    p0 = np.array(p0, dtype=float)

    def resid(p):
        model = np.zeros_like(ys)
        for k in range(len(w0s)):
            w = p[4*k] + 1j * p[4*k+1]
            c = p[4*k+2] + 1j * p[4*k+3]
            model += c * np.exp(-1j * w * tau)
        diff = model - ys
        if complex_signal:
            return np.concatenate([diff.real, diff.imag])
        return diff.real

    res = optimize.least_squares(resid, p0, method='lm', xtol=1e-12, ftol=1e-12, max_nfev=2000)
    ws = []
    cs = []
    for k in range(len(w0s)):
        ws.append(res.x[4*k] + 1j * res.x[4*k+1])
        cs.append((res.x[4*k+2] + 1j * res.x[4*k+3]) * scale)
    rel_rms = np.linalg.norm(res.fun) / max(np.linalg.norm(np.concatenate([ys.real, ys.imag]) if complex_signal else ys.real), 1e-30)
    return np.array(ws), np.array(cs), rel_rms

def extract_dominant_qnm(t, y, t_win_start, t_win_end, p_modes=6, downsample=2):
    """
    Extract dominant positive-Re(omega) QNM in [t_win_start, t_win_end] using
    Matrix Pencil + 1-mode and 2-mode NLS polish, plus sliding-window error bar.
    """
    def extract_one(ts, te):
        mask = (t >= ts) & (t <= te)
        tw = t[mask]
        yw = y[mask]
        if len(tw) < 20:
            return np.nan + 1j*np.nan, np.nan
        # Use downsample so matrix pencil stays fast
        ds = max(1, downsample)
        while len(tw[::ds]) > 450:
            ds += 1
        omegas, amps = matrix_pencil(tw, yw, p_modes=p_modes, downsample=ds)
        # Pick top mode by amplitude with positive Re(omega)
        pos = omegas.real > 0.05
        if np.any(pos):
            om_p = omegas[pos]
            am_p = amps[pos]
        else:
            om_p = omegas
            am_p = amps
        w_seed = om_p[0]
        # Check if negative-Re(omega) mode (e.g. a=0 real cosine or retrograde mode) is present
        neg = omegas.real < -0.05
        if np.any(neg) and abs(amps[neg][0]) > 0.02 * abs(am_p[0]):
            w_neg = omegas[neg][0]
            ws2, cs2, rms2 = fit_qnm_nls(tw, yw, [w_seed, w_neg], n_modes=2, complex_signal=True)
            idx = np.argmin(np.abs(ws2.real - w_seed.real))
            return ws2[idx], rms2

        # Otherwise polish with 1-mode NLS (and 2-mode if second positive mode is significant)
        ws1, _, rms1 = fit_qnm_nls(tw, yw, [w_seed], n_modes=1, complex_signal=True)
        w_best = ws1[0]
        rms_best = rms1
        if len(om_p) >= 2 and abs(am_p[1]) > 0.05 * abs(am_p[0]):
            ws2, cs2, rms2 = fit_qnm_nls(tw, yw, [om_p[0], om_p[1]], n_modes=2, complex_signal=True)
            if rms2 < rms1 * 0.8:
                idx = np.argmin(np.abs(ws2 - w_seed))
                w_best = ws2[idx]
                rms_best = rms2
        return w_best, rms_best

    w_main, rms_main = extract_one(t_win_start, t_win_end)
    # Sliding window uncertainty (3 shifted windows)
    w_samples = [w_main]
    span = t_win_end - t_win_start
    for shift in [0.10 * span, 0.20 * span]:
        if t_win_start + shift < t_win_end - 0.5 * span:
            ws, _ = extract_one(t_win_start + shift, t_win_end)
            if np.isfinite(ws):
                w_samples.append(ws)
    w_samples = np.array(w_samples)
    err_re = float(np.std(w_samples.real)) if len(w_samples) > 1 else 0.0
    err_im = float(np.std(w_samples.imag)) if len(w_samples) > 1 else 0.0
    return w_main, err_re, err_im, rms_main
