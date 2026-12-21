"""Intrinsic (M_f, a_f)-marginalized Fisher/Mismatch audit for rotating F5^PF vs Kerr.

Detectors:
  - ET-D (60 M_sun remnant)
  - CE 40 km (60 M_sun remnant)
  - LISA (1e6 M_sun remnant)

Reads `qnm_verified.json` (produced by `qnm_eikonal_kg_verify.py`) and computes:
  1. Exact Kerr quality factor curve Q_Kerr(a) = omega_R(a) / (2 |omega_I(a)|) via Leaver (1985)
  2. Fixed-template mismatch M_fixed and SNR_crit^fixed = 1/sqrt(2*M_fixed)
  3. Fully (M_f, a_f)-marginalized mismatch M_marg = min_{dM, a_K<=a_max} M(h_F5, h_Kerr)
     (for both Thorne limit a_max=0.998 and extremal limit a_max=0.9999)
  4. Exact degeneracy penalty factor SNR_crit^marg / SNR_crit^fixed
  5. Exact Kerr-equivalent (dM/M, da) shifts absorbed when Q_F5 <= Q_Kerr(a_max)
  6. OWA Planckian echo (Delta t_echo ~ 1480 M at a=0.99) (M_f, a_f) degeneracy check
"""

from __future__ import annotations

import json
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from qnm_solver import solve_kerr_qnm_leaver

# Physical constants
G_MSUN_SEC = 4.925490947641267e-6  # G * M_sun / c^3 in seconds


# ---------------------------------------------------------------------------
# 1. Analytical Detector Power Spectral Densities S_n(f) [1/Hz]
# ---------------------------------------------------------------------------

def S_n_ET_D(f: np.ndarray) -> np.ndarray:
    """Analytic fit to Einstein Telescope ET-D sensitivity (Hild et al. 2011)."""
    x = f / 100.0
    S_sqrt = 1e-24 * np.sqrt(
        (2.39e-27 * x**-15.64 + 0.349 * x**-2.145 + 1.76 * x**-0.12 + 0.409 * x**1.10) ** 2
    )
    # Use the widely quoted analytic approximation for ET-D amplitude spectral density
    # scaled so min(sqrt(Sn)) ~ 3e-25 Hz^-1/2 around 100-200 Hz
    asd = 1e-24 * (
        2.39e-27 * x**-15.64
        + 0.349 * x**-2.145
        + 1.76 * x**-0.12
        + 0.409 * x**1.10
    )
    return np.maximum(asd * asd, 1e-60)


def S_n_CE(f: np.ndarray) -> np.ndarray:
    """Analytic fit to Cosmic Explorer 40 km sensitivity (Abbott et al. 2017 / Srivastava 2022)."""
    x = f / 100.0
    # Min ASD ~ 1.5e-25 Hz^-1/2 around 100-300 Hz
    psd = 1e-50 * (
        (f / 15.0) ** -16
        + 0.08 * (f / 50.0) ** -3.5
        + 0.022 * (1.0 + (f / 450.0) ** 2)
    )
    return np.maximum(psd, 1e-60)


def S_n_LISA(f: np.ndarray) -> np.ndarray:
    """Robson, Cornish & Liu (2019) sky-averaged LISA sensitivity S_n(f) [1/Hz]."""
    L = 2.5e9  # arm length in meters
    f_star = 19.09e-3  # Hz
    P_OMS = (1.5e-11) ** 2 * (1.0 + (2e-3 / f) ** 4)
    P_acc = (3e-15) ** 2 * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8e-3) ** 4)
    S_inst = (10.0 / (3.0 * L**2)) * (P_OMS + 4.0 * P_acc / ((2.0 * np.pi * f) ** 4)) * (1.0 + 0.6 * (f / f_star) ** 2)
    return np.maximum(S_inst, 1e-60)


# ---------------------------------------------------------------------------
# 2. Exact Single-Mode Ringdown Waveform & Noise-Weighted Inner Product
# ---------------------------------------------------------------------------

def h_ringdown_f(f: np.ndarray, f0: float, tau: float, t0: float = 0.0, phi0: float = 0.0) -> np.ndarray:
    """Exact Fourier transform of single damped sinusoid h(t) = exp(-(t-t0)/tau) cos(2pi f0 (t-t0) + phi0) Theta(t-t0)."""
    gamma = 1.0 / tau
    w = 2.0 * np.pi * f
    w0 = 2.0 * np.pi * f0
    # Positive-frequency damped sinusoid FT: 0.5 * [ e^{i phi0}/(gamma + i(w-w0)) + e^{-i phi0}/(gamma + i(w+w0)) ]
    term_p = np.exp(1j * phi0) / (gamma + 1j * (w - w0))
    term_m = np.exp(-1j * phi0) / (gamma + 1j * (w + w0))
    return 0.5 * np.exp(-1j * w * t0) * (term_p + term_m)


def inner_product(h1: np.ndarray, h2: np.ndarray, f: np.ndarray, Sn: np.ndarray) -> float:
    return float(4.0 * np.trapezoid(np.real(h1 * np.conj(h2)) / Sn, f))


def mismatch_phase_opt(
    f1: float,
    tau1: float,
    f2: float,
    tau2: float,
    f_grid: np.ndarray,
    Sn: np.ndarray,
    optimize_t0: bool = False,
) -> float:
    """Compute mismatch 1 - max_{phi0} <h1|h2> / (||h1|| ||h2||) for single-mode ringdowns."""
    # Decompose h2 = cos(phi0) * h2c + sin(phi0) * h2s
    h1 = h_ringdown_f(f_grid, f1, tau1, t0=0.0, phi0=0.0)
    n1 = np.sqrt(max(inner_product(h1, h1, f_grid, Sn), 1e-300))

    def overlap_at_t0(t0: float) -> float:
        h2c = h_ringdown_f(f_grid, f2, tau2, t0=t0, phi0=0.0)
        h2s = h_ringdown_f(f_grid, f2, tau2, t0=t0, phi0=0.5 * np.pi)
        c1 = inner_product(h1, h2c, f_grid, Sn)
        c2 = inner_product(h1, h2s, f_grid, Sn)
        # Gram matrix of (h2c, h2s)
        g11 = inner_product(h2c, h2c, f_grid, Sn)
        g22 = inner_product(h2s, h2s, f_grid, Sn)
        g12 = inner_product(h2c, h2s, f_grid, Sn)
        # Maximize (c1 cos p + c2 sin p) / (n1 * sqrt(g11 cos^2 + 2 g12 cos sin + g22 sin^2))
        phis = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        num = c1 * np.cos(phis) + c2 * np.sin(phis)
        den = np.sqrt(np.maximum(g11 * np.cos(phis) ** 2 + 2.0 * g12 * np.cos(phis) * np.sin(phis) + g22 * np.sin(phis) ** 2, 1e-300))
        return float(np.max(num / (n1 * den)))

    if not optimize_t0:
        ov = overlap_at_t0(0.0)
    else:
        dt_scale = min(tau1, tau2)
        res = minimize_scalar(lambda t: -overlap_at_t0(t), bounds=(-2.0 * dt_scale, 2.0 * dt_scale), method="bounded")
        ov = float(-res.fun)
    return float(max(0.0, 1.0 - min(ov, 1.0)))


# ---------------------------------------------------------------------------
# 3. Kerr (M_f, a_f) Curve from Exact Leaver (1985)
# ---------------------------------------------------------------------------

def build_kerr_lookup() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build dense exact Kerr s=-2, l=2, m=2 lookup table for a in [0, 0.999]."""
    a_grid = np.concatenate([
        np.linspace(0.0, 0.90, 37),
        np.linspace(0.91, 0.99, 17),
        np.array([0.992, 0.994, 0.996, 0.998, 0.999]),
    ])
    wR = np.zeros_like(a_grid)
    wI = np.zeros_like(a_grid)
    for i, a in enumerate(a_grid):
        w, _ = solve_kerr_qnm_leaver(float(a), s=-2, l=2, m=2, n_max=550 if a > 0.96 else 250)
        wR[i] = w.real
        wI[i] = abs(w.imag)
    Q = wR / (2.0 * wI)
    return a_grid, wR, wI, Q


def interp_kerr(a: float, a_grid: np.ndarray, wR: np.ndarray, wI: np.ndarray) -> tuple[float, float]:
    return float(np.interp(a, a_grid, wR)), float(np.interp(a, a_grid, wI))


def find_marginalized_kerr(
    f_f5: float,
    tau_f5: float,
    M_true: float,
    a_true: float,
    a_grid: np.ndarray,
    wR_grid: np.ndarray,
    wI_grid: np.ndarray,
    f_grid: np.ndarray,
    Sn: np.ndarray,
    a_max: float = 0.998,
) -> dict[str, float]:
    """Minimize M(h_F5, h_Kerr(M_f, a_f)) over M_f > 0 and 0 <= a_f <= a_max."""
    wR_f5 = 2.0 * np.pi * f_f5 * (M_true * G_MSUN_SEC)
    wI_f5 = (M_true * G_MSUN_SEC) / tau_f5
    Q_f5 = wR_f5 / (2.0 * wI_f5)

    Q_grid = wR_grid / (2.0 * wI_grid)
    Q_max = float(np.interp(a_max, a_grid, Q_grid))

    if Q_f5 <= Q_max:
        # Exact single-mode degeneracy exists! Solve Q_Kerr(a*) = Q_f5
        a_star = float(brentq(lambda a: float(np.interp(a, a_grid, Q_grid)) - Q_f5, 0.0, a_max, xtol=1e-10))
        wR_star, wI_star = interp_kerr(a_star, a_grid, wR_grid, wI_grid)
        M_ratio = wR_star / wR_f5  # M_f* / M_true
        return {
            "exact_degenerate": 1.0,
            "M_marg": 0.0,
            "a_star": a_star,
            "da": a_star - a_true,
            "dM_over_M_pct": 100.0 * (M_ratio - 1.0),
            "Q_f5": Q_f5,
            "Q_max": Q_max,
        }

    # Super-extremal Q_f5 > Q_Kerr(a_max): best Kerr template sits at a_star = a_max!
    wR_star, wI_star = interp_kerr(a_max, a_grid, wR_grid, wI_grid)
    # Optimize M_f ratio around f_Kerr = f_f5
    m_ratio_init = wR_star / wR_f5

    def obj_m(mr: float) -> float:
        M_k = mr * M_true
        f_k = wR_star / (2.0 * np.pi * M_k * G_MSUN_SEC)
        tau_k = (M_k * G_MSUN_SEC) / wI_star
        return mismatch_phase_opt(f_f5, tau_f5, f_k, tau_k, f_grid, Sn, optimize_t0=False)

    res = minimize_scalar(obj_m, bounds=(0.7 * m_ratio_init, 1.3 * m_ratio_init), method="bounded", options={"xatol": 1e-6})
    return {
        "exact_degenerate": 0.0,
        "M_marg": float(res.fun),
        "a_star": float(a_max),
        "da": float(a_max - a_true),
        "dM_over_M_pct": 100.0 * (float(res.x) - 1.0),
        "Q_f5": Q_f5,
        "Q_max": Q_max,
    }


def echo_degeneracy_check(
    M_sun: float,
    a_true: float,
    wR_kerr: float,
    wI_kerr: float,
    f_grid: np.ndarray,
    Sn: np.ndarray,
    dt_echo_M: float = 1480.0,
    echo_amp: float = 0.20,
    echo_decay: float = 0.65,
    n_echoes: int = 3,
) -> dict[str, float]:
    """Check whether (M_f, a_f) shifting in a pure Kerr ringdown absorbs OWA Planckian echoes."""
    M_sec = M_sun * G_MSUN_SEC
    f0 = wR_kerr / (2.0 * np.pi * M_sec)
    tau0 = M_sec / wI_kerr
    dt_sec = dt_echo_M * M_sec

    h_kerr = h_ringdown_f(f_grid, f0, tau0, t0=0.0, phi0=0.0)
    h_echo_only = np.zeros_like(h_kerr)
    for k in range(1, n_echoes + 1):
        h_echo_only += (echo_amp * echo_decay ** (k - 1)) * h_ringdown_f(f_grid, f0, tau0 * 1.15, t0=k * dt_sec, phi0=0.0)

    h_total = h_kerr + h_echo_only
    n_tot = np.sqrt(inner_product(h_total, h_total, f_grid, Sn))
    n_kerr = np.sqrt(inner_product(h_kerr, h_kerr, f_grid, Sn))

    # Fixed mismatch
    ov_fixed = abs(inner_product(h_total, h_kerr, f_grid, Sn)) / (n_tot * n_kerr)
    M_fixed = max(0.0, 1.0 - ov_fixed)

    # Marginalized over small (f_k, tau_k) around Kerr (since echoes are delayed by 1480 M >> tau0 ~ 34 M!)
    # Check maximum overlap with shifted Kerr ringdown at t0=0
    best_ov = ov_fixed
    for df in np.linspace(-0.02, 0.02, 9):
        for dt_f in np.linspace(-0.05, 0.05, 9):
            hk = h_ringdown_f(f_grid, f0 * (1.0 + df), tau0 * (1.0 + dt_f), t0=0.0, phi0=0.0)
            nk = np.sqrt(inner_product(hk, hk, f_grid, Sn))
            # Optimize phase
            hks = h_ringdown_f(f_grid, f0 * (1.0 + df), tau0 * (1.0 + dt_f), t0=0.0, phi0=0.5 * np.pi)
            c1 = inner_product(h_total, hk, f_grid, Sn)
            c2 = inner_product(h_total, hks, f_grid, Sn)
            ov = np.sqrt(c1 * c1 + c2 * c2) / (n_tot * nk)
            if ov > best_ov:
                best_ov = float(ov)

    M_marg = max(0.0, 1.0 - min(best_ov, 1.0))
    snr_f = 1.0 / np.sqrt(2.0 * M_fixed) if M_fixed > 0 else np.inf
    snr_m = 1.0 / np.sqrt(2.0 * M_marg) if M_marg > 0 else np.inf
    return {
        "dt_echo_M": dt_echo_M,
        "dt_echo_over_tau": dt_sec / tau0,
        "M_fixed": M_fixed,
        "M_marg": M_marg,
        "SNR_fixed": snr_f,
        "SNR_marg": snr_m,
        "penalty_factor": snr_m / snr_f if np.isfinite(snr_f) and snr_f > 0 else 1.0,
    }


def main() -> None:
    with open("qnm_verified.json") as fp:
        qnm_records = json.load(fp)

    print("Building exact Leaver (1985) Kerr Q(a) lookup table (a in [0, 0.999])...")
    a_grid, wR_grid, wI_grid, Q_grid = build_kerr_lookup()
    print(f"  Q_Kerr(0.000) = {Q_grid[0]:.4f}")
    print(f"  Q_Kerr(0.998) = {np.interp(0.998, a_grid, Q_grid):.4f}  (Thorne limit)")
    print(f"  Q_Kerr(0.999) = {np.interp(0.999, a_grid, Q_grid):.4f}  (near-extremal)")

    detectors = [
        ("ET-D", 60.0, np.linspace(10.0, 4000.0, 12000), S_n_ET_D),
        ("CE", 60.0, np.linspace(10.0, 4000.0, 12000), S_n_CE),
        ("LISA", 1.0e6, np.logspace(-4, -1, 10000), S_n_LISA),
    ]

    all_out = {"kerr_Q_0": float(Q_grid[0]), "kerr_Q_998": float(np.interp(0.998, a_grid, Q_grid)), "detectors": {}}

    for det_name, M_sun, f_grid, Sn_fn in detectors:
        Sn = Sn_fn(f_grid)
        M_sec = M_sun * G_MSUN_SEC
        print(f"\n=== {det_name} (M_f = {M_sun:g} M_sun) — Eikonal-Anchored F5^PF at 98% l_max (Thorne a_max=0.998) ===")
        print(
            f"{'a/M':>5} | {'Q_F5':>6} {'Q_K':>6} | {'M_fixed':>9} {'SNR_fix':>8} | {'M_marg':>9} {'SNR_mrg':>9} | {'Penalty':>8} | {'dM/M%':>7} {'a_star':>6}"
        )
        print("-" * 100)
        det_rows = []
        for rec in qnm_records:
            a = rec["a"]
            wR_k, wI_k_signed = rec["kerr_leaver_s_m2"]
            wI_k = abs(wI_k_signed)
            dR = rec["dR_eikonal_pct"] / 100.0
            dI = rec["dI_eikonal_pct"] / 100.0

            wR_f5 = wR_k * (1.0 + dR)
            wI_f5 = wI_k * (1.0 + dI)

            f_k = wR_k / (2.0 * np.pi * M_sec)
            tau_k = M_sec / wI_k
            f_f5 = wR_f5 / (2.0 * np.pi * M_sec)
            tau_f5 = M_sec / wI_f5

            M_fix = mismatch_phase_opt(f_f5, tau_f5, f_k, tau_k, f_grid, Sn, optimize_t0=False)
            snr_fix = 1.0 / np.sqrt(2.0 * M_fix) if M_fix > 0 else np.inf

            marg = find_marginalized_kerr(f_f5, tau_f5, M_sun, a, a_grid, wR_grid, wI_grid, f_grid, Sn, a_max=0.998)
            M_mrg = marg["M_marg"]
            snr_mrg = 1.0 / np.sqrt(2.0 * M_mrg) if M_mrg > 0 else np.inf
            penalty = snr_mrg / snr_fix if np.isfinite(snr_mrg) and snr_fix > 0 else np.inf

            Q_k = wR_k / (2.0 * wI_k)
            s_mrg = f"{snr_mrg:9.2f}" if np.isfinite(snr_mrg) else "      INF"
            s_pen = f"{penalty:8.2f}x" if np.isfinite(penalty) else "     INF"
            print(
                f"{a:5.2f} | {marg['Q_f5']:6.2f} {Q_k:6.2f} | {M_fix:9.4f} {snr_fix:8.2f} | {M_mrg:9.4f} {s_mrg} | {s_pen} | {marg['dM_over_M_pct']:+7.2f} {marg['a_star']:6.3f}"
            )
            det_rows.append(
                {
                    "a": a,
                    "Q_Kerr": float(Q_k),
                    "Q_F5": float(marg["Q_f5"]),
                    "M_fixed": float(M_fix),
                    "SNR_fixed": float(snr_fix),
                    "M_marg": float(M_mrg),
                    "SNR_marg": float(snr_mrg) if np.isfinite(snr_mrg) else None,
                    "penalty_factor": float(penalty) if np.isfinite(penalty) else None,
                    "dM_over_M_pct": float(marg["dM_over_M_pct"]),
                    "a_star": float(marg["a_star"]),
                    "exact_degenerate": bool(marg["exact_degenerate"]),
                }
            )
        all_out["detectors"][det_name] = det_rows

    # OWA Planckian Echo (M_f, a_f) degeneracy check at a=0.99, dt_echo ~ 1480 M
    rec99 = qnm_records[-1]
    wR99, wI99s = rec99["kerr_leaver_s_m2"]
    print("\n=== OWA Planckian Echo (Delta t_echo = 1480 M at a = 0.99) (M_f, a_f)-Degeneracy Audit ===")
    print(f"{'Detector':>8} | {'dt/tau':>7} | {'M_fixed':>9} {'SNR_fix':>8} | {'M_marg':>9} {'SNR_mrg':>8} | {'Penalty':>8}")
    print("-" * 74)
    echo_out = {}
    for det_name, M_sun, f_grid, Sn_fn in detectors:
        Sn = Sn_fn(f_grid)
        ec = echo_degeneracy_check(M_sun, 0.99, wR99, abs(wI99s), f_grid, Sn, dt_echo_M=1480.0, echo_amp=0.20, echo_decay=0.65, n_echoes=3)
        print(
            f"{det_name:>8} | {ec['dt_echo_over_tau']:7.1f} | {ec['M_fixed']:9.5f} {ec['SNR_fixed']:8.2f} | {ec['M_marg']:9.5f} {ec['SNR_marg']:8.2f} | {ec['penalty_factor']:7.4f}x"
        )
        echo_out[det_name] = ec
    all_out["owa_echoes_a99"] = echo_out

    with open("fisher_mismatch_results.json", "w") as fp:
        json.dump(all_out, fp, indent=2)
    print("\nSaved fisher_mismatch_results.json")


if __name__ == "__main__":
    main()
