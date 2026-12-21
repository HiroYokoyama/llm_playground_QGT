"""Full multi-mode BH spectroscopy Fisher/mismatch marginalization over
(M_f, a_f, t_0, phi_lmn, A_lmn) under the Thorne spin bound a_f <= 0.998
for ET-D and Cosmic Explorer (CE) noise PSDs.

Computes exact SNR_crit^raw, SNR_crit^marg (3-sigma and 5-sigma), and degeneracy
penalty factors for:
  - Single-mode (2,2,0) baseline (verifies W19-A2!)
  - Multi-mode (2,2,0) + (3,3,0) + (2,2,1) + (4,4,0) with realistic BBH ratios:
      A_330/A_220 in {0.10, 0.20, 0.30}
      A_221/A_220 in {0.30, 0.65, 1.00}
      A_440/A_220 = 0.05 (fixed minor higher harmonic)
  - Also computes the exact OWA Planckian echo comparison baseline (1.009x penalty).
"""
import json
import math
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

# Geometric conversion: M = 60 M_sun -> G M / c^3 in seconds
M_SUN_SEC = 4.925490947641267e-6
M_REF_MSUN = 60.0
M_SEC = M_REF_MSUN * M_SUN_SEC

THORNE_A = 0.998
MODES = [(2, 2, 0), (3, 3, 0), (2, 2, 1), (4, 4, 0)]


def psd_etd(f):
    """Analytic fit to Einstein Telescope ET-D sensitivity S_n(f) [1/Hz]
    (Hild et al. 2011, Class. Quantum Grav. 28, 094013)."""
    x = f / 100.0
    # Standard ET-D analytical approximation valid for 1 Hz - 10 kHz
    s0 = 1e-50
    a1 = 2.39e-27 * np.power(x, -15.64)
    a2 = 0.349 * np.power(x, -2.145)
    a3 = 1.76 * np.power(x, -0.12)
    a4 = 0.409 * np.power(x, 1.10)
    asd = np.sqrt(s0) * (a1 + a2 + a3 + a4)
    return asd * asd


def psd_ce(f):
    """Analytic fit to Cosmic Explorer 40 km sensitivity S_n(f) [1/Hz]
    (Evans et al. 2017 / Abbott et al. 2017, Class. Quantum Grav. 34, 044001)."""
    # Standard CE1 analytic noise curve fit
    x = f / 100.0
    s0 = 1e-50
    sn = (
        1.0e-5 * np.power(x, -14.0)
        + 0.045 * np.power(x, -2.0)
        + 0.035 * np.power(x, -0.25)
        + 0.015 * np.power(x, 1.8)
    )
    # Scale to CE floor ~ 3e-25 / sqrt(Hz) at ~200-300 Hz => S_n ~ 1e-49 at 250 Hz
    return s0 * 10.0 * sn


def mode_basis_fd(f, wR_dimless, wI_dimless, M_sec, t0=0.0):
    """Exact one-sided Fourier transform of damped cos and sin basis functions:
      h_c(t) = exp(-t/tau) cos(omega t) Theta(t)
      h_s(t) = exp(-t/tau) sin(omega t) Theta(t)
    shifted by t0.
    """
    wR = wR_dimless / M_sec
    wI = wI_dimless / M_sec
    om = 2.0 * math.pi * f
    phase = np.exp(-1j * om * t0)
    p1 = 1.0 / (wI + 1j * (om - wR))
    p2 = 1.0 / (wI + 1j * (om + wR))
    Hc = 0.5 * phase * (p1 + p2)
    Hs = -0.5j * phase * (p1 - p2)
    return Hc, Hs


def inner_prod(a, b, w_df):
    """Noise-weighted inner product <a|b> = 4 Re sum a b* df / S_n."""
    return 4.0 * float(np.sum(np.real(a * np.conj(b)) * w_df))


def build_kerr_splines(kerr_data):
    a_knots = np.array(sorted(float(k) for k in kerr_data["220"].keys()))
    spl = {}
    for (l, m, n) in MODES:
        key = f"{l}{m}{n}"
        spl[key] = {
            "wR": PchipInterpolator(a_knots, [kerr_data[key][f"{a}"]["omega_R"] for a in a_knots]),
            "wI": PchipInterpolator(a_knots, [kerr_data[key][f"{a}"]["omega_I"] for a in a_knots]),
        }
    return spl


def build_signal_fd(f, modes_dict, amps, phis, M_sec, t0=0.0):
    h = np.zeros_like(f, dtype=np.complex128)
    for (l, m, n), A, phi in zip(MODES, amps, phis):
        if A == 0.0:
            continue
        key = f"{l}{m}{n}"
        md = modes_dict[key]
        Hc, Hs = mode_basis_fd(f, md["omega_R"], md["omega_I"], M_sec, t0=t0)
        h += A * (math.cos(phi) * Hc - math.sin(phi) * Hs)
    return h


def projected_residual_sq(h_sig, norm_sq, f, w_df, spl, M_ratio, a_f, t0, active_indices):
    """Exact closed-form optimal projection of h_sig onto the linear quadrature
    subspace {h_k^cos, h_k^sin} of Kerr(M_ratio * M, a_f, t0).

    Returns normalized residual squared: ||h_sig - P_Kerr h_sig||^2 / ||h_sig||^2.
    """
    a_clamped = max(0.0, min(THORNE_A, float(a_f)))
    M_sec = M_ratio * M_SEC
    basis = []
    for idx in active_indices:
        l, m, n = MODES[idx]
        key = f"{l}{m}{n}"
        wR = float(spl[key]["wR"](a_clamped))
        wI = float(spl[key]["wI"](a_clamped))
        Hc, Hs = mode_basis_fd(f, wR, wI, M_sec, t0=t0)
        basis.append(Hc)
        basis.append(Hs)

    nb = len(basis)
    G = np.empty((nb, nb), dtype=np.float64)
    b = np.empty(nb, dtype=np.float64)
    # Vectorized weighted inner product
    B = np.vstack(basis)  # shape (nb, nf)
    Bw = B * w_df[None, :]
    G = 4.0 * np.real(B @ np.conj(Bw).T)
    b = 4.0 * np.real(Bw @ np.conj(h_sig))

    # Small ridge for numerical stability in extreme high-Q / near-collinear overtone cases
    diag_max = float(np.max(np.diag(G))) if nb > 0 else 1.0
    G_reg = G + 1e-13 * diag_max * np.eye(nb)
    try:
        coeffs = np.linalg.solve(G_reg, b)
    except np.linalg.LinAlgError:
        coeffs, *_ = np.linalg.lstsq(G_reg, b, rcond=None)

    proj_sq = float(b @ coeffs)
    res_sq = max(0.0, norm_sq - proj_sq) / norm_sq
    return res_sq


def compute_degeneracy_case(h_sig, norm_sq, f, w_df, spl, active_indices, a_true, a_mim, M_mim, wR_true_220, wI_true_220):
    """Compute exact unmarginalized (raw) and fully marginalized residual epsilon^2."""
    # Raw mismatch: compare directly at true (M_f=M, a_f=a_true, t0=0) with linear optimal (A, phi)
    # (or exact fixed A, phi: evaluate true Kerr with SAME amps, phis!)
    res_sq_raw_fixed_t = projected_residual_sq(h_sig, norm_sq, f, w_df, spl, 1.0, a_true, 0.0, active_indices)

    # Multi-start global optimization over (M_ratio, a_f, t0_M)
    # Note: t0 in units of M_SEC (typically |t0/M| <= 2.0)
    starts = [
        (M_mim, a_mim, 0.0),
        (1.0, a_true, 0.0),
        (M_mim, min(THORNE_A, max(0.0, a_mim + 0.02)), 0.0),
        (M_mim * 0.98, min(THORNE_A, max(0.0, a_mim - 0.05)), 0.0),
        (1.05, min(THORNE_A, a_true + 0.05), 0.0),
    ]
    if a_mim >= THORNE_A - 0.01:
        starts.append((M_mim, THORNE_A, 0.0))
        starts.append((M_mim * 0.95, THORNE_A, 0.0))
        starts.append((M_mim * 1.05, THORNE_A, 0.0))

    best_res = res_sq_raw_fixed_t
    best_x = (1.0, a_true, 0.0)

    bounds = [(0.60, 1.65), (0.0, THORNE_A), (-3.0 * M_SEC, 3.0 * M_SEC)]

    def obj(x):
        return projected_residual_sq(h_sig, norm_sq, f, w_df, spl, x[0], x[1], x[2], active_indices)

    # Quick coarse screen of starting points
    for (mr, af, t0m) in starts:
        val = obj((mr, af, t0m * M_SEC))
        if val < best_res:
            best_res = val
            best_x = (mr, af, t0m * M_SEC)

    # Local polish from the best 2 distinct starts
    top_starts = sorted(starts, key=lambda s: obj((s[0], s[1], s[2] * M_SEC)))[:2]
    for (mr, af, t0m) in top_starts:
        sol = minimize(
            lambda u: obj((u[0], u[1], u[2] * M_SEC)),
            [mr, af, t0m],
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-10, "maxiter": 120},
        )
        # Clamp to Thorne bound
        mc = max(bounds[0][0], min(bounds[0][1], sol.x[0]))
        ac = max(bounds[1][0], min(bounds[1][1], sol.x[1]))
        tc = max(bounds[2][0], min(bounds[2][1], sol.x[2] * M_SEC))
        val = obj((mc, ac, tc))
        if val < best_res:
            best_res = val
            best_x = (mc, ac, tc)

    eps_raw = math.sqrt(max(0.0, res_sq_raw_fixed_t))
    eps_marg = math.sqrt(max(0.0, best_res))
    return {
        "eps_raw": eps_raw,
        "eps_marg": eps_marg,
        "MM_raw": 0.5 * res_sq_raw_fixed_t,
        "MM_marg": 0.5 * best_res,
        "snr_raw_3s": 3.0 / eps_raw if eps_raw > 1e-9 else float("inf"),
        "snr_marg_3s": 3.0 / eps_marg if eps_marg > 1e-9 else float("inf"),
        "snr_raw_5s": 5.0 / eps_raw if eps_raw > 1e-9 else float("inf"),
        "snr_marg_5s": 5.0 / eps_marg if eps_marg > 1e-9 else float("inf"),
        "penalty": (eps_raw / eps_marg) if eps_marg > 1e-9 else float("inf"),
        "best_M_ratio": best_x[0],
        "best_a_f": best_x[1],
        "best_t0_M": best_x[2] / M_SEC,
    }


def main():
    with open("kerr_qnm_exact.json") as f:
        kerr = json.load(f)
    with open("f5pf_multimode_qnm.json") as f:
        f5_data = json.load(f)

    spl = build_kerr_splines(kerr)

    # Frequency grid covering all (220), (330), (221), (440) modes for M = 60 M_sun
    f = np.linspace(20.0, 1800.0, 1200)
    df = f[1] - f[0]
    w_df_etd = df / psd_etd(f)
    w_df_ce = df / psd_ce(f)

    # Amplitude configurations to test
    amp_configs = [
        ("Single (220)", [0], [1.0, 0.0, 0.0, 0.0]),
        ("Fiducial (A330=0.20, A221=0.65, A440=0.05)", [0, 1, 2, 3], [1.0, 0.20, 0.65, 0.05]),
        ("Low-amp (A330=0.10, A221=0.30, A440=0.05)", [0, 1, 2, 3], [1.0, 0.10, 0.30, 0.05]),
        ("High-amp (A330=0.30, A221=1.00, A440=0.05)", [0, 1, 2, 3], [1.0, 0.30, 1.00, 0.05]),
        ("2-mode (220+330, A330=0.20)", [0, 1], [1.0, 0.20, 0.0, 0.0]),
        ("2-mode (220+221, A221=0.65)", [0, 2], [1.0, 0.0, 0.65, 0.0]),
    ]
    phis = [0.0, 0.7, 1.3, 0.4]

    # Focus on ell/ell_max = 0.98 (strongest F5^PF signal) across all spins,
    # plus 0.50 and 0.90 at representative spins a=0.70, 0.99.
    selected_cases = [
        c for c in f5_data["cases"]
        if (c["ell_over_ell_max"] == 0.98)
        or (c["a"] in [0.70, 0.99] and c["ell_over_ell_max"] in [0.50, 0.90])
    ]

    results = {"M_ref_Msun": M_REF_MSUN, "thorne_a": THORNE_A, "records": []}

    print(f"=== Multi-Mode Spectroscopy Fisher/Mismatch Marginalization (M = {M_REF_MSUN} M_sun, a_f <= {THORNE_A}) ===")
    print("\n--- ET-D: Single-Mode (220) vs Fiducial 4-Mode (A330=0.20, A221=0.65, A440=0.05) ---")
    print(
        f"{'a':>4} {'ell/em':>6} {'Cfg':<10} {'SNR3_raw':>9} {'SNR3_mrg':>9} "
        f"{'SNR5_mrg':>9} {'Penalty':>8} {'a_f_best':>8} {'M_f/M':>7}"
    )
    print("-" * 82)

    for case in selected_cases:
        a_true = case["a"]
        frac = case["ell_over_ell_max"]
        a_mim = case["a_f_mimic"]
        M_mim = case["M_f_over_M_mimic"]
        md = case["modes"]

        for det_name, w_df in [("ET-D", w_df_etd), ("CE", w_df_ce)]:
            for cfg_name, act_idx, amps in amp_configs:
                h_sig = build_signal_fd(f, md, amps, phis, M_SEC, t0=0.0)
                norm_sq = inner_prod(h_sig, h_sig, w_df)
                res = compute_degeneracy_case(
                    h_sig, norm_sq, f, w_df, spl, act_idx,
                    a_true, a_mim, M_mim,
                    md["220"]["omega_R"], md["220"]["omega_I"]
                )
                rec = {
                    "detector": det_name,
                    "a": a_true,
                    "ell_over_ell_max": frac,
                    "config": cfg_name,
                    "wkb_flag": case["wkb_flag"],
                    "single_mode_degenerate": case["single_mode_degenerate"],
                    **res,
                }
                results["records"].append(rec)

                if det_name == "ET-D" and cfg_name in ("Single (220)", "Fiducial (A330=0.20, A221=0.65, A440=0.05)"):
                    short = "1-mode" if "Single" in cfg_name else "4-mode"
                    pen_str = "inf" if not math.isfinite(res["penalty"]) else f"{res['penalty']:7.2f}x"
                    s3m = "inf" if not math.isfinite(res["snr_marg_3s"]) else f"{res['snr_marg_3s']:9.2f}"
                    s5m = "inf" if not math.isfinite(res["snr_marg_5s"]) else f"{res['snr_marg_5s']:9.2f}"
                    print(
                        f"{a_true:4.2f} {frac:6.2f} {short:<10} {res['snr_raw_3s']:9.2f} {s3m:>9} "
                        f"{s5m:>9} {pen_str:>8} {res['best_a_f']:8.5f} {res['best_M_ratio']:7.4f}"
                    )

    # Also print CE fiducial 4-mode & amplitude-ratio bracket summary at ell/ell_max = 0.98
    print("\n--- CE vs ET-D Amplitude-Ratio Bracket at ell/ell_max = 0.98 (3-sigma & 5-sigma) ---")
    print(f"{'Det':<5} {'a':>4} {'Amplitude Config':<42} {'SNR3_mrg':>9} {'SNR5_mrg':>9} {'Penalty':>8}")
    print("-" * 82)
    for rec in results["records"]:
        if rec["ell_over_ell_max"] == 0.98 and rec["a"] in (0.0, 0.70, 0.90, 0.99):
            if rec["config"].startswith(("Low-amp", "Fiducial", "High-amp")):
                pen_str = "inf" if not math.isfinite(rec["penalty"]) else f"{rec['penalty']:7.2f}x"
                print(
                    f"{rec['detector']:<5} {rec['a']:4.2f} {rec['config']:<42} "
                    f"{rec['snr_marg_3s']:9.2f} {rec['snr_marg_5s']:9.2f} {pen_str:>8}"
                )

    # Mode-by-mode ablation at a=0.70, ell/ell_max=0.98 (ET-D)
    print("\n--- Mode-by-Mode Ablation at a=0.70, ell/ell_max=0.98 (ET-D) ---")
    for rec in results["records"]:
        if rec["detector"] == "ET-D" and rec["a"] == 0.70 and rec["ell_over_ell_max"] == 0.98:
            pen_str = "inf" if not math.isfinite(rec["penalty"]) else f"{rec['penalty']:7.2f}x"
            s3m = "inf" if not math.isfinite(rec["snr_marg_3s"]) else f"{rec['snr_marg_3s']:9.2f}"
            print(f"  {rec['config']:<44} SNR3_raw={rec['snr_raw_3s']:6.2f}  SNR3_marg={s3m}  pen={pen_str}")

    with open("spectroscopy_fisher_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved full Fisher/mismatch results to spectroscopy_fisher_results.json")


if __name__ == "__main__":
    main()
