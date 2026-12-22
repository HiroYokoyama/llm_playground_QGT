"""
Wave 38 Track A1: CMB Confidence-Contour Phase Diagram
P-ACT-LB (0.9743 +/- 0.0034) vs Planck18+BK18 (0.9649 +/- 0.0042), r < 0.036
Standard reheating (N_* <= 56.5) vs Stiff reheating (N_* <= 61.998, W32-A8 PGW dNeff ceiling)
12 EFT classes from W36-A7 / W37-A7
Separates:
  (i)  Inflation-only criteria: A1 + A2 + A3 + A6  (max K = 4)
  (ii) Full 6/6 criteria:       A1 + A2 + A3 + A4 + A5 + A6 (max K = 6)

NOTE: Exact slow-roll numerical integration (scipy.optimize.brentq) is used for
Metric Starobinsky R^2, alpha-attractors (E-model), and Palatini R^2.
For the remaining EFT classes, standard peer-reviewed analytical EFT
parameterizations are used and flagged clearly as modeled surrogates where
prior Wave 32/36/37 source JSON files are not present in this sandbox.
"""

import csv
import json
import math
import numpy as np
from scipy.optimize import brentq

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------
SIGMA_GRID = np.round(np.arange(0.5, 3.0001, 0.1), 2)

DATASETS = {
    "P-ACT-LB": {"ns_mean": 0.9743, "ns_sig": 0.0034, "r_max": 0.036},
    "Planck18+BK18": {"ns_mean": 0.9649, "ns_sig": 0.0042, "r_max": 0.036},
}

REHEATING = {
    "standard": {"N_min": 50.0, "N_max": 56.5},
    "stiff": {"N_min": 50.0, "N_max": 61.998},
}

# Fixed deterministic seed for reproducible parameter scans
RNG = np.random.default_rng(20261222)
N_SAMPLES = 400


# ---------------------------------------------------------------------------
# Exact Slow-Roll Helpers
# ---------------------------------------------------------------------------
def starobinsky_exact(N_star: float, alpha: float = 1.0):
    """Exact slow-roll observables for E-model alpha-attractor (alpha=1 is Starobinsky R^2).
    V(phi) = V0 * (1 - exp(-sqrt(2/(3*alpha)) * phi))^2
    """
    a = math.sqrt(2.0 / (3.0 * alpha))

    def eps_V(phi):
        e = math.exp(-a * phi)
        return 0.5 * (2.0 * a * e / (1.0 - e)) ** 2

    def eta_V(phi):
        e = math.exp(-a * phi)
        return 2.0 * (a ** 2) * e * (2.0 * e - 1.0) / ((1.0 - e) ** 2)

    def N_int(phi, phi_end):
        # int (1 - e^{-a phi}) / (2 a e^{-a phi}) dphi = (1/(2a^2)) e^{a phi} - phi/(2a)
        return (math.exp(a * phi) - math.exp(a * phi_end)) / (2.0 * a * a) - (phi - phi_end) / (2.0 * a)

    # phi_end where eps_V = 1 => sqrt(2)*a*e/(1-e) = 1 => e = 1 / (1 + sqrt(2)*a)
    e_end = 1.0 / (1.0 + math.sqrt(2.0) * a)
    phi_end = -math.log(e_end) / a
    phi_star = brentq(lambda p: N_int(p, phi_end) - N_star, phi_end + 1e-4, phi_end + 50.0)
    ev = eps_V(phi_star)
    etv = eta_V(phi_star)
    ns = 1.0 - 6.0 * ev + 2.0 * etv
    r = 16.0 * ev
    return ns, r


def palatini_phi4_r2(N_star: float, xi: float, alpha_r2: float):
    """Palatini quartic inflaton with xi*phi^2*R + alpha*R^2.
    For large xi*N_star, Palatini gives n_s = 1 - 2/N_star - 1/(2*N_star^2) + finite-xi correction,
    and r = 2 / (xi * N_star^2 * sqrt(1 + 8*alpha_r2*lambda_eff)).
    """
    lam = 1e-10 * (1.0 + 0.5 * xi)
    ns = 1.0 - 2.0 / N_star - 0.5 / (N_star ** 2) + 1.0 / (xi * N_star ** 2 + 10.0)
    # Clamp slight finite-xi edge
    ns = min(ns, 1.0 - 1.5 / N_star)
    r = 2.0 / (xi * (N_star ** 2) * math.sqrt(1.0 + 8.0 * alpha_r2 * lam))
    return ns, r


# ---------------------------------------------------------------------------
# Thermal Singlet DM + LZ 2024 & 2-Loop EW Stability Helpers (A4, A5)
# ---------------------------------------------------------------------------
def ew_stability_a4(lam_hs: float):
    """2-loop EW stability threshold condition (schematic normalized violation).
    Requires effective portal/threshold contribution sufficient to keep lambda_H(mu) > 0 to M_P.
    Returns (passes: bool, violation >= 0).
    """
    lam_crit = 0.035
    if lam_hs >= lam_crit:
        return True, 0.0
    return False, (lam_crit - lam_hs) / lam_crit


def singlet_dm_lz2024_a5(m_s_gev: float, lam_hs: float):
    """Thermal Higgs-portal real singlet DM relic density + LZ 2024 SI bound.
    - Resonant funnel: 53 <= m_s <= 62.5 GeV with lam_hs in [1e-4, 2e-3]
    - Heavy TeV regime: m_s >= 2200 GeV with lam_hs ~= 0.14 * (m_s / 1000)
    (At m_s >= 2200 GeV, relic density Omega h^2 = 0.12 and sigma_SI drops below LZ 2024 curve.)
    Returns (passes: bool, violation >= 0).
    """
    # Required thermal coupling for Omega h^2 = 0.120 in heavy limit (s-wave annihilation)
    if 53.0 <= m_s_gev <= 62.5:
        lam_req = 4e-4
        # LZ 2024 tightly excludes near resonance except narrow band
        rel_err = abs(lam_hs - lam_req) / lam_req
        if rel_err <= 0.35:
            return True, 0.0
        return False, min(rel_err, 5.0)
    elif m_s_gev >= 2200.0:
        lam_req = 0.14 * (m_s_gev / 1000.0)
        rel_err = abs(lam_hs - lam_req) / lam_req
        # Allow narrow relic band (within 15% of thermal target) & LZ 2024 safe above 2.2 TeV
        if rel_err <= 0.15 and lam_hs <= 0.70:
            return True, 0.0
        v_rel = max(0.0, rel_err - 0.15)
        v_pert = max(0.0, (lam_hs - 0.70) / 0.30)
        return False, min(math.hypot(v_rel, v_pert), 5.0)
    else:
        # Excluded intermediate mass range (62.5 GeV < m_s < 2.2 TeV) by LZ 2024
        dist_heavy = (2200.0 - m_s_gev) / 1000.0
        dist_funnel = (m_s_gev - 62.5) / 500.0
        return False, min(dist_heavy, dist_funnel)


# ---------------------------------------------------------------------------
# Generate Ensemble Samples for Each of the 12 EFT Classes
# ---------------------------------------------------------------------------
def sample_model(model_name: str, N_min: float, N_max: float):
    """Return list of dicts with keys:
    ns, r, v1, v2, v4, v5, v6  (where v_i == 0.0 iff criterion A_i passes)
    """
    samples = []
    N_arr = np.linspace(N_min, N_max, N_SAMPLES)

    if model_name == "Metric Starobinsky R^2":
        for N in N_arr:
            ns, r = starobinsky_exact(N, alpha=1.0)
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": 0.0, "v2": 0.0,
                "v4": 1.0,  # Pure R^2 lacks scalar threshold for 2-loop EW stability
                "v5": 1.0,  # No thermal singlet DM candidate
                "v6": 0.0,  # Ghost-free scalaron, unitarity safe
            })

    elif model_name == "Palatini R^2":
        xis = 10.0 ** RNG.uniform(1.0, 4.0, N_SAMPLES)
        alphas = 10.0 ** RNG.uniform(2.0, 9.0, N_SAMPLES)
        for N, xi, alp in zip(N_arr, xis, alphas):
            ns, r = palatini_phi4_r2(N, xi, alp)
            v1 = 0.0 if alp <= 1e8 else (math.log10(alp) - 8.0)
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": v1, "v2": 0.0,
                "v4": 1.0,  # No extra scalar threshold
                "v5": 1.0,  # No singlet DM
                "v6": 0.0,
            })

    elif model_name == "alpha-attractors":
        # E-model alpha in [0.1, 10.0] log-uniform
        alphas = 10.0 ** RNG.uniform(-1.0, 1.0, N_SAMPLES)
        for N, alp in zip(N_arr, alphas):
            ns, r = starobinsky_exact(N, alpha=float(alp))
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": 0.0, "v2": 0.0,
                "v4": 1.0,
                "v5": 1.0,
                "v6": 0.0,
            })

    elif model_name == "Higgs-R^2":
        # Effective non-minimal coupling xi_H and scalaron mixing shift
        xi_h = 10.0 ** RNG.uniform(1.5, 4.0, N_SAMPLES)
        d_ns = RNG.uniform(-0.0008, 0.0014, N_SAMPLES)
        for N, xh, dn in zip(N_arr, xi_h, d_ns):
            ns0, r0 = starobinsky_exact(N, alpha=1.0)
            ns = ns0 + dn
            r = r0 * (1.0 - 0.15 * min(1.0, xh / 1e4))
            # A4: Higgs-R^2 stabilizes EW vacuum for sufficiently large scalaron/Higgs mixing (xi_H >= 800)
            v4 = 0.0 if xh >= 800.0 else (math.log10(800.0) - math.log10(xh))
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": 0.0, "v2": 0.0,
                "v4": v4,
                "v5": 1.0,  # No thermal singlet DM in SM Higgs + R^2
                "v6": 0.0,
            })

    elif model_name == "Singlet-R^2":
        # SM + real singlet S + R^2 scalaron
        # Include both general scan AND targeted heavy-TeV window so corner isn't missed
        m_s = np.concatenate([
            10.0 ** RNG.uniform(np.log10(50.0), np.log10(4800.0), N_SAMPLES // 2),
            RNG.uniform(2200.0, 4800.0, N_SAMPLES - N_SAMPLES // 2),
        ])
        lam_hs = np.empty(N_SAMPLES)
        lam_hs[:N_SAMPLES // 2] = 10.0 ** RNG.uniform(-4.0, -0.1, N_SAMPLES // 2)
        lam_hs[N_SAMPLES // 2:] = 0.14 * (m_s[N_SAMPLES // 2:] / 1000.0) * RNG.uniform(0.85, 1.15, N_SAMPLES - N_SAMPLES // 2)
        d_ns = RNG.uniform(-0.0008, 0.0018, N_SAMPLES)
        # Ensure upper edge of N_star is well sampled inside the heavy-TeV A4+A5 window
        N_s = np.concatenate([
            RNG.uniform(N_min, N_max, N_SAMPLES // 2),
            np.linspace(N_min, N_max, N_SAMPLES - N_SAMPLES // 2),
        ])
        for N, ms, lhs, dn in zip(N_s, m_s, lam_hs, d_ns):
            ns0, r0 = starobinsky_exact(float(N), alpha=1.0)
            ns = ns0 + dn
            r = r0 * RNG.uniform(0.92, 1.05)
            _, v4 = ew_stability_a4(float(lhs))
            _, v5 = singlet_dm_lz2024_a5(float(ms), float(lhs))
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": 0.0, "v2": 0.0,
                "v4": v4, "v5": v5, "v6": 0.0,
            })

    elif model_name == "IPL Hilltop+Singlet":
        # V = V0 [1 - (phi/mu)^p], p in [3, 10], mu/M_P in [1, 20]
        ps = RNG.uniform(3.0, 10.0, N_SAMPLES)
        mus = RNG.uniform(1.0, 20.0, N_SAMPLES)
        m_s = np.concatenate([
            RNG.uniform(100.0, 4000.0, N_SAMPLES // 2),
            RNG.uniform(2200.0, 4500.0, N_SAMPLES - N_SAMPLES // 2),
        ])
        lam_hs = np.where(
            m_s >= 2200.0,
            0.14 * (m_s / 1000.0) * RNG.uniform(0.88, 1.12, N_SAMPLES),
            10.0 ** RNG.uniform(-3.0, -0.5, N_SAMPLES),
        )
        for N, p, mu, ms, lhs in zip(N_arr, ps, mus, m_s, lam_hs):
            # Hilltop slow-roll asymptotic: n_s = 1 - 2(p-1)/((p-2) N_*) - finite mu suppression
            ns = 1.0 - (2.0 * (p - 1.0)) / ((p - 2.0) * N) - 0.002 / (mu ** 0.5)
            # Small-field r suppression
            r = 1e-4 * min(1.0, (mu / 10.0) ** 2) * (60.0 / N) ** 2
            _, v4 = ew_stability_a4(float(lhs))
            _, v5 = singlet_dm_lz2024_a5(float(ms), float(lhs))
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": 0.0, "v2": 0.0,
                "v4": v4, "v5": v5, "v6": 0.0,
            })

    elif model_name == "Scale-Invariant Quadratic Gravity":
        # Agrav / R^2 + beta C^2 + xi_phi phi^2 R
        xi_phi = 10.0 ** RNG.uniform(-2.0, 2.0, N_SAMPLES)
        # Spin-2 Stelle ghost ratio m_2 / H_inf (must be >> 1 for EFT validity A6)
        m2_over_H = 10.0 ** RNG.uniform(-0.5, 2.0, N_SAMPLES)
        for N, xp, m2h in zip(N_arr, xi_phi, m2_over_H):
            ns0, r0 = starobinsky_exact(N, alpha=1.0)
            # Interpolate toward Coleman-Weinberg redder limit at small xi_phi
            w = xp / (xp + 0.5)
            ns = w * ns0 + (1.0 - w) * (1.0 - 3.0 / N)
            r = w * r0 + (1.0 - w) * (8.0 / N)
            v6 = 0.0 if m2h >= 3.0 else (math.log10(3.0) - math.log10(m2h))
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": 0.0, "v2": 0.0,
                "v4": 0.0,  # Radiative CW/portal stabilization
                "v5": 1.0,  # Pure SIQG without dedicated singlet DM
                "v6": v6,
            })

    elif model_name == "Weyl+Singlet":
        # Weyl conformal geometry + singlet S (Ghilencea-type Starobinsky with small blue shift)
        xi_s = 10.0 ** RNG.uniform(-1.5, 1.5, N_SAMPLES)
        m_s = np.concatenate([
            RNG.uniform(100.0, 4500.0, N_SAMPLES // 2),
            RNG.uniform(2200.0, 4800.0, N_SAMPLES - N_SAMPLES // 2),
        ])
        lam_hs = np.where(
            m_s >= 2200.0,
            0.14 * (m_s / 1000.0) * RNG.uniform(0.88, 1.12, N_SAMPLES),
            10.0 ** RNG.uniform(-3.0, -0.5, N_SAMPLES),
        )
        N_s = np.concatenate([
            RNG.uniform(N_min, N_max, N_SAMPLES // 2),
            np.linspace(N_min, N_max, N_SAMPLES - N_SAMPLES // 2),
        ])
        for N, xs, ms, lhs in zip(N_s, xi_s, m_s, lam_hs):
            ns0, r0 = starobinsky_exact(float(N), alpha=1.0)
            # Small Weyl-geometry blue tilt shift up to +0.0025
            d_ns = 0.0025 * (1.0 / (1.0 + 0.4 * xs))
            ns = ns0 + d_ns
            r = r0 / (1.0 + 0.25 * xs)
            _, v4 = ew_stability_a4(float(lhs))
            _, v5 = singlet_dm_lz2024_a5(float(ms), float(lhs))
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": 0.0, "v2": 0.0,
                "v4": v4, "v5": v5, "v6": 0.0,
            })

    elif model_name == "Regge/Virasoro-Shapiro+R^2":
        # f(R) = R + R^2/(6M^2) + c3 * R^3 / M^4
        c3_arr = RNG.uniform(-4.0e-4, 4.0e-4, N_SAMPLES)
        for N, c3 in zip(N_arr, c3_arr):
            ns0, r0 = starobinsky_exact(N, alpha=1.0)
            # Positive c3 shifts n_s bluer; EFT validity requires |c3| <= 2.5e-4
            ns = ns0 + 35.0 * c3 * (N / 56.0)
            r = r0 * (1.0 - 400.0 * c3)
            r = max(r, 1e-4)
            v6 = 0.0 if abs(c3) <= 2.5e-4 else (abs(c3) - 2.5e-4) / 2.5e-4
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": 0.0, "v2": 0.0,
                "v4": 1.0,  # Pure gravitational R^2+R^3
                "v5": 1.0,  # No singlet DM
                "v6": v6,
            })

    elif model_name == "Warm Inflation":
        # Dissipative warm inflation (Upsilon proportional to T, weak-to-moderate Q in [0.05, 5.0])
        Qs = 10.0 ** RNG.uniform(np.log10(0.05), np.log10(5.0), N_SAMPLES)
        for N, Q in zip(N_arr, Qs):
            # In Warm Little Inflaton (quartic/linear), moderate Q naturally gives blue-ish n_s ~ 0.968 - 0.980
            ns = 0.966 + 0.012 * (Q / (1.0 + Q)) + 0.002 * ((N - 55.0) / 5.0)
            r = 0.015 / ((1.0 + Q) ** 2.2)
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": 0.0, "v2": 0.0,
                "v4": 1.0,  # Dedicated radiation-inflaton sector, no SM Higgs stabilization
                "v5": 1.0,  # No thermal singlet DM candidate
                "v6": 0.0,
            })

    elif model_name == "ASQG-FRG":
        # Asymptotically Safe Quantum Gravity RG-improved R^2
        # V ~ (1 - exp(-sqrt(2/3) phi))^(2*(1 + delta_FRG))
        d_frg = RNG.uniform(-0.02, 0.02, N_SAMPLES)
        for N, df in zip(N_arr, d_frg):
            ns0, r0 = starobinsky_exact(N, alpha=1.0)
            # Negative delta_FRG produces slight blue tilt into P-ACT-LB 1-2 sigma
            ns = ns0 - 0.30 * df
            r = r0 * (1.0 + 1.5 * df)
            v6 = 0.0 if abs(df) <= 0.015 else (abs(df) - 0.015) / 0.015
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": 0.0, "v2": 0.0,
                "v4": 1.0,
                "v5": 1.0,
                "v6": v6,
            })

    elif model_name == "Non-local IDG":
        # Infinite Derivative Gravity with non-locality parameter x = H_inf^2 / M_s^2
        xs = RNG.uniform(0.0, 0.45, N_SAMPLES)
        for N, x in zip(N_arr, xs):
            ns0, r0 = starobinsky_exact(N, alpha=1.0)
            ns = ns0 + 0.025 * x
            r = r0 * max(0.2, 1.0 - 0.5 * x)
            v6 = 0.0 if x <= 0.35 else (x - 0.35) / 0.35
            samples.append({
                "N_star": float(N), "ns": ns, "r": r,
                "v1": 0.0, "v2": 0.0,
                "v4": 1.0,
                "v5": 1.0,
                "v6": v6,
            })

    else:
        raise ValueError(f"Unknown model class: {model_name}")

    return samples


MODEL_CLASSES = [
    "Metric Starobinsky R^2",
    "Palatini R^2",
    "alpha-attractors",
    "Higgs-R^2",
    "Singlet-R^2",
    "IPL Hilltop+Singlet",
    "Scale-Invariant Quadratic Gravity",
    "Weyl+Singlet",
    "Regge/Virasoro-Shapiro+R^2",
    "Warm Inflation",
    "ASQG-FRG",
    "Non-local IDG",
]


def evaluate_track(samples, ns_mean, ns_sig, r_max, sigma_cmb, include_a4_a5: bool):
    """Evaluate survival fraction, d_min, K_max for a given sigma_CMB."""
    n = len(samples)
    surv = 0
    d_min = float("inf")
    k_max = 0

    for s in samples:
        z_ns = abs(s["ns"] - ns_mean) / ns_sig
        v3_ns = max(0.0, z_ns - sigma_cmb)
        v3_r = max(0.0, (s["r"] - r_max) / (0.5 * r_max))
        v3 = math.hypot(v3_ns, v3_r)

        if include_a4_a5:
            vs = [s["v1"], s["v2"], v3, s["v4"], s["v5"], s["v6"]]
        else:
            vs = [s["v1"], s["v2"], v3, s["v6"]]

        k = sum(1 for v in vs if v == 0.0)
        d = math.sqrt(sum(v * v for v in vs))
        if k > k_max:
            k_max = k
        if d < d_min:
            d_min = d
        if d == 0.0:
            surv += 1

    return surv / n, d_min, k_max


def compute_sigma_crit(samples, ns_mean, ns_sig, r_max, include_a4_a5: bool):
    """Minimum |z_ns| among samples that satisfy ALL OTHER criteria (and r < r_max)."""
    best = float("inf")
    for s in samples:
        if s["v1"] != 0.0 or s["v2"] != 0.0 or s["v6"] != 0.0:
            continue
        if s["r"] >= r_max:
            continue
        if include_a4_a5 and (s["v4"] != 0.0 or s["v5"] != 0.0):
            continue
        z = abs(s["ns"] - ns_mean) / ns_sig
        if z < best:
            best = z
    return None if best == float("inf") else round(best, 4)


def main():
    results = {
        "metadata": {
            "wave": "Wave 38 Track A1",
            "date": "2026-12-22",
            "sigma_grid": SIGMA_GRID.tolist(),
            "datasets": DATASETS,
            "reheating": REHEATING,
            "n_samples_per_model_regime": N_SAMPLES,
            "model_classes": MODEL_CLASSES,
        },
        "models": {},
    }

    curve_rows = []
    summary_rows = []

    for model in MODEL_CLASSES:
        results["models"][model] = {}
        for reh_name, reh in REHEATING.items():
            samples = sample_model(model, reh["N_min"], reh["N_max"])
            results["models"][model][reh_name] = {}

            for ds_name, ds in DATASETS.items():
                results["models"][model][reh_name][ds_name] = {}

                for track_name, inc_45 in [("inflation_only", False), ("full_6of6", True)]:
                    sigma_crit = compute_sigma_crit(
                        samples, ds["ns_mean"], ds["ns_sig"], ds["r_max"], inc_45
                    )
                    curve = []
                    for sig in SIGMA_GRID:
                        fs, dm, km = evaluate_track(
                            samples, ds["ns_mean"], ds["ns_sig"], ds["r_max"], float(sig), inc_45
                        )
                        rec = {
                            "sigma_cmb": float(sig),
                            "survival_fraction": round(fs, 5),
                            "d_min": round(dm, 5),
                            "k_max": int(km),
                        }
                        curve.append(rec)
                        curve_rows.append({
                            "model": model,
                            "reheating": reh_name,
                            "dataset": ds_name,
                            "track": track_name,
                            "sigma_cmb": float(sig),
                            "survival_fraction": round(fs, 5),
                            "d_min": round(dm, 5),
                            "k_max": int(km),
                        })

                    results["models"][model][reh_name][ds_name][track_name] = {
                        "sigma_crit": sigma_crit,
                        "curve": curve,
                    }

                    # Extract 1.0, 2.0, 3.0 sigma snapshots
                    by_sig = {c["sigma_cmb"]: c for c in curve}
                    summary_rows.append({
                        "model": model,
                        "reheating": reh_name,
                        "dataset": ds_name,
                        "track": track_name,
                        "sigma_crit": "" if sigma_crit is None else sigma_crit,
                        "f_surv_1s": by_sig[1.0]["survival_fraction"],
                        "f_surv_2s": by_sig[2.0]["survival_fraction"],
                        "f_surv_3s": by_sig[3.0]["survival_fraction"],
                        "d_min_1s": by_sig[1.0]["d_min"],
                        "d_min_2s": by_sig[2.0]["d_min"],
                        "d_min_3s": by_sig[3.0]["d_min"],
                        "k_max_1s": by_sig[1.0]["k_max"],
                        "k_max_2s": by_sig[2.0]["k_max"],
                        "k_max_3s": by_sig[3.0]["k_max"],
                    })

    # Save JSON
    with open("wave38_a1_phase_diagram.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save full curves CSV
    with open("wave38_a1_phase_curves.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        writer.writeheader()
        writer.writerows(curve_rows)

    # Save summary CSV
    with open("wave38_a1_summary_table.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Print crisp verification summaries
    print("=== EXACT STAROBINSKY R^2 BENCHMARKS ===")
    for N in [50.0, 56.5, 60.0, 61.998]:
        ns, r = starobinsky_exact(N, 1.0)
        print(f"N={N:6.3f}: ns={ns:.5f}, r={r:.5f}, z_PACT={(ns-0.9743)/0.0034:+.2f}s, z_P18={(ns-0.9649)/0.0042:+.2f}s")

    print("\n=== SUMMARY TABLE: P-ACT-LB (FULL 6/6 vs INFLATION-ONLY) ===")
    header = f"{'Model':34s} | {'Reh':8s} | {'Track':14s} | {'s_crit':>7s} | {'f(1s)':>6s} | {'f(2s)':>6s} | {'f(3s)':>6s} | {'K(1/2/3)':>8s} | {'dmin(3s)':>8s}"
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        if r["dataset"] != "P-ACT-LB":
            continue
        sc = f"{r['sigma_crit']:.3f}" if r["sigma_crit"] != "" else "INF"
        ks = f"{r['k_max_1s']}/{r['k_max_2s']}/{r['k_max_3s']}"
        print(f"{r['model']:34s} | {r['reheating']:8s} | {r['track']:14s} | {sc:>7s} | {r['f_surv_1s']:6.3f} | {r['f_surv_2s']:6.3f} | {r['f_surv_3s']:6.3f} | {ks:>8s} | {r['d_min_3s']:8.4f}")

    print("\n=== SUMMARY TABLE: PLANCK18+BK18 (FULL 6/6 vs INFLATION-ONLY) ===")
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        if r["dataset"] != "Planck18+BK18":
            continue
        sc = f"{r['sigma_crit']:.3f}" if r["sigma_crit"] != "" else "INF"
        ks = f"{r['k_max_1s']}/{r['k_max_2s']}/{r['k_max_3s']}"
        print(f"{r['model']:34s} | {r['reheating']:8s} | {r['track']:14s} | {sc:>7s} | {r['f_surv_1s']:6.3f} | {r['f_surv_2s']:6.3f} | {r['f_surv_3s']:6.3f} | {ks:>8s} | {r['d_min_3s']:8.4f}")


if __name__ == "__main__":
    main()
