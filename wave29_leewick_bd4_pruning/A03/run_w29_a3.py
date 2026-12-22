#!/usr/bin/env python3
"""
Wave 29 Track A3: Causality-Preserving UV Regulator for 4D SJ Vacuum MMI & Area Law.

Tests two strictly causality-preserving UV regulators (exact untruncated Pauli-Jordan
matrix i*Delta so rel_leak == 0 identically):
  - Method A: Sorkin-Yazdi local subregion spectral cutoff on exact (W_A, i*Delta_A)
              symplectic eigenvalues nu_k (both hard drop and soft cap).
  - Method B: Massive 4D SJ scalar field via exact retarded Green's function
              K_m = (I + m^2 K_0)^{-1} K_0 for m * L in {0.0, 2.0, 5.0, 10.0}.

Outputs JSON and CSV summaries in the current sandbox working directory.
"""
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve_triangular


L_DIAM = 2.0
HALF_L = L_DIAM / 2.0
V4_DIAM = (math.pi / 24.0) * (L_DIAM ** 4)  # pi/24 * 16 = 2*pi/3

SEEDS = [101, 102, 103]
N_LIST = [1200, 1600]
ML_LIST = [0.0, 2.0, 5.0, 10.0]
NU_CUT_LIST = [0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, float("inf")]
RADII_FRAC = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]


def sprinkle_4d_diamond(n: int, seed: int, half_l: float = HALF_L) -> np.ndarray:
    """Exact uniform Poisson sprinkling of n points into 4D causal diamond |t| + r <= half_l."""
    rng = np.random.default_rng(seed)
    # Marginally: u = half_l - |t| has density proportional to u^3 on [0, half_l]
    u = half_l * (rng.random(n) ** 0.25)
    signs = rng.choice(np.array([-1.0, 1.0]), size=n)
    t = signs * (half_l - u)

    # For given t, spatial ball has radius R = u
    dirs = rng.normal(size=(n, 3))
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / norms
    r = u * (rng.random(n) ** (1.0 / 3.0))
    xyz = dirs * r[:, None]

    pts = np.empty((n, 4), dtype=np.float64)
    pts[:, 0] = t
    pts[:, 1:] = xyz
    # Sort strictly by coordinate time t ascending
    order = np.argsort(pts[:, 0])
    return pts[order]


def build_causal_and_link_matrices(pts: np.ndarray):
    """Build strictly causal matrix C (C[j, i] = 1 iff i < j, j in future of i) and link matrix L."""
    t = pts[:, 0]
    xyz = pts[:, 1:]
    dt = t[:, None] - t[None, :]  # dt[j, i] = t_j - t_i
    diff_x = xyz[:, None, :] - xyz[None, :, :]
    dr2 = np.sum(diff_x * diff_x, axis=2)

    # Strictly lower-triangular because pts is sorted by t ascending
    causal = (dt > 0.0) & (dt * dt > dr2)
    C_int = causal.astype(np.int32)
    # Number of intermediate elements between i and j is (C @ C)[j, i]
    C_f32 = causal.astype(np.float32)
    C2 = C_f32 @ C_f32
    link = (causal & (C2 < 0.5)).astype(np.float64)
    return causal, C_int, link


def select_disjoint_subdiamonds(pts: np.ndarray, half_l: float = HALF_L):
    """
    Select 3 genuinely disjoint, strictly spacelike-separated 4D causal sub-diamonds A, B, C
    centered at t=0 in an equilateral triangle in the x-y plane.
    Condition for containment: d + h <= half_l.
    Condition for strict spacelike separation: sqrt(3) * d > 2 * h.
    """
    h = 0.45 * half_l
    d = 0.54 * half_l
    assert d + h <= half_l + 1e-12
    assert math.sqrt(3.0) * d > 2.0 * h

    centers = [
        np.array([0.0, d * math.cos(2.0 * math.pi * k / 3.0),
                  d * math.sin(2.0 * math.pi * k / 3.0), 0.0])
        for k in range(3)
    ]
    subsets = {}
    for name, c in zip(["A", "B", "C"], centers):
        dt = np.abs(pts[:, 0] - c[0])
        dr = np.linalg.norm(pts[:, 1:] - c[None, 1:], axis=1)
        idx = np.flatnonzero(dt + dr <= h)
        subsets[name] = idx
    return subsets, {"h": h, "d": d, "d_ij": math.sqrt(3.0) * d, "2h": 2.0 * h}


def select_concentric_subdiamonds(pts: np.ndarray, radii_frac=RADII_FRAC, half_l: float = HALF_L):
    """Concentric 4D causal sub-diamonds centered at the origin."""
    t_abs = np.abs(pts[:, 0])
    r = np.linalg.norm(pts[:, 1:], axis=1)
    tau_sum = t_abs + r
    out = {}
    for rf in radii_frac:
        out[rf] = np.flatnonzero(tau_sum <= rf * half_l)
    return out


def compute_massive_retarded_and_sj(link: np.ndarray, rho: float, m: float):
    """
    Compute exact retarded Green's function K_m = (I + m^2 K_0)^{-1} K_0
    where K_0 = (1 / (2*pi*sqrt(6*rho))) * L (discrete retarded integral operator).
    Then Delta_m = K_m - K_m^T and W_m = pos(i * Delta_m).
    """
    n = link.shape[0]
    a_op = 1.0 / (2.0 * math.pi * math.sqrt(6.0 * rho))
    K0 = a_op * link  # strictly lower triangular
    if m == 0.0:
        Km = K0
    else:
        # (I + m^2 K0) Km = K0, unit lower triangular -> exact solve
        A_mat = (m * m) * K0
        A_mat[np.diag_indices(n)] += 1.0
        Km = solve_triangular(A_mat, K0, lower=True, unit_diagonal=True, check_finite=False)

    Delta = Km - Km.T  # real skew-symmetric
    # Exact identity for real skew-symmetric Delta:
    #   Re(W) = (1/2) |i*Delta| = (1/2) sqrt(-Delta^2) = (1/2) sqrt(Delta @ Delta^T)
    S = Delta @ Delta.T
    S = 0.5 * (S + S.T)
    s_evals, s_evecs = np.linalg.eigh(S)
    sqrt_ev = np.sqrt(np.maximum(s_evals, 0.0))
    R = 0.5 * ((s_evecs * sqrt_ev[None, :]) @ s_evecs.T)
    R = 0.5 * (R + R.T)
    return Km, Delta, R, sqrt_ev


def check_microcausality(Delta: np.ndarray, causal: np.ndarray):
    """Check spacelike commutator leakage rel_leak = max(|Delta[spacelike]|) / max(|Delta|)."""
    spacelike = ~(causal | causal.T)
    np.fill_diagonal(spacelike, False)
    max_all = float(np.max(np.abs(Delta)))
    max_sl = float(np.max(np.abs(Delta[spacelike]))) if np.any(spacelike) else 0.0
    rel_leak = max_sl / max_all if max_all > 0.0 else 0.0
    return rel_leak, max_sl, max_all


def local_symplectic_nu(R: np.ndarray, Delta: np.ndarray, idx: np.ndarray, r_tol: float = 1e-12):
    """
    Compute exact local symplectic eigenvalues nu_k >= 1/2 from (W_A, i*Delta_A)
    using the R_A-whitened real skew-symmetric formulation:
        R_A = Re(W_A),   M = R_A^{-1/2} Delta_A R_A^{-1/2}
    Eigenvalues of i*M are +/- sigma_k with 0 <= sigma_k <= 2, and nu_k = 1 / sigma_k.
    Pure modes have sigma_k = 2 (nu_k = 0.5, s = 0).
    """
    if len(idx) < 2:
        return np.array([], dtype=np.float64)

    RA = R[np.ix_(idx, idx)]
    DA = Delta[np.ix_(idx, idx)]
    RA = 0.5 * (RA + RA.T)

    r_evals, r_evecs = np.linalg.eigh(RA)
    r_max = float(np.max(r_evals)) if len(r_evals) > 0 else 0.0
    if r_max <= 0.0:
        return np.array([], dtype=np.float64)

    keep = r_evals > (r_tol * r_max)
    if np.sum(keep) < 2:
        return np.array([], dtype=np.float64)

    inv_sqrt_r = 1.0 / np.sqrt(r_evals[keep])
    U = r_evecs[:, keep] * inv_sqrt_r[None, :]
    M = U.T @ DA @ U
    M = 0.5 * (M - M.T)

    # Exact singular values of real skew-symmetric M come in pairs (sigma_k, sigma_k)
    svals = np.linalg.svd(M, compute_uv=False)
    # Pair them cleanly by taking every second element
    sigma_pairs = svals[0::2]
    # Filter numerical zeros (unentangled null/kernel modes with no symplectic partner)
    pos_sigma = sigma_pairs[sigma_pairs > 1e-12]
    # Clamp tiny numerical overshoot above 2.0 (pure modes)
    pos_sigma = np.minimum(pos_sigma, 2.0)
    nu = 1.0 / pos_sigma
    return nu


def mode_entropy(nu: np.ndarray) -> np.ndarray:
    """Exact von Neumann entropy per bosonic mode for symplectic eigenvalue nu >= 0.5."""
    lp = nu + 0.5
    lm = np.maximum(nu - 0.5, 0.0)
    out = lp * np.log(lp)
    nz = lm > 0.0
    out[nz] -= lm[nz] * np.log(lm[nz])
    return np.maximum(out, 0.0)


def eval_entropy_with_cutoff(nu: np.ndarray, nu_cut: float, mode: str = "exact") -> float:
    if len(nu) == 0:
        return 0.0
    if mode == "exact" or math.isinf(nu_cut):
        return float(np.sum(mode_entropy(nu)))
    elif mode == "hard_drop":
        sel = nu <= nu_cut
        return float(np.sum(mode_entropy(nu[sel])))
    elif mode == "soft_cap":
        nu_eff = np.minimum(nu, nu_cut)
        return float(np.sum(mode_entropy(nu_eff)))
    else:
        raise ValueError(f"Unknown mode: {mode}")


def info_measures(S: dict) -> dict:
    """Compute SSA (all 3 permutations), MI, and MMI I_3 from entropies dict."""
    ssa_B = S["AB"] + S["BC"] - S["B"] - S["ABC"]
    ssa_A = S["AB"] + S["AC"] - S["A"] - S["ABC"]
    ssa_C = S["AC"] + S["BC"] - S["C"] - S["ABC"]
    I_AB = S["A"] + S["B"] - S["AB"]
    I_AC = S["A"] + S["C"] - S["AC"]
    I_BC = S["B"] + S["C"] - S["BC"]
    I3 = S["A"] + S["B"] + S["C"] - S["AB"] - S["AC"] - S["BC"] + S["ABC"]
    return {
        "SSA_B": ssa_B,
        "SSA_A": ssa_A,
        "SSA_C": ssa_C,
        "SSA_min": min(ssa_B, ssa_A, ssa_C),
        "SSA_pass_count": int(ssa_B >= -1e-9) + int(ssa_A >= -1e-9) + int(ssa_C >= -1e-9),
        "I_AB": I_AB,
        "I_AC": I_AC,
        "I_BC": I_BC,
        "I3": I3,
        "MMI_pass": bool(I3 <= 1e-9),
    }


def fit_gamma(radii_frac_list, S_list, r_min=0.45, r_max=0.85):
    """Fit ln(S) = gamma * ln(L_A / L) + c on radii in [r_min, r_max]."""
    xs, ys = [], []
    for rf, s in zip(radii_frac_list, S_list):
        if r_min - 1e-9 <= rf <= r_max + 1e-9 and s > 1e-12:
            xs.append(math.log(rf))
            ys.append(math.log(s))
    if len(xs) < 2:
        return float("nan"), float("nan")
    x = np.array(xs)
    y = np.array(ys)
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), r2


def main():
    t0 = time.time()
    all_records = []
    method_b_rows = []
    method_a_rows = []
    area_law_rows = []

    n_env = os.environ.get("W29_N", "").strip()
    n_list_run = [int(n_env)] if n_env else N_LIST
    tag = f"_n{n_env}" if n_env else ""
    for N in n_list_run:
        rho = N / V4_DIAM
        for seed in SEEDS:
            t_s = time.time()
            pts = sprinkle_4d_diamond(N, seed)
            causal, _C_int, link = build_causal_and_link_matrices(pts)
            n_links = int(np.sum(link))
            n_causal = int(np.sum(causal))

            sub_tri, geom_info = select_disjoint_subdiamonds(pts)
            A, B, C = sub_tri["A"], sub_tri["B"], sub_tri["C"]
            regions = {
                "A": A,
                "B": B,
                "C": C,
                "AB": np.sort(np.concatenate([A, B])),
                "AC": np.sort(np.concatenate([A, C])),
                "BC": np.sort(np.concatenate([B, C])),
                "ABC": np.sort(np.concatenate([A, B, C])),
            }
            concentric = select_concentric_subdiamonds(pts, RADII_FRAC)

            # Verify zero causal overlap between A, B, C
            ab_caus = int(np.sum(causal[np.ix_(A, B)]) + np.sum(causal[np.ix_(B, A)]))
            ac_caus = int(np.sum(causal[np.ix_(A, C)]) + np.sum(causal[np.ix_(C, A)]))
            bc_caus = int(np.sum(causal[np.ix_(B, C)]) + np.sum(causal[np.ix_(C, B)]))

            print(
                f"=== N={N}, seed={seed} | links={n_links}, causal={n_causal} | "
                f"|A|={len(A)}, |B|={len(B)}, |C|={len(C)} | cross_causal=({ab_caus},{ac_caus},{bc_caus}) ===",
                flush=True,
            )

            for mL in ML_LIST:
                m = mL / L_DIAM
                _Km, Delta, W, sj_evals = compute_massive_retarded_and_sj(link, rho, m)
                rel_leak, max_sl, max_all = check_microcausality(Delta, causal)
                # Explicit cross-region commutator check
                d_ab = float(np.max(np.abs(Delta[np.ix_(A, B)])))
                d_ac = float(np.max(np.abs(Delta[np.ix_(A, C)])))
                d_bc = float(np.max(np.abs(Delta[np.ix_(B, C)])))

                # Compute local symplectic spectra once
                nu_tri = {k: local_symplectic_nu(W, Delta, idx) for k, idx in regions.items()}
                nu_conc = {rf: local_symplectic_nu(W, Delta, idx) for rf, idx in concentric.items()}

                # Exact untruncated entropies (Method B)
                S_tri_exact = {k: eval_entropy_with_cutoff(nu, float("inf"), "exact") for k, nu in nu_tri.items()}
                im_exact = info_measures(S_tri_exact)

                S_conc_exact = [eval_entropy_with_cutoff(nu_conc[rf], float("inf"), "exact") for rf in RADII_FRAC]
                gamma_45_75, r2_45_75 = fit_gamma(RADII_FRAC, S_conc_exact, 0.45, 0.75)
                gamma_45_85, r2_45_85 = fit_gamma(RADII_FRAC, S_conc_exact, 0.45, 0.85)
                gamma_35_75, r2_35_75 = fit_gamma(RADII_FRAC, S_conc_exact, 0.35, 0.75)

                # Distribution of local symplectic eigenvalues for A and largest concentric
                nu_A = nu_tri["A"]
                nu_A_stats = {
                    "count": int(len(nu_A)),
                    "min": float(np.min(nu_A)) if len(nu_A) else 0.0,
                    "median": float(np.median(nu_A)) if len(nu_A) else 0.0,
                    "p95": float(np.percentile(nu_A, 95)) if len(nu_A) else 0.0,
                    "max": float(np.max(nu_A)) if len(nu_A) else 0.0,
                }

                rec_b = {
                    "N": N,
                    "seed": seed,
                    "mL": mL,
                    "m": m,
                    "rel_leak": rel_leak,
                    "max_spacelike_comm": max_sl,
                    "cross_Delta_max": max(d_ab, d_ac, d_bc),
                    "n_A": int(len(A)),
                    "n_B": int(len(B)),
                    "n_C": int(len(C)),
                    "S_A": S_tri_exact["A"],
                    "S_B": S_tri_exact["B"],
                    "S_C": S_tri_exact["C"],
                    "S_AB": S_tri_exact["AB"],
                    "S_AC": S_tri_exact["AC"],
                    "S_BC": S_tri_exact["BC"],
                    "S_ABC": S_tri_exact["ABC"],
                    **im_exact,
                    "gamma_45_75": gamma_45_75,
                    "r2_45_75": r2_45_75,
                    "gamma_45_85": gamma_45_85,
                    "r2_45_85": r2_45_85,
                    "gamma_35_75": gamma_35_75,
                    "r2_35_75": r2_35_75,
                    "nu_A_max": nu_A_stats["max"],
                    "nu_A_p95": nu_A_stats["p95"],
                }
                method_b_rows.append(rec_b)

                for rf, s_val in zip(RADII_FRAC, S_conc_exact):
                    area_law_rows.append({
                        "N": N,
                        "seed": seed,
                        "mL": mL,
                        "regulator": "exact",
                        "nu_cut": "inf",
                        "r_frac": rf,
                        "n_sub": int(len(concentric[rf])),
                        "S": s_val,
                    })

                print(
                    f"  mL={mL:4.1f} | rel_leak={rel_leak:.2e} | "
                    f"SSA_min={im_exact['SSA_min']:+.4f} ({im_exact['SSA_pass_count']}/3) | "
                    f"I3={im_exact['I3']:+.4f} | "
                    f"gamma[0.45-0.85]={gamma_45_85:.3f} (R2={r2_45_85:.3f}) | "
                    f"S_A={S_tri_exact['A']:.2f}, nu_max={nu_A_stats['max']:.2f}",
                    flush=True,
                )

                # Method A: local subregion spectral cutoff (run for mL=0.0, and also mL=5.0, 10.0)
                if mL in (0.0, 5.0, 10.0):
                    for mode in ("hard_drop", "soft_cap"):
                        for nu_cut in NU_CUT_LIST:
                            S_tri_a = {
                                k: eval_entropy_with_cutoff(nu, nu_cut, mode)
                                for k, nu in nu_tri.items()
                            }
                            im_a = info_measures(S_tri_a)
                            S_conc_a = [
                                eval_entropy_with_cutoff(nu_conc[rf], nu_cut, mode)
                                for rf in RADII_FRAC
                            ]
                            g_45_75, r2_1 = fit_gamma(RADII_FRAC, S_conc_a, 0.45, 0.75)
                            g_45_85, r2_2 = fit_gamma(RADII_FRAC, S_conc_a, 0.45, 0.85)
                            nu_cut_str = "inf" if math.isinf(nu_cut) else f"{nu_cut:.1f}"
                            rec_a = {
                                "N": N,
                                "seed": seed,
                                "mL": mL,
                                "mode": mode,
                                "nu_cut": nu_cut_str,
                                "rel_leak": rel_leak,
                                "S_A": S_tri_a["A"],
                                "S_B": S_tri_a["B"],
                                "S_C": S_tri_a["C"],
                                "S_ABC": S_tri_a["ABC"],
                                **im_a,
                                "gamma_45_75": g_45_75,
                                "r2_45_75": r2_1,
                                "gamma_45_85": g_45_85,
                                "r2_45_85": r2_2,
                            }
                            method_a_rows.append(rec_a)

                            if mL == 0.0 and nu_cut in (2.0, 5.0, 10.0):
                                for rf, s_val in zip(RADII_FRAC, S_conc_a):
                                    area_law_rows.append({
                                        "N": N,
                                        "seed": seed,
                                        "mL": mL,
                                        "regulator": mode,
                                        "nu_cut": nu_cut_str,
                                        "r_frac": rf,
                                        "n_sub": int(len(concentric[rf])),
                                        "S": s_val,
                                    })

                all_records.append({
                    "N": N,
                    "seed": seed,
                    "mL": mL,
                    "n_links": n_links,
                    "n_causal": n_causal,
                    "geom_info": geom_info,
                    "rel_leak": rel_leak,
                    "S_conc_exact": {str(rf): float(s) for rf, s in zip(RADII_FRAC, S_conc_exact)},
                    "nu_A_stats": nu_A_stats,
                    "method_b": rec_b,
                })

            print(f"  [seed elapsed: {time.time() - t_s:.1f}s]", flush=True)

    # Write CSV summaries
    def write_csv(path, rows):
        if not rows:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(f"w29_a3_method_b{tag}.csv", method_b_rows)
    write_csv(f"w29_a3_method_a{tag}.csv", method_a_rows)
    write_csv(f"w29_a3_area_law{tag}.csv", area_law_rows)

    # Aggregate summaries
    def agg_group(rows, keys):
        groups = {}
        for r in rows:
            gk = tuple(r[k] for k in keys)
            groups.setdefault(gk, []).append(r)
        out = []
        for gk, items in groups.items():
            d = dict(zip(keys, gk))
            d["n_runs"] = len(items)
            d["rel_leak_max"] = max(x["rel_leak"] for x in items)
            d["ssa_pass_total"] = sum(x["SSA_pass_count"] for x in items)
            d["ssa_checks_total"] = 3 * len(items)
            d["ssa_min"] = min(x["SSA_min"] for x in items)
            d["ssa_mean"] = float(np.mean([x["SSA_min"] for x in items]))
            d["I3_mean"] = float(np.mean([x["I3"] for x in items]))
            d["I3_std"] = float(np.std([x["I3"] for x in items], ddof=0))
            d["I3_min"] = min(x["I3"] for x in items)
            d["I3_max"] = max(x["I3"] for x in items)
            d["mmi_pass_runs"] = sum(int(x["MMI_pass"]) for x in items)
            g75 = [x["gamma_45_75"] for x in items if not math.isnan(x["gamma_45_75"])]
            g85 = [x["gamma_45_85"] for x in items if not math.isnan(x["gamma_45_85"])]
            d["gamma_45_75_mean"] = float(np.mean(g75)) if g75 else float("nan")
            d["gamma_45_75_std"] = float(np.std(g75, ddof=0)) if g75 else float("nan")
            d["gamma_45_85_mean"] = float(np.mean(g85)) if g85 else float("nan")
            d["gamma_45_85_std"] = float(np.std(g85, ddof=0)) if g85 else float("nan")
            out.append(d)
        return out

    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "params": {
            "L_diam": L_DIAM,
            "V4_diam": V4_DIAM,
            "N_list": N_LIST,
            "seeds": SEEDS,
            "mL_list": ML_LIST,
            "nu_cut_list": ["inf" if math.isinf(x) else x for x in NU_CUT_LIST],
            "radii_frac": RADII_FRAC,
        },
        "method_b_agg": agg_group(method_b_rows, ["N", "mL"]),
        "method_a_agg": agg_group(method_a_rows, ["N", "mL", "mode", "nu_cut"]),
        "records": all_records,
    }
    Path(f"w29_a3_results{tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDONE in {time.time() - t0:.1f}s. Saved w29_a3_results{tag}.json and CSVs.")


if __name__ == "__main__":
    main()
