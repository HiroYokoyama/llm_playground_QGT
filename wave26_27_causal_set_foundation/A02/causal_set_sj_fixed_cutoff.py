#!/usr/bin/env python3
"""
Follow-up analysis with:
1. Fixed ABSOLUTE Sorkin-Yazdi UV eigenvalue cutoffs lambda_min (independent of sub-diamond size N_A)
   to eliminate the spurious relative-cutoff suppression on larger sub-diamonds.
2. Proper Strong Subadditivity (SSA) test on mutually DISJOINT spacelike-separated causal diamonds
   A, B, C (verifying A ∩ B = B ∩ C = A ∩ C = ∅ and spacelike separation).
3. Emergent HTN effective bond dimension ln(chi_eff) = S_SJ(A) / N_links(∂A) under absolute cutoff.
"""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from causal_set_sj_htn import (
    OUT_DIR,
    sprinkle_2d_diamond,
    sprinkle_4d_diamond,
    compute_link_matrix,
    build_sj_state,
    subdiamond_2d_idx,
    subdiamond_4d_idx,
    count_boundary_links,
    fit_models_2d,
    fit_models_4d,
)


def sj_entropy_abs_cutoff(W_SJ: np.ndarray, iDelta: np.ndarray, idx: np.ndarray, lambda_min: float):
    """Exact Sorkin Gaussian entanglement entropy keeping modes |sigma_k| > lambda_min (ABSOLUTE cutoff)."""
    if len(idx) == 0:
        return 0.0, 0
    D_A = iDelta[np.ix_(idx, idx)]
    W_A = W_SJ[np.ix_(idx, idx)]
    sigma, V = np.linalg.eigh(D_A)
    keep = np.abs(sigma) > lambda_min
    n_modes = int(np.sum(keep))
    if n_modes == 0:
        return 0.0, 0
    sig_k = sigma[keep]
    P = V[:, keep]
    inv_sqrt_abs = 1.0 / np.sqrt(np.abs(sig_k))
    sgn = np.sign(sig_k)
    W_proj = P.conj().T @ W_A @ P
    H = (inv_sqrt_abs[:, None] * W_proj) * inv_sqrt_abs[None, :]
    H = 0.5 * (H + H.conj().T)
    h, U = np.linalg.eigh(H)
    h = np.maximum(h, 0.0)
    R = (U * np.sqrt(h)[None, :]) @ U.conj().T
    M_herm = (R * sgn[None, :]) @ R
    M_herm = 0.5 * (M_herm + M_herm.conj().T)
    lam = np.linalg.eigvalsh(M_herm)
    pos = lam[lam > 1.0 + 1e-12]
    if len(pos) == 0:
        return 0.0, n_modes
    S = float(np.sum(pos * np.log(pos) - (pos - 1.0) * np.log(pos - 1.0)))
    return S, n_modes


def check_disjoint_ssa_2d(coords, C, W_SJ, iDelta, cutoffs):
    """
    Three mutually disjoint, strictly spacelike-separated 2D causal sub-diamonds A, B, C
    centered along t=0 (u + v = 1):
      c_x = -0.36, 0.0, +0.36  with lightcone half-width r = 0.11
    Since Δx = 0.36 > 2 * (r * sqrt(2)) = 0.311, the diamonds are strictly disjoint AND spacelike!
    """
    u, v = coords[:, 2], coords[:, 3]
    def make_d(cx, r=0.11):
        cu = 0.5 + cx / math.sqrt(2.0)
        cv = 0.5 - cx / math.sqrt(2.0)
        return np.where((np.abs(u - cu) <= r) & (np.abs(v - cv) <= r))[0]

    A = make_d(-0.36, 0.11)
    B = make_d(0.0, 0.11)
    C_reg = make_d(+0.36, 0.11)
    AB = np.union1d(A, B)
    BC = np.union1d(B, C_reg)
    ABC = np.union1d(AB, C_reg)

    disjoint = (
        len(np.intersect1d(A, B)) == 0
        and len(np.intersect1d(B, C_reg)) == 0
        and len(np.intersect1d(A, C_reg)) == 0
    )
    causal_cross = int(np.sum(C[np.ix_(A, B)]) + np.sum(C[np.ix_(B, A)])
                       + np.sum(C[np.ix_(B, C_reg)]) + np.sum(C[np.ix_(C_reg, B)])
                       + np.sum(C[np.ix_(A, C_reg)]) + np.sum(C[np.ix_(C_reg, A)]))
    results = []
    for lmin in cutoffs:
        sA, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, A, lmin)
        sB, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, B, lmin)
        sC, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, C_reg, lmin)
        sAB, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, AB, lmin)
        sBC, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, BC, lmin)
        sABC, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, ABC, lmin)
        ssa = sAB + sBC - sB - sABC
        sa_ab = sA + sB - sAB
        results.append({
            "lambda_min": lmin,
            "n_A": int(len(A)), "n_B": int(len(B)), "n_C": int(len(C_reg)),
            "disjoint": disjoint, "causal_links_between": causal_cross,
            "S_A": sA, "S_B": sB, "S_C": sC,
            "S_AB": sAB, "S_BC": sBC, "S_ABC": sABC,
            "SSA_margin": ssa, "SSA_pass": bool(ssa >= -1e-9),
            "SA_AB_margin": sa_ab, "SA_pass": bool(sa_ab >= -1e-9),
        })
    return results


def check_disjoint_ssa_4d(coords, C, W_SJ, iDelta, cutoffs):
    """
    Three mutually disjoint, strictly spacelike-separated 4D causal sub-diamonds A, B, C
    along the x-axis at t=0:
      c_x = -0.29, 0.0, +0.29 with radius r = 0.14 (half-height T_A/2 = 0.14).
    Since center separation 0.29 > 2*0.14 = 0.28, all three are strictly disjoint and spacelike!
    """
    t, x, y, z = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
    def make_d(cx, r=0.14):
        rr = np.sqrt((x - cx) ** 2 + y ** 2 + z ** 2)
        return np.where((np.abs(t) + rr) <= r)[0]

    A = make_d(-0.29, 0.14)
    B = make_d(0.0, 0.14)
    C_reg = make_d(+0.29, 0.14)
    AB = np.union1d(A, B)
    BC = np.union1d(B, C_reg)
    ABC = np.union1d(AB, C_reg)

    disjoint = (
        len(np.intersect1d(A, B)) == 0
        and len(np.intersect1d(B, C_reg)) == 0
        and len(np.intersect1d(A, C_reg)) == 0
    )
    causal_cross = int(np.sum(C[np.ix_(A, B)]) + np.sum(C[np.ix_(B, A)])
                       + np.sum(C[np.ix_(B, C_reg)]) + np.sum(C[np.ix_(C_reg, B)])
                       + np.sum(C[np.ix_(A, C_reg)]) + np.sum(C[np.ix_(C_reg, A)]))
    results = []
    for lmin in cutoffs:
        sA, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, A, lmin)
        sB, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, B, lmin)
        sC, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, C_reg, lmin)
        sAB, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, AB, lmin)
        sBC, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, BC, lmin)
        sABC, _ = sj_entropy_abs_cutoff(W_SJ, iDelta, ABC, lmin)
        ssa = sAB + sBC - sB - sABC
        sa_ab = sA + sB - sAB
        results.append({
            "lambda_min": lmin,
            "n_A": int(len(A)), "n_B": int(len(B)), "n_C": int(len(C_reg)),
            "disjoint": disjoint, "causal_links_between": causal_cross,
            "S_A": sA, "S_B": sB, "S_C": sC,
            "S_AB": sAB, "S_BC": sBC, "S_ABC": sABC,
            "SSA_margin": ssa, "SSA_pass": bool(ssa >= -1e-9),
            "SA_AB_margin": sa_ab, "SA_pass": bool(sa_ab >= -1e-9),
        })
    return results


def main():
    out = {}

    # 2D Fixed Absolute Cutoff (N=1200)
    N = 1200
    coords2, C2, rho2 = sprinkle_2d_diamond(N, seed=42, L=1.0)
    L2 = compute_link_matrix(C2)
    W2, iD2, ev2 = build_sj_state(C2, a=0.5, b=0.0)
    l0_2 = rho2 ** (-0.5)
    fracs_2d = [0.16, 0.22, 0.28, 0.34, 0.40, 0.48, 0.56, 0.64, 0.72, 0.80, 0.88, 0.94]
    # Note: eval_max ~ 259 at N=1200; Sorkin-Yazdi cutoff lambda_min ~ O(1) to O(5)
    cutoffs_2d = [1e-10, 0.1, 0.5, 1.0, 2.0, 5.0]
    res2 = {}
    for lmin in cutoffs_2d:
        rows = []
        for f in fracs_2d:
            idx = subdiamond_2d_idx(coords2, f)
            nl = count_boundary_links(L2, idx)
            S_val, nm = sj_entropy_abs_cutoff(W2, iD2, idx, lmin)
            ln_chi = S_val / nl if nl > 0 else 0.0
            rows.append({
                "frac": f,
                "L_A_over_l0": float(f / l0_2),
                "N_A": int(len(idx)),
                "n_modes": nm,
                "N_links": nl,
                "S_SJ": S_val,
                "ln_chi_eff": ln_chi,
            })
        # Fit on pre-Page-turnover regime (f <= 0.72)
        pre = [r for r in rows if r["frac"] <= 0.72]
        fit = fit_models_2d(
            [r["L_A_over_l0"] for r in pre],
            [r["N_A"] for r in pre],
            [r["S_SJ"] for r in pre],
        )
        res2[str(lmin)] = {"rows": rows, "fit_pre_page": fit}
    out["2D_N1200_abs"] = res2
    out["2D_N1200_disjoint_ssa"] = check_disjoint_ssa_2d(coords2, C2, W2, iD2, [1e-10, 0.1, 0.5, 1.0, 2.0])

    # 4D Fixed Absolute Cutoff (N=1200)
    coords4, C4, rho4 = sprinkle_4d_diamond(N, seed=42, T=1.0)
    L4 = compute_link_matrix(C4)
    a4 = math.sqrt(rho4) / (2.0 * math.pi * math.sqrt(6.0))
    W4, iD4, ev4 = build_sj_state(L4, a=a4, b=0.0)
    l0_4 = rho4 ** (-0.25)
    fracs_4d = [0.36, 0.42, 0.48, 0.54, 0.60, 0.66, 0.72, 0.78, 0.84, 0.90, 0.95]
    cutoffs_4d = [1e-10, 0.1, 0.5, 1.0, 3.0, 6.0]
    res4 = {}
    for lmin in cutoffs_4d:
        rows = []
        for f in fracs_4d:
            idx = subdiamond_4d_idx(coords4, f)
            nl = count_boundary_links(L4, idx)
            area_l02 = (math.pi * f * f) / (l0_4 * l0_4)
            S_val, nm = sj_entropy_abs_cutoff(W4, iD4, idx, lmin)
            ln_chi = S_val / nl if nl > 0 else 0.0
            rows.append({
                "frac": f,
                "A_over_l02": float(area_l02),
                "N_A": int(len(idx)),
                "n_modes": nm,
                "N_links": nl,
                "S_SJ": S_val,
                "ln_chi_eff": ln_chi,
            })
        # Fit on pre-Page-turnover regime (f <= 0.78)
        pre = [r for r in rows if r["frac"] <= 0.78]
        fit = fit_models_4d(
            [r["A_over_l02"] for r in pre],
            [r["N_A"] for r in pre],
            [r["S_SJ"] for r in pre],
        )
        res4[str(lmin)] = {"rows": rows, "fit_pre_page": fit}
    out["4D_N1200_abs"] = res4
    out["4D_N1200_disjoint_ssa"] = check_disjoint_ssa_4d(coords4, C4, W4, iD4, [1e-10, 0.1, 0.5, 1.0, 3.0])

    json_path = os.path.join(OUT_DIR, "results_fixed_cutoff.json")
    with open(json_path, "w") as fh:
        json.dump(out, fh, indent=2)

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=140)
    fig.suptitle("Fixed Absolute Sorkin-Yazdi UV Cutoff (N=1200): Page Curve, Scaling & Bond Dimension", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    for lmin in cutoffs_2d:
        rows = res2[str(lmin)]["rows"]
        g = res2[str(lmin)]["fit_pre_page"]["gamma_power_NA"]
        ax.plot([r["frac"] for r in rows], [r["S_SJ"] for r in rows], "o-", label=f"λ_min={lmin} (γ={g:.2f})")
    ax.set_xlabel("Sub-diamond size fraction f = L_A / L")
    ax.set_ylabel("S_SJ(A)")
    ax.set_title("2D Diamond (N=1200): S_SJ(A) & Page Turnover")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for lmin in cutoffs_4d:
        rows = res4[str(lmin)]["rows"]
        g = res4[str(lmin)]["fit_pre_page"]["gamma_power_NA"]
        ax.plot([r["A_over_l02"] for r in rows], [r["S_SJ"] for r in rows], "s-", label=f"λ_min={lmin} (γ={g:.2f})")
    ax.set_xlabel("Boundary Area A / l₀²")
    ax.set_ylabel("S_SJ(A)")
    ax.set_title("4D Diamond (N=1200): S_SJ(A) vs Boundary Area")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for lmin in [1e-10, 0.5, 1.0, 2.0]:
        rows = [r for r in res2[str(lmin)]["rows"] if r["frac"] <= 0.72]
        ax.plot([r["frac"] for r in rows], [r["ln_chi_eff"] for r in rows], "o-", label=f"2D λ_min={lmin}")
    ax.set_xlabel("Sub-diamond size fraction f")
    ax.set_ylabel("ln(χ_eff) = S_SJ(A) / N_links(∂A)")
    ax.set_title("2D Emergent Bond Dimension ln(χ_eff) (pre-Page)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for lmin in [1e-10, 0.5, 1.0, 3.0]:
        rows = [r for r in res4[str(lmin)]["rows"] if r["frac"] <= 0.78]
        ax.plot([r["A_over_l02"] for r in rows], [r["ln_chi_eff"] for r in rows], "s-", label=f"4D λ_min={lmin}")
    ax.set_xlabel("Boundary Area A / l₀²")
    ax.set_ylabel("ln(χ_eff) = S_SJ(A) / N_links(∂A)")
    ax.set_title("4D Emergent Bond Dimension ln(χ_eff) (pre-Page)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(OUT_DIR, "sj_fixed_cutoff_area_law.png"))
    plt.close(fig)
    print("Done! Saved results_fixed_cutoff.json and sj_fixed_cutoff_area_law.png")


if __name__ == "__main__":
    main()
