#!/usr/bin/env python3
"""
Wave 21 Agent 1: Minimal 1-Parameter Deformation Scan of M=6 ASS Case B Weights.

Tests two exact sum-rule-preserving 1-parameter families:
  Family I  (amplitude rescale): b(lambda) = (1 + lambda) * b_B
  Family II (4th-diff null mode): b(mu) = b_B + mu * (40/sqrt(6)) * [1, -4, 6, -4, 1, 0]

Both preserve m_0 = sum b_k = 0, m_1 = sum k*b_k = 0, exact KL sum rule sum R_i = 0,
and UV scaling D(z) ~ 1/(2*sqrt(6)*z^2).

Pure local Python (numpy / scipy / mpmath). Zero network calls.
"""

import json
import numpy as np
import mpmath as mp
from wave21_ass_spin2_audit import ASSPropagator, compute_dispersion_and_eft_hedron

mp.mp.dps = 50


def eval_point(label, param, a_val, b_vec):
    prop = ASSPropagator(label, a_val, b_vec)
    # Use fast lightweight version of metrics + exact fakeon-normalized ratios
    res = compute_dispersion_and_eft_hedron(prop)
    M2_f = res["M2_fakeon"]
    M2_r = res["M2_eff"]
    c2_s = res["c2_s"]
    c3_s = res["c3_s"]
    g2_c = res["g2_cross"]
    g3_c = res["g3_cross"]
    r32_s_fakeon = (c3_s * M2_f / c2_s) if abs(c2_s) > 1e-18 else np.nan
    r32_c_fakeon = (g3_c * M2_f / g2_c) if abs(g2_c) > 1e-18 else np.nan
    r32_s_real = res["r32_s"]
    uv50 = res["uv_ratios"][50.0]

    strict_2pole = (res["n_cplx_pairs"] == 2) and (res["n_ghost_real_poles"] == 0)
    kl_ok = res["kl_sum_abs"] < 1e-10
    c2_ok = c2_s > 0.0
    r32_f_ok = (-1.0 <= r32_s_fakeon <= 2.0) if np.isfinite(r32_s_fakeon) else False
    r32_c_ok = (-1.0 <= r32_c_fakeon <= 2.0) if np.isfinite(r32_c_fakeon) else False
    uv_ok = uv50 < 0.05
    pw_ok = res["pw_unitary_all"]

    return {
        "param": float(param),
        "n_cplx_pairs": res["n_cplx_pairs"],
        "n_ghost_real": res["n_ghost_real_poles"],
        "kl_ok": kl_ok,
        "kl_sum_abs": res["kl_sum_abs"],
        "M2_real": float(M2_r),
        "M2_fakeon": float(M2_f),
        "c2_s": float(c2_s),
        "r32_s_real": float(r32_s_real),
        "r32_s_fakeon": float(r32_s_fakeon),
        "r32_c_fakeon": float(r32_c_fakeon),
        "g2_cross": float(g2_c),
        "g4_cross": float(res["g4_cross"]),
        "hankel_cross": float(res["hankel_cross"]),
        "n_flips": res["n_sign_flips"],
        "uv_ratio_50": float(uv50),
        "pw_max_J0": float(res["pw_max_abs"][0]),
        "pw_ok": pw_ok,
        "joint_pass_fakeon": bool(strict_2pole and kl_ok and c2_ok and r32_f_ok and r32_c_ok and uv_ok),
        "joint_pass_real": bool(strict_2pole and kl_ok and c2_ok and (-1 <= r32_s_real <= 2) and r32_c_ok and uv_ok),
    }


def main():
    a_B = -2 * mp.sqrt(6)
    scale = mp.mpf(40) / mp.sqrt(6)
    b_int_B = [1, -20, 85, -146, 112, -32]
    b_B = [scale * x for x in b_int_B]

    # Verify null-mode vector moments
    db_int = [1, -4, 6, -4, 1, 0]
    for m in range(5):
        mom = sum(db_int[k] * (k + 1) ** m for k in range(6))
        assert mom == 0 if m < 4 else True, f"Moment {m} nonzero!"
    db = [scale * x for x in db_int]

    print("=" * 100)
    print("FAMILY I: b(lambda) = (1 + lambda) * b_B   (preserves m0=m1=0, KL sum rule, UV scaling)")
    print("=" * 100)
    lambdas = [-0.90, -0.75, -0.50, -0.25, 0.00, 0.25, 0.50, 1.00, 1.50, 2.00]
    fam1 = []
    print(f"{'lam':>6} | {'2P':>2} {'G':>1} | {'c2_s':>9} | {'r32_s(r)':>8} {'r32_s(f)':>9} {'r32_c(f)':>9} | {'flips':>5} | {'UV50':>8} | {'max|a0|':>7} | {'PASS(f)':>7}")
    print("-" * 100)
    for lam in lambdas:
        b_vec = [(1 + mp.mpf(str(lam))) * x for x in b_B]
        row = eval_point(f"FamI_lam={lam}", lam, a_B, b_vec)
        fam1.append(row)
        print(
            f"{lam:6.2f} | {row['n_cplx_pairs']:2d} {row['n_ghost_real']:1d} | "
            f"{row['c2_s']:+9.5f} | {row['r32_s_real']:+8.3f} {row['r32_s_fakeon']:+9.3f} {row['r32_c_fakeon']:+9.3f} | "
            f"{row['n_flips']:5d} | {row['uv_ratio_50']:8.5f} | {row['pw_max_J0']:7.3f} | "
            f"{'PASS' if row['joint_pass_fakeon'] else 'FAIL':>7}"
        )

    print("\n" + "=" * 100)
    print("FAMILY II: b(mu) = b_B + mu*(40/sqrt(6))*[1,-4,6,-4,1,0]  (preserves m0=m1=m2=m3=0, KL, UV)")
    print("=" * 100)
    mus = [-2.0, -1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, 2.0, 4.0]
    fam2 = []
    print(f"{'mu':>6} | {'2P':>2} {'G':>1} | {'c2_s':>9} | {'r32_s(r)':>8} {'r32_s(f)':>9} {'r32_c(f)':>9} | {'flips':>5} | {'UV50':>8} | {'max|a0|':>7} | {'PASS(f)':>7}")
    print("-" * 100)
    for mu in mus:
        b_vec = [x + mp.mpf(str(mu)) * dx for x, dx in zip(b_B, db)]
        row = eval_point(f"FamII_mu={mu}", mu, a_B, b_vec)
        fam2.append(row)
        print(
            f"{mu:6.2f} | {row['n_cplx_pairs']:2d} {row['n_ghost_real']:1d} | "
            f"{row['c2_s']:+9.5f} | {row['r32_s_real']:+8.3f} {row['r32_s_fakeon']:+9.3f} {row['r32_c_fakeon']:+9.3f} | "
            f"{row['n_flips']:5d} | {row['uv_ratio_50']:8.5f} | {row['pw_max_J0']:7.3f} | "
            f"{'PASS' if row['joint_pass_fakeon'] else 'FAIL':>7}"
        )

    out_path = "/working_dir/c_7cb614bdfbb006ec/wave21_deformation_results.json"
    with open(out_path, "w") as f:
        json.dump({"family_1": fam1, "family_2": fam2}, f, indent=2)
    print(f"\nSaved deformation scan JSON to {out_path}")


if __name__ == "__main__":
    main()
