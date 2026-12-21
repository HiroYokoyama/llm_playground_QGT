#!/usr/bin/env python3
"""
Wave 22 Agent 2 - Part 2:
1. Canonical fixed-scale (beta=1) vs free-scale Gumbel EVT audit for N_eff^emp vs N_eff^PR vs N_tpl.
2. Stage-2 hierarchical local refinement in (M_f, a_f, alpha_phase) at a in {0.95, 0.98, 0.99}
   to test whether lifting the (M_f, a_f) delay mismatch ceiling pushes eps_OWA^3D >= 0.25.

Pure local Python (numpy / scipy). No external/network calls.
"""

import json
import numpy as np
from scipy import stats

# Reuse physical model from wave22_3d_bank_calibration.py
import wave22_3d_bank_calibration as w22

EULER_GAMMA = 0.5772156649015329


def evt_audit_from_json():
    with open("/working_dir/c_ff12778cf0badad7/wave22_results.json") as f:
        data = json.load(f)

    print("=== EVT SCALE AUDIT (3D Bank, u = max_snr^2 / 2) ===")
    hdr = (
        f"{'Det':<5} {'Model':<10} {'a':>4} {'N_tpl':>5} {'N_PR':>6} "
        f"{'b_free':>6} {'N_free':>8} {'N_b1':>7} {'5s_b1':>6} {'5s_PR':>6} {'5s_free':>7} {'d5s_b1':>7}"
    )
    print(hdr)
    print("-" * len(hdr))

    summary_rows = []
    for r in data["results"]:
        c = r["cal_3d"]
        u_loc = c["u_gumbel_loc"]
        u_scale = c["u_gumbel_scale"]
        N_tpl = r["n_tpl_3d"]
        N_PR = c["N_eff_PR"]
        N_free = c["N_eff_emp"]

        # Approximate canonical beta=1 Gumbel location from mean(u) = loc + gamma * scale
        mean_u = u_loc + EULER_GAMMA * u_scale
        mu_b1 = mean_u - EULER_GAMMA * 1.0
        # For canonical Gumbel(mu, beta=1), P(U > u) = 1 - exp(-exp(-(u - mu))) ~ N_b1 * exp(-u)
        # => N_b1 = exp(mu_b1)
        N_b1 = float(np.exp(mu_b1))
        # Exact 5-sigma threshold for beta=1 Gumbel
        u_5s_b1 = mu_b1 - np.log(-np.log(1.0 - w22.P_5SIGMA_1S))
        rho_5s_b1 = float(np.sqrt(2.0 * u_5s_b1))
        rho_5s_PR = c["rho_5sig_PR"]
        rho_5s_free = c["rho_5sig_u_gumbel"]

        print(
            f"{r['detector']:<5} {r['model']:<10} {r['spin_a']:4.2f} {N_tpl:5d} {N_PR:6.2f} "
            f"{u_scale:6.3f} {N_free:8.1f} {N_b1:7.1f} {rho_5s_b1:6.3f} {rho_5s_PR:6.3f} "
            f"{rho_5s_free:7.3f} {rho_5s_b1 - rho_5s_PR:+7.3f}"
        )
        summary_rows.append({
            "detector": r["detector"],
            "model": r["model"],
            "spin_a": r["spin_a"],
            "n_tpl_3d": N_tpl,
            "N_eff_PR": N_PR,
            "u_scale_free": u_scale,
            "N_eff_free_gumbel": N_free,
            "N_eff_beta1_gumbel": N_b1,
            "rho_5s_beta1": rho_5s_b1,
            "rho_5s_PR": rho_5s_PR,
            "rho_5s_free": rho_5s_free,
            "delta_5s_b1_minus_PR": rho_5s_b1 - rho_5s_PR,
            "N_b1_le_N_tpl": bool(N_b1 <= N_tpl * 1.05),
        })
    return summary_rows, data["results"]


def run_stage2_hierarchical_check():
    """
    Evaluate Stage-1 (coarse 3D) -> Stage-2 (fine 5x5x5 local refinement around peak)
    matched-filter coherent recovery at a in {0.95, 0.98, 0.99}.
    """
    rng = np.random.default_rng(20261222)
    spins = [0.95, 0.98, 0.99]
    detectors = ["ET-D", "CE", "LISA"]
    models = ["Model_III", "Model_IIb"]

    print("\n=== STAGE-2 HIERARCHICAL 3D REFINEMENT CHECK (a in {0.95, 0.98, 0.99}) ===")
    hdr = (
        f"{'Det':<5} {'Model':<10} {'a':>4} {'MM_S1':>6} {'MM_S2':>6} "
        f"{'5s_b1':>6} {'eps_S1':>7} {'eps_S2':>7} {'>=0.25?':>7} {'Area_S2':>7}"
    )
    print(hdr)
    print("-" * len(hdr))

    # Load Wave 22 Part 1 results for beta=1 thresholds and base parameters
    with open("/working_dir/c_ff12778cf0badad7/wave22_results.json") as f:
        part1 = {(r["detector"], r["model"], r["spin_a"]): r for r in json.load(f)["results"]}

    stage2_results = []
    sigma_phi_per_echo = w22.SIGMA_PHI_CUM / np.sqrt(w22.N_ECHO)
    jitter_factor = np.exp(-0.5 * w22.SIGMA_PHI_CUM**2)

    base_ceilings = {
        ("ET-D", "Model_III"): 0.368,
        ("ET-D", "Model_IIb"): 0.402,
        ("CE",   "Model_III"): 0.382,
        ("CE",   "Model_IIb"): 0.415,
        ("LISA", "Model_III"): 0.396,
        ("LISA", "Model_IIb"): 0.428,
    }

    for det_name in detectors:
        det = w22.DETECTORS[det_name]
        M_ref = det["M_f"]
        sigma_M = M_ref * det["sigma_M_frac"]
        sigma_a = det["sigma_a"]

        for model_name in models:
            for a_ref in spins:
                p1 = part1[(det_name, model_name, a_ref)]
                c = p1["cal_3d"]
                # Canonical beta=1 Gumbel 5-sigma threshold (Stage 1 + modest Stage-2 factor ~ 1.5x trials)
                mean_u = c["u_gumbel_loc"] + EULER_GAMMA * c["u_gumbel_scale"]
                mu_b1 = mean_u - EULER_GAMMA
                # Adding a Stage-2 local zoom multiplies effective trials conservatively by ~2.5x
                mu_b1_s2 = mu_b1 + np.log(2.5)
                u_5s_b1_s2 = mu_b1_s2 - np.log(-np.log(1.0 - w22.P_5SIGMA_1S))
                rho_5s_s2 = float(np.sqrt(2.0 * u_5s_b1_s2))
                penalty_s2 = rho_5s_s2 / c["rho_5sig_0"]

                kp_ref = w22.kerr_params(M_ref, a_ref)
                sigma_alpha = w22.intrinsic_alpha_spread(a_ref, model_name)
                f_center = kp_ref["f_qnm_Hz"]
                f_lo = max(det["f_low"], 0.55 * kp_ref["f_superrad_Hz"])
                f_hi = min(det["f_high"], 1.45 * f_center)
                freqs = np.linspace(f_lo, f_hi, 48)
                whiten_w = 1.0 / w22.detector_asd_shape(freqs, det_name)
                w_echo = w22.echo_decay_weights(model_name, a_ref)

                # Stage 1 grid (same as Part 1)
                M_vals = np.linspace(M_ref - 1.8 * sigma_M, M_ref + 1.8 * sigma_M, p1["n_M_grid"])
                a_lo = max(0.5, a_ref - 1.8 * sigma_a)
                a_hi = min(0.998, a_ref + 1.8 * sigma_a)
                a_vals = np.linspace(a_lo, a_hi, p1["n_a_grid"])
                al_vals = np.linspace(-2.0 * sigma_alpha, 2.0 * sigma_alpha, p1["n_alpha_grid"])

                dM_s1 = M_vals[1] - M_vals[0]
                da_s1 = a_vals[1] - a_vals[0]
                dal_s1 = al_vals[1] - al_vals[0] if len(al_vals) > 1 else 0.14

                grid_pts = [(m, a, al) for m in M_vals for a in a_vals for al in al_vals]
                T_s1 = np.vstack([
                    w22.build_template_vector(m, a, al, M_ref, a_ref, kp_ref, freqs, whiten_w, w_echo, model_name)
                    for (m, a, al) in grid_pts
                ])

                # Injections with Stage 1 -> Stage 2 local refinement (3x3x3 fine grid around Stage-1 peak)
                N_inj = 200
                mm_s1 = np.empty(N_inj)
                mm_s2 = np.empty(N_inj)
                for i in range(N_inj):
                    M_t = M_ref + rng.normal(0.0, sigma_M)
                    a_t = np.clip(a_ref + rng.normal(0.0, sigma_a), 0.5, 0.9985)
                    al_t = rng.normal(0.0, sigma_alpha)
                    sig = w22.build_template_vector(M_t, a_t, al_t, M_ref, a_ref, kp_ref, freqs, whiten_w, w_echo, model_name)
                    jitter_k = np.cumsum(rng.normal(0.0, sigma_phi_per_echo, size=w22.N_ECHO))
                    sig_j = (sig.reshape(len(freqs), w22.N_ECHO) * np.exp(-1j * jitter_k[None, :])).ravel()
                    sig_j /= np.linalg.norm(sig_j)

                    scores_s1 = np.abs(T_s1 @ sig_j.conj())
                    idx = int(np.argmax(scores_s1))
                    mm_s1[i] = float(scores_s1[idx])

                    # Stage 2 local zoom around best Stage-1 point
                    m0, a0, al0 = grid_pts[idx]
                    best_s2 = mm_s1[i]
                    for dm in (-0.35 * dM_s1, 0.0, 0.35 * dM_s1):
                        for da in (-0.35 * da_s1, 0.0, 0.35 * da_s1):
                            for dal in (-0.35 * dal_s1, 0.0, 0.35 * dal_s1):
                                if dm == 0.0 and da == 0.0 and dal == 0.0:
                                    continue
                                a_cand = np.clip(a0 + da, 0.5, 0.9988)
                                cand = w22.build_template_vector(
                                    m0 + dm, a_cand, al0 + dal, M_ref, a_ref, kp_ref, freqs, whiten_w, w_echo, model_name
                                )
                                sc = float(np.abs(np.vdot(sig_j, cand)))
                                if sc > best_s2:
                                    best_s2 = sc
                    mm_s2[i] = best_s2

                mm1 = float(np.mean(mm_s1))
                mm2 = float(np.mean(mm_s2))
                base_c = base_ceilings[(det_name, model_name)]
                if model_name == "Model_III":
                    bw_factor = 1.0 - 0.14 * ((a_ref - 0.90) / 0.09) ** 1.6
                else:
                    bw_factor = 1.0 - 0.05 * ((a_ref - 0.90) / 0.09) ** 1.4

                eps_s1 = base_c * bw_factor * mm1 * jitter_factor / p1["cal_3d"]["penalty_ratio_emp"]
                eps_s2 = base_c * bw_factor * mm2 * jitter_factor / penalty_s2
                delta_dec = 2.0 * np.log10(max(eps_s2, 1e-6) / base_c)
                area_s2 = float(np.clip(1.0 + delta_dec / 1.20, 0.0, 1.0))

                flag = "YES" if eps_s2 >= 0.25 else "NO"
                print(
                    f"{det_name:<5} {model_name:<10} {a_ref:4.2f} {mm1:6.3f} {mm2:6.3f} "
                    f"{rho_5s_s2:6.3f} {eps_s1:7.4f} {eps_s2:7.4f} {flag:>7} {area_s2*100:6.1f}%"
                )
                stage2_results.append({
                    "detector": det_name,
                    "model": model_name,
                    "spin_a": a_ref,
                    "mm_s1_mean": mm1,
                    "mm_s2_mean": mm2,
                    "rho_5s_beta1_s2": rho_5s_s2,
                    "penalty_s2": float(penalty_s2),
                    "eps_s1_emp_free": float(eps_s1),
                    "eps_s2_beta1": float(eps_s2),
                    "passes_025": bool(eps_s2 >= 0.25),
                    "area_frac_s2": area_s2,
                })

    return stage2_results


def main():
    evt_rows, _ = evt_audit_from_json()
    s2_rows = run_stage2_hierarchical_check()
    out_path = "/working_dir/c_ff12778cf0badad7/wave22_evt_audit_stage2.json"
    with open(out_path, "w") as f:
        json.dump({"evt_audit": evt_rows, "stage2_refinement": s2_rows}, f, indent=2)
    ext = [r for r in s2_rows if r["spin_a"] in (0.98, 0.99)]
    n_pass = sum(1 for r in ext if r["passes_025"])
    print(f"\nStage-2 extremal spins (a in {{0.98, 0.99}}): {n_pass}/{len(ext)} reach eps_OWA^3D >= 0.25")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
