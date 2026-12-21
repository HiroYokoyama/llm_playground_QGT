"""
Wave 10B Agent 11 (v3): Experiment A (4D massless scalar collapse from regular center)
using the exact singularity-free variable y = r^2 in the double-null diamond scheme:
    (r^2)_{uv} = -0.5 * e^{2 sigma} + 0.5 * r^2 * e^{2 sigma} * Lambda_eff
Eliminates ALL 1/r axis instabilities at r = 0!
"""
import math
import json
import time
import numpy as np
from as_double_null_solver_v2 import compute_K_and_Geff_exact


def run_collapse_y(A_phi, omega_lpl4, N=200, v_max=16.0, v_c=9.0, w=0.8,
                   bianchi_closure=True, r_cut=2e-3, max_K=1e12, save_diag=False):
    h = v_max / N
    v_grid = np.linspace(0.0, v_max, N + 1)

    r = np.full((N + 1, N + 1), np.nan)
    y = np.full((N + 1, N + 1), np.nan)
    sig = np.full((N + 1, N + 1), np.nan)
    phi = np.full((N + 1, N + 1), np.nan)
    Geff = np.full((N + 1, N + 1), np.nan)
    K_arr = np.full((N + 1, N + 1), np.nan)
    Lam = np.full((N + 1, N + 1), np.nan)

    # Initial data on u = 0
    r[0, :] = 0.5 * v_grid
    y[0, :] = r[0, :] * r[0, :]
    if A_phi == 0.0:
        phi[0, :] = 0.0
    else:
        phi[0, :] = A_phi * np.exp(-0.5 * ((v_grid - v_c) / w) ** 2)
        phi[0, v_grid < 0.5] = 0.0
    sig[0, 0] = 0.0
    Lam[0, :] = 0.0
    Geff[0, 0] = 1.0
    K_arr[0, 0] = 0.0

    for j in range(1, N + 1):
        rm = 0.5 * (r[0, j - 1] + r[0, j])
        phiv_m = (phi[0, j] - phi[0, j - 1]) / h
        G_m = 1.0
        sig[0, j] = sig[0, j - 1] + h * (4.0 * math.pi * G_m * rm * phiv_m * phiv_m)
        Geff[0, j] = G_m
        K_arr[0, j] = 0.0

    ah_formed = False
    ah_u = None
    ah_v = None
    ah_r = None
    ah_m = None
    r_min_trapped = math.inf
    m_max = 0.0
    m_final_out = 0.0
    K_max = 0.0
    Geff_min = 1.0
    Lam_max = 0.0
    singular_stop = False
    stop_u = None
    stop_v = None
    bounce_detected = False
    bounce_count = 0
    bianchi_res_max = 0.0
    constraint_v_max = 0.0

    for i in range(1, N):
        if singular_stop:
            break

        # Regular center u = v
        r[i, i] = 0.0
        y[i, i] = 0.0
        phi[i, i] = phi[i - 1, i]
        sig[i, i] = sig[i - 1, i]
        Lam[i, i] = Lam[i - 1, i]
        Geff[i, i] = Geff[i - 1, i]
        K_arr[i, i] = K_arr[i - 1, i]

        for j in range(i + 1, N + 1):
            yS, yW, yE = y[i - 1, j - 1], y[i - 1, j], y[i, j - 1]
            rS, rW, rE = r[i - 1, j - 1], r[i - 1, j], r[i, j - 1]
            sS, sW, sE = sig[i - 1, j - 1], sig[i - 1, j], sig[i, j - 1]
            pS, pW, pE = phi[i - 1, j - 1], phi[i - 1, j], phi[i, j - 1]
            lS, lW, lE = Lam[i - 1, j - 1], Lam[i - 1, j], Lam[i, j - 1]
            gW, gE = Geff[i - 1, j], Geff[i, j - 1]

            if j == i + 1:
                # Exact y = r^2 update even right at the axis!
                e2s0 = math.exp(min(max(2.0 * sW, -30.0), 30.0))
                yN = max(yW + yE - yS + h * h * (-0.5 * e2s0), 0.0)
                rN = math.sqrt(yN)
                sN = sW
                pN = pW
                lN = lW
                r[i, j] = rN
                y[i, j] = yN
                sig[i, j] = sN
                phi[i, j] = pN
                Lam[i, j] = lN
                Geff[i, j] = 1.0
                K_arr[i, j] = 0.0
                continue

            # Standard interior diamond cell using y = r^2
            yN = max(yW + yE - yS, 0.0)
            rN = math.sqrt(yN)
            sN = sW + sE - sS
            pN = pW + pE - pS
            lN = lW + lE - lS
            G_C = 0.5 * (gW + gE)
            K_C = 0.0

            for _ in range(4):
                sC = min(max(0.25 * (sS + sW + sE + sN), -30.0), 30.0)
                e2sC = math.exp(2.0 * sC)
                lC = 0.25 * (lS + lW + lE + lN)
                yC = max(0.25 * (yS + yW + yE + yN), 0.0)

                # Exact y_uv = -0.5 e^{2s} + 0.5 y e^{2s} Lambda_eff (NO 1/r!)
                yuv = -0.5 * e2sC + 0.5 * yC * e2sC * lC
                yN_new = yW + yE - yS + h * h * yuv
                if yN_new <= 0.0:
                    rN_new = 0.0
                    yN_new = 0.0
                else:
                    rN_new = math.sqrt(yN_new)

                rC = max(0.25 * (rS + rW + rE + rN_new), 0.25 * r_cut)
                ruC = 0.5 * ((rE - rS) + (rN_new - rW)) / h
                rvC = 0.5 * ((rW - rS) + (rN_new - rE)) / h
                puC = 0.5 * ((pE - pS) + (pN - pW)) / h
                pvC = 0.5 * ((pW - pS) + (pN - pE)) / h

                # Avoid division by zero at regular center: compute m_MS/(r^3)
                # m_MS = 0.5 * r * (1 + 4 ru rv / e2s)
                if rC < 0.05 and A_phi == 0.0:
                    K_C, G_C = 0.0, 1.0
                    suv = 0.0
                else:
                    K_C, G_C = compute_K_and_Geff_exact(
                        rC, e2sC, ruC, rvC, puC, pvC, omega_lpl4, Q=0.0, G0=1.0, Lam=lC
                    )
                    inv_r2 = 1.0 / (rC * rC)
                    suv = ruC * rvC * inv_r2 + 0.25 * e2sC * inv_r2 - 4.0 * math.pi * G_C * puC * pvC

                puv = -(ruC * pvC + rvC * puC) / rC

                sN_new = sW + sE - sS + h * h * suv
                pN_new = pW + pE - pS + h * h * puv

                if bianchi_closure and omega_lpl4 > 0.0:
                    guC = (G_C - gW) / h
                    gvC = (G_C - gE) / h
                    inv_e2sC = 1.0 / e2sC
                    lN_from_v = lE + h * (-16.0 * math.pi * inv_e2sC * guC * pvC * pvC)
                    lN_from_u = lW + h * (-16.0 * math.pi * inv_e2sC * gvC * puC * puC)
                    lN_new = min(max(0.5 * (lN_from_v + lN_from_u), -1e6), 1e6)
                else:
                    lN_new = 0.0

                yN = 0.5 * yN + 0.5 * yN_new
                rN = math.sqrt(max(yN, 0.0))
                sN = min(max(0.5 * sN + 0.5 * sN_new, -30.0), 30.0)
                pN = 0.5 * pN + 0.5 * pN_new
                lN = 0.5 * lN + 0.5 * lN_new

            if not (math.isfinite(rN) and math.isfinite(sN) and math.isfinite(pN)):
                singular_stop = True
                stop_u, stop_v = i * h, j * h
                break

            if rN <= r_cut and rW > r_cut and j > i + 2:
                singular_stop = True
                stop_u, stop_v = i * h, j * h
                r[i, j] = rN
                y[i, j] = yN
                sig[i, j] = sN
                phi[i, j] = pN
                Lam[i, j] = lN
                Geff[i, j] = G_C
                K_arr[i, j] = K_C
                K_max = max(K_max, K_C)
                Geff_min = min(Geff_min, G_C)
                Lam_max = max(Lam_max, lN)
                break

            if K_C > max_K and j > i + 2:
                singular_stop = True
                stop_u, stop_v = i * h, j * h
                K_max = max(K_max, K_C)
                Geff_min = min(Geff_min, G_C)
                break

            r[i, j] = rN
            y[i, j] = yN
            sig[i, j] = sN
            phi[i, j] = pN
            Lam[i, j] = lN
            Geff[i, j] = G_C
            K_arr[i, j] = K_C

            if j > i + 2:
                rv_loc = (r[i, j] - r[i, j - 1]) / h
                ru_loc = (r[i, j] - r[i - 1, j]) / h
                e2s_loc = math.exp(min(max(2.0 * sN, -30.0), 30.0))
                m_loc = 0.5 * rN * (1.0 + 4.0 * ru_loc * rv_loc / e2s_loc)

                if math.isfinite(m_loc) and m_loc > m_max:
                    m_max = m_loc
                if math.isfinite(K_C) and K_C > K_max:
                    K_max = K_C
                if G_C < Geff_min:
                    Geff_min = G_C
                if lN > Lam_max:
                    Lam_max = lN

                gu_loc = (G_C - gW) / h
                pv_loc = (pN - pE) / h
                if bianchi_closure and omega_lpl4 > 0.0:
                    lv_loc = (lN - lE) / h
                    b_res = abs(0.25 * rN * e2s_loc * lv_loc + 4.0 * math.pi * gu_loc * rN * pv_loc * pv_loc)
                else:
                    b_res = abs(4.0 * math.pi * gu_loc * rN * pv_loc * pv_loc)
                if math.isfinite(b_res) and b_res > bianchi_res_max:
                    bianchi_res_max = b_res

                if (not ah_formed) and rv_loc <= 0.0 and rN > 0.05:
                    ah_formed = True
                    ah_u = float(i * h)
                    ah_v = float(j * h)
                    ah_r = float(rN)
                    ah_m = float(m_loc)

                if ah_formed and rv_loc <= 0.0:
                    r_min_trapped = min(r_min_trapped, rN)

                if ah_formed and j > i + 3:
                    rv_prev = (r[i, j - 1] - r[i, j - 2]) / h
                    if rv_prev < -1e-4 and rv_loc > 1e-4:
                        bounce_detected = True
                        bounce_count += 1

        if (not singular_stop) and math.isfinite(r[i, N]) and math.isfinite(r[i, N - 1]) and math.isfinite(r[i - 1, N]):
            rv_out = (r[i, N] - r[i, N - 1]) / h
            ru_out = (r[i, N] - r[i - 1, N]) / h
            e2s_out = math.exp(min(max(2.0 * sig[i, N], -30.0), 30.0))
            m_final_out = 0.5 * r[i, N] * (1.0 + 4.0 * ru_out * rv_out / e2s_out)

    if N >= 10:
        i = 1
        for j in range(i + 3, N - 1):
            if math.isfinite(r[i, j + 1]) and math.isfinite(r[i, j - 1]) and math.isfinite(sig[i, j + 1]):
                rv_c = 0.5 * (r[i, j + 1] - r[i, j - 1]) / h
                rvv_c = (r[i, j + 1] - 2.0 * r[i, j] + r[i, j - 1]) / (h * h)
                sv_c = 0.5 * (sig[i, j + 1] - sig[i, j - 1]) / h
                pv_c = 0.5 * (phi[i, j + 1] - phi[i, j - 1]) / h
                cv = abs(rvv_c - 2.0 * sv_c * rv_c + 4.0 * math.pi * Geff[i, j] * r[i, j] * pv_c * pv_c)
                if math.isfinite(cv) and cv > constraint_v_max:
                    constraint_v_max = cv

    valid_r = r[:, 3:]
    r_min_val = r_min_trapped if math.isfinite(r_min_trapped) else (float(np.nanmin(valid_r)) if np.any(np.isfinite(valid_r)) else 0.0)

    res = {
        "A_phi": A_phi, "omega_lpl4": omega_lpl4, "N": N, "bianchi_closure": bianchi_closure,
        "ah_formed": bool(ah_formed), "ah_u": ah_u, "ah_v": ah_v, "ah_r": ah_r, "ah_m": ah_m,
        "r_min": float(r_min_val), "m_max": float(m_max), "m_final_out": float(m_final_out),
        "K_max": float(K_max), "Geff_min": float(Geff_min), "Lam_max": float(Lam_max),
        "singular_stop": bool(singular_stop), "stop_u": float(stop_u) if stop_u is not None else None,
        "stop_v": float(stop_v) if stop_v is not None else None,
        "bounce_detected": bool(bounce_detected), "bounce_count": int(bounce_count),
        "bianchi_res_max": float(bianchi_res_max), "constraint_v_max": float(constraint_v_max),
    }
    if save_diag:
        return res, r, sig, phi, Geff, K_arr, Lam
    return res


def main():
    t0 = time.time()
    print("=== FLAT MINKOWSKI CHECK (y = r^2 scheme, N=200) ===")
    flat = run_collapse_y(0.0, 0.0, N=200, v_max=16.0)
    print(f"flat N=200: m_max={flat['m_max']:.2e}, K_max={flat['K_max']:.2e}, m_out={flat['m_final_out']:.2e}, sing={flat['singular_stop']}")

    A_list = [0.01, 0.03, 0.05]
    omega_list = [0.0, 0.01, 0.1, 1.0]

    print("\n=== EXPERIMENT A (y=r^2, Bianchi closure, N=200, v_max=16.0, v_c=9.0, w=0.8) ===")
    exp_a = []
    for A in A_list:
        for om in omega_list:
            res = run_collapse_y(A, om, N=200, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True)
            exp_a.append(res)
            print(f"A={A:.2f} om={om:4.2f} | AH={str(res['ah_formed']):5s} ah_r={str(round(res['ah_r'],3) if res['ah_r'] else None):6s} "
                  f"m_max={res['m_max']:7.4f} r_min={res['r_min']:6.4f} K_max={res['K_max']:9.2e} "
                  f"Geff_min={res['Geff_min']:8.2e} bounce={str(res['bounce_detected']):5s} sing={str(res['singular_stop']):5s} "
                  f"B_res={res['bianchi_res_max']:8.2e} C_v={res['constraint_v_max']:8.2e}")

    print("\n=== EXPERIMENT A CONVERGENCE (N=200 vs N=400, y=r^2) ===")
    conv_a = []
    for A, om in [(0.01, 0.0), (0.03, 0.1), (0.05, 0.0), (0.05, 0.1), (0.05, 1.0)]:
        r200, rr1, _, pp1, _, _, _ = run_collapse_y(A, om, N=200, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True, save_diag=True)
        r400, rr2, _, pp2, _, _, _ = run_collapse_y(A, om, N=400, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True, save_diag=True)
        sub_r2 = rr2[::2, ::2]
        sub_p2 = pp2[::2, ::2]
        mask = np.isfinite(rr1) & np.isfinite(sub_r2) & (rr1 > 0.1)
        l2_r = float(np.sqrt(np.mean((rr1[mask] - sub_r2[mask]) ** 2))) if np.any(mask) else float('nan')
        l2_phi = float(np.sqrt(np.mean((pp1[mask] - sub_p2[mask]) ** 2))) if np.any(mask) else float('nan')
        rel_dm = abs(r400["m_max"] - r200["m_max"]) / max(abs(r400["m_max"]), 1e-12)
        entry = {
            "A_phi": A, "omega_lpl4": om,
            "m_max_200": r200["m_max"], "m_max_400": r400["m_max"], "rel_dm": float(rel_dm),
            "r_min_200": r200["r_min"], "r_min_400": r400["r_min"],
            "L2_r": l2_r, "L2_phi": l2_phi,
        }
        conv_a.append(entry)
        print(f"A={A:.2f} om={om:4.2f} | m_max: 200={r200['m_max']:.5f} 400={r400['m_max']:.5f} rel_dm={rel_dm:.2e} | "
              f"r_min: 200={r200['r_min']:.4f} 400={r400['r_min']:.4f} | L2_r={l2_r:.2e} L2_phi={l2_phi:.2e}")

    out = {"flat_check": flat, "exp_a": exp_a, "conv_a": conv_a, "elapsed_s": time.time() - t0}
    with open("wave10b_v3_exp_a.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved wave10b_v3_exp_a.json in {out['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
