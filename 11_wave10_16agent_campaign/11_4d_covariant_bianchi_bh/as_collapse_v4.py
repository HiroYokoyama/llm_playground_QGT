"""
Wave 10B Agent 11 (v4): 4D Covariant Semiclassical Double-Null Collapse Solver
using the manifestly regular Christodoulou / Gundlach (r, m_MS, sigma, phi) formulation:
  r_v = (1 - 2 m_MS/r) * (e^{2 sigma} / (-4 r_u))   [equivalently r_u r_v = -(1/4) e^{2 sigma} (1 - 2 m_MS/r)]
  (r^2)_{uv} = -0.5 e^{2 sigma} + 0.5 r^2 e^{2 sigma} Lambda_eff
  d_v m_MS = -8 pi G_eff r^2 e^{-2 sigma} r_u phi_v^2
  d_u m_MS = -8 pi G_eff r^2 e^{-2 sigma} r_v phi_u^2
  sigma_{uv} = e^{2 sigma} m_MS / (2 r^3) - 4 pi G_eff phi_u phi_v
  phi_{uv} = -(r_u phi_v + r_v phi_u) / r
Eliminates ALL 1/r^2 cancellation at the regular center r = 0!
"""
import math
import json
import time
import numpy as np


def compute_K_and_Geff_ms(r, e2s, m_ms, phiu, phiv, omega_lpl4, G0=1.0, Lam=0.0):
    """Exact 4D spherical Kretschmann scalar K in (r, m_MS, sigma, phi) variables."""
    r_safe = r if r > 1e-6 else 1e-6
    e2s_safe = e2s if e2s > 1e-30 else 1e-30
    inv_r = 1.0 / r_safe
    inv_r2 = inv_r * inv_r
    inv_r3 = inv_r2 * inv_r
    inv_e2s = 1.0 / e2s_safe

    D = 2.0 * m_ms * inv_r3
    # r_uv = m_MS e^{2s}/(2 r^2) + (1/4) r e^{2s} Lambda_eff (since -ru*rv/r - e2s/(4r) = -e2s/(4r)(1 + 4 ru rv/e2s) = -m_MS e2s/(2r^2))
    ruv = -0.5 * m_ms * e2s_safe * inv_r2 + 0.25 * r_safe * e2s_safe * Lam
    K_mix_geom = 64.0 * (ruv * ruv) * inv_e2s * inv_e2s * inv_r2
    K_fixed = 4.0 * D * D + K_mix_geom

    A0 = 2.0 * m_ms * inv_r3
    cA = 16.0 * math.pi * phiu * phiv * inv_e2s
    cPhi = 4.0 * cA * cA

    if omega_lpl4 <= 0.0:
        A = A0 - cA * G0
        return K_fixed + 4.0 * A * A + cPhi * G0 * G0, G0

    if abs(cA) < 1e-18:
        K = K_fixed + 4.0 * A0 * A0
        return K, G0 / (1.0 + omega_lpl4 * K)

    lo = 0.0
    hi = G0 / (1.0 + omega_lpl4 * K_fixed)
    if hi < 1e-30:
        return K_fixed, hi

    G = hi
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        A = A0 - cA * mid
        K_mid = K_fixed + 4.0 * A * A + cPhi * mid * mid
        if mid * (1.0 + omega_lpl4 * K_mid) - G0 > 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-10 * (1.0 + mid):
            G = 0.5 * (lo + hi)
            break
    else:
        G = 0.5 * (lo + hi)
    A = A0 - cA * G
    return K_fixed + 4.0 * A * A + cPhi * G * G, G


def run_collapse_ms(A_phi, omega_lpl4, N=200, v_max=16.0, v_c=9.0, w=0.8,
                    bianchi_closure=True, r_cut=2e-3, max_K=1e12, save_diag=False):
    h = v_max / N
    v_grid = np.linspace(0.0, v_max, N + 1)

    r = np.full((N + 1, N + 1), np.nan)
    y = np.full((N + 1, N + 1), np.nan)
    ms = np.full((N + 1, N + 1), np.nan)
    sig = np.full((N + 1, N + 1), np.nan)
    phi = np.full((N + 1, N + 1), np.nan)
    Geff = np.full((N + 1, N + 1), np.nan)
    K_arr = np.full((N + 1, N + 1), np.nan)
    Lam = np.full((N + 1, N + 1), np.nan)

    # Initial data on u = 0 (exact Minkowski gauge r = v/2)
    r[0, :] = 0.5 * v_grid
    y[0, :] = r[0, :] * r[0, :]
    if A_phi == 0.0:
        phi[0, :] = 0.0
    else:
        phi[0, :] = A_phi * np.exp(-0.5 * ((v_grid - v_c) / w) ** 2)
        phi[0, v_grid < 0.5] = 0.0
    sig[0, 0] = 0.0
    ms[0, 0] = 0.0
    Lam[0, :] = 0.0
    Geff[0, 0] = 1.0
    K_arr[0, 0] = 0.0

    for j in range(1, N + 1):
        rm = 0.5 * (r[0, j - 1] + r[0, j])
        phiv_m = (phi[0, j] - phi[0, j - 1]) / h
        sig[0, j] = sig[0, j - 1] + h * (4.0 * math.pi * rm * phiv_m * phiv_m)
        # m_MS(0, v): d_v m_MS = -8 pi G r^2 e^{-2s} r_u phi_v^2
        # with r_u = -0.5 * e^{2s} * (1 - 2 m/r) / (2 r_v) = -0.5 * e^{2s} * (1 - 2 m/r)
        # => d_v m_MS = 4 pi G r^2 (1 - 2 m/r) phi_v^2
        e2s_m = math.exp(min(max(2.0 * 0.5 * (sig[0, j - 1] + sig[0, j]), -30.0), 30.0))
        m_prev = ms[0, j - 1]
        comp = max(1.0 - 2.0 * m_prev / max(rm, 1e-12), 0.0)
        dm = h * (4.0 * math.pi * rm * rm * comp * phiv_m * phiv_m)
        ms[0, j] = m_prev + dm
        Geff[0, j] = 1.0
        K_arr[0, j] = 12.0 * (2.0 * ms[0, j] / max(rm ** 3, 1e-12)) ** 2 if rm > 0.05 else 0.0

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
        ms[i, i] = 0.0
        phi[i, i] = phi[i - 1, i]
        sig[i, i] = sig[i - 1, i]
        Lam[i, i] = Lam[i - 1, i]
        Geff[i, i] = 1.0
        K_arr[i, i] = 0.0

        for j in range(i + 1, N + 1):
            yS, yW, yE = y[i - 1, j - 1], y[i - 1, j], y[i, j - 1]
            rS, rW, rE = r[i - 1, j - 1], r[i - 1, j], r[i, j - 1]
            mS, mW, mE = ms[i - 1, j - 1], ms[i - 1, j], ms[i, j - 1]
            sS, sW, sE = sig[i - 1, j - 1], sig[i - 1, j], sig[i, j - 1]
            pS, pW, pE = phi[i - 1, j - 1], phi[i - 1, j], phi[i, j - 1]
            lS, lW, lE = Lam[i - 1, j - 1], Lam[i - 1, j], Lam[i, j - 1]
            gW, gE = Geff[i - 1, j], Geff[i, j - 1]

            if j == i + 1:
                e2s0 = math.exp(min(max(2.0 * sW, -30.0), 30.0))
                yN = max(yW + yE - yS + h * h * (-0.5 * e2s0), 0.0)
                rN = math.sqrt(yN)
                r[i, j] = rN
                y[i, j] = yN
                ms[i, j] = 0.0
                sig[i, j] = sW
                phi[i, j] = pW
                Lam[i, j] = lW
                Geff[i, j] = 1.0
                K_arr[i, j] = 0.0
                continue

            # Interior diamond cell
            yN = max(yW + yE - yS, 0.0)
            rN = math.sqrt(yN)
            mN = 0.5 * (mW + mE)
            sN = sW + sE - sS
            pN = pW + pE - pS
            lN = lW + lE - lS
            G_C = 0.5 * (gW + gE)
            K_C = 0.0

            for _ in range(4):
                sC = min(max(0.25 * (sS + sW + sE + sN), -30.0), 30.0)
                e2sC = math.exp(2.0 * sC)
                inv_e2sC = 1.0 / e2sC
                lC = 0.25 * (lS + lW + lE + lN)
                yC = max(0.25 * (yS + yW + yE + yN), 0.0)

                yuv = -0.5 * e2sC + 0.5 * yC * e2sC * lC
                yN_new = yW + yE - yS + h * h * yuv
                rN_new = math.sqrt(max(yN_new, 0.0))

                rC = max(0.25 * (rS + rW + rE + rN_new), 0.25 * r_cut)
                ruC = 0.5 * ((rE - rS) + (rN_new - rW)) / h
                rvC = 0.5 * ((rW - rS) + (rN_new - rE)) / h
                puC = 0.5 * ((pE - pS) + (pN - pW)) / h
                pvC = 0.5 * ((pW - pS) + (pN - pE)) / h
                mC = 0.25 * (mS + mW + mE + mN)

                K_C, G_C = compute_K_and_Geff_ms(
                    rC, e2sC, mC, puC, pvC, omega_lpl4, G0=1.0, Lam=lC
                )

                # Update m_MS symmetrically via exact null mass-aspect equations
                m_from_v = mE + h * (-8.0 * math.pi * G_C * rC * rC * inv_e2sC * ruC * pvC * pvC)
                m_from_u = mW + h * (-8.0 * math.pi * G_C * rC * rC * inv_e2sC * rvC * puC * puC)
                mN_new = 0.5 * (m_from_v + m_from_u)

                # Regular sigma_uv = e^{2s} m_MS / (2 r^3) - 4 pi G_eff phi_u phi_v (zero 1/r^2 cancellation!)
                inv_r3 = 1.0 / (rC * rC * rC)
                suv = 0.5 * e2sC * mC * inv_r3 - 4.0 * math.pi * G_C * puC * pvC
                puv = -(ruC * pvC + rvC * puC) / rC

                sN_new = sW + sE - sS + h * h * suv
                pN_new = pW + pE - pS + h * h * puv

                if bianchi_closure and omega_lpl4 > 0.0:
                    guC = (G_C - gW) / h
                    gvC = (G_C - gE) / h
                    lN_from_v = lE + h * (-16.0 * math.pi * inv_e2sC * guC * pvC * pvC)
                    lN_from_u = lW + h * (-16.0 * math.pi * inv_e2sC * gvC * puC * puC)
                    lN_new = min(max(0.5 * (lN_from_v + lN_from_u), -1e6), 1e6)
                else:
                    lN_new = 0.0

                yN = 0.5 * yN + 0.5 * max(yN_new, 0.0)
                rN = math.sqrt(yN)
                mN = 0.5 * mN + 0.5 * mN_new
                sN = min(max(0.5 * sN + 0.5 * sN_new, -30.0), 30.0)
                pN = 0.5 * pN + 0.5 * pN_new
                lN = 0.5 * lN + 0.5 * lN_new

            if not (math.isfinite(rN) and math.isfinite(sN) and math.isfinite(pN) and math.isfinite(mN)):
                singular_stop = True
                stop_u, stop_v = i * h, j * h
                break

            if rN <= r_cut and rW > r_cut and j > i + 2:
                singular_stop = True
                stop_u, stop_v = i * h, j * h
                r[i, j], y[i, j], ms[i, j], sig[i, j], phi[i, j], Lam[i, j] = rN, yN, mN, sN, pN, lN
                Geff[i, j], K_arr[i, j] = G_C, K_C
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

            r[i, j], y[i, j], ms[i, j], sig[i, j], phi[i, j], Lam[i, j] = rN, yN, mN, sN, pN, lN
            Geff[i, j], K_arr[i, j] = G_C, K_C

            if j > i + 2:
                rv_loc = (r[i, j] - r[i, j - 1]) / h
                ru_loc = (r[i, j] - r[i - 1, j]) / h
                e2s_loc = math.exp(min(max(2.0 * sN, -30.0), 30.0))

                if math.isfinite(mN) and mN > m_max:
                    m_max = mN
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

                # Apparent horizon: 2 m_MS / r >= 1 (equivalently r_v <= 0)
                if (not ah_formed) and (rv_loc <= 0.0 or 2.0 * mN >= rN) and rN > 0.05:
                    ah_formed = True
                    ah_u = float(i * h)
                    ah_v = float(j * h)
                    ah_r = float(rN)
                    ah_m = float(mN)

                if ah_formed and (rv_loc <= 0.0 or 2.0 * mN >= rN):
                    r_min_trapped = min(r_min_trapped, rN)

                if ah_formed and j > i + 3:
                    rv_prev = (r[i, j - 1] - r[i, j - 2]) / h
                    if rv_prev < -1e-4 and rv_loc > 1e-4:
                        bounce_detected = True
                        bounce_count += 1

        if (not singular_stop) and math.isfinite(ms[i, N]):
            m_final_out = ms[i, N]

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
        return res, r, ms, sig, phi, Geff, K_arr, Lam
    return res


def main():
    t0 = time.time()
    print("=== FLAT MINKOWSKI CHECK (r, m_MS, sigma, phi scheme, N=200) ===")
    flat = run_collapse_ms(0.0, 0.0, N=200, v_max=16.0)
    print(f"flat N=200: m_max={flat['m_max']:.2e}, K_max={flat['K_max']:.2e}, m_out={flat['m_final_out']:.2e}, sing={flat['singular_stop']}, AH={flat['ah_formed']}")

    A_list = [0.01, 0.03, 0.05]
    omega_list = [0.0, 0.01, 0.1, 1.0]

    print("\n=== EXPERIMENT A (regular m_MS scheme, Bianchi closure, N=200, v_max=16.0, v_c=9.0, w=0.8) ===")
    exp_a = []
    for A in A_list:
        for om in omega_list:
            res = run_collapse_ms(A, om, N=200, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True)
            exp_a.append(res)
            print(f"A={A:.2f} om={om:4.2f} | AH={str(res['ah_formed']):5s} ah_r={str(round(res['ah_r'],3) if res['ah_r'] else None):6s} "
                  f"m_max={res['m_max']:7.4f} m_out={res['m_final_out']:7.4f} r_min={res['r_min']:6.4f} "
                  f"K_max={res['K_max']:9.2e} Geff_min={res['Geff_min']:8.2e} "
                  f"bounce={str(res['bounce_detected']):5s} sing={str(res['singular_stop']):5s} "
                  f"B_res={res['bianchi_res_max']:8.2e} C_v={res['constraint_v_max']:8.2e}")

    print("\n=== EXPERIMENT A CONVERGENCE (N=200 vs N=400, regular m_MS scheme) ===")
    conv_a = []
    for A, om in [(0.01, 0.0), (0.03, 0.1), (0.05, 0.0), (0.05, 0.1), (0.05, 1.0)]:
        r200, rr1, mm1, _, pp1, _, _, _ = run_collapse_ms(A, om, N=200, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True, save_diag=True)
        r400, rr2, mm2, _, pp2, _, _, _ = run_collapse_ms(A, om, N=400, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True, save_diag=True)
        sub_r2 = rr2[::2, ::2]
        sub_m2 = mm2[::2, ::2]
        sub_p2 = pp2[::2, ::2]
        mask = np.isfinite(rr1) & np.isfinite(sub_r2) & (rr1 > 0.1)
        l2_r = float(np.sqrt(np.mean((rr1[mask] - sub_r2[mask]) ** 2))) if np.any(mask) else float('nan')
        l2_m = float(np.sqrt(np.mean((mm1[mask] - sub_m2[mask]) ** 2))) if np.any(mask) else float('nan')
        l2_phi = float(np.sqrt(np.mean((pp1[mask] - sub_p2[mask]) ** 2))) if np.any(mask) else float('nan')
        rel_dm = abs(r400["m_max"] - r200["m_max"]) / max(abs(r400["m_max"]), 1e-12)
        entry = {
            "A_phi": A, "omega_lpl4": om,
            "m_max_200": r200["m_max"], "m_max_400": r400["m_max"], "rel_dm": float(rel_dm),
            "r_min_200": r200["r_min"], "r_min_400": r400["r_min"],
            "L2_r": l2_r, "L2_m": l2_m, "L2_phi": l2_phi,
        }
        conv_a.append(entry)
        print(f"A={A:.2f} om={om:4.2f} | m_max: 200={r200['m_max']:.5f} 400={r400['m_max']:.5f} rel_dm={rel_dm:.2e} | "
              f"L2_r={l2_r:.2e} L2_m={l2_m:.2e} L2_phi={l2_phi:.2e}")

    out = {"flat_check": flat, "exp_a": exp_a, "conv_a": conv_a, "elapsed_s": time.time() - t0}
    with open("wave10b_v4_exp_a.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved wave10b_v4_exp_a.json in {out['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
