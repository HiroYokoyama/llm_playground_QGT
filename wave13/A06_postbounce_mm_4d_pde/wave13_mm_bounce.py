#!/usr/bin/env python3
"""
Wave 13 Agent 6: Post-Bounce Continuation of 4D Markov-Mukhanov Double-Null Collapse PDE.

Upgraded solver with:
  - Standard affine initial data gauge sigma(0, v) = 0, solving r_vv = -r * phi_v^2
  - Vectorized/fast implicit predictor-corrector diamond integrator with adaptive
    sub-stepping on stiff post-bounce cells
  - Controlled Kreiss-Oliger 4th-order high-frequency filtering along v (and optional u)
  - Full diagnostics: r_min, K_max, m_MS_max, trapped/bounce/anti-trapped region counts,
    normalized and raw Raychaudhuri/Bianchi residuals, bounce-to-expansion timescale tau_bounce
"""

import numpy as np
import time
import json


def switching_closure(K, K_crit=10.0, beta_LC=2.0, switch_type="rational", power=1.0, Lambda_max=None):
    """Return (G_eff, Lambda_eff) for Markov-Mukhanov limiting-curvature Model B."""
    if Lambda_max is None:
        # For de Sitter: K_dS = (8/3) Lambda^2.
        # Scale with beta_LC so beta_LC=2.0 gives a strong repulsive bounce at K ~ K_crit.
        Lambda_max = beta_LC * np.sqrt(max(K_crit, 1e-12) * 3.0 / 8.0)

    x = np.maximum(np.nan_to_num(K, nan=0.0, posinf=1e30, neginf=0.0), 0.0) / max(K_crit, 1e-15)
    x = np.minimum(x, 1e20)
    if switch_type == "rational":
        if power == 1.0:
            s = x / (1.0 + x)
        else:
            log_x = np.log(np.maximum(x, 1e-300))
            p_log_x = np.clip(power * log_x, -50.0, 50.0)
            s = np.where(x <= 0.0, 0.0, 1.0 / (1.0 + np.exp(-p_log_x)))
    elif switch_type == "tanh":
        xp = np.power(np.minimum(x, 1e6), power)
        s = np.tanh(xp)
    elif switch_type == "algebraic_smooth":
        # C^inf smooth x^2 / (1 + x^2)
        x2 = np.minimum(x, 1e10) ** 2
        s = x2 / (1.0 + x2)
    else:
        raise ValueError(f"Unknown switch_type: {switch_type}")

    G_eff = np.clip(1.0 - s, 0.0, 1.0)
    Lambda_eff = Lambda_max * s
    return G_eff, Lambda_eff


def solve_double_null_mm(
    N_u=150,
    N_v=200,
    u_max=20.0,
    v_max=28.0,
    r0=10.0,
    amp=0.18,
    v_c=5.0,
    w=1.5,
    K_crit=10.0,
    beta_LC=2.0,
    Lambda_max=None,
    switch_type="rational",
    power=1.0,
    max_iter=10,
    tol=1e-9,
    ko_eps=0.04,
    substeps=4,
    r_floor=1e-4,
    sigma_clip=20.0,
    return_fields=False,
):
    t0 = time.time()
    du = u_max / (N_u - 1)
    dv = v_max / (N_v - 1)

    u_arr = np.linspace(0.0, u_max, N_u)
    v_arr = np.linspace(0.0, v_max, N_v)

    r = np.full((N_u, N_v), np.nan)
    sig = np.full((N_u, N_v), np.nan)
    phi = np.full((N_u, N_v), np.nan)
    m_grid = np.full((N_u, N_v), np.nan)
    K_grid = np.full((N_u, N_v), np.nan)

    # Initial data on u = 0 in affine gauge sigma(0, v) = 0
    sig[0, :] = 0.0
    phi[0, :] = amp * np.exp(-((v_arr - v_c) / w) ** 2)
    phv0 = phi[0, :] * (-2.0 * (v_arr - v_c) / (w * w))

    # Solve r_vv = -r * phi_v^2 with r(0,0) = r0, r_v(0,0) = 0.5 using RK4
    r[0, 0] = r0
    rv_cur = 0.5
    for j in range(1, N_v):
        v_prev = v_arr[j - 1]
        v_mid = v_prev + 0.5 * dv
        v_next = v_arr[j]
        def f_rv(vv, rr):
            ph = amp * np.exp(-((vv - v_c) / w) ** 2)
            pv = ph * (-2.0 * (vv - v_c) / (w * w))
            return -rr * (pv * pv)
        r_prev = r[0, j - 1]
        k1r, k1v = rv_cur, f_rv(v_prev, r_prev)
        k2r, k2v = rv_cur + 0.5 * dv * k1v, f_rv(v_mid, r_prev + 0.5 * dv * k1r)
        k3r, k3v = rv_cur + 0.5 * dv * k2v, f_rv(v_mid, r_prev + 0.5 * dv * k2r)
        k4r, k4v = rv_cur + dv * k3v, f_rv(v_next, r_prev + dv * k3r)
        r[0, j] = r_prev + (dv / 6.0) * (k1r + 2 * k2r + 2 * k3r + k4r)
        rv_cur = rv_cur + (dv / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        if r[0, j] < r_floor:
            r[0, j:] = np.nan
            break

    # Compute initial Bondi/Misner-Sharp mass M_0 along u=0 using ru(0,0)=-0.5
    ru0 = np.full(N_v, np.nan)
    ru0[0] = -0.5
    M_0 = 0.0
    for j in range(1, N_v):
        if np.isnan(r[0, j]):
            break
        r_m = 0.5 * (r[0, j - 1] + r[0, j])
        rv_m = (r[0, j] - r[0, j - 1]) / dv
        ru_prev = ru0[j - 1]
        # r_uv = -(r_u r_v)/r - 1/(4r)
        ru0[j] = (ru_prev - 0.5 * dv * (ru_prev * rv_m / r_m + 1.0 / (2.0 * r_m))) / (
            1.0 + 0.5 * dv * rv_m / r_m
        )
        m_loc = 0.5 * r[0, j] * (1.0 + 4.0 * ru0[j] * rv_m)
        if m_loc > M_0:
            M_0 = float(m_loc)

    # Initial data on v = 0 (ahead of pulse: flat space)
    r[:, 0] = r0 - 0.5 * u_arr
    r[r[:, 0] < r_floor, 0] = np.nan
    sig[:, 0] = 0.0
    phi[:, 0] = 0.0

    def rhs_cell(rc, sc, ruc, rvc, phuc, phvc):
        rc_safe = max(rc, r_floor)
        om2 = np.exp(np.clip(2.0 * sc, -2.0 * sigma_clip, 2.0 * sigma_clip))
        m_loc = 0.5 * rc_safe * (1.0 + 4.0 * ruc * rvc / om2)
        K_loc = 48.0 * (m_loc * m_loc) / (rc_safe ** 6)
        Ge, Le = switching_closure(
            K_loc, K_crit=K_crit, beta_LC=beta_LC,
            switch_type=switch_type, power=power, Lambda_max=Lambda_max
        )
        r_uv = -(ruc * rvc) / rc_safe - om2 / (4.0 * rc_safe) + 0.25 * om2 * rc_safe * Le
        s_uv = (ruc * rvc) / (rc_safe * rc_safe) + om2 / (4.0 * rc_safe * rc_safe) - Ge * phuc * phvc
        p_uv = -(ruc * phvc + rvc * phuc) / rc_safe
        return r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le

    def diamond_step(r00, r10, r01, s00, s10, s01, p00, p10, p01, du_s, dv_s):
        r11 = r10 + r01 - r00
        s11 = s10 + s01 - s00
        p11 = p10 + p01 - p00
        if r11 < r_floor:
            return None
        area = du_s * dv_s
        converged = False
        for it in range(max_iter):
            r_avg = max(0.25 * (r00 + r10 + r01 + r11), r_floor)
            s_avg = 0.25 * (s00 + s10 + s01 + s11)
            ru_avg = 0.5 * ((r10 - r00) + (r11 - r01)) / du_s
            rv_avg = 0.5 * ((r01 - r00) + (r11 - r10)) / dv_s
            pu_avg = 0.5 * ((p10 - p00) + (p11 - p01)) / du_s
            pv_avg = 0.5 * ((p01 - p00) + (p11 - p10)) / dv_s

            r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le = rhs_cell(
                r_avg, s_avg, ru_avg, rv_avg, pu_avg, pv_avg
            )
            r11_new = r10 + r01 - r00 + area * r_uv
            s11_new = s10 + s01 - s00 + area * s_uv
            p11_new = p10 + p01 - p00 + area * p_uv

            if not (np.isfinite(r11_new) and np.isfinite(s11_new) and np.isfinite(p11_new)):
                return None

            s11_new = np.clip(s11_new, -sigma_clip, sigma_clip)
            omega = 0.5 if it >= 4 else 1.0
            r11_u = (1.0 - omega) * r11 + omega * r11_new
            s11_u = (1.0 - omega) * s11 + omega * s11_new
            p11_u = (1.0 - omega) * p11 + omega * p11_new

            err = max(abs(r11_u - r11), abs(s11_u - s11), abs(p11_u - p11))
            r11, s11, p11 = r11_u, s11_u, p11_u
            if err < tol:
                converged = True
                break

        if r11 < r_floor:
            return None
        r_avg = max(0.25 * (r00 + r10 + r01 + r11), r_floor)
        s_avg = 0.25 * (s00 + s10 + s01 + s11)
        ru_avg = 0.5 * ((r10 - r00) + (r11 - r01)) / du_s
        rv_avg = 0.5 * ((r01 - r00) + (r11 - r10)) / dv_s
        pu_avg = 0.5 * ((p10 - p00) + (p11 - p01)) / du_s
        pv_avg = 0.5 * ((p01 - p00) + (p11 - p10)) / dv_s
        _, _, _, m_loc, K_loc, Ge, Le = rhs_cell(
            r_avg, s_avg, ru_avg, rv_avg, pu_avg, pv_avg
        )
        return r11, s11, p11, m_loc, K_loc, Ge, Le, converged

    # Diagnostics
    r_min = np.inf
    u_rmin, v_rmin = np.nan, np.nan
    K_max = 0.0
    m_max = 0.0
    crashed = False
    crash_uv = None
    bounce_cells = 0
    trapped_cells = 0
    antitrapped_cells = 0
    max_u_reached = 0.0
    max_v_reached = 0.0
    substep_triggers = 0
    bounce_v_min = np.inf
    expand_v_min = np.inf

    for i in range(1, N_u):
        if np.isnan(r[i, 0]):
            break
        for j in range(1, N_v):
            r00, r10, r01 = r[i - 1, j - 1], r[i, j - 1], r[i - 1, j]
            if np.isnan(r00) or np.isnan(r10) or np.isnan(r01):
                break
            s00, s10, s01 = sig[i - 1, j - 1], sig[i, j - 1], sig[i - 1, j]
            p00, p10, p01 = phi[i - 1, j - 1], phi[i, j - 1], phi[i - 1, j]

            res = diamond_step(r00, r10, r01, s00, s10, s01, p00, p10, p01, du, dv)
            if (res is None or not res[7]) and substeps > 1:
                substep_triggers += 1
                ns = substeps
                du_s, dv_s = du / ns, dv / ns
                sr = np.zeros((ns + 1, ns + 1))
                ss = np.zeros((ns + 1, ns + 1))
                sp = np.zeros((ns + 1, ns + 1))
                for a in range(ns + 1):
                    fa = a / ns
                    sr[a, 0] = (1 - fa) * r00 + fa * r10
                    ss[a, 0] = (1 - fa) * s00 + fa * s10
                    sp[a, 0] = (1 - fa) * p00 + fa * p10
                    sr[0, a] = (1 - fa) * r00 + fa * r01
                    ss[0, a] = (1 - fa) * s00 + fa * s01
                    sp[0, a] = (1 - fa) * p00 + fa * p01
                ok = True
                m_loc, K_loc = 0.0, 0.0
                for a in range(1, ns + 1):
                    for b in range(1, ns + 1):
                        sub_res = diamond_step(
                            sr[a - 1, b - 1], sr[a, b - 1], sr[a - 1, b],
                            ss[a - 1, b - 1], ss[a, b - 1], ss[a - 1, b],
                            sp[a - 1, b - 1], sp[a, b - 1], sp[a - 1, b],
                            du_s, dv_s
                        )
                        if sub_res is None:
                            ok = False
                            break
                        sr[a, b], ss[a, b], sp[a, b] = sub_res[0], sub_res[1], sub_res[2]
                        m_loc, K_loc = sub_res[3], sub_res[4]
                    if not ok:
                        break
                if not ok:
                    crashed = True
                    crash_uv = (float(u_arr[i]), float(v_arr[j]))
                    break
                r11, s11, p11 = sr[ns, ns], ss[ns, ns], sp[ns, ns]
            elif res is None:
                crashed = True
                crash_uv = (float(u_arr[i]), float(v_arr[j]))
                break
            else:
                r11, s11, p11, m_loc, K_loc, Ge, Le, _ = res

            r[i, j] = r11
            sig[i, j] = s11
            phi[i, j] = p11
            m_grid[i, j] = m_loc
            K_grid[i, j] = K_loc

            ru_loc = (r11 - r01) / du
            rv_loc = (r11 - r10) / dv
            if r11 < r_min:
                r_min = r11
                u_rmin, v_rmin = float(u_arr[i]), float(v_arr[j])
            if K_loc > K_max:
                K_max = K_loc
            if m_loc > m_max:
                m_max = m_loc

            if ru_loc > 0.0:
                bounce_cells += 1
                if v_arr[j] < bounce_v_min:
                    bounce_v_min = float(v_arr[j])
                if rv_loc > 0.0:
                    antitrapped_cells += 1
                    if v_arr[j] < expand_v_min:
                        expand_v_min = float(v_arr[j])
            if rv_loc < 0.0:
                trapped_cells += 1

            max_u_reached = max(max_u_reached, float(u_arr[i]))
            max_v_reached = max(max_v_reached, float(v_arr[j]))

        # Controlled Kreiss-Oliger 4th-order smoothing along v on stiff shell
        if ko_eps > 0.0 and not crashed:
            valid = np.where(np.isfinite(r[i, :]))[0]
            if len(valid) >= 5:
                j0, j1 = valid[0], valid[-1]
                for arr in (sig, phi):
                    row = arr[i, j0:j1 + 1].copy()
                    d4 = np.zeros_like(row)
                    d4[2:-2] = row[:-4] - 4.0 * row[1:-3] + 6.0 * row[2:-2] - 4.0 * row[3:-1] + row[4:]
                    arr[i, j0:j1 + 1] = row - (ko_eps / 16.0) * d4

        if crashed:
            break

    # Raychaudhuri / Bianchi residual evaluation on interior valid points
    b_raw = []
    b_norm = []
    for i in range(2, N_u - 1):
        for j in range(2, N_v - 1):
            if (np.isnan(r[i - 1, j]) or np.isnan(r[i, j]) or np.isnan(r[i + 1, j]) or
                    np.isnan(r[i, j - 1]) or np.isnan(r[i, j + 1])):
                continue
            r_uu = (r[i + 1, j] - 2.0 * r[i, j] + r[i - 1, j]) / (du * du)
            r_u = (r[i + 1, j] - r[i - 1, j]) / (2.0 * du)
            s_u = (sig[i + 1, j] - sig[i - 1, j]) / (2.0 * du)
            p_u = (phi[i + 1, j] - phi[i - 1, j]) / (2.0 * du)

            r_vv = (r[i, j + 1] - 2.0 * r[i, j] + r[i, j - 1]) / (dv * dv)
            r_v = (r[i, j + 1] - r[i, j - 1]) / (2.0 * dv)
            s_v = (sig[i, j + 1] - sig[i, j - 1]) / (2.0 * dv)
            p_v = (phi[i, j + 1] - phi[i, j - 1]) / (2.0 * dv)

            om2 = np.exp(np.clip(2.0 * sig[i, j], -2.0 * sigma_clip, 2.0 * sigma_clip))
            m_loc = 0.5 * r[i, j] * (1.0 + 4.0 * r_u * r_v / om2)
            K_loc = 48.0 * (m_loc * m_loc) / (max(r[i, j], r_floor) ** 6)
            Ge, _ = switching_closure(
                K_loc, K_crit=K_crit, beta_LC=beta_LC,
                switch_type=switch_type, power=power, Lambda_max=Lambda_max
            )

            Cu = r_uu - 2.0 * s_u * r_u + r[i, j] * Ge * (p_u * p_u)
            Cv = r_vv - 2.0 * s_v * r_v + r[i, j] * Ge * (p_v * p_v)
            su = abs(r_uu) + abs(2.0 * s_u * r_u) + abs(r[i, j] * Ge * p_u * p_u) + 1e-6
            sv = abs(r_vv) + abs(2.0 * s_v * r_v) + abs(r[i, j] * Ge * p_v * p_v) + 1e-6
            b_raw.append(max(abs(Cu), abs(Cv)))
            b_norm.append(max(abs(Cu) / su, abs(Cv) / sv))

    tau_bounce = None
    if np.isfinite(bounce_v_min) and np.isfinite(expand_v_min):
        tau_bounce = float(expand_v_min - bounce_v_min)

    out = {
        "N_u": N_u, "N_v": N_v, "amp": amp, "M_0": M_0,
        "K_crit": K_crit, "beta_LC": beta_LC, "switch_type": switch_type,
        "r_min": float(r_min), "u_rmin": u_rmin, "v_rmin": v_rmin,
        "K_max": float(K_max), "m_max": float(m_max),
        "trapped_cells": int(trapped_cells),
        "bounce_cells": int(bounce_cells),
        "antitrapped_cells": int(antitrapped_cells),
        "bounce_v_min": float(bounce_v_min) if np.isfinite(bounce_v_min) else None,
        "expand_v_min": float(expand_v_min) if np.isfinite(expand_v_min) else None,
        "tau_bounce": tau_bounce,
        "max_u_reached": float(max_u_reached),
        "max_v_reached": float(max_v_reached),
        "substep_triggers": int(substep_triggers),
        "crashed": bool(crashed),
        "crash_uv": crash_uv,
        "B_res_raw_max": float(max(b_raw)) if b_raw else np.nan,
        "B_res_raw_med": float(np.median(b_raw)) if b_raw else np.nan,
        "B_res_norm_max": float(max(b_norm)) if b_norm else np.nan,
        "B_res_norm_med": float(np.median(b_norm)) if b_norm else np.nan,
        "elapsed_s": float(time.time() - t0),
    }
    if return_fields:
        out["fields"] = (u_arr, v_arr, r, sig, phi, m_grid, K_grid)
    return out


if __name__ == "__main__":
    print("=== Wave 13 Affine-Gauge Calibration ===")
    for amp in [0.10, 0.14, 0.18, 0.22]:
        for sw in ["rational", "tanh"]:
            res = solve_double_null_mm(
                N_u=120, N_v=160, u_max=20.0, v_max=28.0, r0=10.0,
                amp=amp, v_c=5.0, w=1.5, K_crit=10.0, beta_LC=2.0,
                switch_type=sw, ko_eps=0.04, substeps=4
            )
            print(
                f"amp={amp:.2f} M0={res['M_0']:.3f} sw={sw:8s} | "
                f"crash={str(res['crashed']):5s} v_end={res['max_v_reached']:.2f} "
                f"r_min={res['r_min']:.4f} K_max={res['K_max']:.3e} m_max={res['m_max']:.3f} "
                f"trap={res['trapped_cells']:4d} bounce={res['bounce_cells']:5d} "
                f"anti={res['antitrapped_cells']:5d} "
                f"B_raw_max={res['B_res_raw_max']:.2e} B_norm_med={res['B_res_norm_med']:.2e} "
                f"sub={res['substep_triggers']} t={res['elapsed_s']:.2f}s"
            )
