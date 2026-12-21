import time
import numpy as np


# ==============================================================================
# Effective regular black hole metric functions F(r, m) = 1 - 2 m_eff(r, m) / r
# ==============================================================================
M0 = 1.0
R_M = 0.5  # Common inner horizon radius for both static backgrounds

# (a) Hayward: m_eff(r, m) = m * r^3 / (r^3 + 2 * l^2 * m)
# Exact root at r_- = 0.5 for M0 = 1.0: 2 l^2 M0 = 0.375 -> l^2 = 0.1875
L2_H = (2.0 * M0 * R_M**2 - R_M**3) / (2.0 * M0)

# (b) Inner-extremal n=5 triple-root: m_eff(r, m) = m * r^5 / D(r)
# D(r) = r^5 + a*r^2 + b*r + c with exact triple root at r_- = 0.5, outer r_+ = 1.5, K(0)=0
A_IE = 1.75
B_IE = -1.0625
C_IE = 0.1875


def denom_ie(r):
    return r**5 + A_IE * r**2 + B_IE * r + C_IE


def g_ie(r):
    return r**5 / denom_ie(r)


def m_eff_and_derivs(r, m, model):
    if model == "hayward":
        k = 2.0 * L2_H * m
        D = r**3 + k
        m_e = m * r**3 / D
        dm_e = 3.0 * m * k * r**2 / D**2
        d2m_e = 6.0 * m * k * r * (k - 2.0 * r**3) / D**3
        return m_e, dm_e, d2m_e
    elif model == "ie_n5":
        D = denom_ie(r)
        Dp = 5.0 * r**4 + 2.0 * A_IE * r + B_IE
        Dpp = 20.0 * r**3 + 2.0 * A_IE
        r5 = r**5
        g = r5 / D
        gp = (5.0 * r**4 * D - r5 * Dp) / D**2
        gpp = (
            (20.0 * r**3 * D - r5 * Dpp) * D
            - 2.0 * Dp * (5.0 * r**4 * D - r5 * Dp)
        ) / D**3
        return m * g, m * gp, m * gpp
    else:
        raise ValueError(f"Unknown model: {model}")


def F_and_derivs(r, m, model):
    m_e, dm_e, d2m_e = m_eff_and_derivs(r, m, model)
    F = 1.0 - 2.0 * m_e / r
    dF = 2.0 * m_e / r**2 - 2.0 * dm_e / r
    d2F = -4.0 * m_e / r**3 + 4.0 * dm_e / r**2 - 2.0 * d2m_e / r
    return F, dF, d2F


def invert_mass(r, m_eff, model):
    if model == "hayward":
        denom = r**3 - 2.0 * L2_H * m_eff
        if denom <= 1e-10:
            return np.nan
        return m_eff * r**3 / denom
    elif model == "ie_n5":
        g = g_ie(r)
        if g <= 1e-12:
            return np.nan
        return m_eff / g
    else:
        raise ValueError(f"Unknown model: {model}")


def integrate_static_profile(r0, s_vals, model):
    n = len(s_vals)
    r_arr = np.zeros(n)
    r_arr[0] = r0
    for i in range(n - 1):
        h = s_vals[i + 1] - s_vals[i]
        y = r_arr[i]
        k1 = 0.5 * F_and_derivs(y, M0, model)[0]
        k2 = 0.5 * F_and_derivs(y + 0.5 * h * k1, M0, model)[0]
        k3 = 0.5 * F_and_derivs(y + 0.5 * h * k2, M0, model)[0]
        k4 = 0.5 * F_and_derivs(y + h * k3, M0, model)[0]
        r_arr[i + 1] = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return r_arr


def scalar_pulse(v, A_phi, v1=0.5, v2=2.5, tail_amp=0.1, p_tail=12):
    phi = np.zeros_like(v, dtype=float)
    dphi = np.zeros_like(v, dtype=float)
    if A_phi == 0.0:
        return phi, dphi

    mask = (v >= v1) & (v <= v2)
    phase = np.pi * (v[mask] - v1) / (v2 - v1)
    phi[mask] += A_phi * np.sin(phase) ** 2
    dphi[mask] += A_phi * (np.pi / (v2 - v1)) * np.sin(2.0 * phase)

    # Smooth late-time Price tail: T_vv ~ (phi_v)^2 ~ v^(-p_tail) as v -> inf
    w = 2.0
    vt = v1
    mt = v > vt
    x = (v[mt] - vt) / w
    q = 0.5 * p_tail + 3.0
    fx = x**3 / (1.0 + x) ** q
    dfx = (3.0 * x**2 * (1.0 + x) - q * x**3) / (w * (1.0 + x) ** (q + 1.0))
    norm = (3.0 / (q - 3.0)) ** 3 / (1.0 + 3.0 / (q - 3.0)) ** q
    phi[mt] += A_phi * tail_amp * (fx / norm)
    dphi[mt] += A_phi * tail_amp * (dfx / norm)
    return phi, dphi


def run_double_null(
    model="ie_n5",
    A_phi=0.0,
    N=200,
    u_max=4.0,
    v_max=8.0,
    r0=1.0,
    v1=0.5,
    v2=2.5,
    p_tail=12,
):
    u = np.linspace(0.0, u_max, N)
    v = np.linspace(0.0, v_max, N)
    du = u[1] - u[0]
    dv = v[1] - v[0]

    r = np.full((N, N), np.nan)
    sig = np.full((N, N), np.nan)
    phi = np.full((N, N), np.nan)
    m_arr = np.full((N, N), np.nan)
    meff_arr = np.full((N, N), np.nan)
    ru_arr = np.full((N, N), np.nan)
    rv_arr = np.full((N, N), np.nan)

    # Static background on v = 0
    r_u_bg = integrate_static_profile(r0, u, model)
    F_u_bg = np.array([F_and_derivs(rv, M0, model)[0] for rv in r_u_bg])
    sig_u_bg = 0.5 * np.log(np.maximum(-F_u_bg, 1e-30))
    r[:, 0] = r_u_bg
    sig[:, 0] = sig_u_bg
    phi[:, 0] = 0.0
    m_arr[:, 0] = M0
    meff_arr[:, 0] = np.array([m_eff_and_derivs(rv, M0, model)[0] for rv in r_u_bg])

    # Initial data on u = 0 with ingoing scalar pulse + Price tail
    r_v_bg = integrate_static_profile(r0, v, model)
    F_v_bg = np.array([F_and_derivs(rv, M0, model)[0] for rv in r_v_bg])
    sig_v_bg = 0.5 * np.log(np.maximum(-F_v_bg, 1e-30))
    phi_v0, dphi_v0 = scalar_pulse(v, A_phi, v1=v1, v2=v2, p_tail=p_tail)

    r[0, :] = r_v_bg
    phi[0, :] = phi_v0

    ds_integrand = 2.0 * np.pi * r_v_bg * dphi_v0**2 / (0.5 * F_v_bg)
    delta_sig = np.zeros(N)
    for j in range(N - 1):
        delta_sig[j + 1] = delta_sig[j] + 0.5 * dv * (ds_integrand[j] + ds_integrand[j + 1])
    sig[0, :] = sig_v_bg + delta_sig

    for j in range(N):
        F_eff_0 = F_v_bg[j] * np.exp(-2.0 * delta_sig[j])
        me = 0.5 * r[0, j] * (1.0 - F_eff_0)
        meff_arr[0, j] = me
        m_arr[0, j] = invert_mass(r[0, j], me, model)

    valid = np.zeros((N, N), dtype=bool)
    valid[0, :] = True
    valid[:, 0] = True

    def rhs(rc, sc, ru_c, rv_c, phiu_c, phiv_c):
        om2 = np.exp(2.0 * np.clip(sc, -40.0, 20.0))
        F_val = -4.0 * ru_c * rv_c / om2
        me_val = 0.5 * rc * (1.0 - F_val)
        m_val = invert_mass(rc, me_val, model)
        if not np.isfinite(m_val) or m_val <= 0.0 or m_val > 1e6:
            return None
        _, dF, d2F = F_and_derivs(rc, m_val, model)
        r_uv = -0.25 * om2 * dF
        sig_uv = -0.125 * om2 * d2F - 4.0 * np.pi * phiu_c * phiv_c
        phi_uv = -(ru_c * phiv_c + rv_c * phiu_c) / rc
        return r_uv, sig_uv, phi_uv

    du_dv = du * dv
    for i in range(1, N):
        for j in range(1, N):
            if not (valid[i - 1, j] and valid[i, j - 1] and valid[i - 1, j - 1]):
                continue
            rS, rW, rE = r[i - 1, j - 1], r[i, j - 1], r[i - 1, j]
            sS, sW, sE = sig[i - 1, j - 1], sig[i, j - 1], sig[i - 1, j]
            pS, pW, pE = phi[i - 1, j - 1], phi[i, j - 1], phi[i - 1, j]

            rc = 0.5 * (rW + rE)
            if rc <= 0.05:
                continue
            out = rhs(rc, 0.5 * (sW + sE), (rW - rS) / du, (rE - rS) / dv, (pW - pS) / du, (pE - pS) / dv)
            if out is None:
                continue
            r_uv, s_uv, p_uv = out
            rN = rE + rW - rS + du_dv * r_uv
            sN = sE + sW - sS + du_dv * s_uv
            pN = pE + pW - pS + du_dv * p_uv

            ok = True
            for _ in range(2):
                if rN <= 0.05 or not (np.isfinite(rN) and np.isfinite(sN) and np.isfinite(pN)):
                    ok = False
                    break
                rc = 0.25 * (rN + rE + rW + rS)
                sc = 0.25 * (sN + sE + sW + sS)
                ru_c = 0.5 * ((rN - rE) + (rW - rS)) / du
                rv_c = 0.5 * ((rN - rW) + (rE - rS)) / dv
                pu_c = 0.5 * ((pN - pE) + (pW - pS)) / du
                pv_c = 0.5 * ((pN - pW) + (pE - pS)) / dv
                out = rhs(rc, sc, ru_c, rv_c, pu_c, pv_c)
                if out is None:
                    ok = False
                    break
                r_uv, s_uv, p_uv = out
                rN = rE + rW - rS + du_dv * r_uv
                sN = sE + sW - sS + du_dv * s_uv
                pN = pE + pW - pS + du_dv * p_uv

            if not ok or rN <= 0.05:
                continue

            r[i, j] = rN
            sig[i, j] = sN
            phi[i, j] = pN
            valid[i, j] = True

    # Compute 2nd-order derivatives & Misner-Sharp mass across interior
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            if not (valid[i, j] and valid[i - 1, j] and valid[i + 1, j] and valid[i, j - 1] and valid[i, j + 1]):
                continue
            ru_c = (r[i + 1, j] - r[i - 1, j]) / (2.0 * du)
            rv_c = (r[i, j + 1] - r[i, j - 1]) / (2.0 * dv)
            ru_arr[i, j] = ru_c
            rv_arr[i, j] = rv_c
            om2_c = np.exp(2.0 * np.clip(sig[i, j], -40.0, 20.0))
            F_c = -4.0 * ru_c * rv_c / om2_c
            me_c = 0.5 * r[i, j] * (1.0 - F_c)
            meff_arr[i, j] = me_c
            m_arr[i, j] = invert_mass(r[i, j], me_c, model)

    # Also fill last row/col via 2nd-order backward difference where valid
    if N >= 3:
        for i in range(2, N):
            for j in [N - 1]:
                if valid[i, j] and valid[i - 1, j] and valid[i - 2, j] and valid[i, j - 1] and valid[i, j - 2]:
                    ru_c = (3.0 * r[i, j] - 4.0 * r[i - 1, j] + r[i - 2, j]) / (2.0 * du)
                    rv_c = (3.0 * r[i, j] - 4.0 * r[i, j - 1] + r[i, j - 2]) / (2.0 * dv)
                    ru_arr[i, j] = ru_c
                    rv_arr[i, j] = rv_c
                    om2_c = np.exp(2.0 * np.clip(sig[i, j], -40.0, 20.0))
                    F_c = -4.0 * ru_c * rv_c / om2_c
                    me_c = 0.5 * r[i, j] * (1.0 - F_c)
                    meff_arr[i, j] = me_c
                    m_arr[i, j] = invert_mass(r[i, j], me_c, model)

    psi2_static = M0 / R_M**3
    return {
        "u": u,
        "v": v,
        "r": r,
        "sig": sig,
        "phi": phi,
        "m": m_arr,
        "meff": meff_arr,
        "ru": ru_arr,
        "rv": rv_arr,
        "valid": valid,
        "psi2_static": psi2_static,
    }


def find_inner_root(m_val, model):
    r_grid = np.linspace(0.02, 1.4, 20000)
    F_vals = np.array([F_and_derivs(rg, m_val, model)[0] for rg in r_grid])
    for k in range(len(r_grid) - 1):
        if F_vals[k] >= 0.0 and F_vals[k + 1] < 0.0:
            # Bisection refinement to 1e-12
            lo, hi = r_grid[k], r_grid[k + 1]
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if F_and_derivs(mid, m_val, model)[0] >= 0.0:
                    lo = mid
                else:
                    hi = mid
            r_root = 0.5 * (lo + hi)
            _, dF, d2F = F_and_derivs(r_root, m_val, model)
            return r_root, dF, d2F, 0.5 * abs(dF)
    return np.nan, np.nan, np.nan, np.nan


def analyze_run(res, model):
    u, v = res["u"], res["v"]
    r, m, rv = res["r"], res["m"], res["rv"]
    valid = res["valid"]
    N = len(u)

    s_all = np.linspace(0.0, u[-1] + v[-1], 4 * N)
    r_s = integrate_static_profile(r[0, 0], s_all, model)
    s_grid = u[:, None] + v[None, :]
    r_static_2d = np.interp(s_grid, s_all, r_s)
    err_r = np.nanmax(np.abs(r[valid] - r_static_2d[valid]))

    # Restrict interior m error to 2nd-order interior points
    valid_m = valid & np.isfinite(m) & (m > 0)
    err_m = np.nanmax(np.abs(m[valid_m] - M0))

    with np.errstate(invalid="ignore", divide="ignore"):
        psi2 = np.abs(m) / r**3
    m_max = np.nanmax(m[valid_m])
    r_min = np.nanmin(r[valid_m])
    psi2_max = np.nanmax(psi2[valid_m])
    amp_psi2 = psi2_max / res["psi2_static"]

    # Check if r_,v crosses 0 anywhere
    n_ih_cross = 0
    for j in range(1, N - 1):
        col_rv = rv[1:-1, j]
        col_ok = valid_m[1:-1, j] & np.isfinite(col_rv)
        idxs = np.where(col_ok)[0]
        for k in range(len(idxs) - 1):
            if col_rv[idxs[k]] * col_rv[idxs[k + 1]] <= 0.0:
                n_ih_cross += 1
                break

    r_root, dF_root, d2F_root, kappa_root = find_inner_root(m_max, model)
    frac_valid = float(np.sum(valid)) / (N * N)

    return {
        "err_r": err_r,
        "err_m": err_m,
        "m_max": m_max,
        "delta_m": m_max - M0,
        "r_min": r_min,
        "psi2_max": psi2_max,
        "amp_psi2": amp_psi2,
        "n_ih_cross": n_ih_cross,
        "r_root": r_root,
        "dr_root": r_root - R_M,
        "dF_root": dF_root,
        "d2F_root": d2F_root,
        "kappa_root": kappa_root,
        "frac_valid": frac_valid,
    }


def main():
    t0 = time.time()
    amps = [0.0, 1e-3, 1e-2, 5e-2]
    N_grid = 200

    print("=== 1. AMPLITUDE SWEEP (N = 200x200, u_max=4.0, v_max=8.0, r0=1.0, p_tail=12) ===")
    print(f"Static backgrounds: M0={M0}, r_-={R_M}, Psi_2,static=M0/r_-^3={M0/R_M**3:.3f}")
    print(f"  Hayward:  l={np.sqrt(L2_H):.6f}, l^2={L2_H:.6f}, kappa_-=1.250000")
    print(f"  IE (n=5): a={A_IE}, b={B_IE}, c={C_IE}, kappa_-=0.000000, K(0)=0 exact")
    print()

    ie_scaling = []
    for model in ["hayward", "ie_n5"]:
        print(f"--- Model: {model} ---")
        print(
            f"{'A_phi':>8s} | {'err_r':>9s} | {'err_m':>9s} | {'m_max':>9s} | {'delta_m':>9s} | "
            f"{'r_min':>6s} | {'Psi2/Psi2_0':>11s} | {'r_-(m_max)':>10s} | "
            f"{'kappa_eff':>9s} | {'d2F/dr2':>8s} | {'IH_x':>4s}"
        )
        print("-" * 124)
        for A in amps:
            res = run_double_null(model=model, A_phi=A, N=N_grid)
            d = analyze_run(res, model)
            if model == "ie_n5" and A > 0:
                ie_scaling.append((A, d["delta_m"], abs(d["dr_root"]), d["kappa_root"]))
            print(
                f"{A:8.1e} | {d['err_r']:9.2e} | {d['err_m']:9.2e} | {d['m_max']:9.5f} | {d['delta_m']:9.2e} | "
                f"{d['r_min']:6.4f} | {d['amp_psi2']:11.4f} | {d['r_root']:10.5f} | "
                f"{d['kappa_root']:9.5f} | {d['d2F_root']:8.3f} | {d['n_ih_cross']:4d}"
            )
        print()

    # Exact power-law fit for triple-root splitting in IE (n=5)
    print("=== 2. TRIPLE-ROOT SPLITTING SCALING LAW (IE n=5) ===")
    dm = np.array([x[1] for x in ie_scaling])
    dr = np.array([x[2] for x in ie_scaling])
    kap = np.array([x[3] for x in ie_scaling])
    A_arr = np.array([x[0] for x in ie_scaling])
    # Pairwise log-log slopes from A=1e-3 to A=1e-2 (weakly nonlinear regime)
    slope_dr_dm = np.log(dr[1] / dr[0]) / np.log(dm[1] / dm[0])
    slope_kap_dm = np.log(kap[1] / kap[0]) / np.log(dm[1] / dm[0])
    slope_kap_A = np.log(kap[1] / kap[0]) / np.log(A_arr[1] / A_arr[0])
    print(f"Between A_phi=1e-3 and 1e-2:")
    print(f"  d(log|dr_-|)/d(log dm)     = {slope_dr_dm:.4f}  (theory for triple root: 1/3 = 0.3333)")
    print(f"  d(log kappa_eff)/d(log dm) = {slope_kap_dm:.4f}  (theory for triple root: 2/3 = 0.6667)")
    print(f"  d(log kappa_eff)/d(log A)  = {slope_kap_A:.4f}  (theory for dm ~ A^2:    4/3 = 1.3333)")
    print()

    # Convergence check
    print("=== 3. CONVERGENCE CHECK (N_grid = 100, 200, 300) ===")
    for model in ["hayward", "ie_n5"]:
        print(f"--- {model} (A_phi = 0.0) ---")
        print(f"{'N':>5s} | {'err_r':>10s} | {'err_m':>10s} | {'r_error_order':>13s} | {'m_error_order':>13s} | {'t(s)':>6s}")
        prev = None
        for N in [100, 200, 300]:
            ts = time.time()
            res = run_double_null(model=model, A_phi=0.0, N=N)
            d = analyze_run(res, model)
            dt = time.time() - ts
            if prev is None:
                ro, mo = "-", "-"
            else:
                ro = f"{np.log(prev[1]/d['err_r'])/np.log(N/prev[0]):.2f}"
                mo = f"{np.log(prev[2]/d['err_m'])/np.log(N/prev[0]):.2f}"
            print(f"{N:5d} | {d['err_r']:10.3e} | {d['err_m']:10.3e} | {ro:>13s} | {mo:>13s} | {dt:6.2f}")
            prev = (N, d["err_r"], d["err_m"])
        print()

    print(f"Total runtime: {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
