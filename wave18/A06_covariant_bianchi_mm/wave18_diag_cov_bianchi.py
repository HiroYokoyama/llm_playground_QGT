#!/usr/bin/env python3
"""
Wave 18 Agent 6: Diagnostic verification of the exact covariant Bianchi identity
on the W17-A5 evaporating 4D Kruskal Markov-Mukhanov PDE solution.

Exact analytical identities derived from:
  r_uv   = -(r_u r_v)/r - Omega^2/(4r) + (Omega^2 r / 4) * Lambda_eff(K)
  sig_uv = (r_u r_v + Omega^2/4)/r^2 - G_eff(K) * phi_u * phi_v
  phi_uv = -(r_u phi_v + r_v phi_u)/r
with m = (r/2)(1 + 4 r_u r_v / Omega^2), K = 48 m^2 / r^6, Omega^2 = exp(2 sig),
and bare Raychaudhuri quantities:
  C_v_bare = r_vv - 2 sig_v r_v + r G_eff(K) phi_v^2 - F_H(v)/r
  C_u_bare = r_uu - 2 sig_u r_u + r G_eff(K) phi_u^2 + F_back(u)/r

Exact differential Bianchi identities:
  d_u (r * C_v_bare) = r^2 phi_v^2 d_u(G_eff) + (Omega^2 r^2 / 4) d_v(Lambda_eff)
  d_v (r * C_u_bare) = r^2 phi_u^2 d_v(G_eff) + (Omega^2 r^2 / 4) d_u(Lambda_eff)
"""
import math
import sys
import numpy as np

sys.path.insert(0, "/working_dir/c_f939a8a30f46d9aa")
from wave17_evap_ablation import solve_evap_mm_v17


def compute_exact_cov_bianchi(res, K_crit=10.0, beta_LC=2.0, r_floor=1e-4, sigma_clip=40.0):
    f = res["fields"]
    r = f["r"]
    s = f["sig"]
    p = f["phi"]
    u_phys = f["u_phys"]
    c_arr = f["c_gauge"]
    F_H = f["F_H"]
    F_back = f["F_back"]
    dv = res["dv"]
    n_rows, N_v = r.shape

    Lambda_max = beta_LC * math.sqrt(max(K_crit, 1e-12) * 3.0 / 8.0)
    inv_Kc = 1.0 / max(K_crit, 1e-15)
    exp_lo, exp_hi = -2.0 * sigma_clip, 2.0 * sigma_clip

    # Compute first derivatives on interior points and evaluate m, K, Ge, Le
    r_u = np.full((n_rows, N_v), np.nan)
    r_v = np.full((n_rows, N_v), np.nan)
    r_uu = np.full((n_rows, N_v), np.nan)
    r_vv = np.full((n_rows, N_v), np.nan)
    s_u = np.full((n_rows, N_v), np.nan)
    s_v = np.full((n_rows, N_v), np.nan)
    p_u = np.full((n_rows, N_v), np.nan)
    p_v = np.full((n_rows, N_v), np.nan)

    # Central 2nd-order differences in v
    r_v[:, 1:-1] = (r[:, 2:] - r[:, :-2]) / (2.0 * dv)
    r_vv[:, 1:-1] = (r[:, 2:] - 2.0 * r[:, 1:-1] + r[:, :-2]) / (dv * dv)
    s_v[:, 1:-1] = (s[:, 2:] - s[:, :-2]) / (2.0 * dv)
    p_v[:, 1:-1] = (p[:, 2:] - p[:, :-2]) / (2.0 * dv)

    # Non-uniform 2nd-order differences in u_phys
    for i in range(1, n_rows - 1):
        hm = u_phys[i] - u_phys[i - 1]
        hp = u_phys[i + 1] - u_phys[i]
        if hm <= 1e-30 or hp <= 1e-30:
            continue
        den = hm * hp * (hm + hp)
        r_u[i] = (hm**2 * r[i + 1] + (hp**2 - hm**2) * r[i] - hp**2 * r[i - 1]) / den
        r_uu[i] = 2.0 * (hm * r[i + 1] - (hm + hp) * r[i] + hp * r[i - 1]) / den
        s_u[i] = (hm**2 * s[i + 1] + (hp**2 - hm**2) * s[i] - hp**2 * s[i - 1]) / den
        p_u[i] = (hm**2 * p[i + 1] + (hp**2 - hm**2) * p[i] - hp**2 * p[i - 1]) / den

    om2 = np.exp(np.clip(2.0 * s, exp_lo, exp_hi))
    r_safe = np.maximum(r, r_floor)
    m_loc = 0.5 * r_safe * (1.0 + 4.0 * r_u * r_v / om2)
    K_loc = 48.0 * (m_loc * m_loc) / (r_safe ** 6)
    x = np.minimum(np.maximum(0.0, K_loc) * inv_Kc, 1e10)
    x2 = x * x
    sw = x2 / (1.0 + x2)
    Ge = 1.0 - sw
    Le = Lambda_max * sw

    # Bare Raychaudhuri constraints on interior
    Cv_bare = r_vv - 2.0 * s_v * r_v + r_safe * Ge * p_v * p_v - F_H[None, :] / r_safe
    Cu_bare = r_uu - 2.0 * s_u * r_u + r_safe * Ge * p_u * p_u + F_back[:, None] / r_safe

    # Integrated exact source terms S_v(u,v) and S_u(u,v)
    # Using exact midpoint cell fluxes on each diamond (i-1..i, j-1..j)!
    # On cell (i-1..i, j-1..j):
    #   du_cell = u_phys[i] - u_phys[i-1]
    #   dv_cell = dv
    #   d_u Ge * du = Ge_u_avg - Ge_u_prev  (exact cell increment!)
    #   d_v Le * dv = Le_v_next - Le_v_prev (exact cell increment!)
    rc_cell = np.maximum(0.25 * (r[:-1, :-1] + r[1:, :-1] + r[:-1, 1:] + r[1:, 1:]), r_floor)
    sc_cell = 0.25 * (s[:-1, :-1] + s[1:, :-1] + s[:-1, 1:] + s[1:, 1:])
    om2_cell = np.exp(np.clip(2.0 * sc_cell, exp_lo, exp_hi))
    du_vec = np.diff(u_phys)  # (n_rows - 1,)
    ru_cell = 0.5 * ((r[1:, :-1] - r[:-1, :-1]) + (r[1:, 1:] - r[:-1, 1:])) / du_vec[:, None]
    rv_cell = 0.5 * ((r[:-1, 1:] - r[:-1, :-1]) + (r[1:, 1:] - r[1:, :-1])) / dv
    pu_cell = 0.5 * ((p[1:, :-1] - p[:-1, :-1]) + (p[1:, 1:] - p[:-1, 1:])) / du_vec[:, None]
    pv_cell = 0.5 * ((p[:-1, 1:] - p[:-1, :-1]) + (p[1:, 1:] - p[1:, :-1])) / dv

    m_cell = 0.5 * rc_cell * (1.0 + 4.0 * ru_cell * rv_cell / om2_cell)
    K_cell = 48.0 * (m_cell * m_cell) / (rc_cell ** 6)
    xc = np.minimum(np.maximum(0.0, K_cell) * inv_Kc, 1e10)
    xc2 = xc * xc
    swc = xc2 / (1.0 + xc2)
    Ge_cell = 1.0 - swc
    Le_cell = Lambda_max * swc

    # Evaluate differential Bianchi identity on nodes (i, j) where neighbors exist
    # Use centered differences of r*Cv_bare in u, Ge in u, Le in v
    rCv = r_safe * Cv_bare
    rCu = r_safe * Cu_bare

    bv_bare_all, bv_bare_core, bv_cov_all, bv_cov_core = [], [], [], []
    bu_bare_all, bu_bare_core, bu_cov_all, bu_cov_core = [], [], [], []
    bv_termG_core, bv_termL_core = [], []
    bu_termG_core, bu_termL_core = [], []

    # Integrated source arrays S_v_int[i, j] = \int_0^{u_i} [r^2 pv^2 d_u Ge + (om2 r^2/4) d_v Le] du'
    # Cumulative trapezoidal in u for each column j (using interior Ge, Le at nodes)
    dGe_u = np.full((n_rows, N_v), np.nan)
    dLe_u = np.full((n_rows, N_v), np.nan)
    dGe_v = np.full((n_rows, N_v), np.nan)
    dLe_v = np.full((n_rows, N_v), np.nan)

    dGe_v[:, 1:-1] = (Ge[:, 2:] - Ge[:, :-2]) / (2.0 * dv)
    dLe_v[:, 1:-1] = (Le[:, 2:] - Le[:, :-2]) / (2.0 * dv)
    for i in range(1, n_rows - 1):
        hm = u_phys[i] - u_phys[i - 1]
        hp = u_phys[i + 1] - u_phys[i]
        if hm <= 1e-30 or hp <= 1e-30:
            continue
        den = hm * hp * (hm + hp)
        dGe_u[i] = (hm**2 * Ge[i + 1] + (hp**2 - hm**2) * Ge[i] - hp**2 * Ge[i - 1]) / den
        dLe_u[i] = (hm**2 * Le[i + 1] + (hp**2 - hm**2) * Le[i] - hp**2 * Le[i - 1]) / den

    # Flux densities
    flux_v_G = (r_safe ** 2) * (p_v ** 2) * dGe_u
    flux_v_L = 0.25 * om2 * (r_safe ** 2) * dLe_v
    flux_v = flux_v_G + flux_v_L

    flux_u_G = (r_safe ** 2) * (p_u ** 2) * dGe_v
    flux_u_L = 0.25 * om2 * (r_safe ** 2) * dLe_u
    flux_u = flux_u_G + flux_u_L

    # Differential Bianchi residual on interior points (i in 2..n_rows-3, j in 2..N_v-3)
    for i in range(2, n_rows - 2):
        hm = u_phys[i] - u_phys[i - 1]
        hp = u_phys[i + 1] - u_phys[i]
        if hm <= 1e-30 or hp <= 1e-30:
            continue
        den = hm * hp * (hm + hp)
        scale_u = math.exp(-2.0 * min(c_arr[i], 300.0))
        su2 = scale_u * scale_u

        d_u_rCv = (hm**2 * rCv[i + 1, 2:-2] + (hp**2 - hm**2) * rCv[i, 2:-2] - hp**2 * rCv[i - 1, 2:-2]) / den
        d_v_rCu = (rCu[i, 3:-1] - rCu[i, 1:-3]) / (2.0 * dv)

        fvG = flux_v_G[i, 2:-2]
        fvL = flux_v_L[i, 2:-2]
        fuG = flux_u_G[i, 2:-2]
        fuL = flux_u_L[i, 2:-2]
        rc_i = r_safe[i, 2:-2]

        ok = (
            np.isfinite(d_u_rCv) & np.isfinite(fvG) & np.isfinite(fvL)
            & np.isfinite(d_v_rCu) & np.isfinite(fuG) & np.isfinite(fuL)
            & np.isfinite(Cv_bare[i, 2:-2]) & np.isfinite(Cu_bare[i, 2:-2])
        )
        if not np.any(ok):
            continue

        # Normalized differential Bianchi residual
        # Notice both sides are multiplied by scale_u (phys -> tilde scaling)
        # B_v^diff = |d_u(r C_v) - (fvG + fvL)| / (|d_u(r C_v)| + |fvG| + |fvL| + 1e-6)
        num_v = np.abs(d_u_rCv[ok] - (fvG[ok] + fvL[ok]))
        den_v = np.abs(d_u_rCv[ok]) + np.abs(fvG[ok]) + np.abs(fvL[ok]) + 1e-6 / max(scale_u, 1e-30)
        bv_diff = num_v / den_v

        # Without the MM terms:
        bv_diff_bare = np.abs(d_u_rCv[ok]) / den_v

        num_u = np.abs(d_v_rCu[ok] - (fuG[ok] + fuL[ok]))
        den_u = np.abs(d_v_rCu[ok]) + np.abs(fuG[ok]) + np.abs(fuL[ok]) + 1e-6 / max(su2, 1e-60)
        bu_diff = num_u / den_u
        bu_diff_bare = np.abs(d_v_rCu[ok]) / den_u

        bv_cov_all.append(bv_diff)
        bv_bare_all.append(bv_diff_bare)
        bu_cov_all.append(bu_diff)
        bu_bare_all.append(bu_diff_bare)

        mc = rc_i[ok] < 2.0
        if np.any(mc):
            bv_cov_core.append(bv_diff[mc])
            bv_bare_core.append(bv_diff_bare[mc])
            bu_cov_core.append(bu_diff[mc])
            bu_bare_core.append(bu_diff_bare[mc])
            bv_termG_core.append(np.abs(fvG[ok][mc]) / den_v[mc])
            bv_termL_core.append(np.abs(fvL[ok][mc]) / den_v[mc])
            bu_termG_core.append(np.abs(fuG[ok][mc]) / den_u[mc])
            bu_termL_core.append(np.abs(fuL[ok][mc]) / den_u[mc])

    def _med(lst):
        return float(np.median(np.concatenate(lst))) if lst else float("nan")

    return {
        "N_v": res["N_v"],
        "r_min": res["r_min"],
        "B_v_bare_ray_core": res["B_v_core_med"],
        "B_u_bare_ray_core": res["B_u_core_med"],
        "B_v_diff_bare_all": _med(bv_bare_all),
        "B_v_diff_cov_all": _med(bv_cov_all),
        "B_v_diff_bare_core": _med(bv_bare_core),
        "B_v_diff_cov_core": _med(bv_cov_core),
        "B_u_diff_bare_all": _med(bu_bare_all),
        "B_u_diff_cov_all": _med(bu_cov_all),
        "B_u_diff_bare_core": _med(bu_bare_core),
        "B_u_diff_cov_core": _med(bu_cov_core),
        "frac_fvG_core": _med(bv_termG_core),
        "frac_fvL_core": _med(bv_termL_core),
        "frac_fuG_core": _med(bu_termG_core),
        "frac_fuL_core": _med(bu_termL_core),
    }


def main():
    grids = [(200, 0.16, 500), (400, 0.08, 1000)]
    out = []
    for nv, dut, mr in grids:
        res = solve_evap_mm_v17(
            N_v=nv, du_tilde_0=dut, max_rows=mr,
            alpha_H=3e-2, M_scale=0.5, M_cut=0.05, eta_back=0.15,
            ode_sub=16, tol=1e-10,
            ko_mode="off", gauge_rate_mode="phys", c_rate_limit_phys=6.25,
            probe_mode="v_cubic", v_probe=48.0, boundary_mode="pc2",
            return_fields=True,
        )
        d = compute_exact_cov_bianchi(res)
        out.append(d)
        print(f"=== N_v = {nv} ===")
        for k, v in d.items():
            if isinstance(v, float):
                print(f"  {k:22s}: {v:.6e}")
            else:
                print(f"  {k:22s}: {v}")

    print("\n=== CONVERGENCE ORDER (200 -> 400) ===")
    for k in [
        "B_v_diff_cov_all", "B_v_diff_cov_core", "B_v_diff_bare_core",
        "B_u_diff_cov_all", "B_u_diff_cov_core", "B_u_diff_bare_core",
    ]:
        p = math.log2(out[0][k] / out[1][k])
        print(f"  p({k:22s}) = {p:.3f}  ({out[0][k]:.4e} -> {out[1][k]:.4e})")


if __name__ == "__main__":
    main()
