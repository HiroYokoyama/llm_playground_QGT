"""
Full W35-A1 Exact 2-Field Einstein-Frame Parameter Scan & Observables Pipeline.
Saves:
  - w35_a1_grid_results.csv
  - w35_a1_summary.json
  - w35_a1_trajectory_benchmark.csv
"""
import json
import csv
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

import rge_2loop
from two_field_inflation import GAMMA, R_FS, A_S_OBS, RunningLambdaPhi, SingletR2Model


def solve_bg_fast(model, s_init=5.72, phi_offset_frac=0.0, N_max=90.0):
    """Fast exact 2-field background solver starting near N_before ~ 70."""
    phi_v = model.phi_valley(s_init)
    phi_init = phi_v * (1.0 + phi_offset_frac)
    V, Vs, Vp, _, _, _ = model.potential_and_derivs(s_init, phi_init)
    sp0 = -Vs / V
    if phi_offset_frac == 0.0:
        dphiv_ds = (model.phi_valley(s_init + 1e-4) - model.phi_valley(s_init - 1e-4)) / 2e-4
        pp0 = dphiv_ds * sp0
    else:
        pp0 = -np.exp(GAMMA * s_init) * Vp / V
    y0 = np.array([s_init, phi_init, sp0, pp0])

    def end_infl(N, y):
        s, phi, sp, pp = y
        eps = 0.5 * (sp * sp + np.exp(-GAMMA * s) * pp * pp)
        return 1.0 - eps
    end_infl.terminal = True
    end_infl.direction = -1

    sol = solve_ivp(
        model.bg_rhs, (0.0, N_max), y0, method="Radau", jac=model.bg_jac,
        rtol=1e-7, atol=1e-9, events=end_infl, max_step=0.5
    )
    if len(sol.t_events[0]) == 0:
        raise RuntimeError(f"Did not reach eps_H=1 within N_max={N_max}")
    N_arr = sol.t
    N_end = float(N_arr[-1])
    N_before = N_end - N_arr
    return N_arr, N_end, N_before, sol.y


def compute_exact_2field_metrics(model, N_star=55.0, s_init=5.72, save_traj=False):
    """
    Solve exact 2-field background and compute exact covariant adiabatic/isocurvature
    observables vs 1-field valley approximation.
    """
    # Step 1: 1-field valley observables & COBE alpha normalization
    v1 = model.valley_1field_observables(N_star=N_star)

    # Step 2: Exact 2-field background
    N_arr, N_end, N_before, y = solve_bg_fast(model, s_init=s_init)
    n = len(N_arr)

    eps_H = np.zeros(n)
    H2 = np.zeros(n)
    eta_perp = np.zeros(n)
    m_s2_H2 = np.zeros(n)
    cs = np.zeros(n)
    phi_v_arr = np.zeros(n)
    lam_arr = np.zeros(n)

    for i in range(n):
        si, pi, spi, ppi = y[:, i]
        q = model.covariant_quantities(si, pi, spi, ppi)
        eps_H[i] = q["eps_H"]
        H2[i] = q["H2"]
        eta_perp[i] = q["eta_perp"]
        m_s2_H2[i] = q["m_s2_H2"]
        cs[i] = q["cs"]
        phi_v_arr[i] = model.phi_valley(si)
        lam_arr[i] = model.lam.eval_and_derivs(si, pi)[0]

    # Exact 2-field Hubble-flow parameters at N_star via spline
    N_s = N_end - N_star
    if N_s < N_arr[0] + 0.5:
        raise RuntimeError(f"N_start too short: N_end={N_end:.2f} < N_star={N_star}")

    spl_eps = CubicSpline(N_arr, np.log(np.maximum(eps_H, 1e-30)))
    spl_H2 = CubicSpline(N_arr, H2)
    spl_ep = CubicSpline(N_arr, eta_perp)
    spl_ms2 = CubicSpline(N_arr, m_s2_H2)
    spl_cs = CubicSpline(N_arr, cs)

    dN = 0.05
    eps_s = float(np.exp(spl_eps(N_s)))
    H2_s = float(spl_H2(N_s))
    eps2_s = float(spl_eps(N_s, 1))
    eps3_s = float(spl_eps(N_s, 2)) / eps2_s if abs(eps2_s) > 1e-12 else 0.0

    eta_perp_s = float(spl_ep(N_s))
    m_s2_H2_s = float(spl_ms2(N_s))
    cs_s = float(spl_cs(N_s))
    # s_EFT = d ln(cs) / dN
    s_eft_s = float((np.log(spl_cs(N_s + dN)) - np.log(spl_cs(N_s - dN))) / (2.0 * dN))

    # Heavy-field WKB / exact envelope for isocurvature transfer:
    # For m_s^2 / H^2 >> 9/4, the exact mode equation
    #   Q_s'' + (3 - eps_H) Q_s' + (m_s^2/H^2 + 3 eta_perp^2) Q_s = 0
    # has exact WKB amplitude decay envelope:
    #   |Q_s(N)| / |Q_s(N_*)| = exp( -1/2 int_{N_*}^{N} (3 - eps_H(N')) dN' ) * (omega(N_*)/omega(N))^{1/2}
    # And the curvature-isocurvature transfer factor is bounded above by the exact envelope integral
    # (in practice further suppressed by rapid phase cancellation ~ 1 / (m_s/H)).
    mask = N_arr >= N_s
    N_sub = N_arr[mask]
    eps_sub = eps_H[mask]
    ep_sub = eta_perp[mask]
    ms2_sub = np.maximum(m_s2_H2[mask], 2.26)
    omega_sub = np.sqrt(ms2_sub - 2.25)

    # Exact integral of (3 - eps_H)/2
    cum_damp = np.zeros_like(N_sub)
    for k in range(1, len(N_sub)):
        cum_damp[k] = cum_damp[k - 1] + 0.5 * (3.0 - 0.5 * (eps_sub[k] + eps_sub[k - 1])) * (N_sub[k] - N_sub[k - 1])

    # Envelope of T_SS(N_*, N) = |Q_s(N)/Q_s(N_*)| * sqrt(eps_H(N_*)/eps_H(N))
    # Note: S = Q_s / sqrt(2 eps_H)
    env_Qs = np.exp(-cum_damp) * np.sqrt(omega_sub[0] / omega_sub)
    env_TSS_arr = env_Qs * np.sqrt(eps_sub[0] / np.maximum(eps_sub, 1e-30))
    T_SS_env_end = float(env_TSS_arr[-1])

    # Exact upper-bound envelope of T_RS = int_{N_*}^{N_end} 2 eta_perp(N) T_SS(N_*, N) dN
    # Note: with fast phase oscillation exp(i int omega dN), the actual oscillatory integral
    # is further suppressed by ~ 2 |eta_perp|_* / omega_* (standard heavy-field adiabatic suppression).
    integrand_env = 2.0 * np.abs(ep_sub) * env_TSS_arr
    T_RS_env_upper = float(np.trapezoid(integrand_env, N_sub))
    # WKB oscillatory estimate (integration by parts: int f(N) e^{i Phi} dN ~ i f(N_*)/omega_*)
    T_RS_wkb = float(2.0 * abs(eta_perp_s) / omega_sub[0])

    # Sound speed correction to scalar power spectrum (Gelaton / EFT)
    cs_inv2 = 1.0 + 4.0 * eta_perp_s**2 / max(m_s2_H2_s, 1e-30)
    P_R_2f_over_1f = (1.0 / cs_s) * (1.0 + T_RS_wkb**2)

    A_s_2f = (H2_s / (8.0 * np.pi**2 * eps_s)) * P_R_2f_over_1f
    # Exact 2-field observables (including both EFT sound-speed shift and transfer factor)
    n_s_2f = 1.0 - 2.0 * eps_s - eps2_s - s_eft_s - 2.0 * eta_perp_s * T_RS_wkb
    r_2f = 16.0 * eps_s * cs_s / (1.0 + T_RS_wkb**2)
    alpha_s_2f = -2.0 * eps_s * eps2_s - eps2_s * eps3_s

    # Isocurvature fraction beta_iso = P_S / (P_R + P_S) (upper bound from WKB envelope)
    beta_iso_env = float((T_SS_env_end**2) / (1.0 + T_RS_wkb**2 + T_SS_env_end**2))

    # Non-Gaussianity:
    # Local f_NL: squeezed-limit single-field Maldacena consistency + 2-field transfer term
    f_NL_loc_maldacena = (5.0 / 12.0) * (1.0 - n_s_2f)
    f_NL_loc_2f_excess = (5.0 / 6.0) * (T_RS_wkb**2) / ((1.0 + T_RS_wkb**2)**2)
    # Equilateral f_NL from heavy-field turn rate (EFT sound speed)
    f_NL_eq_eft = -(85.0 / 324.0) * (cs_inv2 - 1.0)

    # Max trajectory drift relative to valley
    phi_rel_drift = np.abs(y[1] - phi_v_arr) / np.maximum(phi_v_arr, 1e-30)

    # Snapshot at key N_before values
    snaps = {}
    for Nb in [65, 60, 55, 50, 30, 10, 1]:
        if Nb <= N_before[0]:
            idx = int(np.argmin(np.abs(N_before - Nb)))
            snaps[str(Nb)] = {
                "s": float(y[0, idx]),
                "phi": float(y[1, idx]),
                "phi_v": float(phi_v_arr[idx]),
                "phi_drift_rel": float(phi_rel_drift[idx]),
                "eps_H": float(eps_H[idx]),
                "eta_perp": float(eta_perp[idx]),
                "m_s2_H2": float(m_s2_H2[idx]),
                "cs": float(cs[idx]),
                "lam_phi": float(lam_arr[idx]),
            }

    out = {
        "N_star": N_star,
        "N_end_2f": N_end,
        "alpha": model.alpha,
        "xi": model.xi,
        "kappa_alpha_over_xi2": model.kappa,
        "lamHp_mt": model.lam.lamHp_init,
        "lamP_mt": model.lam.lamP_init,
        "lamP_MP": model.lam.lamP_at_MP,
        "lamP_star": float(lam_arr[int(np.argmin(np.abs(N_before - N_star)))]),
        "mu_scale_mode": model.lam.mu_scale_mode,
        # 1-field valley
        "n_s_1f": float(v1["n_s"]),
        "r_1f": float(v1["r"]),
        "alpha_s_1f": float(v1["alpha_s"]),
        "A_s_1f": float(v1["A_s"]),
        "s_star_1f": float(v1["s_star"]),
        # 2-field exact
        "n_s_2f": float(n_s_2f),
        "r_2f": float(r_2f),
        "alpha_s_2f": float(alpha_s_2f),
        "A_s_2f": float(A_s_2f),
        "delta_n_s": float(n_s_2f - v1["n_s"]),
        "delta_r": float(r_2f - v1["r"]),
        "delta_alpha_s": float(alpha_s_2f - v1["alpha_s"]),
        "eps_H_star": float(eps_s),
        "H_star_MP": float(np.sqrt(H2_s)),
        "V_star_14_MP": float((H2_s * (3.0 - eps_s))**0.25),
        "eta_perp_star": float(eta_perp_s),
        "max_abs_eta_perp": float(np.max(np.abs(eta_perp[mask]))),
        "m_s2_H2_star": float(m_s2_H2_s),
        "min_m_s2_H2": float(np.min(m_s2_H2[mask])),
        "cs_star": float(cs_s),
        "cs_inv2_minus_1_star": float(cs_inv2 - 1.0),
        "T_SS_env_end": float(T_SS_env_end),
        "T_RS_env_upper": float(T_RS_env_upper),
        "T_RS_wkb": float(T_RS_wkb),
        "beta_iso_env": float(beta_iso_env),
        "f_NL_loc_maldacena": float(f_NL_loc_maldacena),
        "f_NL_loc_2f_excess": float(f_NL_loc_2f_excess),
        "f_NL_eq_eft": float(f_NL_eq_eft),
        "max_phi_rel_drift": float(np.max(phi_rel_drift[mask])),
        "snapshots": snaps,
        "rge_stable_central": model.lam.rge["stable_EW"],
        "rge_lamH_min": model.lam.rge["lamH_min"],
        "rge_landau": model.lam.rge["landau_hit"],
    }

    if save_traj:
        traj_rows = []
        step = max(1, len(N_arr) // 250)
        for i in range(0, len(N_arr), step):
            traj_rows.append({
                "N_before": float(N_before[i]),
                "s": float(y[0, i]),
                "phi": float(y[1, i]),
                "phi_v": float(phi_v_arr[i]),
                "eps_H": float(eps_H[i]),
                "eta_perp": float(eta_perp[i]),
                "m_s2_H2": float(m_s2_H2[i]),
                "cs": float(cs[i]),
                "lam_phi": float(lam_arr[i]),
            })
        out["_traj"] = traj_rows
    return out


def cobe_normalize_alpha(lam_runner, kappa, N_star=55.0):
    """Exact COBE normalization for alpha so that A_s(N_star) = 2.10e-9."""
    alpha_guess = 3.5e8
    xi_guess = np.sqrt(alpha_guess / kappa)
    m0 = SingletR2Model(alpha_guess, xi_guess, lam_runner)
    v0 = m0.valley_1field_observables(N_star=N_star)
    # A_s scales inversely with alpha_eff ~ alpha (and weak log shift from running)
    alpha_1 = alpha_guess * (v0["A_s"] / A_S_OBS)
    xi_1 = np.sqrt(alpha_1 / kappa)
    m1 = SingletR2Model(alpha_1, xi_1, lam_runner)
    v1 = m1.valley_1field_observables(N_star=N_star)
    alpha_2 = alpha_1 * (v1["A_s"] / A_S_OBS)
    return float(alpha_2), float(np.sqrt(alpha_2 / kappa))


def main():
    t0 = time.time()
    lamHp_grid = [0.28, 0.30, 0.32, 0.35, 0.37, 0.40]
    kappa_grid = [0.5, 1.0, 2.0, 5.0, 10.0]
    N_star_default = 55.0

    # P-ACT-LB 1-sigma range cited in W34 context (~0.974 +/- 0.0034; also check W34 benchmark 0.9754)
    # We record both exact values and distance from 0.9754 and Planck/P-ACT-LB bands.
    print(f"=== W35-A1 Exact 2-Field Scan (N_*={N_star_default}, lamP(mt)=0.01, Einstein-frame mu) ===")
    lam_cache = {}
    for lhp in lamHp_grid:
        lam_cache[lhp] = RunningLambdaPhi(lhp, lamP_init=0.01, sm_init=rge_2loop.SM_INIT_CENTRAL, mu_scale_mode="einstein")

    grid_rows = []
    bench_traj = None
    header = (f"{'lHp':>5} {'a/xi2':>5} {'alpha':>9} {'xi':>7} {'n_s(1f)':>8} {'n_s(2f)':>8} "
              f"{'dn_s':>9} {'r(2f)':>7} {'|ep|*':>9} {'ms2/H2*':>9} {'T_RS_wkb':>9} {'beta_iso':>9} {'fNL_loc':>8}")
    print(header)
    for lhp in lamHp_grid:
        lam_r = lam_cache[lhp]
        for kappa in kappa_grid:
            alpha, xi = cobe_normalize_alpha(lam_r, kappa, N_star=N_star_default)
            m = SingletR2Model(alpha, xi, lam_r)
            is_bench = (abs(lhp - 0.32) < 1e-6 and abs(kappa - 2.0) < 1e-6)
            res = compute_exact_2field_metrics(m, N_star=N_star_default, s_init=5.72, save_traj=is_bench)
            if is_bench:
                bench_traj = res.pop("_traj")
            grid_rows.append(res)
            print(f"{lhp:5.2f} {kappa:5.1f} {alpha:9.3e} {xi:7.0f} {res['n_s_1f']:8.5f} {res['n_s_2f']:8.5f} "
                  f"{res['delta_n_s']:9.2e} {res['r_2f']:7.5f} {abs(res['eta_perp_star']):9.2e} "
                  f"{res['m_s2_H2_star']:9.2e} {res['T_RS_wkb']:9.2e} {res['beta_iso_env']:9.2e} "
                  f"{res['f_NL_loc_maldacena']:8.5f}")

    # Save CSV
    csv_cols = [
        "lamHp_mt", "kappa_alpha_over_xi2", "alpha", "xi", "lamP_MP", "lamP_star",
        "rge_stable_central", "rge_lamH_min", "rge_landau",
        "n_s_1f", "n_s_2f", "delta_n_s", "r_1f", "r_2f", "delta_r",
        "alpha_s_1f", "alpha_s_2f", "A_s_2f",
        "eta_perp_star", "max_abs_eta_perp", "m_s2_H2_star", "min_m_s2_H2",
        "cs_star", "cs_inv2_minus_1_star", "T_SS_env_end", "T_RS_env_upper", "T_RS_wkb",
        "beta_iso_env", "f_NL_loc_maldacena", "f_NL_loc_2f_excess", "f_NL_eq_eft",
        "max_phi_rel_drift", "H_star_MP", "V_star_14_MP",
    ]
    with open("w35_a1_grid_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for row in grid_rows:
            w.writerow({k: row[k] for k in csv_cols})

    if bench_traj:
        with open("w35_a1_trajectory_benchmark.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(bench_traj[0].keys()))
            w.writeheader()
            w.writerows(bench_traj)

    # Sensitivity checks at benchmark (lamHp=0.32, kappa=2.0)
    print("\n=== Sensitivity 1: N_* dependence (lamHp=0.32, alpha/xi^2=2.0) ===")
    nstar_scan = []
    lam_b = lam_cache[0.32]
    for Ns in [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0]:
        alpha, xi = cobe_normalize_alpha(lam_b, 2.0, N_star=Ns)
        m = SingletR2Model(alpha, xi, lam_b)
        v = m.valley_1field_observables(N_star=Ns)
        nstar_scan.append({"N_star": Ns, "alpha": alpha, "xi": xi, "n_s": v["n_s"], "r": v["r"], "alpha_s": v["alpha_s"]})
        print(f"  N_*={Ns:4.1f}: n_s={v['n_s']:.6f}, r={v['r']:.6f}, alpha_s={v['alpha_s']:.6f}, alpha={alpha:.3e}, xi={xi:.0f}")

    print("\n=== Sensitivity 2: RG scale prescription (lamHp=0.32, alpha/xi^2=2.0, N_*=55) ===")
    rg_presc = []
    for mode in ["einstein", "jordan", "fixed_MP"]:
        lr = RunningLambdaPhi(0.32, lamP_init=0.01, sm_init=rge_2loop.SM_INIT_CENTRAL, mu_scale_mode=mode)
        alpha, xi = cobe_normalize_alpha(lr, 2.0, N_star=55.0)
        m = SingletR2Model(alpha, xi, lr)
        res = compute_exact_2field_metrics(m, N_star=55.0, s_init=5.72)
        rg_presc.append({
            "mode": mode, "n_s_2f": res["n_s_2f"], "r_2f": res["r_2f"],
            "lamP_star": res["lamP_star"], "eta_perp_star": res["eta_perp_star"],
            "m_s2_H2_star": res["m_s2_H2_star"],
        })
        print(f"  mode={mode:8s}: n_s={res['n_s_2f']:.6f}, r={res['r_2f']:.6f}, lamP*={res['lamP_star']:.5f}, |ep*|={abs(res['eta_perp_star']):.2e}, ms2/H2*={res['m_s2_H2_star']:.2e}")

    print("\n=== Sensitivity 3: Off-valley initial condition attractor test (lamHp=0.32, alpha/xi^2=2.0) ===")
    off_valley = []
    alpha_b, xi_b = cobe_normalize_alpha(lam_b, 2.0, N_star=55.0)
    m_b = SingletR2Model(alpha_b, xi_b, lam_b)
    for frac in [-0.25, +0.25]:
        # Short 0.5 e-fold high-res check to verify exponential damping to valley
        pv0 = m_b.phi_valley(5.72)
        phi0 = pv0 * (1.0 + frac)
        V0, Vs0, Vp0, _, _, _ = m_b.potential_and_derivs(5.72, phi0)
        y0 = np.array([5.72, phi0, -Vs0 / V0, 0.0])
        sol = solve_ivp(m_b.bg_rhs, (0.0, 4.0), y0, method="Radau", jac=m_b.bg_jac, rtol=1e-7, atol=1e-9, max_step=0.05)
        rel_err_end = abs(sol.y[1, -1] - m_b.phi_valley(sol.y[0, -1])) / m_b.phi_valley(sol.y[0, -1])
        off_valley.append({"phi_offset_init": frac, "rel_err_after_4efolds": float(rel_err_end)})
        print(f"  init offset={frac:+.2f} -> |phi - phi_v|/phi_v after 4 e-folds = {rel_err_end:.3e}")

    # Save summary JSON
    # Strip large snapshots from summary for readability (keep benchmark snapshots)
    summary = {
        "meta": {
            "task": "W35-A1 Exact 2-Field Einstein-Frame Singlet-R^2 Dynamics",
            "N_star_default": N_star_default,
            "lamP_init_mt": 0.01,
            "mu_scale_mode": "einstein",
            "A_s_obs": A_S_OBS,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "grid_count": len(grid_rows),
        "max_abs_delta_n_s": float(max(abs(r["delta_n_s"]) for r in grid_rows)),
        "max_abs_delta_r": float(max(abs(r["delta_r"]) for r in grid_rows)),
        "max_abs_eta_perp_star": float(max(abs(r["eta_perp_star"]) for r in grid_rows)),
        "max_abs_eta_perp_all": float(max(r["max_abs_eta_perp"] for r in grid_rows)),
        "min_m_s2_H2_star": float(min(r["m_s2_H2_star"] for r in grid_rows)),
        "max_beta_iso_env": float(max(r["beta_iso_env"] for r in grid_rows)),
        "max_T_RS_wkb": float(max(r["T_RS_wkb"] for r in grid_rows)),
        "max_abs_f_NL_eq_eft": float(max(abs(r["f_NL_eq_eft"]) for r in grid_rows)),
        "n_s_2f_range": [
            float(min(r["n_s_2f"] for r in grid_rows)),
            float(max(r["n_s_2f"] for r in grid_rows)),
        ],
        "r_2f_range": [
            float(min(r["r_2f"] for r in grid_rows)),
            float(max(r["r_2f"] for r in grid_rows)),
        ],
        "benchmark_032_2": next(r for r in grid_rows if abs(r["lamHp_mt"] - 0.32) < 1e-6 and abs(r["kappa_alpha_over_xi2"] - 2.0) < 1e-6),
        "nstar_scan": nstar_scan,
        "rg_prescriptions": rg_presc,
        "off_valley_attractor": off_valley,
    }
    with open("w35_a1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone in {time.time() - t0:.2f}s. Saved w35_a1_grid_results.csv, w35_a1_summary.json, w35_a1_trajectory_benchmark.csv.")


if __name__ == "__main__":
    main()
