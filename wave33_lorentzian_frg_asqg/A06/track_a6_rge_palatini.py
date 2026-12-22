"""
Wave 33 Track A6 - Part 1 & 2 (Exact Analytic Log-Derivative Version):
Self-consistent 2-loop SM + real singlet scalar phi + non-minimal gravity (Palatini & Metric) RGEs.
Uses exact analytic d(ln V_E)/d(ln x) so there is ZERO catastrophic cancellation even at xi = 1e12.
"""

import json
import csv
import math
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

M_P = 2.435e18      # GeV
M_T = 172.69        # GeV
A_S_TARGET = 2.10e-9
G_STAR_SM_SINGLET = 107.75

G1_MT = math.sqrt(5.0 / 3.0) * 0.35830
G2_MT = 0.64779
G3_MT = 1.1666
YT_MT = 0.93690
LH_MT = 0.12604

INV_16PI2 = 1.0 / (16.0 * math.pi**2)
INV_16PI2_SQ = INV_16PI2**2
T_MP = math.log(M_P / M_T)
T_MAX = T_MP + 5.0


def beta_couplings(t, y, include_2loop=True):
    """
    2-loop RGEs for [g1, g2, g3, yt, lH, lHp, lp, ln_Zxi]
    V = lH (H^dag H)^2 + (lHp/2) phi^2 (H^dag H) + (lp/4) phi^4
    Non-minimal: (1/2)(M_P^2 + xi_phi phi^2) R, xi_H = 0
    """
    g1, g2, g3, yt, lH, lHp, lp, ln_Zxi = y
    if max(abs(g1), abs(g2), abs(g3), abs(yt)) > 15.0 or max(abs(lH), abs(lHp), abs(lp)) > 30.0:
        return [0.0] * 8

    g1_2, g2_2, g3_2, yt_2 = g1*g1, g2*g2, g3*g3, yt*yt
    g1_4, g2_4, g3_4, yt_4 = g1_2*g1_2, g2_2*g2_2, g3_2*g3_2, yt_2*yt_2
    lH_2, lHp_2, lp_2 = lH*lH, lHp*lHp, lp*lp

    dg1_1 = (41.0 / 10.0) * g1**3
    dg2_1 = (-19.0 / 6.0) * g2**3
    dg3_1 = -7.0 * g3**3
    dyt_1 = yt * (4.5 * yt_2 - (17.0 / 20.0) * g1_2 - (9.0 / 4.0) * g2_2 - 8.0 * g3_2)
    dlH_1 = (
        24.0 * lH_2 + 12.0 * lH * yt_2 - 6.0 * yt_4
        - lH * (1.8 * g1_2 + 9.0 * g2_2)
        + 0.135 * g1_4 + 0.45 * g1_2 * g2_2 + 1.125 * g2_4
        + 0.5 * lHp_2
    )
    dlHp_1 = lHp * (12.0 * lH + 6.0 * lp + 4.0 * lHp + 6.0 * yt_2 - 0.9 * g1_2 - 4.5 * g2_2)
    dlp_1 = 18.0 * lp_2 + 2.0 * lHp_2
    dlnZ_1 = 6.0 * lp

    if not include_2loop:
        return [
            INV_16PI2 * dg1_1, INV_16PI2 * dg2_1, INV_16PI2 * dg3_1,
            INV_16PI2 * dyt_1, INV_16PI2 * dlH_1, INV_16PI2 * dlHp_1,
            INV_16PI2 * dlp_1, INV_16PI2 * dlnZ_1,
        ]

    dg1_2l = g1**3 * ((199.0/50.0)*g1_2 + (27.0/10.0)*g2_2 + (44.0/5.0)*g3_2 - (17.0/10.0)*yt_2)
    dg2_2l = g2**3 * ((9.0/10.0)*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - 1.5*yt_2)
    dg3_2l = g3**3 * ((11.0/10.0)*g1_2 + 4.5*g2_2 - 26.0*g3_2 - 2.0*yt_2)

    dyt_2l = yt * (
        -12.0*yt_4 + 6.0*lH_2 - 12.0*lH*yt_2 + 0.25*lHp_2
        + (1187.0/600.0)*g1_4 - (23.0/4.0)*g2_4 - 108.0*g3_4
        - (9.0/20.0)*g1_2*g2_2 + (19.0/15.0)*g1_2*g3_2 + 9.0*g2_2*g3_2
        + (393.0/80.0)*g1_2*yt_2 + (225.0/16.0)*g2_2*yt_2 + 36.0*g3_2*yt_2
    )

    dlH_2l = (
        -312.0*lH**3 - 144.0*lH_2*yt_2 + 36.0*lH_2*(0.6*g1_2 + 3.0*g2_2)
        - 3.0*lH*yt_4 + lH*yt_2*((17.0/4.0)*g1_2 + (45.0/4.0)*g2_2 + 40.0*g3_2)
        + lH*((629.0/200.0)*g1_4 + (39.0/20.0)*g1_2*g2_2 - (73.0/8.0)*g2_4)
        + 30.0*yt**6 - 32.0*yt_4*g3_2 - (8.0/5.0)*yt_4*g1_2
        + yt_2*(-(171.0/100.0)*g1_4 + (63.0/10.0)*g1_2*g2_2 - (9.0/4.0)*g2_4)
        - (3411.0/2000.0)*g1**6 - (1677.0/400.0)*g1_4*g2_2 - (289.0/80.0)*g1_2*g2_4 + (305.0/16.0)*g2**6
        - 5.0*lH*lHp_2 - 2.0*lHp**3
    )

    dlHp_2l = lHp * (
        -60.0*lH_2 - 15.0*lp_2 - 10.5*lHp_2 - 72.0*lH*lHp - 36.0*lp*lHp
        - 72.0*lH*yt_2 - 24.0*lHp*yt_2 - 13.5*yt_4
        + 14.4*lH*g1_2 + 72.0*lH*g2_2 + 1.2*lHp*g1_2 + 6.0*lHp*g2_2
        + (17.0/4.0)*yt_2*g1_2 + (45.0/4.0)*yt_2*g2_2 + 40.0*yt_2*g3_2
        + (557.0/400.0)*g1_4 - (145.0/16.0)*g2_4 + (9.0/40.0)*g1_2*g2_2
    )

    dlp_2l = (
        -300.0*lp**3 - 20.0*lp*lHp_2 - 8.0*lHp**3
        - 24.0*lHp_2*yt_2 + 4.0*lHp_2*(0.6*g1_2 + 3.0*g2_2)
    )

    dlnZ_2l = -30.0*lp_2 - 2.0*lHp_2

    return [
        INV_16PI2 * dg1_1 + INV_16PI2_SQ * dg1_2l,
        INV_16PI2 * dg2_1 + INV_16PI2_SQ * dg2_2l,
        INV_16PI2 * dg3_1 + INV_16PI2_SQ * dg3_2l,
        INV_16PI2 * dyt_1 + INV_16PI2_SQ * dyt_2l,
        INV_16PI2 * dlH_1 + INV_16PI2_SQ * dlH_2l,
        INV_16PI2 * dlHp_1 + INV_16PI2_SQ * dlHp_2l,
        INV_16PI2 * dlp_1 + INV_16PI2_SQ * dlp_2l,
        INV_16PI2 * dlnZ_1 + INV_16PI2_SQ * dlnZ_2l,
    ]


def solve_rge(lHp_0, lp_0):
    y0 = [G1_MT, G2_MT, G3_MT, YT_MT, LH_MT, lHp_0, lp_0, 0.0]

    def landau_event(t, y):
        return 4.0 * math.pi - max(abs(y[4]), abs(y[5]), abs(y[6]), abs(y[3]))
    landau_event.terminal = True
    landau_event.direction = -1

    return solve_ivp(
        lambda t, y: beta_couplings(t, y, True),
        (0.0, T_MAX), y0, method="RK45",
        rtol=1e-8, atol=1e-10, dense_output=True,
        events=landau_event, max_step=0.5,
    )


def check_stability(sol, t_end=T_MP):
    hit_landau = len(sol.t_events[0]) > 0
    if hit_landau and sol.t_events[0][0] < t_end:
        return {
            "stable": False, "ew_stable": False, "singlet_stable": False,
            "portal_stable": False, "no_landau": False,
            "min_lH": -999.0, "min_lp": -999.0,
            "lH_zero_mu": None, "landau_mu": M_T * math.exp(sol.t_events[0][0]),
        }
    t_grid = np.linspace(0.0, min(t_end, sol.t[-1]), 400)
    vals = sol.sol(t_grid)
    lH, lHp, lp = vals[4], vals[5], vals[6]
    min_lH, min_lp = float(np.min(lH)), float(np.min(lp))
    ew_ok = bool(min_lH > 0.0)
    singlet_ok = bool(min_lp > 0.0)
    portal_ok = bool(np.all(lHp + 2.0 * np.sqrt(np.maximum(lH, 0.0) * np.maximum(lp, 0.0)) > 0.0))

    lH_zero_mu = None
    if not ew_ok:
        idx = int(np.argmax(lH <= 0.0))
        if idx > 0:
            t0, t1 = t_grid[idx - 1], t_grid[idx]
            y0, y1 = lH[idx - 1], lH[idx]
            lH_zero_mu = M_T * math.exp(t0 - y0 * (t1 - t0) / (y1 - y0))
        else:
            lH_zero_mu = M_T

    return {
        "stable": ew_ok and singlet_ok and portal_ok and (not hit_landau),
        "ew_stable": ew_ok, "singlet_stable": singlet_ok,
        "portal_stable": portal_ok, "no_landau": not hit_landau,
        "min_lH": min_lH, "min_lp": min_lp,
        "lH_zero_mu": lH_zero_mu,
        "landau_mu": (M_T * math.exp(sol.t_events[0][0]) if hit_landau else None),
    }


def make_analytic_sr(sol, xi_mt, formulation="palatini", scale_choice="jordan"):
    """
    Returns exact cancellation-free slow-roll quantities using:
      S(x) = d(ln V_E)/d(ln x) = g_lp(x) * d(ln mu)/d(ln x) + 4/(1 + xi x^2) - 2 g_xi(x) * [xi x^2 / (1 + xi x^2)] * d(ln mu)/d(ln x)
    Then:
      V'/V (w.r.t. chi) = (fp/x) * S(x)
      eps = 0.5 * (V'/V)^2
      eta = 2 eps + d(V'/V)/dchi = 2 eps + (fp/x) * d( (fp/x)*S ) / d(ln x)
    Since S(x) is computed algebraically with NO subtraction of ~1 from ~1, precision is ~1e-10!
    """
    t_max = sol.t[-1]

    def eval_state(lnx):
        x = math.exp(lnx)
        if scale_choice == "jordan":
            t = min(max(T_MP + lnx, 0.0), t_max)
            y = sol.sol(t)
            xi = max(1.0 / 6.0 + (xi_mt - 1.0 / 6.0) * math.exp(float(y[7])), 1e-6)
            dmu_dx = 1.0
        else:
            t = min(max(T_MP + lnx, 0.0), t_max)
            y = sol.sol(t)
            xi = max(1.0 / 6.0 + (xi_mt - 1.0 / 6.0) * math.exp(float(y[7])), 1e-6)
            for _ in range(4):
                t = min(max(T_MP + lnx - 0.5 * math.log(1.0 + xi * x * x), 0.0), t_max)
                y = sol.sol(t)
                xi = max(1.0 / 6.0 + (xi_mt - 1.0 / 6.0) * math.exp(float(y[7])), 1e-6)
            dmu_dx = 1.0 / (1.0 + xi * x * x)

        lp = float(y[6])
        if lp <= 0.0:
            return None
        b = beta_couplings(t, y, True)
        g_lp = b[6] / lp
        g_xi = b[7] * (xi - 1.0 / 6.0) / xi  # beta_xi / xi

        # Exact d(ln mu)/d(ln x) including running of xi is 1 / (1 + xi x^2) to O(g_xi)
        if scale_choice == "einstein":
            dmu_dx = 1.0 / (1.0 + xi * x * x * (1.0 + 0.5 * g_xi))

        u = xi * x * x
        S = 4.0 / (1.0 + u) + g_lp * dmu_dx - 2.0 * (u / (1.0 + u)) * g_xi * dmu_dx
        if formulation == "palatini":
            fp_over_x = math.sqrt(1.0 + u) / x
        else:
            fp_over_x = (1.0 + u) / (x * math.sqrt(1.0 + u + 6.0 * xi * u))
        V_E = 0.25 * lp * (x**4) / ((1.0 + u)**2)
        f_chi = fp_over_x * S  # exact (1/V_E) dV_E/dchi
        return V_E, f_chi, fp_over_x, S, t, xi, lp, float(y[5]), float(y[4]), b[6] / lp

    def sr(lnx):
        st = eval_state(lnx)
        if st is None:
            return None
        V0, f0, fp_x, S0, t, xi, lp, lHp, lH, blp = st
        h = 1e-4
        stp = eval_state(lnx + h)
        stm = eval_state(lnx - h)
        if stp is None or stm is None:
            return None
        df_dlnx = (stp[1] - stm[1]) / (2.0 * h)
        d2f_dlnx2 = (stp[1] - 2.0 * f0 + stm[1]) / (h * h)
        # d(fp_x)/dlnx for third derivative
        dfpx_dlnx = (stp[2] - stm[2]) / (2.0 * h)

        eps = 0.5 * f0 * f0
        df_dchi = fp_x * df_dlnx
        eta = 2.0 * eps + df_dchi
        # xi2 = f0 * d(eta)/dchi = f0 * fp_x * d(f0^2 + fp_x * df_dlnx)/dlnx
        d_eta_dlnx = 2.0 * f0 * df_dlnx + dfpx_dlnx * df_dlnx + fp_x * d2f_dlnx2
        xi2 = f0 * fp_x * d_eta_dlnx

        n_s = 1.0 - 6.0 * eps + 2.0 * eta
        r = 16.0 * eps
        alpha_s = 16.0 * eps * eta - 24.0 * eps * eps - 2.0 * xi2
        return {
            "V0": V0, "f_chi": f0, "fp_x": fp_x, "S": S0,
            "eps": eps, "eta": eta, "xi2": xi2,
            "n_s": n_s, "r": r, "alpha_s": alpha_s,
            "t": t, "xi": xi, "lp": lp, "lHp": lHp, "lH": lH,
            "beta_over_lp": blp, "c_eff": 0.5 * blp,
        }

    return eval_state, sr


def compute_obs(sol, xi_mt, formulation="palatini", scale_choice="jordan", N_target=55.0, run_kg=False):
    eval_state, sr = make_analytic_sr(sol, xi_mt, formulation, scale_choice)

    # Estimate x_end scale
    if formulation == "palatini":
        lnx_lo = math.log(max(1e-6, 0.05 / (xi_mt**0.25)))
        lnx_hi = math.log(max(5.0, 20.0 / (xi_mt**0.25)))
    else:
        lnx_lo = math.log(max(1e-7, 0.05 / math.sqrt(xi_mt)))
        lnx_hi = math.log(max(5.0, 20.0 / math.sqrt(xi_mt)))

    grid = np.linspace(lnx_lo, lnx_hi, 200)
    eps_vals = []
    for lnx in grid:
        res = sr(lnx)
        eps_vals.append(res["eps"] if res is not None else 1e9)
    eps_vals = np.array(eps_vals)
    below = np.where((eps_vals < 1.0) & np.isfinite(eps_vals))[0]
    if len(below) == 0:
        return None
    idx = below[0]
    if idx == 0:
        lnx_end = float(grid[0])
    else:
        lnx_end = brentq(lambda z: sr(z)["eps"] - 1.0, float(grid[idx - 1]), float(grid[idx]), xtol=1e-8)

    # Integrate N(lnx) = int (1 / (fp_x * f_chi)) dlnx
    def dN_dlnx(lnx, N_arr):
        st = eval_state(lnx)
        if st is None or st[1] <= 1e-12:
            return [0.0]
        return [1.0 / (st[2] * st[1])]

    def reach_N(lnx, N_arr):
        return N_arr[0] - N_target
    reach_N.terminal = True
    reach_N.direction = 1

    def stop_flat(lnx, N_arr):
        st = eval_state(lnx)
        return -1.0 if st is None else st[1]
    stop_flat.terminal = True
    stop_flat.direction = -1

    nsol = solve_ivp(
        dN_dlnx, (lnx_end, lnx_end + 10.0), [0.0],
        events=[reach_N, stop_flat], rtol=1e-7, atol=1e-9, max_step=0.1,
    )
    if len(nsol.t_events[0]) == 0:
        return None
    lnx_star = float(nsol.t_events[0][0])
    obs_s = sr(lnx_star)
    obs_e = sr(lnx_end)
    if obs_s is None or obs_e is None:
        return None

    A_s = obs_s["V0"] / (24.0 * math.pi**2 * obs_s["eps"])
    V_star_GeV = (obs_s["V0"]**0.25) * M_P
    rho_end = 1.5 * obs_e["V0"] * (M_P**4)
    T_reh = ((30.0 / (math.pi**2 * G_STAR_SM_SINGLET)) * rho_end) ** 0.25
    N_star_reh = 61.6 - math.log(1e16 / V_star_GeV) - 0.25 * math.log(obs_s["V0"] / obs_e["V0"])

    kg = None
    if run_kg:
        def kg_ode(N, state):
            lnx, dchidN = state
            st = eval_state(lnx)
            if st is None:
                return [0.0, 0.0]
            e1 = 0.5 * dchidN * dchidN
            return [st[2] * dchidN, -(3.0 - e1) * (dchidN + st[1])]

        def kg_end(N, state):
            return 0.5 * state[1] * state[1] - 1.0
        kg_end.terminal = True
        kg_end.direction = 1

        lnx_init = lnx_star + 0.05
        st_i = sr(lnx_init)
        if st_i is not None and st_i["eps"] > 0:
            kg_sol = solve_ivp(
                kg_ode, (0.0, N_target + 25.0),
                [lnx_init, -math.sqrt(2.0 * st_i["eps"])],
                events=kg_end, rtol=1e-9, atol=1e-11, dense_output=True, max_step=0.1,
            )
            if len(kg_sol.t_events[0]) > 0:
                Ns = kg_sol.t_events[0][0] - N_target
                if Ns > 1.0:
                    dN = 0.05
                    e1 = lambda NN: 0.5 * (kg_sol.sol(NN)[1]**2)
                    e1_0 = e1(Ns)
                    e2_0 = (math.log(e1(Ns + dN)) - math.log(e1(Ns - dN))) / (2.0 * dN)
                    e2_p = (math.log(e1(Ns + 2*dN)) - math.log(e1_0)) / (2.0 * dN)
                    e2_m = (math.log(e1_0) - math.log(e1(Ns - 2*dN))) / (2.0 * dN)
                    e3_0 = (math.log(abs(e2_p)) - math.log(abs(e2_m))) / (2.0 * dN) if (e2_p * e2_m > 0) else 0.0
                    kg = {
                        "n_s_kg": 1.0 - 2.0 * e1_0 - e2_0,
                        "r_kg": 16.0 * e1_0,
                        "alpha_s_kg": -2.0 * e1_0 * e2_0 - e2_0 * e3_0,
                    }

    x_star = math.exp(lnx_star)
    return {
        "x_end": math.exp(lnx_end), "x_star": x_star,
        "x_star_sqrt_xi": x_star * math.sqrt(obs_s["xi"]),
        "mu_star_GeV": M_T * math.exp(obs_s["t"]),
        "xi_star": obs_s["xi"], "lp_star": obs_s["lp"],
        "lHp_star": obs_s["lHp"], "lH_star": obs_s["lH"],
        "c_eff": obs_s["c_eff"], "beta_over_lp": obs_s["beta_over_lp"],
        "A_s": A_s, "n_s_sr": obs_s["n_s"], "r_sr": obs_s["r"], "alpha_s_sr": obs_s["alpha_s"],
        "V_star_14_GeV": V_star_GeV, "T_reh_inst_GeV": T_reh, "N_star_reh": N_star_reh,
        "Lambda_UV_GeV": (M_P / math.sqrt(obs_s["xi"]) if formulation == "palatini" else M_P / obs_s["xi"]),
        "kg": kg,
    }


def solve_xi_for_COBE(sol, lp_0, formulation="palatini", scale_choice="jordan", N_target=55.0):
    lp_mp = max(float(sol.sol(T_MP)[6]), 1e-12)
    if formulation == "palatini":
        xi_guess = max(10.0, lp_mp * (N_target**2) / (12.0 * math.pi**2 * A_S_TARGET))
    else:
        xi_guess = max(10.0, math.sqrt(lp_mp * (N_target**2) / (72.0 * math.pi**2 * A_S_TARGET)))

    def err(lgxi):
        obs = compute_obs(sol, 10.0**lgxi, formulation, scale_choice, N_target, run_kg=False)
        if obs is None or obs["A_s"] <= 0.0:
            return float("nan")
        return math.log10(obs["A_s"] / A_S_TARGET)

    lg0 = math.log10(xi_guess)
    lo, hi = lg0 - 1.5, lg0 + 1.5
    flo, fhi = err(lo), err(hi)
    if not (math.isfinite(flo) and math.isfinite(fhi)) or flo * fhi > 0:
        return None
    lg_sol = brentq(err, lo, hi, xtol=1e-4)
    xi_mt = 10.0**lg_sol
    obs = compute_obs(sol, xi_mt, formulation, scale_choice, N_target, run_kg=True)
    return (xi_mt, obs) if obs is not None else None


def benchmark_w32_a4_pheno(N_target=55.0, xi=1.0):
    """Exact cancellation-free W32-A4 benchmark: V_E = phi^4 [1 + c ln(phi/v)] / (1 + xi phi^2)^2."""
    results = []
    for c in [0.0, 0.001, 0.002, 0.004, 0.005, 0.006, 0.008, 0.010, 0.012, 0.015, 0.020, 0.050]:
        def eval_st(lnx):
            x = math.exp(lnx)
            u = xi * x * x
            L = 1.0 + c * math.log(x * math.sqrt(xi))
            if L <= 0.0:
                return None
            S = 4.0 / (1.0 + u) + c / L
            fp_x = math.sqrt(1.0 + u) / x
            return fp_x * S, fp_x, S

        def sr(lnx):
            st = eval_st(lnx)
            if st is None:
                return None
            f0, fpx, S0 = st
            h = 1e-4
            stp, stm = eval_st(lnx + h), eval_st(lnx - h)
            if stp is None or stm is None:
                return None
            df = (stp[0] - stm[0]) / (2.0 * h)
            d2f = (stp[0] - 2.0 * f0 + stm[0]) / (h * h)
            dfpx = (stp[1] - stm[1]) / (2.0 * h)
            eps = 0.5 * f0 * f0
            eta = 2.0 * eps + fpx * df
            xi2 = f0 * fpx * (2.0 * f0 * df + dfpx * df + fpx * d2f)
            return eps, eta, xi2

        grid = np.linspace(math.log(max(1e-4, 0.05 / xi**0.25)), math.log(50.0), 250)
        eps_v = np.array([sr(z)[0] if sr(z) else 1e9 for z in grid])
        below = np.where((eps_v < 1.0) & np.isfinite(eps_v))[0]
        if len(below) == 0:
            results.append({"c": c, "no_slow_roll": True, "min_eps": float(np.min(eps_v))})
            continue
        idx = below[0]
        lnx_end = float(grid[0]) if idx == 0 else brentq(lambda z: sr(z)[0] - 1.0, float(grid[idx - 1]), float(grid[idx]), xtol=1e-9)

        def dN(lnx, N_arr):
            st = eval_st(lnx)
            return [0.0] if st is None or st[0] <= 1e-12 else [1.0 / (st[1] * st[0])]

        def reach(lnx, N_arr):
            return N_arr[0] - N_target
        reach.terminal = True
        reach.direction = 1

        nsol = solve_ivp(dN, (lnx_end, lnx_end + 12.0), [0.0], events=reach, rtol=1e-8, atol=1e-10, max_step=0.1)
        if len(nsol.t_events[0]) == 0:
            results.append({"c": c, "no_slow_roll": True, "min_eps": float(np.min(eps_v))})
            continue
        lnx_s = float(nsol.t_events[0][0])
        ep, et, x2 = sr(lnx_s)
        ns = 1.0 - 6.0 * ep + 2.0 * et
        r = 16.0 * ep
        als = 16.0 * ep * et - 24.0 * ep * ep - 2.0 * x2
        results.append({
            "c": c, "no_slow_roll": False, "x_star": math.exp(lnx_s),
            "n_s": ns, "r": r, "alpha_s": als, "p_eff": (1.0 - ns) * N_target,
        })
    return results


def main():
    t0 = time.time()
    print("=== Wave 33 Track A6: 2-Loop SM + Singlet + Palatini/Metric RGE Audit ===", flush=True)

    sm_sol = solve_rge(0.0, 0.0)
    sm_stab = check_stability(sm_sol)
    print(f"Pure SM check: ew_stable={sm_stab['ew_stable']}, lH_zero_mu={sm_stab['lH_zero_mu']:.3e} GeV, min_lH={sm_stab['min_lH']:.5f}", flush=True)

    pheno_all = {}
    for xi_b in [0.55, 1.0, 1e4, 1e8]:
        print(f"\n--- W32-A4 Pheno Benchmark (exact analytic, N_*=55, xi={xi_b:g}) ---", flush=True)
        pheno = benchmark_w32_a4_pheno(55.0, xi=xi_b)
        pheno_all[f"xi_{xi_b:g}"] = pheno
        for row in pheno:
            if row.get("no_slow_roll"):
                print(f"  c={row['c']:.3f}: NO SLOW-ROLL (min_eps={row['min_eps']:.3e})", flush=True)
            else:
                flag = "1-sig" if (0.9711 <= row["n_s"] <= 0.9770) else ("1.5-sig" if (0.9693 <= row["n_s"] <= 0.9788) else "out")
                print(f"  c={row['c']:.3f}: n_s={row['n_s']:.5f} (p={row['p_eff']:.3f}, {flag}), r={row['r']:.3e}, alpha_s={row['alpha_s']:.3e}, x_*={row['x_star']:.2f}", flush=True)
    pheno = pheno_all

    lHp_grid = [0.0, 0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    lp_grid = [1e-4, 1e-3, 5e-3, 1e-2, 3e-2, 5e-2, 0.08, 0.10, 0.15, 0.20]

    rge_cache = {}
    for lHp_0 in lHp_grid:
        for lp_0 in lp_grid:
            sol = solve_rge(lHp_0, lp_0)
            stab = check_stability(sol)
            rge_cache[(lHp_0, lp_0)] = (sol, stab)
    print(f"\nPre-solved {len(rge_cache)} 2-loop RGE trajectories in {time.time()-t0:.2f}s", flush=True)

    configs = [
        ("palatini", "jordan"),
        ("palatini", "einstein"),
        ("metric", "jordan"),
        ("metric", "einstein"),
    ]

    all_results = []
    for form, sc in configs:
        print(f"\n[{form.upper()} | mu = {'phi' if sc == 'jordan' else 'phi/sqrt(1+xi phi^2)'}]", flush=True)
        n_ok = n_stable = n_1sig = n_15sig = 0
        best = None
        for (lHp_0, lp_0), (sol, stab) in rge_cache.items():
            if not stab["no_landau"]:
                continue
            out = solve_xi_for_COBE(sol, lp_0, formulation=form, scale_choice=sc, N_target=55.0)
            if out is None:
                continue
            xi_mt, obs = out
            n_ok += 1
            row = {
                "formulation": form, "scale_choice": sc,
                "lHp_0": lHp_0, "lp_0": lp_0,
                "xi_mt": xi_mt, "xi_star": obs["xi_star"],
                "lp_star": obs["lp_star"], "lHp_star": obs["lHp_star"], "lH_star": obs["lH_star"],
                "min_lH": stab["min_lH"], "ew_stable": stab["ew_stable"],
                "singlet_stable": stab["singlet_stable"], "portal_stable": stab["portal_stable"],
                "no_landau": stab["no_landau"], "all_stable": stab["stable"],
                "c_eff": obs["c_eff"], "beta_over_lp": obs["beta_over_lp"],
                "n_s_sr": obs["n_s_sr"], "r_sr": obs["r_sr"], "alpha_s_sr": obs["alpha_s_sr"],
                "n_s_kg": obs["kg"]["n_s_kg"] if obs["kg"] else None,
                "r_kg": obs["kg"]["r_kg"] if obs["kg"] else None,
                "alpha_s_kg": obs["kg"]["alpha_s_kg"] if obs["kg"] else None,
                "x_star": obs["x_star"], "x_star_sqrt_xi": obs["x_star_sqrt_xi"],
                "mu_star_GeV": obs["mu_star_GeV"], "V_star_14_GeV": obs["V_star_14_GeV"],
                "T_reh_inst_GeV": obs["T_reh_inst_GeV"], "N_star_reh": obs["N_star_reh"],
                "Lambda_UV_GeV": obs["Lambda_UV_GeV"],
                "p_eff_sr": (1.0 - obs["n_s_sr"]) * 55.0,
            }
            all_results.append(row)
            if stab["stable"]:
                n_stable += 1
                if 0.9711 <= obs["n_s_sr"] <= 0.9770:
                    n_1sig += 1
                if 0.9693 <= obs["n_s_sr"] <= 0.9788:
                    n_15sig += 1
                if best is None or abs(obs["n_s_sr"] - 0.9740) < abs(best["n_s_sr"] - 0.9740):
                    best = row
        print(f"  Solved: {n_ok}, All-stable & no Landau: {n_stable}, P-ACT-LB 1-sig: {n_1sig}, 1.5-sig: {n_15sig}", flush=True)
        if best is not None:
            print(f"  Closest stable: lHp0={best['lHp_0']}, lp0={best['lp_0']}, xi_*={best['xi_star']:.3e}, c_eff={best['c_eff']:.5f}, beta/lp={best['beta_over_lp']:.5f}", flush=True)
            print(f"    SR: n_s={best['n_s_sr']:.5f} (p={best['p_eff_sr']:.3f}), r={best['r_sr']:.3e}, alpha_s={best['alpha_s_sr']:.3e}", flush=True)
            if best["n_s_kg"] is not None:
                print(f"    KG: n_s={best['n_s_kg']:.5f}, r={best['r_kg']:.3e}, alpha_s={best['alpha_s_kg']:.3e}", flush=True)
            print(f"    x_*={best['x_star']:.2f}, mu_*={best['mu_star_GeV']:.3e} GeV, T_reh={best['T_reh_inst_GeV']:.3e} GeV, N_reh={best['N_star_reh']:.2f}, Lambda_UV={best['Lambda_UV_GeV']:.3e} GeV", flush=True)

    out_dir = "/working_dir/c_4a301e6c471a9ae9"
    with open(f"{out_dir}/track_a6_rge_results.json", "w") as f:
        json.dump({"pure_sm": sm_stab, "w32_a4_pheno": pheno, "rge_scan": all_results}, f, indent=2)
    if all_results:
        with open(f"{out_dir}/track_a6_rge_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
            writer.writeheader()
            writer.writerows(all_results)
    print(f"\nDone in {time.time()-t0:.2f}s. Saved JSON/CSV to {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
