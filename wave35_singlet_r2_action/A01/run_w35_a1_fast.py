"""
Fast, exact W35-A1 2-Field Einstein-Frame Parameter Scan & Observables Pipeline.
Eliminates brentq/CubicSpline overhead inside ODE loops for ~100x speedup while
preserving exact 2-field dynamics, exact analytical Jacobian, and 2-loop RG running.
"""
import csv
import json
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

import rge_2loop

GAMMA = np.sqrt(2.0 / 3.0)
R_FS = -0.5 * GAMMA**2  # -1/3
A_S_OBS = 2.10e-9


class FastRunningLambda:
    """Fast piecewise-cubic (pre-extracted coefficients) evaluator for 2-loop lambda_phi(ln(mu/MP))."""

    def __init__(self, lamHp_init, lamP_init=0.01, sm_init=None,
                 mu_scale_mode="einstein", include_2loop=True):
        self.lamHp_init = lamHp_init
        self.lamP_init = lamP_init
        self.mu_scale_mode = mu_scale_mode
        res = rge_2loop.solve_rge(
            lamHp_init, lamP_init=lamP_init, sm_init=sm_init,
            include_2loop=include_2loop, mu_max=rge_2loop.MP_GEV * 10.0, n_pts=400
        )
        self.rge = res
        ln_mu = np.log(res["mu"] / rge_2loop.MP_GEV)
        self.ln_min = float(ln_mu[0])
        self.ln_max = float(ln_mu[-1])
        self.n_seg = len(ln_mu) - 1
        self.dx = float(ln_mu[1] - ln_mu[0])
        cs = CubicSpline(ln_mu, res["lamP"], bc_type="natural")
        # Extract coefficients c[k, i] for k=0..3 (cubic, quad, lin, const)
        self.c0 = cs.c[0].copy()
        self.c1 = cs.c[1].copy()
        self.c2 = cs.c[2].copy()
        self.c3 = cs.c[3].copy()
        self.lamP_at_MP = float(cs(0.0))

    def eval_and_derivs(self, s, phi):
        if self.mu_scale_mode == "fixed_MP":
            return self.lamP_at_MP, 0.0, 0.0
        abs_phi = abs(phi)
        if abs_phi < 1e-16:
            abs_phi = 1e-16
        if self.mu_scale_mode == "einstein":
            u = np.log(abs_phi) - 0.5 * GAMMA * s
        else:
            u = np.log(abs_phi)
        if u <= self.ln_min:
            return float(self.c3[0]), 0.0, 0.0
        if u >= self.ln_max:
            t = self.dx
            return float(((self.c0[-1] * t + self.c1[-1]) * t + self.c2[-1]) * t + self.c3[-1]), 0.0, 0.0
        pos = (u - self.ln_min) / self.dx
        i = int(pos)
        if i >= self.n_seg:
            i = self.n_seg - 1
        t = (u - self.ln_min) - i * self.dx
        a, b, c, d = self.c0[i], self.c1[i], self.c2[i], self.c3[i]
        lam = ((a * t + b) * t + c) * t + d
        d1 = (3.0 * a * t + 2.0 * b) * t + c
        d2 = 6.0 * a * t + 2.0 * b
        return lam, d1, d2


class FastSingletR2:
    def __init__(self, alpha, xi, lam_runner):
        self.alpha = float(alpha)
        self.xi = float(xi)
        self.kappa = self.alpha / (self.xi * self.xi)
        self.lam = lam_runner
        self._c = 1.0 / (8.0 * self.alpha)

    def pot_derivs(self, s, phi):
        g = GAMMA
        eg = np.exp(g * s)
        em2g = np.exp(-2.0 * g * s)
        c = self._c
        lam, dl, d2l = self.lam.eval_and_derivs(s, phi)

        mode = self.lam.mu_scale_mode
        if mode == "einstein":
            us = -0.5 * g
            up = 1.0 / phi if abs(phi) > 1e-16 else 0.0
            upp = -up * up
        elif mode == "jordan":
            us = 0.0
            up = 1.0 / phi if abs(phi) > 1e-16 else 0.0
            upp = -up * up
        else:
            us = up = upp = 0.0

        lam_s = dl * us
        lam_p = dl * up
        lam_ss = d2l * us * us
        lam_sp = d2l * us * up
        lam_pp = d2l * up * up + dl * upp

        p2 = phi * phi
        p3 = p2 * phi
        p4 = p2 * p2
        D = eg - 1.0 - self.xi * p2

        F = 0.25 * lam * p4 + c * D * D
        Fs = 0.25 * lam_s * p4 + 2.0 * c * D * g * eg
        Fp = 0.25 * lam_p * p4 + lam * p3 - 4.0 * c * D * self.xi * phi

        Fss = 0.25 * lam_ss * p4 + 2.0 * c * g * g * eg * (2.0 * eg - 1.0 - self.xi * p2)
        Fsp = 0.25 * lam_sp * p4 + lam_s * p3 - 4.0 * c * self.xi * phi * g * eg
        Fpp = (
            0.25 * lam_pp * p4 + 2.0 * lam_p * p3 + 3.0 * lam * p2
            + 8.0 * c * self.xi * self.xi * p2 - 4.0 * c * self.xi * D
        )

        V = em2g * F
        Vs = em2g * (Fs - 2.0 * g * F)
        Vp = em2g * Fp
        Vss = em2g * (Fss - 4.0 * g * Fs + 4.0 * g * g * F)
        Vsp = em2g * (Fsp - 2.0 * g * Fp)
        Vpp = em2g * Fpp
        return V, Vs, Vp, Vss, Vsp, Vpp

    def phi_valley(self, s):
        eg = np.exp(GAMMA * s)
        if eg <= 1.0:
            return 0.0
        lp0 = max(self.lam.lamP_at_MP, 1e-6)
        p_est = np.sqrt(self.xi * (eg - 1.0) / (2.0 * self.alpha * lp0 + self.xi * self.xi))
        def f(p):
            return self.pot_derivs(s, p)[2]
        lo, hi = 0.3 * p_est, 1.8 * p_est
        if f(lo) * f(hi) < 0:
            return float(brentq(f, lo, hi, xtol=1e-13, rtol=1e-11))
        return float(p_est)

    def build_valley_spline(self, s_max=6.0, n_pts=120):
        s_grid = np.linspace(0.05, s_max, n_pts)
        pv_grid = np.array([self.phi_valley(s) for s in s_grid])
        V_grid = np.zeros(n_pts)
        Vs_grid = np.zeros(n_pts)
        for i in range(n_pts):
            V, Vs, _, _, _, _ = self.pot_derivs(s_grid[i], pv_grid[i])
            V_grid[i] = V
            Vs_grid[i] = Vs
        self._pv_spl = CubicSpline(s_grid, pv_grid)
        self._V1_spl = CubicSpline(s_grid, V_grid)
        self._Vs1_spl = CubicSpline(s_grid, Vs_grid)

    def valley_1field_fast(self, N_star=55.0):
        self.build_valley_spline(s_max=6.2, n_pts=120)
        def rhs1(N, y):
            s, sp = y
            if s < 0.05:
                return np.array([sp, -3.0 * sp])
            V = float(self._V1_spl(s))
            Vs = float(self._Vs1_spl(s))
            eps = 0.5 * sp * sp
            return np.array([sp, -(3.0 - eps) * (sp + Vs / V)])

        s0 = 6.0
        y0 = np.array([s0, -float(self._Vs1_spl(s0)) / float(self._V1_spl(s0))])
        def end_ev(N, y):
            return 1.0 - 0.5 * y[1] * y[1]
        end_ev.terminal = True
        end_ev.direction = -1
        sol = solve_ivp(rhs1, (0.0, 140.0), y0, method="DOP853",
                        rtol=1e-10, atol=1e-12, events=end_ev, max_step=0.1)
        N_end = float(sol.t[-1])
        N_s = N_end - N_star
        spl_s = CubicSpline(sol.t, sol.y[0])
        spl_sp = CubicSpline(sol.t, sol.y[1])
        s_s = float(spl_s(N_s))
        sp_s = float(spl_sp(N_s))
        eps_s = 0.5 * sp_s * sp_s
        V_s = float(self._V1_spl(s_s))
        H2_s = V_s / (3.0 - eps_s)
        A_s = H2_s / (8.0 * np.pi**2 * eps_s)

        dN = 0.05
        e_vals = [0.5 * float(spl_sp(N_s + j * dN))**2 for j in (-2, -1, 0, 1, 2)]
        lne = np.log(e_vals)
        eps2 = (-lne[4] + 8 * lne[3] - 8 * lne[1] + lne[0]) / (12 * dN)
        def e2(Nv):
            return (np.log(0.5 * float(spl_sp(Nv + dN))**2) - np.log(0.5 * float(spl_sp(Nv - dN))**2)) / (2 * dN)
        eps3 = (np.log(e2(N_s + dN)) - np.log(e2(N_s - dN))) / (2 * dN)
        return dict(
            N_star=N_star, s_star=s_s, A_s=A_s,
            eps_H=eps_s, eps2=eps2, eps3=eps3,
            n_s=1.0 - 2.0 * eps_s - eps2,
            r=16.0 * eps_s,
            alpha_s=-2.0 * eps_s * eps2 - eps2 * eps3,
            H_star=np.sqrt(H2_s),
            V_star=V_s,
        )

    def bg_rhs(self, N, y):
        s, phi, sp, pp = y
        g = GAMMA
        eg = np.exp(g * s)
        emg = np.exp(-g * s)
        V, Vs, Vp, _, _, _ = self.pot_derivs(s, phi)
        eps = 0.5 * (sp * sp + emg * pp * pp)
        c3 = 3.0 - eps
        return np.array([
            sp, pp,
            -0.5 * g * emg * pp * pp - c3 * (sp + Vs / V),
            g * sp * pp - c3 * (pp + eg * Vp / V),
        ])

    def bg_jac(self, N, y):
        s, phi, sp, pp = y
        g = GAMMA
        eg = np.exp(g * s)
        emg = np.exp(-g * s)
        V, Vs, Vp, Vss, Vsp, Vpp = self.pot_derivs(s, phi)
        invV = 1.0 / V
        invV2 = invV * invV
        eps = 0.5 * (sp * sp + emg * pp * pp)
        c3 = 3.0 - eps
        deps_ds = -0.5 * g * emg * pp * pp
        deps_dsp = sp
        deps_dpp = emg * pp
        A = sp + Vs * invV
        B = pp + eg * Vp * invV
        dA_ds = (Vss * V - Vs * Vs) * invV2
        dA_dp = (Vsp * V - Vs * Vp) * invV2
        dB_ds = eg * (g * Vp * V + Vsp * V - Vp * Vs) * invV2
        dB_dp = eg * (Vpp * V - Vp * Vp) * invV2
        J = np.zeros((4, 4))
        J[0, 2] = 1.0
        J[1, 3] = 1.0
        J[2, 0] = 0.5 * g * g * emg * pp * pp + deps_ds * A - c3 * dA_ds
        J[2, 1] = -c3 * dA_dp
        J[2, 2] = deps_dsp * A - c3
        J[2, 3] = -g * emg * pp + deps_dpp * A
        J[3, 0] = deps_ds * B - c3 * dB_ds
        J[3, 1] = -c3 * dB_dp
        J[3, 2] = g * pp + deps_dsp * B
        J[3, 3] = g * sp + deps_dpp * B - c3
        return J

    def cov_quantities(self, s, phi, sp, pp):
        g = GAMMA
        eg = np.exp(g * s)
        emg = np.exp(-g * s)
        ehg = np.exp(0.5 * g * s)
        emhg = np.exp(-0.5 * g * s)
        V, Vs, Vp, Vss, Vsp, Vpp = self.pot_derivs(s, phi)
        eps_H = 0.5 * (sp * sp + emg * pp * pp)
        H2 = V / (3.0 - eps_H)
        sigma_p = np.sqrt(max(2.0 * eps_H, 1e-30))
        Ts, Tp = sp / sigma_p, pp / sigma_p
        Ns, Np = -emhg * Tp, ehg * Ts
        V_cov_ss = Vss
        V_cov_sp = Vsp + 0.5 * g * Vp
        V_cov_pp = Vpp - 0.5 * g * emg * Vs
        V_N = Ns * Vs + Np * Vp
        V_NN = Ns * Ns * V_cov_ss + 2.0 * Ns * Np * V_cov_sp + Np * Np * V_cov_pp
        eta_perp = -V_N / (H2 * sigma_p)
        m_s2_H2 = V_NN / H2 - eta_perp * eta_perp + eps_H * R_FS
        cs = 1.0 / np.sqrt(1.0 + 4.0 * eta_perp * eta_perp / m_s2_H2) if m_s2_H2 > 0 else float("nan")
        return eps_H, H2, eta_perp, m_s2_H2, cs


def cobe_normalize(lam_r, kappa, N_star=55.0):
    a = 3.5e8
    for _ in range(2):
        m = FastSingletR2(a, np.sqrt(a / kappa), lam_r)
        v = m.valley_1field_fast(N_star=N_star)
        a = a * (v["A_s"] / A_S_OBS)
    return float(a), float(np.sqrt(a / kappa))


def run_point(lam_r, kappa, N_star=55.0, s_init=5.68, save_traj=False):
    alpha, xi = cobe_normalize(lam_r, kappa, N_star=N_star)
    m = FastSingletR2(alpha, xi, lam_r)
    v1 = m.valley_1field_fast(N_star=N_star)

    pv0 = m.phi_valley(s_init)
    dphiv_ds = (m.phi_valley(s_init + 1e-4) - m.phi_valley(s_init - 1e-4)) / 2e-4
    V0, Vs0, _, _, _, _ = m.pot_derivs(s_init, pv0)
    sp0 = -Vs0 / V0
    y0 = np.array([s_init, pv0, sp0, dphiv_ds * sp0])

    def end_ev(N, y):
        return 1.0 - 0.5 * (y[2] * y[2] + np.exp(-GAMMA * y[0]) * y[3] * y[3])
    end_ev.terminal = True
    end_ev.direction = -1

    sol = solve_ivp(m.bg_rhs, (0.0, 90.0), y0, method="Radau", jac=m.bg_jac,
                    rtol=1e-6, atol=1e-8, events=end_ev, max_step=0.5)
    N_arr = sol.t
    N_end = float(N_arr[-1])
    N_bef = N_end - N_arr
    y = sol.y
    n = len(N_arr)

    eps_H = np.zeros(n)
    H2 = np.zeros(n)
    eta_perp = np.zeros(n)
    m_s2_H2 = np.zeros(n)
    cs = np.zeros(n)
    pv_arr = np.array([m.phi_valley(y[0, i]) for i in range(n)])
    lam_arr = np.array([m.lam.eval_and_derivs(y[0, i], y[1, i])[0] for i in range(n)])
    for i in range(n):
        eps_H[i], H2[i], eta_perp[i], m_s2_H2[i], cs[i] = m.cov_quantities(y[0, i], y[1, i], y[2, i], y[3, i])

    N_s = N_end - N_star
    spl_lneps = CubicSpline(N_arr, np.log(np.maximum(eps_H, 1e-30)))
    spl_H2 = CubicSpline(N_arr, H2)
    spl_ep = CubicSpline(N_arr, eta_perp)
    spl_ms2 = CubicSpline(N_arr, m_s2_H2)
    spl_cs = CubicSpline(N_arr, cs)

    dN = 0.05
    eps_s = float(np.exp(spl_lneps(N_s)))
    eps2_s = float(spl_lneps(N_s, 1))
    eps3_s = float(spl_lneps(N_s, 2)) / eps2_s if abs(eps2_s) > 1e-12 else 0.0
    H2_s = float(spl_H2(N_s))
    ep_s = float(spl_ep(N_s))
    ms2_s = float(spl_ms2(N_s))
    cs_s = float(spl_cs(N_s))
    s_eft = float((np.log(spl_cs(N_s + dN)) - np.log(spl_cs(N_s - dN))) / (2.0 * dN))

    mask = N_arr >= N_s
    N_sub = N_arr[mask]
    eps_sub = eps_H[mask]
    ep_sub = eta_perp[mask]
    ms2_sub = np.maximum(m_s2_H2[mask], 2.26)
    omega_sub = np.sqrt(ms2_sub - 2.25)

    cum_damp = np.zeros_like(N_sub)
    for k in range(1, len(N_sub)):
        cum_damp[k] = cum_damp[k - 1] + 0.5 * (3.0 - 0.5 * (eps_sub[k] + eps_sub[k - 1])) * (N_sub[k] - N_sub[k - 1])
    env_Qs = np.exp(-cum_damp) * np.sqrt(omega_sub[0] / omega_sub)
    env_TSS = env_Qs * np.sqrt(eps_sub[0] / np.maximum(eps_sub, 1e-30))
    T_SS_end = float(env_TSS[-1])
    T_RS_env = float(np.trapezoid(2.0 * np.abs(ep_sub) * env_TSS, N_sub))
    T_RS_wkb = float(2.0 * abs(ep_s) / omega_sub[0])

    cs_inv2_m1 = 4.0 * ep_s * ep_s / max(ms2_s, 1e-30)
    n_s_2f = 1.0 - 2.0 * eps_s - eps2_s - s_eft - 2.0 * ep_s * T_RS_wkb
    r_2f = 16.0 * eps_s * cs_s / (1.0 + T_RS_wkb**2)
    alpha_s_2f = -2.0 * eps_s * eps2_s - eps2_s * eps3_s
    A_s_2f = (H2_s / (8.0 * np.pi**2 * eps_s)) * (1.0 / cs_s) * (1.0 + T_RS_wkb**2)
    beta_iso = float((T_SS_end**2) / (1.0 + T_RS_wkb**2 + T_SS_end**2))
    f_NL_loc_mal = (5.0 / 12.0) * (1.0 - n_s_2f)
    f_NL_loc_2f = (5.0 / 6.0) * (T_RS_wkb**2) / ((1.0 + T_RS_wkb**2)**2)
    f_NL_eq_eft = -(85.0 / 324.0) * cs_inv2_m1
    phi_drift = np.abs(y[1] - pv_arr) / np.maximum(pv_arr, 1e-30)

    snaps = {}
    for Nb in [65, 60, 55, 50, 30, 10, 1]:
        if Nb <= N_bef[0]:
            idx = int(np.argmin(np.abs(N_bef - Nb)))
            snaps[str(Nb)] = {
                "s": float(y[0, idx]), "phi": float(y[1, idx]), "phi_v": float(pv_arr[idx]),
                "drift_rel": float(phi_drift[idx]), "eps_H": float(eps_H[idx]),
                "eta_perp": float(eta_perp[idx]), "m_s2_H2": float(m_s2_H2[idx]),
                "cs": float(cs[idx]), "lam_phi": float(lam_arr[idx]),
            }

    res = {
        "lamHp_mt": lam_r.lamHp_init,
        "lamP_mt": lam_r.lamP_init,
        "lamP_MP": lam_r.lamP_at_MP,
        "lamP_star": float(lam_arr[int(np.argmin(np.abs(N_bef - N_star)))]),
        "kappa_alpha_over_xi2": kappa,
        "alpha": alpha, "xi": xi,
        "N_star": N_star, "N_end_2f": N_end,
        "rge_stable_central": lam_r.rge["stable_EW"],
        "rge_lamH_min": lam_r.rge["lamH_min"],
        "rge_landau": lam_r.rge["landau_hit"],
        "n_s_1f": float(v1["n_s"]), "r_1f": float(v1["r"]), "alpha_s_1f": float(v1["alpha_s"]),
        "n_s_2f": float(n_s_2f), "r_2f": float(r_2f), "alpha_s_2f": float(alpha_s_2f),
        "A_s_2f": float(A_s_2f),
        "delta_n_s": float(n_s_2f - v1["n_s"]),
        "delta_r": float(r_2f - v1["r"]),
        "delta_alpha_s": float(alpha_s_2f - v1["alpha_s"]),
        "eps_H_star": float(eps_s),
        "H_star_MP": float(np.sqrt(H2_s)),
        "V_star_14_MP": float((H2_s * (3.0 - eps_s))**0.25),
        "eta_perp_star": float(ep_s),
        "max_abs_eta_perp": float(np.max(np.abs(eta_perp[mask]))),
        "m_s2_H2_star": float(ms2_s),
        "min_m_s2_H2": float(np.min(m_s2_H2[mask])),
        "cs_star": float(cs_s),
        "cs_inv2_minus_1_star": float(cs_inv2_m1),
        "T_SS_env_end": float(T_SS_end),
        "T_RS_env_upper": float(T_RS_env),
        "T_RS_wkb": float(T_RS_wkb),
        "beta_iso_env": float(beta_iso),
        "f_NL_loc_maldacena": float(f_NL_loc_mal),
        "f_NL_loc_2f_excess": float(f_NL_loc_2f),
        "f_NL_eq_eft": float(f_NL_eq_eft),
        "max_phi_rel_drift": float(np.max(phi_drift[mask])),
        "snapshots": snaps,
    }
    if save_traj:
        step = max(1, n // 200)
        res["_traj"] = [
            {"N_before": float(N_bef[i]), "s": float(y[0, i]), "phi": float(y[1, i]),
             "phi_v": float(pv_arr[i]), "eps_H": float(eps_H[i]),
             "eta_perp": float(eta_perp[i]), "m_s2_H2": float(m_s2_H2[i]),
             "cs": float(cs[i]), "lam_phi": float(lam_arr[i])}
            for i in range(0, n, step)
        ]
    return res


def main():
    t0 = time.time()
    lamHp_grid = [0.28, 0.30, 0.32, 0.35, 0.37, 0.40]
    kappa_grid = [0.5, 1.0, 2.0, 5.0, 10.0]
    N_star = 55.0

    print(f"=== W35-A1 Fast Exact 2-Field Scan (N_*={N_star}, lamP(mt)=0.01, Einstein-frame mu) ===", flush=True)
    lam_cache = {lhp: FastRunningLambda(lhp, lamP_init=0.01, sm_init=rge_2loop.SM_INIT_CENTRAL, mu_scale_mode="einstein")
                 for lhp in lamHp_grid}

    hdr = (f"{'lHp':>5} {'a/xi2':>5} {'alpha':>9} {'xi':>7} {'n_s(1f)':>8} {'n_s(2f)':>8} "
           f"{'dn_s':>9} {'r(2f)':>7} {'|ep|*':>9} {'ms2/H2*':>9} {'T_RS_wkb':>9} {'beta_iso':>9} {'t(s)':>5}")
    print(hdr, flush=True)

    rows = []
    bench_traj = None
    for lhp in lamHp_grid:
        lr = lam_cache[lhp]
        for kappa in kappa_grid:
            tp = time.time()
            is_bench = (abs(lhp - 0.32) < 1e-6 and abs(kappa - 2.0) < 1e-6)
            r = run_point(lr, kappa, N_star=N_star, s_init=5.68, save_traj=is_bench)
            if is_bench:
                bench_traj = r.pop("_traj")
            rows.append(r)
            print(f"{lhp:5.2f} {kappa:5.1f} {r['alpha']:9.3e} {r['xi']:7.0f} {r['n_s_1f']:8.5f} {r['n_s_2f']:8.5f} "
                  f"{r['delta_n_s']:9.2e} {r['r_2f']:7.5f} {abs(r['eta_perp_star']):9.2e} "
                  f"{r['m_s2_H2_star']:9.2e} {r['T_RS_wkb']:9.2e} {r['beta_iso_env']:9.2e} {time.time()-tp:5.2f}", flush=True)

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
        for row in rows:
            w.writerow({k: row[k] for k in csv_cols})

    if bench_traj:
        with open("w35_a1_trajectory_benchmark.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(bench_traj[0].keys()))
            w.writeheader()
            w.writerows(bench_traj)

    print("\n=== Sensitivity 1: N_* dependence (lamHp=0.32, alpha/xi^2=2.0) ===", flush=True)
    nstar_scan = []
    lb = lam_cache[0.32]
    for Ns in [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0]:
        a, x = cobe_normalize(lb, 2.0, N_star=Ns)
        m = FastSingletR2(a, x, lb)
        v = m.valley_1field_fast(N_star=Ns)
        nstar_scan.append({"N_star": Ns, "alpha": a, "xi": x, "n_s": v["n_s"], "r": v["r"], "alpha_s": v["alpha_s"]})
        print(f"  N_*={Ns:4.1f}: n_s={v['n_s']:.6f}, r={v['r']:.6f}, alpha_s={v['alpha_s']:.6f}, alpha={a:.3e}, xi={x:.0f}", flush=True)

    print("\n=== Sensitivity 2: RG scale prescription (lamHp=0.32, alpha/xi^2=2.0, N_*=55) ===", flush=True)
    rg_presc = []
    for mode in ["einstein", "jordan", "fixed_MP"]:
        lr = FastRunningLambda(0.32, lamP_init=0.01, sm_init=rge_2loop.SM_INIT_CENTRAL, mu_scale_mode=mode)
        rr = run_point(lr, 2.0, N_star=55.0, s_init=5.68)
        rg_presc.append({
            "mode": mode, "n_s_2f": rr["n_s_2f"], "r_2f": rr["r_2f"],
            "lamP_star": rr["lamP_star"], "eta_perp_star": rr["eta_perp_star"],
            "m_s2_H2_star": rr["m_s2_H2_star"],
        })
        print(f"  mode={mode:8s}: n_s={rr['n_s_2f']:.6f}, r={rr['r_2f']:.6f}, lamP*={rr['lamP_star']:.5f}, |ep*|={abs(rr['eta_perp_star']):.2e}, ms2/H2*={rr['m_s2_H2_star']:.2e}", flush=True)

    print("\n=== Sensitivity 3: Off-valley initial condition attractor test (lamHp=0.32, alpha/xi^2=2.0) ===", flush=True)
    off_valley = []
    ab, xb = cobe_normalize(lb, 2.0, N_star=55.0)
    mb = FastSingletR2(ab, xb, lb)
    for frac in [-0.25, +0.25]:
        pv0 = mb.phi_valley(5.68)
        phi0 = pv0 * (1.0 + frac)
        V0, Vs0, _, _, _, _ = mb.pot_derivs(5.68, phi0)
        y0 = np.array([5.68, phi0, -Vs0 / V0, 0.0])
        sol = solve_ivp(mb.bg_rhs, (0.0, 4.0), y0, method="Radau", jac=mb.bg_jac, rtol=1e-6, atol=1e-8, max_step=0.1)
        rel_err = abs(sol.y[1, -1] - mb.phi_valley(sol.y[0, -1])) / mb.phi_valley(sol.y[0, -1])
        off_valley.append({"phi_offset_init": frac, "rel_err_after_4efolds": float(rel_err)})
        print(f"  init offset={frac:+.2f} -> |phi - phi_v|/phi_v after 4 e-folds = {rel_err:.3e}", flush=True)

    summary = {
        "meta": {
            "task": "W35-A1 Exact 2-Field Einstein-Frame Singlet-R^2 Dynamics",
            "N_star_default": N_star,
            "lamP_init_mt": 0.01,
            "mu_scale_mode": "einstein",
            "A_s_obs": A_S_OBS,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "grid_count": len(rows),
        "max_abs_delta_n_s": float(max(abs(r["delta_n_s"]) for r in rows)),
        "max_abs_delta_r": float(max(abs(r["delta_r"]) for r in rows)),
        "max_abs_eta_perp_star": float(max(abs(r["eta_perp_star"]) for r in rows)),
        "max_abs_eta_perp_all": float(max(r["max_abs_eta_perp"] for r in rows)),
        "min_m_s2_H2_star": float(min(r["m_s2_H2_star"] for r in rows)),
        "max_m_s2_H2_star": float(max(r["m_s2_H2_star"] for r in rows)),
        "max_beta_iso_env": float(max(r["beta_iso_env"] for r in rows)),
        "max_T_RS_wkb": float(max(r["T_RS_wkb"] for r in rows)),
        "max_abs_f_NL_eq_eft": float(max(abs(r["f_NL_eq_eft"]) for r in rows)),
        "n_s_2f_range": [float(min(r["n_s_2f"] for r in rows)), float(max(r["n_s_2f"] for r in rows))],
        "r_2f_range": [float(min(r["r_2f"] for r in rows)), float(max(r["r_2f"] for r in rows))],
        "alpha_s_2f_range": [float(min(r["alpha_s_2f"] for r in rows)), float(max(r["alpha_s_2f"] for r in rows))],
        "benchmark_032_2": next(r for r in rows if abs(r["lamHp_mt"] - 0.32) < 1e-6 and abs(r["kappa_alpha_over_xi2"] - 2.0) < 1e-6),
        "nstar_scan": nstar_scan,
        "rg_prescriptions": rg_presc,
        "off_valley_attractor": off_valley,
    }
    with open("w35_a1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nALL DONE in {time.time()-t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
