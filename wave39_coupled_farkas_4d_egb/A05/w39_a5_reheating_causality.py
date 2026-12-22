"""
Wave 39 Track A5: Inverted-gamma Gauss-Bonnet Macro-Causality
Integrated Shapiro Time-Advance & CEMZ/AADNR Resolvability Audit

Action (M_P = 1):
    S = int d^4x sqrt(-g) [ (1/2) R - (1/2) (d phi)^2 - V(phi) - (1/8) xi(phi) G ]
where G = R^2 - 4 R_munu R^munu + R_munurhosigma R^munurhosigma.

Background (spatially flat FLRW):
    3 H^2 = (1/2) phi_dot^2 + V(phi) + 3 H^3 xi_dot
    phi_ddot + 3 H phi_dot + V'(phi) + 3 H^2 (H_dot + H^2) xi'(phi) = 0

Exact tensor propagation speed squared:
    Q_T = 1 - H xi_dot
    F_T = 1 - xi_ddot
    c_T^2 = F_T / Q_T = (1 - xi_ddot) / (1 - H xi_dot)
    c_T^2 - 1 = (H xi_dot - xi_ddot) / (1 - H xi_dot)

Coupling models (Inverted-gamma GB):
    exp_g-1.5 : xi(phi) = xi_0 * exp(+1.5 * phi)
    exp_g-2.0 : xi(phi) = xi_0 * exp(+2.0 * phi)
    exp_g-3.0 : xi(phi) = xi_0 * exp(+3.0 * phi)
    pow_p5    : xi(phi) = xi_0 * phi^5
    pow_p6    : xi(phi) = xi_0 * phi^6

Potential: Starobinsky potential V(phi) = (3/4) M^2 (1 - exp(-sqrt(2/3) * phi))^2
with M = 1.3e-5 M_P (Planck 2018 CMB normalization, H_* ~ 1.3e-5 M_P at N ~ 55).
"""

import json
import math
import numpy as np
from scipy.integrate import solve_ivp

# ==============================================================================
# 1. Model definitions (M_P = 1 units)
# ==============================================================================
M_STAR = 1.3e-5  # Starobinsky mass parameter in M_P units
ALPHA = math.sqrt(2.0 / 3.0)
H_STAR = 0.5 * M_STAR  # ~ sqrt(V(phi_*)/3) = (1/2) M * (1 - exp(-alpha phi_*)) ~ 6.4e-6 M_P
# Note: in standard notation H_* ~ 1.3e-5 M_P if V_0 = 3 M_P^2 H_*^2; here we record exact H_* from integration!

def V_star(phi):
    e = np.exp(-ALPHA * phi)
    return 0.75 * (M_STAR ** 2) * (1.0 - e) ** 2

def dV_star(phi):
    e = np.exp(-ALPHA * phi)
    return 1.5 * (M_STAR ** 2) * ALPHA * e * (1.0 - e)

def make_coupling(name, xi0):
    if name == "exp_g-1.5":
        g = 1.5
        return (
            lambda phi: xi0 * np.exp(g * phi),
            lambda phi: xi0 * g * np.exp(g * phi),
            lambda phi: xi0 * (g ** 2) * np.exp(g * phi),
            f"xi0 * exp(+1.5 * phi)"
        )
    elif name == "exp_g-2.0":
        g = 2.0
        return (
            lambda phi: xi0 * np.exp(g * phi),
            lambda phi: xi0 * g * np.exp(g * phi),
            lambda phi: xi0 * (g ** 2) * np.exp(g * phi),
            f"xi0 * exp(+2.0 * phi)"
        )
    elif name == "exp_g-3.0":
        g = 3.0
        return (
            lambda phi: xi0 * np.exp(g * phi),
            lambda phi: xi0 * g * np.exp(g * phi),
            lambda phi: xi0 * (g ** 2) * np.exp(g * phi),
            f"xi0 * exp(+3.0 * phi)"
        )
    elif name == "pow_p5":
        p = 5
        return (
            lambda phi: xi0 * (phi ** p),
            lambda phi: xi0 * p * (phi ** (p - 1)),
            lambda phi: xi0 * p * (p - 1) * (phi ** (p - 2)),
            f"xi0 * phi^5"
        )
    elif name == "pow_p6":
        p = 6
        return (
            lambda phi: xi0 * (phi ** p),
            lambda phi: xi0 * p * (phi ** (p - 1)),
            lambda phi: xi0 * p * (p - 1) * (phi ** (p - 2)),
            f"xi0 * phi^6"
        )
    else:
        raise ValueError(f"Unknown model: {name}")


def solve_H_from_friedmann(phi, phid, dxi_fn):
    """Solve cubic: 3 H^3 xi_dot - 3 H^2 + rho_phi = 0 for the physical positive root."""
    rho = 0.5 * phid ** 2 + V_star(phi)
    xi_dot = dxi_fn(phi) * phid
    H0 = math.sqrt(max(rho / 3.0, 0.0))
    if abs(xi_dot) * H0 < 1e-18:
        return H0
    # Newton-Raphson from GR root H0
    H = H0
    for _ in range(15):
        f = 3.0 * xi_dot * H**3 - 3.0 * H**2 + rho
        fp = 9.0 * xi_dot * H**2 - 6.0 * H
        if abs(fp) < 1e-30:
            break
        dH = f / fp
        H -= dH
        if abs(dH) <= 1e-14 * max(H, 1e-30):
            break
    return H


def egb_rhs(phi, phid, H, dxi_fn, ddxi_fn):
    """
    Solve the exact 2x2 linear system for (H_dot, phi_ddot):
      [ 2 - 2 H xi_dot , -H^2 xi' ] [ H_dot    ] = [ -phid^2 + H^3 xi'' phid^2 - H^3 xi_dot ]
      [ 3 H^2 xi'      ,  1       ] [ phi_ddot ]   [ -3 H phid - V' - 3 H^4 xi'            ]
    """
    xip = dxi_fn(phi)
    xipp = ddxi_fn(phi)
    xi_dot = xip * phid
    Vp = dV_star(phi)

    a11 = 2.0 - 2.0 * H * xi_dot
    a12 = -(H ** 2) * xip
    a21 = 3.0 * (H ** 2) * xip
    a22 = 1.0

    b1 = -(phid ** 2) + (H ** 3) * xipp * (phid ** 2) - (H ** 3) * xi_dot
    b2 = -3.0 * H * phid - Vp - 3.0 * (H ** 4) * xip

    det = a11 * a22 - a12 * a21
    H_dot = (b1 * a22 - b2 * a12) / det
    phi_ddot = (a11 * b2 - a21 * b1) / det
    return H_dot, phi_ddot


def compute_cT2_and_diagnostics(phi, phid, H, dxi_fn, ddxi_fn):
    """Return c_T^2, c_T^2 - 1, Q_T, F_T, delta_1, delta_2."""
    xip = dxi_fn(phi)
    xipp = ddxi_fn(phi)
    xi_dot = xip * phid
    _, phi_ddot = egb_rhs(phi, phid, H, dxi_fn, ddxi_fn)
    xi_ddot = xipp * (phid ** 2) + xip * phi_ddot
    Q_T = 1.0 - H * xi_dot
    F_T = 1.0 - xi_ddot
    cT2 = F_T / Q_T
    dcT2 = cT2 - 1.0
    delta1 = H * xi_dot
    delta2 = (xi_ddot / delta1) if abs(delta1) > 1e-300 else 0.0
    return cT2, dcT2, Q_T, F_T, delta1, delta2


def find_inflation_end(xi0, name):
    """
    Integrate Starobinsky + EGB slow-roll from phi_* = 5.4 M_P to end of inflation (epsilon_H = 1).
    Returns phi_end, phid_end, H_end, H_star, xi_star, delta1_star, xip_star, Lambda7_star.
    """
    xi_fn, dxi_fn, ddxi_fn, _ = make_coupling(name, xi0)
    phi_init = 5.4
    H_init = math.sqrt(V_star(phi_init) / 3.0)
    # Slow-roll initial velocity: 3 H phid ~ -V' - 3 H^4 xi'
    phid_init = (-dV_star(phi_init) - 3.0 * (H_init ** 4) * dxi_fn(phi_init)) / (3.0 * H_init)
    H_init = solve_H_from_friedmann(phi_init, phid_init, dxi_fn)
    _, _, _, _, d1_star, _ = compute_cT2_and_diagnostics(phi_init, phid_init, H_init, dxi_fn, ddxi_fn)
    xip_star = dxi_fn(phi_init)
    # Dimension-7 cutoff from (1/8) xi' (delta phi) G -> (xi'/M_P^2) phi (d^2 h)^2
    # Wait: canonically h -> h/M_P => coefficient ~ xi' / (8 M_P^2) so Lambda_7 = (8 M_P^2 / |xi'|)^(1/3)
    # Also compute unfactored (M_P^2 / |xi'|)^(1/3) for transparency.
    lam7_star = (8.0 / max(abs(xip_star), 1e-300)) ** (1.0 / 3.0)
    lam7_nofac = (1.0 / max(abs(xip_star), 1e-300)) ** (1.0 / 3.0)

    def ode(t, y):
        phi, phid = y
        H = solve_H_from_friedmann(phi, phid, dxi_fn)
        _, phi_ddot = egb_rhs(phi, phid, H, dxi_fn, ddxi_fn)
        return [phid, phi_ddot]

    def eps_event(t, y):
        phi, phid = y
        H = solve_H_from_friedmann(phi, phid, dxi_fn)
        H_dot, _ = egb_rhs(phi, phid, H, dxi_fn, ddxi_fn)
        eps = -H_dot / (H ** 2)
        return eps - 1.0

    eps_event.terminal = True
    eps_event.direction = 1

    t_max = 350.0 / M_STAR
    sol = solve_ivp(
        ode, [0.0, t_max], [phi_init, phid_init],
        method="RK45", events=eps_event, rtol=1e-10, atol=1e-14, max_step=0.2 / M_STAR
    )
    if sol.t_events[0].size == 0:
        raise RuntimeError(f"Inflation did not end for {name}, xi0={xi0}")
    phi_end, phid_end = sol.y_events[0][0]
    H_end = solve_H_from_friedmann(phi_end, phid_end, dxi_fn)
    return {
        "phi_end": float(phi_end),
        "phid_end": float(phid_end),
        "H_end": float(H_end),
        "H_star": float(H_init),
        "delta1_star": float(d1_star),
        "xip_star": float(xip_star),
        "Lambda7_star_MP": float(lam7_star),
        "Lambda7_star_over_Hstar": float(lam7_star / H_init),
        "Lambda7_nofac_over_Hstar": float(lam7_nofac / H_init),
        "N_inf": float(H_init * sol.t_events[0][0])  # approx only
    }


def integrate_reheating_and_shapiro(name, xi0, n_osc_target=550, cT_tol=1e-20):
    """
    Re-integrate exact EGB background through damped reheating oscillations
    (at least n_osc_target oscillations or until max|c_T^2 - 1| < cT_tol),
    computing exact cumulative Shapiro time advance:
        Delta_t_adv = int_{c_T > 1} (c_T(t) - 1) dt
        Delta_t_ret = int_{c_T < 1} (1 - c_T(t)) dt
        Delta_t_net = int_{t_end}^{t_reh} (c_T(t) - 1) dt
    """
    xi_fn, dxi_fn, ddxi_fn, formula = make_coupling(name, xi0)
    inf = find_inflation_end(xi0, name)
    phi0 = inf["phi_end"]
    phid0 = inf["phid_end"]

    # Oscillation period in Starobinsky minimum: V ~ (1/2) M_STAR^2 phi^2 -> T_osc = 2 pi / M_STAR
    T_osc = 2.0 * math.pi / M_STAR
    t_end_max = n_osc_target * T_osc

    # Integrate in chunks of 1 oscillation with high temporal resolution (so no peak is missed!)
    # and track cumulative Shapiro time advance and net time advance via Simpson/trapezoidal rule
    # on a dense grid inside each oscillation.
    t_curr = 0.0
    y_curr = np.array([phi0, phid0], dtype=float)

    def ode(t, y):
        phi, phid = y
        H = solve_H_from_friedmann(phi, phid, dxi_fn)
        _, phi_ddot = egb_rhs(phi, phid, H, dxi_fn, ddxi_fn)
        return [phid, phi_ddot]

    # Metrics
    dt_adv = 0.0          # int_{c_T > 1} (c_T - 1) dt  [M_P^-1]
    dt_ret = 0.0          # int_{c_T < 1} (1 - c_T) dt  [M_P^-1]
    dt_net = 0.0          # int (c_T - 1) dt            [M_P^-1]
    dt_adv_first10 = 0.0
    dt_adv_first100 = 0.0
    max_dcT2_pos = 0.0
    max_dcT2_neg = 0.0
    min_QT = 1.0
    min_FT = 1.0
    max_abs_dcT2_overall = 0.0
    t_at_max_pos = 0.0
    phi_at_max_pos = 0.0
    osc_count = 0
    zero_crossings = 0
    prev_phi = phi0
    early_stop = False
    peak_dcT2_history = []
    dt_adv_history = []

    chunk_dt = T_osc  # integrate 1 approximate period per chunk
    pts_per_chunk = 200  # dense uniform grid within each oscillation

    # Track Lambda_7 during reheating as well (from max |xi'(phi)|)
    max_xip_reh = 0.0

    # Integrate up to n_osc_target oscillations, or stop early if max|c_T^2 - 1| < cT_tol after >= 20 osc
    for chunk_idx in range(n_osc_target):
        t_next = t_curr + chunk_dt
        t_eval = np.linspace(t_curr, t_next, pts_per_chunk + 1)
        sol = solve_ivp(
            ode, [t_curr, t_next], y_curr,
            method="RK45", t_eval=t_eval, rtol=1e-10, atol=1e-14, max_step=chunk_dt / 40.0
        )
        if not sol.success:
            raise RuntimeError(f"ODE failed for {name} at chunk {chunk_idx}: {sol.message}")

        t_arr = sol.t
        phi_arr = sol.y[0]
        phid_arr = sol.y[1]

        # Evaluate exact c_T(t) - 1 on the dense grid
        dcT_arr = np.empty_like(t_arr)
        dcT2_arr = np.empty_like(t_arr)
        max_abs_chunk = 0.0
        for i in range(len(t_arr)):
            phi_i = phi_arr[i]
            phid_i = phid_arr[i]
            H_i = solve_H_from_friedmann(phi_i, phid_i, dxi_fn)
            cT2_i, dcT2_i, QT_i, FT_i, _, _ = compute_cT2_and_diagnostics(phi_i, phid_i, H_i, dxi_fn, ddxi_fn)
            if cT2_i <= 0.0:
                raise RuntimeError(f"Gradient instability c_T^2={cT2_i} for {name} at t={t_arr[i]}")
            cT_i = math.sqrt(cT2_i)
            dcT_arr[i] = cT_i - 1.0
            dcT2_arr[i] = dcT2_i
            if QT_i < min_QT:
                min_QT = QT_i
            if FT_i < min_FT:
                min_FT = FT_i
            if dcT2_i > max_dcT2_pos:
                max_dcT2_pos = dcT2_i
                t_at_max_pos = float(t_arr[i])
                phi_at_max_pos = float(phi_i)
            if dcT2_i < max_dcT2_neg:
                max_dcT2_neg = dcT2_i
            ad = abs(dcT2_i)
            if ad > max_abs_chunk:
                max_abs_chunk = ad
            if ad > max_abs_dcT2_overall:
                max_abs_dcT2_overall = ad
            axp = abs(dxi_fn(phi_i))
            if axp > max_xip_reh:
                max_xip_reh = axp

        # Zero crossings to count physical oscillations (2 crossings = 1 full osc)
        for p_val in phi_arr[1:]:
            if (prev_phi > 0.0 and p_val <= 0.0) or (prev_phi < 0.0 and p_val >= 0.0):
                zero_crossings += 1
            prev_phi = p_val

        # Integrate exact positive (advance) and negative (retardation) parts with trapezoid
        pos_part = np.where(dcT_arr > 0.0, dcT_arr, 0.0)
        neg_part = np.where(dcT_arr < 0.0, -dcT_arr, 0.0)
        d_adv = float(np.trapezoid(pos_part, t_arr))
        d_ret = float(np.trapezoid(neg_part, t_arr))
        dt_adv += d_adv
        dt_ret += d_ret
        dt_net += (d_adv - d_ret)

        if chunk_idx < 10:
            dt_adv_first10 += d_adv
        if chunk_idx < 100:
            dt_adv_first100 += d_adv

        if chunk_idx in (0, 1, 2, 4, 9, 24, 49, 99, 199, 299, 399, 499, n_osc_target - 1):
            peak_dcT2_history.append({
                "chunk": chunk_idx + 1,
                "t_M": float(t_next * M_STAR),
                "phi_amp_approx": float(np.max(np.abs(phi_arr))),
                "max_dcT2_chunk": float(np.max(dcT2_arr)),
                "min_dcT2_chunk": float(np.min(dcT2_arr)),
                "cum_dt_adv_MPinv": float(dt_adv),
                "cum_dt_net_MPinv": float(dt_net),
            })

        t_curr = float(t_next)
        y_curr = np.array([phi_arr[-1], phid_arr[-1]], dtype=float)
        osc_count = zero_crossings / 2.0

        # Check early termination once max|c_T^2 - 1| < cT_tol after at least 20 oscillations
        if chunk_idx >= 20 and max_abs_chunk < cT_tol:
            early_stop = True
            break

    H_reh_end = solve_H_from_friedmann(y_curr[0], y_curr[1], dxi_fn)
    # Reheating cutoff Lambda_7 from max |xi'| during reheating
    lam7_reh = (8.0 / max(max_xip_reh, 1e-300)) ** (1.0 / 3.0)
    lam7_star = inf["Lambda7_star_MP"]
    H_star = inf["H_star"]
    H_end = inf["H_end"]

    # CEMZ / AADNR resolvability phase: Delta_Phi(k_phys) = k_phys * Delta_t_adv
    # Evaluated at k_phys = H_end, 0.1 * Lambda_7, Lambda_7 (both Lambda_7(phi_*) and Lambda_7(reh))
    # Also compute using net time advance |Delta_t_net|
    dphi_adv = {
        "k_eq_H_end": float(H_end * dt_adv),
        "k_eq_H_star": float(H_star * dt_adv),
        "k_eq_0p1_L7_star": float(0.1 * lam7_star * dt_adv),
        "k_eq_1p0_L7_star": float(1.0 * lam7_star * dt_adv),
        "k_eq_0p1_L7_reh": float(0.1 * lam7_reh * dt_adv),
        "k_eq_1p0_L7_reh": float(1.0 * lam7_reh * dt_adv),
    }
    dphi_net = {
        "k_eq_H_end": float(H_end * dt_net),
        "k_eq_H_star": float(H_star * dt_net),
        "k_eq_0p1_L7_star": float(0.1 * lam7_star * dt_net),
        "k_eq_1p0_L7_star": float(1.0 * lam7_star * dt_net),
        "k_eq_0p1_L7_reh": float(0.1 * lam7_reh * dt_net),
        "k_eq_1p0_L7_reh": float(1.0 * lam7_reh * dt_net),
    }

    # Physical fraction of total advance from first 10 / 100 oscillations
    frac_10 = (dt_adv_first10 / dt_adv) if dt_adv > 0 else 0.0
    frac_100 = (dt_adv_first100 / dt_adv) if dt_adv > 0 else 0.0

    # Verdict
    if dphi_adv["k_eq_0p1_L7_star"] > 1.0 or dphi_adv["k_eq_0p1_L7_reh"] > 1.0:
        cemz_verdict = "FAIL (Resolvable inside EFT: Delta_Phi(0.1 L7) > 1)"
    elif dphi_adv["k_eq_1p0_L7_star"] < 1.0 and dphi_adv["k_eq_1p0_L7_reh"] < 1.0:
        cemz_verdict = "PASS (Unresolvable at cutoff: Delta_Phi(L7) < 1)"
    else:
        cemz_verdict = "PARTIAL (Marginal: Delta_Phi(0.1 L7) < 1 <= Delta_Phi(L7))"

    return {
        "model": name,
        "formula": formula,
        "xi0": float(xi0),
        "inflation": inf,
        "reheating_summary": {
            "n_chunks": int(chunk_idx + 1),
            "n_oscillations": float(osc_count),
            "early_stop_tol_hit": bool(early_stop),
            "t_total_MPinv": float(t_curr),
            "t_total_times_M": float(t_curr * M_STAR),
            "H_reh_end_MP": float(H_reh_end),
            "final_phi_amp_MP": float(abs(y_curr[0])),
            "max_dcT2_pos": float(max_dcT2_pos),
            "min_dcT2_neg": float(max_dcT2_neg),
            "min_QT": float(min_QT),
            "min_FT": float(min_FT),
            "t_at_max_pos_M": float(t_at_max_pos * M_STAR),
            "phi_at_max_pos_MP": float(phi_at_max_pos),
            "Lambda7_reh_MP": float(lam7_reh),
            "Lambda7_reh_over_Hstar": float(lam7_reh / H_star),
        },
        "shapiro": {
            "dt_adv_MPinv": float(dt_adv),
            "dt_ret_MPinv": float(dt_ret),
            "dt_net_MPinv": float(dt_net),
            "dt_adv_times_Hstar": float(dt_adv * H_star),
            "dt_adv_times_Hend": float(dt_adv * H_end),
            "dt_net_times_Hstar": float(dt_net * H_star),
            "frac_adv_first10_osc": float(frac_10),
            "frac_adv_first100_osc": float(frac_100),
            "dt_adv_over_dt_ret": float(dt_adv / dt_ret) if dt_ret > 0 else float("inf"),
        },
        "delta_phi_adv": dphi_adv,
        "delta_phi_net": dphi_net,
        "cemz_verdict": cemz_verdict,
        "history": peak_dcT2_history,
    }


def main():
    # Step 1: Benchmark xi0 calibrated so that during inflation at phi_* = 5.4 M_P,
    # delta_1 = H * xi_dot / M_P^2 is in the exact W38-A5 observational/EFT regime
    # where Lambda_7(phi_*) ~ (720-1070) H_* and reheating max(c_T^2 - 1) ~ 1e-10 to 5e-7!
    # Wait: let's compute the exact xi0 that gives Lambda_7(phi_*) ~ 900 H_* for each model:
    #   Lambda_7 = (8 / |xi'(phi_*)|)^(1/3) = 900 H_*
    #   => |xi'(phi_*)| = 8 / (900 H_*)^3
    phi_star = 5.4
    H_star_approx = math.sqrt(V_star(phi_star) / 3.0)
    print(f"Starobinsky reference: M = {M_STAR:.2e} M_P, H_* = {H_star_approx:.4e} M_P")
    print(f"  900 H_* = {900*H_star_approx:.4e} M_P  =>  |xi'(phi_*)| = {8.0/(900*H_star_approx)**3:.4e} M_P^-1\n")

    # Target Lambda_7(phi_*) values in W38-A5 band (720-1070 H_*)
    benchmarks = [
        ("exp_g-1.5", 8.0 / ((1050.0 * H_star_approx) ** 3) / (1.5 * math.exp(1.5 * phi_star))),
        ("exp_g-2.0", 8.0 / ((950.0 * H_star_approx) ** 3) / (2.0 * math.exp(2.0 * phi_star))),
        ("exp_g-3.0", 8.0 / ((800.0 * H_star_approx) ** 3) / (3.0 * math.exp(3.0 * phi_star))),
        ("pow_p5",    8.0 / ((850.0 * H_star_approx) ** 3) / (5.0 * (phi_star ** 4))),
        ("pow_p6",    8.0 / ((750.0 * H_star_approx) ** 3) / (6.0 * (phi_star ** 5))),
    ]

    results = []
    print("=" * 112)
    print(f"{'Model':<11} {'xi0':>10} {'L7*/H*':>8} {'max(dcT2+)':>12} {'min(dcT2-)':>12} "
          f"{'dt_adv[MP^-1]':>13} {'dPhi(0.1L7*)':>13} {'dPhi(L7*)':>12} {'Verdict'}")
    print("-" * 112)
    for name, xi0 in benchmarks:
        res = integrate_reheating_and_shapiro(name, xi0, n_osc_target=550, cT_tol=1e-20)
        results.append(res)
        r = res["reheating_summary"]
        s = res["shapiro"]
        dp = res["delta_phi_adv"]
        print(f"{name:<11} {xi0:10.3e} {res['inflation']['Lambda7_star_over_Hstar']:8.1f} "
              f"{r['max_dcT2_pos']:+12.3e} {r['min_dcT2_neg']:+12.3e} "
              f"{s['dt_adv_MPinv']:13.4e} {dp['k_eq_0p1_L7_star']:13.4e} "
              f"{dp['k_eq_1p0_L7_star']:12.4e} {res['cemz_verdict'].split(' ')[0]}")
    print("=" * 112)

    out_path = "w39_a5_reheating_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
