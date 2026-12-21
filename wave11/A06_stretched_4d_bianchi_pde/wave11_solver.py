"""
Wave 11 Agent 6: Stretched/Logarithmic-Clustered 4D Covariant Double-Null
Bianchi-Closure Bounce Solver (Misner-Sharp Regularized Formulation).

Solves 4D spherically symmetric Einstein-massless-scalar gravity in double-null
coordinates:
    ds^2 = -Omega^2(u, v) du dv + r^2(u, v) dOmega_2^2,   Omega = exp(sigma)
with asymptotically safe / running Newton coupling:
    G_eff(K) = G_0 / (1 + omega_l4 * K),   omega_l4 = omega * l_Pl^4 >= 0
and covariant Bianchi-consistent Lambda_eff(u, v) closure:
    Lambda_u = -(16 pi / Omega^2) * G_eff,v * phi_u^2
    Lambda_v = -(16 pi / Omega^2) * G_eff,u * phi_v^2

Uses the cancellation-free Misner-Sharp mass formulation (r, m, sigma, phi, Lambda_eff)
where m(u, v) = (r/2)(1 + 4 r_u r_v / Omega^2) is evolved directly alongside r, sigma, phi:
    m_v = -(8 pi G_eff r^2 r_u / Omega^2) phi_v^2 + (r^2 r_v / 2) Lambda_eff
    m_u = -(8 pi G_eff r^2 r_v / Omega^2) phi_u^2 + (r^2 r_u / 2) Lambda_eff
    r_uv = -(Omega^2 / 4)(2m / r^2) + (r Omega^2 / 4) Lambda_eff
    sigma_uv = (Omega^2 / 4)(2m / r^3) - 4 pi G_eff phi_u phi_v
    phi_uv = -(r_u phi_v + r_v phi_u) / r
This completely eliminates the 1/r^2 rounding-error instability near the regular center r = 0.
"""

from dataclasses import dataclass
import math
import time
import numpy as np


G0 = 1.0  # Geometric units G_0 = c = 1 (4*pi*G_0 = 12.56637...)


def make_stretched_grid(
    n: int,
    v_max: float = 4.0,
    focus: float = 1.8,
    width: float = 0.45,
    alpha: float = 4.0,
) -> np.ndarray:
    """
    Create a C^inf smooth monotone stretched null grid x(zeta) in [0, v_max],
    clustering resolution around x ~ focus (collapse / apparent horizon zone)
    and near the regular center x ~ 0.
    The same map is used for both u and v so the regular center u = v lies
    strictly on the grid diagonal i = j.
    """
    m = max(4001, 20 * n + 1)
    xs = np.linspace(0.0, v_max, m)
    rho = 1.0 + alpha * np.exp(-((xs - focus) / width) ** 2)
    rho += 1.5 * np.exp(-(xs / 0.35) ** 2)
    cdf = np.zeros_like(xs)
    cdf[1:] = np.cumsum(0.5 * (rho[:-1] + rho[1:]) * (xs[1:] - xs[:-1]))
    cdf /= cdf[-1]
    zetas = np.linspace(0.0, 1.0, n)
    grid = np.interp(zetas, cdf, xs)
    grid[0] = 0.0
    grid[-1] = v_max
    return grid


def solve_geff_scalar(A: float, C: float, s0: float, omega_l4: float) -> tuple[float, float]:
    """
    Safeguarded Newton-bisection root-finder for the implicit algebraic equation:
        x = G_eff / G_0 = 1 / (1 + omega_l4 * K(x)),   x in (0, 1]
    Exact on-shell 4D spherically symmetric Kretschmann scalar:
        K(x) = 4*A^2 + 4*C^2 + 4*(A - 4*x*s0)^2 + 64*x^2*s0^2 >= 0
             = (8*A^2 + 4*C^2) - 32*A*s0*x + 128*s0^2*x^2.
    """
    c0 = 8.0 * A * A + 4.0 * C * C
    c1 = -32.0 * A * s0
    c2 = 128.0 * s0 * s0

    if omega_l4 <= 0.0:
        return G0, max(0.0, c0 + c1 + c2)

    K1 = max(0.0, c0 + c1 + c2)
    if omega_l4 * K1 < 1e-14:
        return G0, K1

    # F(x) = x*(1 + omega_l4*K(x)) - 1 satisfies F(0) = -1 < 0, F(1) = omega_l4*K(1) > 0
    lo = 0.0
    hi = 1.0
    x = 1.0 / (1.0 + omega_l4 * K1)
    if not (lo < x < hi):
        x = 0.5

    for _ in range(40):
        K = c0 + x * (c1 + x * c2)
        if K < 0.0:
            K = 0.0
        f = x * (1.0 + omega_l4 * K) - 1.0
        if abs(f) < 1e-13 or (hi - lo) < 1e-13:
            break
        if f < 0.0:
            lo = x
        else:
            hi = x
        df = 1.0 + omega_l4 * (K + x * (c1 + 2.0 * c2 * x))
        if df > 0.0:
            x_new = x - f / df
            if lo < x_new < hi:
                x = x_new
                continue
        x = 0.5 * (lo + hi)

    K = max(0.0, c0 + x * (c1 + x * c2))
    return G0 * x, K


@dataclass
class RunResult:
    a_phi: float
    omega_l4: float
    n_grid: int
    v_max: float
    status: str  # "completed", "singular_stop", "overflow_stop"
    stop_u: float
    stop_v: float
    stop_i: int
    stop_j: int
    r_min_global: float
    r_min_trapped: float
    trapped_formed: bool
    trapped_cells: int
    ah_u: float
    ah_v: float
    ah_r: float
    bounce_rv_flip: bool
    bounce_rv_cells: int
    bounce_rv_r_min: float
    bounce_rv_max_after: float
    bounce_ru_flip: bool
    bounce_ru_cells: int
    bounce_ru_r_min: float
    k_max: float
    k_max_trapped: float
    m_ms_max: float
    m_ms_final_ah: float
    lambda_eff_max: float
    lambda_eff_min: float
    geff_min: float
    b_res_max: float
    b_res_p99: float
    m_res_max: float
    c_u_max: float
    c_v_max: float
    du_min: float
    du_max: float
    runtime_s: float
    sample_r: float = float("nan")
    sample_m: float = float("nan")
    sample_K: float = float("nan")


def initial_phi(v: np.ndarray, a_phi: float, v0: float = 1.8, width: float = 0.22) -> np.ndarray:
    """Smooth ingoing Gaussian scalar pulse vanishing quadratically at v=0."""
    return a_phi * (v / v0) ** 2 * np.exp(-((v - v0) / width) ** 2)


def initial_phi_v(v: np.ndarray, a_phi: float, v0: float = 1.8, width: float = 0.22) -> np.ndarray:
    """Analytic derivative d(phi)/dv on the initial outgoing null cone u = 0."""
    exp_part = np.exp(-((v - v0) / width) ** 2)
    return a_phi * exp_part * (
        (2.0 * v / (v0 ** 2)) - ((v / v0) ** 2) * (2.0 * (v - v0) / (width ** 2))
    )


def run_simulation(
    a_phi: float,
    omega_l4: float,
    n_grid: int = 250,
    v_max: float = 4.0,
    v0: float = 1.8,
    width: float = 0.22,
    alpha_stretch: float = 4.0,
    r_stop: float = 1e-4,
    sigma_clip: float = 30.0,
    max_corr_iters: int = 8,
    corr_tol: float = 1e-10,
    sample_uv: tuple[float, float] = (0.5, 2.2),
    uniform: bool = False,
) -> RunResult:
    t0 = time.perf_counter()

    if uniform:
        grid = np.linspace(0.0, v_max, n_grid)
    else:
        grid = make_stretched_grid(
            n=n_grid, v_max=v_max, focus=v0, width=2.0 * width, alpha=alpha_stretch
        )
    du_arr = np.diff(grid)
    du_min = float(np.min(du_arr))
    du_max = float(np.max(du_arr))

    # 2D arrays indexed [i, j] for u_i <= v_j
    r = np.zeros((n_grid, n_grid), dtype=np.float64)
    m = np.zeros((n_grid, n_grid), dtype=np.float64)
    sig = np.zeros((n_grid, n_grid), dtype=np.float64)
    phi = np.zeros((n_grid, n_grid), dtype=np.float64)
    lam = np.zeros((n_grid, n_grid), dtype=np.float64)
    geff = np.full((n_grid, n_grid), G0, dtype=np.float64)
    K_arr = np.zeros((n_grid, n_grid), dtype=np.float64)

    # Initial data on outgoing null ray u = 0 (i = 0)
    # Gauge: r(0, v) = v/2 => r_v = 1/2, r_vv = 0
    r[0, :] = 0.5 * grid
    phi[0, :] = initial_phi(grid, a_phi, v0=v0, width=width)
    phi_v0 = initial_phi_v(grid, a_phi, v0=v0, width=width)

    sig[0, 0] = 0.0
    m[0, 0] = 0.0
    lam[0, 0] = 0.0
    geff[0, 0] = G0
    K_arr[0, 0] = 0.0

    # Integrate C_v: sigma_v = 4*pi*G_eff * r * phi_v^2 and
    # m_v = 4*pi*G_eff * r^2 * (1 - 2m/r) * phi_v^2 (since -r_u/om2 = (1 - 2m/r)/(4 r_v) = (1-2m/r)/2)
    for j in range(n_grid - 1):
        dv = grid[j + 1] - grid[j]
        rm = 0.5 * (r[0, j] + r[0, j + 1])
        pv_m = 0.5 * (phi_v0[j] + phi_v0[j + 1])
        g_m = geff[0, j]
        sig_j1 = sig[0, j] + dv * (4.0 * math.pi * g_m * rm * pv_m * pv_m)
        m_j1 = m[0, j] + dv * (4.0 * math.pi * g_m * rm * rm * max(1.0 - 2.0 * m[0, j] / max(rm, 1e-12), -1e3) * pv_m * pv_m)
        K_m = 0.0
        for _ in range(5):
            mm = 0.5 * (m[0, j] + m_j1)
            A_m = (2.0 * mm) / max(rm ** 3, 1e-24)
            C_m = -A_m
            g_m, K_m = solve_geff_scalar(A_m, C_m, 0.0, omega_l4)
            sig_j1 = sig[0, j] + dv * (4.0 * math.pi * g_m * rm * pv_m * pv_m)
            f_m = 1.0 - 2.0 * mm / max(rm, 1e-12)
            m_j1 = m[0, j] + dv * (4.0 * math.pi * g_m * rm * rm * f_m * pv_m * pv_m)
        sig[0, j + 1] = sig_j1
        m[0, j + 1] = m_j1
        geff[0, j + 1] = g_m
        K_arr[0, j + 1] = K_m

    # Diagnostics
    status = "completed"
    stop_u = float(grid[-1])
    stop_v = float(grid[-1])
    stop_i = n_grid - 1
    stop_j = n_grid - 1

    r_min_global = float("inf")
    r_min_trapped = float("inf")
    trapped_formed = False
    trapped_cells = 0
    ah_u = float("nan")
    ah_v = float("nan")
    ah_r = float("nan")
    m_ms_final_ah = float("nan")

    bounce_rv_flip = False
    bounce_rv_cells = 0
    bounce_rv_r_min = float("inf")
    bounce_rv_max_after = -float("inf")
    bounce_ru_flip = False
    bounce_ru_cells = 0
    bounce_ru_r_min = float("inf")

    k_max = 0.0
    k_max_trapped = 0.0
    m_ms_max = 0.0
    lam_max = 0.0
    lam_min = 0.0
    geff_min = G0
    b_res_max = 0.0
    b_res_samples = []
    m_res_max = 0.0
    c_u_max = 0.0
    c_v_max = 0.0

    # March along constant-u slices i = 0 .. n_grid - 2
    for i in range(n_grid - 1):
        du = grid[i + 1] - grid[i]
        # Regular center boundary at (i+1, i+1): r = 0, m = 0, phi_r = 0, sigma_r = 0
        r[i + 1, i + 1] = 0.0
        m[i + 1, i + 1] = 0.0
        if i + 2 < n_grid:
            phi[i + 1, i + 1] = 2.0 * phi[i, i + 1] - phi[i, i]
        else:
            phi[i + 1, i + 1] = phi[i, i + 1]
        if not math.isfinite(phi[i + 1, i + 1]) or abs(phi[i + 1, i + 1]) > 1e6:
            status = "overflow_stop"
            stop_u, stop_v, stop_i, stop_j = float(grid[i + 1]), float(grid[i + 1]), i + 1, i + 1
            break

        sig[i + 1, i + 1] = sig[i, i + 1]
        lam[i + 1, i + 1] = lam[i, i + 1]
        geff[i + 1, i + 1] = geff[i, i + 1]
        K_arr[i + 1, i + 1] = K_arr[i, i + 1]

        row_has_trapped = False
        row_rv_streak = 0
        row_ru_streak = 0

        for j in range(i + 1, n_grid - 1):
            dv = grid[j + 1] - grid[j]
            dudv = du * dv
            inv_du = 1.0 / du
            inv_dv = 1.0 / dv
            is_center_cell = (j == i + 1)

            rS, rW, rE = r[i, j], r[i + 1, j], r[i, j + 1]
            mS, mW, mE = m[i, j], m[i + 1, j], m[i, j + 1]
            sS, sW, sE = sig[i, j], sig[i + 1, j], sig[i, j + 1]
            pS, pW, pE = phi[i, j], phi[i + 1, j], phi[i, j + 1]
            lS, lW, lE = lam[i, j], lam[i + 1, j], lam[i, j + 1]
            gS, gW, gE = geff[i, j], geff[i + 1, j], geff[i, j + 1]

            # Predictor for N = (i+1, j+1)
            rN = rE + rW - rS
            mN = max(0.5 * (mW + mE), 0.0) if is_center_cell else (mE + mW - mS)
            sN = sE + sW - sS
            pN = pE + pW - pS
            lN = lE + lW - lS
            gN = gE

            if rN < 0.0:
                rN = max(0.5 * min(rE, rW), r_stop * 0.5)

            ru_west = (rW - rS) * inv_du
            rv_south = (rE - rS) * inv_dv
            pu_west = (pW - pS) * inv_du
            pv_south = (pE - pS) * inv_dv
            gu_west = (gW - gS) * inv_du
            gv_south = (gE - gS) * inv_dv

            om2_c = 1.0
            g_c = G0
            K_c = 0.0
            r_c = 0.0
            m_c = 0.0
            ru_c = 0.0
            rv_c = 0.0
            pu_c = 0.0
            pv_c = 0.0
            gu_c = 0.0
            gv_c = 0.0
            l_c = 0.0
            diverged = False

            for it in range(max_corr_iters):
                r_c = 0.25 * (rS + rW + rE + rN)
                if r_c <= 0.5 * r_stop or not math.isfinite(r_c):
                    diverged = True
                    break
                m_c = 0.25 * (mS + mW + mE + mN)
                s_c = 0.25 * (sS + sW + sE + sN)
                if not math.isfinite(s_c) or abs(s_c) > sigma_clip or not math.isfinite(m_c):
                    diverged = True
                    break
                om2_c = math.exp(2.0 * s_c)
                inv_om2_c = 1.0 / om2_c
                inv_rc = 1.0 / r_c
                inv_rc2 = inv_rc * inv_rc
                inv_rc3 = inv_rc2 * inv_rc

                ru_c = 0.5 * (ru_west + (rN - rE) * inv_du)
                rv_c = 0.5 * (rv_south + (rN - rW) * inv_dv)
                pu_c = 0.5 * (pu_west + (pN - pE) * inv_du)
                pv_c = 0.5 * (pv_south + (pN - pW) * inv_dv)
                gu_c = 0.5 * (gu_west + (gN - gE) * inv_du)
                gv_c = 0.5 * (gv_south + (gN - gW) * inv_dv)
                p_c = 0.25 * (pS + pW + pE + pN)
                l_c = 0.25 * (lS + lW + lE + lN)

                s0_c = 4.0 * math.pi * G0 * inv_om2_c * pu_c * pv_c

                if is_center_cell:
                    # Exact smooth regular-center limit: m ~ O(r^3), A = 2m/r^3 -> (16 pi G_eff/3)(pu pv/om2) + lam/3
                    A_c = (16.0 * math.pi * g_c / 3.0) * (pu_c * pv_c * inv_om2_c) + l_c / 3.0
                    C_c = -A_c + l_c
                    g_c, K_c = solve_geff_scalar(A_c, C_c, s0_c, omega_l4)
                    A_c = (16.0 * math.pi * g_c / 3.0) * (pu_c * pv_c * inv_om2_c) + l_c / 3.0
                else:
                    A_c = 2.0 * m_c * inv_rc3
                    C_c = -A_c + l_c
                    g_c, K_c = solve_geff_scalar(A_c, C_c, s0_c, omega_l4)

                # Cancellation-free Misner-Sharp evolution RHS
                rhs_r = -0.25 * om2_c * r_c * A_c + 0.25 * r_c * om2_c * l_c
                rhs_s = 0.25 * om2_c * A_c - 4.0 * math.pi * g_c * pu_c * pv_c

                rN_new = rE + rW - rS + dudv * rhs_r
                sN_new = sE + sW - sS + dudv * rhs_s

                if is_center_cell:
                    psi_S, psi_W, psi_E = rS * pS, rW * pW, rE * pE
                    psi_N = psi_E + psi_W - psi_S + dudv * (rhs_r * p_c)
                    pN_new = psi_N / max(rN_new, r_stop)
                else:
                    rhs_p = -(ru_c * pv_c + rv_c * pu_c) * inv_rc
                    pN_new = pE + pW - pS + dudv * rhs_p

                # Misner-Sharp mass transport (symmetric trapezoidal average of u and v equations)
                rc2 = r_c * r_c
                mN_from_u = mE + du * (-8.0 * math.pi * g_c * rc2 * rv_c * inv_om2_c * (pu_c * pu_c) + 0.5 * rc2 * ru_c * l_c)
                mN_from_v = mW + dv * (-8.0 * math.pi * g_c * rc2 * ru_c * inv_om2_c * (pv_c * pv_c) + 0.5 * rc2 * rv_c * l_c)
                mN_new = 0.5 * (mN_from_u + mN_from_v)

                # Bianchi-consistent Lambda_eff update (symmetric trapezoidal average)
                fac_lam = -16.0 * math.pi * inv_om2_c
                lN_from_u = lE + du * fac_lam * gv_c * (pu_c * pu_c)
                lN_from_v = lW + dv * fac_lam * gu_c * (pv_c * pv_c)
                lN_new = 0.5 * (lN_from_u + lN_from_v)

                # Updated G_eff at corner N
                gN_new = max(min(2.0 * g_c - 0.5 * (gW + gE), G0), 1e-15)

                if not (
                    math.isfinite(rN_new)
                    and math.isfinite(mN_new)
                    and math.isfinite(sN_new)
                    and math.isfinite(pN_new)
                    and math.isfinite(lN_new)
                    and abs(mN_new) < 1e4
                    and abs(lN_new) < 1e8
                ):
                    diverged = True
                    break

                w_rel = 1.0 if it < 3 else 0.7
                diff = (
                    abs(rN_new - rN)
                    + abs(mN_new - mN)
                    + abs(sN_new - sN)
                    + abs(pN_new - pN)
                    + min(abs(lN_new - lN), 1.0)
                )
                rN = (1.0 - w_rel) * rN + w_rel * rN_new
                mN = (1.0 - w_rel) * mN + w_rel * mN_new
                sN = (1.0 - w_rel) * sN + w_rel * sN_new
                pN = (1.0 - w_rel) * pN + w_rel * pN_new
                lN = (1.0 - w_rel) * lN + w_rel * lN_new
                gN = (1.0 - w_rel) * gN + w_rel * gN_new

                if diff < corr_tol:
                    break

            if diverged or rN <= r_stop or abs(sN) > sigma_clip:
                status = "singular_stop" if (diverged and r_c <= r_stop * 5.0) or rN <= r_stop else "overflow_stop"
                stop_u = float(grid[i + 1])
                stop_v = float(grid[j + 1])
                stop_i = i + 1
                stop_j = j + 1
                if math.isfinite(rN) and rN < r_min_global:
                    r_min_global = max(float(rN), 0.0)
                break

            r[i + 1, j + 1] = rN
            m[i + 1, j + 1] = mN
            sig[i + 1, j + 1] = sN
            phi[i + 1, j + 1] = pN
            lam[i + 1, j + 1] = lN
            geff[i + 1, j + 1] = gN
            K_arr[i + 1, j + 1] = K_c

            # Diagnostics
            if rN < r_min_global:
                r_min_global = float(rN)
            if K_c > k_max:
                k_max = float(K_c)
            if lN > lam_max:
                lam_max = float(lN)
            if lN < lam_min:
                lam_min = float(lN)
            if g_c < geff_min:
                geff_min = float(g_c)
            if m_c > m_ms_max and math.isfinite(m_c):
                m_ms_max = float(m_c)

            # Consistency between evolved m and algebraic m_alg = (r/2)(1 + 4 ru rv / om2)
            m_alg = 0.5 * r_c * (1.0 + 4.0 * ru_c * rv_c / om2_c)
            m_err = abs(m_c - m_alg)
            if m_err > m_res_max and math.isfinite(m_err):
                m_res_max = float(m_err)

            # Discrete Bianchi closure residual on cell
            inv_om2_c = 1.0 / om2_c
            b_u = (lN - lE) * inv_du + 16.0 * math.pi * inv_om2_c * gv_c * (pu_c * pu_c)
            b_v = (lN - lW) * inv_dv + 16.0 * math.pi * inv_om2_c * gu_c * (pv_c * pv_c)
            b_cell = max(abs(b_u), abs(b_v))
            if b_cell > b_res_max and math.isfinite(b_cell):
                b_res_max = float(b_cell)
            b_res_samples.append(b_cell)

            # Einstein constraint residuals C_u, C_v
            if i >= 1 and j >= i + 2:
                du_prev = grid[i] - grid[i - 1]
                r_uu = 2.0 * ((r[i + 1, j + 1] - r[i, j + 1]) / du - (r[i, j + 1] - r[i - 1, j + 1]) / du_prev) / (du + du_prev)
                s_u_pt = (sig[i + 1, j + 1] - sig[i - 1, j + 1]) / (du + du_prev)
                r_u_pt = (r[i + 1, j + 1] - r[i - 1, j + 1]) / (du + du_prev)
                p_u_pt = (phi[i + 1, j + 1] - phi[i - 1, j + 1]) / (du + du_prev)
                cu = abs(r_uu - 2.0 * s_u_pt * r_u_pt + 4.0 * math.pi * g_c * r_c * p_u_pt * p_u_pt)
                if cu > c_u_max and math.isfinite(cu):
                    c_u_max = float(cu)

                dv_prev = grid[j] - grid[j - 1]
                r_vv = 2.0 * ((r[i + 1, j + 1] - r[i + 1, j]) / dv - (r[i + 1, j] - r[i + 1, j - 1]) / dv_prev) / (dv + dv_prev)
                s_v_pt = (sig[i + 1, j + 1] - sig[i + 1, j - 1]) / (dv + dv_prev)
                r_v_pt = (r[i + 1, j + 1] - r[i + 1, j - 1]) / (dv + dv_prev)
                p_v_pt = (phi[i + 1, j + 1] - phi[i + 1, j - 1]) / (dv + dv_prev)
                cv = abs(r_vv - 2.0 * s_v_pt * r_v_pt + 4.0 * math.pi * g_c * r_c * p_v_pt * p_v_pt)
                if cv > c_v_max and math.isfinite(cv):
                    c_v_max = float(cv)

            # Trapped region & decisive bounce diagnostics
            is_trapped = (rv_c < 0.0) and (ru_c < 0.0)
            if is_trapped:
                trapped_formed = True
                row_has_trapped = True
                trapped_cells += 1
                if r_c < r_min_trapped:
                    r_min_trapped = float(r_c)
                if K_c > k_max_trapped:
                    k_max_trapped = float(K_c)
                if math.isnan(ah_u):
                    ah_u = float(grid[i + 1])
                    ah_v = float(grid[j + 1])
                    ah_r = float(r_c)
                    m_ms_final_ah = float(m_c)
                row_rv_streak = 0
                row_ru_streak = 0
            elif row_has_trapped:
                if rv_c > 0.0:
                    row_rv_streak += 1
                    bounce_rv_cells += 1
                    if r_c < bounce_rv_r_min:
                        bounce_rv_r_min = float(r_c)
                    if rv_c > bounce_rv_max_after:
                        bounce_rv_max_after = float(rv_c)
                    if row_rv_streak >= 2:
                        bounce_rv_flip = True
                else:
                    row_rv_streak = 0
                if ru_c > 0.0:
                    row_ru_streak += 1
                    bounce_ru_cells += 1
                    if r_c < bounce_ru_r_min:
                        bounce_ru_r_min = float(r_c)
                    if row_ru_streak >= 2:
                        bounce_ru_flip = True
                else:
                    row_ru_streak = 0

        if status != "completed":
            break

    b_res_p99 = float(np.percentile(b_res_samples, 99)) if b_res_samples else 0.0
    if r_min_trapped == float("inf"):
        r_min_trapped = float("nan")
    if bounce_rv_r_min == float("inf"):
        bounce_rv_r_min = float("nan")
    if bounce_rv_max_after == -float("inf"):
        bounce_rv_max_after = float("nan")
    if bounce_ru_r_min == float("inf"):
        bounce_ru_r_min = float("nan")
    if r_min_global == float("inf"):
        r_min_global = float("nan")

    # Sample at fixed physical point (u_s, v_s) for convergence check
    su, sv = sample_uv
    iu = int(np.searchsorted(grid, su))
    jv = int(np.searchsorted(grid, sv))
    sample_r = float("nan")
    sample_m = float("nan")
    sample_K = float("nan")
    if 1 <= iu < stop_i and iu < jv < n_grid - 1 and r[iu, jv] > 0.0:
        sample_r = float(r[iu, jv])
        sample_m = float(m[iu, jv])
        sample_K = float(K_arr[iu, jv])

    runtime_s = time.perf_counter() - t0
    return RunResult(
        a_phi=a_phi,
        omega_l4=omega_l4,
        n_grid=n_grid,
        v_max=v_max,
        status=status,
        stop_u=stop_u,
        stop_v=stop_v,
        stop_i=stop_i,
        stop_j=stop_j,
        r_min_global=r_min_global,
        r_min_trapped=r_min_trapped,
        trapped_formed=trapped_formed,
        trapped_cells=trapped_cells,
        ah_u=ah_u,
        ah_v=ah_v,
        ah_r=ah_r,
        bounce_rv_flip=bounce_rv_flip,
        bounce_rv_cells=bounce_rv_cells,
        bounce_rv_r_min=bounce_rv_r_min,
        bounce_rv_max_after=bounce_rv_max_after,
        bounce_ru_flip=bounce_ru_flip,
        bounce_ru_cells=bounce_ru_cells,
        bounce_ru_r_min=bounce_ru_r_min,
        k_max=k_max,
        k_max_trapped=k_max_trapped,
        m_ms_max=m_ms_max,
        m_ms_final_ah=m_ms_final_ah,
        lambda_eff_max=lam_max,
        lambda_eff_min=lam_min,
        geff_min=geff_min,
        b_res_max=b_res_max,
        b_res_p99=b_res_p99,
        m_res_max=m_res_max,
        c_u_max=c_u_max,
        c_v_max=c_v_max,
        du_min=du_min,
        du_max=du_max,
        runtime_s=runtime_s,
        sample_r=sample_r,
        sample_m=sample_m,
        sample_K=sample_K,
    )


if __name__ == "__main__":
    print("=== Test 1: Minkowski (A_phi = 0.0) ===")
    res0 = run_simulation(a_phi=0.0, omega_l4=0.0, n_grid=120, v_max=4.0)
    print(f"status={res0.status}, K_max={res0.k_max:.2e}, m_max={res0.m_ms_max:.2e}, m_res={res0.m_res_max:.2e}, B_res={res0.b_res_max:.2e}, t={res0.runtime_s:.2f}s")

    print("=== Test 2: GR Collapse (omega=0.0) ===")
    for A in [0.03, 0.05]:
        res = run_simulation(a_phi=A, omega_l4=0.0, n_grid=150, v_max=4.0)
        print(
            f"A={A}: status={res.status}, stop=({res.stop_u:.3f},{res.stop_v:.3f}), "
            f"trapped={res.trapped_formed}({res.trapped_cells}), AH_r={res.ah_r:.4f}, "
            f"r_min_tr={res.r_min_trapped:.4e}, K_max={res.k_max:.3e}, m_max={res.m_ms_max:.4f}, "
            f"m_res={res.m_res_max:.2e}, t={res.runtime_s:.2f}s"
        )
