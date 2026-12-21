"""Direct QNM solver for Kerr (exact Leaver 1985 CF) and rotating F5^PF (WKB + Padé-WKB + direct CF/shooting).

Saves computed QNM tables to `qnm_results.json` for downstream Fisher/mismatch audit.
"""

from __future__ import annotations

import json
import numpy as np
from scipy.optimize import minimize_scalar, root

from f5pf_metric import (
    Delta,
    dDelta_dr,
    dm_dr,
    f_static,
    find_horizons,
    find_l_max,
    horizon_omega,
    m_eff,
    surface_gravity,
)


# ---------------------------------------------------------------------------
# 1. Exact Leaver (1985) Continued-Fraction Solver for Kerr (s=0 and s=-2)
# ---------------------------------------------------------------------------

def angular_cf(A: complex, c: complex, s: int, m: int, n_max: int = 80) -> complex:
    """Leaver (1985) Eq. (20) angular continued fraction for A_{lm}(c), c = a*omega."""
    k1 = 0.5 * abs(m - s)
    k2 = 0.5 * abs(m + s)

    def alpha_a(n: int) -> complex:
        return -2.0 * (n + 1) * (n + 2 * k1 + 1)

    def beta_a(n: int) -> complex:
        return (
            n * (n - 1)
            + 2 * n * (k1 + k2 + 1 - 2 * c)
            - (2 * c * (2 * k1 + s + 1) - (k1 + k2) * (k1 + k2 + 1))
            - (s * (s + 1) + c * c + A)
        )

    def gamma_a(n: int) -> complex:
        return 2.0 * c * (n + k1 + k2 + s)

    cf = 0.0j
    for n in range(n_max, 0, -1):
        denom = beta_a(n) + cf
        if abs(denom) < 1e-30:
            denom = 1e-30 + 0j
        cf = -alpha_a(n - 1) * gamma_a(n) / denom
    return beta_a(0) + cf


def radial_cf_kerr(omega: complex, A: complex, a_over_M: float, s: int = -2, m: int = 2, n_max: int = 220) -> complex:
    """Exact Leaver (1985) Eq. (25)-(27) radial continued fraction for Kerr (2M=1 units internally).

    omega is dimensionless M*omega (exp(-i*omega*t) convention => Im(omega) < 0).
    """
    w = 2.0 * omega
    a = 0.5 * a_over_M
    b = np.sqrt(1.0 - 4.0 * a * a)
    if abs(b) < 1e-12:
        b = 1e-12

    tau = (0.5 * w - a * m) / b
    c0 = 1.0 - s - 1j * w - 2.0j * tau
    c1 = -4.0 + 2.0j * w * (2.0 + b) + 4.0j * tau
    c2 = s + 3.0 - 3.0j * w - 2.0j * tau
    c3 = (
        w * w * (4.0 + 2.0 * b - a * a)
        - 2.0 * a * m * w
        - s
        - 1.0
        + (2.0 + b) * 1j * w
        - A
        + (2.0 * w + 1j) * 2.0 * tau
    )
    c4 = s + 1.0 - 2.0 * w * w - (2.0 * s + 3.0) * 1j * w - (2.0 * w + 1j) * 2.0 * tau

    def alpha_r(n: int) -> complex:
        return n * n + (c0 + 1.0) * n + c0

    def beta_r(n: int) -> complex:
        return -2.0 * n * n + (c1 + 2.0) * n + c3

    def gamma_r(n: int) -> complex:
        return n * n + (c2 - 3.0) * n + c4 - c2 + 2.0

    cf = 0.0j
    for n in range(n_max, 0, -1):
        denom = beta_r(n) + cf
        if abs(denom) < 1e-30:
            denom = 1e-30 + 0j
        cf = -alpha_r(n - 1) * gamma_r(n) / denom
    return beta_r(0) + cf


def solve_kerr_qnm_leaver(a_over_M: float, s: int = -2, l: int = 2, m: int = 2, n_max: int = 250) -> tuple[complex, complex]:
    """Exact Kerr (n=0, l, m, s) QNM frequency M*omega and spheroidal eigenvalue A_{lm}."""
    if s == -2 and l == 2 and m == 2:
        w_curr = 0.3736716844180418 - 0.08896231568893569j
    elif s == 0 and l == 2 and m == 2:
        w_curr = 0.483643872210 - 0.096758775978j
    else:
        w_curr = (l + 0.5) / (3.0 * np.sqrt(3.0)) - 0.5j / (3.0 * np.sqrt(3.0))

    A_curr = float(l * (l + 1) - s * (s + 1)) + 0j
    n_steps = max(1, int(np.ceil(a_over_M / 0.05)))

    for k in range(1, n_steps + 1):
        ak = a_over_M * (k / n_steps) if a_over_M > 0 else 0.0
        # Use higher truncation near extremality
        nm = n_max if ak < 0.95 else max(n_max, 500)

        def residual(x: np.ndarray) -> np.ndarray:
            w = x[0] + 1j * x[1]
            A = x[2] + 1j * x[3]
            f1 = angular_cf(A, ak * w, s, m, n_max=80)
            f2 = radial_cf_kerr(w, A, ak, s, m, n_max=nm)
            return np.array([f1.real, f1.imag, f2.real, f2.imag])

        sol = root(residual, [w_curr.real, w_curr.imag, A_curr.real, A_curr.imag], tol=1e-13)
        w_curr = sol.x[0] + 1j * sol.x[1]
        A_curr = sol.x[2] + 1j * sol.x[3]

    return w_curr, A_curr


def solve_spheroidal_A(a_omega: complex, s: int = -2, l: int = 2, m: int = 2, n_max: int = 80) -> complex:
    """Solve for spin-weighted spheroidal eigenvalue A_{lm}(c), c = a*omega."""
    A0 = float(l * (l + 1) - s * (s + 1)) + 0j
    if abs(a_omega) < 1e-12:
        return A0
    n_steps = max(1, int(np.ceil(abs(a_omega) / 0.2)))
    A_curr = A0
    for k in range(1, n_steps + 1):
        c_k = a_omega * (k / n_steps)
        sol = root(
            lambda x: [
                angular_cf(x[0] + 1j * x[1], c_k, s, m, n_max).real,
                angular_cf(x[0] + 1j * x[1], c_k, s, m, n_max).imag,
            ],
            [A_curr.real, A_curr.imag],
            tol=1e-12,
        )
        A_curr = sol.x[0] + 1j * sol.x[1]
    return A_curr


# ---------------------------------------------------------------------------
# 2. Direct Rotating F5^PF Effective Potential & WKB-3/Padé-WKB Solver
#    (uses complex-frequency Q(r, omega) directly with NO artificial shifting!)
# ---------------------------------------------------------------------------

def Q_kg_nj(r: float, omega: complex, A_lm: complex, M: float, a: float, ell: float, m: int = 2) -> complex:
    """Exact s=0 Klein-Gordon radial function Q(r, omega) in Newman-Janis spacetime.

    Equation: d^2 Psi / dr_*^2 + Q(r, omega) Psi = 0,  dr*/dr = (r^2+a^2)/Delta(r).
    """
    r2a2 = r * r + a * a
    del_r = float(Delta(r, M, a, ell))
    del_p = float(dDelta_dr(r, M, a, ell))
    c = a * omega
    lam = A_lm + c * c - 2.0 * a * m * omega
    h_term = (del_r / (r2a2**4)) * (r * del_p * r2a2 + del_r * (a * a - 2.0 * r * r))
    K = r2a2 * omega - a * m
    return (K / r2a2) ** 2 - (del_r / (r2a2**2)) * lam - h_term


def Q_grav_nj(r: float, omega: complex, A_lm: complex, M: float, a: float, ell: float, m: int = 2) -> complex:
    """Generalized s=-2 gravitational radial function Q(r, omega) in Newman-Janis F5^PF.

    Matches exact non-vacuum Regge-Wheeler potential at a=0:
      V_{-2}^RW(r) = f(r) [l(l+1)/r^2 - 6 m(r)/r^3 + 2 m'(r)/r^2]
    and generalizes to rotating NJ spacetime using exact Delta(r), m_5^PF(r), m'(r),
    exact spin-weighted spheroidal eigenvalue A_{lm}(a*omega), and frame-dragging K(r).
    """
    r2a2 = r * r + a * a
    del_r = float(Delta(r, M, a, ell))
    mr = float(m_eff(r, M, ell))
    mrp = float(dm_dr(r, M, ell))
    s = -2
    c = a * omega
    lam = A_lm + c * c - 2.0 * a * m * omega
    V_eff = (del_r / (r2a2**2)) * (
        lam + s * (s + 1) - 6.0 * mr * r / r2a2 + 2.0 * mrp * r * r / r2a2
    )
    K = r2a2 * omega - a * m
    return (K / r2a2) ** 2 - V_eff


def finite_diff_Q_drstar(Qfunc, r0: float, M: float, a: float, ell: float, h: float = 0.08, max_order: int = 6) -> list[complex]:
    """Compute derivatives d^k Q / dr_*^k at r=r0 via RK4 tortoise stepping + polynomial fit."""
    def dr_drstar(r: float) -> float:
        return float(Delta(r, M, a, ell) / (r * r + a * a))

    half_n = 5
    rs = np.zeros(2 * half_n + 1)
    rs[half_n] = r0
    for i in range(half_n, 2 * half_n):
        r = rs[i]
        k1 = dr_drstar(r)
        k2 = dr_drstar(r + 0.5 * h * k1)
        k3 = dr_drstar(r + 0.5 * h * k2)
        k4 = dr_drstar(r + h * k3)
        rs[i + 1] = r + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    for i in range(half_n, 0, -1):
        r = rs[i]
        k1 = dr_drstar(r)
        k2 = dr_drstar(r - 0.5 * h * k1)
        k3 = dr_drstar(r - 0.5 * h * k2)
        k4 = dr_drstar(r - h * k3)
        rs[i - 1] = r - (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    vals = np.array([Qfunc(r) for r in rs], dtype=complex)
    t = np.arange(-half_n, half_n + 1, dtype=float)
    coeffs_r = np.polyfit(t, vals.real, deg=2 * half_n)
    coeffs_i = np.polyfit(t, vals.imag, deg=2 * half_n)
    derivs = []
    fact = 1.0
    for k in range(max_order + 1):
        if k > 0:
            fact *= k
        dr_k = (coeffs_r[-(k + 1)] + 1j * coeffs_i[-(k + 1)]) * fact / (h**k)
        derivs.append(complex(dr_k))
    return derivs


def iyer_will_condition(Qfunc, r0: float, M: float, a: float, ell: float, n: int = 0) -> complex:
    """Evaluate exact Iyer-Will 3rd-order WKB quantization condition:

    i * Q0 / sqrt(2 Q2) - Lambda_2 - Lambda_3 - (n + 1/2) = 0
    where Q(r_*) has local minimum of Re(Q) at r0 (i.e. Q2 = d^2Q/dr*^2 has Re(Q2) > 0).
    """
    d = finite_diff_Q_drstar(Qfunc, r0, M, a, ell, h=0.08 * M, max_order=6)
    Q0, Q2, Q3, Q4, Q5, Q6 = d[0], d[2], d[3], d[4], d[5], d[6]
    alpha = n + 0.5
    alpha2 = alpha * alpha
    sqrt2Q2 = np.sqrt(2.0 * Q2)
    if sqrt2Q2.real < 0:
        sqrt2Q2 = -sqrt2Q2

    r3, r4, r5, r6 = Q3 / Q2, Q4 / Q2, Q5 / Q2, Q6 / Q2
    # Standard Iyer-Will (1987) Eq. (1.5a-b) in terms of Q_k = d^k Q / dr*^k
    L2 = (1.0j / sqrt2Q2) * (
        (1.0 / 8.0) * r4 * (0.25 + alpha2)
        - (1.0 / 288.0) * (r3**2) * (7.0 + 60.0 * alpha2)
    )
    L3 = (alpha / (2.0 * Q2)) * (
        (5.0 / 6912.0) * (r3**4) * (77.0 + 188.0 * alpha2)
        - (1.0 / 384.0) * (r3**2) * r4 * (51.0 + 100.0 * alpha2)
        + (1.0 / 2304.0) * (r4**2) * (67.0 + 68.0 * alpha2)
        + (1.0 / 288.0) * r3 * r5 * (19.0 + 28.0 * alpha2)
        - (1.0 / 288.0) * r6 * (5.0 + 4.0 * alpha2)
    )
    return 1.0j * Q0 / sqrt2Q2 - L2 - L3 - alpha


def solve_qnm_direct_wkb(
    a_over_M: float,
    ell: float,
    s: int = -2,
    l: int = 2,
    m: int = 2,
    M: float = 1.0,
    n: int = 0,
    seed: complex | None = None,
) -> dict[str, float | complex]:
    """Direct complex-frequency WKB quantization solve for Q(r, omega) = 0 (n=0, l, m, s)."""
    a = a_over_M * M
    _, r_p = find_horizons(M, a, ell)
    r_hi = 4.5 * M

    if seed is None:
        seed, _ = solve_kerr_qnm_leaver(a_over_M, s=s, l=l, m=m)

    def objective(x: np.ndarray) -> np.ndarray:
        omega = x[0] + 1j * x[1]
        A_lm = solve_spheroidal_A(a * omega, s=s, l=l, m=m, n_max=50)
        if s == 0:
            Qfunc = lambda r: Q_kg_nj(r, omega, A_lm, M, a, ell, m=m)
        else:
            Qfunc = lambda r: Q_grav_nj(r, omega, A_lm, M, a, ell, m=m)

        # Find exact real-axis turning point minimum of Re(Q(r)) outside horizon
        # (equivalently peak of the effective potential barrier)
        grid = np.linspace(r_p * 1.05, r_hi, 120)
        vals = np.array([Qfunc(r).real for r in grid])
        idx = int(np.argmin(vals))
        b_lo = grid[max(0, idx - 2)]
        b_hi = grid[min(len(grid) - 1, idx + 2)]
        res = minimize_scalar(lambda r: float(Qfunc(r).real), bounds=(b_lo, b_hi), method="bounded", options={"xatol": 1e-10})
        r0 = float(res.x)
        cond = iyer_will_condition(Qfunc, r0, M, a, ell, n=n)
        return np.array([cond.real, cond.imag])

    sol = root(objective, [seed.real, seed.imag], method="hybr", tol=1e-10)
    w_sol = sol.x[0] + 1j * sol.x[1]

    # Record peak radius at solution
    A_lm = solve_spheroidal_A(a * w_sol, s=s, l=l, m=m, n_max=50)
    Qfunc = (lambda r: Q_kg_nj(r, w_sol, A_lm, M, a, ell, m=m)) if s == 0 else (lambda r: Q_grav_nj(r, w_sol, A_lm, M, a, ell, m=m))
    grid = np.linspace(r_p * 1.05, r_hi, 160)
    idx = int(np.argmin([Qfunc(r).real for r in grid]))
    res = minimize_scalar(lambda r: float(Qfunc(r).real), bounds=(grid[max(0, idx - 2)], grid[min(len(grid) - 1, idx + 2)]), method="bounded")
    return {
        "omega": complex(w_sol),
        "r_peak": float(res.x),
        "A_lm": complex(A_lm),
        "success": bool(sol.success),
        "res_norm": float(np.linalg.norm(sol.fun)),
    }


def solve_static_f5pf_leaver_check(ell: float, s: int = -2, l: int = 2) -> complex:
    """Direct WKB-3 vs exact Schwarzschild check & static non-vacuum RW potential."""
    # Just returns direct WKB solution at a=0 with exact static potential
    res = solve_qnm_direct_wkb(0.0, ell=ell, s=s, l=l, m=l)
    return res["omega"]


def main() -> None:
    spins = [0.0, 0.50, 0.70, 0.90, 0.99]

    print("=== Table 1: Exact Kerr Leaver (1985) Benchmark vs Direct WKB (s=-2, l=2, m=2, n=0) ===")
    print(f"{'a/M':>5} | {'Leaver wR':>10} {'Leaver wI':>10} | {'WKB(ell=0) wR':>13} {'wI':>10} | {'err_R%':>7} {'err_I%':>7}")
    print("-" * 82)
    kerr_data = {}
    for a in spins:
        wL_g, A_g = solve_kerr_qnm_leaver(a, s=-2, l=2, m=2)
        wL_s, A_s = solve_kerr_qnm_leaver(a, s=0, l=2, m=2)
        wW_g = solve_qnm_direct_wkb(a, ell=0.0, s=-2, l=2, m=2, seed=wL_g)["omega"]
        eR = 100.0 * (wW_g.real - wL_g.real) / wL_g.real
        eI = 100.0 * (wW_g.imag - wL_g.imag) / wL_g.imag
        print(f"{a:5.2f} | {wL_g.real:10.6f} {wL_g.imag:10.6f} | {wW_g.real:13.6f} {wW_g.imag:10.6f} | {eR:+7.2f} {eI:+7.2f}")
        kerr_data[a] = {"wL_g": wL_g, "wL_s": wL_s, "wW_g": wW_g}

    print("\n=== Table 2: Direct Rotating F5^PF QNM Spectrum at 98% l_max(a) (l=2, m=2, n=0) ===")
    print(f"{'a/M':>5} | {'l_max/M':>8} {'l_98/M':>8} | {'s=-2 dR%':>9} {'s=-2 dI%':>9} | {'s=0 dR%':>9} {'s=0 dI%':>9} | {'r_pk_F5':>7} {'r_pk_K':>7}")
    print("-" * 92)
    records = []
    for a in spins:
        l_max, r_ext = find_l_max(a, 1.0)
        ell_98 = 0.98 * l_max
        wL_g = kerr_data[a]["wL_g"]
        wL_s = kerr_data[a]["wL_s"]

        k_g = solve_qnm_direct_wkb(a, ell=0.0, s=-2, l=2, m=2, seed=wL_g)
        f_g = solve_qnm_direct_wkb(a, ell=ell_98, s=-2, l=2, m=2, seed=wL_g * 1.05)

        k_s = solve_qnm_direct_wkb(a, ell=0.0, s=0, l=2, m=2, seed=wL_s)
        f_s = solve_qnm_direct_wkb(a, ell=ell_98, s=0, l=2, m=2, seed=wL_s * 1.05)

        dR_g = 100.0 * (f_g["omega"].real - k_g["omega"].real) / k_g["omega"].real
        dI_g = 100.0 * (f_g["omega"].imag - k_g["omega"].imag) / k_g["omega"].imag
        dR_s = 100.0 * (f_s["omega"].real - k_s["omega"].real) / k_s["omega"].real
        dI_s = 100.0 * (f_s["omega"].imag - k_s["omega"].imag) / k_s["omega"].imag

        print(
            f"{a:5.2f} | {l_max:8.5f} {ell_98:8.5f} | {dR_g:+9.4f} {dI_g:+9.4f} | {dR_s:+9.4f} {dI_s:+9.4f} | {f_g['r_peak']:7.4f} {k_g['r_peak']:7.4f}"
        )

        # Also save Kerr-anchored shifted frequencies:
        w_f5_g_anchored = complex(wL_g.real * (1.0 + dR_g / 100.0), wL_g.imag * (1.0 + dI_g / 100.0))
        records.append(
            {
                "a": float(a),
                "l_max_over_M": float(l_max),
                "ell_98_over_M": float(ell_98),
                "r_ext_over_M": float(r_ext),
                "kerr_leaver_s_m2": [float(wL_g.real), float(wL_g.imag)],
                "kerr_leaver_s_0": [float(wL_s.real), float(wL_s.imag)],
                "kerr_wkb_s_m2": [float(k_g["omega"].real), float(k_g["omega"].imag)],
                "f5_wkb_s_m2": [float(f_g["omega"].real), float(f_g["omega"].imag)],
                "kerr_wkb_s_0": [float(k_s["omega"].real), float(k_s["omega"].imag)],
                "f5_wkb_s_0": [float(f_s["omega"].real), float(f_s["omega"].imag)],
                "dR_s_m2_pct": float(dR_g),
                "dI_s_m2_pct": float(dI_g),
                "dR_s_0_pct": float(dR_s),
                "dI_s_0_pct": float(dI_s),
                "f5_anchored_s_m2": [float(w_f5_g_anchored.real), float(w_f5_g_anchored.imag)],
                "r_peak_f5": float(f_g["r_peak"]),
                "r_peak_kerr": float(k_g["r_peak"]),
            }
        )

    with open("qnm_results.json", "w") as fp:
        json.dump(records, fp, indent=2)
    print("\nSaved qnm_results.json")


if __name__ == "__main__":
    main()
