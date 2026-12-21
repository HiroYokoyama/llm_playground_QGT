#!/usr/bin/env python3
"""
Wave 16 Agent 8 — Script 2: Exact s=0, l=m=2 Superradiant Amplification Z_22(omega)
Solves the exact radial Klein-Gordon ODE in Newman-Janis rotating F_5^PF spacetime
for a/M in {0.70, 0.90, 0.99}, comparing Kerr (ell/M=0) vs near-extremal F_5^PF.
Uses exact oblate spheroidal eigenvalue A_lm(a*omega) via spectral matrix.
"""
import numpy as np
from scipy import integrate, linalg, optimize
from wave16_f5pf_geometry import (
    D5_PF, dD5_PF, Delta, dDelta, find_extremal_a, horizons_and_ergo
)

def spheroidal_A_lm(l_target, m, c):
    """
    Exact eigenvalue A_{l,m}(c) of the oblate spheroidal angular equation:
      (1-x^2) S'' - 2x S' + (A + c^2 x^2 - m^2/(1-x^2)) S = 0
    using normalized associated Legendre basis P_n^m(x), n = |m|, |m|+1, ...
    Note: operator is -(L(L+1)) + c^2 x^2; we want eigenvalue of L(L+1) - c^2 x^2.
    """
    if abs(c) < 1e-14:
        return float(l_target * (l_target + 1))
    m_abs = abs(m)
    N = max(20, l_target - m_abs + 16)
    ns = np.arange(m_abs, m_abs + N, dtype=float)
    # Matrix element of x between normalized P_n^m and P_{n+1}^m:
    # b_n = sqrt( ((n+1)^2 - m^2) / ((2n+1)*(2n+3)) )
    b = np.sqrt(((ns[:-1] + 1.0)**2 - m_abs**2) / ((2.0 * ns[:-1] + 1.0) * (2.0 * ns[:-1] + 3.0)))
    # X is symmetric tridiagonal with off-diagonal b
    X = np.diag(b, 1) + np.diag(b, -1)
    X2 = X @ X
    H = np.diag(ns * (ns + 1.0)) - (c * c) * X2
    evals = linalg.eigvalsh(H)
    idx = l_target - m_abs
    return float(evals[idx])

def V_eff_s0(r, omega, a, ell, l, m, lam):
    """Effective potential in d^2 u / dr*^2 + V_eff u = 0."""
    h2 = r * r + a * a
    D = Delta(r, a, ell)
    dD = dDelta(r, a, ell)
    K_over_h2 = omega - (a * m) / h2
    G = (D / (h2 * h2)) * (lam + (D + r * dD) / h2 - 3.0 * r * r * D / (h2 * h2))
    return K_over_h2 * K_over_h2 - G

def compute_Z_lm(omega, a, ell, l=2, m=2, r_plus=None, r_max=None):
    """
    Integrate radial ODE from near r_+ to r_max in coordinate r using DOP853
    with log-shifted variable y = ln(r - r_+) near horizon, or directly in r*.
    Integrating in r* handles the horizon and infinity cleanly!
    """
    if r_plus is None:
        _, r_plus, _, _, _, _ = horizons_and_ergo(a, ell)
    Om_H = a / (r_plus * r_plus + a * a)
    k_H = omega - m * Om_H
    A_lm = spheroidal_A_lm(l, m, a * omega)
    lam = A_lm + (a * omega)**2 - 2.0 * a * m * omega

    if r_max is None:
        r_max = max(180.0, 20.0 / max(omega, 0.05))

    # Start slightly outside horizon where Delta is small but > 0
    # Choose eps so that |G| / k_H^2 << 1
    eps = min(1e-5, 1e-4 * r_plus)
    r0 = r_plus + eps
    D0 = Delta(r0, a, ell)
    # Safeguard near-extremal tiny D0
    while D0 < 1e-12 and eps < 1e-2:
        eps *= 2.0
        r0 = r_plus + eps
        D0 = Delta(r0, a, ell)

    # First-order corrected initial condition at r0:
    # u = exp(-i k_H r*), v = du/dr* = (-i k_H + c1 * D0) u
    # Actually simple plane wave u=1, v=-i k_H is accurate when G0 << k_H^2
    # Add leading order WKB correction for extra precision
    V0 = V_eff_s0(r0, omega, a, ell, l, m, lam)
    if V0 > 0:
        q0 = np.sign(k_H) * np.sqrt(V0) if k_H != 0 else np.sqrt(V0)
        # Keep sign matching k_H (for k_H < 0, -i*k_H = +i*|k_H|)
        v0 = -1j * q0
    else:
        v0 = -1j * k_H

    # Integrate system in r using variable x = ln(r - r_plus) so that
    # dr/dx = (r - r_plus) and dr*/dx = (r - r_plus) * h^2 / Delta
    # This avoids stiff step-size issues and terminates at exact x_max = ln(r_max - r_plus)!
    def rhs(x, state):
        u_r, u_i, v_r, v_i = state
        r = r_plus + np.exp(x)
        h2 = r * r + a * a
        D = Delta(r, a, ell)
        fac = np.exp(x) * h2 / D
        V = V_eff_s0(r, omega, a, ell, l, m, lam)
        # du/dx = fac * v, dv/dx = -fac * V * u
        return [fac * v_r, fac * v_i, -fac * V * u_r, -fac * V * u_i]

    x0 = np.log(eps)
    x_max = np.log(r_max - r_plus)
    y0 = [1.0, 0.0, v0.real, v0.imag]

    sol = integrate.solve_ivp(
        rhs, (x0, x_max), y0, method='DOP853', rtol=1e-9, atol=1e-11
    )
    if not sol.success:
        return np.nan, np.nan

    u = sol.y[0, -1] + 1j * sol.y[1, -1]
    v = sol.y[2, -1] + 1j * sol.y[3, -1]  # du/dr* at r_max

    # Match to outgoing/ingoing waves including 1/r and 1/r^2 asymptotic corrections
    # u_out(r) = exp(+i omega r*) * (1 + c1/r + c2/r^2)
    # Using V_eff(r) = omega^2 - 2 a m omega / r^2 - l(l+1)/r^2 + O(1/r^3)
    # For u ~ exp(+i w r*) (1 + c1/r + c2/r^2):
    # u' / u = i w + (-c1/r^2 - 2c2/r^3)/(1 + c1/r + c2/r^2)
    # From u'' + V u = 0 with V = w^2 + v2/r^2 + v3/r^3:
    # 2 i w (-c1/r^2) + v2/r^2 = 0 => c1 = -i v2 / (2 w)
    # For exact 1/r^2 coefficient in V_eff:
    # V_eff = w^2 - (2 a m w + lam)/r^2 + ...
    # Note: -lam - 2 a m w = -(A_lm + a^2 w^2)
    r = r_max
    V_inf = V_eff_s0(r, omega, a, ell, l, m, lam)
    # Local effective wavenumber with 1/r expansion:
    # du/dr* = i k_out u for outgoing, -i k_out u for ingoing (leading + 1/r^2)
    mu = A_lm + (a * omega)**2 - 2.0 * a * m * omega + 2.0 * a * m * omega
    # More accurately, V_eff = omega^2 - C2/r^2 - C3/r^3
    # Let f_out = 1 + c1/r + c2/r^2, with c1 = i*mu/(2*omega), c2 = (2*i*c1 - mu*c1)/(4*i*omega)
    # Wait: d/dr*(f_out) ~ df_out/dr = -c1/r^2 - 2 c2/r^3
    # d^2/dr*^2(f_out) ~ +2 c1/r^3
    # (u_out'' + V u_out)/exp(i w r*) = 2 i w (-c1/r^2 - 2 c2/r^3) + (2 c1/r^3) - (mu/r^2)(1 + c1/r) = 0
    # => c1 = i * mu / (2 * omega)
    # => c2 = (2 - mu) * c1 / (4 i omega) = (2 - mu) * mu / (8 * omega^2)
    # Note: include O(1/r^2) from G(r): (D+rD')/h^2 - 3r^2D/h^4 = 3 - 3 + O(1/r) = 2M/r, so G ~ lam/r^2 + 2M/r^3
    c1 = 1j * mu / (2.0 * omega)
    c2 = (2.0 - mu) * mu / (8.0 * omega * omega)
    # Outgoing wave: f_+ = 1 + c1/r + c2/r^2, df_+/dr* = (D/h2) * (-c1/r^2 - 2 c2/r^3)
    # Ingoing wave: f_- = conj(f_+)
    D_end = Delta(r, a, ell)
    h2_end = r * r + a * a
    drdrstar = D_end / h2_end
    fp = 1.0 + c1 / r + c2 / (r * r)
    dfp = drdrstar * (-c1 / (r * r) - 2.0 * c2 / (r**3))
    # Logarithmic derivatives:
    # u_out'/u_out = i*omega + dfp/fp
    # u_in'/u_in   = -i*omega + conj(dfp/fp)
    lp = 1j * omega + dfp / fp
    lm = np.conj(lp)
    # u = A_out*e^{...}*fp + A_in*e^{-...}*fm
    # v = A_out*lp*... + A_in*lm*...
    # Solve 2x2 for (B_out, B_in) where |B| = |A| * |fp|
    B_out = (v - lm * u) / (lp - lm)
    B_in = (lp * u - v) / (lp - lm)
    A_out_sq = abs(B_out)**2 / abs(fp)**2
    A_in_sq = abs(B_in)**2 / abs(fp)**2
    # Note: for exact flux conservation, |A_in|^2 - |A_out|^2 = k_H / omega
    flux_err = (A_in_sq - A_out_sq) - (k_H / omega)
    Z = A_out_sq / A_in_sq - 1.0
    return Z, flux_err

def main():
    print("=" * 80)
    print("WAVE 16: EXACT s=0, l=m=2 SUPERRADIANT AMPLIFICATION Z_22(omega)")
    print("Comparing Kerr (ell/M=0) vs near-extremal F_5^PF (ell/M = 0.98 * ell_max)")
    print("=" * 80)

    # First benchmark Kerr at a/M = 0.99 (known classic result: Z_max ~ 0.37%-0.41% for s=0, l=m=2)
    print("\n--- Benchmark: Kerr a/M = 0.99, s=0, l=m=2 (Press-Teukolsky ~0.37% peak) ---")
    _, rpK99, omK99, _, _, _ = horizons_and_ergo(0.99, 0.0)
    print(f"Kerr a=0.99: r_+={rpK99:.6f}, Omega_H={omK99:.6f}, 2*Omega_H={2*omK99:.6f}")
    for w_frac in [0.50, 0.70, 0.80, 0.85, 0.90, 0.93, 0.96, 0.98, 0.99]:
        w = w_frac * 2.0 * omK99
        Z, ferr = compute_Z_lm(w, 0.99, 0.0, l=2, m=2, r_plus=rpK99)
        print(f"  w/2Om_H={w_frac:.2f} (wM={w:.5f}): Z_22 = {Z*100:+.5f}%  (flux_err={ferr:+.2e})")

    # Now compare all three spins: a/M = 0.70, 0.90, 0.99
    print("\n" + "=" * 80)
    print("COMPARISON TABLE: MAX SUPERRADIANT AMPLIFICATION Z_22,max (s=0, l=m=2)")
    print("=" * 80)
    summary_rows = []
    for a in [0.70, 0.90, 0.99]:
        ell_max = optimize.brentq(lambda e: find_extremal_a(e)[0] - a, 0.0, 0.80, xtol=1e-12)
        for label, ell in [("Kerr", 0.0), ("F5_PF (50% ell_max)", 0.50 * ell_max),
                           ("F5_PF (90% ell_max)", 0.90 * ell_max),
                           ("F5_PF (98% ell_max)", 0.98 * ell_max)]:
            _, rp, omH, _, _, _ = horizons_and_ergo(a, ell)
            # Scan w in [0.60, 0.995] * 2*omH to find peak
            fracs = np.linspace(0.60, 0.99, 40)
            Zs = []
            max_ferr = 0.0
            for f in fracs:
                w = f * 2.0 * omH
                Z, ferr = compute_Z_lm(w, a, ell, l=2, m=2, r_plus=rp)
                Zs.append(Z)
                max_ferr = max(max_ferr, abs(ferr))
            Zs = np.array(Zs)
            idx = np.nanargmax(Zs)
            # Refine around peak
            f_lo = fracs[max(0, idx - 2)]
            f_hi = fracs[min(len(fracs) - 1, idx + 2)]
            res = optimize.minimize_scalar(
                lambda f: -compute_Z_lm(f * 2.0 * omH, a, ell, l=2, m=2, r_plus=rp)[0],
                bounds=(f_lo, f_hi), method='bounded', options={'xatol': 1e-4}
            )
            Z_peak = -res.fun
            w_peak = res.x * 2.0 * omH
            _, ferr_peak = compute_Z_lm(w_peak, a, ell, l=2, m=2, r_plus=rp)
            summary_rows.append((a, label, ell, rp, omH, 2*omH, w_peak, res.x, Z_peak, max_ferr))
            print(f"a={a:.2f} | {label:19s} | ell={ell:.5f} | Om_H={omH:.5f} | "
                  f"w_pk={w_peak:.5f} ({res.x:.3f}*2Om_H) | Z_max={Z_peak*100:+.5f}% | max|ferr|={max_ferr:.1e}")

    # Print detailed spectrum at a/M = 0.99 for Kerr vs F_5^PF (98% ell_max)
    print("\n" + "=" * 80)
    print("DETAILED SPECTRUM Z_22(omega) AT a/M = 0.99: KERR vs F_5^PF (ell/M = 0.029580)")
    print("=" * 80)
    ell_99 = 0.98 * optimize.brentq(lambda e: find_extremal_a(e)[0] - 0.99, 0.0, 0.80, xtol=1e-12)
    _, rpK, omK, _, _, _ = horizons_and_ergo(0.99, 0.0)
    _, rpP, omP, _, _, _ = horizons_and_ergo(0.99, ell_99)
    print(f"{'omega*M':>9} | {'Z_22^Kerr (%)':>14} | {'Z_22^PF (%)':>14} | {'Note'}")
    print("-" * 60)
    for w in np.linspace(0.50, 1.00, 11):
        ZK = compute_Z_lm(w, 0.99, 0.0, r_plus=rpK)[0] if w < 2*omK else np.nan
        ZP = compute_Z_lm(w, 0.99, ell_99, r_plus=rpP)[0] if w < 2*omP else np.nan
        zks = f"{ZK*100:+.5f}%" if not np.isnan(ZK) else "abs (>2OmH)"
        zps = f"{ZP*100:+.5f}%" if not np.isnan(ZP) else "abs (>2OmH)"
        note = "PF-only SR" if (np.isnan(ZK) and not np.isnan(ZP)) else ""
        print(f"{w:9.4f} | {zks:>14} | {zps:>14} | {note}")

    # Ratio table
    print("\n" + "=" * 80)
    print("ENHANCEMENT RATIO Z_22,max(F_5^PF, 98% ell_max) / Z_22,max(Kerr)")
    print("=" * 80)
    for a in [0.70, 0.90, 0.99]:
        zk = [r[8] for r in summary_rows if r[0] == a and r[1] == "Kerr"][0]
        zp = [r[8] for r in summary_rows if r[0] == a and r[1] == "F5_PF (98% ell_max)"][0]
        print(f"a/M = {a:.2f}: Kerr = {zk*100:.5f}%, F5_PF(98%) = {zp*100:.5f}%, Ratio = {zp/zk:.3f}x")

if __name__ == "__main__":
    main()
