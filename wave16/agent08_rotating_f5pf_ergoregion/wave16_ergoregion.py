#!/usr/bin/env python3
"""
Wave 16 Agent 8 — Script 4: Horizonless Ultra-Compact Ergoregion Instability
Solves the exact radial Klein-Gordon ODE (s=0) for horizonless Newman-Janis F_5^PF
objects with a > a_max(ell/M) (Delta(r) > 0 everywhere).
Checks:
  1. Existence of negative-energy trapping well: omega_-(r) = a*m/(r^2+a^2) - sqrt(G(r)) > 0
  2. Exact complex eigenfrequencies omega = omega_R + i*omega_I satisfying:
       - regular at r=0 (Dirichlet u(0)=0, or Neumann u'(0)=0)
       - purely outgoing at infinity: A_in(omega) = 0
  3. Instability growth rate Im(omega) > 0 and timescale tau_inst/M = 1/(Im(omega)*M)
"""
import numpy as np
from scipy import integrate, optimize
from wave16_f5pf_geometry import Delta, dDelta, find_extremal_a
from wave16_superradiance_s0 import spheroidal_A_lm, V_eff_s0

def omega_minus(r, a, ell, l, m, omega_ref=0.5):
    """Lower edge of the potential barrier; trapped negative-energy modes exist where omega_-(r) > 0."""
    A_lm = spheroidal_A_lm(l, m, a * omega_ref)
    lam = A_lm + (a * omega_ref)**2 - 2.0 * a * m * omega_ref
    h2 = r * r + a * a
    D = Delta(r, a, ell)
    dD = dDelta(r, a, ell)
    G = (D / (h2 * h2)) * (lam + (D + r * dD) / h2 - 3.0 * r * r * D / (h2 * h2))
    if G < 0:
        return a * m / h2
    return a * m / h2 - np.sqrt(G)

def A_in_horizonless(omega, a, ell, l=2, m=2, bc='dirichlet', r_max=60.0):
    """
    Integrate radial ODE from r=0 to r_max in coordinate r (no horizon singularity!)
    and return the ingoing wave amplitude A_in(omega) at infinity.
    Eigenmodes satisfy A_in(omega) = 0.
    """
    A_lm = spheroidal_A_lm(l, m, a * omega)
    lam = A_lm + (a * omega)**2 - 2.0 * a * m * omega

    def rhs(r, y):
        u, v = y  # v = du/dr*
        h2 = r * r + a * a
        D = Delta(r, a, ell)
        fac = h2 / D  # dr*/dr
        V = V_eff_s0(r, omega, a, ell, l, m, lam)
        return [fac * v, -fac * V * u]

    if bc == 'dirichlet':
        y0 = [0.0 + 0.0j, 1.0 + 0.0j]
    else:
        y0 = [1.0 + 0.0j, 0.0 + 0.0j]

    sol = integrate.solve_ivp(
        rhs, (0.0, r_max), y0, method='DOP853', rtol=1e-9, atol=1e-11
    )
    if not sol.success:
        return np.nan + 1j * np.nan

    u = sol.y[0, -1]
    v = sol.y[1, -1]

    # Asymptotic matching at r_max using 1/r, 1/r^2 expansion
    r = r_max
    mu = A_lm + (a * omega)**2
    c1 = 1j * mu / (2.0 * omega)
    c2 = (2.0 - mu) * mu / (8.0 * omega * omega)
    drdrstar = Delta(r, a, ell) / (r * r + a * a)
    fp = 1.0 + c1 / r + c2 / (r * r)
    dfp = drdrstar * (-c1 / (r * r) - 2.0 * c2 / (r**3))
    fm = 1.0 + np.conj(c1) / r + np.conj(c2) / (r * r)
    dfm = drdrstar * (-np.conj(c1) / (r * r) - 2.0 * np.conj(c2) / (r**3))
    # Note: for complex omega, outgoing is e^{+i w r*} * f_+(w), ingoing is e^{-i w r*} * f_+(-w)
    c1_m = -1j * mu / (2.0 * omega)
    c2_m = (2.0 - mu) * mu / (8.0 * omega * omega)
    fm = 1.0 + c1_m / r + c2_m / (r * r)
    dfm = drdrstar * (-c1_m / (r * r) - 2.0 * c2_m / (r**3))
    lp = 1j * omega + dfp / fp
    lm = -1j * omega + dfm / fm
    # u = B_out + B_in, v = lp B_out + lm B_in
    B_in = (lp * u - v) / (lp - lm)
    return B_in

def find_ergoregion_mode(a, ell, l=2, m=2, bc='dirichlet', w_scan=None, r_max=60.0):
    """
    Scan real omega to locate minima of |A_in(omega)| (resonances),
    then polish in the complex omega plane to find exact A_in(omega) = 0.
    """
    if w_scan is None:
        w_scan = np.linspace(0.08, 1.5, 160)
    vals = np.array([abs(A_in_horizonless(w, a, ell, l, m, bc, r_max)) for w in w_scan])
    # Find local minima of |A_in(w)|
    roots = []
    for i in range(1, len(w_scan) - 1):
        if vals[i] < vals[i-1] and vals[i] < vals[i+1]:
            w0 = w_scan[i]
            def fvec(vec):
                res = A_in_horizonless(vec[0] + 1j * vec[1], a, ell, l, m, bc, r_max)
                return [res.real, res.imag]
            # Try positive Im(w) seed first (ergoregion instability)
            for wi0 in [1e-4, 1e-3, -1e-4]:
                sol = optimize.root(fvec, [w0, wi0], method='hybr', tol=1e-10)
                if sol.success and np.linalg.norm(sol.fun) < 1e-6:
                    w_root = sol.x[0] + 1j * sol.x[1]
                    if w_root.real > 0.01:
                        # Avoid duplicates
                        if all(abs(w_root - r) > 1e-3 for r in roots):
                            roots.append(w_root)
                    break
    return sorted(roots, key=lambda z: -z.imag)

def main():
    print("=" * 84)
    print("WAVE 16: HORIZONLESS ULTRA-COMPACT ERGOREGION INSTABILITY (s=0, l=m=2)")
    print("Exact radial Klein-Gordon ODE: regular at r=0, purely outgoing at infinity")
    print("=" * 84)

    cases = [
        (0.99, 0.05, 2, 2, "Case A: a=0.99, ell=0.05 (just above a_max=0.975)"),
        (0.99, 0.10, 2, 2, "Case B: a=0.99, ell=0.10 (above a_max=0.917)"),
        (0.90, 0.35, 2, 2, "Case C: a=0.90, ell=0.35 (well above a_max=0.521)"),
    ]

    # 1. Potential well diagnostic
    print("\n--- 1. Negative-Energy Ergoregion Trapping Well Diagnostic ---")
    print(f"{'Case':>50} | {'max omega_-*M':>13} | {'r_well/M':>8} | {'Well?'}")
    print("-" * 82)
    rs = np.linspace(0.0, 4.0, 2000)
    for a, ell, l, m, desc in cases:
        wm_vals = np.array([omega_minus(r, a, ell, l, m, omega_ref=0.5) for r in rs])
        idx = np.argmax(wm_vals)
        wm_max = wm_vals[idx]
        r_well = rs[idx]
        print(f"{desc:>50} | {wm_max:+13.6f} | {r_well:8.4f} | {'YES (trapped)' if wm_max > 0 else 'NO'}")

    # 2. Solve for exact complex eigenfrequencies
    # Use r_max=50 for speed/stability (avoid exponential growth of outgoing wave when Im(w)<0,
    # and shrinking when Im(w)>0: for Im(w)>0, e^{-i w r*} = e^{+Im(w) r*} grows, so well-conditioned!)
    print("\n--- 2. Exact Complex Ergoregion Modes (s=0, l=m=2) ---")
    print("    (Note: Im(omega) > 0 => UNSTABLE growing mode, tau_inst/M = 1/(Im(omega)*M))")
    print(f"{'a/M':>5} {'ell/M':>6} {'BC':>9} | {'Re(w)*M':>10} {'Im(w)*M':>13} | {'tau_inst/M':>12} | {'Status'}")
    print("-" * 78)

    G_over_c3_Msun = 4.92549e-6  # seconds per solar mass (GM/c^3)

    for a, ell, l, m, desc in cases:
        for bc in ['dirichlet', 'neumann']:
            # Focus scan on the ergoregion frequency band (0.05 to 1.2)
            w_scan = np.linspace(0.05, 1.35, 220)
            roots = find_ergoregion_mode(a, ell, l=l, m=m, bc=bc, w_scan=w_scan, r_max=45.0)
            if not roots:
                print(f"{a:5.2f} {ell:6.3f} {bc:>9} | {'(none)':>10} {'-':>13} | {'-':>12} | No mode in scan")
            else:
                # Print top 2 modes (highest Im(omega))
                for w in roots[:2]:
                    if w.imag > 0:
                        tau = 1.0 / w.imag
                        tau_str = f"{tau:12.2f}"
                        status = "UNSTABLE"
                    else:
                        tau_str = f"{-1.0/w.imag:11.2f}d"
                        status = "damped"
                    print(f"{a:5.2f} {ell:6.3f} {bc:>9} | {w.real:10.6f} {w.imag:+13.6e} | {tau_str:>12} | {status}")

    # 3. Also check higher m (l=m=4) for Case A to show exponential suppression with m!
    print("\n--- 3. Multipole Check l=m=4 for Case A (a=0.99, ell=0.05, Dirichlet) ---")
    roots4 = find_ergoregion_mode(0.99, 0.05, l=4, m=4, bc='dirichlet',
                                  w_scan=np.linspace(0.3, 2.2, 240), r_max=40.0)
    for w in roots4[:3]:
        tag = "UNSTABLE" if w.imag > 0 else "damped"
        tau_s = f"{1.0/w.imag:.2e}" if w.imag > 0 else f"{-1.0/w.imag:.2e}d"
        print(f"  l=m=4: Re(w)*M = {w.real:.6f}, Im(w)*M = {w.imag:+.6e}, tau/M = {tau_s} ({tag})")

    # 4. Astrophysical timescale conversion note
    print("\n--- 4. Astrophysical Timescale Conversion ---")
    print(f"  1 M = {G_over_c3_Msun:.6e} s (for M = 1 M_sun)")
    print(f"  For M = 10 M_sun:  tau/M = 1e4 => {1e4 * 10 * G_over_c3_Msun:.4f} s")
    print(f"  For M = 10^6 M_sun: tau/M = 1e4 => {1e4 * 1e6 * G_over_c3_Msun:.1f} s ({1e4 * 1e6 * G_over_c3_Msun/3600:.2f} hr)")

if __name__ == "__main__":
    main()
