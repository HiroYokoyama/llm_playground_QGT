import numpy as np
from scipy.optimize import brentq

# Exact analytical K(0) for Ansatz (b) and critical r_min/r_- for Q4(r) > 0
for M, ell in [(10.0, 1.0), (100.0, 1.0)]:
    rp = 2.0 * M
    rm = (2.0 * ell**2 * M)**(1.0/3.0)
    rmin = 0.5 * rm
    K0_b = 96.0 * M**2 * rmin**2 / (rm**6 * rp**2)
    print(f"M={M:5.1f}: r_-={rm:.6f}, r_min={rmin:.6f}, exact K_b(0) = {K0_b:.6e}, exact K_CR(0) = {24.0/ell**4:.6f}")

    # Binary search for max pole-free fraction f = r_min / r_-
    def min_Q4(frac):
        rn = frac * rm
        rgrid = np.linspace(0.0, rm, 50000)
        Q = (rgrid - rm)**3 * (rgrid - rp) + 2.0 * M * rgrid**2 * (rgrid - rn)
        return float(np.min(Q))
    
    f_crit = brentq(min_Q4, 0.5, 0.99, xtol=1e-12)
    print(f"  Max pole-free r_min / r_- = {f_crit:.8f} (r_min,crit = {f_crit*rm:.6f})")

    # Check K(0) for exact double-check in Ansatz (b) as M -> inf
    # With rm = (2 ell^2 M)^(1/3), rp = 2M, rmin = f * rm:
    # K_b(0) = 96 M^2 f^2 rm^2 / (rm^6 * 4 M^2) = 24 f^2 / rm^4 = 24 f^2 / (2 ell^2 M)^(4/3)
    print(f"  Scaling check: 24 * f^2 / rm^4 = {24.0 * 0.5**2 / rm**4:.6e}")
    
    # Exact Kretschmann jump comparison for Wave 4 F_hyb,2 at alpha = 8*ell^2:
    # At r_min = (2 ell^2 M)^(1/3), F_hyb2(r_min) = 1.
    # For dust interior at same radius: rho_dust = 3M / (4 pi r_min^3)
    # 8 pi rho_dust = 6M / r_min^3 = 3 / ell^2
    # K_FLRW(k=0) = 60 M^2 / r_min^6 = 15 / ell^4
    # K_ext(r_min) for F_hyb2 = 9/(4 ell^4) = 2.25 / ell^4 -> 2.25 / 15 = 3/20 = 0.15
    # What about Wave 4's LMYZ jump? In LMYZ / Hayward (alpha=0), K_ext(r_min) / K_dS(r_min)?
    # Check ratio of K_b(r_min) to 3/(ell^4) etc:
    
    # Power-law instability check: near r_-, F(r) ~ (1/6) F'''(r_-) (r - r_-)^3
    # For F_CR (r_- = ell):
    d3_cr_ell = 6.0 * ell**2 * (ell - rp) / (ell**3 * (2*M*ell**2 + ell**2 * rp))
    # For F_CR (r_- = Hayward):
    d3_cr_hay = 6.0 * ell**2 * (rm - rp) / (rm**3 * (2*M*ell**2 + rm**2 * rp))
    # For F_IE-hyb (r_- = Hayward, r_min = 0.5*rm):
    d3_b = 3.0 * (rm - rp) / (M * rm**2 * (rm - rmin))
    print(f"  F'''(r_-): CR(ell)={d3_cr_ell:.6e} | CR(Hay)={d3_cr_hay:.6e} | IE-hyb(0.5*r_-)={d3_b:.6e}")
    
    # Outer horizon deviation |r_+ - 2M| and kappa_+ / kappa_Schw:
    # In both CR and IE-hyb we set r_+ = 2M exactly!
    # Check asymptotic O(r^-2) coefficient c_2_eff where F(r) = 1 - 2M/r + c_2_eff / r^2 + ...
    c2_cr_ell = -3*ell*(-2*M + 3*ell + rp) - rp*(-2*M + 3*ell + rp) + (2*M - 3*ell - rp)**2 - ell**3*rp/ell**2
    c2_cr_hay = -3*rm*(-2*M + 3*rm + rp) - rp*(-2*M + 3*rm + rp) + (2*M - 3*rm - rp)**2 - rm**3*rp/ell**2
    c2_b = 2*M*rmin - 3*rm*(-2*M + 3*rm + rp) - rp*(-2*M + 3*rm + rp) + (2*M - 3*rm - rp)**2
    print(f"  Asymptotic O(1/r^2) coeff: CR(ell)={c2_cr_ell:.4f} | CR(Hay)={c2_cr_hay:.4f} | IE-hyb={c2_b:.4f}")
    print(f"  (Note: nonzero O(1/r^2) mimics an effective charge Q_eff^2 = c_2_eff!)")
