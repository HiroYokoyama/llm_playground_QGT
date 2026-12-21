import numpy as np
from scipy.optimize import minimize_scalar

# Exact Kerr (s=-2, l=2, m=2, n=0) fundamental QNMs from Berti et al. (2009) / Leaver continued fraction
# Format: M * omega = (omega_R, -omega_I) with omega_I > 0 meaning damping exp(-omega_I * t)
KERR_QNM_220 = {
    0.00: (0.37367, 0.08896),
    0.70: (0.53260, 0.08079),
    0.90: (0.67161, 0.06487),
    0.99: (0.87089, 0.02939),
}

def check_kerr_params():
    print("=== Kerr Background Parameters (M=1) ===")
    print(f"{'a':>6} {'r_+':>8} {'r_-':>8} {'Omega_H':>9} {'kappa':>9} {'T_H':>9} {'lmax_KN':>9} {'wR':>9} {'wI':>9} {'m*OmH':>9}")
    for a, (wR, wI) in KERR_QNM_220.items():
        rp = 1.0 + np.sqrt(1.0 - a**2)
        rm = 1.0 - np.sqrt(1.0 - a**2)
        OmH = a / (rp**2 + a**2)
        kappa = (rp - rm) / (2.0 * (rp**2 + a**2))
        TH = kappa / (2.0 * np.pi)
        lmax_kn = np.sqrt(1.0 - a**2)
        print(f"{a:6.2f} {rp:8.4f} {rm:8.4f} {OmH:9.5f} {kappa:9.5f} {TH:9.5f} {lmax_kn:9.5f} {wR:9.5f} {wI:9.5f} {2*OmH:9.5f}")

def check_f5_ansatze():
    """Compare common rotating regular BH Delta(r) deformations at a=0.99."""
    a = 0.99
    print("\n=== Candidate F5^PF Horizonless Thresholds l_max(a=0.99) ===")
    # 1. Kerr-like with l^2: r^2 - 2r + a^2 + l^2 = 0 => l_max = sqrt(1 - a^2)
    print(f"1. Delta = r^2 - 2r + a^2 + l^2:       l_max(0.99) = {np.sqrt(1-a**2):.5f}")
    # 2. Bardeen-like: m(r) = r^3 / (r^2 + l^2)^(3/2)
    def min_bardeen(l):
        res = minimize_scalar(lambda r: r**2 - 2*r**4/(r**2 + l**2)**1.5 + a**2, bounds=(0.5, 2.0), method='bounded')
        return res.fun
    # binary search for l_max
    lo, hi = 0.0, 0.5
    for _ in range(50):
        mid = 0.5*(lo+hi)
        if min_bardeen(mid) > 0: hi = mid
        else: lo = mid
    print(f"2. Bardeen m(r)=r^3/(r^2+l^2)^(3/2):   l_max(0.99) = {lo:.5f}")
    # 3. Hayward-like: m(r) = r^3 / (r^3 + 2 l^2)
    def min_hayward(l):
        res = minimize_scalar(lambda r: r**2 - 2*r**4/(r**3 + 2*l**2) + a**2, bounds=(0.5, 2.0), method='bounded')
        return res.fun
    lo, hi = 0.0, 0.5
    for _ in range(50):
        mid = 0.5*(lo+hi)
        if min_hayward(mid) > 0: hi = mid
        else: lo = mid
    print(f"3. Hayward m(r)=r^3/(r^3+2 l^2):       l_max(0.99) = {lo:.5f}")
    # 4. Simpson-Visser / exponential: m(r) = exp(-l/r)
    def min_exp(l):
        res = minimize_scalar(lambda r: r**2 - 2*r*np.exp(-l/r) + a**2, bounds=(0.5, 2.0), method='bounded')
        return res.fun
    lo, hi = 0.0, 0.5
    for _ in range(50):
        mid = 0.5*(lo+hi)
        if min_exp(mid) > 0: hi = mid
        else: lo = mid
    print(f"4. Exp m(r)=exp(-l/r):                 l_max(0.99) = {lo:.5f}")
    # 5. Fan-Wang / F5^PF: m(r) = r / (r + l) (so Delta = r^2 - 2r^2/(r+l) + a^2)
    def min_fw(l):
        res = minimize_scalar(lambda r: r**2 - 2*r**2/(r+l) + a**2, bounds=(0.5, 2.0), method='bounded')
        return res.fun
    lo, hi = 0.0, 0.5
    for _ in range(50):
        mid = 0.5*(lo+hi)
        if min_fw(mid) > 0: hi = mid
        else: lo = mid
    print(f"5. F5-like m(r)=r/(r+l):               l_max(0.99) = {lo:.5f}")
    # Check Delta_t_echo for l=0.05 at a=0.99 in ansatz 5 (horizonless since l_max ~ 0.010)
    l = 0.05
    r_grid = np.linspace(0.0, 2.5, 50000)
    delta_fw = r_grid**2 - 2*r_grid**2/(r_grid+l) + a**2
    integrand = (r_grid**2 + a**2) / delta_fw
    dt_0_to_25 = 2.0 * np.trapezoid(integrand, r_grid)
    print(f"   -> F5-like at a=0.99, l=0.05: min(Delta)={delta_fw.min():.5f}, 2*int_0^2.5 = {dt_0_to_25:.3f} M")
    # Also check from r=0 to r_peak ~ 1.3
    mask = r_grid <= 1.5
    print(f"   -> F5-like at a=0.99, l=0.05: 2*int_0^1.5 = {2.0*np.trapezoid(integrand[mask], r_grid[mask]):.3f} M")
    # Also check Kerr-like with l^2 + l=0.05 vs l_P
    # And check Bardeen at l=0.05
    delta_bd = r_grid**2 - 2*r_grid**4/(r_grid**2 + l**2)**1.5 + a**2
    print(f"   -> Bardeen at a=0.99, l=0.05: min(Delta)={delta_bd.min():.5f}")

if __name__ == "__main__":
    check_kerr_params()
    check_f5_ansatze()
