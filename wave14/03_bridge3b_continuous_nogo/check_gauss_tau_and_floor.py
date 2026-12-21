"""
Targeted verification for Wave 14 Bridge 3B:
1. Cutoff convergence of N_neg(rho) and N_neg(ImF) for BDG L=4 and Gauss-tau K=5 c4=+0.2.
2. Exact Bessel-damped profile family f(u) = e^{-a sqrt(u)} J0(w u^{1/4}) P(u^{1/2})
   with exact M(1/2) = M(1) = M(3/2) = 0 enforced numerically.
"""

import numpy as np
import scipy.special as sp
from scipy import integrate, optimize
import wave14_bridge3b as w14

print("=== 1. CUTOFF CONVERGENCE CHECK (s_max = 60, 180, 400, 800) ===")
C_bdg = w14.solve_exact_3moments(1.0, 1.0, 1.0, [])
C_gt  = w14.solve_exact_3moments(1.0, 0.5, 0.5, [0.2])

for name, coeffs, a, beta, gamma in [
    ("BDG L=4", C_bdg, 1.0, 1.0, 1.0),
    ("Gauss-tau K=5 c4=+0.2", C_gt, 1.0, 0.5, 0.5),
]:
    print(f"\n{name}:")
    for s_max in [60.0, 180.0, 400.0, 800.0]:
        sg = np.geomspace(1e-3, s_max, 1200)
        met = w14.compute_spectral_metrics(coeffs, a, beta, gamma, sg)
        print(f"  s_max={s_max:5.0f}: N_neg(rho)={met['N_neg_rho']:.5f}, N_neg(ImF)={met['N_neg_im']:.5f}, SumRule={met['sum_rule_res']:+.5f}")

print("\n=== 2. BESSEL-DAMPED PROFILE FAMILY: f(u) = e^{-a u^0.5} J0(w u^0.25) sum_{k=0}^3 c_k u^{0.5 k} ===")
def solve_bessel_damped(a, w_osc):
    # M(s) = int_0^inf u^{s-1} e^{-a sqrt(u)} J0(w u^{1/4}) sum c_k u^{0.5 k} du
    # Let t = u^{1/4}, u = t^4, du = 4 t^3 dt
    # M(s) = 4 int_0^inf t^{4s - 1} e^{-a t^2} J0(w t) sum c_k t^{2k} dt
    def moment_basis(s, k):
        val, _ = integrate.quad(
            lambda t: 4.0 * (t ** (4.0*s - 1.0 + 2.0*k)) * np.exp(-a * t**2) * sp.j0(w_osc * t),
            0.0, np.inf, limit=250, epsabs=1e-12, epsrel=1e-10
        )
        return val
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for i, s in enumerate([0.5, 1.0, 1.5]):
        b[i] = -moment_basis(s, 0)
        for m in range(3):
            A[i, m] = moment_basis(s, m + 1)
    c123 = np.linalg.solve(A, b)
    coeffs = np.concatenate(([1.0], c123))
    # c0 and slope from M'(1) and M'(1.5)
    def Mprime(s):
        val = 0.0
        for k, c in enumerate(coeffs):
            mk, _ = integrate.quad(
                lambda t: 4.0 * (t ** (4.0*s - 1.0 + 2.0*k)) * (4.0 * np.log(max(t, 1e-300))) * np.exp(-a * t**2) * sp.j0(w_osc * t),
                0.0, np.inf, limit=250, epsabs=1e-12, epsrel=1e-10
            )
            val += c * mk
        return val
    c0 = -Mprime(1.0) / 32.0
    slope = Mprime(1.5) / 256.0
    return coeffs, c0, slope

for w_osc in [0.5, 1.0, 2.0, 3.0]:
    a = 1.0
    coeffs, c0, slope = solve_bessel_damped(a, w_osc)
    # Use composite Gauss-Legendre in t = u^{1/4}
    pts, wts = np.polynomial.legendre.leggauss(48)
    edges = np.array([0.0, 0.2, 0.8, 2.0, 4.0, 7.0])
    t_list, wt_list = [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        t_list.append(0.5*(e0+e1) + 0.5*(e1-e0)*pts)
        wt_list.append(0.5*(e1-e0)*wts)
    t = np.concatenate(t_list)
    wt = np.concatenate(wt_list)
    poly = sum(c * (t ** (2*k)) for k, c in enumerate(coeffs))
    f_t = np.exp(-a * t**2) * sp.j0(w_osc * t) * poly
    # tau^2 dtau = t^2 dt, and integral is (1/p) int t^2 K1(p t) f(t) dt
    s_grid = np.geomspace(1e-3, 180.0, 600)
    q = np.sqrt(s_grid)
    arg = np.outer(q, t)
    imF = (0.5 * np.pi / q) * (sp.j1(arg) @ (t**2 * f_t * wt)) / slope
    reF = ((0.5 * np.pi / q) * (sp.y1(arg) @ (t**2 * f_t * wt)) + c0) / slope
    rho = imF / (np.pi * np.maximum(reF**2 + imF**2, 1e-30))
    pos_r = np.trapezoid(np.maximum(0.0, rho), s_grid)
    neg_r = np.trapezoid(np.maximum(0.0, -rho), s_grid)
    n_neg_r = neg_r / (pos_r + neg_r)
    pos_i = np.trapezoid(np.maximum(0.0, imF), s_grid)
    neg_i = np.trapezoid(np.maximum(0.0, -imF), s_grid)
    n_neg_i = neg_i / (pos_i + neg_i)
    sr = (pos_i - neg_i) / (pos_i + neg_i)
    # Count sign changes
    sc = int(np.sum(np.diff(np.sign(f_t[f_t != 0])) != 0))
    print(f"  Bessel-damped (a=1, w={w_osc:.1f}): SC={sc} | N_neg(rho)={n_neg_r:.4f} | N_neg(ImF)={n_neg_i:.4f} | SumRule={sr:+.4f} | slope={slope:.5f}")
