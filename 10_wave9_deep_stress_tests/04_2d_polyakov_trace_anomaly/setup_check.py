import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

M0 = 1.0
r_minus_target = 0.5

# 1. Hayward: f(r) = 1 - 2*M0*r^2 / (r^3 + 2*M0*l^2)
l2_H = 3.0 / 16.0
a3_H = 2.0 * M0 * l2_H  # 0.375

def m_H(r):
    return M0 * r**3 / (r**3 + a3_H)

def mp_H(r):
    return M0 * 3 * r**2 * a3_H / (r**3 + a3_H)**2

def mpp_H(r):
    num = 3 * M0 * a3_H * (2 * r * (r**3 + a3_H) - 6 * r**4)
    return num / (r**3 + a3_H)**3

def f_H(r):
    return 1.0 - 2.0 * m_H(r) / r

def fp_H(r):
    return -2.0 * mp_H(r) / r + 2.0 * m_H(r) / r**2

# 2. Static n=5 IE (generalized Hayward n=5): f(r) = 1 - 2*M0*r^4 / (r^5 + a^5)
# Require f(0.5) = 0 => 0.5^5 + a^5 = 2*M0*0.5^4 => a^5 = 3/32 = 0.09375
a5_F5 = 2.0 * M0 * (0.5**4) - 0.5**5

def m_F5(r):
    return M0 * r**5 / (r**5 + a5_F5)

def mp_F5(r):
    return M0 * 5 * r**4 * a5_F5 / (r**5 + a5_F5)**2

def mpp_F5(r):
    num = 5 * M0 * a5_F5 * (4 * r**3 * (r**5 + a5_F5) - 10 * r**8)
    return num / (r**5 + a5_F5)**3

def f_F5(r):
    return 1.0 - 2.0 * m_F5(r) / r

def fp_F5(r):
    return -2.0 * mp_F5(r) / r + 2.0 * m_F5(r) / r**2

print("=== Metric Diagnostics ===")
for name, f, fp, m, mp, mpp in [
    ("Hayward (n=3)", f_H, fp_H, m_H, mp_H, mpp_H),
    ("Static F5 (n=5)", f_F5, fp_F5, m_F5, mp_F5, mpp_F5),
]:
    r_minus = brentq(f, 0.1, 1.0)
    r_plus = brentq(f, 1.0, 2.5)
    k_minus = 0.5 * fp(r_minus)
    k_plus = 0.5 * fp(r_plus)
    # Check finite difference derivatives of m
    r_test = 0.7
    eps = 1e-6
    mp_fd = (m(r_test + eps) - m(r_test - eps)) / (2 * eps)
    mpp_fd = (m(r_test + eps) - 2*m(r_test) + m(r_test - eps)) / eps**2
    print(f"{name}: r- = {r_minus:.6f}, r+ = {r_plus:.6f}, kappa- = {k_minus:.6f}, kappa+ = {k_plus:.6f}")
    print(f"  m'(0.7) err = {abs(mp(r_test)-mp_fd):.2e}, m''(0.7) err = {abs(mpp(r_test)-mpp_fd):.2e}")
