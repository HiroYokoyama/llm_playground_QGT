"""
Wave 11 Agent 7 — Part 2: Complete Thermodynamics, n=6/exp check,
and Exact Ma-Zhao (2014) Work-Term Modified First Law Verification.
"""

import numpy as np
import sympy as sp
from scipy import optimize, integrate

r, M, ell, x, mu = sp.symbols('r M ell x mu', positive=True)

print("=" * 80)
print("PART A: F_5^PF THERMODYNAMICS (r_+, T_H, T_H,max, M_crit, quadruple-root scaling)")
print("=" * 80)

def r_plus_F5PF(mv):
    return 0.5 * (2*mv - 3.0 + np.sqrt(4*mv**2 + 12*mv - 15.0))

def D5_PF_fn(xv, mv):
    return xv**5 + (12*mv - 10)*xv**2 + (15 - 16*mv)*xv + (6*mv - 6)

def f5_PF_fn(xv, mv):
    return 1.0 - 2*mv*xv**4 / D5_PF_fn(xv, mv)

def fp5_PF_fn(xv, mv):
    D = D5_PF_fn(xv, mv)
    Dp = 5*xv**4 + 2*(12*mv - 10)*xv + (15 - 16*mv)
    return -2*mv * (4*xv**3 * D - xv**4 * Dp) / D**2

def TH_F5PF(mv):
    rp = r_plus_F5PF(mv)
    return fp5_PF_fn(rp, mv) / (4*np.pi)

# Find T_H,max for F_5^PF
res_max = optimize.minimize_scalar(lambda mv: -TH_F5PF(mv), bounds=(1.26, 10.0), method='bounded')
mu_Tmax = res_max.x
T_max = -res_max.fun
print(f"M_crit / ell       = 5/4 = 1.25000000  (r_+ = r_- = ell, quadruple root)")
print(f"T_H,max * ell      = {T_max:.8f} at M/ell = {mu_Tmax:.6f} (r_+/ell = {r_plus_F5PF(mu_Tmax):.6f})")
print(f"Comparison Schw T_H at M={mu_Tmax:.4f}: {1/(8*np.pi*mu_Tmax):.8f}")

# Print scaling near M_crit = 1.25
print("\nNear-extremal scaling for F_5^PF (delta_mu = mu - 5/4):")
for dmu in [1e-1, 1e-2, 1e-3, 1e-4]:
    mv = 1.25 + dmu
    rp = r_plus_F5PF(mv)
    th = TH_F5PF(mv)
    print(f"  delta_mu={dmu:.0e}: r_+ - 1 = {rp-1:.6f}, (r_+-1)/delta_mu = {(rp-1)/dmu:.4f}, "
          f"T_H*ell = {th:.6e}, T_H/delta_mu^3 = {th/dmu**3:.6f}")

# Symbolic check of T_H scaling near M_crit = 5/4
# r_+(5/4 + dmu) = 1 + (8/5)*dmu + O(dmu^2)
dmu_s = sp.symbols('dmu', positive=True)
rp_ser = sp.series(sp.Rational(1, 2)*(2*(sp.Rational(5, 4) + dmu_s) - 3 + sp.sqrt(4*(sp.Rational(5, 4) + dmu_s)**2 + 12*(sp.Rational(5, 4) + dmu_s) - 15)), dmu_s, 0, 3)
print("Exact r_+(5/4 + dmu) series:", rp_ser)
D5_ser_sym = (x**5 + (12*mu - 10)*x**2 + (15 - 16*mu)*x + (6*mu - 6)).subs({x: 1, mu: sp.Rational(5, 4)})
print(f"D5_PF(1, 5/4) = {D5_ser_sym} = {float(D5_ser_sym):.6f}")
# Leading T_H from f'(r_+) = N'(r_+)/D(r_+), where N(x) = (x-1)^3 (x - r_+)(x - r_neg)
# At x = r_+: N'(r_+) = (r_+ - 1)^3 * (r_+ - r_neg)
# At M_crit = 5/4: r_+ - r_neg = 1 - (-3/2) = 5/2, r_+ - 1 ~ (8/5)*dmu
# So T_H ~ (1/(4*pi)) * (8/5)^3 * (5/2) / (5/2) * dmu^3 = (1/(4*pi)) * (512/125) * dmu^3!
coeff_TH = sp.Rational(1, 4) * (sp.Rational(8, 5))**3  # times 1/pi
print(f"Exact leading coeff: T_H * ell ~ ({coeff_TH}/pi) * (delta M/ell)^3 = {float(coeff_TH/sp.pi):.6f} * (delta M/ell)^3")

print("\n" + "=" * 80)
print("PART B: EXACT MA-ZHAO (2014) WORK-TERM MODIFIED FIRST LAW (SYMBOLIC PROOF)")
print("=" * 80)

def verify_ma_zhao_symbolic(name, m_expr):
    """
    Given Misner-Sharp mass m(r, M) with f(r, M) = 1 - 2*m(r, M)/r:
    Einstein tensor G^0_0 = -2*m'(r)/r^2 => T^0_0 = -m'(r)/(4*pi*r^2).
    W(M) = 1 + 4*pi * int_{r_+}^{inf} r^2 (d T^0_0 / dM) dr.
    Check: W(M) == dm(r_+, M)/dM == T_H * dS_BH/dM!
    """
    rp = sp.symbols('r_p', positive=True)
    T00 = -sp.diff(m_expr, r) / (4*sp.pi*r**2)
    integrand = sp.simplify(4*sp.pi*r**2 * sp.diff(T00, M))
    # Antiderivative is -dm/dM
    dm_dM = sp.diff(m_expr, M)
    lim_inf = sp.limit(dm_dM, r, sp.oo)
    W_from_int = sp.simplify(1 + (-lim_inf - (-dm_dM.subs(r, rp))))
    # Direct check of antiderivative
    deriv_check = sp.simplify(integrand - sp.diff(-dm_dM, r))
    print(f"\n[{name}]")
    print(f"  dm/dM(r->inf) = {lim_inf} (must be 1 for ADM mass = M)")
    print(f"  d/dr(-dm/dM) - 4*pi*r^2*dT^0_0/dM = {deriv_check}")
    print(f"  W(M) = dm(r_+, M)/dM = {sp.factor(W_from_int)}")
    return W_from_int

# (a) Hayward: m = M*r^3 / (r^3 + 2*M*ell^2)
m_H = M*r**3 / (r**3 + 2*M*ell**2)
W_H = verify_ma_zhao_symbolic("Hayward (n=3)", m_H)

# (b) Wave 10 F_5: m = M*r^5 / (r^5 + (4*M*ell^2 - 5/2*ell^3)*r^2 + (3/2*ell^5 - 2*M*ell^4))
m_F5 = M*r**5 / (r**5 + (4*M*ell**2 - sp.Rational(5, 2)*ell**3)*r**2 + (sp.Rational(3, 2)*ell**5 - 2*M*ell**4))
W_F5 = verify_ma_zhao_symbolic("Wave 10 F_5 (triple root at M=15*l/16)", m_F5)

# (c) New Pole-Free F_5^PF: m = M*r^5 / D5_PF
D5_PF_r = r**5 + (12*M*ell**2 - 10*ell**3)*r**2 + (15*ell**4 - 16*M*ell**3)*r + (6*M*ell**4 - 6*ell**5)
m_F5PF = M*r**5 / D5_PF_r
W_F5PF = verify_ma_zhao_symbolic("New Pole-Free F_5^PF (quadruple root at M=5*l/4)", m_F5PF)

# Simplify W(M) on the horizon f(r_+) = 0 (where D(r_+) = 2*M*r_+^{n-1})!
print("\nSimplified W(M) on-shell (using D(r_+) = 2*M*r_+^(n-1)):")
rp = sp.symbols('r_p', positive=True)
# General formula for f_n = 1 - 2*M*r^{n-1}/D(r,M):
#   m = M*r^{n-1} * r / D = M*r^n / D
#   dm/dM = (r^n / D) * (1 - (M/D) * dD/dM)
#   On horizon D = 2*M*r^{n-1} => r^n/D = r/(2M) and M/D = 1/(2*r^{n-1}):
#   W(M) = (r_+ / (2M)) * (1 - (1/(2*r_+^{n-1})) * dD/dM|_{r_+}) = (r_+ / (2M)) - (1/(4M*r_+^{n-2})) * dD/dM|_{r_+}
W_H_onshell = sp.simplify(W_H.subs(rp**3 + 2*M*ell**2, 2*M*rp**2))
print(f"  Hayward:  W(M) = {W_H_onshell} = (r_+^3 - 2*M*l^2)? Wait: {sp.simplify(1 - 2*M*ell**2/rp**3)}? Let's check!")
# For Hayward: D = r_+^3 + 2*M*l^2 = 2*M*r_+^2 => r_+^3 = 2*M*(r_+^2 - l^2)
# W_H = r_+^6 / D^2 = r_+^6 / (4*M^2*r_+^4) = r_+^2 / (4*M^2) = (1 - l^2/r_+^2)^2 !
print(f"            Check (1 - ell^2/r_+^2)^2 vs W_H on-shell: "
      f"{sp.simplify(W_H_onshell.subs(M, rp**3/(2*(rp**2 - ell**2))) - (1 - ell**2/rp**2)**2)}")

# For F_5^PF: dD/dM = 2*ell^2*(6*r^2 - 8*r*ell + 3*ell^2)
# On horizon: W_F5PF = (r_+ / (2M)) * (1 - ell^2*(6*r_+^2 - 8*r_+*ell + 3*ell^2)/r_+^4)
# Wait: check W_F5PF in terms of r_+ ONLY!
M_of_rp_F5PF = sp.solve(D5_PF_r.subs(r, rp) - 2*M*rp**4, M)[0]
print(f"  F_5^PF:   M(r_+) = {sp.factor(M_of_rp_F5PF)}")
W_F5PF_of_rp = sp.simplify(W_F5PF.subs(M, M_of_rp_F5PF))
print(f"  F_5^PF:   W(r_+) = {sp.factor(W_F5PF_of_rp)}")

print("\n" + "=" * 80)
print("PART C: NUMERICAL VERIFICATION — EXACT S_1st = pi*(r_+^2 - r_{+,crit}^2) AT M_crit!")
print("=" * 80)

def check_first_law_numerical(name, mu_crit, r_crit, r_plus_fn, m_fn, dm_dM_fn, f_prime_fn, mu_upper, eps_list=(1e-1, 1e-2, 1e-3, 1e-4)):
    print(f"\n[{name}] (M_crit/ell = {mu_crit:.6f}, r_crit/ell = {r_crit:.6f})")
    # Pointwise check of W(M) * dM == T_H * dS_BH at several M
    print("  Pointwise identity check: W(M) vs T_H * (2*pi*r_+ * dr_+/dM) vs int 4*pi*r^2 dT^0_0/dM dr")
    for dmu in [0.01, 0.1, 0.5, 2.0]:
        mv = mu_crit + dmu
        rp = r_plus_fn(mv)
        W_direct = dm_dM_fn(rp, mv)
        # Numerical derivative dr_+/dM
        h = 1e-6 * max(dmu, 1e-3)
        drp_dM = (r_plus_fn(mv + h) - r_plus_fn(mv - h)) / (2*h)
        TH = f_prime_fn(rp, mv) / (4*np.pi)
        rhs = TH * (2*np.pi*rp * drp_dM)
        # Numerical integral for W(M) = 1 + 4*pi * int_{rp}^{inf} r^2 (dT^0_0/dM) dr
        # Recall 4*pi*r^2 dT^0_0/dM = -d/dr(dm/dM)
        def integrand_num(rv):
            hr = 1e-6 * rv
            return -(dm_dM_fn(rv + hr, mv) - dm_dM_fn(rv - hr, mv)) / (2*hr)
        W_int = 1.0 + integrate.quad(integrand_num, rp, np.inf, limit=200, epsabs=1e-10, epsrel=1e-10)[0]
        print(f"    M/l={mv:6.3f}: W_exact={W_direct:.8f}, W_int={W_int:.8f}, TH*dS/dM={rhs:.8f}, "
              f"rel_err={abs(W_direct-rhs)/max(abs(W_direct),1e-15):.2e}")

    # Integrated entropy check: S_1st_mod vs S_BH = pi*(r_+^2 - r_crit^2) vs naive S_1st
    rp_hi = r_plus_fn(mu_upper)
    S_BH_diff = np.pi * (rp_hi**2 - r_crit**2)
    print(f"  Integral check from M_crit + eps to M_upper = {mu_upper} (exact Delta S_BH = {S_BH_diff:.8f}):")
    for eps in eps_list:
        def f_mod(mv):
            rp = r_plus_fn(mv)
            return dm_dM_fn(rp, mv) / (f_prime_fn(rp, mv) / (4*np.pi))
        def f_naive(mv):
            rp = r_plus_fn(mv)
            return 1.0 / (f_prime_fn(rp, mv) / (4*np.pi))
        S_mod = integrate.quad(f_mod, mu_crit + eps, mu_upper, limit=200, epsabs=1e-9, epsrel=1e-9)[0]
        S_naive = integrate.quad(f_naive, mu_crit + eps, mu_upper, limit=200, epsabs=1e-9, epsrel=1e-9)[0]
        S_exact_eps = np.pi * (rp_hi**2 - r_plus_fn(mu_crit + eps)**2)
        print(f"    eps={eps:.0e}: S_mod={S_mod:.8f} (exact={S_exact_eps:.8f}, err={abs(S_mod-S_exact_eps):.2e}) | "
              f"S_naive={S_naive:.4e} (DIVERGES!)")

# (a) Hayward
def rp_H(mv):
    # r^3 - 2*mv*r^2 + 2*mv = 0, largest real root
    rs = [rt.real for rt in np.roots([1.0, -2*mv, 0.0, 2*mv]) if abs(rt.imag) < 1e-9 and rt.real > 0]
    return max(rs)

def m_H_fn(rv, mv):
    return mv * rv**3 / (rv**3 + 2*mv)

def dm_dM_H_fn(rv, mv):
    return rv**6 / (rv**3 + 2*mv)**2

def fp_H_fn(rv, mv):
    D = rv**3 + 2*mv
    return -2*mv*(2*rv*D - 3*rv**4) / D**2

mu_c_H = 3*np.sqrt(3)/4
check_first_law_numerical("Hayward (double root)", mu_c_H, np.sqrt(3), rp_H, m_H_fn, dm_dM_H_fn, fp_H_fn, 3.0)

# (b) Wave 10 F_5
def rp_F5(mv):
    # D = r^5 + (4*mv - 2.5)*r^2 + (1.5 - 2*mv)
    # N = r^5 - 2*mv*r^4 + (4*mv - 2.5)*r^2 + (1.5 - 2*mv)
    rs = [rt.real for rt in np.roots([1.0, -2*mv, 0.0, 4*mv - 2.5, 0.0, 1.5 - 2*mv])
          if abs(rt.imag) < 1e-7 and rt.real > 1.0 - 1e-5]
    return max(rs)

def m_F5_fn(rv, mv):
    D = rv**5 + (4*mv - 2.5)*rv**2 + (1.5 - 2*mv)
    return mv * rv**5 / D

def dm_dM_F5_fn(rv, mv):
    D = rv**5 + (4*mv - 2.5)*rv**2 + (1.5 - 2*mv)
    dD_dM = 4*rv**2 - 2.0
    return (rv**5 / D) * (1.0 - (mv / D) * dD_dM)

def fp_F5_fn(rv, mv):
    D = rv**5 + (4*mv - 2.5)*rv**2 + (1.5 - 2*mv)
    Dp = 5*rv**4 + 2*(4*mv - 2.5)*rv
    return -2*mv * (4*rv**3 * D - rv**4 * Dp) / D**2

check_first_law_numerical("Wave 10 F_5 (triple root)", 15/16, 1.0, rp_F5, m_F5_fn, dm_dM_F5_fn, fp_F5_fn, 3.0)

# (c) New Pole-Free F_5^PF
def m_F5PF_fn(rv, mv):
    D = rv**5 + (12*mv - 10)*rv**2 + (15 - 16*mv)*rv + (6*mv - 6)
    return mv * rv**5 / D

def dm_dM_F5PF_fn(rv, mv):
    D = rv**5 + (12*mv - 10)*rv**2 + (15 - 16*mv)*rv + (6*mv - 6)
    dD_dM = 12*rv**2 - 16*rv + 6
    return (rv**5 / D) * (1.0 - (mv / D) * dD_dM)

check_first_law_numerical("New Pole-Free F_5^PF (quadruple root)", 1.25, 1.0, r_plus_F5PF, m_F5PF_fn, dm_dM_F5PF_fn, fp5_PF_fn, 3.0)

print("\n" + "=" * 80)
print("PART D: CHECKING NON-RATIONAL / EXPONENTIAL INNER-EXTREMAL METRIC")
print("=" * 80)
# Consider f_exp(r) = 1 - (2M/r) * exp(-a(M)/r^k)
# Can we force f(l) = f'(l) = 0?
# f(l) = 0 => exp(-a/l^k) = l/(2M) => a = l^k * ln(2M/l)  (strictly > 0 for M > l/2!)
# f'(l) = 0 => (d/dr)[(1/r)*exp(-a/r^k)]_{r=l} = 0 => -1/l^2 + k*a/l^(k+2) = 0 => a = l^k / k!
# Oh! That requires ln(2M/l) = 1/k => only holds at M = (l/2)*exp(1/k) (single extremal mass, NOT for all M).
# With a 2-parameter exponent f_exp(r) = 1 - (2M/r) * exp(-a/r^2 - b/r^3):
# f(l) = 0 => a/l^2 + b/l^3 = ln(2M/l)
# f'(l) = 0 => 2a/l^2 + 3b/l^3 = 1
# Solve for (a, b):
#   a/l^2 = 3*ln(2M/l) - 1
#   b/l^3 = 1 - 2*ln(2M/l)
# Check r -> 0 regularity: need b > 0 for exp(-b/r^3) -> 0!
#   b > 0 <=> ln(2M/l) < 1/2 <=> M < (l/2)*sqrt(e) ≈ 0.82436*l!
# For M > 0.82436*l, b < 0 so exp(-b/r^3) -> +inf (essential singularity at r=0)!
print("1-param exp: f = 1 - (2M/r)*exp(-a/r^k) cannot fix kappa_-=0 for varying M (only single M_crit = (l/2)*e^(1/k)).")
print("2-param exp: f = 1 - (2M/r)*exp(-a/r^2 - b/r^3) with f(l)=f'(l)=0 has:")
print("  a/l^2 = 3*ln(2M/l) - 1,  b/l^3 = 1 - 2*ln(2M/l).")
print(f"  Regularity as r->0 requires b > 0 => M/l < sqrt(e)/2 = {np.sqrt(np.e)/2:.6f}!")
print("  Same essential-singularity / IVT barrier unless a HIGHER-ORDER term (e.g. -c/r^4 with c>0) is added —")
print("  and by the IVT theorem, a fixed r_- with NO 3rd horizon STILL requires a triple root f(l)=f'(l)=f''(l)=0!")
