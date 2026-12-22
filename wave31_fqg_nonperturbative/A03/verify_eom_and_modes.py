import numpy as np
import json
from ks_eom_generated import eval_tensors, rhs_4th_order, eval_E0_constraint, eval_invariants

print("=== Exact Numerical Verification of Kantowski-Sachs 4th-Order EOMs ===")

# 1. Verify trace, Bianchi, and E0 constraint conservation at random states
rng = np.random.default_rng(42)
max_tr_G_err = 0.0
max_tr_H_err = 0.0
max_tr_B_err = 0.0

for _ in range(20):
    a, r = rng.uniform(0.5, 5.0, size=2)
    a1, a2, a3, a4 = rng.normal(0, 1, size=4)
    r1, r2, r3, r4 = rng.normal(0, 1, size=4)
    T = eval_tensors(a, a1, a2, a3, a4, r, r1, r2, r3, r4)
    trG = T["G0"] + T["G1"] + 2 * T["G2"]
    trH = T["H0"] + T["H1"] + 2 * T["H2"]
    trB = T["B0"] + T["B1"] + 2 * T["B2"]
    max_tr_G_err = max(max_tr_G_err, abs(trG + T["R_sc"]))
    max_tr_H_err = max(max_tr_H_err, abs(trH - 6 * T["BoxR_sc"]))
    max_tr_B_err = max(max_tr_B_err, abs(trB))

print(f"Max |G^mu_mu + R|           = {max_tr_G_err:.3e}")
print(f"Max |H^(R^2)mu_mu - 6 BoxR| = {max_tr_H_err:.3e}")
print(f"Max |B^mu_mu|               = {max_tr_B_err:.3e}")

# 2. Verify Schwarzschild interior exact solution
def schwarzschild_state(r_val, M=10.0):
    r_s = 2.0 * M
    assert 0 < r_val < r_s
    # a = sqrt(r_s/r - 1), r1 = -sqrt(r_s/r - 1) = -a
    a = np.sqrt(r_s / r_val - 1.0)
    r1 = -a
    # r2 = d/dtau(-sqrt(r_s/r - 1)) = - (1/(2a)) * (-r_s/r^2) * r1 = -r_s/(2 r^2)
    r2 = -r_s / (2.0 * r_val**2)
    r3 = (r_s / r_val**3) * r1
    r4 = (r_s / r_val**3) * r2 - 3.0 * (r_s / r_val**4) * r1**2
    a1 = -r2
    a2 = -r3
    a3 = -r4
    # a4 = -r5
    r5 = (r_s / r_val**3) * r3 - 9.0 * (r_s / r_val**4) * r1 * r2 + 12.0 * (r_s / r_val**5) * r1**3
    a4 = -r5
    return np.array([a, a1, a2, a3, r_val, r1, r2, r3]), a4, r4

y_sch, a4_sch, r4_sch = schwarzschild_state(r_val=0.5 * 20.0, M=10.0)
T_sch = eval_tensors(y_sch[0], y_sch[1], y_sch[2], y_sch[3], a4_sch,
                     y_sch[4], y_sch[5], y_sch[6], y_sch[7], r4_sch)
R_sc, K_inv, C2_inv = eval_invariants(y_sch)
K_exact = 48.0 * 10.0**2 / (10.0**6)
print(f"\nSchwarzschild interior check (M=10, r=10=0.5 r_s):")
print(f"  max|G^mu_nu| = {max(abs(T_sch['G0']), abs(T_sch['G1']), abs(T_sch['G2'])):.3e}")
print(f"  max|H^mu_nu| = {max(abs(T_sch['H0']), abs(T_sch['H1']), abs(T_sch['H2'])):.3e}")
print(f"  max|B^mu_nu| = {max(abs(T_sch['B0']), abs(T_sch['B1']), abs(T_sch['B2'])):.3e}")
print(f"  |K - 48M^2/r^6| = {abs(K_inv - K_exact):.3e} (K={K_inv:.6e})")
print(f"  |C^2 - K|       = {abs(C2_inv - K_inv):.3e}")

# 3. Check linearized spectrum around static Nariai / dS2 x S2 AND around flat Kasner/Minkowski!
# Test around a small-perturbation flat space slice: a = 1, r = 1000 (nearly flat), H_a = H_r = 0
print("\n=== Linearized Spectrum Check (Minkowski limit r -> inf, a = 1) ===")
m_phi = 0.5
m_chi = 0.5
alpha = 1.0 / (6.0 * m_phi**2)
beta = 2.0 / (m_chi**2)

# Actually, on Minkowski space with fixed r0, 1/r0^2 is tiny; let's just linearize around
# y0 = [1, 0, 0, 0, r0, 0, 0, 0] with r0 = 1e4
def jacobian_at(y0, alpha, beta, eps=1e-6):
    n = len(y0)
    J = np.zeros((n, n))
    f0, _, _ = rhs_4th_order(y0, alpha, beta)
    for j in range(n):
        yp = y0.copy(); yp[j] += eps
        ym = y0.copy(); ym[j] -= eps
        fp, _, _ = rhs_4th_order(yp, alpha, beta)
        fm, _, _ = rhs_4th_order(ym, alpha, beta)
        J[:, j] = (fp - fm) / (2 * eps)
    return J

y_flat = np.array([1.0, 0.0, 0.0, 0.0, 1e4, 0.0, 0.0, 0.0])
J_flat = jacobian_at(y_flat, alpha, beta)
eigs = np.linalg.eigvals(J_flat)
print(f"Parameters: m_phi={m_phi}, m_chi={m_chi} => alpha={alpha:.4f}, beta={beta:.4f}")
print(f"Expected scalaron mass sqrt(1/(6 alpha)) = m_phi = {m_phi:.4f}")
print(f"Expected spin-2 mass   sqrt(1/(4 beta))  = m_chi/(2*sqrt(2)) = {m_chi/(2*np.sqrt(2)):.4f}")
print("Wait: check 1/(2 beta) too: sqrt(1/(2 beta)) = m_chi/2 =", m_chi/2.0)
print("Actual eigenvalues of Jacobian at flat space:")
for ev in sorted(eigs, key=lambda z: (abs(z.imag), abs(z.real))):
    print(f"  {ev.real:+.6f} {ev.imag:+.6f}j   (|ev|={abs(ev):.6f})")

# 4. Also check constraint conservation dE0/dtau = 0 numerically along a trajectory!
print("\n=== Hamiltonian Constraint E^0_0 Conservation Check ===")
from scipy.integrate import solve_ivp
# Start near Schwarzschild horizon with tiny perturbation
y0_test, _, _ = schwarzschild_state(0.95 * 20.0, M=10.0)
# Check initial E0
print(f"Initial E0 (exact Sch) = {eval_E0_constraint(y0_test, alpha, beta):.3e}")
# Add a small perturbation in a2 and solve E0=0 for a3? Or just integrate with RK45
def odefun(t, y):
    dy, _, _ = rhs_4th_order(y, alpha, beta)
    return dy

sol = solve_ivp(odefun, [0.0, 2.0], y0_test, method='DOP853', rtol=1e-12, atol=1e-14)
E0_vals = [eval_E0_constraint(sol.y[:, k], alpha, beta) for k in range(len(sol.t))]
print(f"Integrated Sch+FQG on tau in [0, 2.0]: status={sol.status}, max|E0|={max(abs(x) for x in E0_vals):.3e}")

# Now test WITH a nonzero initial perturbation in r2 (violating Sch) while enforcing E0=0
# Just check numerical derivative dE0/dtau along a random trajectory where E1=E2=0 AND E0=0
# Find a3 such that E0 = 0 using root
from scipy.optimize import brentq
y_pert = y0_test.copy()
y_pert[5] *= 0.99  # perturb r1 slightly
# Solve E0(y_pert) = 0 for a3
a3_sol = brentq(lambda x: eval_E0_constraint([y_pert[0], y_pert[1], y_pert[2], x,
                                              y_pert[4], y_pert[5], y_pert[6], y_pert[7]], alpha, beta),
                y_pert[3] - 1.0, y_pert[3] + 1.0)
y_pert[3] = a3_sol
sol_p = solve_ivp(odefun, [0.0, 1.0], y_pert, method='DOP853', rtol=1e-12, atol=1e-14)
E0_p = [eval_E0_constraint(sol_p.y[:, k], alpha, beta) for k in range(len(sol_p.t))]
print(f"Perturbed trajectory (E0=0 initially): max|E0| over tau in [0,1] = {max(abs(x) for x in E0_p):.3e}")

# 5. Check Nariai exact solution: r = r0, a = cosh(H_a * tau), H_a = 1/r0
r0 = 2.0
H_a = 1.0 / r0
# At tau = 0: a = 1, a1 = 0, a2 = H_a^2, a3 = 0, a4 = H_a^4
y_nar = np.array([1.0, 0.0, H_a**2, 0.0, r0, 0.0, 0.0, 0.0])
T_nar = eval_tensors(1.0, 0.0, H_a**2, 0.0, H_a**4, r0, 0.0, 0.0, 0.0, 0.0)
print(f"\nNariai dS2 x S2 check (r0={r0}, H_a={H_a}):")
print(f"  G0={T_nar['G0']:.3e}, G1={T_nar['G1']:.3e}, G2={T_nar['G2']:.3e} (should all be -Lambda=-1/r0^2={-1/r0**2:.3f})")
print(f"  H0={T_nar['H0']:.3e}, H1={T_nar['H1']:.3e}, H2={T_nar['H2']:.3e} (should all be 0)")
print(f"  B0={T_nar['B0']:.3e}, B1={T_nar['B1']:.3e}, B2={T_nar['B2']:.3e} (should all be 0)")

# Check eigenvalues around Nariai (dS2 x S2)
J_nar = jacobian_at(y_nar, alpha, beta)
print(f"Eigenvalues of Jacobian at Nariai (r0={r0}, H_a={H_a}, m_phi={m_phi}, m_chi={m_chi}):")
for ev in sorted(np.linalg.eigvals(J_nar), key=lambda z: (abs(z.imag), abs(z.real))):
    print(f"  {ev.real:+.6f} {ev.imag:+.6f}j")
