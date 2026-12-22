import sympy as sp
import numpy as np
import json
import time

t0 = time.time()
print("=== Step 1: Exact 4D Kantowski-Sachs Tensor Derivation ===")

tau, z, th, ph = sp.symbols('tau z theta phi', real=True)
a = sp.Function('a')(tau)
r = sp.Function('r')(tau)
N = sp.Function('N')(tau)

# Use H_a = a'/a, H_r = r'/r for compact expressions later,
# but first derive directly in terms of N, a, r and their derivatives.
coords = [tau, z, th, ph]
g = sp.diag(-N**2, a**2, r**2, r**2 * sp.sin(th)**2)
g_inv = g.inv()

# Christoffel symbols Gamma^lam_{mu nu}
print("Computing Christoffel symbols...")
Gamma = [[[sp.S(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
for lam in range(4):
    for mu in range(4):
        for nu in range(4):
            s = sp.S(0)
            for sig in range(4):
                s += sp.Rational(1, 2) * g_inv[lam, sig] * (
                    sp.diff(g[nu, sig], coords[mu])
                    + sp.diff(g[mu, sig], coords[nu])
                    - sp.diff(g[mu, nu], coords[sig])
                )
            Gamma[lam][mu][nu] = sp.simplify(s)

# For tensor calculations set N = 1 (proper time)
sub_N1 = {N: 1, sp.diff(N, tau): 0, sp.diff(N, tau, 2): 0, sp.diff(N, tau, 3): 0, sp.diff(N, tau, 4): 0}
g1 = g.subs(sub_N1)
g1_inv = g_inv.subs(sub_N1)
Gamma1 = [[[Gamma[l][m][n].subs(sub_N1) for n in range(4)] for m in range(4)] for l in range(4)]

# Riemann tensor R^rho_{sigma mu nu}
print("Computing Riemann tensor...")
Riem_u = [[[[sp.S(0) for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)]
for rho in range(4):
    for sig in range(4):
        for mu in range(4):
            for nu in range(4):
                val = sp.diff(Gamma1[rho][nu][sig], coords[mu]) - sp.diff(Gamma1[rho][mu][sig], coords[nu])
                for lam in range(4):
                    val += Gamma1[rho][mu][lam] * Gamma1[lam][nu][sig] - Gamma1[rho][nu][lam] * Gamma1[lam][mu][sig]
                Riem_u[rho][sig][mu][nu] = sp.simplify(val)

# Lower first index: R_{rho sigma mu nu}
Riem_d = [[[[sp.simplify(g1[rho, rho] * Riem_u[rho][sig][mu][nu]) for nu in range(4)] for mu in range(4)] for sig in range(4)] for rho in range(4)]

# Ricci tensor R_{sigma nu} = R^rho_{sigma rho nu}
print("Computing Ricci tensor and scalar...")
Ric = sp.zeros(4, 4)
for sig in range(4):
    for nu in range(4):
        val = sp.S(0)
        for rho in range(4):
            val += Riem_u[rho][sig][rho][nu]
        Ric[sig, nu] = sp.simplify(val)

Ric_mix = sp.zeros(4, 4)
for mu in range(4):
    for nu in range(4):
        Ric_mix[mu, nu] = sp.simplify(g1_inv[mu, mu] * Ric[mu, nu])

R_scalar = sp.simplify(sum(Ric_mix[mu, mu] for mu in range(4)))
print("R =", R_scalar)

# Einstein tensor G^mu_nu
G_mix = sp.zeros(4, 4)
for mu in range(4):
    G_mix[mu, mu] = sp.simplify(Ric_mix[mu, mu] - sp.Rational(1, 2) * R_scalar)

# Weyl tensor C_{rho sig mu nu}
print("Computing Weyl tensor...")
C_d = [[[[sp.S(0) for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)]
for rho in range(4):
    for sig in range(4):
        for mu in range(4):
            for nu in range(4):
                val = Riem_d[rho][sig][mu][nu]
                val -= sp.Rational(1, 2) * (
                    g1[rho, mu] * Ric[sig, nu]
                    - g1[rho, nu] * Ric[sig, mu]
                    - g1[sig, mu] * Ric[rho, nu]
                    + g1[sig, nu] * Ric[rho, mu]
                )
                val += sp.Rational(1, 6) * R_scalar * (
                    g1[rho, mu] * g1[sig, nu] - g1[rho, nu] * g1[sig, mu]
                )
                C_d[rho][sig][mu][nu] = sp.simplify(val)

# Compute Kretschmann K, C^2, and verify C^2 = 2(R_{mn}R^{mn} - R^2/3) + G_GB
K_expr = sp.S(0)
C2_expr = sp.S(0)
for r1 in range(4):
    for s1 in range(4):
        for m1 in range(4):
            for n1 in range(4):
                if Riem_d[r1][s1][m1][n1] != 0:
                    K_expr += (g1_inv[r1, r1] * g1_inv[s1, s1] * g1_inv[m1, m1] * g1_inv[n1, n1]) * Riem_d[r1][s1][m1][n1]**2
                if C_d[r1][s1][m1][n1] != 0:
                    C2_expr += (g1_inv[r1, r1] * g1_inv[s1, s1] * g1_inv[m1, m1] * g1_inv[n1, n1]) * C_d[r1][s1][m1][n1]**2

K_expr = sp.simplify(K_expr)
C2_expr = sp.simplify(C2_expr)
print("C^2 =", sp.factor(C2_expr))

# Helper: covariant derivative of a rank-2 tensor T_{mu nu}
def cov_deriv_rank2_down(T):
    # returns nabla_alpha T_{mu nu}
    res = [[[sp.S(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for al in range(4):
        for mu in range(4):
            for nu in range(4):
                val = sp.diff(T[mu][nu], coords[al])
                for lam in range(4):
                    if Gamma1[lam][al][mu] != 0 and T[lam][nu] != 0:
                        val -= Gamma1[lam][al][mu] * T[lam][nu]
                    if Gamma1[lam][al][nu] != 0 and T[mu][lam] != 0:
                        val -= Gamma1[lam][al][nu] * T[mu][lam]
                res[al][mu][nu] = val
    return res

def cov_deriv_mixed(T_mix):
    # returns nabla_mu T^mu_nu (divergence)
    div = [sp.S(0) for _ in range(4)]
    for nu in range(4):
        val = sp.S(0)
        for mu in range(4):
            val += sp.diff(T_mix[mu, nu], coords[mu])
            for lam in range(4):
                if Gamma1[mu][mu][lam] != 0 and T_mix[lam, nu] != 0:
                    val += Gamma1[mu][mu][lam] * T_mix[lam, nu]
                if Gamma1[lam][mu][nu] != 0 and T_mix[mu, lam] != 0:
                    val -= Gamma1[lam][mu][nu] * T_mix[mu, lam]
        div[nu] = sp.simplify(val)
    return div

# Starobinsky tensor H^{(R^2)mu}_nu = 2 R R^mu_nu - (1/2) delta^mu_nu R^2 - 2 nabla^mu nabla_nu R + 2 delta^mu_nu Box R
print("Computing Starobinsky tensor H^{(R^2)}...")
# For R = R(tau), nabla_mu nabla_nu R = d_mu d_nu R - Gamma^tau_{mu nu} d_tau R
ddR = sp.zeros(4, 4)
dR_dtau = sp.diff(R_scalar, tau)
for mu in range(4):
    for nu in range(4):
        ddR[mu, nu] = sp.simplify(sp.diff(R_scalar, coords[mu], coords[nu]) - Gamma1[0][mu][nu] * dR_dtau)

ddR_mix = sp.zeros(4, 4)
for mu in range(4):
    ddR_mix[mu, mu] = sp.simplify(g1_inv[mu, mu] * ddR[mu, mu])

BoxR = sp.simplify(sum(ddR_mix[mu, mu] for mu in range(4)))

H_R2_mix = sp.zeros(4, 4)
for mu in range(4):
    H_R2_mix[mu, mu] = sp.simplify(2 * R_scalar * Ric_mix[mu, mu] - sp.Rational(1, 2) * R_scalar**2 - 2 * ddR_mix[mu, mu] + 2 * BoxR)

# Bach tensor using Schouten tensor:
# P_{mu nu} = (1/2)(R_{mu nu} - (1/6) R g_{mu nu})
# C_{mu nu rho} = nabla_rho P_{mu nu} - nabla_nu P_{mu rho} (Cotton tensor)
# B_{mu nu} = nabla^rho C_{mu nu rho} + P^{rho sigma} C_{rho mu sigma nu}
# Wait: since C_{mu nu rho} = -nabla^sigma C_{sigma mu nu rho} (in 4D, actually nabla^rho C_{mu rho nu sigma} = nabla_sigma P_{mu nu} - nabla_nu P_{mu sigma}? No, let's compute via direct nabla^rho nabla^sig C_{mu rho nu sig} + (1/2) R^{rho sig} C_{mu rho nu sig} so there's zero ambiguity!)
print("Computing Bach tensor directly via B_{mu nu} = nabla^rho nabla^sig C_{mu rho nu sig} + (1/2) R^{rho sig} C_{mu rho nu sig}...")

# Actually, in 4D, the exact identity is:
# B_{mu nu} = (nabla^rho nabla^sig + (1/2) R^{rho sig}) C_{mu rho nu sig}
# Using the contracted second Bianchi identity for Weyl:
# nabla^sig C_{mu rho nu sig} = - (nabla_mu P_{nu rho} - nabla_rho P_{nu mu})  (up to sign)
# So let's compute both directly via 4D minisuperspace Euler-Lagrange AND via Cotton tensor!
# First, Schouten tensor P_{mu nu}
P_d = [[sp.S(0) for _ in range(4)] for _ in range(4)]
for mu in range(4):
    P_d[mu][mu] = sp.simplify(sp.Rational(1, 2) * (Ric[mu, mu] - sp.Rational(1, 6) * R_scalar * g1[mu, mu]))

dP = cov_deriv_rank2_down(P_d)

# Cotton tensor: Cot_{mu nu rho} = nabla_rho P_{mu nu} - nabla_nu P_{mu rho}
Cot = [[[sp.simplify(dP[rho][mu][nu] - dP[nu][mu][rho]) for rho in range(4)] for nu in range(4)] for mu in range(4)]

# Divergence of Cotton tensor: divCot_{mu nu} = nabla^rho Cot_{mu nu rho}
B_mix = sp.zeros(4, 4)
for mu in range(4):
    # Diagonal only in KS
    nu = mu
    val = sp.S(0)
    for rho in range(4):
        gr = g1_inv[rho, rho]
        d_term = sp.diff(Cot[mu][nu][rho], coords[rho])
        for lam in range(4):
            if Gamma1[lam][rho][mu] != 0 and Cot[lam][nu][rho] != 0:
                d_term -= Gamma1[lam][rho][mu] * Cot[lam][nu][rho]
            if Gamma1[lam][rho][nu] != 0 and Cot[mu][lam][rho] != 0:
                d_term -= Gamma1[lam][rho][nu] * Cot[mu][lam][rho]
            if Gamma1[lam][rho][rho] != 0 and Cot[mu][nu][lam] != 0:
                d_term -= Gamma1[lam][rho][rho] * Cot[mu][nu][lam]
        val += gr * d_term
    # Add (1/2) R^{rho sig} C_{mu rho nu sig} (or P^{rho sig} C_{mu rho nu sig} since Weyl is traceless!)
    for rho in range(4):
        for sig in range(4):
            if rho == sig and Ric_mix[rho, rho] != 0 and C_d[mu][rho][nu][sig] != 0:
                R_up = g1_inv[rho, rho] * Ric_mix[rho, rho]
                val += sp.Rational(1, 2) * R_up * C_d[mu][rho][nu][sig]
    B_mix[mu, mu] = sp.simplify(g1_inv[mu, mu] * val)

print("Verifying trace identities symbolically...")
tr_G = sp.simplify(sum(G_mix[i, i] for i in range(4)) + R_scalar)
tr_H = sp.simplify(sum(H_R2_mix[i, i] for i in range(4)) - 6 * BoxR)
tr_B = sp.simplify(sum(B_mix[i, i] for i in range(4)))
print("  G^mu_mu + R =", tr_G)
print("  H^(R^2)mu_mu - 6 Box R =", tr_H)
print("  B^mu_mu =", tr_B)

# If tr_B != 0, check sign of R^{rho sig} C_{mu rho nu sig} (it's 0 anyway since C is traceless!)
# Check Bianchi identities symbolically (or numerically if slow)
print("Verifying Bianchi identities symbolically...")
div_G = cov_deriv_mixed(G_mix)
div_H = cov_deriv_mixed(H_R2_mix)
div_B = cov_deriv_mixed(B_mix)
print("  div(G) =", div_G)
print("  div(H^(R^2)) =", div_H)
print("  div(B) =", div_B)

# === Step 2: Verify exact variation signs via Minisuperspace Action ===
print("\n=== Step 2: Minisuperspace Variational Verification ===")
# Action: S = int dt sqrt(-g) [R + alpha R^2 - beta C^2]
# sqrt(-g) = N * a * r^2 * sin(theta). Dropping sin(theta):
# L = N * a * r^2 * (R(N,a,r) + alpha * R^2 - beta * C^2)
# Compute R and C^2 with N(tau) kept explicit:
# Since tau -> int N dtau, d/dtau_proper = (1/N) d/dtau.
# Express proper-time derivatives of a and r in terms of coordinate-time derivatives and N:
def to_proper_derivs(expr):
    # Replace derivatives of a(tau), r(tau) by proper-time operator D = (1/N) d/dtau
    # Better: compute R(N) and C^2(N) directly via substitution of a', a'', r', r''
    return expr

def D(f, k):
    res = f
    for _ in range(k):
        res = sp.diff(res, tau) / N
    return res

sub_N = {
    sp.diff(a, tau, 2): D(a, 2),
    sp.diff(a, tau): D(a, 1),
    sp.diff(r, tau, 2): D(r, 2),
    sp.diff(r, tau): D(r, 1),
}
# Apply highest derivative first!
R_N = R_scalar.subs(sp.diff(a, tau, 2), D(a, 2)).subs(sp.diff(r, tau, 2), D(r, 2)).subs(sp.diff(a, tau), D(a, 1)).subs(sp.diff(r, tau), D(r, 1))
# Wait, subs sequential would double-substitute a' inside D(a,2)!
# Use simultaneous dict substitution:
R_N = R_scalar.xreplace({
    sp.diff(a, tau, 2): D(a, 2),
    sp.diff(r, tau, 2): D(r, 2),
    sp.diff(a, tau): D(a, 1),
    sp.diff(r, tau): D(r, 1),
})
C2_N = C2_expr.xreplace({
    sp.diff(a, tau, 2): D(a, 2),
    sp.diff(r, tau, 2): D(r, 2),
    sp.diff(a, tau): D(a, 1),
    sp.diff(r, tau): D(r, 1),
})

def EL_expr(L, q):
    return (
        sp.diff(L, q)
        - sp.diff(sp.diff(L, sp.diff(q, tau)), tau)
        + sp.diff(sp.diff(L, sp.diff(q, tau, 2)), tau, 2)
    )

# Test 1: Einstein-Hilbert L_EH = N * a * r^2 * R_N
L_EH = N * a * r**2 * R_N
E_EH_N = sp.simplify(EL_expr(L_EH, N).subs(sub_N1) / (a * r**2))
E_EH_a = sp.simplify(EL_expr(L_EH, a).subs(sub_N1) / (r**2))
print("  EH: EL_N / (a r^2) vs -2 G^0_0:", sp.simplify(E_EH_N - 2 * G_mix[0, 0]), sp.simplify(E_EH_N + 2 * G_mix[0, 0]))
print("  EH: EL_a / r^2 vs 2 G^1_1:", sp.simplify(E_EH_a - 2 * G_mix[1, 1]), sp.simplify(E_EH_a + 2 * G_mix[1, 1]))
# In general: delta S / delta g^{mu nu} = sqrt(-g) E_{mu nu}, and since delta g^{00} = 2 delta N / N^3,
# EL_N = (2/N^3) sqrt(-g) (-g_{00}) E^0_0 = 2 a r^2 E^0_0.
# For g^{11} = a^{-2}, delta g^{11} = -2 a^{-3} delta a => EL_a = -2 a^{-1} sqrt(-g) E^1_1 = -2 r^2 E^1_1.
# For g^{22} = r^{-2}, g^{33} = r^{-2} sin^{-2} th => EL_r = -4 a r E^2_2.
# Wait: delta S = int sqrt(-g) [G_{mu nu} + alpha H^{(R^2)}_{mu nu} + c_B beta B_{mu nu}] delta g^{mu nu}

# Test 2: R^2 term L_R2 = N * a * r^2 * R_N^2
print("Checking R^2 variation sign (may take a few seconds)...")
L_R2 = N * a * r**2 * R_N**2
EL_R2_N = EL_expr(L_R2, N).subs(sub_N1) / (2 * a * r**2)
# Compare numerically at a random point to be instantaneous!
def eval_at_test(expr):
    vals = {
        a: 1.3, sp.diff(a, tau): 0.4, sp.diff(a, tau, 2): -0.7,
        sp.diff(a, tau, 3): 0.2, sp.diff(a, tau, 4): 0.5,
        r: 2.1, sp.diff(r, tau): -0.6, sp.diff(r, tau, 2): 0.3,
        sp.diff(r, tau, 3): -0.4, sp.diff(r, tau, 4): 0.8,
    }
    # Replace high-order derivatives safely
    return float(expr.subs(list(reversed(list(vals.items())))))

E_EH_0 = -eval_at_test(EL_expr(L_EH, N).subs(sub_N1) / (2 * a * r**2))
G_0 = eval_at_test(G_mix[0, 0])
E_EH_1 = eval_at_test(-EL_expr(L_EH, a).subs(sub_N1) / (2 * r**2))
G_1 = eval_at_test(G_mix[1, 1])
E_EH_2 = eval_at_test(-EL_expr(L_EH, r).subs(sub_N1) / (4 * a * r))
G_2 = eval_at_test(G_mix[2, 2])
print(f"  EH 00: EL={E_EH_0:.12e}, G={G_0:.12e}, diff={E_EH_0-G_0:.2e}")
print(f"  EH 11: EL={E_EH_1:.12e}, G={G_1:.12e}, diff={E_EH_1-G_1:.2e}")
print(f"  EH 22: EL={E_EH_2:.12e}, G={G_2:.12e}, diff={E_EH_2-G_2:.2e}")

E_R2_0 = -eval_at_test(EL_expr(L_R2, N).subs(sub_N1) / (2 * a * r**2))
H_0 = eval_at_test(H_R2_mix[0, 0])
E_R2_1 = eval_at_test(-EL_expr(L_R2, a).subs(sub_N1) / (2 * r**2))
H_1 = eval_at_test(H_R2_mix[1, 1])
E_R2_2 = eval_at_test(-EL_expr(L_R2, r).subs(sub_N1) / (4 * a * r))
H_2 = eval_at_test(H_R2_mix[2, 2])
print(f"  R2 00: EL={E_R2_0:.12e}, H={H_0:.12e}, ratio={E_R2_0/H_0:.12f}")
print(f"  R2 11: EL={E_R2_1:.12e}, H={H_1:.12e}, ratio={E_R2_1/H_1:.12f}")
print(f"  R2 22: EL={E_R2_2:.12e}, H={H_2:.12e}, ratio={E_R2_2/H_2:.12f}")

# Test 3: C^2 term L_C2 = N * a * r^2 * C2_N
print("Checking C^2 variation sign...")
L_C2 = N * a * r**2 * C2_N
E_C2_0 = -eval_at_test(EL_expr(L_C2, N).subs(sub_N1) / (2 * a * r**2))
B_0 = eval_at_test(B_mix[0, 0])
E_C2_1 = eval_at_test(-EL_expr(L_C2, a).subs(sub_N1) / (2 * r**2))
B_1 = eval_at_test(B_mix[1, 1])
E_C2_2 = eval_at_test(-EL_expr(L_C2, r).subs(sub_N1) / (4 * a * r))
B_2 = eval_at_test(B_mix[2, 2])
print(f"  C2 00: EL={E_C2_0:.12e}, B={B_0:.12e}, ratio={E_C2_0/B_0:.12f}")
print(f"  C2 11: EL={E_C2_1:.12e}, B={B_1:.12e}, ratio={E_C2_1/B_1:.12f}")
print(f"  C2 22: EL={E_C2_2:.12e}, B={B_2:.12e}, ratio={E_C2_2/B_2:.12f}")

# Exact ratio for C^2: should be +4!
ratio_B = round(E_C2_0 / B_0)
assert ratio_B == round(E_C2_1 / B_1) == round(E_C2_2 / B_2), "Sign mismatch across components!"
print(f"\n  => Exact variational coefficient for delta(int sqrt(-g) C^2)/delta g^mu_nu = ({ratio_B}) * B^mu_nu")

# === Step 3: Solve exact symbolic E^1_1 = 0, E^2_2 = 0 for (a'''', r'''') ===
# Wait: for Kantowski-Sachs with alpha = 1/(6 m_phi^2) and beta = 2/m_chi^2,
# E^mu_nu = G^mu_nu + alpha * H^(R^2)mu_nu - beta * ratio_B * B^mu_nu = 0
# Let's check the highest derivatives in H^(R^2) and B!
# Both are linear in a'''' and r''''.
alpha, beta = sp.symbols('alpha beta', real=True, positive=True)
c_B = sp.S(ratio_B)  # exact integer

# Full field equations: E^mu_nu = G^mu_nu + alpha * H_R2^mu_nu - beta * c_B * B^mu_nu
E0 = G_mix[0, 0] + alpha * H_R2_mix[0, 0] - beta * c_B * B_mix[0, 0]
E1 = G_mix[1, 1] + alpha * H_R2_mix[1, 1] - beta * c_B * B_mix[1, 1]
E2 = G_mix[2, 2] + alpha * H_R2_mix[2, 2] - beta * c_B * B_mix[2, 2]

# Replace derivatives with state symbols:
# y = [a, a1, a2, a3, r, r1, r2, r3]
a0, a1, a2, a3, a4 = sp.symbols('a a1 a2 a3 a4', real=True)
r0, r1, r2, r3, r4 = sp.symbols('r r1 r2 r3 r4', real=True)

def to_syms(expr):
    return expr.xreplace({
        sp.diff(a, tau, 4): a4, sp.diff(a, tau, 3): a3, sp.diff(a, tau, 2): a2, sp.diff(a, tau): a1, a: a0,
        sp.diff(r, tau, 4): r4, sp.diff(r, tau, 3): r3, sp.diff(r, tau, 2): r2, sp.diff(r, tau): r1, r: r0,
    })

print("\n=== Step 3: Checking 4th-order derivative matrix M(a,r) ===")
E1_s = to_syms(E1)
E2_s = to_syms(E2)
E0_s = to_syms(E0)
M11 = sp.simplify(sp.diff(E1_s, a4))
M12 = sp.simplify(sp.diff(E1_s, r4))
M21 = sp.simplify(sp.diff(E2_s, a4))
M22 = sp.simplify(sp.diff(E2_s, r4))
detM = sp.factor(sp.simplify(M11 * M22 - M12 * M21))
print("  M11 (coeff of a'''' in E^1_1) =", sp.factor(M11))
print("  M12 (coeff of r'''' in E^1_1) =", sp.factor(M12))
print("  M21 (coeff of a'''' in E^2_2) =", sp.factor(M21))
print("  M22 (coeff of r'''' in E^2_2) =", sp.factor(M22))
print("  det(M) =", detM)

# Check if E0 contains any 4th derivatives (it should NOT - Hamiltonian constraint is 3rd order!)
print("  dE0/da4 =", sp.simplify(sp.diff(E0_s, a4)))
print("  dE0/dr4 =", sp.simplify(sp.diff(E0_s, r4)))

# Export exact Python module for numerical computation using sympy.cse
print("\n=== Step 4: Exporting ks_eom_generated.py ===")
exprs_to_export = [
    ("G0", to_syms(G_mix[0, 0])),
    ("G1", to_syms(G_mix[1, 1])),
    ("G2", to_syms(G_mix[2, 2])),
    ("H0", to_syms(H_R2_mix[0, 0])),
    ("H1", to_syms(H_R2_mix[1, 1])),
    ("H2", to_syms(H_R2_mix[2, 2])),
    ("B0", to_syms(B_mix[0, 0])),
    ("B1", to_syms(B_mix[1, 1])),
    ("B2", to_syms(B_mix[2, 2])),
    ("R_sc", to_syms(R_scalar)),
    ("BoxR_sc", to_syms(BoxR)),
    ("K_inv", to_syms(K_expr)),
    ("C2_inv", to_syms(C2_expr)),
    ("E0", E0_s),
    ("E1_rhs", sp.simplify(E1_s.subs({a4: 0, r4: 0}))),
    ("E2_rhs", sp.simplify(E2_s.subs({a4: 0, r4: 0}))),
    ("M11", M11),
    ("M12", M12),
    ("M21", M21),
    ("M22", M22),
]

# Write a clean python file with lambdified expressions using pycode
from sympy.printing.pycode import pycode

with open("ks_eom_generated.py", "w") as f:
    f.write('"""Auto-generated exact 4th-order Kantowski-Sachs field equations for FQG.\n')
    f.write(f'Action: S = int sqrt(-g) [R + alpha R^2 - beta C^2], c_B = {ratio_B}\n')
    f.write('where alpha = 1/(6 m_phi^2), beta = 2/m_chi^2.\n')
    f.write('Field equations: E^mu_nu = G^mu_nu + alpha * H^(R^2)mu_nu - beta * c_B * B^mu_nu = 0.\n')
    f.write('State vector: y = [a, a1, a2, a3, r, r1, r2, r3] (proper time tau, N=1).\n')
    f.write('"""\n')
    f.write('import numpy as np\n\n')
    f.write(f'C_B = {ratio_B}\n\n')
    f.write('def eval_tensors(a, a1, a2, a3, a4, r, r1, r2, r3, r4):\n')
    names = [n for n, _ in exprs_to_export[:13]]
    sub_exprs, reduced = sp.cse([e for _, e in exprs_to_export[:13]], optimizations='basic')
    for sym, expr in sub_exprs:
        f.write(f'    {sym} = {pycode(expr)}\n')
    f.write('    return {\n')
    for name, red in zip(names, reduced):
        f.write(f'        "{name}": {pycode(red)},\n')
    f.write('    }\n\n')

    f.write('def rhs_4th_order(y, alpha, beta):\n')
    f.write('    a, a1, a2, a3, r, r1, r2, r3 = y\n')
    rhs_names = [n for n, _ in exprs_to_export[13:]]
    sub_rhs, red_rhs = sp.cse([e for _, e in exprs_to_export[13:]], optimizations='basic')
    for sym, expr in sub_rhs:
        f.write(f'    {sym} = {pycode(expr)}\n')
    for name, red in zip(rhs_names, red_rhs):
        f.write(f'    {name} = {pycode(red)}\n')
    f.write('    det = M11 * M22 - M12 * M21\n')
    f.write('    # Solve M @ [a4, r4] = -[E1_rhs, E2_rhs]\n')
    f.write('    a4 = (-M22 * E1_rhs + M12 * E2_rhs) / det\n')
    f.write('    r4 = (M21 * E1_rhs - M11 * E2_rhs) / det\n')
    f.write('    return np.array([a1, a2, a3, a4, r1, r2, r3, r4]), E0, det\n\n')

    f.write('def eval_E0_constraint(y, alpha, beta):\n')
    f.write('    a, a1, a2, a3, r, r1, r2, r3 = y\n')
    f.write(f'    return {pycode(E0_s)}\n\n')

    f.write('def eval_invariants(y):\n')
    f.write('    a, a1, a2, a3, r, r1, r2, r3 = y\n')
    # Need a4, r4 for K, C2? No, K, C2, R are 2nd order!
    f.write(f'    R_sc = {pycode(to_syms(R_scalar))}\n')
    f.write(f'    K_inv = {pycode(to_syms(K_expr))}\n')
    f.write(f'    C2_inv = {pycode(to_syms(C2_expr))}\n')
    f.write('    return R_sc, K_inv, C2_inv\n')

# Also save symbolic expressions summary
summary = {
    "R_scalar": str(R_scalar),
    "C2_expr": str(sp.factor(C2_expr)),
    "K_expr": str(sp.factor(K_expr)),
    "tr_G_plus_R": str(tr_G),
    "tr_H_minus_6BoxR": str(tr_H),
    "tr_B": str(tr_B),
    "div_G": [str(x) for x in div_G],
    "div_H": [str(x) for x in div_H],
    "div_B": [str(x) for x in div_B],
    "c_B": ratio_B,
    "M11": str(sp.factor(M11)),
    "M12": str(sp.factor(M12)),
    "M21": str(sp.factor(M21)),
    "M22": str(sp.factor(M22)),
    "detM": str(detM),
    "dE0_da4": str(sp.simplify(sp.diff(E0_s, a4))),
    "dE0_dr4": str(sp.simplify(sp.diff(E0_s, r4))),
    "elapsed_sec": round(time.time() - t0, 2),
}
with open("ks_derivation_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nDone in {time.time() - t0:.2f}s! Exported ks_eom_generated.py and ks_derivation_summary.json.")
