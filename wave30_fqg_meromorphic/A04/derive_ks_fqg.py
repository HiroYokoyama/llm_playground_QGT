#!/usr/bin/env python3
"""
Step 1: Symbolic verification of Kantowski-Sachs interior geometry in Quadratic Gravity
S = int d^4x sqrt(-g) [ R + alpha_R R^2 + beta_C * (C^2 / 4) ]
(so variation gives: G_{mu nu} + alpha_R H^(R^2)_{mu nu} + beta_C B_{mu nu} = 0)
with alpha_R = 1/(6 m_phi^2), beta_C = -2/m_chi^2.
"""
import sympy as sp

t = sp.Symbol('tau', real=True)
a = sp.Function('a')(t)
r = sp.Function('r')(t)
th = sp.Symbol('theta', real=True)
ph = sp.Symbol('phi', real=True)
z = sp.Symbol('z', real=True)

coords = [t, z, th, ph]
g = sp.diag(-1, a**2, r**2, r**2 * sp.sin(th)**2)
g_inv = g.inv()
n = 4

# Christoffel symbols
Gamma = [[[sp.Integer(0) for _ in range(n)] for _ in range(n)] for _ in range(n)]
for lam in range(n):
    for mu in range(n):
        for nu in range(n):
            s = sp.Integer(0)
            for rho in range(n):
                s += sp.Rational(1, 2) * g_inv[lam, rho] * (
                    sp.diff(g[rho, mu], coords[nu])
                    + sp.diff(g[rho, nu], coords[mu])
                    - sp.diff(g[mu, nu], coords[rho])
                )
            Gamma[lam][mu][nu] = sp.simplify(s)

# Riemann tensor R^rho_{sigma mu nu}
Riem = [[[[sp.Integer(0) for _ in range(n)] for _ in range(n)] for _ in range(n)] for _ in range(n)]
for rho in range(n):
    for sig in range(n):
        for mu in range(n):
            for nu in range(n):
                val = sp.diff(Gamma[rho][nu][sig], coords[mu]) - sp.diff(Gamma[rho][mu][sig], coords[nu])
                for lam in range(n):
                    val += Gamma[rho][mu][lam] * Gamma[lam][nu][sig] - Gamma[rho][nu][lam] * Gamma[lam][mu][sig]
                Riem[rho][sig][mu][nu] = sp.simplify(val)

# Ricci tensor R_{sig nu} = R^rho_{sig rho nu}
Ric = sp.zeros(n, n)
for sig in range(n):
    for nu in range(n):
        val = sum(Riem[rho][sig][rho][nu] for rho in range(n))
        Ric[sig, nu] = sp.simplify(val)

# Mixed Ricci R^mu_nu and Ricci scalar R
Ric_mix = sp.simplify(g_inv * Ric)
R = sp.simplify(sum(Ric_mix[i, i] for i in range(n)))

# Einstein tensor G^mu_nu
G_mix = sp.simplify(Ric_mix - sp.Rational(1, 2) * R * sp.eye(n))

# Covariant derivatives of R (scalar)
dR = [sp.diff(R, coords[i]) for i in range(n)]
ddR = sp.zeros(n, n)
for mu in range(n):
    for nu in range(n):
        val = sp.diff(dR[mu], coords[nu])
        for lam in range(n):
            val -= Gamma[lam][mu][nu] * dR[lam]
        ddR[mu, nu] = sp.simplify(val)
BoxR = sp.simplify(sum(g_inv[mu, nu] * ddR[mu, nu] for mu in range(n) for nu in range(n)))

# H^(R^2)^mu_nu = 2 R R^mu_nu - 1/2 delta^mu_nu R^2 - 2 nabla^mu nabla_nu R + 2 delta^mu_nu Box R
H_R2_mix = sp.zeros(n, n)
for mu in range(n):
    for nu in range(n):
        nab_up_dn = sum(g_inv[mu, rho] * ddR[rho, nu] for rho in range(n))
        delta = sp.Integer(1) if mu == nu else sp.Integer(0)
        H_R2_mix[mu, nu] = sp.simplify(2 * R * Ric_mix[mu, nu] - sp.Rational(1, 2) * delta * R**2 - 2 * nab_up_dn + 2 * delta * BoxR)

# Lowered Riemann R_{alpha sig mu nu}
Riem_dn = [[[[sp.Integer(0) for _ in range(n)] for _ in range(n)] for _ in range(n)] for _ in range(n)]
for al in range(n):
    for sig in range(n):
        for mu in range(n):
            for nu in range(n):
                Riem_dn[al][sig][mu][nu] = sp.simplify(sum(g[al, rho] * Riem[rho][sig][mu][nu] for rho in range(n)))

# Weyl tensor C_{al sig mu nu}
Weyl = [[[[sp.Integer(0) for _ in range(n)] for _ in range(n)] for _ in range(n)] for _ in range(n)]
for al in range(n):
    for sig in range(n):
        for mu in range(n):
            for nu in range(n):
                val = Riem_dn[al][sig][mu][nu]
                val -= sp.Rational(1, 2) * (
                    g[al, mu] * Ric[sig, nu] - g[al, nu] * Ric[sig, mu]
                    - g[sig, mu] * Ric[al, nu] + g[sig, nu] * Ric[al, mu]
                )
                val += sp.Rational(1, 6) * R * (g[al, mu] * g[sig, nu] - g[al, nu] * g[sig, mu])
                Weyl[al][sig][mu][nu] = sp.simplify(val)

# Weyl^2 = C_{abcd} C^{abcd}
C2 = sp.Integer(0)
for al in range(n):
    for sig in range(n):
        for mu in range(n):
            for nu in range(n):
                if Weyl[al][sig][mu][nu] != 0:
                    C2 += Weyl[al][sig][mu][nu]**2 * g_inv[al, al] * g_inv[sig, sig] * g_inv[mu, mu] * g_inv[nu, nu]
C2 = sp.simplify(sp.factor(C2))

# Check electric Weyl E^z_z = C^z_{tau z tau}
Ezz = sp.simplify(g_inv[1, 1] * Weyl[1][0][1][0])
Ett = sp.simplify(g_inv[2, 2] * Weyl[2][0][2][0])

# Print key expressions
print("R =", R)
print("G^tau_tau =", G_mix[0, 0])
print("G^z_z     =", G_mix[1, 1])
print("G^th_th   =", G_mix[2, 2])
print("E^z_z     =", sp.factor(Ezz))
print("E^th_th   =", sp.factor(Ett))
print("C^2 - 12 (E^z_z)^2 =", sp.simplify(C2 - 12 * Ezz**2))
print("Trace(H_R2) - 6 BoxR =", sp.simplify(sum(H_R2_mix[i, i] for i in range(n)) - 6 * BoxR))

# Check Schwarzschild interior: r_s = 2M, a = sqrt(r_s/r - 1), dot{r} = -sqrt(r_s/r - 1)
rs = sp.Symbol('r_s', positive=True)
r_s_sub = {
    sp.diff(r, t, 2): -rs / (2 * r**2),
    sp.diff(r, t)**2: rs / r - 1,
}
# Check G^tau_tau, E^z_z on Schwarzschild
ad = rs / (2 * r**2 * a) * (-sp.diff(r, t))
add = sp.diff(ad, t).subs(sp.diff(a, t), ad).subs(r_s_sub)
schw_sub = {
    sp.diff(a, t, 2): add,
    sp.diff(a, t): ad,
    a**2: rs / r - 1,
}
print("\n--- Schwarzschild interior check ---")
print("G^tau_tau | Schw =", sp.simplify(G_mix[0, 0].subs(schw_sub).subs(r_s_sub)))
print("G^z_z     | Schw =", sp.simplify(G_mix[1, 1].subs(schw_sub).subs(r_s_sub)))
print("G^th_th   | Schw =", sp.simplify(G_mix[2, 2].subs(schw_sub).subs(r_s_sub)))
print("E^z_z     | Schw =", sp.simplify(Ezz.subs(schw_sub).subs(r_s_sub)))
print("C^2       | Schw =", sp.simplify(C2.subs(schw_sub).subs(r_s_sub)))

# Compute Bach tensor B_{mu nu} = (nabla^rho nabla^sig + 1/2 R^{rho sig}) C_{mu rho nu sig}
# Wait: for diagonal metric in KS, only compute B^tau_tau, B^z_z, B^th_th using the
# exact Euler-Lagrange variation of L_C = sqrt(-g) * C^2 = 12 * a * r^2 * Ezz^2!
# Note: in KS, delta(int a r^2 sin(th) C^2 dtau) / delta(g_{mu nu}) gives EXACT B^{mu nu}!
# Using lapse N(tau): ds^2 = -N^2 dtau^2 + a^2 dz^2 + r^2 dOmega^2
N = sp.Function('N')(t)
# Under rescaling dtau -> N dtau: d/dtau -> (1/N) d/dtau, d^2/dtau^2 -> (1/N^2) d^2/dtau^2 - (dotN/N^3) d/dtau
ad_N = sp.diff(a, t) / N
add_N = sp.diff(a, t, 2) / N**2 - sp.diff(N, t) * sp.diff(a, t) / N**3
rd_N = sp.diff(r, t) / N
rdd_N = sp.diff(r, t, 2) / N**2 - sp.diff(N, t) * sp.diff(r, t) / N**3
Ezz_N = (add_N / a - rdd_N / r - ad_N * rd_N / (a * r) + (rd_N**2 + 1) / r**2) / 3
L_C = N * a * r**2 * (12 * Ezz_N**2)

def EL(L, q):
    return sp.diff(L, q) - sp.diff(sp.diff(L, sp.diff(q, t)), t) + sp.diff(sp.diff(L, sp.diff(q, t, 2)), t, 2)

# Since delta S_C = 4 int sqrt(-g) B^{mu nu} delta g_{mu nu}:
# delta g_{tau tau} = -2 N delta N  =>  delta S_C / delta N |_{N=1} = -8 a r^2 B^{tau tau} = -8 a r^2 B^tau_tau * (-1) = +8 a r^2 B^tau_tau
# Wait: B^{tau tau} = -B^tau_tau since g^{tau tau} = -1!
# So EL(L_C, N)|_{N=1} = 4 * a * r^2 * B^{tau tau} * (-2) = -8 a r^2 B^{tau tau} = +8 a r^2 B^tau_tau!
# delta g_{zz} = 2 a delta a => EL(L_C, a)|_{N=1} = 8 a r^2 a B^{zz} = 8 r^2 B^z_z
# delta g_{th th} = 2 r delta r => EL(L_C, r)|_{N=1} = 16 a r^2 (B^th_th / r) = 16 a r B^th_th (factor 2 from th + ph)
N_to_1 = {sp.diff(N, t, 2): 0, sp.diff(N, t): 0, N: 1}
B_tt = sp.simplify(EL(L_C, N).subs(N_to_1) / (8 * a * r**2))
B_zz = sp.simplify(EL(L_C, a).subs(N_to_1) / (8 * r**2))
B_thth = sp.simplify(EL(L_C, r).subs(N_to_1) / (16 * a * r))

trace_B = sp.simplify(B_tt + B_zz + 2 * B_thth)
print("\n--- EXACT Bach tensor verification ---")
print("Trace B^mu_mu (MUST BE 0) =", trace_B)

# Check Bianchi identity: nabla_mu B^mu_tau = dot(B^tau_tau) + (H_a + 2 H_r) B^tau_tau - H_a B^z_z - 2 H_r B^th_th = 0
Ha = sp.diff(a, t) / a
Hr = sp.diff(r, t) / r
bianchi_B = sp.simplify(sp.diff(B_tt, t) + (Ha + 2*Hr)*B_tt - Ha*B_zz - 2*Hr*B_thth)
print("Bianchi nabla_mu B^mu_tau (MUST BE 0) =", bianchi_B)

# Check B^mu_nu on Schwarzschild (MUST BE 0!)
# Need higher derivatives of a, r
a_val = sp.sqrt(rs/r - 1)
print("B^tau_tau | Schw (numerical test at r=1.0, rs=2.0)...")
# Save expressions to a python module for fast numerical evaluation!
with open('/working_dir/c_c4e2efbcb100860e/ks_exact_exprs.py', 'w') as f:
    f.write("# Auto-generated by derive_ks_fqg.py\n")
    f.write(f"EZZ_EXPR = {repr(str(sp.simplify(Ezz)))}\n")
    f.write(f"B_TT_EXPR = {repr(str(B_tt))}\n")
    f.write(f"B_ZZ_EXPR = {repr(str(B_zz))}\n")
    f.write(f"B_THTH_EXPR = {repr(str(B_thth))}\n")
print("Saved ks_exact_exprs.py")
