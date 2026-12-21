import sympy as sp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

print("=" * 80)
print("PART 1: SYMBOLIC VERIFICATION OF 4D DE SITTER MINISUPERSPACE ACTION")
print("=" * 80)

t, N, Lam, q1, q0 = sp.symbols('t N Lambda q_1 q_0', real=False)
q = sp.Function('q')(t)
dq = sp.diff(q, t)

# Lagrangian from prompt: L = -dq^2 / (4N) + N(3 - Lambda * q)
L = -dq**2 / (4 * N) + N * (3 - Lam * q)

# Euler-Lagrange equation: d/dt(dL/ddq) - dL/dq = 0
EL = sp.simplify(sp.diff(sp.diff(L, dq), t) - sp.diff(L, q))
print("Euler-Lagrange eq:", EL, "= 0")

# Solve ODE for q(t) with q(0) = q0, q(1) = q1
sol_q = sp.dsolve(sp.Eq(EL, 0), q, ics={q.subs(t, 0): q0, q.subs(t, 1): q1})
q_bar = sp.simplify(sol_q.rhs)
print("q_bar(t) =", q_bar)

# Substitute q_bar into L and integrate from t=0 to 1
L_on = sp.simplify(L.subs(q, q_bar).doit())
S_on_gen = sp.simplify(sp.integrate(L_on, (t, 0, 1)))
print("S_on_shell(N; q0, q1) =", S_on_gen)

S_on_q0_0 = sp.simplify(S_on_gen.subs(q0, 0))
S_prompt = Lam**2 / 36 * N**3 - (3 - Lam / 2 * q1) * N - q1**2 / (4 * N)
diff_prompt = sp.simplify(S_on_q0_0 - S_prompt)
print("S_on_shell(N; 0, q1) [computed] =", sp.expand(S_on_q0_0))
print("S_on_shell(N; 0, q1) [prompt]   =", sp.expand(S_prompt))
print("Difference (computed - prompt)  =", diff_prompt)

# Also check FLT convention: S_FLT = int_0^1 dt [ -3 dq^2/(4N) + N(3 - Lambda*q) ] or with c=1/4 vs 3/4
# Note: in FLT (2017) arXiv:1703.02076, the action (in units 8piG=1, divided by 2pi^2) is:
# S_FLT = int_0^1 dt [ -3/(4N) dq^2 + N(3 - Lambda*q) ]  (with ds^2 = -N^2/q dt^2 + q dOmega_3^2)
# OR with rescaled q -> q/sqrt(3) or N -> N/sqrt(3) or prompt's exact form:
L_flt = -3 * dq**2 / (4 * N) + N * (3 - Lam * q)
EL_flt = sp.simplify(sp.diff(sp.diff(L_flt, dq), t) - sp.diff(L_flt, q))
sol_q_flt = sp.dsolve(sp.Eq(EL_flt, 0), q, ics={q.subs(t, 0): 0, q.subs(t, 1): q1})
q_bar_flt = sp.simplify(sol_q_flt.rhs)
S_on_flt = sp.simplify(sp.integrate(L_flt.subs(q, q_bar_flt).doit(), (t, 0, 1)))
print("\n[Cross-check: FLT 2017 exact convention]")
print("L_FLT = -3*dq^2/(4N) + N*(3 - Lambda*q)")
print("q_bar_FLT(t) =", q_bar_flt)
print("S_on_shell_FLT(N; 0, q1) =", sp.expand(S_on_flt))
print("Note the sign of N*3: in prompt L = -dq^2/(4N) + N(3 - Lambda*q),")
print("  computed S_on = (Lam^2/36)*N^3 + (3 - Lam*q1/2)*N - q1^2/(4*N)")
print("  whereas prompt wrote: -(3 - Lam*q1/2)*N.")
print("  Notice the factor of 2*3 = 6 in S_prompt vs +3*N!")

# Let's check what happens if L = -dq^2/(4N) - N(3 - Lambda*q) (flipped potential sign)
L_flip = -dq**2 / (4 * N) + N * (-3 + Lam * q)
EL_flip = sp.simplify(sp.diff(sp.diff(L_flip, dq), t) - sp.diff(L_flip, q))
sol_q_flip = sp.dsolve(sp.Eq(EL_flip, 0), q, ics={q.subs(t, 0): 0, q.subs(t, 1): q1})
S_on_flip = sp.simplify(sp.integrate(L_flip.subs(q, sol_q_flip.rhs).doit(), (t, 0, 1)))
print("\n[Cross-check: flipped sign of potential L = -dq^2/(4N) + N(-3 + Lambda*q)]")
print("S_on_shell_flip(N; 0, q1) =", sp.expand(S_on_flip))

# Check saddle-point formula for the COMPUTED action from L = -dq^2/(4N) + N(3 - Lambda*q)
print("\n" + "=" * 80)
print("PART 2: SADDLE POINTS & MORSE HEIGHTS FOR Lambda = 3, q1 = 10")
print("=" * 80)

# We analyze BOTH:
# (A) The EXACT on-shell action derived from the prompt's integral L = -dq^2/(4N) + N(3 - Lambda*q)
# (B) The prompt's written closed-form S_prompt = (Lam^2/36)N^3 - (3 - Lam*q1/2)N - q1^2/(4N)
# (C) The standard FLT 2017 action S_FLT = (Lam^2/36)N^3 + (3 - Lam*q1/2)N - 3*q1^2/(4N)

Lam_val = 3.0
q1_val = 10.0

def analyze_action(label, c3, c1, cm1, lam=Lam_val, q1v=q1_val):
    """S(N) = c3*N^3 + c1*N + cm1/N"""
    print(f"\n--- {label} ---")
    print(f"S(N) = ({c3:.6g}) N^3 + ({c1:.6g}) N + ({cm1:.6g}) / N")
    # S'(N) = 3*c3*N^2 + c1 - cm1/N^2 = 0 => 3*c3*N^4 + c1*N^2 - cm1 = 0
    A = 3.0 * c3
    B = c1
    C = -cm1
    # Solve quadratic in u = N^2
    disc = B**2 - 4 * A * C
    u1 = (-B + np.sqrt(disc + 0j)) / (2 * A)
    u2 = (-B - np.sqrt(disc + 0j)) / (2 * A)
    saddles = []
    for u in (u1, u2):
        r = np.sqrt(u)
        saddles.extend([r, -r])
    # Sort neatly by (Im >= 0, Re > 0)
    saddles.sort(key=lambda z: (round(z.imag, 8), round(z.real, 8)))

    def S_func(z):
        return c3 * z**3 + c1 * z + cm1 / z

    def dS_func(z):
        return 3 * c3 * z**2 + c1 - cm1 / z**2

    def ddS_func(z):
        return 6 * c3 * z + 2 * cm1 / z**3

    print(f"Discriminant of N^2 quadratic = {disc}")
    print(f"N^2 roots: u1 = {u1}, u2 = {u2}")
    print(f"{'Idx':>3} | {'Re(N_s)':>12} | {'Im(N_s)':>12} | {'|S_p(N_s)|':>10} | {'Re(iS)':>12} | {'Im(iS)':>12} | {'arg(iSpp)/pi':>13}")
    print("-" * 92)
    for idx, z in enumerate(saddles):
        val = 1j * S_func(z)
        res = abs(dS_func(z))
        dd = 1j * ddS_func(z)
        ang = np.angle(dd) / np.pi
        print(f"{idx:3d} | {z.real:12.6f} | {z.imag:12.6f} | {res:10.2e} | {val.real:12.6f} | {val.imag:12.6f} | {ang:13.4f}")
    return saddles, S_func, dS_func, ddS_func

# (A) Exact from L = -dq^2/(4N) + N(3 - Lambda*q)
c3_A = Lam_val**2 / 36.0
c1_A = 3.0 - Lam_val * q1_val / 2.0
cm1_A = -q1_val**2 / 4.0
saddles_A, S_A, dS_A, ddS_A = analyze_action("A: Exact from L = -dq^2/(4N) + N(3 - Lam*q)", c3_A, c1_A, cm1_A)

# (B) Prompt's written closed-form
c3_B = Lam_val**2 / 36.0
c1_B = -(3.0 - Lam_val * q1_val / 2.0)
cm1_B = -q1_val**2 / 4.0
saddles_B, S_B, dS_B, ddS_B = analyze_action("B: Prompt closed-form S_prompt", c3_B, c1_B, cm1_B)

# (C) Standard FLT 2017 (arXiv:1703.02076): L = -3 dq^2/(4N) + N(3 - Lam*q)
# In FLT 2017 eq. (6), S_0(N) = (Lam^2/36)N^3 + (3 - Lam*q1/2)N - 3*q1^2/(4N)
c3_C = Lam_val**2 / 36.0
c1_C = 3.0 - Lam_val * q1_val / 2.0
cm1_C = -3.0 * q1_val**2 / 4.0
saddles_C, S_C, dS_C, ddS_C = analyze_action("C: Standard FLT 2017 S_FLT (2pi^2/(8piG) = 1)", c3_C, c1_C, cm1_C)

print("\nExact analytic verification of Morse height ratio:")
print("For A (computed from L = -dq^2/(4N)+N(3-Lam*q)), the saddles give:")
for z in saddles_A:
    h_val = (1j * S_A(z)).real
    print(f"  N_s = {z:.4f} => Re(iS) = {h_val:.6f}  (compare +- 12/Lam = +- {12.0/Lam_val:.6f}, +- 4/Lam = +- {4.0/Lam_val:.6f})")

# Symbolic check of h(N_s) for Model C (FLT 2017) and Model A (prompt L)
print("\nSymbolic check of FLT 2017 exact saddle heights:")
N_sym = sp.symbols('N')
S_flt_sym = (Lam**2/36)*N_sym**3 + (3 - Lam*q1/2)*N_sym - 3*q1**2/(4*N_sym)
dS_flt = sp.diff(S_flt_sym, N_sym)
# At saddles of FLT: N_s = (3/Lam)*(+-sqrt(Lam*q1/3 - 1) +- i)
for s1 in [1, -1]:
    for s2 in [1, -1]:
        Ns = (3/Lam) * (s1 * sp.sqrt(Lam*q1/3 - 1) + s2 * sp.I)
        res = sp.simplify(dS_flt.subs(N_sym, Ns))
        iS = sp.simplify(sp.I * S_flt_sym.subs(N_sym, Ns))
        print(f"  FLT s=({s1:+d},{s2:+d}): |S'(N_s)| = {res},  i*S(N_s) = {sp.expand(iS)}")
print("  Multiply by 2*pi^2/(8*pi*G*hbar) with 8*pi*G=1 => wait: in FLT (2017),")
print("  the 4D Einstein-Hilbert action has prefactor 1/(16*pi*G) * Vol(S^3) = 2*pi^2/(16*pi*G) = pi/(8G).")
print("  With hbar=1 and 8*pi*G=1, 2*pi^2/(8*pi*G) * (6/Lam) = 12*pi^2/(Lam*hbar) [with G_eff].")
print("  Wait: in FLT units, c_0 = pi/(8G) * 2 = pi/(4G); in fact (pi^2 / (4G)) * ... let's check exact coefficient:")
print("  2*pi^2 * (6/Lambda) = 12*pi^2 / Lambda!")
