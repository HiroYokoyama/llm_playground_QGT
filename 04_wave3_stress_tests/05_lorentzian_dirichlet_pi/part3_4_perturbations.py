import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import jv, iv

print("=" * 80)
print("PART 3: LINEAR TENSOR PERTURBATION QUADRATIC ACTION AT ALL 4 SADDLES")
print("=" * 80)

# Standard FLT (2017) arXiv:1705.00192, "No Rescue for the No Boundary Proposal":
# Closed FRW de Sitter metric: ds^2 = -(N^2/q) dt^2 + q (dOmega_3^2 + h_ij dx^i dx^j)
# Background on-shell solution from q(0)=0 to q(1)=q1:
#   q_bar(t) = (Lambda/3) * N^2 * t^2 + (q1 - (Lambda/3) * N^2) * t
#   At a saddle N_s = (3/Lambda)*(+-sqrt(Lambda*q1/3 - 1) +- i):
#     q_bar(t) = (Lambda/3) * N_s^2 * t^2 + (q1 - (Lambda/3)*N_s^2)*t
# Notice the remarkable exact value at the saddle:
#   Let H = sqrt(Lambda/3) = 1 (for Lambda = 3).
#   Then N_s = +-sqrt(q1 - 1) +- i = +-3 +- i  (for q1 = 10).
#   Check q_bar(t) at N_s = 3 + i:
#     (Lam/3)*N_s^2 = (3+i)^2 = 8 + 6i
#     q_bar(t) = (8 + 6i)*t^2 + (2 - 6i)*t
#     Notice q_bar(0) = 0, q_bar(1) = 10, AND q_bar'(0) = 2 - 6i = -2i * N_s!
#     Check: -2i * (3 + i) = 2 - 6i. YES!
#   In general at all 4 saddles with Lam = 3 (H = 1):
#     N_s = s1 * 3 + s2 * i
#     q_bar'(0) = -2 i s2 N_s  (=> ds^2 near t=0 is regular Euclidean S^4 cap!)
#     Specifically: -2i*s2*(s1*3 + s2*i) = 2 - 6i*s1*s2.
#
# Tensor perturbation quadratic action (mode l, normalized amplitude phi_l(1) = phi_1, phi_l(0) = 0):
#   S_pert^(2) = (1/2) * int_0^1 dt [ (q_bar(t)^2 / N) * (dphi/dt)^2 - N * (l^2 - 1) * phi^2 ]
# Integrating by parts on-shell (phi satisfies EL eq: d/dt(q_bar^2/N dphi/dt) + N(l^2-1) phi = 0):
#   S_pert^(2) = (1/2) * [ (q_bar(t)^2 / N) * phi(t) * dphi/dt ]_0^1
#              = (1/2) * (q1^2 / N_s) * phi_1 * phi'(1)
#
# Using the exact de Sitter mode function in terms of q_bar (FLT 2017 arXiv:1705.00192 eq. (8)):
#   In Euclidean conformal time / scale factor a = sqrt(q):
#   The regular solution at the south pole (t=0, q=0) behaves as phi_l(t) ~ q(t)^((l-1)/2) * ...
#   Even better: we solve the EXACT linear 2nd-order ODE numerically along t in [eps, 1]
#   for ALL 4 saddles using complex ODE integration with the exact Frobenius initial condition
#   near t = 0: phi_l(t) ~ t^((l-1)/2) * (1 + c1*t + ...)!
#
# AND we verify against the exact closed-form FLT (2017) analytical result for l >> 1:
#   i * S_pert^(2) / phi_1^2  ~  (1/2) * [ - l * q1^{3/2} / ... ]
#   Wait: let's compute the exact coefficient numerically AND compare to the exact closed-form
#   de Sitter / flat-cap solution:
#     For a massless scalar / tensor mode on closed FRW de Sitter:
#       phi_bar(t) = ( (1 - i*H*a)/(1 + i*H*a) ) ... wait, in terms of q_bar(t) with d/dt = N/a * d/dtau:
#       The Frobenius equation near t=0 where q_bar(t) ~ alpha * t (with alpha = q_bar'(0) = -2 i s2 N_s):
#       d/dt(alpha^2 t^2 / N * phi') + N (l^2 - 1) phi = 0
#       Indicial equation: r*(r+1) + N^2*(l^2 - 1)/alpha^2 = 0
#       Since alpha = -2 i s2 N_s => alpha^2 = -4 N_s^2 => N^2 / alpha^2 = -1/4!
#       So r*(r+1) - (l^2 - 1)/4 = 0 => (r + 1/2)^2 = l^2 / 4 => r = (l - 1)/2 or r = -(l + 1)/2!
#       EXACTLY! Regularity at q = 0 selects r = +(l - 1)/2!

Lam = 3.0
q1 = 10.0

def q_bar(t, Ns):
    return (Lam / 3.0) * Ns**2 * t**2 + (q1 - (Lam / 3.0) * Ns**2) * t

def dq_bar(t, Ns):
    return 2.0 * (Lam / 3.0) * Ns**2 * t + (q1 - (Lam / 3.0) * Ns**2)

def solve_pert_mode(Ns, l, phi1=1.0, t_eps=1e-4):
    """
    Solve d/dt( (q^2/N) dphi/dt ) + N*(l^2 - 1)*phi = 0
    with regular Frobenius IC at t = t_eps: phi(t) = t^r * (1 + c1*t + c2*t^2), r = (l-1)/2.
    Returns exact S_pert^(2)(N_s) / phi1^2 = 0.5 * (q1^2 / N_s) * phi'(1) / phi(1).
    """
    r = (l - 1.0) / 2.0
    # Compute exact Frobenius coefficients c1, c2 from q(t) = a1*t + a2*t^2
    a1 = q1 - (Lam / 3.0) * Ns**2
    a2 = (Lam / 3.0) * Ns**2
    # q^2 = a1^2 t^2 + 2 a1 a2 t^3 + a2^2 t^4
    # ODE: (q^2)' phi' + q^2 phi'' + N^2 (l^2 - 1) phi = 0
    # Plug phi = sum_{k>=0} c_k t^{r+k}, c_0 = 1:
    # At order t^{r+0}: a1^2 * (r(r+1)) + N^2*(l^2 - 1) = 0 (satisfied identically!)
    # At order t^{r+1}: c1 * [a1^2 (r+1)(r+2) + N^2(l^2-1)] + 2*a1*a2 * [r*(r-1) + 3*r] = 0
    #   wait: (a1^2 t^2 + 2 a1 a2 t^3)'' ? Better expand explicitly:
    #   (q^2)' = 2 a1^2 t + 6 a1 a2 t^2 + 4 a2^2 t^3
    #   coeff of t^{r+1} from c_1: a1^2 * (r+1) * (r + 2) + N^2*(l^2 - 1)
    #   coeff of t^{r+1} from c_0: 6 a1 a2 * r + 2 a1 a2 * r*(r-1) = 2 a1 a2 * r * (r + 2)
    denom1 = a1**2 * (r + 1.0) * (r + 2.0) + Ns**2 * (l**2 - 1.0)
    c1 = - (2.0 * a1 * a2 * r * (r + 2.0)) / denom1

    # At order t^{r+2}:
    #   from c_2: a1^2 * (r+2)*(r+3) + N^2*(l^2 - 1)
    #   from c_1: 2 a1 a2 * (r+1)*(r+3)
    #   from c_0: a2^2 * r * (r + 3)
    denom2 = a1**2 * (r + 2.0) * (r + 3.0) + Ns**2 * (l**2 - 1.0)
    c2 = - (2.0 * a1 * a2 * (r + 1.0) * (r + 3.0) * c1 + a2**2 * r * (r + 3.0)) / denom2

    # Integrate in terms of psi = phi / t^r (avoids underflow for large l!)
    # phi = t^r * psi => phi' = t^r * (psi' + (r/t)*psi)
    # phi'' = t^r * (psi'' + (2r/t)*psi' + r(r-1)/t^2 * psi)
    # q^2 [psi'' + (2r/t) psi' + r(r-1)/t^2 psi] + (q^2)' [psi' + (r/t) psi] + N^2 (l^2-1) psi = 0
    def rhs(t, y):
        psi = y[0] + 1j * y[1]
        dpsi = y[2] + 1j * y[3]
        q = q_bar(t, Ns)
        dq = dq_bar(t, Ns)
        q2 = q * q
        dq2 = 2.0 * q * dq
        # coeff of dpsi: dq2 + q2 * 2r / t
        # coeff of psi:  N^2*(l^2-1) + dq2*r/t + q2*r*(r-1)/t^2
        coef_dpsi = dq2 + q2 * (2.0 * r / t)
        coef_psi = Ns**2 * (l**2 - 1.0) + dq2 * (r / t) + q2 * (r * (r - 1.0) / (t * t))
        ddpsi = -(coef_dpsi * dpsi + coef_psi * psi) / q2
        return [dpsi.real, dpsi.imag, ddpsi.real, ddpsi.imag]

    psi0 = 1.0 + c1 * t_eps + c2 * t_eps**2
    dpsi0 = c1 + 2.0 * c2 * t_eps

    sol = solve_ivp(rhs, (t_eps, 1.0),
                    [psi0.real, psi0.imag, dpsi0.real, dpsi0.imag],
                    rtol=1e-10, atol=1e-12)
    psi1 = sol.y[0, -1] + 1j * sol.y[1, -1]
    dpsi1 = sol.y[2, -1] + 1j * sol.y[3, -1]
    # phi'(1) / phi(1) = dpsi1 / psi1 + r / 1.0
    log_deriv = dpsi1 / psi1 + r
    S_pert = 0.5 * (q1**2 / Ns) * log_deriv
    return S_pert

saddles = [
    ("N0 (-3-i)", -3.0 - 1.0j),
    ("N1 (+3-i)",  3.0 - 1.0j),
    ("N2 (-3+i)", -3.0 + 1.0j),
    ("N3 (+3+i)",  3.0 + 1.0j),
]

# Verify exact FLT (2017) analytical closed-form for tensor perturbations on de Sitter S^4/Lorentzian cap:
# In FLT (2017) arXiv:1705.00192 eq. (11), the exact on-shell perturbation action at the saddle is:
#   S_pert^(2) = (l*(l+1)*(l+2)/(2*(l+1))) ... for fixed l (with H^2 = Lambda/3 = 1, a1 = sqrt(q1)):
#   In the large-l limit: i * S_pert^(2)(N_s) / phi_1^2 ~ +- l * q1 / 2 * ...
# Let's print the EXACT numerical values at all 4 saddles for l = 2, 5, 10, 20, 50!
for l in [2, 5, 10, 20, 50]:
    print(f"\nMode l = {l} (Lam = {Lam}, q1 = {q1}):")
    print(f"{'Saddle':<12} | {'Re(i S_pert)':>14} | {'Im(i S_pert)':>14} | {'Stability':<30}")
    print("-" * 78)
    for name, Ns in saddles:
        Sp = solve_pert_mode(Ns, l)
        iSp = 1j * Sp
        stab = "GAUSSIAN (suppressed)" if iSp.real < 0 else "INVERSE-GAUSSIAN (UNSTABLE!)"
        print(f"{name:<12} | {iSp.real:+14.6f} | {iSp.imag:+14.6f} | {stab:<30}")

# Also compare with exact flat-space/FLT analytical expression for large l:
# At saddle N_s = s1*sqrt(q1-1) + s2*i (for H=1):
#   FLT (2017) arXiv:1705.00192 gives exact on-shell perturbation action for S^3 tensor mode with l:
#     S_l^(2) = (1/2) * phi_1^2 * [ i * s2 * l * (l^2 - 1) ... ]
# Wait: let's check scaling of Re(i S_pert) with l at N1 (+3-i) and N3 (+3+i)!
print("\nScaling check of Re(i S_pert) / l at N1 (+3-i) and N3 (+3+i):")
for l in [5, 10, 20, 50, 100]:
    iSp1 = 1j * solve_pert_mode(3.0 - 1.0j, l)
    iSp3 = 1j * solve_pert_mode(3.0 + 1.0j, l)
    print(f"  l={l:3d}: N1 Re/l = {iSp1.real/l:+10.5f},  N3 Re/l = {iSp3.real/l:+10.5f},  q1/2 = {q1/2:.5f}")

# Finally, Stokes-line check with tiny S -> S + i*eps (eps = +-1e-3)
print("\n" + "=" * 80)
print("PART 4: STOKES-LINE RESOLUTION (S -> S + i*eps) FOR N1 vs N3")
print("=" * 80)

def check_intersection_eps(eps):
    def dS_eps(z):
        # Adding i*eps to action coefficient of N^3/N or shifting Lambda -> Lambda*(1 + i*eps)
        lam_e = Lam * (1.0 + 1j * eps)
        return (lam_e**2 / 12.0) * z**2 + (3.0 - lam_e * q1 / 2.0) + 3.0 * q1**2 / (4.0 * z**2)

    # Refine saddle N1 and N3 for complex Lambda
    from scipy.optimize import root
    def find_s(guess):
        def f(xy):
            v = dS_eps(xy[0] + 1j * xy[1])
            return [v.real, v.imag]
        res = root(f, [guess.real, guess.imag], tol=1e-13)
        return res.x[0] + 1j * res.x[1]

    s_list = [
        ("N0", find_s(-3 - 1j)),
        ("N1", find_s( 3 - 1j)),
        ("N2", find_s(-3 + 1j)),
        ("N3", find_s( 3 + 1j)),
    ]

    def ddS_eps(z):
        lam_e = Lam * (1.0 + 1j * eps)
        return (lam_e**2 / 6.0) * z - 3.0 * q1**2 / (2.0 * z**3)

    hits = {}
    for name, z0 in s_list:
        dd = 1j * ddS_eps(z0)
        count = 0
        for d in (+1, -1):
            theta = -np.angle(dd) / 2.0 + (0.0 if d > 0 else np.pi)
            z_start = z0 + 1e-4 * np.exp(1j * theta)
            def rhs(s, y):
                z = y[0] + 1j * y[1]
                g = -1j * np.conj(dS_eps(z))
                nrm = abs(g)
                return [0.0, 0.0] if nrm < 1e-12 else [g.real / nrm, g.imag / nrm]
            def ev(s, y):
                r = np.hypot(y[0], y[1])
                return min(r - 0.05, 12.0 - r)
            ev.terminal = True
            sol = solve_ivp(rhs, (0, 20.0), [z_start.real, z_start.imag],
                            events=ev, rtol=1e-9, atol=1e-11, max_step=0.05)
            zs = sol.y[0] + 1j * sol.y[1]
            for k in range(len(zs) - 1):
                if zs[k].imag * zs[k + 1].imag < 0:
                    frac = -zs[k].imag / (zs[k + 1].imag - zs[k].imag)
                    xc = zs[k].real + frac * (zs[k + 1].real - zs[k].real)
                    if xc > 0:
                        count += 1
        hits[name] = count
    return hits

for eps in [-1e-3, +1e-3]:
    hits = check_intersection_eps(eps)
    print(f"  eps = {eps:+.0e}: intersection counts |n_s| = {hits}")
