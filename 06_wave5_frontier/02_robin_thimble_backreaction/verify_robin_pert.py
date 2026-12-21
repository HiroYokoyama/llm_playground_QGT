import numpy as np
from scipy.integrate import solve_ivp

def SR(N, beta, Lam=3.0, q1=10.0):
    num = (Lam**2 * N**4 + 6*Lam**2*beta*N**3 - 18*Lam*q1*N**2 - 54*Lam*beta*q1*N
           + 108*N**2 + 162*beta*N - 27*q1**2)
    den = 18.0 * (2.0*N + 3.0*beta)
    return num / den

def q_robin(t, N, beta, Lam=3.0, q1=10.0):
    num = (Lam * N**2 * t**2 * (2*N + 3*beta)
           - 2 * N * t * (Lam * N**2 - 3*q1)
           + 3 * beta * (-Lam * N**2 + 3*q1))
    den = 3.0 * (2*N + 3*beta)
    return num / den

def tensor_action_ode(N, beta, l, q_func, eps=1.0, n_steps=400):
    """
    Integrate tensor perturbation EOM:
        d/dt ( (q^2 / N) * hdot ) + N * l*(l+2) * h = 0
    with h(0) = 0 (regularity/no-boundary-like), h(1) = eps.
    Actually integrate as linear IVP from t=t0 to t=1 with h(t0) = q(t0)^(l/2) (or 0 if q(0)!=0)
    Wait: for general q(0) != 0, solve BVP via shooting: h(0) = 0, hdot(0) = 1 -> rescale by eps / h(1).
    Return S_pert^(2) / (2*pi^2) = (1/8) * (q(1)^2 / N) * h(1) * hdot(1) * (eps/h(1))^2.
    """
    w2 = l * (l + 2)
    q0 = q_func(0.0, N, beta)

    def rhs(t, y):
        h, v = y[0], y[1]  # v = (q^2 / N) * hdot
        qt = q_func(t, N, beta)
        dh = (N / qt**2) * v
        dv = -N * w2 * h
        return [dh, dv]

    if abs(q0) < 1e-8:
        # Regular behavior near t=0 where q(t) ~ qdot0 * t
        t0 = 1e-4
        qt0 = q_func(t0, N, beta)
        # h ~ t^(l/2)
        h0 = t0**(0.5 * l)
        hdot0 = 0.5 * l * t0**(0.5 * l - 1.0)
        v0 = (qt0**2 / N) * hdot0
    else:
        t0 = 0.0
        h0 = 0.0
        v0 = 1.0

    # Split real and imag for solve_ivp
    def rhs_ri(t, y):
        h = y[0] + 1j * y[1]
        v = y[2] + 1j * y[3]
        dh, dv = rhs(t, [h, v])
        return [dh.real, dh.imag, dv.real, dv.imag]

    sol = solve_ivp(rhs_ri, [t0, 1.0], [h0.real, h0.imag, v0.real, v0.imag],
                    method='DOP853', rtol=1e-10, atol=1e-12)
    h1 = sol.y[0, -1] + 1j * sol.y[1, -1]
    v1 = sol.y[2, -1] + 1j * sol.y[3, -1]
    # S_pert^(2)/(2pi^2) = (eps^2 / 8) * (v1 / h1)
    S2 = (eps**2 / 8.0) * (v1 / h1)
    return S2, q0

# Check analytic exact solution on pure dS saddle (Neumann p0=-3i, N = 3 - i and N = -3 - i)
def q_neumann(t, N, p0=-3j, Lam=3.0, q1=10.0):
    return Lam*N**2*t**2/3.0 - Lam*N**2/3.0 - 2*N*p0*t/3.0 + 2*N*p0/3.0 + q1

print("=== SANITY CHECK: Neumann p0 = -3i saddles (q(0) = 0 exact!) ===")
for name, Ns in [('N1 = -3-i', -3.0 - 1j), ('N2 = +3-i', 3.0 - 1j)]:
    for l in [2, 10]:
        S2, q0 = tensor_action_ode(Ns, None, l, lambda t, N, b: q_neumann(t, N), eps=1.0)
        # Note: Re(i S2) < 0 means Gaussian SUPPRESSED; Re(i S2) > 0 means INVERSE-GAUSSIAN!
        print(f"  {name}, l={l:2d}: q(0)={q0.real:+.2e}{q0.imag:+.2e}j | "
              f"S2/(2pi^2) = {S2.real:+.6f}{S2.imag:+.6f}j | Re(i S2)/(2pi^2) = {(1j*S2).real:+.6f}")

print("\n=== ROBIN SADDLES: Linear tensor perturbation (eps = 1.0, h(0) = 0) ===")
for beta in [0.1, 0.3, 0.5]:
    sq = np.sqrt(1.0 - 2.25*beta**2)
    saddles = [
        ('s0 (-3-i)', -1.5*beta - 3.0 - 1j*sq),
        ('s1 (-3+i)', -1.5*beta - 3.0 + 1j*sq),
        ('s2 (+3-i)', -1.5*beta + 3.0 - 1j*sq),
        ('s3 (+3+i)', -1.5*beta + 3.0 + 1j*sq),
    ]
    print(f"\n--- beta = {beta} (N_pole = {-1.5*beta:.3f}) ---")
    for name, Ns in saddles:
        q0 = q_robin(0.0, Ns, beta)
        line = f"  {name}: q(0)={q0.real:+.4f}{q0.imag:+.4f}j"
        for l in [2, 10]:
            S2, _ = tensor_action_ode(Ns, beta, l, q_robin, eps=1.0)
            re_iS2 = (1j * S2).real
            status = "GAUSS" if re_iS2 < 0 else "INV-GAUSS"
            line += f" | l={l}: Re(iS2)/(2pi^2)={re_iS2:+.4f} ({status})"
        print(line)
