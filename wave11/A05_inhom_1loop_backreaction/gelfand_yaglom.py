import numpy as np
from scipy.integrate import solve_ivp

def q_of_t(t, N, q0, q1=10.0, H=1.0):
    return H**2 * N**2 * t**2 + (q1 - q0 - H**2 * N**2) * t + q0

def solve_u_ell(ell, N, q0, q1=10.0, H=1.0, rtol=1e-11, atol=1e-13):
    """
    Solve u''(t) + [N^2 * ell*(ell+2) / q(t)^2 - 2*H^2*N^2 / q(t)] u(t) = 0
    with u(0) = 0, u'(0) = N / q0 (for q0 != 0).
    For large ell, we integrate the log-scaled variables or use adaptive rescaling
    to avoid overflow.
    Returns ln(u(1)).
    """
    k2 = ell * (ell + 2)
    N2 = N**2
    qddot = 2.0 * H**2 * N2

    # Integrate in chunks with rescaling of (u, u') to prevent overflow/underflow
    n_steps = 20
    ts = np.linspace(0.0, 1.0, n_steps + 1)
    y = np.array([0.0 + 0.0j, N / q0], dtype=np.complex128)
    log_scale = 0.0 + 0.0j

    def rhs(t, state):
        u, up = state
        qt = qddot * 0.5 * t**2 + (q1 - q0 - H**2 * N2) * t + q0
        # u'' = -[N^2*k2/q^2 - qddot/q] * u
        upp = -(N2 * k2 / qt**2 - qddot / qt) * u
        return [up, upp]

    for i in range(n_steps):
        sol = solve_ivp(
            rhs, (ts[i], ts[i+1]), y,
            method='DOP853', rtol=rtol, atol=atol
        )
        if not sol.success:
            raise RuntimeError(f"ODE failed at ell={ell}, step={i}: {sol.message}")
        y = sol.y[:, -1]
        norm = max(abs(y[0]), abs(y[1]))
        if norm > 1e10 or (norm < 1e-10 and norm > 0):
            y = y / norm
            log_scale += np.log(norm)

    return log_scale + np.log(y[0])

def solve_u_ell_ratio(ell, N, q0, q1=10.0, H=1.0, rtol=1e-11, atol=1e-13):
    """Returns ln(u_ell(1) / u_0(1)) using exact log-amplitude tracking."""
    return solve_u_ell(ell, N, q0, q1, H, rtol, atol) - solve_u_ell(0, N, q0, q1, H, rtol, atol)

# Exact conformal time integral T(N, q0) = int_0^1 N / q(t) dt
def conformal_T(N, q0, q1=10.0, H=1.0):
    # q(t) = a t^2 + b t + c
    a = H**2 * N**2
    b = q1 - q0 - a
    c = q0
    disc = np.sqrt(b**2 - 4*a*c)
    r1 = (-b + disc) / (2*a)
    r2 = (-b - disc) / (2*a)
    # Use numerical Gauss-Legendre on [0,1] for guaranteed branch continuity!
    xg, wg = np.polynomial.legendre.leggauss(256)
    t = 0.5 * (xg + 1.0)
    w = 0.5 * wg
    qt = a * t**2 + b * t + c
    return np.sum(w * N / qt)

# Test for N2 = 3 - i, q0 = 0.1 (cleanly away from south pole singularity) and q0 = 0.01
N2 = 3.0 - 1.0j
for q0_test in [0.1, 0.01]:
    T = conformal_T(N2, q0_test)
    print(f"\n=== Test at N2 = {N2}, q0 = {q0_test}, q1 = 10 ===")
    print(f"Conformal time T(N2, q0) = {T:.8f}")
    # Also compute potential integral int_0^1 (qddot / q) * (q / N) dt = int_0^1 (2*H^2*N) dt
    # In conformal time: v'' + (omega^2 - U(eta)) v = 0 where U = a''/a = 2*H^2*q - 1
    # WKB: ln(u_ell(1)) ~ -ln(omega) - 1/2 ln(q0*q1) + ln(sin(omega * T))
    # where omega = ell + 1
    # Exact WKB phase: int_0^1 sqrt(k^2 - U(eta)) d eta
    #   = k * T - (1/(2*k)) * int_0^1 (2*H^2*N) dt + O(1/k^3)
    #   WAIT: check! U(eta) d eta = (2*H^2*q - 1) * (N/q) dt = (2*H^2*N - N/q) dt!
    #   With k^2 = ell*(ell+2) = (ell+1)^2 - 1, k^2 - U = (ell+1)^2 - 2*H^2*q!
    #   So omega = ell + 1, and int_0^1 2*H^2*q d eta = 2*H^2*N!
    ells = [2, 5, 10, 20, 40, 60, 80, 100]
    vals = []
    for l in ells:
        ln_u = solve_u_ell(l, N2, q0_test)
        omega = l + 1.0
        # Choose sign of i*T so that Re(i*omega*T) > 0 or check both
        # Here T.imag < 0 => Re(i*T) = -T.imag > 0!
        # So sin(omega*T) = (e^{i*omega*T} - e^{-i*omega*T}) / (2i) ~ e^{i*omega*T} / (2i)
        ln_wkb0 = (
            1j * omega * T
            - np.log(2j * omega)
            - 0.5 * np.log(q0_test * 10.0)
            + np.log(N2 / q0_test)
            - 1j * (1.0 / (2.0 * omega)) * (2.0 * N2)
        )
        # Note: u'(0) = N/q0, while standard v_WKB'(0) = omega * sqrt(q1/q0)? Wait:
        # In t: v(t) = u(t)/sqrt(q(t)), dv/dt = u'/sqrt(q) - ..., at t=0: v(0)=0, v'(0) = u'(0)/sqrt(q0)
        # In eta: dv/deta = (q/N) dv/dt = (sqrt(q0)/N) u'(0) = (sqrt(q0)/N)*(N/q0) = 1/sqrt(q0).
        # Standard WKB: v(eta) ~ (1/(omega * sqrt(q0))) sin(omega * eta)
        # => u(1) = sqrt(q1) * v(1) ~ sqrt(q1/q0) * (1/omega) * sin(omega * T)
        ln_wkb = (
            1j * omega * T
            - np.log(2j * omega)
            + 0.5 * np.log(10.0 / q0_test)
            - 1j * (1.0 / (2.0 * omega)) * (2.0 * N2)
        )
        diff = ln_u - ln_wkb
        # Wrap imaginary part to (-pi, pi]
        diff_im = (diff.imag + np.pi) % (2*np.pi) - np.pi
        vals.append((l, ln_u, diff.real, diff_im))
        print(f"  l={l:3d}: ln_u = {ln_u.real:+11.5f}{ln_u.imag:+11.5f}i | diff = {diff.real:+10.6e}{diff_im:+10.6e}i")
