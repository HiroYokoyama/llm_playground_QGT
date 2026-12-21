import numpy as np
from scipy.integrate import solve_ivp

PI = np.pi
Q1 = 10.0

def f_1d(N, sig):
    s2 = sig**2
    num = (1j*N**4
           - 12*PI**2*N**3*s2
           - 6j*N**2*Q1
           - 36j*PI**2*N**2*s2
           + 12j*N**2
           + 36*PI**2*N*Q1*s2
           - 3j*Q1**2
           + 36j*PI**2*Q1*s2)
    den = 2.0 * (N + 3j*PI**2*s2)
    return PI**2 * num / den

def df_1d(N, sig):
    # Analytical derivative via complex step or exact quotient rule
    h = 1e-30
    return (f_1d(N + 1j*h, sig).imag) / h + 1j * ((f_1d(N + h, sig).imag) / h if False else 0)

def df_exact(N, sig):
    s2 = sig**2
    u = (1j*N**4
         - 12*PI**2*N**3*s2
         - 6j*N**2*Q1
         - 36j*PI**2*N**2*s2
         + 12j*N**2
         + 36*PI**2*N*Q1*s2
         - 3j*Q1**2
         + 36j*PI**2*Q1*s2)
    du = (4j*N**3
          - 36*PI**2*N**2*s2
          - 12j*N*Q1
          - 72j*PI**2*N*s2
          + 24j*N
          + 36*PI**2*Q1*s2)
    v = N + 3j*PI**2*s2
    return 0.5 * PI**2 * (du * v - u) / (v * v)

def d2f_exact(N, sig):
    eps = 1e-7
    return (df_exact(N + eps, sig) - df_exact(N - eps, sig)) / (2 * eps)

def trace_ascent(N_saddle, sig, theta, max_s=60.0):
    """Trace both branches of steepest ascent K_s for g(N) = exp(-i*theta)*f_1d(N)."""
    rot = np.exp(-1j * theta)
    g2 = rot * d2f_exact(N_saddle, sig)
    # Ascent directions satisfy Re(g2 * dz^2) > 0 => dz along exp(-i * arg(g2)/2)
    phi2 = np.angle(g2)
    dir_base = np.exp(-0.5j * phi2)
    
    # Define event for crossing Im(N) = 0
    def hit_real_axis(s, y):
        return y[1]
    hit_real_axis.terminal = False
    hit_real_axis.direction = 0

    def rhs(s, y):
        N = y[0] + 1j * y[1]
        # Avoid pole
        if abs(N + 3j*PI**2*sig**2) < 1e-6:
            return [0.0, 0.0]
        gp = rot * df_exact(N, sig)
        v = np.conj(gp)
        mag = abs(v)
        if mag == 0:
            return [0.0, 0.0]
        v = v / mag
        return [v.real, v.imag]

    def stop_far(s, y):
        return 80.0 - np.hypot(y[0], y[1])
    stop_far.terminal = True
    stop_far.direction = -1

    def stop_pole(s, y):
        N = y[0] + 1j * y[1]
        return abs(N + 3j*PI**2*sig**2) - 1e-3
    stop_pole.terminal = True
    stop_pole.direction = -1

    eps0 = 1e-4
    crossings = []
    endpoints = []
    for sign in [+1, -1]:
        N0 = N_saddle + sign * eps0 * dir_base
        sol = solve_ivp(rhs, [0, max_s], [N0.real, N0.imag],
                        method='RK45', rtol=1e-10, atol=1e-12,
                        events=[hit_real_axis, stop_far, stop_pole],
                        max_step=0.25)
        # Check crossings on positive real axis
        if len(sol.t_events[0]) > 0:
            for t_ev, y_ev in zip(sol.t_events[0], sol.y_events[0]):
                if y_ev[0] > 0:
                    # Determine crossing direction (dy/ds)
                    dy = rhs(t_ev, y_ev)[1]
                    crossings.append((sign, y_ev[0], 1 if dy > 0 else -1))
        end_N = sol.y[0, -1] + 1j * sol.y[1, -1]
        endpoints.append((sign, end_N, sol.t[-1]))
    return crossings, endpoints

# Check derivatives at saddles first
print("Sanity check: max |f'(N2)|, |f'(N3)|:")
for sig in [0.05, 0.10, 0.15, 0.25, 0.40, 0.50]:
    N2 = 3.0 - 1.0j
    N3 = 3.0 + 1j * (1.0 - 6*PI**2*sig**2)
    print(f"  sig={sig:.2f}: N3={N3:.4f}, |f'(N2)|={abs(df_exact(N2, sig)):.2e}, |f'(N3)|={abs(df_exact(N3, sig)):.2e}, "
          f"Re(f3-f2)={((f_1d(N3, sig)-f_1d(N2, sig)).real):.4f}, Im(f3-f2)={((f_1d(N3, sig)-f_1d(N2, sig)).imag):.2e}")

print("\n=== STOKES-REGULATED PICARD-LEFSCHETZ INTERSECTION TABLE ===")
print(f"{'sig':>5} | {'theta':>8} | {'|n2|':>4} {'n2_crossings':>28} | {'|n3|':>4} {'n3_crossings':>28}")
print("-" * 92)
for sig in [0.05, 0.10, 0.15, 0.25, 0.40, 0.50]:
    N2 = 3.0 - 1.0j
    N3 = 3.0 + 1j * (1.0 - 6*PI**2*sig**2)
    for theta in [1e-3, -1e-3, 1e-4, -1e-4]:
        c2, e2 = trace_ascent(N2, sig, theta)
        c3, e3 = trace_ascent(N3, sig, theta)
        n2_sum = sum(x[2] for x in c2)
        n3_sum = sum(x[2] for x in c3)
        c2_str = ", ".join(f"x={x[1]:.3f}({x[2]:+d})" for x in c2) if c2 else "none"
        c3_str = ", ".join(f"x={x[1]:.3f}({x[2]:+d})" for x in c3) if c3 else "none"
        print(f"{sig:5.2f} | {theta:+8.1e} | {abs(n2_sum):4d} {c2_str:>28} | {abs(n3_sum):4d} {c3_str:>28}")
