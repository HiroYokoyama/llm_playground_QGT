import numpy as np
from scipy.integrate import solve_ivp

PI = np.pi
Q1 = 10.0

def f_1d(N, sig):
    s2 = sig**2
    num = (1j*N**4 - 12*PI**2*N**3*s2 - 6j*N**2*Q1 - 36j*PI**2*N**2*s2
           + 12j*N**2 + 36*PI**2*N*Q1*s2 - 3j*Q1**2 + 36j*PI**2*Q1*s2)
    return PI**2 * num / (2.0 * (N + 3j*PI**2*s2))

def df_exact(N, sig):
    s2 = sig**2
    u = (1j*N**4 - 12*PI**2*N**3*s2 - 6j*N**2*Q1 - 36j*PI**2*N**2*s2
         + 12j*N**2 + 36*PI**2*N*Q1*s2 - 3j*Q1**2 + 36j*PI**2*Q1*s2)
    du = (4j*N**3 - 36*PI**2*N**2*s2 - 12j*N*Q1 - 72j*PI**2*N*s2
          + 24j*N + 36*PI**2*Q1*s2)
    v = N + 3j*PI**2*s2
    return 0.5 * PI**2 * (du * v - u) / (v * v)

def d2f_exact(N, sig):
    eps = 1e-7
    return (df_exact(N + eps, sig) - df_exact(N - eps, sig)) / (2 * eps)

def trace_flow(N_saddle, N_other, sig, theta, ascent=True, max_s=120.0):
    rot = np.exp(-1j * theta)
    g2 = rot * d2f_exact(N_saddle, sig)
    phi2 = np.angle(g2)
    # Ascent: Re(g2 dz^2) > 0 => dz along exp(-i phi2 / 2)
    # Descent: Re(g2 dz^2) < 0 => dz along i * exp(-i phi2 / 2)
    dir_base = np.exp(-0.5j * phi2) * (1.0 if ascent else 1j)
    sgn = 1.0 if ascent else -1.0

    def hit_real(s, y):
        return y[1]
    hit_real.terminal = False
    hit_real.direction = 0

    def rhs(s, y):
        N = y[0] + 1j * y[1]
        if abs(N + 3j*PI**2*sig**2) < 1e-5:
            return [0.0, 0.0]
        v = sgn * np.conj(rot * df_exact(N, sig))
        mag = abs(v)
        return [0.0, 0.0] if mag == 0 else [v.real/mag, v.imag/mag]

    def stop_far(s, y):
        return 100.0 - np.hypot(y[0], y[1])
    stop_far.terminal = True
    stop_far.direction = -1

    def stop_pole(s, y):
        return abs((y[0] + 1j*y[1]) + 3j*PI**2*sig**2) - 5e-3
    stop_pole.terminal = True
    stop_pole.direction = -1

    out = []
    for br in [+1, -1]:
        N0 = N_saddle + br * 1e-4 * dir_base
        sol = solve_ivp(rhs, [0, max_s], [N0.real, N0.imag],
                        method='RK45', rtol=1e-10, atol=1e-12,
                        events=[hit_real, stop_far, stop_pole],
                        max_step=0.2)
        Ns = sol.y[0] + 1j * sol.y[1]
        dmin = np.min(np.abs(Ns - N_other))
        re_end = (rot * f_1d(Ns[-1], sig)).real
        re_start = (rot * f_1d(N_saddle, sig)).real
        cross = [y[0] for y in sol.y_events[0] if y[0] > 0]
        out.append((br, Ns[-1], dmin, re_end - re_start, cross))
    return out

for sig in [0.10, 0.15, 0.25, 0.40]:
    N2 = 3.0 - 1.0j
    N3 = 3.0 + 1j * (1.0 - 6*PI**2*sig**2)
    Npole = -3j*PI**2*sig**2
    print(f"\n=== sigma = {sig:.2f} | N2={N2} | N3={N3:.3f} | Npole={Npole:.3f} ===")
    for theta in [1e-3, -1e-3]:
        print(f"  theta = {theta:+.1e} (STEEPEST ASCENT K):")
        for name, Ns, No in [('K2', N2, N3), ('K3', N3, N2)]:
            res = trace_flow(Ns, No, sig, theta, ascent=True)
            for br, end, dmin, dRe, cr in res:
                cr_str = [round(c, 3) for c in cr]
                print(f"    {name} br={br:+d}: end={end.real:7.2f}{end.imag:+7.2f}j | minDistOther={dmin:.4f} | dRe={dRe:+.1e} | R+cross={cr_str}")
        print(f"  theta = {theta:+.1e} (STEEPEST DESCENT J):")
        for name, Ns, No in [('J2', N2, N3), ('J3', N3, N2)]:
            res = trace_flow(Ns, No, sig, theta, ascent=False)
            for br, end, dmin, dRe, cr in res:
                cr_str = [round(c, 3) for c in cr]
                print(f"    {name} br={br:+d}: end={end.real:7.2f}{end.imag:+7.2f}j | minDistOther={dmin:.4f} | dRe={dRe:+.1e} | R+cross={cr_str}")
