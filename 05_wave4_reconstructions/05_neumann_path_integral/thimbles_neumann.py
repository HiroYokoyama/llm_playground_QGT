import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

# ==============================================================================
# PART 1: Lefschetz Thimble & Upward Flow Analysis for Neumann Action
# ==============================================================================
# S_N(N) / (2*pi^2) = L^2*N^3/9 - L*N^2*p0/3 + N*(-L*q1 + p0^2/3 + 3) + p0*q1
# With L = 3, q1 = 10:
# S_N(N) / (2*pi^2) = N^3 - p0*N^2 + N*(p0^2/3 - 27) + 10*p0

L_val = 3.0
q1_val = 10.0

def make_SN(p0):
    def S_N(N):
        return 2*np.pi**2 * (N**3 - p0*N**2 + N*(p0**2/3.0 - 27.0) + 10.0*p0)
    def dS_N(N):
        return 2*np.pi**2 * (3*N**2 - 2*p0*N + (p0**2/3.0 - 27.0))
    def d2S_N(N):
        return 2*np.pi**2 * (6*N - 2*p0)
    return S_N, dS_N, d2S_N

def find_flow_directions(Ns, d2S_N, flow_type='K'):
    # I(N) = i * S_N(N)
    # I''(Ns) = i * d2S_N(Ns)
    # For K (upward flow): dN/dl = conj(I'(N)) => near Ns, d(dN)/dl = conj(I''(Ns) * dN)
    # If dN = r * exp(i*theta), then conj(I''(Ns)) * exp(-i*theta) = |I''| * exp(i*(alpha - theta))
    # We need exp(i*(alpha - theta)) = +exp(i*theta) => 2*theta = alpha (mod 2pi) for K (eigenvalue +|I''|)
    # For J (downward flow): 2*theta = alpha + pi (mod 2pi)
    c = np.conj(1j * d2S_N(Ns))
    alpha = np.angle(c)
    if flow_type == 'K':
        theta1 = alpha / 2.0
    else:
        theta1 = (alpha + np.pi) / 2.0
    return [np.exp(1j * theta1), -np.exp(1j * theta1)]

def integrate_flow(N0, dS_N, flow_type='K', l_max=0.05, r_max=25.0, n_steps=4000):
    sign = 1.0 if flow_type == 'K' else -1.0
    def rhs(lam, y):
        N = y[0] + 1j * y[1]
        dN = sign * np.conj(1j * dS_N(N))
        # Normalize step speed to prevent blow-up at large |N|
        norm = abs(dN)
        if norm > 1e-12:
            dN = dN / norm
        return [dN.real, dN.imag]
    def stop_event(lam, y):
        return r_max - np.hypot(y[0], y[1])
    stop_event.terminal = True
    sol = solve_ivp(rhs, [0, r_max], [N0.real, N0.imag], method='RK45',
                    max_step=0.05, events=stop_event, rtol=1e-9, atol=1e-11)
    return sol.y[0] + 1j * sol.y[1]

def find_real_crossings(curve):
    crossings = []
    for k in range(len(curve) - 1):
        y0, y1 = curve[k].imag, curve[k+1].imag
        if y0 * y1 <= 0 and (y0 != 0 or y1 != 0):
            if y1 == y0:
                continue
            frac = -y0 / (y1 - y0)
            if 0 <= frac <= 1:
                x_cross = curve[k].real + frac * (curve[k+1].real - curve[k].real)
                crossings.append((x_cross, np.sign(y1 - y0)))
    return crossings

print("=" * 75)
print("PART 1: LEFSCHETZ THIMBLES & UPWARD FLOWS (L=3, q1=10)")
print("=" * 75)

for label, p0 in [("p0 = -3i", -3j), ("p0 = +3i", +3j)]:
    S_N, dS_N, d2S_N = make_SN(p0)
    saddles = [p0/3.0 - 3.0, p0/3.0 + 3.0]
    print(f"\n--- {label} ---")
    for idx, Ns in enumerate(saddles):
        h = (1j * S_N(Ns)).real
        theta = (1j * S_N(Ns)).imag
        print(f"\nSaddle N_{idx+1} = {Ns.real:+.1f}{Ns.imag:+.1f}j | h = Re(iS) = {h:+.6f} | Im(iS) = {theta:+.6f}")
        eps = 1e-4
        # Upward flows K_s (determines intersection number with real contour!)
        k_dirs = find_flow_directions(Ns, d2S_N, 'K')
        k_crossings = []
        for d_i, v in enumerate(k_dirs):
            curve = integrate_flow(Ns + eps * v, dS_N, 'K', r_max=20.0)
            end = curve[-1]
            ang_deg = np.degrees(np.angle(end)) % 360
            cx = find_real_crossings(curve)
            k_crossings.extend(cx)
            print(f"  K branch {d_i+1}: ends at r={abs(end):.1f}, angle={ang_deg:.1f} deg | real-axis crossings: {[(round(x,4), int(s)) for x,s in cx]}")
        # Downward flows J_s (thimble asymptotic sectors)
        j_dirs = find_flow_directions(Ns, d2S_N, 'J')
        for d_i, v in enumerate(j_dirs):
            curve = integrate_flow(Ns + eps * v, dS_N, 'J', r_max=20.0)
            end = curve[-1]
            ang_deg = np.degrees(np.angle(end)) % 360
            cx = find_real_crossings(curve)
            print(f"  J branch {d_i+1}: ends at r={abs(end):.1f}, angle={ang_deg:.1f} deg | real-axis crossings: {[(round(x,4), int(s)) for x,s in cx]}")
        # Summary of contribution
        has_pos = any(x > 0 for x, _ in k_crossings)
        has_neg = any(x < 0 for x, _ in k_crossings)
        print(f"  => Contributes to (-inf, +inf)? {'YES' if (has_pos or has_neg) else 'NO'} | Contributes to (0, +inf)? {'YES' if has_pos else 'NO'}")

# Also check h(N) along the real axis N in (-10, 10) for p0 = -3i vs +3i
print("\n--- Morse height h(N) = Re(i*S_N(N)) on real axis (N in R) ---")
for label, p0 in [("p0 = -3i", -3j), ("p0 = +3i", +3j)]:
    S_N, _, _ = make_SN(p0)
    vals = [(x, (1j * S_N(x)).real) for x in [-5, -3, -1, 0, 1, 3, 5]]
    print(f"  {label}: " + ", ".join([f"N={x:+d}: {h:+.1f}" for x, h in vals]))
