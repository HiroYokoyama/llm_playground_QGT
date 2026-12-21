import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import jv
import sympy as sp

print("=" * 80)
print("PART 2B: LEFSCHETZ THIMBLES & INTERSECTION NUMBERS FOR FLT ACTION (Lam=3, q1=10)")
print("=" * 80)

# FLT action (stripped of 2*pi^2 factor for clean numerics; 12*pi^2/Lam = 2*pi^2 * (6/Lam))
Lam = 3.0
q1 = 10.0
pref = 2.0 * np.pi**2  # 2*pi^2 / (8*pi*G) with 8*pi*G = 1, hbar = 1

def S_flt(z):
    return (Lam**2 / 36.0) * z**3 + (3.0 - Lam * q1 / 2.0) * z - 3.0 * q1**2 / (4.0 * z)

def dS_flt(z):
    return (Lam**2 / 12.0) * z**2 + (3.0 - Lam * q1 / 2.0) + 3.0 * q1**2 / (4.0 * z**2)

def ddS_flt(z):
    return (Lam**2 / 6.0) * z - 3.0 * q1**2 / (2.0 * z**3)

def h_func(z):
    return (1j * S_flt(z)).real

def H_func(z):
    return (1j * S_flt(z)).imag

# Verify exact symbolic Morse height at FLT saddles
Lam_s, q1_s = sp.symbols('Lambda q_1', positive=True)
N_sym = sp.symbols('N')
S_sym = 2 * sp.pi**2 * ((Lam_s**2 / 36) * N_sym**3 + (3 - Lam_s * q1_s / 2) * N_sym - 3 * q1_s**2 / (4 * N_sym))
print("Exact symbolic i*S_FLT(N_s) with Vol(S^3)=2*pi^2, 8*pi*G=hbar=1:")
for s1 in (-1, 1):
    for s2 in (-1, 1):
        Ns = (3 / Lam_s) * (s1 * sp.sqrt(Lam_s * q1_s / 3 - 1) + s2 * sp.I)
        val = sp.simplify(sp.I * S_sym.subs(N_sym, Ns))
        re_val = sp.simplify(sp.re(val))
        im_val = sp.simplify(sp.im(val))
        print(f"  N_s = (3/Lam)*({s1:+d} sqrt(Lam*q1/3-1) {s2:+d} i): Re(iS) = {re_val}, Im(iS) = {im_val}")

saddles = [
    ("N0 (-3-i)", -3.0 - 1.0j),
    ("N1 (+3-i)",  3.0 - 1.0j),
    ("N2 (-3+i)", -3.0 + 1.0j),
    ("N3 (+3+i)",  3.0 + 1.0j),
]

# Flow integration helper with adaptive arclength parameterization:
# dN/ds = sign * (-i * conj(S'(N))) / |S'(N)|
# For downward flow (thimble J_s): sign = -1 => dN/ds = +i * conj(S'(N)) / |S'(N)|
# For upward flow (dual K_s):       sign = +1 => dN/ds = -i * conj(S'(N)) / |S'(N)|
def integrate_flow(z0, direction, sign, s_max=20.0, n_steps=4000):
    """
    direction: +1 or -1 (which of the two rays leaving the saddle)
    sign: -1 for downward (J_s), +1 for upward (K_s)
    """
    # Compute local steepest direction from i*S''(z0)
    # Along flow: i*S''(z0)*(dz)^2 is real; <0 for downward (J), >0 for upward (K)
    dd = 1j * ddS_flt(z0)
    if sign == -1:
        # need arg(dd) + 2*theta = pi (mod 2pi)
        theta = (np.pi - np.angle(dd)) / 2.0
    else:
        # need arg(dd) + 2*theta = 0 (mod 2pi)
        theta = -np.angle(dd) / 2.0
    if direction < 0:
        theta += np.pi

    eps = 1e-4
    z_start = z0 + eps * np.exp(1j * theta)

    def rhs(s, y):
        z = y[0] + 1j * y[1]
        if abs(z) < 0.03 or abs(z) > 15.0:
            return [0.0, 0.0]
        # d(iS)/dz = i * S'(z)
        # gradient of h = Re(iS) is conj(i * S'(z)) = -i * conj(S'(z))
        grad_h = -1j * np.conj(dS_flt(z))
        norm = abs(grad_h)
        if norm < 1e-12:
            return [0.0, 0.0]
        v = sign * grad_h / norm
        return [v.real, v.imag]

    def hit_boundary(s, y):
        r = np.hypot(y[0], y[1])
        return min(r - 0.05, 12.0 - r)
    hit_boundary.terminal = True

    sol = solve_ivp(rhs, (0, s_max), [z_start.real, z_start.imag],
                    t_eval=np.linspace(0, s_max, n_steps),
                    events=hit_boundary, rtol=1e-9, atol=1e-11, max_step=0.05)
    zs = sol.y[0] + 1j * sol.y[1]
    return zs

def find_pos_real_crossings(zs):
    """Find crossings of Im(z) = 0 with Re(z) > 0."""
    crossings = []
    im = zs.imag
    re = zs.real
    for k in range(len(zs) - 1):
        if im[k] == 0 and re[k] > 0:
            crossings.append((re[k], 0))
        elif im[k] * im[k + 1] < 0:
            frac = -im[k] / (im[k + 1] - im[k])
            xc = re[k] + frac * (re[k + 1] - re[k])
            if xc > 0:
                dir_sign = 1 if (im[k + 1] - im[k]) > 0 else -1
                crossings.append((xc, dir_sign))
    return crossings

def find_neg_real_crossings(zs):
    """Find crossings of Im(z) = 0 with Re(z) < 0."""
    crossings = []
    im = zs.imag
    re = zs.real
    for k in range(len(zs) - 1):
        if im[k] * im[k + 1] < 0:
            frac = -im[k] / (im[k + 1] - im[k])
            xc = re[k] + frac * (re[k + 1] - re[k])
            if xc < 0:
                crossings.append(xc)
    return crossings

print("\nUpward flow K_s trajectories (determining intersection number n_s with C = (0, +inf)):")
print("-" * 80)
for name, z0 in saddles:
    print(f"\nSaddle {name}: h_norm = {h_func(z0):+.6f}, h_phys = {pref*h_func(z0):+.6f}, H_norm = {H_func(z0):+.6f}")
    pos_crossings_all = []
    for d in (+1, -1):
        zs = integrate_flow(z0, direction=d, sign=+1)
        z_end = zs[-1]
        pos_c = find_pos_real_crossings(zs)
        neg_c = find_neg_real_crossings(zs)
        # Check if flow hits another saddle
        near_saddle = [n for n, zs_pt in saddles if abs(z_end - zs_pt) < 0.2 and n != name]
        # Check direction (angle at endpoint)
        end_desc = f"z_end={z_end.real:+.3f}{z_end.imag:+.3f}i (|z|={abs(z_end):.2f}, arg={np.angle(z_end)/np.pi:+.2f}pi)"
        if abs(z_end) < 0.1:
            end_desc += " -> SINGULARITY N=0"
        elif abs(z_end) > 10.0:
            end_desc += " -> ASYMPTOTIC INF"
        if near_saddle:
            end_desc += f" -> NEAR SADDLE {near_saddle}"
        pos_crossings_all.extend(pos_c)
        print(f"  K ray {d:+d}: {end_desc} | max_H_drift={np.max(np.abs(H_func(zs)-H_func(z0))):.2e}")
        if pos_c:
            print(f"           CROSSES (0, +inf) at Re(N) = {[round(x[0], 5) for x in pos_c]} (orientation {[x[1] for x in pos_c]})")
        if neg_c:
            print(f"           Crosses (-inf, 0) at Re(N) = {[round(x, 5) for x in neg_c]}")
    print(f"  => Intersection count with (0, +inf): |n_s| = {len(pos_crossings_all)}")

print("\nDownward flow J_s (Lefschetz thimble) asymptotic ends:")
print("-" * 80)
for name, z0 in saddles:
    print(f"\nThimble J_{name}:")
    for d in (+1, -1):
        zs = integrate_flow(z0, direction=d, sign=-1)
        z_end = zs[-1]
        pos_c = find_pos_real_crossings(zs)
        end_desc = f"z_end={z_end.real:+.3f}{z_end.imag:+.3f}i (|z|={abs(z_end):.2f}, arg={np.angle(z_end)/np.pi:+.2f}pi)"
        if abs(z_end) < 0.1:
            end_desc += " -> N=0 (h -> -inf)"
        elif abs(z_end) > 10.0:
            end_desc += " -> INF (h -> -inf)"
        print(f"  J ray {d:+d}: {end_desc} | h_end={h_func(z_end):+.2f} | max_H_drift={np.max(np.abs(H_func(zs)-H_func(z0))):.2e}")
        if pos_c:
            print(f"           Crosses (0, +inf) at Re(N) = {[round(x[0], 5) for x in pos_c]}")

# Also check Stokes line condition: Im(iS) equal between saddles?
print("\nStokes line check (Delta Im(iS) between saddle pairs):")
for i in range(len(saddles)):
    for j in range(i + 1, len(saddles)):
        n1, z1 = saddles[i]
        n2, z2 = saddles[j]
        dH = H_func(z1) - H_func(z2)
        dh = h_func(z1) - h_func(z2)
        stokes = "  <-- ON STOKES LINE (same Im(iS))!" if abs(dH) < 1e-8 else ""
        print(f"  ({n1}, {n2}): Delta h = {dh:+.4f}, Delta H = {dH:+.4f}{stokes}")
