import numpy as np
from scipy.integrate import solve_ivp

def SR(N, beta, Lam=3.0, q1=10.0):
    num = (Lam**2 * N**4 + 6*Lam**2*beta*N**3 - 18*Lam*q1*N**2 - 54*Lam*beta*q1*N
           + 108*N**2 + 162*beta*N - 27*q1**2)
    den = 18.0 * (2.0*N + 3.0*beta)
    return num / den

def dSR(N, beta, Lam=3.0, q1=10.0):
    w = N + 1.5*beta
    return 3.0 * (w**2 - 6*w + 10 - 2.25*beta**2) * (w**2 + 6*w + 10 - 2.25*beta**2) / (4.0 * w**2)

def d2SR(N, beta):
    eps = 1e-7
    return (dSR(N + eps, beta) - dSR(N - eps, beta)) / (2*eps)

def integrate_flow(N0, beta, mode='K', s_max=15.0, pole_tol=0.04, r_max=14.0):
    # mode 'K': ascent of Re(i S_R) -> dN/ds = -i * conj(S_R'(N)) / |S_R'(N)|
    # mode 'J': descent of Re(i S_R) -> dN/ds = +i * conj(S_R'(N)) / |S_R'(N)|
    sign = -1.0 if mode == 'K' else +1.0
    pole = -1.5 * beta

    def rhs(s, y):
        z = y[0] + 1j * y[1]
        dz = dSR(z, beta)
        mag = abs(dz)
        if mag < 1e-14:
            return [0.0, 0.0]
        v = sign * 1j * np.conj(dz) / mag
        return [v.real, v.imag]

    def hit_pole(s, y):
        return np.hypot(y[0] - pole, y[1]) - pole_tol
    hit_pole.terminal = True

    def hit_inf(s, y):
        return r_max - np.hypot(y[0], y[1])
    hit_inf.terminal = True

    sol = solve_ivp(rhs, [0, s_max], [N0.real, N0.imag],
                    method='RK45', rtol=1e-8, atol=1e-10, max_step=0.05,
                    events=[hit_pole, hit_inf])
    zs = sol.y[0] + 1j * sol.y[1]
    end_type = 'max_s'
    if len(sol.t_events[0]) > 0:
        end_type = 'pole'
    elif len(sol.t_events[1]) > 0:
        end_type = 'inf'
    return zs, end_type

def find_real_crossings(zs):
    crossings = []
    for i in range(len(zs) - 1):
        y1, y2 = zs[i].imag, zs[i+1].imag
        if y1 * y2 < 0 or y1 == 0.0:
            if y1 == 0.0 and i > 0:
                continue
            frac = -y1 / (y2 - y1) if (y2 - y1) != 0 else 0.0
            xc = zs[i].real + frac * (zs[i+1].real - zs[i].real)
            crossings.append((xc, 'up' if y2 > y1 else 'down'))
    return crossings

def analyze_beta(beta):
    pole = -1.5 * beta
    sq = np.sqrt(1.0 - 2.25*beta**2)
    saddles = [
        ('s0 (-3-i)', -1.5*beta - 3.0 - 1j*sq),
        ('s1 (-3+i)', -1.5*beta - 3.0 + 1j*sq),
        ('s2 (+3-i)', -1.5*beta + 3.0 - 1j*sq),
        ('s3 (+3+i)', -1.5*beta + 3.0 + 1j*sq),
    ]
    print(f"\n==================== beta = {beta} (N_pole = {pole:.3f}, sqrt = {sq:.6f}) ====================")
    for name, Ns in saddles:
        hs = (1j * SR(Ns, beta)).real
        dd = d2SR(Ns, beta)
        phi = np.angle(1j * dd)
        theta_K = 0.5 * (-phi)
        theta_J = 0.5 * (np.pi - phi)
        eps0 = 1e-4

        print(f"\n{name}: N_s = {Ns.real:+.5f}{Ns.imag:+.5f}j, h/(2pi^2) = {hs:+.6f}")
        for mode, th in [('K', theta_K), ('J', theta_J)]:
            branch_info = []
            for b_idx, d in enumerate([1.0, -1.0]):
                N0 = Ns + eps0 * d * np.exp(1j * th)
                zs, end_type = integrate_flow(N0, beta, mode=mode)
                zend = zs[-1]
                ang_end = np.degrees(np.angle(zend - pole)) if end_type == 'pole' else np.degrees(np.angle(zend))
                cross = find_real_crossings(zs)
                cross_str = ", ".join([f"{xc:+.4f}({dir_})" for xc, dir_ in cross]) if cross else "none"
                branch_info.append(f"  {mode}_b{b_idx}: -> {end_type:4s} ({zend.real:+.2f}{zend.imag:+.2f}j, ang={ang_end:+6.1f} deg) | real x: {cross_str}")
            for line in branch_info:
                print(line)

for b in [0.1, 0.3, 0.5]:
    analyze_beta(b)
