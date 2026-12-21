import numpy as np
from scipy.integrate import solve_ivp

def S_N(N):
    return N**3 + 3j*N**2 - 30.0*N - 30j

def dS_N(N):
    return 3.0*(N**2 + 2j*N - 10.0)

def q_N(t, N):
    return N**2 * t**2 + 2j*N*t - N**2 - 2j*N + 10.0

def f_pert(N, l, rtol=1e-11, atol=1e-13):
    """
    Compute S_pert^(2)(N; l, eps=1) / (2*pi^2) = (1/8) * v(1)/h(1)
    where d/dt( (q^2/N) hdot ) + N l(l+2) h = 0, with h(0) = 0, v(0) = 1.
    """
    w2 = l * (l + 2)
    q0 = q_N(0.0, N)

    if abs(q0) < 1e-9:
        t0 = 1e-5
        qt0 = q_N(t0, N)
        h0 = t0**(0.5 * l)
        hdot0 = 0.5 * l * t0**(0.5 * l - 1.0)
        v0 = (qt0**2 / N) * hdot0
    else:
        t0 = 0.0
        h0 = 0.0 + 0j
        v0 = 1.0 + 0j

    def rhs_ri(t, y):
        h = y[0] + 1j * y[1]
        v = y[2] + 1j * y[3]
        qt = q_N(t, N)
        dh = (N / (qt * qt)) * v
        dv = -N * w2 * h
        return [dh.real, dh.imag, dv.real, dv.imag]

    sol = solve_ivp(rhs_ri, [t0, 1.0], [h0.real, h0.imag, v0.real, v0.imag],
                    method='DOP853', rtol=rtol, atol=atol)
    if not sol.success:
        return np.nan + 1j*np.nan
    h1 = sol.y[0, -1] + 1j * sol.y[1, -1]
    v1 = sol.y[2, -1] + 1j * sol.y[3, -1]
    return (1.0 / 8.0) * (v1 / h1)

def S_tot(N, l, eps):
    return S_N(N) + eps**2 * f_pert(N, l)

def dS_tot(N, l, eps, h_step=1e-6):
    # Central finite difference (analytic in N!)
    return (S_tot(N + h_step, l, eps) - S_tot(N - h_step, l, eps)) / (2.0 * h_step)

def d2S_tot(N, l, eps, h_step=1e-5):
    return (S_tot(N + h_step, l, eps) - 2.0*S_tot(N, l, eps) + S_tot(N - h_step, l, eps)) / (h_step**2)

def track_saddle(l, eps_list, N_init):
    print(f"\n==================== l = {l} (w_l^2 = {l*(l+2)}) | starting from N = {N_init} ====================")
    N_curr = N_init
    # First check unperturbed derivative of f_pert at N_init
    f0 = f_pert(N_init, l)
    df0 = (f_pert(N_init + 1e-6, l) - f_pert(N_init - 1e-6, l)) / 2e-6
    print(f"Unperturbed f_l(N2) = {f0.real:+.6f}{f0.imag:+.6f}j, Re(i f_l) = {(1j*f0).real:+.6f}, f_l'(N2) = {df0.real:+.6f}{df0.imag:+.6f}j")

    # Track with fine continuation steps
    results = {}
    fine_eps = np.linspace(0.0, max(eps_list), 101)
    for e_target in sorted(set(list(fine_eps) + list(eps_list))):
        for _ in range(25):
            g = dS_tot(N_curr, l, e_target)
            if abs(g) < 1e-11:
                break
            dg = d2S_tot(N_curr, l, e_target)
            step = g / dg
            # damping if large
            if abs(step) > 0.2:
                step = step * 0.2 / abs(step)
            N_curr = N_curr - step
        if any(abs(e_target - et) < 1e-12 for et in eps_list):
            SN_val = S_N(N_curr)
            fp_val = f_pert(N_curr, l)
            Sp_val = e_target**2 * fp_val
            St_val = SN_val + Sp_val
            q0 = q_N(0.0, N_curr)
            g_res = abs(dS_tot(N_curr, l, e_target))
            # Check distance to any zero of q(t) along t in [0,1]
            ts = np.linspace(0, 1, 200)
            q_min = np.min(np.abs(q_N(ts, N_curr)))
            results[e_target] = (N_curr, SN_val, Sp_val, St_val, q0, g_res, q_min)

    for e in eps_list:
        N_s, SN_v, Sp_v, St_v, q0, g_res, q_min = results[e]
        re_iSp = (1j * Sp_v).real
        h_tot = (1j * St_v).real
        print(f"  eps={e:4.2f} | N2 = {N_s.real:+.6f}{N_s.imag:+.6f}j | |dS_tot|={g_res:.1e} | "
              f"q(0)={q0.real:+.4f}{q0.imag:+.4f}j | Re(iSp)/(2pi^2)={re_iSp:+.6f} | "
              f"h_tot/(2pi^2)={h_tot:+.6f} | Im(iSt)/(2pi^2)={St_v.real:+.6f}")
    return results

res_l2 = track_saddle(2, [0.01, 0.1, 0.3, 0.5, 1.0], 3.0 - 1j)
res_l10 = track_saddle(10, [0.01, 0.1, 0.3, 0.5, 1.0], 3.0 - 1j)
