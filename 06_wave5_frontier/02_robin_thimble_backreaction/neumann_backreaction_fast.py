import numpy as np
from scipy.integrate import solve_ivp
import time

def S_N(N):
    return N**3 + 3j*N**2 - 30.0*N - 30j

def q_N(t, N):
    return N**2 * t**2 + 2j*N*t - N**2 - 2j*N + 10.0

def f_pert(N, l, rtol=1e-8, atol=1e-10):
    w2 = l * (l + 2)
    q0 = q_N(0.0, N)

    if abs(q0) < 1e-6:
        t0 = 1e-4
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
                    method='RK45', rtol=rtol, atol=atol)
    if not sol.success:
        return np.nan + 1j*np.nan
    h1 = sol.y[0, -1] + 1j * sol.y[1, -1]
    v1 = sol.y[2, -1] + 1j * sol.y[3, -1]
    return (1.0 / 8.0) * (v1 / h1)

def S_tot(N, l, eps):
    return S_N(N) + eps**2 * f_pert(N, l)

def dS_tot(N, l, eps, h_step=1e-5):
    return (S_tot(N + h_step, l, eps) - S_tot(N - h_step, l, eps)) / (2.0 * h_step)

def d2S_tot(N, l, eps, h_step=1e-4):
    return (S_tot(N + h_step, l, eps) - 2.0*S_tot(N, l, eps) + S_tot(N - h_step, l, eps)) / (h_step**2)

t0 = time.time()
print("Timing single f_pert(3-1j, 2):", f_pert(3-1j, 2), f"dt={time.time()-t0:.3f}s", flush=True)
t0 = time.time()
print("Timing single f_pert(3-1j, 10):", f_pert(3-1j, 10), f"dt={time.time()-t0:.3f}s", flush=True)

def track_saddle(l, eps_list, N_init=3.0-1j):
    print(f"\n=== l = {l} (w_l^2 = {l*(l+2)}) ===", flush=True)
    # Use analytic perturbation theory for first guess
    # N2(eps) ≈ N2(0) - eps^2 * f'(N2) / S_N''(N2)
    f0 = f_pert(N_init, l)
    df0 = (f_pert(N_init + 1e-4, l) - f_pert(N_init - 1e-4, l)) / 2e-4
    d2SN0 = 6.0 * (N_init + 1j)  # 6*(3-i+i) = 18
    print(f"Unperturbed: f={f0.real:+.6f}{f0.imag:+.6f}j, f'={df0.real:+.6f}{df0.imag:+.6f}j, Re(i f)={(1j*f0).real:+.6f}", flush=True)

    N_curr = N_init
    eps_steps = sorted(set(list(np.linspace(0.0, 1.0, 21)) + list(eps_list)))
    for e in eps_steps:
        for it in range(15):
            g = dS_tot(N_curr, l, e)
            if not np.isfinite(g):
                print(f"  NaN at eps={e:.3f}, N={N_curr}", flush=True)
                return
            if abs(g) < 1e-7:
                break
            dg = d2S_tot(N_curr, l, e)
            step = g / dg
            if abs(step) > 0.25:
                step = step * 0.25 / abs(step)
            N_curr = N_curr - step
        if any(abs(e - et) < 1e-12 for et in eps_list):
            SN_v = S_N(N_curr)
            fp_v = f_pert(N_curr, l)
            Sp_v = e**2 * fp_v
            St_v = SN_v + Sp_v
            q0 = q_N(0.0, N_curr)
            print(f"  eps={e:4.2f} | N2 = {N_curr.real:+.6f}{N_curr.imag:+.6f}j | |dSt|={abs(dS_tot(N_curr,l,e)):.1e} | "
                  f"q(0)={q0.real:+.4f}{q0.imag:+.4f}j | Re(iSp)={(1j*Sp_v).real:+.6f} | "
                  f"h_tot={(1j*St_v).real:+.6f} | Im(iSt)={St_v.real:+.6f}", flush=True)

track_saddle(2, [0.01, 0.1, 0.3, 0.5, 1.0])
track_saddle(10, [0.01, 0.1, 0.3, 0.5, 1.0])
