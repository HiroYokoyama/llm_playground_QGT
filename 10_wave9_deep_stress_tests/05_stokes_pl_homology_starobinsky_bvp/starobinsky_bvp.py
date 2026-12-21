import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

M_ST = 1.2391e-5
PHI_0 = 5.334
Q1 = 10.0
ALPHA = np.sqrt(2.0 / 3.0)

def V_star(phi):
    return 0.75 * M_ST**2 * (1.0 - np.exp(-ALPHA * phi))**2

def dV_star(phi):
    e = np.exp(-ALPHA * phi)
    return 1.5 * M_ST**2 * ALPHA * e * (1.0 - e)

V0 = V_star(PHI_0)
H0 = np.sqrt(V0 / 3.0)

def v_dim(phi):
    return V_star(phi) / H0**2

def dv_dim(phi):
    return dV_star(phi) / H0**2

def integrate_ode(N_tilde, n_eval=200):
    """Integrate canonical Starobinsky EOMs from t=0 to t=1 using complex state.
    State y = [q, pq, phi, pphi].
    To avoid 0/0 at t=0, start at tiny t0 = 1e-6 using exact Taylor expansion!
    """
    t0 = 1e-6
    vp0 = dv_dim(PHI_0)
    # Exact leading series around t=0 with q(0)=0, pq(0)=-3i, phi(0)=PHI_0, pphi(0)=0
    c = 2j * N_tilde # dq/dt(0) = -(2/3) N_tilde pq(0) = 2i N_tilde
    q_init = c * t0 + 0.5 * (2.0/3.0) * N_tilde**2 * v_dim(PHI_0) * t0**2
    pq_init = -3j - N_tilde * v_dim(PHI_0) * t0
    pphi_init = -0.5 * N_tilde * c * vp0 * t0**2
    # dphi/dt = N_tilde * pphi / q^2 -> -N_tilde^2 * vp0 / (2c)
    dphi0 = -N_tilde**2 * vp0 / (2.0 * c)
    phi_init = PHI_0 + dphi0 * t0

    def rhs(t, y):
        q, pq, phi, pphi = y
        v = v_dim(phi)
        dv = dv_dim(phi)
        dq = -(2.0 / 3.0) * N_tilde * pq
        dpq = N_tilde * (pphi**2 / q**3 - v)
        dphi = N_tilde * pphi / q**2
        dpphi = -N_tilde * q * dv
        return [dq, dpq, dphi, dpphi]

    t_eval = np.linspace(t0, 1.0, n_eval)
    sol = solve_ivp(rhs, [t0, 1.0], [q_init, pq_init, phi_init, pphi_init],
                    method='DOP853', t_eval=t_eval, rtol=1e-11, atol=1e-13)
    return sol

def residual(x):
    N_tilde = x[0] + 1j * x[1]
    sol = integrate_ode(N_tilde, n_eval=20)
    q1_end = sol.y[0, -1]
    diff = q1_end - Q1
    return [diff.real, diff.imag]

# Solve for exact N_tilde with dynamical rolling
res = root(residual, [3.0, -1.0], tol=1e-13)
N2_dyn = res.x[0] + 1j * res.x[1]
N2_0 = 3.0 - 1.0j
sol = integrate_ode(N2_dyn, n_eval=2000)

# Compute Hamiltonian constraint along trajectory
q, pq, phi, pphi = sol.y
t = sol.t
H_constr = -pq**2 / 3.0 + pphi**2 / (2.0 * q**2) + q * v_dim(phi) - 3.0

# Compute action iS (dimensionless factor S_bar = int L dt, and full iS = 2pi^2/H0^2 * i * S_bar)
dq = -(2.0 / 3.0) * N2_dyn * pq
dphi = N2_dyn * pphi / q**2
L_bar = -3.0 * dq**2 / (4.0 * N2_dyn) + q**2 * dphi**2 / (2.0 * N2_dyn) + N2_dyn * (3.0 - q * v_dim(phi))
S_bar_dyn = np.trapezoid(L_bar, t)
# Compare to constant-plateau exact value
S_bar_const = (N2_0**3 / 4.0 + 3.0 * N2_0 * (1.0 - Q1 / 2.0) - 3.0 * Q1**2 / (4.0 * N2_0))

prefac = 2.0 * np.pi**2 / H0**2
iS_bar_dyn = 1j * S_bar_dyn
iS_bar_const = 1j * S_bar_const
dRe_iS_bar = (iS_bar_dyn - iS_bar_const).real
dRe_iS_phys = prefac * dRe_iS_bar

# Slow-roll parameters at t=1 (from Re(phi(1)))
phi1 = phi[-1]
phi1_re = phi1.real
def slow_roll(p):
    e = np.exp(-ALPHA * p)
    vp_over_v = 2.0 * ALPHA * e / (1.0 - e)
    vpp_over_v = 2.0 * ALPHA**2 * (2.0 * e - 1.0) * e / (1.0 - e)**2
    # Wait: compute exact v''/v:
    # V = c (1 - e)^2, V' = 2 c a e (1-e), V'' = 2 c a^2 (-e(1-e) + e^2) = 2 c a^2 e (2e - 1)
    eps_v = 0.5 * vp_over_v**2
    eta_v = vpp_over_v
    ns = 1.0 - 6.0 * eps_v + 2.0 * eta_v
    r = 16.0 * eps_v
    return eps_v, eta_v, ns, r

eps0, eta0, ns0, r0 = slow_roll(PHI_0)
eps1, eta1, ns1, r1 = slow_roll(phi1_re)

# Proper-time velocity dphi/dtau at t=0 and t=1
dphi_dtau = pphi / q**(3.0/2.0)
print("=== STAROBINSKY DYNAMICAL ROLLING SCALARON BVP ===")
print(f"M_St         = {M_ST:.4e} M_Pl")
print(f"V(phi_0)     = {V0:.6e} M_Pl^4 | H0 = {H0:.6e} M_Pl")
print(f"2*pi^2/H0^2  = {prefac:.6e}")
print(f"root success = {res.success} | |q(1)-10| = {abs(q[-1]-Q1):.2e} | max|H| = {np.max(np.abs(H_constr)):.2e}")
print(f"N2_const     = {N2_0}")
print(f"N2_dyn       = {N2_dyn.real:.12f}{N2_dyn.imag:+.12f}j")
print(f"dN2          = {(N2_dyn - N2_0).real:+.4e}{(N2_dyn - N2_0).imag:+.4e}j")
print(f"dN2 / N2     = {((N2_dyn - N2_0)/N2_0).real:+.4e}{((N2_dyn - N2_0)/N2_0).imag:+.4e}j  (|dN2/N2| = {abs((N2_dyn - N2_0)/N2_0):.4e})")
print(f"phi(0)       = {PHI_0:.6f}")
print(f"phi(1)       = {phi1.real:.10f}{phi1.imag:+.6e}j")
print(f"Re(phi(1)-phi(0)) = {phi1.real - PHI_0:+.6e}")
print(f"Im(phi(1)) / Re(phi(1)) = {phi1.imag / phi1.real:+.6e}")
print(f"|dphi/dtau(t=1)| = {abs(dphi_dtau[-1]):.6e}  (Re={dphi_dtau[-1].real:+.4e}, Im={dphi_dtau[-1].imag:+.4e})")
print(f"Re(iS_bar_const) = {iS_bar_const.real:.10f}  (2*pi^2*Re(iS_bar) = {2*np.pi**2*iS_bar_const.real:.6f})")
print(f"Re(iS_bar_dyn)   = {iS_bar_dyn.real:.10f}")
print(f"dRe(iS_bar)      = {dRe_iS_bar:+.6e}")
print(f"dRe(iS_phys)     = {dRe_iS_phys:+.6e}  (fractional vs Re(iS_phys)={dRe_iS_bar/iS_bar_const.real:+.4e})")
print(f"Slow-roll at phi(0)={PHI_0:.3f}: eps={eps0:.6e}, eta={eta0:.6e}, n_s={ns0:.6f}, r={r0:.6f}")
print(f"Slow-roll at phi(1)={phi1_re:.6f}: eps={eps1:.6e}, eta={eta1:.6e}, n_s={ns1:.6f}, r={r1:.6f}")
print(f"d(n_s) = {ns1-ns0:+.3e}, d(r) = {r1-r0:+.3e}")
