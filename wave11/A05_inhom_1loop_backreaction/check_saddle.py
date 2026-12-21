import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

# Parameters from prompt
H_inf = 6.116e-6  # M_Pl (reduced M_Pl = 1)
sigma_crit = 1.553655e10  # M_Pl^-2
ratio_above_heisenberg = 1.301e12

print("=== 1. Verify Minisuperspace Saddle & UV Window Parameters ===")
print(f"H_inf = {H_inf:.6e}")
print(f"1/H_inf^2 = {1/H_inf**2:.6e}")
print(f"sigma_crit = {sigma_crit:.6e}")
print(f"sigma_crit * H_inf^2 = {sigma_crit * H_inf**2:.6f}")
print(f"sigma_Heisenberg (inferred) = {sigma_crit / ratio_above_heisenberg:.6e}")
print(f"12*pi^2 / H_inf^2 (HH exponent 2*Re(i*S_0) or Re(i*S_0)) = {12*np.pi**2 / H_inf**2:.6e}")
print(f"24*pi^2 / H_inf^2 = {24*np.pi**2 / H_inf**2:.6e}")

# Action S_0(N, q_0, q_1; H) in reduced M_Pl = 1 units:
# S_0 = 2*pi^2 * int_0^1 dt [ -3/(4N) * qdot^2 + 3*N - 3*H^2*N*q ]
# Solution: q(t) = H^2 N^2 t^2 + (q_1 - q_0 - H^2 N^2) t + q_0
# Exact on-shell action:
def S0_exact(N, q0, q1, H=1.0):
    return 2 * np.pi**2 * (
        -3 * (q1 - q0)**2 / (4 * N)
        + H**4 * N**3 / 4
        - 3 * H**2 * N * (q0 + q1) / 2
        + 3 * N
    )

def dS0_dN(N, q0, q1, H=1.0):
    return 2 * np.pi**2 * (
        3 * (q1 - q0)**2 / (4 * N**2)
        + 3 * H**4 * N**2 / 4
        - 3 * H**2 * (q0 + q1) / 2
        + 3
    )

def dS0_dq0(N, q0, q1, H=1.0):
    return 2 * np.pi**2 * (
        3 * (q1 - q0) / (2 * N)
        - 3 * H**2 * N / 2
    )

# Test saddle at H=1, q1=10
N2_1 = 3.0 - 1.0j
q1_1 = 10.0
q0_1 = 0.0
print("\nAt H=1, q1=10, q0=0, N2=3-i:")
print(f"  dS0/dN = {dS0_dN(N2_1, q0_1, q1_1, 1.0)}")
print(f"  i*dS0/dq0 + 6*pi^2 = {1j*dS0_dq0(N2_1, q0_1, q1_1, 1.0) + 6*np.pi**2}")
print(f"  i*S0 = {1j*S0_exact(N2_1, q0_1, q1_1, 1.0)}")
print(f"  12*pi^2 = {12*np.pi**2}")

# Test scaling at H = H_inf, q1 = 10/H^2, N2 = (3-i)/H^2
N2_inf = (3.0 - 1.0j) / H_inf**2
q1_inf = 10.0 / H_inf**2
print(f"\nAt H={H_inf:.3e}, q1=10/H^2={q1_inf:.3e}, q0=0, N2=(3-i)/H^2={N2_inf:.3e}:")
print(f"  dS0/dN = {dS0_dN(N2_inf, 0.0, q1_inf, H_inf)}")
print(f"  i*dS0/dq0 + 6*pi^2 = {1j*dS0_dq0(N2_inf, 0.0, q1_inf, H_inf) + 6*np.pi**2}")
print(f"  i*S0 = {1j*S0_exact(N2_inf, 0.0, q1_inf, H_inf)}")
print(f"  Re(i*S0) / (12*pi^2/H^2) = {(1j*S0_exact(N2_inf, 0.0, q1_inf, H_inf)).real / (12*np.pi**2/H_inf**2):.6f}")

# Check exact conformal time integrand N/q(t) on N2_1
# q(t) = (8-6i)t^2 + (2+6i)t
# Note roots of q(t)=0: t=0 and t = -(2+6i)/(8-6i)
t_root2 = -(2+6j)/(8-6j)
print(f"\nSecond root of q(t)=0 on N2: t = {t_root2:.6f}")

# Check exact value of c1 = q1 - q0 - H^2 N^2 on N2
c1 = q1_1 - 0 - N2_1**2
print(f"c1 = {c1}, 2i*N2 = {2j*N2_1}, N2/c1 = {N2_1/c1}")

# For small epsilon = t_min, compute integral of N/q(t) dt from eps to 1
ts = np.linspace(1e-4, 1.0, 100000)
q_vals = N2_1**2 * ts**2 + (q1_1 - N2_1**2) * ts
integrand = N2_1 / q_vals
eta_1 = np.trapezoid(integrand, ts)
print(f"Integral(N/q dt, 1e-4..1) = {eta_1:.6f}")
# Analytical: N/(c1) * ln(t / (t - t_root2)) from eps to 1
# N/c1 = -i/2
ana = (N2_1 / c1) * (np.log(1.0 / (1.0 - t_root2)) - np.log(1e-4 / (1e-4 - t_root2)))
print(f"Analytical integral       = {ana:.6f}")
# Notice Im(N/c1 * (-ln eps)) = Im((-i/2) * (-ln eps)) = +1/2 ln eps < 0 (huge negative imag part!)
# Actually let's check the sign of q(t) and the real/imag parts of eta(1) - eta(eps):
print(f"Re(N/c1 * ln(1/(1-t_root2))) = {((N2_1/c1)*np.log(1/(1-t_root2))).real:.6f}")
print(f"Im(N/c1 * ln(1/(1-t_root2))) = {((N2_1/c1)*np.log(1/(1-t_root2))).imag:.6f}")
