"""Symbolic/numerical verification of 4D double-null Einstein-scalar equations and Kretschmann scalar."""
import numpy as np

# Check metric: ds^2 = -e^{2*sigma} du dv + r^2 dOmega^2
# For static metric: ds^2 = -f(r) dt^2 + f(r)^{-1} dr^2 + r^2 dOmega^2
# Tortoise coordinate: dr* = dr / f(r), u = t - r*, v = t + r*
# Then -f(r) du dv = -f(r) (dt^2 - dr*^2) = -f(r) dt^2 + f(r)^{-1} dr^2
# So e^{2*sigma} = f(r), sigma = 0.5 * ln(f(r))
# r_v = +f/2, r_u = -f/2, r_u*r_v = -f^2/4
# r_uv = (f'/2) * r_u = -f*f'/4
# sigma_v = (f'/(2f)) * r_v = f'/4
# sigma_uv = (f''/4) * r_u = -f*f''/8

def check_static(name, f_fn, fp_fn, fpp_fn, K_exact_fn, r_vals):
    print(f"=== {name} ===")
    for r in r_vals:
        f = f_fn(r)
        fp = fp_fn(r)
        fpp = fpp_fn(r)
        e2s = f
        ru = -f / 2.0
        rv = +f / 2.0
        ruv = -f * fp / 4.0
        s_uv = -f * fpp / 8.0
        m_ms = 0.5 * r * (1.0 + 4.0 / e2s * ru * rv)

        # Evolution equation for r_uv in vacuum: -ru*rv/r - e2s/(4r)
        ruv_vac = -ru * rv / r - e2s / (4.0 * r)
        # Evolution equation for sigma_uv in vacuum: ru*rv/r^2 + e2s/(4r^2)
        suv_vac = ru * rv / r**2 + e2s / (4.0 * r**2)

        # Kretschmann components:
        A = 4.0 * s_uv / e2s
        D = (2.0 * m_ms) / r**3
        K_mix = 64.0 * (1.0 / (e2s**2 * r**2)) * ruv**2
        K_calc = 4.0 * A**2 + 4.0 * D**2 + K_mix
        K_true = K_exact_fn(r)
        rel_err = abs(K_calc - K_true) / max(abs(K_true), 1e-30)
        print(f"  r={r:.2f}: m_MS={m_ms:.6f}, K_calc={K_calc:.8e}, K_true={K_true:.8e}, rel_err={rel_err:.2e}, "
              f"ruv-ruv_vac={ruv-ruv_vac:.2e}, suv-suv_vac={s_uv-suv_vac:.2e}")

M = 1.0
Q = 0.6
H = 0.3

check_static(
    "Schwarzschild (M=1)",
    lambda r: 1 - 2*M/r,
    lambda r: 2*M/r**2,
    lambda r: -4*M/r**3,
    lambda r: 48*M**2/r**6,
    [3.0, 5.0, 10.0]
)

check_static(
    "de Sitter (H=0.3)",
    lambda r: 1 - H**2*r**2,
    lambda r: -2*H**2*r,
    lambda r: -2*H**2,
    lambda r: 24*H**4,
    [0.5, 1.0, 2.0]
)

check_static(
    "Reissner-Nordstrom (M=1, Q=0.6)",
    lambda r: 1 - 2*M/r + Q**2/r**2,
    lambda r: 2*M/r**2 - 2*Q**2/r**3,
    lambda r: -4*M/r**3 + 6*Q**2/r**4,
    lambda r: 48*M**2/r**6 - 96*M*Q**2/r**7 + 56*Q**4/r**8,
    [3.0, 5.0, 10.0]
)

# Verify exact sign of r_uv and sigma_uv with Q^2/r^2 and scalar field!
# For RN: G_uv = 8*pi*T_uv^{EM}. r_uv = -ru*rv/r - e2s/(4r) + e2s*Q^2/(4*r^3)
print("\n=== RN Einstein Equation Check ===")
for r in [3.0, 5.0]:
    f = 1 - 2*M/r + Q**2/r**2
    fp = 2*M/r**2 - 2*Q**2/r**3
    fpp = -4*M/r**3 + 6*Q**2/r**4
    ru, rv = -f/2, f/2
    ruv = -f*fp/4
    s_uv = -f*fpp/8
    ruv_rn = -ru*rv/r - f/(4*r) + f*Q**2/(4*r**3)
    suv_rn = ru*rv/r**2 + f/(4*r**2) - f*Q**2/(2*r**4)
    print(f"  r={r:.2f}: ruv err={ruv - ruv_rn:.2e}, suv err={s_uv - suv_rn:.2e}")

# Verify Bianchi / scalar field sign in sigma_uv using d_u(C_v) = 0 and d_v(C_u) = 0
# Constraints:
# C_u = r_uu - 2*sigma_u*r_u + 4*pi*G*r*phi_u^2 = 0
# C_v = r_vv - 2*sigma_v*r_v + 4*pi*G*r*phi_v^2 = 0
# Differentiate C_v with respect to u:
# r_uuv - 2*sigma_uv*r_v - 2*sigma_v*r_uv + 4*pi*G*r_u*phi_v^2 + 8*pi*G*r*phi_v*phi_uv = 0
# Plug in:
# r_uv = -ru*rv/r - e2s/(4r)
# r_uuv = -(r_uu*rv + ru*r_uv)/r + ru*rv*r_u/r^2 - sigma_u*e2s/(2r) + e2s*r_u/(4r^2)
#       = -(2*sigma_u*r_u - 4*pi*G*r*phi_u^2)*rv/r - ru*r_uv/r + ru^2*rv/r^2 - sigma_u*e2s/(2r) + e2s*r_u/(4r^2)
# phi_uv = -(r_u*phi_v + r_v*phi_u)/r
# Let's test numerically with random values for r, sigma, ru, rv, su, sv, phiu, phiv!
print("\n=== Scalar Field Sign Check via d_u(C_v) == 0 ===")
rng = np.random.default_rng(42)
r = 2.3; e2s = 0.7; ru = -0.4; rv = 0.35; su = 0.12; sv = -0.08
phiu = 0.3; phiv = -0.25; G = 1.0
ruv = -ru*rv/r - e2s/(4*r)
ruu = 2*su*ru - 4*np.pi*G*r*phiu**2
rvv = 2*sv*rv - 4*np.pi*G*r*phiv**2
phi_uv = -(ru*phiv + rv*phiu)/r
ruuv = -(ruu*rv + ru*ruv)/r + ru**2*rv/r**2 - 2*su*e2s/(4*r) + e2s*ru/(4*r**2)

for sgn in [+1, -1]:
    s_uv = ru*rv/r**2 + e2s/(4*r**2) + sgn * 4*np.pi*G*phiu*phiv
    du_Cv = ruuv - 2*s_uv*rv - 2*sv*ruv + 4*np.pi*G*ru*phiv**2 + 8*np.pi*G*r*phiv*phi_uv
    print(f"  sign {sgn:+d}: d_u(C_v) = {du_Cv:.3e}")
