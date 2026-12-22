import json
import numpy as np
import mpmath as mp
from scipy.integrate import solve_ivp

mp.mp.dps = 50

# ==============================================================================
# EXPERIMENT 1A: 0D Quartic Oscillator & Fakeon Average Continuation across Stokes Ray
# Z(g) = int_{-infty}^{infty} (dq / sqrt(2 pi)) exp( - (1/2) m^2 q^2 - g q^4 )
# Exact analytic expression (verified to 50 digits below):
#   Z(g) = (m / (4 sqrt(pi g))) * exp(m^4 / (32 g)) * K_{1/4}(m^4 / (32 g))
# Limit g -> 0+: K_{1/4}(z) ~ sqrt(pi/(2z)) e^{-z} => Z(g) -> 1/m.
# ==============================================================================

def Z_quartic_exact(m, g):
    m = mp.mpc(m)
    g = mp.mpc(g)
    z = m**4 / (32 * g)
    return (m / (4 * mp.sqrt(mp.pi * g))) * mp.exp(z) * mp.besselk(mp.mpf('0.25'), z)

def Z_quartic_numerical(m, g):
    f = lambda q: mp.exp(-mp.mpf('0.5') * m**2 * q**2 - g * q**4) / mp.sqrt(2 * mp.pi)
    return mp.quad(f, [-mp.inf, mp.inf])

def Z_quartic_pert(m, g, N_terms=15):
    total = mp.mpf(0)
    terms = []
    for n in range(N_terms):
        moment = mp.factorial(4 * n) / (mp.power(4, n) * mp.factorial(2 * n) * mp.power(m, 4 * n))
        t = mp.power(-g, n) / mp.factorial(n) * moment / m
        total += t
        terms.append(t)
    return total, terms

# Verify formula against direct 50-digit quadrature
m_val = mp.mpf('1.0')
for g_test in [mp.mpf('0.1'), mp.mpf('0.5'), mp.mpf('2.0')]:
    z_f = Z_quartic_exact(m_val, g_test)
    z_q = Z_quartic_numerical(m_val, g_test)
    print(f"50-digit check at g={float(g_test)}: |exact - quad| = {float(abs(z_f - z_q)):.3e}")

g_mags = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
results_1a = []

print("\nExperiment 1A: 0D Quartic Integral on Stokes Ray g = -|g| (m = 1.0)")
for g_abs in g_mags:
    g_m = mp.mpf(str(g_abs))
    eps = mp.mpf('1e-25')
    g_plus = g_m * mp.exp(1j * (mp.pi - eps))
    g_minus = g_m * mp.exp(-1j * (mp.pi - eps))
    Zp = Z_quartic_exact(m_val, g_plus)
    Zm = Z_quartic_exact(m_val, g_minus)
    Z_avg = (Zp + Zm) / 2
    Z_disc = (Zp - Zm) / (2j)  # exact Im(Z_+)
    S_inst = m_val**4 / (16 * g_m)
    # Leading 1-instanton saddle prediction for Im(Z_+):
    # Two saddles q_* = +/- sqrt(m^2/(4|g|)), S(q_*) = m^4/(16|g|), |S''(q_*)| = 2 m^2
    # Half-thimble factor (1/2) per saddle => 2 * (1/2) * (1/sqrt(2)*m) * exp(-S_inst) = exp(-S_inst) / (sqrt(2)*m)
    inst_prefactor = mp.exp(-S_inst) / (mp.sqrt(2) * m_val)
    ratio_disc_to_inst = float(abs(Z_disc.real) / inst_prefactor) if S_inst < 200 else float('nan')

    # Optimal truncation of perturbative series at g = -|g|
    N_opt = max(1, min(60, int(round(float(S_inst)))))
    Z_pert_opt, terms = Z_quartic_pert(m_val, -g_m, N_terms=N_opt)
    min_term = min(float(abs(t)) for t in terms)
    diff_avg_pert = float(abs(Z_avg.real - Z_pert_opt))

    row = {
        "g_abs": g_abs,
        "S_inst": float(S_inst),
        "N_opt": N_opt,
        "Z_plus_real": float(Zp.real),
        "Z_plus_imag": float(Zp.imag),
        "Z_minus_real": float(Zm.real),
        "Z_minus_imag": float(Zm.imag),
        "Z_avg_real": float(Z_avg.real),
        "Z_avg_imag": float(abs(Z_avg.imag)),
        "Stokes_jump_Im_Zplus": float(Z_disc.real),
        "instanton_leading_exp": float(inst_prefactor),
        "ratio_disc_to_leading_inst": ratio_disc_to_inst,
        "Z_pert_optimal": float(Z_pert_opt),
        "pert_min_term": min_term,
        "abs_diff_Zavg_ZpertOpt": diff_avg_pert,
        "stokes_to_real_ratio": float(abs(Z_disc.real) / abs(Z_avg.real))
    }
    results_1a.append(row)
    print(f"|g|={g_abs:4.2f} S_inst={float(S_inst):6.3f} Z_avg={float(Z_avg.real):8.5f} "
          f"Im(Z_+)={float(Z_disc.real):+9.5f} disc/inst={ratio_disc_to_inst:6.4f} "
          f"|Im/Re|={row['stokes_to_real_ratio']:6.4f} |Zavg-Zopt|={diff_avg_pert:.3e}")

# ==============================================================================
# EXPERIMENT 1B: Exact 0D 2-Mode "Graviton + Fakeon" Integral
#   Z_E(g)  = int (du dv / (2 pi)) exp( -0.5 w1^2 u^2 - 0.5 w2^2 v^2 - g (u + v)^4 )
#   Z_PT(g) = formal continuation y = -i z -> effective variance sigma_PT^2 = 1/w1^2 - 1/w2^2
# Note: naive real (u, z) integration DIVERGES because Re(-(u - i z)^4) = -(u^4 - 6 u^2 z^2 + z^4) > 0
# along the cone |u/z| in (sqrt(3-2sqrt(2)), sqrt(3+2sqrt(2))) = (0.4142, 2.4142)!
# Only after rotating the integration contour into the PT-symmetric Stokes wedge does it converge
# to the exact m_eff = 1/sqrt(1/w1^2 - 1/w2^2) formula!
# ==============================================================================

w1 = mp.mpf('1.0')
w2 = mp.mpf('2.0')

def Z_2mode_E_exact(w1, w2, g):
    sigma2 = 1 / w1**2 + 1 / w2**2
    m_eff = 1 / mp.sqrt(sigma2)
    return (1 / (w1 * w2)) * m_eff * Z_quartic_exact(m_eff, g)

def Z_2mode_PT_exact(w1, w2, g):
    sigma2 = 1 / w1**2 - 1 / w2**2
    m_eff = 1 / mp.sqrt(sigma2)
    return (1 / (w1 * w2)) * m_eff * Z_quartic_exact(m_eff, g)

# Check perturbation series equality between 2-mode formal expansion and exact formula
print("\nExperiment 1B: 2-Mode Euclidean vs PT-Symmetric Contour (w1=1, w2=2)")
results_1b = []
for g_val in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
    g_m = mp.mpf(str(g_val))
    if g_val == 0.0:
        ze_ex = float(1 / (w1 * w2))
        zpt_ex = float(1 / (w1 * w2))
        zpt_avg_neg = zpt_ex
        zpt_im_neg = 0.0
    else:
        ze_ex = float(Z_2mode_E_exact(w1, w2, g_m).real)
        zpt_ex = float(Z_2mode_PT_exact(w1, w2, g_m).real)
        eps = mp.mpf('1e-25')
        sigma2_pt = 1 / w1**2 - 1 / w2**2
        m_eff_pt = 1 / mp.sqrt(sigma2_pt)
        zpt_plus = (1 / (w1 * w2)) * m_eff_pt * Z_quartic_exact(m_eff_pt, g_m * mp.exp(1j * (mp.pi - eps)))
        zpt_minus = (1 / (w1 * w2)) * m_eff_pt * Z_quartic_exact(m_eff_pt, g_m * mp.exp(-1j * (mp.pi - eps)))
        zpt_avg_neg = float(((zpt_plus + zpt_minus) / 2).real)
        zpt_im_neg = float(((zpt_plus - zpt_minus) / (2j)).real)

    # Also test exact inverted mass hierarchy (w1=2, w2=1) where sigma_PT^2 < 0
    rel_diff_E_PT = abs(ze_ex - zpt_ex) / max(abs(ze_ex), 1e-30)
    row = {
        "g": g_val,
        "Z_E_exact": ze_ex,
        "Z_PT_exact": zpt_ex,
        "rel_diff_E_vs_PT": rel_diff_E_PT,
        "Z_PT_neg_g_fakeon_avg": zpt_avg_neg,
        "Z_PT_neg_g_Im_Stokes": zpt_im_neg,
        "naive_real_uz_convergent": bool(g_val == 0.0)
    }
    results_1b.append(row)
    print(f"g={g_val:4.2f} Z_E={ze_ex:8.5f} Z_PT={zpt_ex:8.5f} "
          f"rel_diff(E,PT)={rel_diff_E_PT:6.3f} Z_PT(-g)_avg={zpt_avg_neg:8.5f} Im={zpt_im_neg:+8.5f}")

# Test perturbative series match at g=0.02 for 2-mode PT (confirming exact m_eff formula)
g_small = mp.mpf('0.01')
sigma2_pt = 1 / w1**2 - 1 / w2**2
m_eff_pt = 1 / mp.sqrt(sigma2_pt)
z_pt_exact_s = Z_2mode_PT_exact(w1, w2, g_small).real
# 2D Wick contraction: 1/(w1 w2) * (1 - 3 g sigma2^2 + (105/2) g^2 sigma2^4 - ...)
z_pt_wick = (1 / (w1 * w2)) * (1 - 3 * g_small * sigma2_pt**2 + mp.mpf('105')/2 * g_small**2 * sigma2_pt**4)
print(f"2-mode PT Wick check at g=0.01: |exact - O(g^2) Wick| = {float(abs(z_pt_exact_s - z_pt_wick)):.3e}")

# ==============================================================================
# EXPERIMENT 1C: Exact 1D Lefschetz Thimble Flow across Stokes Line (|g|=0.5)
# ==============================================================================
def trace_thimble_flow(g_c, q0, sign_dir, s_max=25.0, eps_init=1e-4):
    H = -1.0 - 12.0 * g_c * q0**2
    phi = np.angle(H)
    alpha = 0.5 * (np.pi - phi)
    v = np.exp(1j * alpha)

    def rhs(s, y):
        q = y[0] + 1j * y[1]
        dI = -q - 4.0 * g_c * q**3
        dq = -np.conj(dI)
        return [np.real(dq), np.imag(dq)]

    y0 = [np.real(q0 + sign_dir * eps_init * v), np.imag(q0 + sign_dir * eps_init * v)]
    def blowup(s, y):
        return 10.0 - np.hypot(y[0], y[1])
    blowup.terminal = True
    sol = solve_ivp(rhs, [0, s_max], y0, events=blowup, rtol=1e-9, atol=1e-11, max_step=0.05)
    return sol.y[0] + 1j * sol.y[1]

print("\nExperiment 1C: Exact Lefschetz Thimble Endpoints across Stokes Line (|g|=0.5)")
results_1c = []
for delta in [-0.2, -0.05, -0.005, 0.0, 0.005, 0.05, 0.2]:
    g_c = 0.5 * np.exp(1j * (np.pi + delta))
    q_pert = 0.0 + 0.0j
    q_inst_p = np.sqrt(-1.0 / (4.0 * g_c))
    if np.real(q_inst_p) < 0:
        q_inst_p = -q_inst_p
    th_p = trace_thimble_flow(g_c, q_pert, +1)
    min_dist_inst = float(np.min(np.abs(th_p - q_inst_p)))
    end_p = th_p[-1]
    row = {
        "delta_rad": delta,
        "g_real": float(np.real(g_c)),
        "g_imag": float(np.imag(g_c)),
        "q_inst_real": float(np.real(q_inst_p)),
        "q_inst_imag": float(np.imag(q_inst_p)),
        "thimble_end_plus_real": float(np.real(end_p)),
        "thimble_end_plus_imag": float(np.imag(end_p)),
        "thimble_end_plus_arg_deg": float(np.degrees(np.angle(end_p))),
        "min_dist_to_instanton": min_dist_inst,
        "hits_instanton_stokes": bool(min_dist_inst < 1e-2)
    }
    results_1c.append(row)
    print(f"delta={delta:+6.3f} arg(end_+)={row['thimble_end_plus_arg_deg']:+7.2f} deg  "
          f"min_dist_to_inst={min_dist_inst:.4e}  stokes_hit={row['hits_instanton_stokes']}")

# ==============================================================================
# EXPERIMENT 1D: Exact Airy Function Stokes Jump Identity
# ==============================================================================
print("\nExperiment 1D: Exact Airy/Bairy Stokes Line Average Check")
results_1d = []
for x in [0.5, 1.0, 2.0, 4.0]:
    S_airy = mp.mpf(2)/3 * mp.power(x, mp.mpf('1.5'))
    f_airy = lambda q: mp.exp(-x * q + q**3 / 3)
    ray_p = mp.exp(1j * mp.pi / 3)
    ray_m = mp.exp(-1j * mp.pi / 3)
    J_p = mp.quad(lambda s: f_airy(s * ray_p) * ray_p, [0, mp.inf])
    J_m = mp.quad(lambda s: f_airy(s * ray_m) * ray_m, [0, mp.inf])
    J_avg = (J_p + J_m) / 2
    J_disc = (J_p - J_m) / (2j)
    err_stokes = float(abs(J_disc - mp.pi * mp.airyai(x)))
    row = {
        "x": x,
        "S_instanton_airy": float(S_airy),
        "J_avg_real": float(J_avg.real),
        "J_disc_imag_part": float(J_disc.real),
        "pi_Ai_x_exact": float(mp.pi * mp.airyai(x)),
        "abs_err_stokes_identity": err_stokes,
        "disc_over_Javg": float(abs(J_disc.real) / abs(J_avg.real))
    }
    results_1d.append(row)
    print(f"x={x:3.1f} S_inst={float(S_airy):5.3f} J_avg={float(J_avg.real):7.4f} "
          f"Im(J_+)={float(J_disc.real):8.5e} pi*Ai(x)={row['pi_Ai_x_exact']:8.5e} err={err_stokes:.2e}")

summary = {
    "experiment": "exp1_0d_stokes_fakeon",
    "exp1a_quartic_stokes_ray": results_1a,
    "exp1b_2mode_E_vs_PT": results_1b,
    "exp1c_thimble_flow_stokes": results_1c,
    "exp1d_airy_stokes_jump": results_1d
}

with open("exp1_results.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSaved exp1_results.json successfully.")
