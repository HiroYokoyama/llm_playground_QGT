import json
import math
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import j0, j1

t0 = time.time()

# ==============================================================================
# PART 1: EXACT STAROBINSKY EINSTEIN-FRAME BACKGROUND EOM
# ==============================================================================
ALPHA = math.sqrt(2.0 / 3.0)

def dV_over_V(phi):
    ex = math.exp(-ALPHA * phi)
    return 2.0 * ALPHA * ex / (1.0 - ex)

def V_norm(phi):
    return (1.0 - math.exp(-ALPHA * phi)) ** 2

def starobinsky_ode(N, y):
    phi, dphi = y
    eps_H = 0.5 * dphi * dphi
    ddphi = -(3.0 - eps_H) * (dphi + dV_over_V(phi))
    return [dphi, ddphi]

def end_of_inflation_event(N, y):
    return 0.5 * y[1] * y[1] - 1.0

end_of_inflation_event.terminal = True
end_of_inflation_event.direction = 1.0

sol_bg = solve_ivp(
    starobinsky_ode,
    [0.0, 200.0],
    [6.2, -dV_over_V(6.2)],
    events=end_of_inflation_event,
    method="DOP853",
    rtol=1e-12,
    atol=1e-14,
    dense_output=True,
)
N_end = float(sol_bg.t_events[0][0])
phi_end, dphi_end = sol_bg.y_events[0][0]
eps_end = 0.5 * dphi_end * dphi_end
V_end = V_norm(phi_end)
H_end_norm = math.sqrt(V_end / (3.0 - eps_end))

# Cross-check attractor convergence with phi_init = 6.8
sol_bg_chk = solve_ivp(
    starobinsky_ode,
    [0.0, 400.0],
    [6.8, -dV_over_V(6.8)],
    events=end_of_inflation_event,
    method="DOP853",
    rtol=1e-12,
    atol=1e-14,
    dense_output=True,
)
phi_end_chk = float(sol_bg_chk.y_events[0][0][0])
phi_end_epsV1 = math.log(1.0 + 2.0 / math.sqrt(3.0)) / ALPHA

def eval_starobinsky_at_Nstar(N_star):
    N_val = N_end - N_star
    phi, dphi = sol_bg.sol(N_val)
    eps_H = 0.5 * dphi * dphi
    ddphi = -(3.0 - eps_H) * (dphi + dV_over_V(phi))
    eta_H = 2.0 * ddphi / dphi
    V_s = V_norm(phi)
    H_s_norm = math.sqrt(V_s / (3.0 - eps_H))
    c_H = H_end_norm / H_s_norm
    V_ratio = V_end / V_s
    return {
        "N_star": float(N_star),
        "phi_star_MP": float(phi),
        "dphi_dN_star": float(dphi),
        "eps_H_star": float(eps_H),
        "eta_H_star": float(eta_H),
        "V_end_over_V_star": float(V_ratio),
        "c_H": float(c_H),
        "c_H_SR_Vonly": float(math.sqrt(V_ratio)),
        "n_s": float(1.0 - 2.0 * eps_H - eta_H),
        "r": float(16.0 * eps_H),
    }

N_star_grid = np.array([50.0, 52.0, 54.0, 55.0, 56.0, 58.0, 60.0, 61.0, 62.0, 62.5, 63.0, 64.0, 65.0])
bg_table = [eval_starobinsky_at_Nstar(n) for n in N_star_grid]

# ==============================================================================
# PART 2: EXACT SMOOTH-TRANSITION MUKHANOV-SASAKI TENSOR MODE EQUATION
#         NORMALIZED TO THE EXACT ASYMPTOTIC KINATION-RADIATION CROSSING
# ==============================================================================
# For both profiles, w(N) -> 1 as N -> -inf and w(N) -> 1/3 as N -> +inf.
# We shift ln H(N) so that the exact asymptotes are:
#   ln(H / H_asymp) -> -3 N  (N -> -inf, kination)
#   ln(H / H_asymp) -> -2 N  (N -> +inf, radiation)
# Thus the two asymptotes intersect strictly at N = 0 with H = H_asymp,
# and x_asymp = k / (2 a_0 H_asymp) = f / (2 f_reh^asymp) is directly comparable
# across ALL transition widths Delta N_tr and profile shapes!
def ln_H_tanh_asymp(N, dN_tr):
    arg = 2.0 * N / dN_tr
    lncosh = (abs(arg) - math.log(2.0)) if abs(arg) > 50.0 else math.log(math.cosh(arg))
    # Remove the -0.25*dN_tr*ln(2) offset so asymptotes are -3N and -2N
    return -2.5 * N + 0.25 * dN_tr * (lncosh + math.log(2.0))

def ln_H_pl_asymp(N, dN_tr):
    s = dN_tr / 2.0
    # int_0^N [-(5/2) + (1/2) n/sqrt(n^2+s^2)] dn = -2.5 N + 0.5*(sqrt(N^2+s^2) - s)
    # Remove the -0.5*s offset so asymptotes are -3N and -2N
    return -2.5 * N + 0.5 * math.sqrt(N * N + s * s)

def solve_smooth_transfer(x_asymp, dN_tr, kind="tanh"):
    if kind == "tanh":
        ln_H = lambda N: ln_H_tanh_asymp(N, dN_tr)
        def eps_H_fn(N):
            arg = 2.0 * N / dN_tr
            tnh = math.tanh(arg) if abs(arg) < 50.0 else (1.0 if arg > 0 else -1.0)
            return 2.5 - 0.5 * tnh
        w_tail = 2.0
    else:
        s = dN_tr / 2.0
        ln_H = lambda N: ln_H_pl_asymp(N, dN_tr)
        eps_H_fn = lambda N: 2.5 - 0.5 * N / math.sqrt(N * N + s * s)
        w_tail = 3.0

    y_fn = lambda N: (2.0 * x_asymp) / math.exp(N + ln_H(N))

    N_i = -max(w_tail * dN_tr, 0.5)
    while y_fn(N_i) > 0.02 and N_i > -12.0:
        N_i -= 0.25

    N_f = max(w_tail * dN_tr, 0.5)
    while y_fn(N_f) < 25.0 and N_f < 12.0:
        N_f += 0.25

    y_i = y_fn(N_i)
    h_i = 1.0 - (y_i ** 2) / 16.0
    dh_i = -(y_i ** 2) / 4.0

    def ode(N, state):
        h, dh = state
        y = y_fn(N)
        return [dh, -(3.0 - eps_H_fn(N)) * dh - (y * y) * h]

    sol = solve_ivp(ode, [N_i, N_f], [h_i, dh_i], method="DOP853", rtol=1e-7, atol=1e-9)
    h_f, dh_f = sol.y[:, -1]
    y_f = y_fn(N_f)
    R_num = (y_f * h_f) ** 2 + (h_f + dh_f) ** 2
    R_sudden = (2.0 * x_asymp) ** 2 * (j0(x_asymp) ** 2 + (j0(x_asymp) / (2.0 * x_asymp) - j1(x_asymp)) ** 2)
    R_asymp = (8.0 / math.pi) * x_asymp
    return float(R_num), float(R_sudden), float(R_asymp)

dN_tr_list = [0.1, 0.5, 1.0, 2.0]
x_test_list = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]

transfer_tanh = {}
for dN_tr in dN_tr_list:
    rows = []
    for x in x_test_list:
        R_num, R_sud, R_asymp = solve_smooth_transfer(x, dN_tr, kind="tanh")
        C_eff = R_num / (2.0 * x)
        rows.append({
            "x_asymp": x,
            "f_over_freh": 2.0 * x,
            "R_num": R_num,
            "R_sudden": R_sud,
            "R_asymp_4_over_pi": R_asymp,
            "C_num_over_sudden": R_num / R_sud,
            "C_eff_coeff": C_eff,
            "ratio_to_4_over_pi": C_eff / (4.0 / math.pi),
        })
    transfer_tanh[str(dN_tr)] = rows

pl_check = {}
for dN_tr in dN_tr_list:
    R_pl, R_sud, _ = solve_smooth_transfer(5.0, dN_tr, kind="powerlaw")
    R_th, _, _ = solve_smooth_transfer(5.0, dN_tr, kind="tanh")
    pl_check[str(dN_tr)] = {
        "x_asymp": 5.0,
        "f_over_freh": 10.0,
        "C_eff_tanh": R_th / 10.0,
        "C_eff_powerlaw": R_pl / 10.0,
        "ratio_tanh_to_4pi": (R_th / 10.0) / (4.0 / math.pi),
        "ratio_pl_to_4pi": (R_pl / 10.0) / (4.0 / math.pi),
    }

sudden_limit_check = []
for x in [1.0, 2.0, 5.0]:
    R_num, R_sud, _ = solve_smooth_transfer(x, 0.02, kind="tanh")
    sudden_limit_check.append({
        "x_asymp": x,
        "R_num_dN002": R_num,
        "R_sudden_bessel": R_sud,
        "rel_diff": (R_num - R_sud) / R_sud,
        "C_eff_dN002": R_num / (2.0 * x),
        "ratio_to_4_over_pi": (R_num / (2.0 * x)) / (4.0 / math.pi),
    })

# ==============================================================================
# PART 3: EXACT STAROBINSKY KINATION CEILING N_*^{max} & n_s^{max} vs P-ACT-LB
# ==============================================================================
A_s_Planck = 2.10e-9
k_pivot_Mpc = 0.05
M_P_GeV = 2.435e18
T_0_GeV = 2.7255 * 8.617333262e-14
k_pivot_over_a0_MP = (k_pivot_Mpc * 6.3924e-39) / M_P_GeV
g_star = 106.75
g_star_s = 106.75
g_star_s0 = 3.909

N_0_base = (
    -math.log(k_pivot_over_a0_MP)
    + (1.0 / 3.0) * math.log(g_star_s0 / g_star_s)
    + math.log(T_0_GeV / M_P_GeV)
    - 0.25 * math.log(90.0 / (math.pi ** 2 * g_star))
)

Omega_gamma_h2 = 2.4728e-5
F_rel = (g_star / 2.0) * (g_star_s0 / g_star_s) ** (4.0 / 3.0)
prefactor_Omega_GW_RD_h2 = (1.0 / 24.0) * Omega_gamma_h2 * F_rel

def exact_N_star_for_kination(N_star_guess, C_eff, dNeff_max, use_cH=True, include_end_factor=True):
    info = eval_starobinsky_at_Nstar(N_star_guess)
    eps_H = info["eps_H_star"]
    c_H = info["c_H"] if use_cH else 1.0
    H_star_MP = math.sqrt(8.0 * math.pi ** 2 * eps_H * A_s_Planck)
    V_s = V_norm(info["phi_star_MP"])
    M_MP = H_star_MP * math.sqrt((3.0 - eps_H) / (0.75 * V_s))

    P_T_star = 16.0 * eps_H * A_s_Planck
    Omega_GW_RD_h2 = prefactor_Omega_GW_RD_h2 * P_T_star
    c_H_PT_factor = (c_H ** 2) if include_end_factor else 1.0
    Omega_GW_RD_h2_end = Omega_GW_RD_h2 * c_H_PT_factor

    bound = 5.616e-6 * dNeff_max
    f_ratio_max = bound / (C_eff * Omega_GW_RD_h2_end)
    N_star_RHS = N_0_base + 0.5 * math.log(H_star_MP) - 0.5 * math.log(c_H) + 0.25 * math.log(f_ratio_max)
    N_kin = 0.5 * math.log(f_ratio_max)
    H_end_MP = c_H * H_star_MP
    H_reh_MP = H_end_MP * (f_ratio_max ** (-1.5))
    T_reh_GeV = ((90.0 / (math.pi ** 2 * g_star)) ** 0.25) * math.sqrt(H_reh_MP) * M_P_GeV
    return {
        "N_star_RHS": float(N_star_RHS),
        "residual": float(N_star_RHS - N_star_guess),
        "H_star_MP": float(H_star_MP),
        "H_end_MP": float(H_end_MP),
        "M_MP": float(M_MP),
        "c_H": float(c_H),
        "f_end_over_f_reh": float(f_ratio_max),
        "N_kin": float(N_kin),
        "T_reh_GeV": float(T_reh_GeV),
        "Omega_GW_RD_h2_star": float(Omega_GW_RD_h2),
        "Omega_GW_RD_h2_end": float(Omega_GW_RD_h2_end),
        "n_s": info["n_s"],
        "r": info["r"],
        "eps_H_star": info["eps_H_star"],
        "eta_H_star": info["eta_H_star"],
        "V_end_over_V_star": info["V_end_over_V_star"],
    }

def solve_N_star_max(C_eff, dNeff_max, use_cH=True, include_end_factor=True):
    f = lambda n: exact_N_star_for_kination(n, C_eff, dNeff_max, use_cH, include_end_factor)["residual"]
    n_sol = brentq(f, 50.0, 68.0, xtol=1e-10)
    res = exact_N_star_for_kination(n_sol, C_eff, dNeff_max, use_cH, include_end_factor)
    res["N_star_max"] = float(n_sol)
    return res

ceilings = {}
for label, dNeff in [("Planck18_0.20", 0.20), ("BBN_CMB_0.17", 0.17)]:
    c_dict = {}
    c_dict["baseline_cH1_4pi"] = solve_N_star_max(4.0 / math.pi, dNeff, use_cH=False, include_end_factor=False)
    c_dict["exact_cH_matchOnly_4pi"] = solve_N_star_max(4.0 / math.pi, dNeff, use_cH=True, include_end_factor=False)
    c_dict["exact_cH_both_4pi"] = solve_N_star_max(4.0 / math.pi, dNeff, use_cH=True, include_end_factor=True)
    for dN_tr in dN_tr_list:
        C_eff_val = transfer_tanh[str(dN_tr)][-1]["C_eff_coeff"]  # at x_asymp = 10.0
        c_dict[f"exact_cH_both_smooth_dN{dN_tr}"] = solve_N_star_max(C_eff_val, dNeff, use_cH=True, include_end_factor=True)
    ceilings[label] = c_dict

def instant_reh_residual(N_star):
    info = eval_starobinsky_at_Nstar(N_star)
    H_star_MP = math.sqrt(8.0 * math.pi ** 2 * info["eps_H_star"] * A_s_Planck)
    return N_0_base + 0.5 * math.log(H_star_MP) - 0.5 * math.log(info["c_H"]) - N_star

N_star_inst = brentq(instant_reh_residual, 50.0, 65.0, xtol=1e-10)
info_inst = eval_starobinsky_at_Nstar(N_star_inst)

n_s_PACTLB = 0.9743
sigma_PACTLB = 0.0034

runtime = time.time() - t0

results = {
    "meta": {
        "track": "W42-A4",
        "date": "2026-12-22",
        "runtime_sec": round(runtime, 3),
        "A_s_Planck": A_s_Planck,
        "k_pivot_Mpc_inv": k_pivot_Mpc,
        "g_star": g_star,
        "g_star_s0": g_star_s0,
        "N_0_base": N_0_base,
        "prefactor_Omega_GW_RD_h2": prefactor_Omega_GW_RD_h2,
    },
    "starobinsky_end": {
        "N_end_from_6.2": N_end,
        "phi_end_exact_MP": float(phi_end),
        "phi_end_check_from_6.8_MP": phi_end_chk,
        "phi_end_epsV1_SR_MP": phi_end_epsV1,
        "dphi_dN_end": float(dphi_end),
        "eps_H_end": float(eps_end),
        "V_end_norm": float(V_end),
        "H_end_norm": float(H_end_norm),
        "N_star_instant_reh": float(N_star_inst),
        "n_s_instant_reh": info_inst["n_s"],
        "r_instant_reh": info_inst["r"],
    },
    "starobinsky_table": bg_table,
    "sudden_limit_check_dN002": sudden_limit_check,
    "smooth_transfer_tanh_asymp": transfer_tanh,
    "powerlaw_vs_tanh_check_xr5_asymp": pl_check,
    "kination_ceilings": ceilings,
}

with open("w42_a4_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"=== W42-A4 (ASYMPTOTIC-MATCHED) COMPLETED in {runtime:.2f} s ===")
print("\n--- PART 2a: SUDDEN-LIMIT VALIDATION (dN_tr = 0.02 vs Bessel 4/pi = 1.273240) ---")
for row in sudden_limit_check:
    print(f"x={row['x_asymp']:4.1f}: R_num={row['R_num_dN002']:.6f}, R_sud={row['R_sudden_bessel']:.6f}, rel_diff={row['rel_diff']:+.3e}, C_eff={row['C_eff_dN002']:.6f}")

print("\n--- PART 2b: ASYMPTOTIC-MATCHED SMOOTH TRANSFER (tanh vs 4/pi = 1.273240) ---")
print(f"{'dN_tr':>6} {'C_eff(x=5)':>11} {'C_eff(x=10)':>12} {'ratio_4pi(10)':>14} {'pl C_eff(x=5)':>14} {'pl_ratio_4pi':>13}")
for dN_tr in dN_tr_list:
    r5 = [r for r in transfer_tanh[str(dN_tr)] if r["x_asymp"] == 5.0][0]
    r10 = [r for r in transfer_tanh[str(dN_tr)] if r["x_asymp"] == 10.0][0]
    pl = pl_check[str(dN_tr)]
    print(f"{dN_tr:6.2f} {r5['C_eff_coeff']:11.6f} {r10['C_eff_coeff']:12.6f} {r10['ratio_to_4_over_pi']:14.6f} {pl['C_eff_powerlaw']:14.6f} {pl['ratio_pl_to_4pi']:13.6f}")

print("\n--- PART 2c: NEAR-HORIZON SPECTRUM C_num / C_sudden (tanh, dN_tr=1.0) ---")
for r in transfer_tanh["1.0"]:
    print(f"x={r['x_asymp']:4.1f} (f/f_reh={r['f_over_freh']:4.1f}): R_num={r['R_num']:.5f}, R_sud={r['R_sudden']:.5f}, num/sud={r['C_num_over_sudden']:.5f}, C_eff={r['C_eff_coeff']:.5f}")

print("\n--- PART 3: FINAL EXACT STAROBINSKY KINATION CEILINGS (ASYMPTOTIC-MATCHED) ---")
for label, cdict in ceilings.items():
    print(f"\n[{label}]")
    print(f"{'Model':<32} {'N_*^max':>8} {'n_s^max':>9} {'r^max':>9} {'c_H':>8} {'N_kin':>7} {'T_reh(GeV)':>11} {'z_PACTLB':>9}")
    for name, res in cdict.items():
        z = (res["n_s"] - n_s_PACTLB) / sigma_PACTLB
        print(f"{name:<32} {res['N_star_max']:8.4f} {res['n_s']:9.6f} {res['r']:9.6f} {res['c_H']:8.5f} {res['N_kin']:7.3f} {res['T_reh_GeV']:11.3e} {z:+9.2f}")
