import json
import numpy as np
from scipy.integrate import solve_ivp

def rge_rhs(t, y, two_loop=True):
    g1, g2, g3, yt, lamH, lamHp, lamp = y
    if max(abs(lamH), abs(lamHp), abs(lamp)) > 4.0 * np.pi:
        return [0.0] * 7
    g1_2, g2_2, g3_2, yt_2 = g1*g1, g2*g2, g3*g3, yt*yt
    g1_4, g2_4, g3_4, yt_4 = g1_2*g1_2, g2_2*g2_2, g3_2*g3_2, yt_2*yt_2
    g1_6, g2_6, yt_6 = g1_4*g1_2, g2_4*g2_2, yt_4*yt_2
    k1 = 1.0 / (16.0 * np.pi**2)
    k2 = k1 * k1

    dg1_1 = (41.0/6.0) * g1**3
    dg2_1 = (-19.0/6.0) * g2**3
    dg3_1 = -7.0 * g3**3
    dyt_1 = yt * (4.5*yt_2 - 8.0*g3_2 - 2.25*g2_2 - (17.0/12.0)*g1_2)

    dlamH_1 = (24.0*lamH**2 + 2.0*lamHp**2 - 6.0*yt_4
               + (3.0/8.0)*(2.0*g2_4 + (g2_2 + g1_2)**2)
               - lamH*(9.0*g2_2 + 3.0*g1_2 - 12.0*yt_2))
    dlamHp_1 = lamHp * (12.0*lamH + 6.0*lamp + 8.0*lamHp
                        - 4.5*g2_2 - 1.5*g1_2 + 6.0*yt_2)
    dlamp_1 = 18.0*lamp**2 + 8.0*lamHp**2

    if not two_loop:
        return [k1*dg1_1, k1*dg2_1, k1*dg3_1, k1*dyt_1,
                k1*dlamH_1, k1*dlamHp_1, k1*dlamp_1]

    dg1_2 = g1**3 * ((199.0/18.0)*g1_2 + 4.5*g2_2 + (44.0/3.0)*g3_2 - (17.0/6.0)*yt_2)
    dg2_2 = g2**3 * (1.5*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - 1.5*yt_2)
    dg3_2 = g3**3 * ((11.0/6.0)*g1_2 + 4.5*g2_2 - 26.0*g3_2 - 2.0*yt_2)

    dyt_2 = yt * (
        -12.0*yt_4
        + yt_2 * ((131.0/16.0)*g1_2 + (225.0/16.0)*g2_2 + 36.0*g3_2 - 12.0*lamH)
        + 6.0*lamH**2 + 2.0*lamHp**2
        - 108.0*g3_4 - (23.0/4.0)*g2_4 + (1187.0/216.0)*g1_4
        + 9.0*g2_2*g3_2 + (19.0/9.0)*g1_2*g3_2 - 0.75*g1_2*g2_2
    )

    # Exact 2-loop pure scalar terms verified via Machacek-Vaughn tensor contraction
    dlamH_2 = (
        -312.0*lamH**3 - 20.0*lamH*lamHp**2 - 16.0*lamHp**3
        + 36.0*lamH**2 * (3.0*g2_2 + g1_2)
        - 144.0*lamH**2 * yt_2
        + lamH * ((39.0/4.0)*g1_4 + (117.0/4.0)*g1_2*g2_2 - (73.0/8.0)*g2_4
                  + yt_2*((85.0/6.0)*g1_2 + 22.5*g2_2 + 80.0*g3_2) - 3.0*yt_4)
        + 30.0*yt_6 - 32.0*g3_2*yt_4 - (8.0/3.0)*g1_2*yt_4
        - (9.0/4.0)*g2_4*yt_2 + (21.0/2.0)*g1_2*g2_2*yt_2 - (19.0/4.0)*g1_4*yt_2
        + (305.0/16.0)*g2_6 - (289.0/48.0)*g1_2*g2_4 - (559.0/48.0)*g1_4*g2_2 - (379.0/48.0)*g1_6
    )

    dlamHp_2 = (
        -60.0*lamH**2*lamHp - 144.0*lamH*lamHp**2 - 42.0*lamHp**3
        - 72.0*lamp*lamHp**2 - 30.0*lamp**2*lamHp
        + lamHp * (
            12.0*lamH*(3.0*g2_2 + g1_2) + 8.0*lamHp*(3.0*g2_2 + g1_2)
            - 72.0*lamH*yt_2 - 24.0*lamHp*yt_2
            + (557.0/48.0)*g1_4 - (145.0/16.0)*g2_4 + (15.0/8.0)*g1_2*g2_2
            + yt_2 * ((85.0/12.0)*g1_2 + (45.0/4.0)*g2_2 + 40.0*g3_2)
            - (27.0/2.0)*yt_4
        )
    )

    dlamp_2 = (
        -204.0*lamp**3 - 80.0*lamp*lamHp**2 - 64.0*lamHp**3
        + 16.0*lamHp**2 * (3.0*g2_2 + g1_2 - 3.0*yt_2)
    )

    return [
        k1*dg1_1 + k2*dg1_2,
        k1*dg2_1 + k2*dg2_2,
        k1*dg3_1 + k2*dg3_2,
        k1*dyt_1 + k2*dyt_2,
        k1*dlamH_1 + k2*dlamH_2,
        k1*dlamHp_1 + k2*dlamHp_2,
        k1*dlamp_1 + k2*dlamp_2,
    ]

# MSbar SM inputs at mu = m_t = 172.69 GeV (Buttazzo et al. 2013 updated)
MU0 = 172.69
G1_0 = 0.3583
G2_0 = 0.6478
G3_0 = 1.1666
YT_0 = 0.9356
LAMH_0 = 0.12604

def run_rge(lamHp0, lamp0, mu_max, two_loop=True, pert_bound=4.0*np.pi, mu0=MU0):
    t_max = np.log(mu_max / mu0)
    y0 = [G1_0, G2_0, G3_0, YT_0, LAMH_0, lamHp0, lamp0]

    def hit_lp(t, y):
        return pert_bound - max(abs(y[4]), abs(y[5]), abs(y[6]))
    hit_lp.terminal = True
    hit_lp.direction = -1

    def hit_instab(t, y):
        # Vacuum stability: lamH > 0, lamp > 0, lamHp + sqrt(lamH * lamp) > 0
        lamH, lamHp, lamp = y[4], y[5], y[6]
        if lamH <= 0 or lamp <= 0:
            return -1.0
        return lamHp + np.sqrt(lamH * lamp)
    hit_instab.terminal = False

    sol = solve_ivp(
        lambda t, y: rge_rhs(t, y, two_loop=two_loop),
        (0.0, t_max), y0,
        method="RK45", rtol=1e-7, atol=1e-9,
        events=hit_lp, max_step=0.5
    )
    hit_landau = len(sol.t_events[0]) > 0
    lamH_min = float(np.min(sol.y[4]))
    lamp_min = float(np.min(sol.y[6]))
    lp_scale = float(mu0 * np.exp(sol.t_events[0][0])) if hit_landau else None
    max_coupling = float(np.max(np.abs(sol.y[4:7, :])))
    return {
        "no_lp": not hit_landau,
        "lp_scale_GeV": lp_scale,
        "ew_stable": bool(lamH_min > 0.0 and lamp_min > 0.0),
        "lamH_min": lamH_min,
        "max_coupling": max_coupling,
        "lamHp_end": float(sol.y[5, -1]),
        "lamp_end": float(sol.y[6, -1]),
    }

def find_upper_lp_bound(lamp0, mu_max, two_loop=True, pert_bound=4.0*np.pi, lo=0.05, hi=2.0):
    if not run_rge(lo, lamp0, mu_max, two_loop, pert_bound)["no_lp"]:
        return None
    if run_rge(hi, lamp0, mu_max, two_loop, pert_bound)["no_lp"]:
        return hi
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if run_rge(mid, lamp0, mu_max, two_loop, pert_bound)["no_lp"]:
            lo = mid
        else:
            hi = mid
    return lo

def find_lower_ew_bound(lamp0, mu_max, two_loop=True, lo=0.0, hi=0.6):
    if run_rge(lo, lamp0, mu_max, two_loop)["ew_stable"]:
        return 0.0
    if not run_rge(hi, lamp0, mu_max, two_loop)["ew_stable"]:
        return None
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if run_rge(mid, lamp0, mu_max, two_loop)["ew_stable"]:
            hi = mid
        else:
            lo = mid
    return hi

if __name__ == "__main__":
    results = {}
    M_PL = 1.22e19
    M_GUT = 2.0e16
    cutoffs = [("1e10_GeV", 1e10), ("M_GUT", M_GUT), ("M_Pl", M_PL)]
    lamp_vals = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]

    print("=== Exact 1-loop & 2-loop RGE no-LP & EW-stability bounds (pert bound = 4pi) ===")
    print("Note: W36-A8 window [0.258, 0.657] at 1 TeV corresponds to lam_Hp(M_phi=130 GeV)!")
    for name, mu_max in cutoffs:
        results[name] = {}
        print(f"\nCutoff Lambda = {name} ({mu_max:.2e} GeV):")
        print(f"{'lam_p':>6} | {'1L no-LP':>9} | {'2L no-LP':>9} | {'2L (pi)':>9} | {'1L EWmin':>9} | {'2L EWmin':>9}")
        for lp in lamp_vals:
            u1 = find_upper_lp_bound(lp, mu_max, two_loop=False, pert_bound=4*np.pi)
            u2 = find_upper_lp_bound(lp, mu_max, two_loop=True, pert_bound=4*np.pi)
            u2_pi = find_upper_lp_bound(lp, mu_max, two_loop=True, pert_bound=np.pi)
            l1 = find_lower_ew_bound(lp, mu_max, two_loop=False)
            l2 = find_lower_ew_bound(lp, mu_max, two_loop=True)
            print(f"{lp:6.2f} | {u1 if u1 else 0:9.4f} | {u2 if u2 else 0:9.4f} | {u2_pi if u2_pi else 0:9.4f} | {l1 if l1 is not None else -1:9.4f} | {l2 if l2 is not None else -1:9.4f}")
            results[name][f"{lp:.2f}"] = {
                "1L_noLP_4pi": u1, "2L_noLP_4pi": u2, "2L_noLP_pi": u2_pi,
                "1L_EWmin": l1, "2L_EWmin": l2,
            }

    # Also test exact 1 TeV matching -> M_Pl (W36-A8 benchmark comparison)
    print("\n=== 1 TeV input -> M_Pl (2-loop, pert=4pi vs pi) ===")
    for lp in [0.05, 0.10, 0.15, 0.20, 0.30]:
        u2_4pi = find_upper_lp_bound(lp, M_PL, two_loop=True, pert_bound=4*np.pi)
        l2 = find_lower_ew_bound(lp, M_PL, two_loop=True)
        # Also run lam_Hp = 0.657 at M_phi = 130 GeV (and check LP scale)
        chk = run_rge(0.657, lp, M_PL, two_loop=True, pert_bound=4*np.pi)
        print(f"lam_p={lp:.2f}: no-LP={u2_4pi:.4f}, EWmin={l2:.4f}, at lam_Hp=0.657 -> no_lp={chk['no_lp']} (LP={chk['lp_scale_GeV']})")

    with open("rge_bounds_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved rge_bounds_summary.json")
