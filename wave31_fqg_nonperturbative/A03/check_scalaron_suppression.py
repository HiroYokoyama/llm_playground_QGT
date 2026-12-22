import numpy as np
import json
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from ks_eom_generated import rhs_4th_order, eval_E0_constraint, eval_invariants

def schwarzschild_state(r_val, M):
    r_s = 2.0 * M
    a = np.sqrt(r_s / r_val - 1.0)
    r1 = -a
    r2 = -r_s / (2.0 * r_val**2)
    r3 = (r_s / r_val**3) * r1
    a1 = -r2
    a2 = -r3
    r4 = (r_s / r_val**3) * r2 - 3.0 * (r_s / r_val**4) * r1**2
    a3 = -r4
    return np.array([a, a1, a2, a3, r_val, r1, r2, r3])

def shoot_from_horizon(M, m_chi, delta_r2_rel=0.0, delta_a2_rel=0.0, r_min_stop=0.05):
    r_s = 2.0 * M
    r0 = 0.95 * r_s
    alpha = 1.0 / (6.0 * m_chi**2)
    beta = 2.0 / (m_chi**2)
    y0 = schwarzschild_state(r0, M)
    y0[6] *= (1.0 + delta_r2_rel)
    y0[2] *= (1.0 + delta_a2_rel)

    # Enforce exact Hamiltonian constraint E^0_0 = 0 by solving for a3 (y0[3])
    if delta_r2_rel != 0.0 or delta_a2_rel != 0.0:
        f = lambda x: eval_E0_constraint([y0[0], y0[1], y0[2], x, y0[4], y0[5], y0[6], y0[7]], alpha, beta)
        try:
            y0[3] = brentq(f, y0[3] - 1.0, y0[3] + 1.0)
        except Exception:
            y0[3] = brentq(f, y0[3] - 10.0, y0[3] + 10.0)

    R0, K0, _ = eval_invariants(y0)
    eta0 = np.arccos(2.0 * r0 / r_s - 1.0)
    tau_sing = 0.5 * r_s * (np.pi - (eta0 + np.sin(eta0)))

    def ev_bounce(t, y):
        return y[5]  # r1 = 0
    ev_bounce.terminal = True
    ev_bounce.direction = 1  # from negative to positive (minimum!)

    def ev_sing(t, y):
        return y[4] - r_min_stop
    ev_sing.terminal = True
    ev_sing.direction = -1

    def ev_a0(t, y):
        return y[0] - 1e-4
    ev_a0.terminal = True
    ev_a0.direction = -1

    def odefun(t, y):
        if y[0] <= 1e-6 or y[4] <= 1e-6 or not np.all(np.isfinite(y)):
            return np.zeros(8)
        return rhs_4th_order(y, alpha, beta)[0]

    sol = solve_ivp(odefun, [0.0, 1.5 * tau_sing], y0, method='Radau',
                    events=[ev_bounce, ev_sing, ev_a0], rtol=1e-9, atol=1e-11)
    K_vals = [eval_invariants(sol.y[:, k])[1] for k in range(sol.y.shape[1]) if sol.y[0, k] > 1e-5 and sol.y[4, k] > 1e-5]
    R_vals = [eval_invariants(sol.y[:, k])[0] for k in range(sol.y.shape[1]) if sol.y[0, k] > 1e-5 and sol.y[4, k] > 1e-5]
    bounced = len(sol.t_events[0]) > 0
    outcome = "BOUNCE" if bounced else ("SING_r->0" if len(sol.t_events[1]) > 0 else ("PINCH_a->0" if len(sol.t_events[2]) > 0 else "OTHER"))
    return {
        "M": M, "m_chi": m_chi, "dr2_rel": delta_r2_rel, "da2_rel": delta_a2_rel,
        "R0": float(R0), "K0_ratio": float(K0 / (48 * M**2 / r0**6)),
        "outcome": outcome, "t_end": float(sol.t[-1]), "tau_ratio": float(sol.t[-1] / tau_sing),
        "r_end": float(sol.y[4, -1]), "a_end": float(sol.y[0, -1]),
        "K_max": float(max(abs(x) for x in K_vals)) if K_vals else None,
        "R_max": float(max(abs(x) for x in R_vals)) if R_vals else None,
    }

print("=== Near-Schwarzschild Forward IVP Shooting Scan (M=10) ===")
scan = []
for m_chi in [0.2, 0.5, 1.0]:
    for dr2 in [-0.01, -1e-3, 1e-3, 0.01, -0.1, 0.1, -1.0]:
        r = shoot_from_horizon(10.0, m_chi, delta_r2_rel=dr2)
        scan.append(r)
        print(f"  m_chi={m_chi:.1f}, dr2={dr2:+.3f}, R0={r['R0']:+.2e}, K0/Ksch={r['K0_ratio']:6.3f} "
              f"=> {r['outcome']:10s} at tau={r['t_end']:5.2f} ({r['tau_ratio']:.2f} t_sing), "
              f"r_end={r['r_end']:.3f}, a_end={r['a_end']:.3f}, K_max={r['K_max']:.2e}")

with open("near_sch_shooting_scan.json", "w") as f:
    json.dump(scan, f, indent=2)
print("\nSaved near_sch_shooting_scan.json.")
