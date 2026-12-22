"""
Deep diagnostics for Wave 29 Track A8:
  1. Full post-bounce time-series tracking of Model B (does the bounce stay regular or blow up?)
  2. Clean isolation: BD4 complex pole (m_I = 0.37560) vs real-mass negative-residue ghost (m_I = 0)
  3. Exact tolerance / convergence check on Model B
  4. Verify Model A M=100 behavior (why K_end was huge: check initial rho0 / V0 vs M)
"""

import json
import math
import numpy as np
from scipy.integrate import solve_ivp

M_LW_RE = 5.05224
M_LW_IM = 0.37560
R4_RE = -0.89536
R4_IM = 3.28052
R4_PLUS = complex(R4_RE, R4_IM)


def schwarzschild_ic(M, delta=1e-2):
    rs = 2.0 * M
    r0 = rs * (1.0 - delta)
    dr0 = -math.sqrt(rs / r0 - 1.0)
    Hr0 = dr0 / r0
    a0 = -dr0
    Ha0 = -M / (r0 * r0 * dr0)
    return r0, Hr0, a0, Ha0, rs


def solve_ks_eom_from_T(r, Hr, Ha, rho, pz, ptheta):
    k = 8.0 * math.pi
    C = Ha * Hr
    D = Hr * Hr + 1.0 / (r * r)
    B = -0.5 * (k * pz + D)
    A = -k * ptheta - B - C
    dHr = B - Hr * Hr
    dHa = A - Ha * Ha
    res = (2.0 * C + D) - k * rho
    denom = max(abs(2.0 * C + D), abs(k * rho), 1e-30)
    return dHr, dHa, abs(res) / denom


def ks_invariants(r, Hr, Ha, dHr, dHa):
    A = dHa + Ha * Ha
    B = dHr + Hr * Hr
    C = Ha * Hr
    D = Hr * Hr + 1.0 / (r * r)
    R = 2.0 * A + 4.0 * B + 4.0 * C + 2.0 * D
    K = 4.0 * (A * A + 2.0 * B * B + 2.0 * C * C + D * D)
    return R, K


def run_lw_trace(M, eps=1e-4, phase=0.0, ell_s=1.0, m_im=M_LW_IM, rtol=1e-9, atol=1e-11, tau_max=60.0):
    k = 8.0 * math.pi
    M_lw = complex(M_LW_RE, -m_im)
    M_lw2 = (M_lw ** 2) / (ell_s * ell_s)
    r0, Hr0, a0, Ha0, rs = schwarzschild_ic(M, delta=1e-2)

    psi0 = eps * complex(math.cos(phase), math.sin(phase))
    dpsi0 = 0.0j

    def lw_T(psi, dpsi):
        kin = 0.5 * dpsi * dpsi
        pot = 0.5 * M_lw2 * psi * psi
        rho = 2.0 * (R4_PLUS * (kin + pot)).real
        p = 2.0 * (R4_PLUS * (kin - pot)).real
        return rho, p

    rho0, _ = lw_T(psi0, dpsi0)
    D0 = Hr0 * Hr0 + 1.0 / (r0 * r0)
    Ha0 = (k * rho0 - D0) / (2.0 * Hr0)

    def rhs(tau, y):
        r, Hr, lna, Ha, u, v, du, dv = y
        if r <= 1e-12 * rs or not np.isfinite(r):
            return [0.0] * 8
        psi, dpsi = complex(u, v), complex(du, dv)
        rho, p = lw_T(psi, dpsi)
        dHr, dHa, _ = solve_ks_eom_from_T(r, Hr, Ha, rho, p, p)
        ddpsi = -(Ha + 2.0 * Hr) * dpsi - M_lw2 * psi
        return [r * Hr, dHr, Ha, dHa, du, dv, ddpsi.real, ddpsi.imag]

    def stop_sing(tau, y):
        return y[0] - 1e-5 * rs
    stop_sing.terminal = True
    stop_sing.direction = -1

    def stop_blowup(tau, y):
        return 1e8 - max(abs(y[1]), abs(y[3]), abs(y[4]), abs(y[5]), abs(y[6]), abs(y[7]))
    stop_blowup.terminal = True

    def stop_esc(tau, y):
        return 1e6 * rs - y[0]
    stop_esc.terminal = True

    def ev_bounce(tau, y):
        return y[1]
    ev_bounce.terminal = False
    ev_bounce.direction = 1

    y0 = [r0, Hr0, math.log(a0), Ha0, psi0.real, psi0.imag, dpsi0.real, dpsi0.imag]
    sol = solve_ivp(
        rhs, [0.0, tau_max], y0,
        method="DOP853", rtol=rtol, atol=atol,
        events=[stop_sing, stop_blowup, stop_esc, ev_bounce],
        max_step=min(0.05 * ell_s, 0.05 * M),
    )

    # Compute summary diagnostics
    bounces = []
    for tb, yb in zip(sol.t_events[3], sol.y_events[3]):
        rb, Hrb, _, Hab, ub, vb, dub, dvb = yb
        rhob, pb = lw_T(complex(ub, vb), complex(dub, dvb))
        dHrb, _, _ = solve_ks_eom_from_T(rb, Hrb, Hab, rhob, pb, pb)
        bounces.append({"tau": float(tb), "r": float(rb), "ddr_over_r": float(dHrb)})

    # Sample trajectory statistics
    Ks, Rs, necs, psis, errs = [], [], [], [], []
    for j in range(sol.y.shape[1]):
        rj, Hrj, _, Haj, uj, vj, duj, dvj = sol.y[:, j]
        psij, dpsij = complex(uj, vj), complex(duj, dvj)
        rhoj, pj = lw_T(psij, dpsij)
        dHrj, dHaj, rr = solve_ks_eom_from_T(rj, Hrj, Haj, rhoj, pj, pj)
        Rj, Kj = ks_invariants(rj, Hrj, Haj, dHrj, dHaj)
        Ks.append(Kj)
        Rs.append(Rj)
        necs.append(rhoj + pj)
        psis.append(abs(psij))
        errs.append(rr)

    if len(sol.t_events[1]) > 0:
        outcome = "RUNAWAY_BLOWUP"
    elif len(sol.t_events[0]) > 0:
        outcome = "SINGULARITY_r_to_0"
    elif len(sol.t_events[2]) > 0:
        outcome = "UNBOUND_EXPANSION_r_gt_1e6rs"
    else:
        outcome = "BOUNDED_TO_TAU_MAX"

    # Measure late-time growth rate of |psi| if >= 20 points
    growth_rate = None
    if len(sol.t) >= 20 and psis[0] > 0 and psis[-1] > 0:
        t_start = sol.t[len(sol.t) // 4]
        t_end = sol.t[-1]
        if t_end > t_start:
            # slope of ln|psi|
            mask = (sol.t >= t_start) & (np.array(psis) > 1e-30)
            if np.sum(mask) > 5:
                slope = np.polyfit(sol.t[mask], np.log(np.array(psis)[mask]), 1)[0]
                growth_rate = float(slope)

    return {
        "M_MP": M, "ell_s": ell_s, "eps": eps, "phase_deg": math.degrees(phase),
        "m_im": m_im, "rtol": rtol,
        "tau_end": float(sol.t[-1]),
        "r_min": float(np.min(sol.y[0, :])),
        "r_end": float(sol.y[0, -1]),
        "max_K": float(np.max(Ks)),
        "K_end": float(Ks[-1]),
        "max_abs_R": float(np.max(np.abs(Rs))),
        "min_nec": float(np.min(necs)),
        "max_nec": float(np.max(necs)),
        "max_abs_psi": float(np.max(psis)),
        "psi_end": float(psis[-1]),
        "ln_psi_growth_rate": growth_rate,
        "num_bounces": len(bounces),
        "first_bounce": bounces[0] if bounces else None,
        "last_bounce": bounces[-1] if bounces else None,
        "max_constraint_err": float(np.max(errs)),
        "outcome": outcome,
    }, sol.t, sol.y[0, :], np.array(Ks), np.array(necs), np.array(psis)


def main():
    print("=" * 72)
    print("DEEP DIAGNOSTICS: POST-BOUNCE FATE & COMPLEX-POLE ISOLATION")
    print("=" * 72)

    diag = {}

    # 1. Full post-bounce fate of the "BOUNCE_THEN_CONTINUE" case (tau_max = 120)
    print("\n--- 1. Post-Bounce Fate (tau_max = 120 M_P^-1) ---")
    r1, t, r_arr, K_arr, nec_arr, psi_arr = run_lw_trace(M=10.0, eps=1e-4, ell_s=1.0, m_im=M_LW_IM, tau_max=120.0)
    diag["post_bounce_10MP_eps1e-4"] = r1
    print(f"  outcome={r1['outcome']} | tau_end={r1['tau_end']:.2f} | r_min={r1['r_min']:.3f} | r_end={r1['r_end']:.3e}")
    print(f"  num_bounces={r1['num_bounces']} | K_max={r1['max_K']:.3e} | K_end={r1['K_end']:.3e}")
    print(f"  min_NEC={r1['min_nec']:+.3e} | max_NEC={r1['max_nec']:+.3e} | psi_end={r1['psi_end']:.3e}")
    print(f"  fitted d(ln|psi|)/dtau = {r1['ln_psi_growth_rate']} (theory m_I/ell_s = {M_LW_IM:.5f})")

    # Print sparse time checkpoints
    print("  Checkpoints (tau, r, K, NEC, |psi|):")
    idxs = np.linspace(0, len(t) - 1, 10, dtype=int)
    for idx in idxs:
        print(f"    tau={t[idx]:6.2f} | r={r_arr[idx]:10.3e} | K={K_arr[idx]:10.3e} | NEC={nec_arr[idx]:+10.3e} | |psi|={psi_arr[idx]:10.3e}")

    # 2. Isolation test: BD4 complex pole (m_im = 0.37560) vs Real-mass ghost control (m_im = 0.0)
    print("\n--- 2. Complex Pole vs Real-Mass Ghost Control (M=10 M_P, eps=1e-2, ell_s=1.0) ---")
    for m_im, label in [(M_LW_IM, "BD4_complex_pole"), (0.0, "Real_mass_ghost_mI=0")]:
        res, *_ = run_lw_trace(M=10.0, eps=1e-2, ell_s=1.0, m_im=m_im, tau_max=60.0)
        diag[label] = res
        print(f"  {label:22s} | outcome={res['outcome']:26s} | tau_end={res['tau_end']:6.2f} "
              f"| r_min={res['r_min']:8.3f} | r_end={res['r_end']:10.3e} | K_max={res['max_K']:10.3e} "
              f"| min_NEC={res['min_nec']:+10.3e} | bounces={res['num_bounces']} | err={res['max_constraint_err']:.2e}")

    # 3. Real-mass ghost with smaller amplitude (eps=1e-3, 1e-4)
    print("\n--- 3. Real-Mass Ghost Amplitude Sweep (M=10 M_P, m_im=0) ---")
    diag["real_mass_sweep"] = []
    for eps in [1e-4, 1e-3, 1e-2, 5e-2]:
        res, *_ = run_lw_trace(M=10.0, eps=eps, ell_s=1.0, m_im=0.0, tau_max=60.0)
        diag["real_mass_sweep"].append(res)
        print(f"  eps={eps:.0e} | outcome={res['outcome']:26s} | r_min={res['r_min']:.3e} "
              f"| K_max={res['max_K']:.3e} | min_NEC={res['min_nec']:+.3e} | bounces={res['num_bounces']}")

    # 4. Tolerance convergence check on BD4 complex pole (M=10, eps=1e-4)
    print("\n--- 4. Numerical Convergence Check (DOP853, M=10 M_P, eps=1e-4) ---")
    diag["convergence_check"] = []
    for rtol, atol in [(1e-7, 1e-9), (1e-9, 1e-11), (1e-11, 1e-13)]:
        res, *_ = run_lw_trace(M=10.0, eps=1e-4, ell_s=1.0, m_im=M_LW_IM, rtol=rtol, atol=atol, tau_max=60.0)
        diag["convergence_check"].append(res)
        fb = res["first_bounce"]
        print(f"  rtol={rtol:.0e} | r_bounce={fb['r']:.8f} | tau_bounce={fb['tau']:.8f} "
              f"| ddr/r={fb['ddr_over_r']:.8f} | max_err={res['max_constraint_err']:.2e}")

    out_path = "/working_dir/c_b0608ae008cedd94/bd4_deep_diagnostics.json"
    with open(out_path, "w") as f:
        json.dump(diag, f, indent=2)
    print(f"\nSaved diagnostics to {out_path}")


if __name__ == "__main__":
    main()
