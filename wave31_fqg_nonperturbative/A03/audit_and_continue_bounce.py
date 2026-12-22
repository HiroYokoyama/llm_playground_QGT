import numpy as np
import json
import csv
import time
from scipy.integrate import solve_bvp, solve_ivp
from ks_eom_generated import rhs_4th_order, eval_E0_constraint, eval_invariants, eval_tensors

t0 = time.time()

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

def make_bounce_guess(s_mesh, M, r0, r_b, T_guess):
    r_s = 2.0 * M
    y0 = schwarzschild_state(r0, M)
    a0, a1_0, _, _, r_0, r1_0, _, _ = y0
    A_r = np.array([
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [1, 1, 1, 1, 1],
        [0, 1, 2, 3, 4],
        [0, 0, 0, 6, 24],
    ], dtype=float)
    cr = np.linalg.solve(A_r, np.array([r_0, T_guess * r1_0, r_b, 0.0, 0.0]))
    r_arr = np.maximum(np.polyval(cr[::-1], s_mesh), 0.5 * r_b)
    r1_arr = np.polyval(np.polyder(cr[::-1], 1), s_mesh) / T_guess
    r2_arr = np.polyval(np.polyder(cr[::-1], 2), s_mesh) / T_guess**2
    r3_arr = np.polyval(np.polyder(cr[::-1], 3), s_mesh) / T_guess**3
    a_max = max(2.0 * a0, np.sqrt(r_s / max(r_b, 0.1) - 1.0))
    ca = np.linalg.solve(A_r, np.array([a0, T_guess * a1_0, a_max, 0.0, 0.0]))
    a_arr = np.maximum(np.polyval(ca[::-1], s_mesh), 0.5 * a0)
    a1_arr = np.polyval(np.polyder(ca[::-1], 1), s_mesh) / T_guess
    a2_arr = np.polyval(np.polyder(ca[::-1], 2), s_mesh) / T_guess**2
    a3_arr = np.polyval(np.polyder(ca[::-1], 3), s_mesh) / T_guess**3
    return np.vstack([a_arr, a1_arr, a2_arr, a3_arr, r_arr, r1_arr, r2_arr, r3_arr])

def bvp_ode(s, y, p, alpha, beta):
    T = p[0]
    m = y.shape[1]
    out = np.empty_like(y)
    for k in range(m):
        yk = y[:, k]
        if yk[0] <= 1e-8 or yk[4] <= 1e-8 or not np.all(np.isfinite(yk)):
            return np.full_like(y, 1e12)
        dy, _, _ = rhs_4th_order(yk, alpha, beta)
        out[:, k] = T * dy
    return out

def solve_symmetric(M, m_chi, s_mesh, y_guess, p_guess, tol=1e-9, max_nodes=3000):
    r_s = 2.0 * M
    r0 = 0.95 * r_s
    y0_sch = schwarzschild_state(r0, M)
    alpha = 1.0 / (6.0 * m_chi**2)
    beta = 2.0 / (m_chi**2)

    def bc_fn(ya, yb, p):
        E0_a = eval_E0_constraint(ya, alpha, beta)
        return np.array([
            ya[4] - r0,
            ya[0] - y0_sch[0],
            ya[5] - y0_sch[5],
            ya[1] - y0_sch[1],
            E0_a,
            yb[5], yb[7], yb[1], yb[3],
        ])

    sol = solve_bvp(
        lambda s, y, p: bvp_ode(s, y, p, alpha, beta),
        bc_fn, s_mesh, y_guess, p=p_guess,
        tol=tol, max_nodes=max_nodes, verbose=0
    )
    return sol, alpha, beta, y0_sch

# === STEP 1: Ultra-tight Audit of M=10, m_chi=0.2 Symmetric Bounce ===
print("=== STEP 1: High-Precision Audit of M=10, m_chi=0.2 Symmetric Bounce ===")
M0, m_chi0 = 10.0, 0.2
r_s0 = 2.0 * M0
r0 = 0.95 * r_s0
r_crit0 = (r_s0 / m_chi0**2)**(1.0 / 3.0)
r_b_guess = 0.5 * r_crit0
eta0 = np.arccos(2.0 * r0 / r_s0 - 1.0)
eta_b = np.arccos(2.0 * r_b_guess / r_s0 - 1.0)
T_guess = 0.5 * r_s0 * (eta_b + np.sin(eta_b) - (eta0 + np.sin(eta0)))

s_init = np.linspace(0.0, 1.0, 61)
y_init = make_bounce_guess(s_init, M0, r0, r_b_guess, T_guess)
sol_0, alpha0, beta0, y0_sch = solve_symmetric(M0, m_chi0, s_init, y_init, np.array([T_guess]), tol=1e-9, max_nodes=4000)

print(f"solve_bvp(tol=1e-9): success={sol_0.success}, status={sol_0.status}, n_nodes={sol_0.x.size}, "
      f"max_rms={np.max(sol_0.rms_residuals):.3e}, T={sol_0.p[0]:.10f}")
assert sol_0.success, f"Failed: {sol_0.message}"

ya = sol_0.y[:, 0]
yb = sol_0.y[:, -1]
R_a, K_a, C2_a = eval_invariants(ya)
R_b, K_b, C2_b = eval_invariants(yb)
K_sch_a = 48.0 * M0**2 / r0**6
print(f"\nOuter boundary (s=0, r0={r0:.2f} = 0.95 r_s):")
print(f"  a(0)   = {ya[0]:.8f} (Sch={y0_sch[0]:.8f}, diff={ya[0]-y0_sch[0]:.2e})")
print(f"  a1(0)  = {ya[1]:.8f} (Sch={y0_sch[1]:.8f}, diff={ya[1]-y0_sch[1]:.2e})")
print(f"  a2(0)  = {ya[2]:.8f} (Sch={y0_sch[2]:.8f}, rel={(ya[2]-y0_sch[2])/abs(y0_sch[2]):+.4f})")
print(f"  a3(0)  = {ya[3]:.8f} (Sch={y0_sch[3]:.8f}, rel={(ya[3]-y0_sch[3])/abs(y0_sch[3]):+.4f})")
print(f"  r(0)   = {ya[4]:.8f} (Sch={y0_sch[4]:.8f}, diff={ya[4]-y0_sch[4]:.2e})")
print(f"  r1(0)  = {ya[5]:.8f} (Sch={y0_sch[5]:.8f}, diff={ya[5]-y0_sch[5]:.2e})")
print(f"  r2(0)  = {ya[6]:.8f} (Sch={y0_sch[6]:.8f}, rel={(ya[6]-y0_sch[6])/abs(y0_sch[6]):+.4f})")
print(f"  r3(0)  = {ya[7]:.8f} (Sch={y0_sch[7]:.8f}, rel={(ya[7]-y0_sch[7])/abs(y0_sch[7]):+.4f})")
print(f"  R(0)   = {R_a:+.6e} (Sch=0), K(0) = {K_a:.6e} (Sch={K_sch_a:.6e}, ratio={K_a/K_sch_a:.4f})")
print(f"  E0(0)  = {eval_E0_constraint(ya, alpha0, beta0):.3e}")

print(f"\nInner bounce (s=1, tau={sol_0.p[0]:.6f}):")
print(f"  r(T)   = {yb[4]:.8f} (r_crit={r_crit0:.4f}, r_b/r_crit={yb[4]/r_crit0:.4f})")
print(f"  r1(T)  = {yb[5]:+.3e}, r2(T) = {yb[6]:+.8f} (>0 bounce!), r3(T) = {yb[7]:+.3e}")
print(f"  a(T)   = {yb[0]:.8f}, a1(T) = {yb[1]:+.3e}, a2(T) = {yb[2]:+.8f}, a3(T) = {yb[3]:+.3e}")
print(f"  R(T)   = {R_b:+.6e}, K(T) = {K_b:.6e}, C2(T) = {C2_b:.6e}")
print(f"  E0(T)  = {eval_E0_constraint(yb, alpha0, beta0):.3e}")

# Independent DOP853 IVP verification from ya!
sol_ivp = solve_ivp(lambda t, y: rhs_4th_order(y, alpha0, beta0)[0],
                    [0.0, sol_0.p[0]], ya, method='DOP853', rtol=1e-12, atol=1e-14)
y_ivp_end = sol_ivp.y[:, -1]
print(f"\nIndependent DOP853 IVP Verification (status={sol_ivp.status}, t_end={sol_ivp.t[-1]:.6f}):")
print(f"  max|y_ivp(T) - y_bvp(T)| = {np.max(np.abs(y_ivp_end - yb)):.3e}")
print(f"  IVP bounce BCs at T: r1={y_ivp_end[5]:+.3e}, r3={y_ivp_end[7]:+.3e}, a1={y_ivp_end[1]:+.3e}, a3={y_ivp_end[3]:+.3e}")
E0_ivp = [eval_E0_constraint(sol_ivp.y[:, k], alpha0, beta0) for k in range(len(sol_ivp.t))]
print(f"  IVP max|E0(tau)| over [0, T] = {max(abs(x) for x in E0_ivp):.3e}")

# Verify full 4D tensor residuals E^0_0, E^1_1, E^2_2 on the IVP trajectory
max_E1, max_E2, max_K = 0.0, 0.0, 0.0
for k in range(len(sol_ivp.t)):
    yk = sol_ivp.y[:, k]
    dy, _, _ = rhs_4th_order(yk, alpha0, beta0)
    T_k = eval_tensors(yk[0], yk[1], yk[2], yk[3], dy[3], yk[4], yk[5], yk[6], yk[7], dy[7])
    E1_k = T_k["G1"] + alpha0 * T_k["H1"] - 4.0 * beta0 * T_k["B1"]
    E2_k = T_k["G2"] + alpha0 * T_k["H2"] - 4.0 * beta0 * T_k["B2"]
    max_E1 = max(max_E1, abs(E1_k))
    max_E2 = max(max_E2, abs(E2_k))
    max_K = max(max_K, abs(T_k["K_inv"]))
print(f"  Full 4D tensor residuals: max|E^1_1|={max_E1:.3e}, max|E^2_2|={max_E2:.3e}, max|K|={max_K:.6e}")

# Check time-symmetric continuation past T to 2*T (full bounce -> white hole!)
sol_full = solve_ivp(lambda t, y: rhs_4th_order(y, alpha0, beta0)[0],
                     [0.0, 2.0 * sol_0.p[0]], ya, method='DOP853', rtol=1e-12, atol=1e-14)
y_2T = sol_full.y[:, -1]
print(f"  Symmetric continuation to 2T={2*sol_0.p[0]:.4f}: "
      f"r(2T)={y_2T[4]:.6f} (vs r(0)={ya[4]:.6f}), "
      f"a(2T)={y_2T[0]:.6f} (vs a(0)={ya[0]:.6f}), "
      f"r1(2T)={y_2T[5]:+.6f} (vs -r1(0)={-ya[5]:+.6f})")

# === STEP 2: Continuation in m_chi (from 0.2 up to 1.0) at M=10 ===
print("\n=== STEP 2: Adaptive Homotopy Continuation in m_chi at M=10 ===")
cont_mchi = []
s_c, y_c, p_c = sol_0.x.copy(), sol_0.y.copy(), sol_0.p.copy()
m_curr = 0.2
step = 0.02
while m_curr <= 1.0001:
    m_try = round(min(m_curr, 1.0), 4)
    sol_t, a_t, b_t, ysch_t = solve_symmetric(10.0, m_try, s_c, y_c, p_c, tol=1e-6, max_nodes=3000)
    if sol_t.success and np.min(sol_t.y[4, :]) > 0.05 and np.min(sol_t.y[0, :]) > 1e-3:
        ya_t, yb_t = sol_t.y[:, 0], sol_t.y[:, -1]
        R_a_t, K_a_t, _ = eval_invariants(ya_t)
        R_b_t, K_b_t, _ = eval_invariants(yb_t)
        K_vals = [eval_invariants(sol_t.y[:, k])[1] for k in range(sol_t.y.shape[1])]
        # Midpoint Jacobian condition number
        ym = sol_t.y[:, sol_t.y.shape[1] // 2]
        eps = 1e-6
        J = np.zeros((8, 8))
        for j in range(8):
            yp = ym.copy(); yp[j] += eps
            ym2 = ym.copy(); ym2[j] -= eps
            J[:, j] = (rhs_4th_order(yp, a_t, b_t)[0] - rhs_4th_order(ym2, a_t, b_t)[0]) / (2 * eps)
        cond_J = float(np.linalg.cond(J))
        rec = {
            "M": 10.0, "m_chi": m_try, "r_crit": float((20.0 / m_try**2)**(1/3)),
            "success": True, "T_sol": float(sol_t.p[0]),
            "r_bounce": float(yb_t[4]), "r2_bounce": float(yb_t[6]),
            "a_bounce": float(yb_t[0]), "K_max": float(np.max(np.abs(K_vals))),
            "R0": float(R_a_t), "Rb": float(R_b_t),
            "r2_0_rel_dev": float((ya_t[6] - ysch_t[6]) / abs(ysch_t[6])),
            "cond_J_mid": cond_J,
            "rms_res": float(np.max(sol_t.rms_residuals)),
            "n_nodes": int(sol_t.x.size),
        }
        cont_mchi.append(rec)
        print(f"  m_chi={m_try:.4f}: r_b={yb_t[4]:.4f} (r_crit={rec['r_crit']:.3f}), "
              f"r2_b={yb_t[6]:+.4f}, T={sol_t.p[0]:.3f}, K_max={rec['K_max']:.3e}, "
              f"R0={R_a_t:+.3e}, dr2/r2={rec['r2_0_rel_dev']:+.3f}, cond(J)={cond_J:.2e}")
        s_c, y_c, p_c = sol_t.x, sol_t.y, sol_t.p
        if m_try >= 1.0:
            break
        m_curr = m_try + step
        step = min(step * 1.3, 0.08)
    else:
        print(f"  m_chi={m_try:.4f}: FAILED (status={sol_t.status}, r_min={np.min(sol_t.y[4,:]):.3f}), halving step...")
        step *= 0.5
        if step < 0.002:
            print(f"  STOPPED at turning point / bifurcation near m_chi={m_curr - step:.4f}")
            cont_mchi.append({"M": 10.0, "m_chi": m_try, "success": False, "status": int(sol_t.status)})
            break
        m_curr = (m_curr - 2 * step) + step  # retry closer

# === STEP 3: Continuation in M (from M=10 up to M=50) at m_chi=0.2 ===
print("\n=== STEP 3: Adaptive Continuation in M (10 -> 50) at m_chi=0.2 ===")
cont_M = []
s_c, y_c, p_c = sol_0.x.copy(), sol_0.y.copy(), sol_0.p.copy()
M_prev = 10.0
step_M = 2.0
M_try = 12.0
while M_try <= 50.01:
    M_val = round(min(M_try, 50.0), 2)
    # Rescale guess r by M_val / M_prev, tau by M_val / M_prev
    scale = M_val / M_prev
    y_scaled = y_c.copy()
    y_scaled[4, :] *= scale
    y_scaled[6, :] /= scale
    y_scaled[7, :] /= scale**2
    y_scaled[1, :] /= scale
    y_scaled[2, :] /= scale**2
    y_scaled[3, :] /= scale**3
    p_scaled = p_c * scale
    sol_t, a_t, b_t, ysch_t = solve_symmetric(M_val, 0.2, s_c, y_scaled, p_scaled, tol=1e-6, max_nodes=3000)
    if sol_t.success and np.min(sol_t.y[4, :]) > 0.05 and np.min(sol_t.y[0, :]) > 1e-3:
        ya_t, yb_t = sol_t.y[:, 0], sol_t.y[:, -1]
        R_a_t, _, _ = eval_invariants(ya_t)
        K_vals = [eval_invariants(sol_t.y[:, k])[1] for k in range(sol_t.y.shape[1])]
        rec = {
            "M": M_val, "m_chi": 0.2, "r_crit": float((2 * M_val / 0.2**2)**(1/3)),
            "success": True, "T_sol": float(sol_t.p[0]),
            "r_bounce": float(yb_t[4]), "r2_bounce": float(yb_t[6]),
            "a_bounce": float(yb_t[0]), "K_max": float(np.max(np.abs(K_vals))),
            "R0": float(R_a_t),
            "r2_0_rel_dev": float((ya_t[6] - ysch_t[6]) / abs(ysch_t[6])),
            "rms_res": float(np.max(sol_t.rms_residuals)),
            "n_nodes": int(sol_t.x.size),
        }
        cont_M.append(rec)
        print(f"  M={M_val:5.2f}: r_b={yb_t[4]:.4f} (r_crit={rec['r_crit']:.3f}), "
              f"r2_b={yb_t[6]:+.4f}, T={sol_t.p[0]:.2f}, K_max={rec['K_max']:.3e}, R0={R_a_t:+.3e}")
        s_c, y_c, p_c = sol_t.x, sol_t.y, sol_t.p
        M_prev = M_val
        if M_val >= 50.0:
            break
        M_try = M_val + step_M
        step_M = min(step_M * 1.4, 8.0)
    else:
        print(f"  M={M_val:5.2f}: FAILED (status={sol_t.status}), halving step...")
        step_M *= 0.5
        if step_M < 0.25:
            print(f"  STOPPED at turning point near M={M_prev:.2f}")
            cont_M.append({"M": M_val, "m_chi": 0.2, "success": False, "status": int(sol_t.status)})
            break
        M_try = M_prev + step_M

# === STEP 4: Also continue DOWN in m_chi (toward weak coupling GR limit m_chi -> inf? No, toward smaller m_chi!) ===
# Wait: weak coupling is m_chi -> inf! Check continuation from 0.2 toward 0.05 (stronger coupling) too!
print("\n=== STEP 4: Save Audit & Continuation Results ===")
out = {
    "audit_M10_mchi02": {
        "M": M0, "m_chi": m_chi0, "r_s": r_s0, "r0": r0, "r_crit": float(r_crit0),
        "T_sol": float(sol_0.p[0]),
        "rms_bvp": float(np.max(sol_0.rms_residuals)),
        "n_nodes": int(sol_0.x.size),
        "ya_bvp": ya.tolist(), "ya_sch": y0_sch.tolist(),
        "yb_bvp": yb.tolist(),
        "R0": float(R_a), "K0": float(K_a), "K0_sch": float(K_sch_a),
        "Rb": float(R_b), "Kb": float(K_b), "C2b": float(C2_b),
        "ivp_end_diff_max": float(np.max(np.abs(y_ivp_end - yb))),
        "ivp_max_E0": float(max(abs(x) for x in E0_ivp)),
        "ivp_max_E1": float(max_E1),
        "ivp_max_E2": float(max_E2),
        "ivp_max_K": float(max_K),
        "sym_2T_r": float(y_2T[4]), "sym_2T_a": float(y_2T[0]), "sym_2T_r1": float(y_2T[5]),
    },
    "continuation_mchi_M10": cont_mchi,
    "continuation_M_mchi02": cont_M,
    "elapsed_sec": round(time.time() - t0, 2),
}
with open("bounce_audit_and_continuation.json", "w") as f:
    json.dump(out, f, indent=2)

# Save CSV for continuation in m_chi
with open("continuation_mchi_M10.csv", "w", newline="") as f:
    keys = ["M", "m_chi", "r_crit", "success", "T_sol", "r_bounce", "r2_bounce",
            "a_bounce", "K_max", "R0", "Rb", "r2_0_rel_dev", "cond_J_mid", "rms_res", "n_nodes"]
    w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
    w.writeheader()
    w.writerows(cont_mchi)

print(f"Done in {time.time() - t0:.2f}s! Saved bounce_audit_and_continuation.json and continuation_mchi_M10.csv.")
