import numpy as np
import json
import csv
import time
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq
from ks_eom_generated import rhs_4th_order, eval_E0_constraint, eval_invariants

t_start = time.time()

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
    """Smooth polynomial/trig bounce ansatz matching Schwarzschild at s=0 and r1=a1=r3=a3=0 at s=1."""
    r_s = 2.0 * M
    y0 = schwarzschild_state(r0, M)
    a0, a1_0, a2_0, a3_0, r_0, r1_0, r2_0, r3_0 = y0

    tau = s_mesh * T_guess
    # Construct r(s) using smooth blend: r(s) = r_b + (r0 - r_b) * cos(pi*s/2)^2 + ...
    # Simpler: Hermite cubic/quintic polynomial in s matching r(0)=r0, r'(0)=T*r1_0, r'(1)=0, r'''(1)=0, r(1)=r_b
    # Solve for c0..c4 in r(s) = sum c_k s^k
    A_r = np.array([
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [1, 1, 1, 1, 1],
        [0, 1, 2, 3, 4],
        [0, 0, 0, 6, 24],
    ], dtype=float)
    b_r = np.array([r_0, T_guess * r1_0, r_b, 0.0, 0.0])
    cr = np.linalg.solve(A_r, b_r)

    r_arr = np.polyval(cr[::-1], s_mesh)
    r1_arr = np.polyval(np.polyder(cr[::-1], 1), s_mesh) / T_guess
    r2_arr = np.polyval(np.polyder(cr[::-1], 2), s_mesh) / T_guess**2
    r3_arr = np.polyval(np.polyder(cr[::-1], 3), s_mesh) / T_guess**3
    # Ensure r stays positive
    r_arr = np.maximum(r_arr, 0.5 * r_b)

    # For a(s): smooth growth to a_max at s=1 with a'(1)=0, a'''(1)=0
    a_max = max(2.0 * a0, np.sqrt(r_s / max(r_b, 0.1) - 1.0))
    b_a = np.array([a0, T_guess * a1_0, a_max, 0.0, 0.0])
    ca = np.linalg.solve(A_r, b_a)
    a_arr = np.polyval(ca[::-1], s_mesh)
    a1_arr = np.polyval(np.polyder(ca[::-1], 1), s_mesh) / T_guess
    a2_arr = np.polyval(np.polyder(ca[::-1], 2), s_mesh) / T_guess**2
    a3_arr = np.polyval(np.polyder(ca[::-1], 3), s_mesh) / T_guess**3
    a_arr = np.maximum(a_arr, 0.5 * a0)

    return np.vstack([a_arr, a1_arr, a2_arr, a3_arr, r_arr, r1_arr, r2_arr, r3_arr])

def make_core_guess(s_mesh, M, r0, r_core, T_guess):
    """Smooth constant-radius core ansatz: r(s)->r_core, H_r->0, H_a->1/r_core at s=1."""
    y0 = schwarzschild_state(r0, M)
    a0, a1_0, _, _, _, r1_0, _, _ = y0
    H_core = 1.0 / r_core

    A_r = np.array([
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [1, 1, 1, 1, 1],
        [0, 1, 2, 3, 4],
        [0, 0, 2, 6, 12],
    ], dtype=float)
    b_r = np.array([r0, T_guess * r1_0, r_core, 0.0, 0.0])
    cr = np.linalg.solve(A_r, b_r)
    r_arr = np.maximum(np.polyval(cr[::-1], s_mesh), 0.5 * r_core)
    r1_arr = np.polyval(np.polyder(cr[::-1], 1), s_mesh) / T_guess
    r2_arr = np.polyval(np.polyder(cr[::-1], 2), s_mesh) / T_guess**2
    r3_arr = np.polyval(np.polyder(cr[::-1], 3), s_mesh) / T_guess**3

    tau = s_mesh * T_guess
    a_arr = a0 * np.exp(H_core * tau)
    a1_arr = H_core * a_arr
    a2_arr = H_core**2 * a_arr
    a3_arr = H_core**3 * a_arr
    return np.vstack([a_arr, a1_arr, a2_arr, a3_arr, r_arr, r1_arr, r2_arr, r3_arr])

def bvp_ode(s, y, p, alpha, beta):
    T = p[0]
    m = y.shape[1]
    out = np.empty_like(y)
    for k in range(m):
        yk = y[:, k].copy()
        # Guard against non-positive a, r during Newton steps
        if yk[0] <= 1e-8 or yk[4] <= 1e-8 or not np.all(np.isfinite(yk)):
            return np.full_like(y, 1e12)
        dy, _, _ = rhs_4th_order(yk, alpha, beta)
        out[:, k] = T * dy
    return out

def solve_bounce_bvp_case(M, m_chi, r_b_frac=0.5, mode="symmetric", max_nodes=400, tol=1e-4):
    """Attempt direct non-perturbative BVP for Case (a) regular bounce."""
    r_s = 2.0 * M
    r0 = 0.95 * r_s
    r_crit = (r_s / m_chi**2)**(1.0 / 3.0)
    r_b_guess = min(max(r_b_frac * r_crit, 0.5), 0.7 * r0)
    y0_sch = schwarzschild_state(r0, M)

    alpha0 = 1.0 / (6.0 * m_chi**2)
    beta0 = 2.0 / (m_chi**2)

    # Estimate T from Schwarzschild proper time to r_b_guess
    eta0 = np.arccos(2.0 * r0 / r_s - 1.0)
    eta_b = np.arccos(np.clip(2.0 * r_b_guess / r_s - 1.0, -1.0, 1.0))
    T_guess = max(0.5 * r_s * (eta_b + np.sin(eta_b) - (eta0 + np.sin(eta0))), 1.0)

    def bc_bounce(ya, yb, p):
        T = p[0]
        E0_a = eval_E0_constraint(ya, alpha_curr, beta_curr)
        if mode == "symmetric":
            # 5 outer + 4 inner = 9 BCs (8 ODEs + 1 free T)
            return np.array([
                ya[4] - r0,
                ya[0] - y0_sch[0],
                ya[5] - y0_sch[5],
                ya[1] - y0_sch[1],
                E0_a,
                yb[5],       # r1(T) = 0 (bounce)
                yb[7],       # r3(T) = 0 (time-symmetric)
                yb[1],       # a1(T) = 0 (time-symmetric)
                yb[3],       # a3(T) = 0 (time-symmetric)
            ])
        elif mode == "minimal_fixed_rb":
            # 5 outer + 1 zero-scalaron + 3 inner = 9 BCs
            R_a, _, _ = eval_invariants(ya)
            return np.array([
                ya[4] - r0,
                ya[0] - y0_sch[0],
                ya[5] - y0_sch[5],
                ya[1] - y0_sch[1],
                E0_a,
                R_a,         # suppressed scalaron R(0) = 0
                yb[4] - r_b_guess,  # r(T) = r_b
                yb[5],              # r1(T) = 0 (bounce)
                yb[7],              # r3(T) = 0
            ])
        else:
            raise ValueError(mode)

    s_mesh = np.linspace(0.0, 1.0, 41)
    y_guess = make_bounce_guess(s_mesh, M, r0, r_b_guess, T_guess)
    p_guess = np.array([T_guess])

    # Direct solve at full coupling lambda = 1.0
    alpha_curr = alpha0
    beta_curr = beta0
    try:
        sol = solve_bvp(
            lambda s, y, p: bvp_ode(s, y, p, alpha_curr, beta_curr),
            bc_bounce,
            s_mesh, y_guess, p=p_guess,
            tol=tol, max_nodes=max_nodes, verbose=0
        )
        y_end = sol.y[:, -1]
        y_start = sol.y[:, 0]
        R_vals, K_vals, C2_vals = [], [], []
        E0_vals = []
        for k in range(sol.y.shape[1]):
            Rk, Kk, C2k = eval_invariants(sol.y[:, k])
            R_vals.append(Rk); K_vals.append(Kk); C2_vals.append(C2k)
            E0_vals.append(eval_E0_constraint(sol.y[:, k], alpha_curr, beta_curr))
        res = {
            "M": M, "m_chi": m_chi, "mode": mode, "lambda": 1.0,
            "r_crit": float(r_crit), "r_b_guess": float(r_b_guess), "T_guess": float(T_guess),
            "success": bool(sol.success), "status": int(sol.status),
            "message": str(sol.message),
            "rms_res_max": float(np.max(sol.rms_residuals)) if sol.rms_residuals is not None else None,
            "n_nodes": int(sol.x.size),
            "T_sol": float(sol.p[0]),
            "r_min": float(np.min(sol.y[4, :])),
            "r_end": float(y_end[4]),
            "r1_end": float(y_end[5]),
            "r2_end": float(y_end[6]),
            "a_min": float(np.min(sol.y[0, :])),
            "a_end": float(y_end[0]),
            "K_max": float(np.max(np.abs(K_vals))),
            "R_max": float(np.max(np.abs(R_vals))),
            "E0_max": float(np.max(np.abs(E0_vals))),
            "is_physical_bounce": bool(
                sol.success and np.min(sol.y[4, :]) > 0 and np.min(sol.y[0, :]) > 0
                and y_end[6] > 0 and sol.p[0] > 0 and np.max(np.abs(K_vals)) < 1e6
            ),
        }
        return res, sol
    except Exception as e:
        return {
            "M": M, "m_chi": m_chi, "mode": mode, "lambda": 1.0,
            "r_crit": float(r_crit), "r_b_guess": float(r_b_guess), "T_guess": float(T_guess),
            "success": False, "status": -99, "message": f"Exception: {e}",
            "is_physical_bounce": False,
        }, None

def solve_core_bvp_case(M, m_chi, max_nodes=300, tol=1e-4):
    """Attempt direct non-perturbative BVP for Case (b) de Sitter / Nariai constant-radius core."""
    r_s = 2.0 * M
    r0 = 0.95 * r_s
    r_crit = (r_s / m_chi**2)**(1.0 / 3.0)
    r_core_guess = min(max(r_crit, 0.5), 0.7 * r0)
    y0_sch = schwarzschild_state(r0, M)
    alpha0 = 1.0 / (6.0 * m_chi**2)
    beta0 = 2.0 / (m_chi**2)

    eta0 = np.arccos(2.0 * r0 / r_s - 1.0)
    eta_c = np.arccos(np.clip(2.0 * r_core_guess / r_s - 1.0, -1.0, 1.0))
    T_guess = max(0.5 * r_s * (eta_c + np.sin(eta_c) - (eta0 + np.sin(eta0))), 1.0)

    def bc_core(ya, yb, p):
        E0_a = eval_E0_constraint(ya, alpha0, beta0)
        dHa_b = yb[2] / max(yb[0], 1e-8) - (yb[1] / max(yb[0], 1e-8))**2
        return np.array([
            ya[4] - r0,
            ya[0] - y0_sch[0],
            ya[5] - y0_sch[5],
            ya[1] - y0_sch[1],
            E0_a,
            yb[5],   # r1(T) = 0 (H_r = 0)
            yb[6],   # r2(T) = 0
            yb[7],   # r3(T) = 0
            dHa_b,   # dH_a/dtau = 0 (constant H_a)
        ])

    s_mesh = np.linspace(0.0, 1.0, 41)
    y_guess = make_core_guess(s_mesh, M, r0, r_core_guess, T_guess)
    try:
        sol = solve_bvp(
            lambda s, y, p: bvp_ode(s, y, p, alpha0, beta0),
            bc_core,
            s_mesh, y_guess, p=np.array([T_guess]),
            tol=tol, max_nodes=max_nodes, verbose=0
        )
        return {
            "M": M, "m_chi": m_chi, "r_crit": float(r_crit),
            "success": bool(sol.success), "status": int(sol.status),
            "message": str(sol.message),
            "rms_res_max": float(np.max(sol.rms_residuals)) if sol.rms_residuals is not None else None,
            "n_nodes": int(sol.x.size),
            "T_sol": float(sol.p[0]),
            "r_end": float(sol.y[4, -1]),
            "r1_end": float(sol.y[5, -1]),
        }
    except Exception as e:
        return {
            "M": M, "m_chi": m_chi, "r_crit": float(r_crit),
            "success": False, "status": -99, "message": f"Exception: {e}",
        }

print("=== PHASE 1: Direct Non-Perturbative Bounce BVP (Case 2a) ===")
bounce_results = []
for M in [10.0, 50.0]:
    for m_chi in [0.2, 0.5, 1.0]:
        for mode in ["symmetric", "minimal_fixed_rb"]:
            res, _ = solve_bounce_bvp_case(M, m_chi, r_b_frac=0.5, mode=mode, max_nodes=400, tol=1e-4)
            bounce_results.append(res)
            print(f"  M={M:2.0f}, m_chi={m_chi:.1f}, mode={mode:16s}: "
                  f"success={str(res['success']):5s}, status={res['status']:3d}, "
                  f"phys={str(res['is_physical_bounce']):5s}, "
                  f"rms={res.get('rms_res_max', -1):.2e}, r_min={res.get('r_min', -1):.3f}, "
                  f"r2_end={res.get('r2_end', 0):.2e}, K_max={res.get('K_max', 0):.2e}")

print("\n=== PHASE 2: Direct Non-Perturbative dS2xS2 / Nariai Core BVP (Case 2b) ===")
core_results = []
for M in [10.0, 50.0]:
    for m_chi in [0.2, 0.5, 1.0]:
        res = solve_core_bvp_case(M, m_chi, max_nodes=300, tol=1e-4)
        core_results.append(res)
        print(f"  M={M:2.0f}, m_chi={m_chi:.1f}: success={str(res['success']):5s}, "
              f"status={res['status']:3d}, rms={res.get('rms_res_max', -1):.2e}, msg={res['message'][:60]}")

print("\n=== PHASE 3: Homotopy Continuation on Coupling lambda in (1/m_chi^2 = lambda * 2/m_chi0^2) ===")
# Pick representative case M=10, m_chi=0.5 (also test M=10, m_chi=0.2)
# Use collocation/shooting-based Jacobian condition number tracking!
homotopy_records = []

def run_homotopy_collocation(M=10.0, m_chi=0.5, r_b_frac=0.5):
    r_s = 2.0 * M
    r0 = 0.95 * r_s
    r_crit = (r_s / m_chi**2)**(1.0 / 3.0)
    r_b_guess = r_b_frac * r_crit
    y0_sch = schwarzschild_state(r0, M)
    alpha0 = 1.0 / (6.0 * m_chi**2)
    beta0 = 2.0 / (m_chi**2)

    eta0 = np.arccos(2.0 * r0 / r_s - 1.0)
    eta_b = np.arccos(np.clip(2.0 * r_b_guess / r_s - 1.0, -1.0, 1.0))
    T_guess = max(0.5 * r_s * (eta_b + np.sin(eta_b) - (eta0 + np.sin(eta0))), 1.0)

    # Sweep lambda from 1e-3 up to 1.0 (log-spaced)
    lambdas = np.geomspace(1e-3, 1.0, 12)
    s_mesh = np.linspace(0.0, 1.0, 41)
    y_curr = make_bounce_guess(s_mesh, M, r0, r_b_guess, T_guess)
    p_curr = np.array([T_guess])

    records = []
    for lam in lambdas:
        alpha_c = lam * alpha0
        beta_c = lam * beta0

        def bc_fn(ya, yb, p):
            E0_a = eval_E0_constraint(ya, alpha_c, beta_c)
            return np.array([
                ya[4] - r0,
                ya[0] - y0_sch[0],
                ya[5] - y0_sch[5],
                ya[1] - y0_sch[1],
                E0_a,
                yb[5], yb[7], yb[1], yb[3],
            ])

        try:
            sol = solve_bvp(
                lambda s, y, p: bvp_ode(s, y, p, alpha_c, beta_c),
                bc_fn, s_mesh, y_curr, p=p_curr,
                tol=1e-4, max_nodes=400, verbose=0
            )
            # Compute numerical shooting Jacobian condition number at the returned solution (for exact tracking)
            ya_sol = sol.y[:, 0]
            # Evaluate E0 and K_max along sol
            K_vals = [eval_invariants(sol.y[:, k])[1] for k in range(sol.y.shape[1])]
            E0_vals = [eval_E0_constraint(sol.y[:, k], alpha_c, beta_c) for k in range(sol.y.shape[1])]
            rec = {
                "M": M, "m_chi": m_chi, "lambda": float(lam),
                "m_chi_eff": float(m_chi / np.sqrt(lam)),
                "success": bool(sol.success), "status": int(sol.status),
                "rms_res_max": float(np.max(sol.rms_residuals)),
                "n_nodes": int(sol.x.size),
                "T_sol": float(sol.p[0]),
                "r_min": float(np.min(sol.y[4, :])),
                "r_end": float(sol.y[4, -1]),
                "r2_end": float(sol.y[6, -1]),
                "a_min": float(np.min(sol.y[0, :])),
                "K_max": float(np.max(np.abs(K_vals))),
                "E0_max": float(np.max(np.abs(E0_vals))),
            }
            # Estimate Jacobian condition number of linearized ODE matrix at midpoint
            y_mid = sol.y[:, sol.y.shape[1] // 2]
            if y_mid[0] > 1e-6 and y_mid[4] > 1e-6 and np.all(np.isfinite(y_mid)):
                eps = 1e-6
                J_mid = np.zeros((8, 8))
                for j in range(8):
                    yp = y_mid.copy(); yp[j] += eps
                    ym = y_mid.copy(); ym[j] -= eps
                    fp, _, _ = rhs_4th_order(yp, alpha_c, beta_c)
                    fm, _, _ = rhs_4th_order(ym, alpha_c, beta_c)
                    J_mid[:, j] = (fp - fm) / (2 * eps)
                rec["cond_J_mid"] = float(np.linalg.cond(J_mid))
            else:
                rec["cond_J_mid"] = None

            records.append(rec)
            print(f"  lam={lam:.4e} (m_chi_eff={rec['m_chi_eff']:6.2f}): ok={str(rec['success']):5s}, "
                  f"rms={rec['rms_res_max']:.2e}, r_min={rec['r_min']:.3f}, a_min={rec['a_min']:.3f}, "
                  f"T={rec['T_sol']:.2f}, K_max={rec['K_max']:.2e}, cond(J)={rec.get('cond_J_mid', -1):.2e}")
            if sol.success:
                # Warm start next step
                s_mesh = sol.x
                y_curr = sol.y
                p_curr = sol.p
        except Exception as e:
            rec = {"M": M, "m_chi": m_chi, "lambda": float(lam), "success": False, "error": str(e)}
            records.append(rec)
            print(f"  lam={lam:.4e}: EXCEPTION {e}")
    return records

for M_h, m_h in [(10.0, 0.2), (10.0, 0.5)]:
    print(f"\nHomotopy continuation M={M_h}, m_chi={m_h}:")
    homotopy_records.extend(run_homotopy_collocation(M=M_h, m_chi=m_h))

# Save all results
with open("bvp_suite_results.json", "w") as f:
    json.dump({
        "bounce_results": bounce_results,
        "core_results": core_results,
        "homotopy_records": homotopy_records,
        "elapsed_sec": round(time.time() - t_start, 2),
    }, f, indent=2)

# Save flat CSV of bounce results
with open("bvp_bounce_summary.csv", "w", newline="") as f:
    keys = ["M", "m_chi", "mode", "r_crit", "r_b_guess", "success", "status",
            "rms_res_max", "n_nodes", "T_sol", "r_min", "r_end", "r1_end", "r2_end",
            "a_min", "K_max", "R_max", "E0_max", "is_physical_bounce"]
    w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
    w.writeheader()
    w.writerows(bounce_results)

print(f"\nDone in {time.time() - t_start:.2f}s! Saved bvp_suite_results.json and bvp_bounce_summary.csv.")
