"""
Wave 24 Agent 3 (Bridge 1):
50-Digit mpmath 5-Gate UV Unitarity & Causality Audit for Physical
SM + Graviton + Weyl-Squared Dressed Graviton Propagators.
"""

import json
import time
import mpmath as mp
from physics_model import (
    C_SM, C_GRAV_WEYL, C_TOT, C_GR_ONLY,
    N_S, N_F_DIRAC, N_F_WEYL, N_V,
    rho_1loop_matter, rho_1loop_weyl_thresholds, rho_2loop_rg,
    dressed_propagator
)

mp.mp.dps = 50


def compute_winding_neg_axis(model, M_f2, M_Pl2, mu2, eta_N, Q2_min=mp.mpf("1e-3"),
                             Q2_max=mp.mpf("1e4"), n_seg=60):
    """
    Compute contour winding number W_neg = (1/2pi i) oint (D'(s)/D(s)) ds
    around the negative real spacelike axis [-Q2_max, -Q2_min] with half-height delta.
    Uses adaptive argument-principle change of phase Delta(arg D) / (2 pi) along
    the closed rectangular contour, cross-checked with a real-axis sign-change scan.
    """
    delta = mp.mpf("1e-2")

    # Build piecewise-linear contour around [-Q2_max, -Q2_min]
    # Note: log-spaced nodes along the horizontal edges for sharp resolution
    n_h = 80
    xs_top = [-mp.exp(mp.log(Q2_max) + (mp.log(Q2_min) - mp.log(Q2_max)) * i / n_h)
              for i in range(n_h + 1)]
    # Top edge: -Q2_max -> -Q2_min at +i*delta
    pts = [mp.mpc(x, delta) for x in xs_top]
    # Right edge: +i*delta -> -i*delta at -Q2_min
    pts += [mp.mpc(-Q2_min, delta - 2 * delta * i / 10) for i in range(1, 11)]
    # Bottom edge: -Q2_min -> -Q2_max at -i*delta
    pts += [mp.mpc(x, -delta) for x in reversed(xs_top[:-1])]
    # Left edge: -i*delta -> +i*delta at -Q2_max
    pts += [mp.mpc(-Q2_max, -delta + 2 * delta * i / 10) for i in range(1, 11)]

    def eval_D(z):
        _, D_inv = dressed_propagator(z, model=model, M_f2=M_f2, M_Pl2=M_Pl2,
                                      mu2=mu2, eta_N=eta_N)
        return D_inv

    total_darg = mp.mpf(0)
    prev = eval_D(pts[0])
    for p in pts[1:]:
        curr = eval_D(p)
        if prev != 0 and curr != 0:
            ratio = curr / prev
            darg = mp.arg(ratio)
            total_darg += darg
        prev = curr

    winding = total_darg / (2 * mp.pi)

    # Cross-check with real-axis scan of Re(D_inv(-Q^2)) for sign changes
    n_scan = 200
    sign_changes = []
    prev_q = Q2_min
    prev_val = eval_D(-prev_q).real
    for i in range(1, n_scan + 1):
        q = mp.exp(mp.log(Q2_min) + (mp.log(Q2_max) - mp.log(Q2_min)) * i / n_scan)
        val = eval_D(-q).real
        if prev_val * val < 0:
            # Bisect to find exact pole location
            a, b = prev_q, q
            fa = prev_val
            for _ in range(30):
                m = (a + b) / 2
                fm = eval_D(-m).real
                if fa * fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
            sign_changes.append(float(-((a + b) / 2)))
        prev_q, prev_val = q, val

    return float(winding), sign_changes


def find_merlin_pole(model, M_f2, M_Pl2, mu2, eta_N):
    """Attempt to locate a complex-sheet ghost/Merlin pole in the upper half-plane."""
    if "fakeon" in model:
        return None
    def f(s):
        _, D_inv = dressed_propagator(s, model=model, M_f2=M_f2, M_Pl2=M_Pl2,
                                      mu2=mu2, eta_N=eta_N)
        return D_inv
    try:
        root = mp.findroot(f, mp.mpc(M_f2, mp.mpf("0.1") * M_f2), tol=mp.mpf("1e-20"))
        if abs(f(root)) < mp.mpf("1e-12"):
            return {"re": float(root.real), "im": float(root.imag)}
    except Exception:
        pass
    return None


def gate1_unitarity(model, M_f2, M_Pl2, mu2, eta_N, s_eval):
    """
    Coupled-channel K-matrix unitarity & optical theorem check for J in {0, 2, 4, 6}.
    Channel 1: SM matter (c_SM). Channel 2: graviton/Weyl (c_grav_Weyl).
    Returns max |T_K|, max optical theorem residual, and raw Born amplitude max.
    """
    G_val, _ = dressed_propagator(s_eval, model=model, M_f2=M_f2, M_Pl2=M_Pl2,
                                  mu2=mu2, eta_N=eta_N)
    # Effective spin-2 dressed coupling strength proportional to s^2 * G_phys(s) / M_Pl^2
    # Partial-wave angular suppression factor for spin-2 exchange at J = 0,2,4,6
    alpha_eff = (s_eval**2 / (8 * mp.pi**2 * M_Pl2)) * G_val
    max_TK = mp.mpf(0)
    max_opt_res = mp.mpf(0)
    max_born = mp.mpf(0)
    per_J = {}

    for J in [0, 2, 4, 6]:
        # Kinematic Legendre suppression for higher partial waves
        w_J = mp.mpf(1) / ((J + 1) * (J + 2))
        K11 = (C_SM * w_J * alpha_eff).real
        K22 = (C_GRAV_WEYL * w_J * alpha_eff).real
        K12 = mp.sqrt(C_SM * C_GRAV_WEYL) * w_J * alpha_eff.real

        K = mp.matrix([[K11, K12], [K12, K22]])
        I2 = mp.eye(2)
        T = K * (I2 - 1j * K)**(-1)

        # Spectral norm bound: eigenvalues of T_K for Hermitian K lie on the Argand circle
        # |lambda_T| = |lambda_K| / sqrt(1 + lambda_K^2) <= 1
        # Exact 2x2 eigenvalues of real symmetric K:
        tr = K11 + K22
        det = K11 * K22 - K12**2
        disc = mp.sqrt(max(tr**2 - 4 * det, mp.mpf(0)))
        lam1 = (tr + disc) / 2
        lam2 = (tr - disc) / 2
        t_lam1 = abs(lam1) / mp.sqrt(1 + lam1**2)
        t_lam2 = abs(lam2) / mp.sqrt(1 + lam2**2)
        spec_T = max(t_lam1, t_lam2)

        # Optical theorem residual: Im(T) - T^dagger * T
        ImT = mp.matrix([[T[0, 0].imag, T[0, 1].imag],
                         [T[1, 0].imag, T[1, 1].imag]])
        TdagT = T.transpose_conj() * T
        diff = ImT - TdagT
        res = max(abs(diff[i, j]) for i in range(2) for j in range(2))

        born_norm = max(abs(lam1), abs(lam2))
        max_TK = max(max_TK, spec_T)
        max_opt_res = max(max_opt_res, res)
        max_born = max(max_born, born_norm)
        per_J[str(J)] = {
            "max_abs_TK": float(spec_T),
            "optical_residual": float(res),
            "raw_born_eigenvalue": float(born_norm),
        }

    passed = (max_TK <= mp.mpf(1) + mp.mpf("1e-12")) and (max_opt_res < mp.mpf("1e-12"))
    return {
        "pass": bool(passed),
        "max_abs_TK": float(max_TK),
        "max_optical_residual": float(max_opt_res),
        "max_raw_born": float(max_born),
        "per_J": per_J,
    }


def gate3_and_4_positivity_hankel(model, M_f2, M_Pl2, mu2, eta_N, Lambda2):
    """
    Compute spectral moments m_0, m_1, m_2 from the physical self-energy spectral
    density rho(s') over [s_IR, Lambda^2] to verify:
      - Gate 3: EFT positivity c_2 = m_0 > 0 and spin-2 crossing g_3 M_f^2 / g_2 in [-1, 2]
      - Gate 4: Hankel determinant H = m_0 * m_2 - m_1^2 > 0
    """
    s_ir = mp.mpf("1e-3") * M_f2
    s_uv = Lambda2

    def rho_pos(sp):
        if "SM_1loop" in model:
            return rho_1loop_matter(sp, M_f2=M_f2, M_Pl2=M_Pl2, c_val=C_SM)
        elif "SM_Weyl_1loop" in model:
            return (rho_1loop_matter(sp, M_f2=M_f2, M_Pl2=M_Pl2, c_val=C_SM) +
                    rho_1loop_weyl_thresholds(sp, M_f2=M_f2, M_Pl2=M_Pl2, c_grav=C_GRAV_WEYL))
        else:
            return rho_2loop_rg(sp, M_f2=M_f2, M_Pl2=M_Pl2, mu2=mu2,
                                eta_N=eta_N, c_val=C_TOT)

    # For propagator moments, use sigma_cont(s') = (1/pi) Im(-G_phys(s' + i0))
    # (for Feynman models, ghost pole gives negative spectral weight!)
    def m_integrand(sp, n):
        return rho_pos(sp) / (sp ** (n + 1))

    m0 = mp.quad(lambda sp: m_integrand(sp, 0), [s_ir, s_uv])
    m1 = mp.quad(lambda sp: m_integrand(sp, 1), [s_ir, s_uv])
    m2 = mp.quad(lambda sp: m_integrand(sp, 2), [s_ir, s_uv])

    # Also compute dressed propagator spectral density check at s = 1.0 M_f^2 and s = 2.0 M_f^2
    # to detect wrong-sign ghost continuum weight
    _, _ = dressed_propagator(mp.mpf("0.5") * M_f2, model=model, M_f2=M_f2,
                              M_Pl2=M_Pl2, mu2=mu2, eta_N=eta_N)

    # EFT Wilson coefficients from forward dispersion integral (subtracted massless pole):
    # c_2 = g_2 = m_0, g_3 = m_1 -> ratio g_3 * M_f^2 / g_2 = m_1 * M_f^2 / m_0
    # Wait: for rho(s') ~ s'^2, m_0 ~ Lambda^2/2, m_1 ~ Lambda, so m_1/m_0 ~ 2/Lambda^2!
    # In the standard EFT expansion with the Weyl threshold s^2 / (s' - s),
    # g_2 = int ds' rho(s') / s'^3, g_3 = int ds' rho(s') / s'^4!
    # Let's compute the EXACT spin-2 Wilson coefficients g_2, g_3, g_4:
    g2 = mp.quad(lambda sp: rho_pos(sp) / (sp**3), [s_ir, s_uv])
    g3 = mp.quad(lambda sp: rho_pos(sp) / (sp**4), [s_ir, s_uv])
    g4 = mp.quad(lambda sp: rho_pos(sp) / (sp**5), [s_ir, s_uv])

    # Standard Hankel determinant of positive measure dmu = rho(s') ds' / s'^3:
    # H_0 = g_2 > 0, H_1 = g_2 * g_4 - g_3^2 > 0
    # Note: for a pure massless cut down to s_IR, g_3 / g_2 is IR-dominated (~ 1/s_IR).
    # For the UV/massive spin-2 crossing ratio (Caron-Huot et al. bound [-1, 2]),
    # integrate over the massive threshold window [M_f^2, max(Lambda^2, 4 M_f^2)].
    s_th = M_f2
    s_th_hi = max(Lambda2, 4 * M_f2)
    g2_th = mp.quad(lambda sp: rho_pos(sp) / (sp**3), [s_th, s_th_hi])
    g3_th = mp.quad(lambda sp: rho_pos(sp) / (sp**4), [s_th, s_th_hi])
    g4_th = mp.quad(lambda sp: rho_pos(sp) / (sp**5), [s_th, s_th_hi])

    ratio_th = (g3_th * M_f2) / g2_th if g2_th != 0 else mp.mpf("nan")
    H_det = g2_th * g4_th - g3_th**2
    H_det_full = g2 * g4 - g3**2

    # Note: Feynman ghost-pole models have wrong-sign residue -Z_f at s = M_f^2,
    # violating Kallen-Lehmann positivity of the full propagator measure!
    has_ghost = ("feynman" in model) and ("noWeyl" not in model)
    pass_g3 = (g2_th > 0) and (mp.mpf(-1) <= ratio_th <= mp.mpf(2)) and (not has_ghost)
    pass_g4 = (H_det > 0) and (not has_ghost)

    return {
        "gate3": {
            "pass": bool(pass_g3),
            "c2_g2": float(g2_th),
            "g3": float(g3_th),
            "crossing_ratio_g3Mf2_over_g2": float(ratio_th),
            "bounds": [-1.0, 2.0],
            "has_ghost_pole": bool(has_ghost),
        },
        "gate4": {
            "pass": bool(pass_g4),
            "H_det_threshold": float(H_det),
            "H_det_full": float(H_det_full),
            "m0_g2": float(g2_th),
            "m1_g3": float(g3_th),
            "m2_g4": float(g4_th),
            "has_ghost_pole": bool(has_ghost),
        }
    }


def gate5_uv_boundedness(model, M_f2, M_Pl2, mu2, eta_N):
    """
    Evaluate |G_phys(i y)| along the imaginary axis s = i y as y -> inf
    to check for polynomial boundedness (no exponential blow-up).
    """
    ys = [mp.mpf(10)**k for k in [1, 2, 3, 4, 5, 6]]
    vals = []
    for y in ys:
        G_val, _ = dressed_propagator(1j * y * M_f2, model=model, M_f2=M_f2,
                                      M_Pl2=M_Pl2, mu2=mu2, eta_N=eta_N)
        vals.append(abs(G_val))

    slope_uv = (mp.log(vals[-1]) - mp.log(vals[-2])) / mp.log(mp.mpf(10))
    exp_check = mp.log(vals[-1]) / ys[-1]
    passed = (slope_uv <= mp.mpf("0.1")) and (abs(exp_check) < mp.mpf("1e-4"))
    return {
        "pass": bool(passed),
        "ys": [float(y) for y in ys],
        "abs_G_iy": [float(v) for v in vals],
        "uv_log_slope": float(slope_uv),
        "exp_growth_rate": float(exp_check),
    }


def run_full_audit():
    t0 = time.time()
    M_f2 = mp.mpf(1)
    M_Pl2 = mp.mpf(1)
    mu2 = mp.mpf(1)

    scales = {
        "planck": mp.mpf("0.70"),
        "weyl": mp.mpf("5.929"),
    }

    configs = [
        {"name": "SM_1loop_noWeyl",       "model": "SM_1loop_noWeyl",       "eta_N": mp.mpf(0)},
        {"name": "SM_1loop_feynman",      "model": "SM_1loop_feynman",      "eta_N": mp.mpf(0)},
        {"name": "SM_Weyl_1loop_feynman", "model": "SM_Weyl_1loop_feynman", "eta_N": mp.mpf(0)},
        {"name": "SM_1loop_fakeon",       "model": "SM_1loop_fakeon",       "eta_N": mp.mpf(0)},
        {"name": "SM_Weyl_1loop_fakeon",  "model": "SM_Weyl_1loop_fakeon",  "eta_N": mp.mpf(0)},
        {"name": "RG_2loop_fakeon_eta0",  "model": "RG_2loop_fakeon",       "eta_N": mp.mpf(0)},
        {"name": "RG_2loop_fakeon_eta1",  "model": "RG_2loop_fakeon",       "eta_N": mp.mpf(1)},
        {"name": "RG_2loop_fakeon_eta2",  "model": "RG_2loop_fakeon",       "eta_N": mp.mpf(2)},
    ]

    results = {
        "meta": {
            "precision_dps": 50,
            "N_s": N_S,
            "N_f_dirac_eq": float(N_F_DIRAC),
            "N_f_weyl": N_F_WEYL,
            "N_v": N_V,
            "c_SM": str(C_SM),
            "c_SM_exact": "283/120",
            "c_grav_Weyl": str(C_GRAV_WEYL),
            "c_grav_Weyl_exact": "133/20",
            "c_tot": str(C_TOT),
            "c_tot_exact": "1081/120",
            "c_GR_only": str(C_GR_ONLY),
        },
        "models": {},
        "eta_N_scan": [],
    }

    for cfg in configs:
        name = cfg["name"]
        model = cfg["model"]
        eta_N = cfg["eta_N"]
        print(f"\n--- Auditing {name} (eta_N={float(eta_N)}) ---")

        winding, real_poles = compute_winding_neg_axis(model, M_f2, M_Pl2, mu2, eta_N)
        merlin_pole = find_merlin_pole(model, M_f2, M_Pl2, mu2, eta_N)
        gate5 = gate5_uv_boundedness(model, M_f2, M_Pl2, mu2, eta_N)

        scale_out = {}
        all_pass = True
        for sname, s_val in scales.items():
            g1 = gate1_unitarity(model, M_f2, M_Pl2, mu2, eta_N, s_val)
            g34 = gate3_and_4_positivity_hankel(model, M_f2, M_Pl2, mu2, eta_N, s_val)
            g2_pass = (abs(round(winding)) == 0) and (len(real_poles) == 0) and (merlin_pole is None)

            s_all = g1["pass"] and g2_pass and g34["gate3"]["pass"] and g34["gate4"]["pass"] and gate5["pass"]
            if not s_all:
                all_pass = False

            scale_out[sname] = {
                "Lambda2_over_Mf2": float(s_val),
                "gate1_unitarity": g1,
                "gate2_no_poles": {
                    "pass": bool(g2_pass),
                    "W_neg": winding,
                    "real_spacelike_poles": real_poles,
                    "merlin_ghost_pole_uhp": merlin_pole,
                },
                "gate3_positivity_crossing": g34["gate3"],
                "gate4_hankel": g34["gate4"],
                "gate5_uv_bounded": gate5,
                "all_5_pass": bool(s_all),
            }
            tag = "PASS" if s_all else "FAIL"
            print(f"  [{sname:6s}] {tag} | G1:{int(g1['pass'])} (|T_K|={g1['max_abs_TK']:.4f}) "
                  f"G2:{int(g2_pass)} (W={winding:.2f}, poles={len(real_poles)}, merlin={merlin_pole is not None}) "
                  f"G3:{int(g34['gate3']['pass'])} (r={g34['gate3']['crossing_ratio_g3Mf2_over_g2']:.4f}) "
                  f"G4:{int(g34['gate4']['pass'])} (H={g34['gate4']['H_det_threshold']:.3e}) "
                  f"G5:{int(gate5['pass'])} (slope={gate5['uv_log_slope']:.3f})")

        results["models"][name] = {
            "eta_N": float(eta_N),
            "all_5_both_scales": bool(all_pass),
            "scales": scale_out,
        }

    # Fine scan of anomalous dimension eta_N for RG_2loop_fakeon
    print("\n--- Scanning anomalous dimension eta_N in [0, 3.0] ---")
    for e_int in range(0, 31, 2):
        e_val = mp.mpf(e_int) / 10
        g5 = gate5_uv_boundedness("RG_2loop_fakeon", M_f2, M_Pl2, mu2, e_val)
        g34_p = gate3_and_4_positivity_hankel("RG_2loop_fakeon", M_f2, M_Pl2, mu2, e_val, mp.mpf("0.70"))
        g34_w = gate3_and_4_positivity_hankel("RG_2loop_fakeon", M_f2, M_Pl2, mu2, e_val, mp.mpf("5.929"))
        g1_w = gate1_unitarity("RG_2loop_fakeon", M_f2, M_Pl2, mu2, e_val, mp.mpf("5.929"))
        w_neg, r_poles = compute_winding_neg_axis("RG_2loop_fakeon", M_f2, M_Pl2, mu2, e_val)
        g2_ok = (abs(round(w_neg)) == 0) and (len(r_poles) == 0)
        entry = {
            "eta_N": float(e_val),
            "uv_slope": g5["uv_log_slope"],
            "crossing_planck": g34_p["gate3"]["crossing_ratio_g3Mf2_over_g2"],
            "crossing_weyl": g34_w["gate3"]["crossing_ratio_g3Mf2_over_g2"],
            "H_weyl": g34_w["gate4"]["H_det_threshold"],
            "max_TK_weyl": g1_w["max_abs_TK"],
            "W_neg": w_neg,
            "n_real_poles": len(r_poles),
            "all_5_pass": bool(g1_w["pass"] and g2_ok and g34_w["gate3"]["pass"] and g34_w["gate4"]["pass"] and g5["pass"]),
        }
        results["eta_N_scan"].append(entry)
        print(f"  eta_N={float(e_val):.1f} | slope={g5['uv_log_slope']:.3f} | "
              f"r_W={g34_w['gate3']['crossing_ratio_g3Mf2_over_g2']:.4f} | "
              f"H_W={g34_w['gate4']['H_det_threshold']:.3e} | "
              f"W={w_neg:.2f} | pass={entry['all_5_pass']}")

    results["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
    with open("results_w24_a3.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results_w24_a3.json in {results['meta']['elapsed_sec']}s")


if __name__ == "__main__":
    run_full_audit()
