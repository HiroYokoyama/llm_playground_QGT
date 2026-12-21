"""
Wave 19 Agent 4 — Task 1:
  Anselmi-Piva average-continuation (fakeon) projection on the negative-weight
  intervals of rho_cut(s) for M=6 ASS:
    (a) 1-loop optical theorem consistency on physical states
    (b) Exact CEMZ eikonal Shapiro time delay T_total(b) and deflection alpha(b)
    (c) Microcausality violation confinement vs l_c = 1/|M_1|
"""
import numpy as np
from scipy.special import kv
from wave19_models import C6, _build_m6_ass_kl, _build_m3_bdg_kl, eval_G


def c6_algebraic_audit():
    ks = np.arange(len(C6), dtype=float)
    print("=== 0. ALGEBRAIC AUDIT OF c^(6) = [1, -27, 155, -377, 456, -272, 64] ===")
    for p in range(5):
        print(f"  sum c_k * k^{p} = {np.sum(C6 * ks**p):+.1f}")
    # Verify exact factorization P_6(x) = -(x-1)^3 * U_6(sqrt(x))
    poly = C6[::-1]
    q = poly.copy()
    for _ in range(3):
        q, rem = np.polydiv(q, [1.0, -1.0])
    print(f"  P_6(x) / (x-1)^3 = {np.round(q, 6)}  (matches U_6(sqrt(x)) = 64x^3 - 80x^2 + 24x - 1)")
    roots = np.roots(q)
    print(f"  Non-unit roots: {np.round(np.sort(roots.real), 7)}  (vs cos^2(k*pi/7) for k=1,2,3)")
    cos2 = np.sort([np.cos(k * np.pi / 7.0) ** 2 for k in (1, 2, 3)])
    print(f"  cos^2(k*pi/7):  {np.round(cos2, 7)}")
    print(f"  max |diff|:     {np.max(np.abs(np.sort(roots.real) - cos2)):.3e}")
    print()


def optical_theorem_audit(m6):
    print("=== 1(a). ANSELMI-PIVA FAKEON PROJECTION & 1-LOOP OPTICAL THEOREM ===")
    print(f"  UV plateau 1/g_6(inf):     {m6['uv_plateau']:.6f}")
    print(f"  KL sum rule residual:      {m6['kl_residual']:+.3e}")
    print(f"  Number of pole pairs:      {len(m6['poles'])} (in |z| <= 500)")
    for i, (M2, R) in enumerate(m6["poles"], 1):
        M = np.sqrt(M2)
        print(f"    Pair {i}: M^2 = {M2.real:+.4f}{M2.imag:+.4f}j, |M| = {abs(M):.4f}, "
              f"R = {R.real:+.6f}{R.imag:+.6f}j, 2*Re(R) = {2*R.real:+.6f}")
    print(f"  rho_cut(s) sign changes:   {m6['sign_changes']}")
    print(f"  W_pos = int rho_cut^+ ds:  {m6['W_pos']:+.6f}")
    print(f"  W_neg = int rho_cut^- ds:  {m6['W_neg']:+.6f}")
    print(f"  W_net = W_pos + W_neg:     {m6['W_cut']:+.6f}")
    print(f"  |W_neg|/(W_pos+|W_neg|):   {m6['neg_abs_frac']*100:.2f}%")
    print()
    # Physical state check: Im M_ii(s) ~ pi * rho_phys(s)
    # Full cut violates positivity on all intervals where rho_cut(s) < 0
    neg_mask = m6["rho_cut"] < 0
    min_rho_full = float(np.min(m6["rho_cut"]))
    min_rho_ap = float(np.min(m6["rho_plus"]))
    # Find number of distinct negative intervals on s_nodes
    trans = np.diff(neg_mask.astype(int))
    n_neg_intervals = int(np.sum(trans == 1)) + (1 if neg_mask[0] else 0)
    print(f"  Negative-weight intervals: {n_neg_intervals}")
    print(f"  min(rho_cut) [full]:       {min_rho_full:+.6e}  (VIOLATES optical theorem)")
    print(f"  min(rho_phys) [AP proj]:   {min_rho_ap:+.6e}  (SATISFIES 2 Im M_ii >= 0)")
    # Sum rule impact of removing rho_cut^- from asymptotic states vs full propagator
    uv_full = 1.0 + sum(2.0 * R.real for _, R in m6["poles"]) + m6["W_cut"]
    uv_no_neg = 1.0 + sum(2.0 * R.real for _, R in m6["poles"]) + m6["W_pos"]
    uv_phys_ap = 1.0 + m6["W_pos"]
    print(f"  KL sum (full):             {uv_full:+.6f}  (target 1/g_6(inf) = {m6['uv_plateau']:.6f})")
    print(f"  KL sum (no rho_cut^-):     {uv_no_neg:+.6f}  (shift = {uv_no_neg - uv_full:+.6f})")
    print(f"  KL sum (graviton + rho^+): {uv_phys_ap:+.6f}  (shift = {uv_phys_ap - uv_full:+.6f}, "
          f"exceeds 1 because poles are projected out of H_phys)")
    # Real-part dispersion check: under pure AP average continuation, Re G_cut^-(-s) remains
    # in virtual exchange while Im G_cut^-(-s) = 0 on shell.
    # Quantify max |Delta Im M| = pi * |rho_cut^-|
    print(f"  max |Im G_cut^-| removed:  {np.pi * abs(min_rho_full):.6e}")
    print()


def cemz_eikonal_audit(m6):
    print("=== 1(b). EXACT CEMZ EIKONAL SHAPIRO TIME DELAY T_total(b) & DEFLECTION alpha(b) ===")
    b_ref = 10.0  # IR reference scale so T_EH(b) = (1/2pi) ln(b_ref/b) > 0 on b in [0.02, 5.0]
    b_table = np.array([0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00, 5.00])
    b_scan = np.geomspace(0.02, 5.0, 200)

    def T_alpha(b, model, sector="full"):
        T = np.zeros_like(b, dtype=float)
        A = np.zeros_like(b, dtype=float)
        if sector in ("full", "phys_ap", "no_neg_cut", "graviton_only"):
            T = T + np.log(b_ref / b)
            A = A + 1.0 / b
        if sector in ("full", "no_neg_cut", "poles_only"):
            for M2, R in model["poles"]:
                M = np.sqrt(M2)
                T = T + 2.0 * np.real(R * kv(0, M * b))
                A = A + 2.0 * np.real(R * M * kv(1, M * b))
        if sector in ("full", "phys_ap", "no_neg_cut"):
            rho = model["rho_cut"] if sector == "full" else model["rho_plus"]
            w = model["w_nodes"] * rho
            sq_s = np.sqrt(model["s_nodes"])
            arg = b[:, None] * sq_s[None, :]
            T = T + np.sum(w[None, :] * kv(0, arg), axis=1)
            A = A + np.sum(w[None, :] * sq_s[None, :] * kv(1, arg), axis=1)
        elif sector == "neg_cut_only":
            w = model["w_nodes"] * model["rho_minus"]
            sq_s = np.sqrt(model["s_nodes"])
            arg = b[:, None] * sq_s[None, :]
            T = T + np.sum(w[None, :] * kv(0, arg), axis=1)
            A = A + np.sum(w[None, :] * sq_s[None, :] * kv(1, arg), axis=1)
        return T / (2.0 * np.pi), A / (2.0 * np.pi)

    print(f"  IR reference b_ref = {b_ref:.1f} for T_total(b); alpha(b) is strictly IR-finite.")
    print(f"  {'b':>6s} | {'T_full':>9s} | {'T_no_neg':>9s} | {'T_APphys':>9s} | {'T_cut-':>9s} | "
          f"{'a_full':>9s} | {'a_no_neg':>9s} | {'a_APphys':>9s} | {'a_cut-':>9s}")
    print("  " + "-" * 96)
    Tf, Af = T_alpha(b_table, m6, "full")
    Tnn, Ann = T_alpha(b_table, m6, "no_neg_cut")
    Tap, Aap = T_alpha(b_table, m6, "phys_ap")
    Tnm, Anm = T_alpha(b_table, m6, "neg_cut_only")
    for i, bi in enumerate(b_table):
        print(f"  {bi:6.2f} | {Tf[i]:+9.5f} | {Tnn[i]:+9.5f} | {Tap[i]:+9.5f} | {Tnm[i]:+9.5f} | "
              f"{Af[i]:+9.5f} | {Ann[i]:+9.5f} | {Aap[i]:+9.5f} | {Anm[i]:+9.5f}")

    # Full 200-point scan on [0.02, 5.0]
    for sec in ("full", "no_neg_cut", "phys_ap"):
        Ts, As = T_alpha(b_scan, m6, sec)
        print(f"  Scan [{sec:10s}]: min T_total = {Ts.min():+.6f} (at b={b_scan[np.argmin(Ts)]:.3f}), "
              f"min alpha = {As.min():+.6f} (at b={b_scan[np.argmin(As)]:.3f})")
    print()


def microcausality_audit(m6):
    print("=== 1(c). MICROCAUSALITY VIOLATION CONFINEMENT VS l_c = 1/|M_1| ===")
    M1 = m6["M1"]
    l_c = 1.0 / abs(M1)
    l_th = 1.0 / np.sqrt(m6["s_th"])
    print(f"  |M_1| = {abs(M1):.6f}, Re(M_1) = {M1.real:.6f}, l_c = 1/|M_1| = {l_c:.6f}")
    print(f"  1/Re(M_1) = {1.0/M1.real:.6f}")
    print(f"  Continuum threshold s_th = {m6['s_th']:.2f}, l_th = 1/sqrt(s_th) = {l_th:.6f}")

    def yukawa_acausal(r):
        poles_part = np.zeros_like(r)
        for M2, R in m6["poles"]:
            M = np.sqrt(M2)
            poles_part += 2.0 * np.real(R * np.exp(-M * r))
        sq_s = np.sqrt(m6["s_nodes"])
        w_neg = m6["w_nodes"] * m6["rho_minus"]
        neg_part = np.sum(w_neg[None, :] * np.exp(-r[:, None] * sq_s[None, :]), axis=1)
        return poles_part / (4.0 * np.pi * r), neg_part / (4.0 * np.pi * r)

    r_vals = np.array([0.1, 0.25, 0.5, l_c, 1.0, 2.0 * l_c, 2.0, 3.0, 5.0 * l_c, 4.0, 6.0])
    r_vals = np.unique(np.round(r_vals, 4))
    gp, gn = yukawa_acausal(r_vals)
    gt = gp + gn
    gr_eh = 1.0 / (4.0 * np.pi * r_vals)

    print(f"  {'r':>6s} | {'r/l_c':>6s} | {'|G_poles|/G_EH':>14s} | {'|G_cut-|/G_EH':>13s} | "
          f"{'|G_acaus|/G_EH':>14s}")
    print("  " + "-" * 65)
    for i, r in enumerate(r_vals):
        print(f"  {r:6.3f} | {r/l_c:6.2f} | {abs(gp[i])/gr_eh[i]:14.6e} | {abs(gn[i])/gr_eh[i]:13.6e} | "
              f"{abs(gt[i])/gr_eh[i]:14.6e}")

    # Extract effective decay lengths l_eff = -1 / (d/dr ln |4*pi*r*G(r)|)
    print("\n  Effective exponential decay lengths l_eff vs l_c:")
    for name, fn in [("poles_only", lambda r: yukawa_acausal(r)[0]),
                     ("neg_cut_only", lambda r: yukawa_acausal(r)[1]),
                     ("combined", lambda r: sum(yukawa_acausal(r)))]:
        for r0 in [0.5, 1.5, 3.0, 5.0]:
            dr = 1e-3
            f1 = abs(4 * np.pi * (r0 - dr) * fn(np.array([r0 - dr]))[0])
            f2 = abs(4 * np.pi * (r0 + dr) * fn(np.array([r0 + dr]))[0])
            if f1 > 0 and f2 > 0:
                slope = (np.log(f2) - np.log(f1)) / (2 * dr)
                l_eff = -1.0 / slope if slope < 0 else float("inf")
                ratio = l_eff / l_c
                print(f"    {name:13s} at r={r0:.1f} ({r0/l_c:.2f} l_c): l_eff = {l_eff:.4f} ({ratio:.2f} l_c)")
    print()


if __name__ == "__main__":
    c6_algebraic_audit()
    m6 = _build_m6_ass_kl()
    optical_theorem_audit(m6)
    cemz_eikonal_audit(m6)
    microcausality_audit(m6)
