"""
Wave 19 Agent 4 — Task 2:
  Exact NON-FACTORIZABLE 2-loop Euclidean setting-sun (sunrise) integral:
    I_sunrise(p^2, Lambda) = int_{|k|<=Lambda} d^4k/(2pi)^4 int_{|q|<=Lambda} d^4q/(2pi)^4
                             G(k^2) G(q^2) G((p - k - q)^2)

  Exact 4D hyperspherical / Gegenbauer angular reduction to a 3D integral in (|k|, |q|, u=cos theta):
    1. Inner q-angle integral is EXACT in closed form using the 4D Chebyshev/Gegenbauer identity:
       (2/pi) int_{-1}^1 sqrt(1-v^2) / (r^2 + q^2 + m^2 - 2 r q v) dv
       = 2 / [r^2 + q^2 + m^2 + sqrt((r^2 + q^2 + m^2)^2 - 4 r^2 q^2)]
       For m=0 this reduces identically to 1 / max(r^2, q^2).
    2. Remaining 3D integral over k in [0, Lambda], q in [0, Lambda], u=cos(theta) in [-1, 1]
       (where r = sqrt(p^2 + k^2 - 2 p k u)) is evaluated with high-order Gauss-Legendre quadrature.

  Cross-validation:
    For Einstein-Hilbert G_EH(z) = 1/z at p^2 = 0, exact analytic result is:
      I_sunrise^EH(0, Lambda) = Lambda^2 / (128 * pi^4).
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from wave19_models import _build_m6_ass_kl, _build_m3_bdg_kl, eval_G


def G_bar_4d(r, q, model, sector="full"):
    """
    Exact 4D Gegenbauer angular average over the angle phi between r and q:
      G_bar(r, q) = (2/pi) int_{-1}^1 sqrt(1-v^2) G(r^2 + q^2 - 2 r q v) dv
    r, q can be arrays of arbitrary broadcastable shape.
    """
    r2, q2 = np.broadcast_arrays(r * r, q * q)
    # Massless graviton term: exact 1/max(r^2, q^2)
    out = np.zeros_like(r2, dtype=float)
    if model is None:
        return 1.0 / np.maximum(r2, q2)

    if sector in ("full", "phys_ap", "no_neg_cut", "graviton_only"):
        out = out + 1.0 / np.maximum(r2, q2)

    def kernel(m2):
        # Broadcast-safe complex/real kernel
        S = r2 + q2 + m2
        disc = S * S - 4.0 * r2 * q2
        return 2.0 / (S + np.sqrt(disc))

    if sector in ("full", "no_neg_cut", "poles_only"):
        for M2, R in model["poles"]:
            out = out + 2.0 * np.real(R * kernel(M2))

    if sector in ("full", "phys_ap", "no_neg_cut"):
        rho = model["rho_cut"] if sector == "full" else model["rho_plus"]
        w = model["w_nodes"] * rho
        s = model["s_nodes"]
        # Loop over chunks of s_nodes to keep memory small and speed high
        # Actually vectorize over last axis in batches of 32
        r2_flat = r2.ravel()
        q2_flat = q2.ravel()
        acc = np.zeros_like(r2_flat, dtype=float)
        bs = 40
        for i in range(0, len(s), bs):
            sb = s[i:i + bs][None, :]
            wb = w[i:i + bs][None, :]
            S = (r2_flat + q2_flat)[:, None] + sb
            disc = S * S - (4.0 * r2_flat * q2_flat)[:, None]
            Kb = 2.0 / (S + np.sqrt(disc))
            acc += np.sum(wb * Kb, axis=1)
        out = out + acc.reshape(out.shape)

    return out


def compute_P1_lin(Lambda2, model, sector="full", n_z=96):
    """
    Standard Euclidean 1-loop linear/tadpole proxy:
      P1_lin(Lambda) = int_{|k|<=Lambda} d^4k/(2pi)^4 G(k^2)
                     = (1 / 16 pi^2) int_0^{Lambda^2} z G(z) dz
    """
    xi, wi = leggauss(n_z)
    # Map [-1, 1] -> [0, Lambda2]
    z = 0.5 * Lambda2 * (xi + 1.0)
    wz = 0.5 * Lambda2 * wi
    val = np.sum(wz * z * eval_G(z, model, sector))
    return val / (16.0 * np.pi ** 2)


def compute_I_1loop_bubble(p2, Lambda, model, sector="full", n_k=80):
    """
    Exact 4D Euclidean 1-loop bubble integral:
      I_1loop(p^2, Lambda) = int_{|k|<=Lambda} d^4k/(2pi)^4 G(k^2) G((p-k)^2)
                           = (1 / 8 pi^2) int_0^Lambda k^3 G(k^2) G_bar(p, k) dk
    """
    p = np.sqrt(p2)
    xi, wi = leggauss(n_k)
    k = 0.5 * Lambda * (xi + 1.0)
    wk = 0.5 * Lambda * wi
    Gk = eval_G(k * k, model, sector)
    Gb = G_bar_4d(np.full_like(k, p), k, model, sector)
    return float(np.sum(wk * (k ** 3) * Gk * Gb) / (8.0 * np.pi ** 2))


def compute_I_sunrise(p2, Lambda, model, sector="full", n_k=28, n_q=28, n_u=24):
    """
    Exact NON-FACTORIZABLE 2-loop Euclidean setting-sun (sunrise) integral via
    4D hyperspherical/Gegenbauer reduction to 3D (k, q, u=cos theta):
      I_sunrise(p^2, Lambda) = (1 / (8 pi^2)^2) int_0^Lambda k^3 G(k^2) dk
                               int_0^Lambda q^3 G(q^2) dq
                               (2/pi) int_{-1}^1 sqrt(1-u^2) G_bar(r(p,k,u), q) du
    Note: u = cos(theta) uses Chebyshev-type weight sqrt(1-u^2) via theta in [0, pi]:
      (2/pi) int_0^pi sin^2(theta) f(cos theta) dtheta.
    """
    p = np.sqrt(p2)
    # Composite GL for k and q (split at p if 0 < p < Lambda to handle derivative kink at r=0)
    def make_radial_grid(L, n_tot):
        if 0.0 < p < L:
            n1 = max(12, n_tot // 2)
            n2 = max(12, n_tot - n1)
            x1, w1 = leggauss(n1)
            x2, w2 = leggauss(n2)
            k1 = 0.5 * p * (x1 + 1.0)
            wk1 = 0.5 * p * w1
            k2 = 0.5 * (L - p) * (x2 + 1.0) + p
            wk2 = 0.5 * (L - p) * w2
            return np.concatenate([k1, k2]), np.concatenate([wk1, wk2])
        x, w = leggauss(n_tot)
        return 0.5 * L * (x + 1.0), 0.5 * L * w

    k, wk = make_radial_grid(Lambda, n_k)
    q, wq = make_radial_grid(Lambda, n_q)
    # Theta grid on [0, pi] with Gauss-Legendre
    xt, wt = leggauss(n_u)
    theta = 0.5 * np.pi * (xt + 1.0)
    w_ang = (2.0 / np.pi) * 0.5 * np.pi * wt * (np.sin(theta) ** 2)
    u = np.cos(theta)

    Gk = eval_G(k * k, model, sector)
    Gq = eval_G(q * q, model, sector)
    w_k = wk * (k ** 3) * Gk
    w_q = wq * (q ** 3) * Gq

    # Integrate over k, u first to get effective G_bar(r, q) accumulated over (k, u)
    # Wait: do it per k slice to stay super fast and low memory!
    total = 0.0
    for ik in range(len(k)):
        ki = k[ik]
        r_vec = np.sqrt(np.maximum(p2 + ki * ki - 2.0 * p * ki * u, 1e-30))
        # Broadcast (n_u, n_q)
        rr = r_vec[:, None]
        qq = q[None, :]
        Gb = G_bar_4d(rr, qq, model, sector)
        # Contract over u and q
        inner_u = np.sum(w_ang[:, None] * Gb, axis=0)
        total += w_k[ik] * float(np.sum(w_q * inner_u))

    return total / ((8.0 * np.pi ** 2) ** 2)


def run_audit():
    m6 = _build_m6_ass_kl()
    m3 = _build_m3_bdg_kl()

    print("=== 2(a). EXACT ANALYTIC CROSS-VALIDATION (EH AT p^2 = 0) ===")
    for L2 in [1.0, 10.0, 40.0]:
        L = np.sqrt(L2)
        num = compute_I_sunrise(0.0, L, None, "full", n_k=24, n_q=24, n_u=16)
        ana = L2 / (128.0 * np.pi ** 4)
        print(f"  Lambda^2 = {L2:5.1f}: numeric = {num:.8e}, analytic = {ana:.8e}, "
              f"rel_err = {abs(num - ana)/ana:.3e}")
    print()

    # Convergence check for M=6 ASS at Lambda^2 = 10, p^2 = 1.0
    print("=== 2(b). QUADRATURE CONVERGENCE CHECK (M=6 ASS, p^2 = 1.0, Lambda^2 = 10.0) ===")
    for nk, nu in [(16, 12), (24, 18), (32, 24)]:
        val = compute_I_sunrise(1.0, np.sqrt(10.0), m6, "full", n_k=nk, n_q=nk, n_u=nu)
        print(f"  (n_k=n_q={nk:2d}, n_u={nu:2d}): I_sunrise = {val:.8e}")
    print()

    # Main comparison across Lambda^2 in {0.1, 1.0, 5.0, 10.0, 40.0} at p^2 = 1.0
    cutoffs = [0.1, 1.0, 5.0, 10.0, 40.0]
    models = [
        ("EH", None, "full"),
        ("M=3 BDG", m3, "full"),
        ("M=6 ASS (full)", m6, "full"),
        ("M=6 ASS (AP phys)", m6, "phys_ap"),
    ]

    p2_main = 1.0
    print(f"=== 2(c). NON-FACTORIZABLE 2-LOOP SUNRISE VS (P1_lin)^2 AT p^2 = {p2_main:.1f} ===")
    results = {}
    for name, mdl, sec in models:
        print(f"\n  --- {name} ---")
        print(f"  {'L^2':>5s} | {'I_sunrise':>12s} | {'P1_lin':>12s} | {'(P1_lin)^2':>12s} | "
              f"{'I_sun/P1^2':>10s} | {'I_1loop':>12s} | {'I_sun/I_EH':>10s}")
        print("  " + "-" * 90)
        for L2 in cutoffs:
            L = np.sqrt(L2)
            I_sun = compute_I_sunrise(p2_main, L, mdl, sec, n_k=24, n_q=24, n_u=18)
            P1 = compute_P1_lin(L2, mdl, sec)
            I_1l = compute_I_1loop_bubble(p2_main, L, mdl, sec)
            results[(name, L2)] = (I_sun, P1, I_1l)
            I_eh = results[("EH", L2)][0]
            ratio_nf = I_sun / (P1 * P1)
            ratio_eh = I_sun / I_eh
            print(f"  {L2:5.1f} | {I_sun:12.5e} | {P1:12.5e} | {P1*P1:12.5e} | "
                  f"{ratio_nf:10.4f} | {I_1l:12.5e} | {ratio_eh:10.4f}")

    # UV asymptotic scaling check: compare M=6 ASS / EH to (1/g_6(inf))^3 = 0.1531^3 = 0.003589
    print("\n=== 2(d). NON-FACTORIZABILITY & UV PLATEAU SCALING ===")
    uv3_6 = (0.1531) ** 3
    uv3_3 = (0.3500) ** 3
    print(f"  Asymptotic (1/g_6(inf))^3 = {uv3_6:.6e},  (1/g_3(inf))^3 = {uv3_3:.6e}")
    print(f"  Asymptotic (1/g_6(inf))^2 = {0.1531**2:.6e}  (what factorized (P1_lin)^2 predicts!)")
    print(f"  Ratio M=6 ASS / EH at L^2=40.0: "
          f"I_sunrise = {results[('M=6 ASS (full)', 40.0)][0] / results[('EH', 40.0)][0]:.5f}, "
          f"(P1_lin)^2 = {(results[('M=6 ASS (full)', 40.0)][1] / results[('EH', 40.0)][1])**2:.5f}")
    # Also check external momentum sensitivity at Lambda^2 = 10.0
    print("\n=== 2(e). EXTERNAL MOMENTUM p^2 SENSITIVITY AT Lambda^2 = 10.0 (M=6 ASS full vs EH) ===")
    for p2 in [0.0, 0.25, 1.0, 4.0, 10.0]:
        I6 = compute_I_sunrise(p2, np.sqrt(10.0), m6, "full", n_k=24, n_q=24, n_u=18)
        Ie = compute_I_sunrise(p2, np.sqrt(10.0), None, "full", n_k=24, n_q=24, n_u=18)
        print(f"  p^2 = {p2:5.2f}: I_6 = {I6:.5e}, I_EH = {Ie:.5e}, I_6/I_EH = {I6/Ie:.5f}")


if __name__ == "__main__":
    run_audit()
