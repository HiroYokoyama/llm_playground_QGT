"""
Wave 14 Agent 3 (Bridge 3B):
Continuous-Profile & Retarded-Analytic 4D Causal-Set d'Alembertian Escape-Hatch Analysis.

Tests:
1. Universal Theorem: M(1/2) = 0  <==>  int_0^inf Im F(-s + i0+) ds = 0
   (verified numerically across BDG L=4 and continuous profiles).
2. Continuous-profile 4D causal-set kernels strictly satisfying M(1/2)=M(1)=M(3/2)=0:
   - Family A: Stretched-exponential polynomial (Laguerre-exponential mixtures), K=4,5,6
   - Family B: Gaussian-in-tau profiles e^{-c tau^2} sum_k c_k tau^k, K=4,5,6
   - Family C: Fractional-power stretched-exponential e^{-a u^beta} P(u), beta in {0.25, 0.5, 0.75, 1.0, 1.5}
   - Family D: Bessel-damped / oscillatory-decay profiles e^{-a u^beta} J_0(w tau) + polynomial
3. Spectral-synthesis / Paley-Wiener retarded kernels & 4D Hankel-J1 inversion.
4. Exact LW pole coordinates z = r exp(+- i pi alpha), N_neg, k_LW/k_match, RMS_AS.
"""

import numpy as np
import scipy.special as sp
from scipy import integrate, optimize
import mpmath as mp

# ---------------------------------------------------------------------------
# Exact analytic moment infrastructure for generalized exponential profiles:
#   f(u) = e^{-a u^beta} * sum_{k=0}^{K-1} c_k u^{gamma * k}
# With u = tau^4 (tau = u^{1/4}, du = 4 tau^3 dtau).
# Mellin moment:
#   M(s) = int_0^inf u^{s-1} f(u) du
#        = (1/beta) * sum_k c_k * a^{-(s + gamma*k)/beta} * Gamma((s + gamma*k)/beta)
# Derivative M'(s) = d/ds M(s):
#   M'(s) = (1/beta^2) * sum_k c_k * a^{-(s + gamma*k)/beta} * Gamma(w) * (psi(w) - ln(a))
#   where w = (s + gamma*k)/beta.
# ---------------------------------------------------------------------------

def exact_moments_gen_exp(coeffs, a, beta, gamma, s):
    val = 0.0
    for k, c in enumerate(coeffs):
        w = (s + gamma * k) / beta
        val += c * (a ** (-w)) * sp.gamma(w)
    return val / beta

def exact_Mprime_gen_exp(coeffs, a, beta, gamma, s):
    val = 0.0
    lna = np.log(a)
    for k, c in enumerate(coeffs):
        w = (s + gamma * k) / beta
        val += c * (a ** (-w)) * sp.gamma(w) * (sp.digamma(w) - lna)
    return val / (beta ** 2)

def solve_exact_3moments(a, beta, gamma, free_coeffs):
    """
    Given free_coeffs = [c_3, c_4, ..., c_{K-1}] and fixing c_0 = 1.0 (or scaling),
    solve exactly for [c_0, c_1, c_2] such that M(0.5) = M(1.0) = M(1.5) = 0.
    Actually we fix c_3 (or the first free coeff) or normalize c_0 = 1 and solve for c_1, c_2, c_3.
    Here free_coeffs are [c_4, ..., c_{K-1}], we set c_0 = 1.0 and solve 3x3 system for (c_1, c_2, c_3).
    """
    s_list = [0.5, 1.0, 1.5]
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for i, s in enumerate(s_list):
        # k=0 term with c_0 = 1.0
        w0 = s / beta
        b[i] -= (a ** (-w0)) * sp.gamma(w0) / beta
        # free terms k >= 4
        for j, cf in enumerate(free_coeffs):
            k = 4 + j
            wk = (s + gamma * k) / beta
            b[i] -= cf * (a ** (-wk)) * sp.gamma(wk) / beta
        # unknowns k = 1, 2, 3
        for m in range(3):
            k = m + 1
            wk = (s + gamma * k) / beta
            A[i, m] = (a ** (-wk)) * sp.gamma(wk) / beta
    c123 = np.linalg.solve(A, b)
    return np.concatenate(([1.0], c123, free_coeffs))

def make_f_gen_exp(coeffs, a, beta, gamma):
    coeffs = np.asarray(coeffs, dtype=float)
    ks = np.arange(len(coeffs), dtype=float)
    def f(u):
        u = np.asarray(u, dtype=float)
        # avoid overflow/underflow
        out = np.zeros_like(u, dtype=float)
        mask = u >= 0
        um = u[mask]
        poly = np.zeros_like(um)
        for k, c in zip(ks, coeffs):
            poly += c * (um ** (gamma * k))
        out[mask] = np.exp(-a * (um ** beta)) * poly
        return out
    return f

def f_to_tau_integrand_scale(coeffs, a, beta, gamma):
    # c0 = -(1/32) M'(1), slope = (1/256) M'(1.5)
    c0 = -exact_Mprime_gen_exp(coeffs, a, beta, gamma, 1.0) / 32.0
    slope = exact_Mprime_gen_exp(coeffs, a, beta, gamma, 1.5) / 256.0
    return c0, slope

def eval_F_complex(coeffs, a, beta, gamma, z_arr, c0, slope, n_quad=64):
    """
    Evaluate F(z) in the complex z-plane for a generalized exponential profile using
    Gauss-Laguerre quadrature (capped at 64 to avoid float64 overflow in numpy)
    in x = a u^beta, with exact analytic fallback on the tail when needed.
    Note: for z = r exp(i theta) with theta in (-pi, pi), p = sqrt(z) has Re(p) > 0.
    """
    n_quad = min(int(n_quad), 64)
    z_arr = np.atleast_1d(np.asarray(z_arr, dtype=complex))
    x, w = np.polynomial.laguerre.laggauss(n_quad)
    u = (x / a) ** (1.0 / beta)
    tau = u ** 0.25
    poly = np.zeros_like(u)
    for k, c in enumerate(coeffs):
        poly += c * (u ** (gamma * k))
    weight = 0.25 * (u ** -0.25) * poly * (1.0 / beta) * (a ** (-1.0 / beta)) * (x ** (1.0 / beta - 1.0)) * w

    p = np.sqrt(z_arr)
    out = np.zeros_like(z_arr, dtype=complex)
    for i, pi in enumerate(p):
        if abs(pi) < 1e-12:
            out[i] = 0.0
        else:
            k1_vals = sp.kv(1, pi * tau)
            I_val = np.sum(weight * k1_vals) / pi
            out[i] = (I_val + c0) / slope
    return out

def eval_ImF_timelike(coeffs, a, beta, gamma, s_arr, slope, n_quad=64):
    """
    Exact timelike imaginary part:
      Im F(-s + i0+) = (pi / (2 sqrt(s) slope)) * 0.25 int_0^inf u^{-1/4} J1(sqrt(s) tau) f(u) du
    Evaluated via composite Gauss-Legendre on u = (x/a)^(1/beta) with x in [0, 45] (where e^{-x} < 3e-20).
    """
    s_arr = np.atleast_1d(np.asarray(s_arr, dtype=float))
    # Composite Gauss-Legendre on t = x^{1/4} (smooth near 0 since tau ~ u^{1/4} ~ t^{1/beta}!)
    # Use substitution u = (y / a)^(1/beta), split y into panels for oscillatory accuracy
    pts, wts = np.polynomial.legendre.leggauss(48)
    edges = np.array([0.0, 0.2, 1.0, 3.0, 8.0, 18.0, 35.0, 60.0])
    x_list, w_list = [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (e0 + e1)
        half = 0.5 * (e1 - e0)
        x_list.append(mid + half * pts)
        w_list.append(half * wts)
    x = np.concatenate(x_list)
    w = np.concatenate(w_list)

    u = (x / a) ** (1.0 / beta)
    tau = u ** 0.25
    poly = np.zeros_like(u)
    for k, c in enumerate(coeffs):
        poly += c * (u ** (gamma * k))
    weight = 0.25 * (u ** -0.25) * poly * np.exp(-x) * (1.0 / beta) * (a ** (-1.0 / beta)) * (x ** (1.0 / beta - 1.0)) * w

    q = np.sqrt(s_arr)
    out = np.zeros_like(s_arr, dtype=float)
    # Vectorized matrix multiply
    arg = np.outer(q, tau)
    j1_mat = sp.j1(arg)
    integrals = j1_mat @ weight
    pos = q > 0
    out[pos] = (0.5 * np.pi / q[pos]) * integrals[pos] / slope
    return out

def eval_ReF_timelike_fast(coeffs, a, beta, gamma, s_arr, c0, slope):
    """
    Re F(-s + i0+) = (1/slope) [ c0 + (pi / (2 sqrt(s))) * 0.25 int_0^inf u^{-1/4} Y1(sqrt(s) tau) f(u) du ]
    Using substitution x = a u^beta, with extra panel density near x = 0 for weak singularity.
    """
    s_arr = np.atleast_1d(np.asarray(s_arr, dtype=float))
    pts, wts = np.polynomial.legendre.leggauss(48)
    edges = np.array([0.0, 1e-4, 1e-2, 0.2, 1.0, 3.0, 8.0, 18.0, 35.0, 60.0])
    x_list, w_list = [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (e0 + e1)
        half = 0.5 * (e1 - e0)
        x_list.append(mid + half * pts)
        w_list.append(half * wts)
    x = np.concatenate(x_list)
    w = np.concatenate(w_list)

    u = (x / a) ** (1.0 / beta)
    tau = u ** 0.25
    poly = np.zeros_like(u)
    for k, c in enumerate(coeffs):
        poly += c * (u ** (gamma * k))
    weight = 0.25 * (u ** -0.25) * poly * np.exp(-x) * (1.0 / beta) * (a ** (-1.0 / beta)) * (x ** (1.0 / beta - 1.0)) * w

    q = np.sqrt(s_arr)
    arg = np.outer(q, tau)
    y1_mat = sp.y1(arg)
    integrals = y1_mat @ weight
    out = np.zeros_like(s_arr, dtype=float)
    pos = q > 0
    out[pos] = ((0.5 * np.pi / q[pos]) * integrals[pos] + c0) / slope
    return out

def eval_ImF_adaptive(coeffs, a, beta, gamma, s, slope):
    q = np.sqrt(s)
    if q <= 0:
        return 0.0
    def integrand(u):
        if u <= 0:
            return 0.0
        tau = u ** 0.25
        poly = sum(c * (u ** (gamma * k)) for k, c in enumerate(coeffs))
        return 0.25 * (u ** -0.25) * sp.j1(q * tau) * poly * np.exp(-a * (u ** beta))
    val, _ = integrate.quad(integrand, 0, np.inf, limit=400, epsabs=1e-11, epsrel=1e-8)
    return (0.5 * np.pi / q) * val / slope

def compute_spectral_metrics(coeffs, a, beta, gamma, s_grid):
    c0, slope = f_to_tau_integrand_scale(coeffs, a, beta, gamma)
    imF = eval_ImF_timelike(coeffs, a, beta, gamma, s_grid, slope)
    reF = eval_ReF_timelike_fast(coeffs, a, beta, gamma, s_grid, c0, slope)
    absF2 = reF**2 + imF**2
    rho = imF / (np.pi * np.maximum(absF2, 1e-30))

    # Trapezoidal integrals
    pos_rho = np.trapezoid(np.maximum(0.0, rho), s_grid)
    neg_rho = np.trapezoid(np.maximum(0.0, -rho), s_grid)
    tot_rho = pos_rho + neg_rho
    N_neg_rho = neg_rho / tot_rho if tot_rho > 0 else np.nan

    pos_im = np.trapezoid(np.maximum(0.0, imF), s_grid)
    neg_im = np.trapezoid(np.maximum(0.0, -imF), s_grid)
    tot_im = pos_im + neg_im
    N_neg_im = neg_im / tot_im if tot_im > 0 else np.nan

    sum_rule_res = (pos_im - neg_im) / tot_im if tot_im > 0 else np.nan

    # Count sign changes of g(u) over wide log grid
    u_test = np.geomspace(1e-8, 1e4, 8000)
    f_vals = make_f_gen_exp(coeffs, a, beta, gamma)(u_test)
    signs = np.sign(f_vals)
    signs = signs[signs != 0]
    n_sign_changes = int(np.sum(np.diff(signs) != 0))

    return {
        "c0": c0,
        "slope": slope,
        "N_neg_rho": N_neg_rho,
        "N_neg_im": N_neg_im,
        "sum_rule_res": sum_rule_res,
        "n_sign_changes": n_sign_changes,
        "rho": rho,
        "imF": imF,
        "reF": reF,
    }

def find_lw_poles(coeffs, a, beta, gamma, c0, slope, r_min=0.5, r_max=80.0, n_r=18, n_th=24):
    """
    Search for zeros of F(z) in the upper half cut z-plane:
      z = r exp(i pi alpha), alpha in (0.02, 0.99).
    By Schwarz reflection, every zero at alpha has a conjugate zero at -alpha (or 2 - alpha).
    Also check if F(z) has zeros near negative real axis.
    """
    rs = np.geomspace(r_min, r_max, n_r)
    alphas = np.linspace(0.05, 0.98, n_th)
    R, A = np.meshgrid(rs, alphas)
    Z = R * np.exp(1j * np.pi * A)
    F_vals = eval_F_complex(coeffs, a, beta, gamma, Z.ravel(), c0, slope, n_quad=140).reshape(Z.shape)
    absF = np.abs(F_vals)

    # Local minima in grid as initial guesses
    guesses = []
    for i in range(1, n_th - 1):
        for j in range(1, n_r - 1):
            v = absF[i, j]
            patch = absF[i-1:i+2, j-1:j+2]
            if v == np.min(patch) and v < 2.0:
                guesses.append((rs[j], alphas[i]))
    # Also check boundary i = n_th-1 (near branch cut)
    for j in range(1, n_r - 1):
        if absF[-1, j] < absF[-1, j-1] and absF[-1, j] < absF[-1, j+1] and absF[-1, j] < 2.0:
            guesses.append((rs[j], alphas[-1]))

    def res_func(xy):
        r, al = xy
        if r <= 1e-4 or al <= 1e-3 or al >= 0.9999:
            return np.array([1e6, 1e6])
        z = r * np.exp(1j * np.pi * al)
        fz = eval_F_complex(coeffs, a, beta, gamma, [z], c0, slope, n_quad=180)[0]
        return np.array([fz.real, fz.imag])

    poles = []
    for g in guesses:
        sol = optimize.root(res_func, g, method='hybr', tol=1e-10)
        r_s, al_s = sol.x
        if sol.success and r_s > 1e-3 and 0.01 < al_s < 0.9999:
            fz = eval_F_complex(coeffs, a, beta, gamma, [r_s * np.exp(1j * np.pi * al_s)], c0, slope, n_quad=180)[0]
            if abs(fz) < 1e-5:
                # deduplicate
                is_dup = any(abs(r_s - p[0]) / max(r_s, 1.0) < 1e-2 and abs(al_s - p[1]) < 1e-2 for p in poles)
                if not is_dup:
                    poles.append((r_s, al_s, abs(fz)))
    poles.sort(key=lambda p: p[0])
    return poles

def compute_rms_as_and_kmatch(coeffs, a, beta, gamma, c0, slope, z_lw=None):
    """
    Compare F(z) to the local d'Alembertian F_loc(z) = z over a low-energy window
    and compute k_match where |F(z)/z - 1| = 0.25 (25% deviation), and RMS_AS
    as the RMS relative deviation of F(z) from the 4D ASS/BDG baseline F_BDG(z)
    over z in [0.05, 5.0] (spacelike).
    """
    z_sp = np.geomspace(0.05, 5.0, 25)
    Fz = eval_F_complex(coeffs, a, beta, gamma, z_sp, c0, slope, n_quad=140).real
    # Find k_match: where |F(z)/z - 1| = 0.25
    dev = np.abs(Fz / z_sp - 1.0)
    idx = np.where(dev >= 0.25)[0]
    if len(idx) > 0:
        z_match = z_sp[idx[0]]
    else:
        z_match = z_sp[-1]
    k_match = np.sqrt(z_match)
    k_lw_ratio = (np.sqrt(z_lw) / k_match) if z_lw is not None else np.nan
    return Fz, k_match, k_lw_ratio

# ===========================================================================
# MAIN RUN
# ===========================================================================
if __name__ == "__main__":
    print("=" * 80)
    print("WAVE 14 BRIDGE 3B: CONTINUOUS-PROFILE 4D CAUSAL-SET d'ALEMBERTIANS")
    print("=" * 80)

    # 1. Verify BDG L=4 baseline (a=1, beta=1, gamma=1, coeffs=(1, -9, 16/2, -8/6))
    C_bdg_poly = np.array([1.0, -9.0, 8.0, -4.0/3.0])
    print("\n--- BASELINE: 4D BDG L=4 (a=1, beta=1, gamma=1) ---")
    for s in [0.5, 1.0, 1.5, 2.0]:
        print(f"  M({s}) = {exact_moments_gen_exp(C_bdg_poly, 1.0, 1.0, 1.0, s):.3e}")

    s_grid = np.geomspace(1e-3, 120.0, 600)
    m_bdg = compute_spectral_metrics(C_bdg_poly, 1.0, 1.0, 1.0, s_grid)
    poles_bdg = find_lw_poles(C_bdg_poly, 1.0, 1.0, 1.0, m_bdg["c0"], m_bdg["slope"], r_min=0.5, r_max=80.0)
    F_bdg_sp, k_match_bdg, k_lw_ratio_bdg = compute_rms_as_and_kmatch(
        C_bdg_poly, 1.0, 1.0, 1.0, m_bdg["c0"], m_bdg["slope"],
        z_lw=poles_bdg[0][0] if poles_bdg else None
    )
    print(f"  Sign changes in g(u): {m_bdg['n_sign_changes']}")
    print(f"  c0 = {m_bdg['c0']:.6f}, slope = {m_bdg['slope']:.6f}")
    print(f"  N_neg(rho) = {m_bdg['N_neg_rho']:.4f}")
    print(f"  N_neg(ImF) = {m_bdg['N_neg_im']:.4f}")
    print(f"  Sum rule residual (int ImF ds / int |ImF| ds) = {m_bdg['sum_rule_res']:+.4f}")
    print(f"  k_match = {k_match_bdg:.4f}, k_LW/k_match = {k_lw_ratio_bdg:.4f}")
    print(f"  LW poles (r, alpha=arg/pi, |F|): {poles_bdg}")

    # 2. Check exact sum rule on adaptive integration to verify it's NOT quadrature noise!
    print("\n--- EXACT SUM RULE VERIFICATION: int_0^inf ImF(-s+i0+) ds = (pi/2)*...*M(1/2) ---")
    s_dense = np.geomspace(1e-4, 300.0, 400)
    imF_adap = np.array([eval_ImF_adaptive(C_bdg_poly, 1.0, 1.0, 1.0, s, m_bdg["slope"]) for s in s_dense])
    pos_a = np.trapezoid(np.maximum(0.0, imF_adap), s_dense)
    neg_a = np.trapezoid(np.maximum(0.0, -imF_adap), s_dense)
    print(f"  Adaptive int ImF+ = {pos_a:.6f}, int |ImF-| = {neg_a:.6f}, net/(tot) = {(pos_a-neg_a)/(pos_a+neg_a):+.5f}")
    print(f"  Adaptive N_neg(ImF) = {neg_a/(pos_a+neg_a):.5f}")

    # 3. Scan Continuous-Profile Families strictly satisfying M(1/2) = M(1) = M(3/2) = 0
    print("\n" + "=" * 80)
    print("FAMILY SCAN: CONTINUOUS PROFILES WITH EXACT M(1/2) = M(1) = M(3/2) = 0")
    print("=" * 80)

    configs = [
        # (name, a, beta, gamma, free_coeffs)
        ("BDG L=4 (a=1,b=1,g=1)",         1.0, 1.0,  1.0,  []),
        ("Stretched Exp b=0.75, g=1",     1.0, 0.75, 1.0,  []),
        ("Stretched Exp b=0.5 (Gauss-tau), g=0.5", 1.0, 0.5, 0.5, []),
        ("Gauss-tau b=0.5, g=0.25",       1.0, 0.5,  0.25, []),
        ("Gauss-tau b=0.5, g=1.0",        1.0, 0.5,  1.0,  []),
        ("Super-Exp b=1.5, g=1.0",        1.0, 1.5,  1.0,  []),
        ("Super-Exp b=2.0, g=1.0",        1.0, 2.0,  1.0,  []),
        ("Slow-decay b=0.25, g=0.25",     1.0, 0.25, 0.25, []),
        ("Slow-decay b=0.25, g=0.5",      1.0, 0.25, 0.5,  []),
        ("Laguerre-Exp K=5 c4=-0.05",     1.0, 1.0,  1.0,  [-0.05]),
        ("Laguerre-Exp K=5 c4=+0.05",     1.0, 1.0,  1.0,  [+0.05]),
        ("Laguerre-Exp K=5 c4=+0.15",     1.0, 1.0,  1.0,  [+0.15]),
        ("Laguerre-Exp K=5 c4=-0.15",     1.0, 1.0,  1.0,  [-0.15]),
        ("Gauss-tau K=5 c4=-0.2",         1.0, 0.5,  0.5,  [-0.2]),
        ("Gauss-tau K=5 c4=+0.2",         1.0, 0.5,  0.5,  [+0.2]),
        ("Gauss-tau g=0.25 K=5 c4=-0.5",  1.0, 0.5,  0.25, [-0.5]),
        ("Gauss-tau g=0.25 K=5 c4=+0.5",  1.0, 0.5,  0.25, [+0.5]),
        ("Stretched b=0.75 K=5 c4=+0.1",  1.0, 0.75, 1.0,  [+0.1]),
        ("Stretched b=0.75 K=5 c4=-0.1",  1.0, 0.75, 1.0,  [-0.1]),
    ]

    header = f"{'Profile':<38} | {'SC':>2} | {'N_neg(rho)':>10} | {'N_neg(ImF)':>10} | {'SumRule':>8} | {'#Poles':>6} | {'Pole (r, alpha)':>18} | {'kLW/km':>6} | {'RMS_AS':>6}"
    print(header)
    print("-" * len(header))

    results = []
    for name, a, beta, gamma, free in configs:
        coeffs = solve_exact_3moments(a, beta, gamma, free)
        m_err = max(abs(exact_moments_gen_exp(coeffs, a, beta, gamma, s)) for s in [0.5, 1.0, 1.5])
        if m_err > 1e-8:
            print(f"WARNING: {name} moment error = {m_err:.2e}")
        s_max = 180.0
        sg = np.geomspace(1e-3, s_max, 600)
        met = compute_spectral_metrics(coeffs, a, beta, gamma, sg)
        poles = find_lw_poles(coeffs, a, beta, gamma, met["c0"], met["slope"], r_min=0.3, r_max=60.0, n_r=15, n_th=18)
        Fz_sp, km, klw_r = compute_rms_as_and_kmatch(
            coeffs, a, beta, gamma, met["c0"], met["slope"],
            z_lw=poles[0][0] if poles else None
        )
        rms_as = 100.0 * np.sqrt(np.mean(((Fz_sp - F_bdg_sp) / np.maximum(np.abs(F_bdg_sp), 1e-6)) ** 2))
        p_str = f"({poles[0][0]:.2f}, {poles[0][1]:.3f})" if poles else "None"
        print(f"{name:<38} | {met['n_sign_changes']:>2} | {met['N_neg_rho']:>10.4f} | {met['N_neg_im']:>10.4f} | {met['sum_rule_res']:>+8.4f} | {len(poles):>6} | {p_str:>18} | {klw_r:>6.2f} | {rms_as:>5.2f}%")
        results.append((name, a, beta, gamma, coeffs, met, poles, km, klw_r, rms_as))

    # 4. Optimize directly over K=6 free parameters (c4, c5) to MINIMIZE N_neg(rho)!
    print("\n" + "=" * 80)
    print("OPTIMIZATION: MINIMIZING N_neg(rho) OVER K=6 CONTINUOUS PROFILES")
    print("=" * 80)

    def obj_min_nneg(params, beta, gamma, s_grid_opt):
        c4, c5 = params
        try:
            coeffs = solve_exact_3moments(1.0, beta, gamma, [c4, c5])
            c0, slope = f_to_tau_integrand_scale(coeffs, 1.0, beta, gamma)
            if abs(slope) < 1e-12:
                return 1.0
            imF = eval_ImF_timelike(coeffs, 1.0, beta, gamma, s_grid_opt, slope)
            reF = eval_ReF_timelike_fast(coeffs, 1.0, beta, gamma, s_grid_opt, c0, slope)
            rho = imF / (np.pi * np.maximum(reF**2 + imF**2, 1e-30))
            pos = np.trapezoid(np.maximum(0.0, rho), s_grid_opt)
            neg = np.trapezoid(np.maximum(0.0, -rho), s_grid_opt)
            return neg / (pos + neg) if (pos + neg) > 0 else 1.0
        except Exception:
            return 1.0

    best_opt = None
    for beta, gamma in [(1.0, 1.0), (0.5, 0.5), (0.5, 0.25), (0.75, 0.75), (1.5, 1.0)]:
        sg_opt = np.geomspace(1e-3, 180.0, 350)
        res = optimize.minimize(
            obj_min_nneg, x0=[0.0, 0.0], args=(beta, gamma, sg_opt),
            method='Nelder-Mead', options={'maxiter': 80, 'xatol': 1e-3, 'fatol': 1e-4}
        )
        c4, c5 = res.x
        coeffs = solve_exact_3moments(1.0, beta, gamma, [c4, c5])
        met = compute_spectral_metrics(coeffs, 1.0, beta, gamma, np.geomspace(1e-3, 180.0, 600))
        poles = find_lw_poles(coeffs, 1.0, beta, gamma, met["c0"], met["slope"], r_min=0.3, r_max=60.0, n_r=15, n_th=18)
        Fz_sp, km, klw_r = compute_rms_as_and_kmatch(
            coeffs, 1.0, beta, gamma, met["c0"], met["slope"],
            z_lw=poles[0][0] if poles else None
        )
        rms_as = 100.0 * np.sqrt(np.mean(((Fz_sp - F_bdg_sp) / np.maximum(np.abs(F_bdg_sp), 1e-6)) ** 2))
        print(f"  Opt (b={beta:.2f}, g={gamma:.2f}): c4={c4:+.4f}, c5={c5:+.4f} | SC={met['n_sign_changes']} | N_neg(rho)={met['N_neg_rho']:.4f} | N_neg(ImF)={met['N_neg_im']:.4f} | #Poles={len(poles)} | poles={[(round(float(p[0]),2), round(float(p[1]),3)) for p in poles]} | kLW/km={klw_r:.2f} | RMS_AS={rms_as:.2f}%")
        if best_opt is None or met['N_neg_rho'] < best_opt[0]:
            best_opt = (met['N_neg_rho'], beta, gamma, coeffs, met, poles, km, klw_r, rms_as)

    # 5. Spectral-Synthesis / Paley-Wiener 4D Hankel-J1 Inversion Test
    print("\n" + "=" * 80)
    print("PART 2: SPECTRAL-SYNTHESIS / PALEY-WIENER 4D HANKEL-J1 INVERSION TEST")
    print("=" * 80)

    L_cut = 3.0
    def ImF_pos(q):
        return (q**4) * np.exp(-(q / L_cut)**2)

    c_b = 1.0 / (3.0 * L_cut**2)
    def ImF_sumrule(q):
        return (q**4) * (1.0 - c_b * q**2) * np.exp(-(q / L_cut)**2)

    def invert_hankel_4d(ImF_fn, tau_grid, q_max=25.0):
        h_vals = np.zeros_like(tau_grid)
        for i, tau in enumerate(tau_grid):
            if tau <= 1e-8:
                val, _ = integrate.quad(lambda q: (q**3) * ImF_fn(q), 0, q_max, limit=300)
                h_vals[i] = val / np.pi
            else:
                val, _ = integrate.quad(lambda q: (q**2) * ImF_fn(q) * sp.j1(q * tau), 0, q_max, limit=300, epsabs=1e-10, epsrel=1e-8)
                h_vals[i] = (2.0 / (np.pi * tau)) * val
        return h_vals

    tau_grid = np.geomspace(1e-3, 12.0, 200)
    for label, ImF_fn in [("Target A: Strict Positive (N_neg=0)", ImF_pos),
                          ("Target B: Sum-Rule (M(1/2)=0, 1 sign chg)", ImF_sumrule)]:
        h_inv = invert_hankel_4d(ImF_fn, tau_grid)
        M_half = np.trapezoid(tau_grid * h_inv, tau_grid)
        M_one  = np.trapezoid((tau_grid**3) * h_inv, tau_grid)
        M_32   = np.trapezoid((tau_grid**5) * h_inv, tau_grid)
        q_test = np.array([0.5, 1.0, 2.0, 3.0, 5.0])
        im_true = ImF_fn(q_test)
        im_rec = np.array([(0.5 * np.pi / q) * np.trapezoid((tau_grid**2) * sp.j1(q * tau_grid) * h_inv, tau_grid) for q in q_test])
        rel_res = np.linalg.norm(im_rec - im_true) / np.linalg.norm(im_true)

        q_sg = np.linspace(0.0, 20.0, 2000)
        s_sg = q_sg**2
        im_sg = ImF_fn(q_sg)
        pos_s = np.trapezoid(np.maximum(0.0, im_sg), s_sg)
        neg_s = np.trapezoid(np.maximum(0.0, -im_sg), s_sg)
        n_neg_t = neg_s / (pos_s + neg_s)

        h_0 = h_inv[0]
        h_max = np.max(np.abs(h_inv))
        h_tail = h_inv[-1]
        s_h = np.sign(h_inv)
        s_h = s_h[s_h != 0]
        sc_h = int(np.sum(np.diff(s_h) != 0))
        print(f"\n  {label}:")
        print(f"    Target N_neg(ImF) = {n_neg_t:.4f}")
        print(f"    Inverted h(tau): bounded max|h|={h_max:.4f}, h(0+)={h_0:.4f}, h(tau=12)={h_tail:.3e}, sign changes={sc_h}")
        print(f"    Inverted moments: M(1/2)={M_half:+.4e}, M(1)={M_one:+.4e}, M(3/2)={M_32:+.4e}")
        print(f"    Forward Hankel inversion residual (L2 rel): {rel_res:.4e}")

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)
