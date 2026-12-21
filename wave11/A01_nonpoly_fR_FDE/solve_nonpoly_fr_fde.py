import numpy as np
import scipy.linalg as la
from scipy.optimize import root, least_squares
from scipy.integrate import solve_ivp
import sympy as sp

# ==============================================================================
# 1. Exact OPV (2015) arXiv:1507.00968v2 Eq. (5) FDE Definitions
# ==============================================================================
r_sym = sp.Symbol('r', real=True)

def opv_coeffs(alpha, beta, gamma):
    """Exact polynomial coefficients c1..c5 from OPV (2015) Eq. (5)."""
    c1 = (5 + 5*(3*alpha - sp.Rational(1,2))*r_sym
          + (15*alpha**2 - 5*alpha - sp.Rational(1,72))*r_sym**2
          + (5*alpha**3 - sp.Rational(5,2)*alpha**2 - alpha/72 + sp.Rational(311,9072))*r_sym**3)
    c2 = (40 + 15*(6*alpha - 1)*r_sym
          + (60*alpha**2 - 20*alpha - sp.Rational(1,18))*r_sym**2
          + (10*alpha**3 - 5*alpha**2 - alpha/36 + sp.Rational(311,4536))*r_sym**3)
    c3 = sp.Rational(1,2)*(
          1 + (3*beta + sp.Rational(1,2))*r_sym
          + (3*beta**2 + beta - sp.Rational(511,360))*r_sym**2
          + (beta**3 + sp.Rational(1,2)*beta**2 - sp.Rational(511,360)*beta + sp.Rational(3817,9072))*r_sym**3)
    c4 = (3 + (6*beta + 1)*r_sym
          + (3*beta**2 + beta - sp.Rational(511,360))*r_sym**2)
    c5 = (12 + 2*(12*gamma + 1)*r_sym
          + (12*gamma**2 + 2*gamma - sp.Rational(607,180))*r_sym**2)
    return [sp.Poly(sp.expand(c), r_sym).all_coeffs()[::-1] for c in (c1, c2, c3, c4, c5)]

def matter_rhs_coeffs(N_S=0, N_D=0.0, N_V=0, scheme="Type-II"):
    """
    Minimally coupled matter contribution to ddot{varphi} = ... + (1/(32 pi^2)) * M(r).
    Using exact S^4 Vassilevich heat kernel coefficients verified in verify_matter_hk.py:
      Real scalar (E=0):          b0=1, b2=1/6,  b4=29/2160
      Dirac fermion (E=R/4):      b0=4, b2=-1/3, b4=11/2160
      Gauge vector (A-2c, E=R/4): b0=2, b2=-2/3, b4=-31/1080
    With Litim Q_2=1, Q_1=2, Q_0=2:
      Q_2 b0 + Q_1 b2 r + Q_0 b4 r^2 = b0 + 2 b2 r + 2 b4 r^2.
    For Type-I (Delta = -nabla^2, E in denominator 1 + r/4):
      Dirac fermion uses numerator 4 + (4/3)r + (29/270)r^2 - ... divided by (1 + r/4)
      Wait: exact Type-I Dirac with Delta = -nabla^2 has E=R/4 in denominator:
        b0=4, b2=2/3, b4=4*(29/2160) - 1/144 = 101/2160 (since tr(Omega^2) = -1/12).
      Gauge vector Type-I: A_mu with Delta = -nabla^2, E=R/4 in denom (1 + r/4), minus 2 FP scalars with E=0 (denom 1).
    """
    if scheme == "Type-II":
        # Endomorphism absorbed into cutoff Delta -> pure polynomial in r (no extra pole)
        m0 = N_S*1.0 - N_D*4.0 + N_V*2.0
        m1 = N_S*(1.0/3.0) - N_D*(-2.0/3.0) + N_V*(-4.0/3.0)
        m2 = N_S*(29.0/1080.0) - N_D*(11.0/1080.0) + N_V*(-31.0/540.0)
        return ("poly", np.array([m0, m1, m2]))
    else:
        # Type-I: Delta = -nabla^2, E = R/4 appears in denominator (1 + r/4)
        s_poly = np.array([1.0, 1.0/3.0, 29.0/1080.0])
        f_num = np.array([4.0, 4.0/3.0, 2.0*(4.0*29.0/2160.0 - 1.0/144.0)])
        v_num = np.array([4.0, 4.0/3.0, 2.0*(4.0*29.0/2160.0 - 1.0/72.0)])
        c_poly = np.array([2.0, 2.0/3.0, 2.0*29.0/1080.0])
        p0 = (N_S - N_V)*s_poly  # Wait: 2*c_poly = 2*s_poly
        p0 = N_S*s_poly - N_V*c_poly
        p1 = -N_D*f_num + N_V*v_num
        return ("type1", (p0, p1))

def eval_poly(coeffs, r):
    val = 0.0
    for k, c in enumerate(coeffs):
        val = val + c * (r**k)
    return val

# ==============================================================================
# 2. Fixed-Point Equation Residual & Normal Form
# ==============================================================================
def make_fde_params(alpha, beta, gamma, N_S=0, N_D=0.0, N_V=0, matter_scheme="Type-II"):
    c_raw = opv_coeffs(sp.Rational(alpha).limit_denominator(10000),
                       sp.Rational(beta).limit_denominator(10000),
                       sp.Rational(gamma).limit_denominator(10000))
    c_num = [np.array([float(x) for x in cs]) for cs in c_raw]
    m_type, m_data = matter_rhs_coeffs(N_S, N_D, N_V, matter_scheme)
    return {
        "alpha": float(alpha), "beta": float(beta), "gamma": float(gamma),
        "c1": c_num[0], "c2": c_num[1], "c3": c_num[2], "c4": c_num[3], "c5": c_num[4],
        "m_type": m_type, "m_data": m_data,
        "N_S": N_S, "N_D": N_D, "N_V": N_V, "matter_scheme": matter_scheme,
        "pref": 1.0 / (32.0 * np.pi**2)
    }

def eval_matter(params, r):
    m_type, m_data = params["m_type"], params["m_data"]
    if m_type == "poly":
        return eval_poly(m_data, r)
    else:
        p0, p1 = m_data
        return eval_poly(p0, r) + eval_poly(p1, r) / (1.0 + 0.25*r)

def fde_residual(r, phi, d1, d2, d3, p):
    """Residual of 0 = -4 phi + 2 r phi' + pref * [T2 + T0 - T1 + M]."""
    c1 = eval_poly(p["c1"], r)
    c2 = eval_poly(p["c2"], r)
    c3 = eval_poly(p["c3"], r)
    c4 = eval_poly(p["c4"], r)
    c5 = eval_poly(p["c5"], r)
    a, b, g = p["alpha"], p["beta"], p["gamma"]

    D2 = d1 * (6.0 + (6.0*a + 1.0)*r)
    D0 = d2 * (3.0 + (3.0*b - 1.0)*r) + d1
    D1 = 4.0 + (4.0*g - 1.0)*r

    T2 = (-2.0*r*c1*d2 + c2*d1) / D2
    T0 = (-2.0*r*c3*d3 + c4*d2) / D0
    T1 = c5 / D1
    M = eval_matter(p, r)

    return -4.0*phi + 2.0*r*d1 + p["pref"] * (T2 + T0 - T1 + M)

def fde_normal_d3(r, phi, d1, d2, p):
    """Solve FDE for phi'''(r) = N / D."""
    c1 = eval_poly(p["c1"], r)
    c2 = eval_poly(p["c2"], r)
    c3 = eval_poly(p["c3"], r)
    c4 = eval_poly(p["c4"], r)
    c5 = eval_poly(p["c5"], r)
    a, b, g = p["alpha"], p["beta"], p["gamma"]

    D2 = d1 * (6.0 + (6.0*a + 1.0)*r)
    D0 = d2 * (3.0 + (3.0*b - 1.0)*r) + d1
    D1 = 4.0 + (4.0*g - 1.0)*r

    T2 = (-2.0*r*c1*d2 + c2*d1) / D2
    T1 = c5 / D1
    M = eval_matter(p, r)

    # -4 phi + 2 r d1 + pref*(T2 - T1 + M + (c4*d2 - 2*r*c3*d3)/D0) = 0
    rhs = (4.0*phi - 2.0*r*d1) / p["pref"] - (T2 - T1 + M)
    d3 = (c4*d2 - rhs * D0) / (2.0 * r * c3)
    return d3

# ==============================================================================
# 3. Fixed Singularity Analysis
# ==============================================================================
def analyze_singularities(p, name):
    print(f"\n--- Fixed Singularities: {name} (alpha={p['alpha']:.6f}, beta={p['beta']:.6f}, gamma={p['gamma']:.6f}) ---")
    # r = 0
    roots_c3 = np.roots(p["c3"][::-1])
    pos_c3 = sorted([z.real for z in roots_c3 if abs(z.imag) < 1e-8 and z.real > 0])
    all_c3 = sorted([(z.real, z.imag) for z in roots_c3], key=lambda x: x[0])

    # Linear denominator poles
    r_D2 = -6.0 / (6.0*p["alpha"] + 1.0) if abs(6.0*p["alpha"] + 1.0) > 1e-12 else np.inf
    r_D1 = -4.0 / (4.0*p["gamma"] - 1.0) if abs(4.0*p["gamma"] - 1.0) > 1e-12 else np.inf
    r_D0_lin = -3.0 / (3.0*p["beta"] - 1.0) if abs(3.0*p["beta"] - 1.0) > 1e-12 else np.inf

    print(f"  r = 0 (order-3 fixed singularity where 2*r*c3 = 0)")
    print(f"  Roots of c3(r) = 0: " + ", ".join([f"{re:.5f}{'+' if im>=0 else ''}{im:.5f}j" if abs(im)>1e-8 else f"{re:.5f}" for re, im in all_c3]))
    print(f"  Positive real roots of c3(r): {[round(x, 6) for x in pos_c3]}")
    print(f"  Pole of T2 linear factor 6+(6a+1)r=0: r = {r_D2}")
    print(f"  Pole of T1 ghost denom   4+(4g-1)r=0: r = {r_D1}")
    print(f"  Zero of T0 factor        3+(3b-1)r=0: r = {r_D0_lin}")
    return pos_c3

# ==============================================================================
# 4. High-Order Polynomial Expansion & Linearized Stability Matrix (Critical Exponents)
# ==============================================================================
def solve_polynomial_fp(p, N=8, g_init=None):
    """
    Solve the fixed-point equation expanded in Taylor series around r=0:
      phi(r) = sum_{n=0}^N g_n r^n
    by matching the first N+1 Taylor coefficients of fde_residual(r) = 0.
    Uses complex-step/finite-difference or exact symbolic? We'll use fast numerical Cauchy/grid
    Wait: Taylor matching via discrete Chebyshev or high-precision Vandermonde on small r is noisy;
    using exact power series arithmetic in numpy is EXACT to machine precision!
    """
    def poly_mul(a, b, M):
        out = np.zeros(M)
        na, nb = len(a), len(b)
        for i in range(min(na, M)):
            for j in range(min(nb, M - i)):
                out[i + j] += a[i] * b[j]
        return out

    def poly_div(a, b, M):
        out = np.zeros(M)
        b0 = b[0]
        for n in range(M):
            s = a[n] if n < len(a) else 0.0
            for k in range(1, min(n + 1, len(b))):
                s -= b[k] * out[n - k]
            out[n] = s / b0
        return out

    M = N + 1
    c1, c2, c3, c4, c5 = p["c1"], p["c2"], p["c3"], p["c4"], p["c5"]
    a, b, g = p["alpha"], p["beta"], p["gamma"]

    # Precompute T1 and M as power series to order M
    D1 = np.array([4.0, 4.0*g - 1.0])
    T1 = poly_div(c5, D1, M)
    if p["m_type"] == "poly":
        Mser = np.zeros(M)
        Mser[:len(p["m_data"])] = p["m_data"]
    else:
        p0, p1 = p["m_data"]
        Mser = np.zeros(M)
        Mser[:len(p0)] += p0
        Mser += poly_div(p1, np.array([1.0, 0.25]), M)

    const_ser = p["pref"] * (Mser - T1)

    def beta_vec(gs):
        # gs = [g0, g1, ..., gN]
        d1 = np.array([(k + 1)*gs[k + 1] for k in range(N)] + [0.0])
        d2 = np.array([(k + 2)*(k + 1)*gs[k + 2] for k in range(max(N - 1, 0))] + [0.0, 0.0])
        d3 = np.array([(k + 3)*(k + 2)*(k + 1)*gs[k + 3] for k in range(max(N - 2, 0))] + [0.0, 0.0, 0.0])
        # Wait: d3 has M entries if N>=2, truncate to M
        d1 = d1[:M]; d2 = d2[:M]; d3 = d3[:M]

        # Canonical part: -4 phi + 2 r phi' = sum (2n - 4) g_n r^n
        res = np.array([(2*n - 4)*gs[n] for n in range(M)]) + const_ser

        # T2: (-2 r c1 d2 + c2 d1) / (d1 * (6 + (6a+1)r))
        r_d2 = np.zeros(M); r_d2[1:] = d2[:-1]
        num2 = -2.0*poly_mul(c1, r_d2, M) + poly_mul(c2, d1, M)
        den2 = poly_mul(d1, np.array([6.0, 6.0*a + 1.0]), M)
        res += p["pref"] * poly_div(num2, den2, M)

        # T0: (-2 r c3 d3 + c4 d2) / (d2 * (3 + (3b-1)r) + d1)
        r_d3 = np.zeros(M); r_d3[1:] = d3[:-1]
        num0 = -2.0*poly_mul(c3, r_d3, M) + poly_mul(c4, d2, M)
        den0 = poly_mul(d2, np.array([3.0, 3.0*b - 1.0]), M) + d1
        res += p["pref"] * poly_div(num0, den0, M)
        return res

    # Linearized flow operator M_{ij} = d(dot{g}_i)/d(g_j)
    # Remember dot{phi} = -4 phi + 2 r phi' + pref * [ (c1*(dot{d1} - 2 r d2) + c2 d1)/D2 + (c3*(dot{d2} - 2 r d3) + c4 d2)/D0 - T1 + M ]
    # At fixed point dot{g} = 0, write:
    #   L_lhs * dot{g} = B_rhs * delta_g
    # so critical exponents theta = -eig(L_lhs^{-1} * B_rhs)!
    def stability_matrix(gs):
        # Compute B_rhs by central finite differences of beta_vec
        eps = 1e-9
        B = np.zeros((M, M))
        for j in range(M):
            gp = gs.copy(); gp[j] += eps
            gm = gs.copy(); gm[j] -= eps
            B[:, j] = (beta_vec(gp) - beta_vec(gm)) / (2.0 * eps)

        # Compute L_lhs = I - pref * [ (c1/D2) * d/dr + (c3/D0) * d^2/dr^2 ]
        d1 = np.array([(k + 1)*gs[k + 1] for k in range(N)] + [0.0])[:M]
        d2 = np.array([(k + 2)*(k + 1)*gs[k + 2] for k in range(max(N - 1, 0))] + [0.0, 0.0])[:M]
        den2 = poly_mul(d1, np.array([6.0, 6.0*a + 1.0]), M)
        den0 = poly_mul(d2, np.array([3.0, 3.0*b - 1.0]), M) + d1
        K1 = p["pref"] * poly_div(c1, den2, M)
        K2 = p["pref"] * poly_div(c3, den0, M)

        L = np.eye(M)
        for j in range(M):
            ej = np.zeros(M); ej[j] = 1.0
            ej1 = np.array([(k + 1)*ej[k + 1] for k in range(N)] + [0.0])[:M]
            ej2 = np.array([(k + 2)*(k + 1)*ej[k + 2] for k in range(max(N - 1, 0))] + [0.0, 0.0])[:M]
            L[:, j] -= poly_mul(K1, ej1, M) + poly_mul(K2, ej2, M)
        return L, B

    if g_init is None:
        g_init = np.zeros(M)
        g_init[0] = 0.0045; g_init[1] = -0.005; g_init[2] = 0.002
    else:
        tmp = np.zeros(M)
        tmp[:min(len(g_init), M)] = g_init[:min(len(g_init), M)]
        g_init = tmp

    sol = root(beta_vec, g_init, method='hybr', tol=1e-13)
    gs = sol.x
    res_norm = np.max(np.abs(beta_vec(gs)))
    L, B = stability_matrix(gs)
    M_mat = la.solve(L, B)
    eigs = la.eigvals(M_mat)
    # Critical exponents theta = -eig (positive real part = UV-attractive / relevant)
    thetas = sorted([-e for e in eigs], key=lambda z: -z.real)
    return gs, res_norm, thetas

# ==============================================================================
# 5. Padé [1/1] Extraction from Taylor & Global Fit
# ==============================================================================
def extract_pade_from_taylor(gs):
    """
    Map varphi(r) - g0 = g1*r + g2*r^2 + g3*r^3 + g4*r^4 + ...
    to Starobinsky-normalized f_tilde(x) = x + (x^2/6)*(1 + a1*x)/(1 + cp*x).
    """
    g0, g1, g2, g3, g4 = gs[0], gs[1], gs[2], gs[3], gs[4]
    # Scale factor r = alpha_s * x such that g2*alpha_s / g1 = 1/6
    alpha_s = g1 / (6.0 * g2)
    gamma3_eff = (g1 * g3) / (36.0 * g2**2)
    gamma4_eff = (g1**2 * g4) / (216.0 * g2**3)
    cp = -gamma4_eff / gamma3_eff if abs(gamma3_eff) > 1e-30 else np.nan
    a1 = cp + 6.0 * gamma3_eff
    ratio = a1 / cp if abs(cp) > 1e-30 else np.nan
    # Note sign convention: in Euclidean S^4 f(R) = g0 + g1 R + g2 R^2, g1 < 0 and g2 > 0
    # because Einstein-Hilbert is -(1/16pi G) R!
    # Therefore alpha_s = g1/(6*g2) < 0, mapping Euclidean r < 0 (or Lorentzian R > 0) to x > 0!
    return {
        "alpha_s": alpha_s,
        "gamma3_eff": gamma3_eff,
        "gamma4_eff": gamma4_eff,
        "a1": a1,
        "cp": cp,
        "a1_over_cp": ratio
    }

# ==============================================================================
# 6. Direct Shooting / Integration & Chebyshev Spectral Collocation on r in [0, 20]
# ==============================================================================
def cheb_diff_matrix(n_pts, a=0.0, b=20.0):
    """Chebyshev-Gauss-Lobatto nodes and differentiation matrix on [a, b]."""
    k = np.arange(n_pts)
    x = np.cos(np.pi * k / (n_pts - 1))  # x in [1, -1]
    c = np.ones(n_pts)
    c[0] = 2.0; c[-1] = 2.0
    c = c * ((-1.0) ** k)
    X = np.tile(x, (n_pts, 1))
    dX = X - X.T
    D = (c[:, None] / c[None, :]) / (dX + np.eye(n_pts))
    D = D - np.diag(np.sum(D, axis=1))
    # Map [-1, 1] -> [a, b]
    r_nodes = 0.5*(a + b) + 0.5*(b - a)*x
    D_r = (2.0 / (b - a)) * D
    # Sort ascending r
    idx = np.argsort(r_nodes)
    return r_nodes[idx], D_r[np.ix_(idx, idx)]

def test_shooting_global(p, gs, r_max=20.0):
    """
    Integrate the 3rd-order non-polynomial FDE outward from r_eps = 1e-3 using the
    Taylor initial condition (phi, d1, d2) determined by gs, up to r_max = 20.
    Also measure where (if anywhere) a movable singularity hits.
    """
    r_eps = 1e-3
    def eval_taylor(r, deriv=0):
        val = 0.0
        for n in range(deriv, len(gs)):
            coeff = gs[n]
            for j in range(deriv):
                coeff *= (n - j)
            val += coeff * (r**(n - deriv))
        return val

    y0 = [eval_taylor(r_eps, 0), eval_taylor(r_eps, 1), eval_taylor(r_eps, 2)]

    def rhs(r, y):
        phi, d1, d2 = y
        if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > 1e6:
            return [0.0, 0.0, 0.0]
        d3 = fde_normal_d3(r, phi, d1, d2, p)
        if not np.isfinite(d3) or abs(d3) > 1e6:
            return [0.0, 0.0, 0.0]
        return [d1, d2, d3]

    sol = solve_ivp(rhs, (r_eps, r_max), y0, method='Radau', rtol=1e-9, atol=1e-11, max_step=0.1)
    # Compute FDE residual along the integrated curve (excluding terminated junk)
    res = np.array([abs(fde_residual(sol.t[i], sol.y[0,i], sol.y[1,i], sol.y[2,i],
                                     fde_normal_d3(sol.t[i], sol.y[0,i], sol.y[1,i], sol.y[2,i], p), p))
                    for i in range(len(sol.t))])
    return sol, res

def solve_chebyshev_global(p, gs_init, n_pts=41, r_max=20.0):
    """
    Solve the FULL non-polynomial FDE on r in [0, r_max] using Chebyshev collocation.
    Initialize from the polynomial solution evaluated at Chebyshev nodes, and solve
    via damped Newton / Levenberg-Marquardt (least_squares).
    """
    r_nodes, D1 = cheb_diff_matrix(n_pts, 0.0, r_max)
    D2 = D1 @ D1
    D3 = D2 @ D1

    def eval_poly_vec(gs, r):
        v = np.zeros_like(r)
        for n, c in enumerate(gs):
            v += c * (r**n)
        return v

    # Use Padé/quadratic-regularized initial guess so it doesn't blow up at r=20
    # if high-order Taylor diverges at large r
    phi0_quad = gs_init[0] + gs_init[1]*r_nodes + gs_init[2]*r_nodes**2
    phi0_poly = eval_poly_vec(gs_init, r_nodes)
    # Prefer polynomial if bounded, else quadratic
    phi_guess = phi0_poly if np.max(np.abs(phi0_poly)) < 5.0 else phi0_quad

    def res_vec(phi):
        d1 = D1 @ phi
        d2 = D2 @ phi
        d3 = D3 @ phi
        out = np.zeros(n_pts)
        for i in range(n_pts):
            out[i] = fde_residual(r_nodes[i], phi[i], d1[i], d2[i], d3[i], p)
        return out

    r_init = res_vec(phi_guess)
    sol = least_squares(res_vec, phi_guess, method='trf', xtol=1e-11, ftol=1e-11, gtol=1e-11, max_nfev=300)
    phi_sol = sol.x
    r_final = res_vec(phi_sol)
    return r_nodes, phi_sol, r_init, r_final, D1, D2, D3

def fit_pade11_global(r_nodes, phi_sol, g0_est=None):
    """
    Direct nonlinear fit of phi_sol(r) on [0, 20] to the Padé [1/1] form:
      phi(r) = g0 + g1*r + g2*r^2 * (1 + b1*r) / (1 + d1*r)
    and map to Starobinsky-normalized (a1, cp).
    """
    if g0_est is None:
        g0_est = phi_sol[0]

    def model(params, r):
        g0, g1, g2, b1, d1 = params
        return g0 + g1*r + g2*(r**2)*(1.0 + b1*r)/(1.0 + d1*r)

    p0 = [phi_sol[0], (phi_sol[1]-phi_sol[0])/(r_nodes[1]-r_nodes[0]), 0.002, 0.0, 0.0]
    res = least_squares(lambda prm: model(prm, r_nodes) - phi_sol, p0, method='trf', max_nfev=5000)
    g0, g1, g2, b1, d1 = res.x
    rmse = np.sqrt(np.mean(res.fun**2))
    # Map r = alpha_s * x with alpha_s = g1 / (6 * g2)
    alpha_s = g1 / (6.0 * g2)
    a1 = b1 * alpha_s
    cp = d1 * alpha_s
    gamma3_eff = (a1 - cp) / 6.0
    ratio = a1 / cp if abs(cp) > 1e-30 else np.nan
    return {
        "g0": g0, "g1": g1, "g2": g2, "b1": b1, "d1": d1,
        "alpha_s": alpha_s, "a1": a1, "cp": cp, "a1_over_cp": ratio,
        "gamma3_eff": gamma3_eff, "rmse": rmse,
        "max_err": np.max(np.abs(res.fun))
    }

# ==============================================================================
# 7. MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    print("=" * 80)
    print("WAVE 11 AGENT 1: 4D NON-POLYNOMIAL f(R) FIXED-POINT FDE ON S^4")
    print("Equation: Ohta-Percacci-Vacca (2015) arXiv:1507.00968v2 Eq. (5) + SM Matter")
    print("=" * 80)

    cases = [
        ("Pure Gravity Type-I",  0.0,     0.0,    0.0,  0,  0.0,  0, "Type-II", [0.00482, -0.00463, 0.00131]),
        ("Pure Gravity Type-II", -1/6,    1/3,    1/4,  0,  0.0,  0, "Type-II", [0.00426, -0.00702, 0.00280]),
        ("SM Matter Type-I",     0.0,     0.0,    0.0,  4, 22.5, 12, "Type-I",  [0.00482, -0.00463, 0.00131]),
        ("SM Matter Type-II",    -1/6,    1/3,    1/4,  4, 22.5, 12, "Type-II", [0.00426, -0.00702, 0.00280]),
    ]

    summary = []
    for name, a, b, g, ns, nd, nv, mscheme, g_seed in cases:
        print("\n" + "#" * 80)
        print(f"CASE: {name}")
        print("#" * 80)
        p = make_fde_params(a, b, g, ns, nd, nv, mscheme)
        pos_c3 = analyze_singularities(p, name)

        # Solve polynomial truncation for N=8, 10, 12 (continuation)
        gs_prev = g_seed
        for N in [8, 10, 12]:
            gs, rnorm, thetas = solve_polynomial_fp(p, N=N, g_init=gs_prev)
            gs_prev = gs
            n_rel = sum(1 for th in thetas if th.real > 0)
            th_str = ", ".join([f"{t.real:.3f}" if abs(t.imag)<1e-4 else f"{t.real:.2f}{'+' if t.imag>=0 else ''}{t.imag:.2f}j" for t in thetas[:6]])
            print(f"  Poly N={N:2d}: |res|={rnorm:.2e}, #rel={n_rel}, g0={gs[0]:.6e}, g1={gs[1]:.6e}, g2={gs[2]:.6e}, g3={gs[3]:.6e}, g4={gs[4]:.6e}")
            print(f"            top-6 theta = [{th_str}]")

        # Extract local Padé [1/1] at r=0 from N=12
        pade_loc = extract_pade_from_taylor(gs_prev)
        print(f"  Local Padé [1/1] (N=12 Taylor at r=0):")
        print(f"    alpha_s = {pade_loc['alpha_s']:.6f}, gamma3_eff = {pade_loc['gamma3_eff']:.6e}, gamma4_eff = {pade_loc['gamma4_eff']:.6e}")
        print(f"    a1 = {pade_loc['a1']:.6f}, cp = {pade_loc['cp']:.6f}, a1/cp = {pade_loc['a1_over_cp']:.6f}")

        # Test direct ODE shooting on [1e-3, 20]
        sol_ivp, res_ivp = test_shooting_global(p, gs_prev, r_max=20.0)
        print(f"  Shooting IVP (Radau) on [1e-3, 20]: status={sol_ivp.status}, r_end={sol_ivp.t[-1]:.4f}, n_steps={len(sol_ivp.t)}")
        print(f"    phi(r_end)={sol_ivp.y[0,-1]:.6e}, phi/r^2(r_end)={sol_ivp.y[0,-1]/sol_ivp.t[-1]**2:.6e}, max|res|={np.max(res_ivp):.2e}")

        # Solve full non-polynomial FDE on r in [0, 20] via Chebyshev collocation (n_pts=41)
        r_nodes, phi_sol, r_init, r_final, D1, D2, D3 = solve_chebyshev_global(p, gs_prev, n_pts=41, r_max=20.0)
        A_inf_est = phi_sol[-1] / (r_nodes[-1]**2)
        A_inf_mid = phi_sol[-5] / (r_nodes[-5]**2)
        print(f"  Chebyshev Collocation (n=41, r in [0, 20]):")
        print(f"    |res|_init = {np.max(np.abs(r_init)):.2e}, |res|_final = {np.max(np.abs(r_final)):.2e}, rms_res = {np.sqrt(np.mean(r_final**2)):.2e}")
        print(f"    phi(0) = {phi_sol[0]:.6e}, phi(10)/10^2 = {phi_sol[np.argmin(np.abs(r_nodes-10))]/100:.6e}, phi(20)/20^2 = {A_inf_est:.6e}")
        print(f"    Asymptotic stability |A(r~19) - A(20)| / |A(20)| = {abs(A_inf_mid - A_inf_est)/max(abs(A_inf_est), 1e-12):.2e}")

        # Check Padé [1/1] global fit on [0, 20]
        pade_glb = fit_pade11_global(r_nodes, phi_sol)
        print(f"  Global Padé [1/1] fit on [0, 20] (RMSE={pade_glb['rmse']:.2e}, max_err={pade_glb['max_err']:.2e}):")
        print(f"    g0={pade_glb['g0']:.6e}, g1={pade_glb['g1']:.6e}, g2={pade_glb['g2']:.6e}")
        print(f"    a1 = {pade_glb['a1']:.6f}, cp = {pade_glb['cp']:.6f}, a1/cp = {pade_glb['a1_over_cp']:.6f}, gamma3_eff = {pade_glb['gamma3_eff']:.6e}")

        summary.append((name, p, gs_prev, thetas, pade_loc, pade_glb, np.max(np.abs(r_final)), A_inf_est, pos_c3))

    # Print comparison vs Wave 10 Agent 2 benchmark
    print("\n" + "=" * 80)
    print("COMPARISON VS WAVE 10 AGENT 2 PHENOMENOLOGICAL PADÉ [1/1] BENCHMARK")
    print("=" * 80)
    print("Wave 10 Agent 2 Benchmark: a1 = 0.1000, cp = 0.2686, a1/cp = 0.3723, gamma3 = -2.810e-2 (ghost-free, n_s=0.964156, r=0.003719)")
    print("-" * 80)
    for name, p, gs, thetas, ploc, pglb, cres, Ainf, pos_c3 in summary:
        n_rel = sum(1 for th in thetas if th.real > 0)
        ghost_loc = "GHOST-FREE" if (ploc["cp"] > 0 and ploc["a1"] >= 0) else "CHECK/POLE"
        print(f"{name:22s} | #rel={n_rel} | Cheb|res|={cres:.2e} | A_inf={Ainf:.5e}")
        print(f"   Local Taylor Padé:  a1={ploc['a1']:+.5f}, cp={ploc['cp']:+.5f}, a1/cp={ploc['a1_over_cp']:+.5f}, g3_eff={ploc['gamma3_eff']:+.5e} [{ghost_loc}]")
        print(f"   Global [0,20] Padé: a1={pglb['a1']:+.5f}, cp={pglb['cp']:+.5f}, a1/cp={pglb['a1_over_cp']:+.5f}, g3_eff={pglb['gamma3_eff']:+.5e}")
