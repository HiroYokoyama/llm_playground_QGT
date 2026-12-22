import json
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# Reduced Planck mass units (M_P = 1) for inflation dynamics
B = 1.0 / np.sqrt(6.0)  # sqrt(2/3) / 2
TWO_B = np.sqrt(2.0 / 3.0)

# Observational targets
N_S_PACT_DR6, SIG_PACT_DR6 = 0.9709, 0.0038
N_S_PACT_LB, SIG_PACT_LB = 0.9743, 0.0034
A_S_OBS = 2.1e-9
SIG_R_LITEBIRD = 0.001


# ---------------------------------------------------------------------------
# 1. Exact 2-field Metric Higgs-R^2 Geometry & Potential
#    S_E = int d^4x sqrt(-g) [ R/2 - (1/2) G_IJ dPhi^I dPhi^J - V_E(Phi) ]
#    Phi = (phi, h), G_IJ = diag(1, exp(-2 b phi)), b = 1/sqrt(6)
#    V_E(phi, h) = exp(-4 b phi) [ (lam/4) h^4 + (1/(16 alpha)) (exp(2 b phi) - 1 - xi h^2)^2 ]
# ---------------------------------------------------------------------------
def V_and_derivs(phi, h, lam, xi, alpha):
    e2 = np.exp(TWO_B * phi)
    em2 = 1.0 / e2
    em4 = em2 * em2
    F = e2 - 1.0 - xi * h * h
    c = 1.0 / (16.0 * alpha)
    U = 0.25 * lam * h**4 + c * F * F
    V = em4 * U

    # Partial derivatives of U
    U_phi = 2.0 * c * F * (TWO_B * e2)
    U_h = lam * h**3 - 4.0 * c * xi * h * F

    V_phi = em4 * (U_phi - 2.0 * TWO_B * U)
    V_h = em4 * U_h

    # Second partial derivatives
    U_pp = 2.0 * c * TWO_B**2 * (e2 * e2 + F * e2)
    U_ph = -4.0 * c * xi * h * TWO_B * e2
    U_hh = 3.0 * lam * h * h - 4.0 * c * xi * F + 8.0 * c * xi * xi * h * h

    V_pp = em4 * (U_pp - 4.0 * TWO_B * U_phi + 4.0 * TWO_B**2 * U)
    V_ph = em4 * (U_ph - 2.0 * TWO_B * U_h)
    V_hh = em4 * U_hh

    return V, V_phi, V_h, V_pp, V_ph, V_hh


def h_valley(phi, lam, xi, alpha):
    # Valley minimizes V_E w.r.t. h at fixed phi:
    # dU/dh = h [ lam h^2 - 4 c xi (e2 - 1 - xi h^2) ] = 0
    # => h^2 (lam + xi^2 / (4 alpha)) = (xi / (4 alpha)) (e2 - 1)
    e2 = np.exp(TWO_B * phi)
    if e2 <= 1.0 or xi <= 0.0:
        return 0.0
    lam_tilde = lam + xi**2 / (4.0 * alpha)
    h2 = (xi / (4.0 * alpha)) * (e2 - 1.0) / lam_tilde
    return np.sqrt(max(h2, 0.0))


def eom_2field(N, y, lam, xi, alpha):
    # y = [phi, h, dphi_dN, dh_dN]
    phi, h, dp, dh = y
    e2 = np.exp(TWO_B * phi)
    em2 = 1.0 / e2
    # Metric G = diag(1, em2), G_inv = diag(1, e2)
    # Christoffel: Gamma^phi_hh = B * em2, Gamma^h_{phi,h} = Gamma^h_{h,phi} = -B
    eps = 0.5 * (dp * dp + em2 * dh * dh)
    V, V_p, V_h, _, _, _ = V_and_derivs(phi, h, lam, xi, alpha)
    # V^{,I} = G^{IJ} V_{,J}
    Vp_up = V_p
    Vh_up = e2 * V_h
    ddp = -B * em2 * dh * dh - (3.0 - eps) * (dp + Vp_up / V)
    ddh = 2.0 * B * dp * dh - (3.0 - eps) * (dh + Vh_up / V)
    return [dp, dh, ddp, ddh]


def slow_roll_quantities(phi, h, dp, dh, lam, xi, alpha):
    e2 = np.exp(TWO_B * phi)
    em2 = 1.0 / e2
    V, V_p, V_h, V_pp, V_ph, V_hh = V_and_derivs(phi, h, lam, xi, alpha)
    eps = 0.5 * (dp * dp + em2 * dh * dh)
    H2 = V / (3.0 - eps)
    # Covariant Hessian V_{;IJ} = V_{,IJ} - Gamma^K_{IJ} V_{,K}
    V_cov_pp = V_pp
    V_cov_ph = V_ph + B * V_h
    V_cov_hh = V_hh - B * em2 * V_p
    # Tangent unit vector T^I = (dp, dh) / sqrt(2 eps)
    norm = np.sqrt(max(2.0 * eps, 1e-30))
    Tp, Th = dp / norm, dh / norm
    # Normal unit vector N^I orthogonal to T^I with G_{IJ} N^I N^J = 1:
    # N_p = -em2 * Th * sqrt(e2)? Check: G_pp Tp Np + G_hh Th Nh = 0
    # Choose Np = -np.sqrt(em2) * Th, Nh = np.sqrt(e2) * Tp
    Np = -np.sqrt(em2) * Th
    Nh = np.sqrt(e2) * Tp
    # Check norm: Np^2 + em2 Nh^2 = em2 Th^2 + Tp^2 = (2 eps) / (2 eps) = 1. Exact!
    # Check ortho: Tp Np + em2 Th Nh = -sqrt(em2) Tp Th + em2 sqrt(e2) Th Tp = 0. Exact!
    # Turn rate omega/H = - N_I V^{,I} / (H^2 sqrt(2 eps))
    # N_p = Np, N_h = em2 * Nh
    omega_over_H = -(Np * V_p + (em2 * Nh) * (e2 * V_h)) / (H2 * norm)
    # Wait: N_I V^{,I} = N^I V_{,I}
    omega_over_H = -(Np * V_p + Nh * V_h) / (H2 * norm)
    # Entropic mass squared m_s^2 / H^2 = V_{ss}/H^2 + eps * R_fs - (omega/H)^2
    # Ricci scalar of G = diag(1, exp(-2 B phi)) is R_fs = -2 B^2 = -1/3
    R_fs = -2.0 * B * B
    V_ss = Np * Np * V_cov_pp + 2.0 * Np * Nh * V_cov_ph + Nh * Nh * V_cov_hh
    ms2_over_H2 = V_ss / H2 + eps * R_fs - omega_over_H**2
    return eps, H2, omega_over_H, ms2_over_H2


def integrate_trajectory(phi0, h0, lam, xi, alpha, dp0=None, dh0=None, max_N=120.0):
    V, V_p, V_h, _, _, _ = V_and_derivs(phi0, h0, lam, xi, alpha)
    e2 = np.exp(TWO_B * phi0)
    if dp0 is None:
        dp0 = -V_p / V
    if dh0 is None:
        dh0 = -e2 * V_h / V

    def eps_end(N, y):
        em2 = np.exp(-TWO_B * y[0])
        eps = 0.5 * (y[2]**2 + em2 * y[3]**2)
        return 1.0 - eps

    eps_end.terminal = True
    eps_end.direction = -1

    sol = solve_ivp(
        lambda N, y: eom_2field(N, y, lam, xi, alpha),
        (0.0, max_N),
        [phi0, h0, dp0, dh0],
        events=eps_end,
        method="Radau",
        rtol=1e-7,
        atol=1e-9,
    )
    N_tot = sol.t[-1]
    return sol, float(N_tot)


def compute_single_field_starobinsky_observables(N_star, alpha_r2=4.93e8):
    # Pure Starobinsky: V = (3/4) M_S^2 (1 - exp(-2 b phi))^2, with b = 1/sqrt(6)
    def V_star(phi):
        return (1.0 - np.exp(-TWO_B * phi))**2

    def eom_star(N, y):
        phi, dp = y
        eps = 0.5 * dp * dp
        em = np.exp(-TWO_B * phi)
        Vp_over_V = 2.0 * TWO_B * em / (1.0 - em)
        ddp = -(3.0 - eps) * (dp + Vp_over_V)
        return [dp, ddp]

    def eps_end(N, y):
        return 1.0 - 0.5 * y[1]**2

    eps_end.terminal = True
    eps_end.direction = -1

    # Start high enough to get > N_star + 5 e-folds
    phi0 = 5.8
    sol = solve_ivp(eom_star, (0.0, 120.0), [phi0, -0.005], events=eps_end, rtol=1e-11, atol=1e-13, max_step=0.05)
    N_end = sol.t[-1]
    N_arr = sol.t
    # Evaluate around N_star before end
    N_k = N_end - N_star
    # Dense grid around N_k for numerical n_s, alpha_s
    idx_end = len(N_arr) - 1
    def obs_at_N(N_eval):
        # Find interpolated (phi, dp)
        phi = np.interp(N_eval, N_arr, sol.y[0])
        dp = np.interp(N_eval, N_arr, sol.y[1])
        eps = 0.5 * dp * dp
        em = np.exp(-TWO_B * phi)
        V = (1.0 - em)**2
        H2 = V / (3.0 - eps)
        P_zeta = H2 / (8.0 * np.pi**2 * eps)
        r = 16.0 * eps
        return eps, r, np.log(P_zeta), V, H2

    dN = 0.1
    _, r_0, lnP_0, V_star_val, H2_star = obs_at_N(N_k)
    _, _, lnP_m, _, _ = obs_at_N(N_k - dN)
    _, _, lnP_p, _, _ = obs_at_N(N_k + dN)
    # ln k = N + ln H; approximate d(ln k)/dN = 1 - eps
    eps_0, _, _, _, _ = obs_at_N(N_k)
    eps_m, _, _, _, _ = obs_at_N(N_k - dN)
    eps_p, _, _, _, _ = obs_at_N(N_k + dN)
    # Exact n_s = 1 + d ln P / d ln k
    ns = 1.0 + (lnP_p - lnP_m) / (2.0 * dN * (1.0 - eps_0))
    # alpha_s = d n_s / d ln k
    d2lnP = (lnP_p - 2.0 * lnP_0 + lnP_m) / (dN * dN)
    alpha_s = d2lnP / (1.0 - eps_0)**2
    # Normalize alpha_R2 to A_S_OBS
    V_end = (1.0 - np.exp(-TWO_B * sol.y[0, -1]))**2
    return {
        "N_star": float(N_star),
        "n_s": float(ns),
        "r": float(r_0),
        "alpha_s": float(alpha_s),
        "V_end_over_V_star": float(V_end / V_star_val),
        "eps_star": float(eps_0),
    }


def compute_higgs_r2_observables_2field(N_star, lam, xi, alpha, h_offset_frac=0.0, compute_fnl=True):
    # Find phi0 so that trajectory has ~ N_star + 5 e-folds
    def N_tot_of_phi0(p0):
        hv = h_valley(p0, lam, xi, alpha)
        h0 = hv * (1.0 + h_offset_frac)
        _, Nt = integrate_trajectory(p0, h0, lam, xi, alpha, max_N=100.0)
        return Nt - (N_star + 5.0)

    # Bracket phi0
    p0 = brentq(N_tot_of_phi0, 4.5, 6.2, xtol=1e-2)
    hv0 = h_valley(p0, lam, xi, alpha)
    h0 = hv0 * (1.0 + h_offset_frac)
    sol, N_end = integrate_trajectory(p0, h0, lam, xi, alpha, max_N=100.0)

    N_arr = sol.t
    N_k = N_end - N_star

    # Track max turn rate and min entropic mass squared between N_k and N_end
    mask = N_arr >= N_k
    omega_list = []
    ms2_list = []
    for i in np.where(mask)[0]:
        _, _, om, ms2 = slow_roll_quantities(
            sol.y[0, i], sol.y[1, i], sol.y[2, i], sol.y[3, i], lam, xi, alpha
        )
        omega_list.append(abs(om))
        ms2_list.append(ms2)
    omega_max = float(np.max(omega_list)) if omega_list else 0.0
    ms2_min = float(np.min(ms2_list)) if ms2_list else 0.0

    # Observables at horizon exit N_k (single-field adiabatic approx corrected by turn)
    def obs_at_N(N_eval):
        phi = np.interp(N_eval, N_arr, sol.y[0])
        h = np.interp(N_eval, N_arr, sol.y[1])
        dp = np.interp(N_eval, N_arr, sol.y[2])
        dh = np.interp(N_eval, N_arr, sol.y[3])
        eps, H2, om, ms2 = slow_roll_quantities(phi, h, dp, dh, lam, xi, alpha)
        P_zeta = H2 / (8.0 * np.pi**2 * eps)
        r = 16.0 * eps
        return eps, r, np.log(P_zeta), H2, phi, h, om, ms2

    dN = 0.1
    eps_0, r_0, lnP_0, H2_0, phi_k, h_k, om_k, ms2_k = obs_at_N(N_k)
    _, _, lnP_m, _, _, _, _, _ = obs_at_N(N_k - dN)
    _, _, lnP_p, _, _, _, _, _ = obs_at_N(N_k + dN)

    ns = 1.0 + (lnP_p - lnP_m) / (2.0 * dN * (1.0 - eps_0))
    alpha_s = (lnP_p - 2.0 * lnP_0 + lnP_m) / (dN * (1.0 - eps_0))**2

    f_NL_local = 0.0
    mf_ratio = 1.0
    if compute_fnl:
        # Multi-field delta-N computation for f_NL^local at N_k
        dphi = 1e-3
        dh_step = max(1e-3 * max(abs(h_k), 1e-2), 1e-4)

        def N_rem(pp, hh):
            _, Nt = integrate_trajectory(pp, hh, lam, xi, alpha, max_N=N_star + 20.0)
            return Nt

        N_0 = N_rem(phi_k, h_k)
        N_pp = N_rem(phi_k + dphi, h_k)
        N_pm = N_rem(phi_k - dphi, h_k)
        N_hp = N_rem(phi_k, h_k + dh_step)
        N_hm = N_rem(phi_k, h_k - dh_step)
        N_ph_pp = N_rem(phi_k + dphi, h_k + dh_step)
        N_ph_pm = N_rem(phi_k + dphi, h_k - dh_step)
        N_ph_mp = N_rem(phi_k - dphi, h_k + dh_step)
        N_ph_mm = N_rem(phi_k - dphi, h_k - dh_step)

        N_p = (N_pp - N_pm) / (2.0 * dphi)
        N_h = (N_hp - N_hm) / (2.0 * dh_step)
        N_pp2 = (N_pp - 2.0 * N_0 + N_pm) / (dphi**2)
        N_hh2 = (N_hp - 2.0 * N_0 + N_hm) / (dh_step**2)
        N_ph2 = (N_ph_pp - N_ph_pm - N_ph_mp + N_ph_mm) / (4.0 * dphi * dh_step)

        e2 = np.exp(TWO_B * phi_k)
        em2 = 1.0 / e2
        N_cov_pp = N_pp2
        N_cov_ph = N_ph2 + B * N_h
        N_cov_hh = N_hh2 - B * em2 * N_p

        Np_up = N_p
        Nh_up = e2 * N_h
        grad2 = N_p * Np_up + N_h * Nh_up
        if grad2 > 1e-12:
            num = Np_up**2 * N_cov_pp + 2.0 * Np_up * Nh_up * N_cov_ph + Nh_up**2 * N_cov_hh
            f_NL_local = (5.0 / 6.0) * num / (grad2**2)
            P_zeta_dN = grad2 * H2_0 / (4.0 * np.pi**2)
            P_zeta_sf = H2_0 / (8.0 * np.pi**2 * eps_0)
            mf_ratio = P_zeta_dN / P_zeta_sf

    r_eff = r_0 / max(mf_ratio, 1.0)

    return {
        "N_star": float(N_star),
        "xi": float(xi),
        "lam": float(lam),
        "alpha_R2": float(alpha),
        "h_offset_frac": float(h_offset_frac),
        "n_s": float(ns),
        "r": float(r_eff),
        "r_adiabatic": float(r_0),
        "alpha_s": float(alpha_s),
        "f_NL_local": float(f_NL_local),
        "omega_max_over_H": float(omega_max),
        "ms2_min_over_H2": float(ms2_min),
        "mf_power_ratio": float(mf_ratio),
        "phi_k": float(phi_k),
        "h_k": float(h_k),
        "N_end": float(N_end),
    }


# ---------------------------------------------------------------------------
# 2. Exact Reheating E-fold Map: N_*(w_reh, T_reh)
# ---------------------------------------------------------------------------
def compute_N_star(w_reh, T_reh_GeV, V_star_GeV4=(1.5e16)**4, rho_end_factor=0.5, g_star=106.75):
    """
    Standard Liddle & Leach (2003) / Dai, Kamionkowski & Wang (2014) formula
    at pivot scale k_* = 0.05 Mpc^-1:
      N_* = 61.4 + (1/4) ln(V_*^2 / (M_P^4 rho_end))
            + ((1 - 3 w_reh) / (12 (1 + w_reh))) ln(rho_reh / rho_end)
            - (1/12) ln(g_star)
    where M_P = 2.435e18 GeV, rho_reh = (pi^2/30) g_star T_reh^4.
    """
    M_P_GeV = 2.435e18
    rho_end = rho_end_factor * V_star_GeV4
    rho_reh = (np.pi**2 / 30.0) * g_star * T_reh_GeV**4
    rho_reh = min(rho_reh, rho_end)
    ln_reh_end = np.log(rho_reh / rho_end)
    term_V = 0.25 * np.log(V_star_GeV4**2 / (M_P_GeV**4 * rho_end))
    term_w = ((1.0 - 3.0 * w_reh) / (12.0 * (1.0 + w_reh))) * ln_reh_end
    term_g = -(1.0 / 12.0) * np.log(g_star)
    # Pivot factor k_* = 0.05 Mpc^-1 gives 61.4 baseline (calibrated so w=1/3 gives ~55.5 for Starobinsky)
    N_star = 61.4 + term_V + term_w + term_g
    return float(N_star)


# ---------------------------------------------------------------------------
# 3. Palatini Higgs-R^2 Exact Single-Field Slow-Roll Integration
#    V_E(h) = lam h^4 / (4 [ (1 + xi h^2)^2 + 4 alpha lam h^4 ])
#    G_hh(h) = (1 + xi h^2) / [ (1 + xi h^2)^2 + 4 alpha lam h^4 ]
# ---------------------------------------------------------------------------
def palatini_higgs_r2(N_star, lam, xi, alpha):
    def V_pal(h):
        f = 1.0 + xi * h * h
        D = f * f + 4.0 * alpha * lam * h**4
        return 0.25 * lam * h**4 / D

    def G_pal(h):
        f = 1.0 + xi * h * h
        D = f * f + 4.0 * alpha * lam * h**4
        return f / D

    def eps_V(h):
        dh = h * 1e-5
        Vp = (V_pal(h + dh) - V_pal(h - dh)) / (2.0 * dh)
        V = V_pal(h)
        G = G_pal(h)
        return 0.5 * (Vp / V)**2 / G

    def eta_V(h):
        dh = h * 1e-4
        V = V_pal(h)
        Vp = (V_pal(h + dh) - V_pal(h - dh)) / (2.0 * dh)
        Vpp = (V_pal(h + dh) - 2.0 * V + V_pal(h - dh)) / (dh**2)
        G = G_pal(h)
        Gp = (G_pal(h + dh) - G_pal(h - dh)) / (2.0 * dh)
        # Covariant second derivative in 1D: V_{;hh} = V'' - (1/2)(G'/G) V'
        V_cov_hh = Vpp - 0.5 * (Gp / G) * Vp
        return (V_cov_hh / V) / G

    # Find h_end where eps_V = 1
    # For large xi or alpha, h_end ~ O(1/sqrt(xi)) or O((alpha*lam)^(-1/4))
    h_scale = min(1.0 / np.sqrt(max(xi, 1e-6)), (4.0 * alpha * lam)**(-0.25))
    h_grid = np.geomspace(h_scale * 1e-3, h_scale * 100.0, 2000)
    eps_grid = np.array([eps_V(hh) for hh in h_grid])
    # Find crossing from >1 to <1
    h_end = None
    for i in range(len(h_grid) - 1):
        if eps_grid[i] >= 1.0 and eps_grid[i + 1] < 1.0:
            h_end = brentq(lambda x: eps_V(x) - 1.0, h_grid[i], h_grid[i + 1], xtol=1e-10)
            break
    if h_end is None:
        h_end = h_grid[0]

    # Integrate dN/dh = sqrt(G / (2 eps_V)) from h_end upwards
    # Use log variable u = ln(h) for numerical stability across large field values
    def dN_du(u, N_arr):
        h = np.exp(u)
        e = eps_V(h)
        g = G_pal(h)
        return [h * np.sqrt(g / (2.0 * max(e, 1e-30)))]

    def hit_Nstar(u, N_arr):
        return N_arr[0] - N_star

    hit_Nstar.terminal = True
    hit_Nstar.direction = 1

    sol = solve_ivp(
        dN_du,
        (np.log(h_end), np.log(h_end) + 25.0),
        [0.0],
        events=hit_Nstar,
        method="RK45",
        rtol=1e-9,
        atol=1e-11,
        max_step=0.05,
    )
    h_k = float(np.exp(sol.t[-1]))
    eps_k = float(eps_V(h_k))
    eta_k = float(eta_V(h_k))
    ns = 1.0 - 6.0 * eps_k + 2.0 * eta_k
    r = 16.0 * eps_k
    # Approximate alpha_s via finite diff in N
    du = 1e-3
    def ns_at_u(uu):
        hh = np.exp(uu)
        return 1.0 - 6.0 * eps_V(hh) + 2.0 * eta_V(hh)
    dN_du_k = dN_du(np.log(h_k), [0.0])[0]
    alpha_s = (ns_at_u(np.log(h_k) + du) - ns_at_u(np.log(h_k) - du)) / (2.0 * du * dN_du_k)
    # Effective plateau height and CMB amplitude check
    V_k = V_pal(h_k)
    A_s_k = V_k / (24.0 * np.pi**2 * eps_k)
    return {
        "N_star": float(N_star),
        "xi": float(xi),
        "lam": float(lam),
        "alpha_R2": float(alpha),
        "n_s": float(ns),
        "r": float(r),
        "alpha_s": float(alpha_s),
        "eps_star": float(eps_k),
        "eta_star": float(eta_k),
        "h_star_MP": float(h_k),
        "A_s_computed": float(A_s_k),
    }


def main():
    print("=== PART 2(a): Preheating / Reheating w_reh Scan (Metric Higgs-R^2 vs Starobinsky) ===")
    w_list = [0.0, 1.0/6.0, 1.0/3.0, 0.5, 1.0]
    # Representative reheating temperatures: high (1e15 GeV), intermediate (1e9 GeV), low EW/BBN-safe (1e2 GeV, 1e-2 GeV)
    T_reh_list = [1e15, 1e9, 1e2, 0.01]
    alpha_star = 4.93e8
    # Baseline Higgs-R^2 attractor parameters (moderate xi = 10, lam = 0.01)
    xi_att = 10.0
    lam_att = 0.01

    preheat_rows = []
    # Also compute direct N_star grid for clean comparison
    print("\nFixed N_* comparison (Pure Starobinsky vs Metric Higgs-R^2):")
    for N_s in [50.0, 55.0, 58.0, 60.0, 62.0, 65.0]:
        st = compute_single_field_starobinsky_observables(N_s, alpha_star)
        t_dr6 = (st["n_s"] - N_S_PACT_DR6) / SIG_PACT_DR6
        t_lb = (st["n_s"] - N_S_PACT_LB) / SIG_PACT_LB
        print(f"  N_* = {N_s:4.1f} | Starobinsky: n_s={st['n_s']:.5f}, r={st['r']:.5f}, "
              f"alpha_s={st['alpha_s']:.6f} | DR6={t_dr6:+.2f}sig | LB={t_lb:+.2f}sig")

    print("\nExact N_*(w_reh, T_reh) mapping (V_*^(1/4) ~ 1.5e16 GeV, k_* = 0.05 Mpc^-1):")
    for w in w_list:
        for T_reh in T_reh_list:
            Ns = compute_N_star(w, T_reh)
            # Clip only if unphysically low/high
            st = compute_single_field_starobinsky_observables(Ns, alpha_star)
            hr2 = compute_higgs_r2_observables_2field(Ns, lam=lam_att, xi=xi_att, alpha=alpha_star, h_offset_frac=0.0, compute_fnl=False)
            t_dr6_hr2 = (hr2["n_s"] - N_S_PACT_DR6) / SIG_PACT_DR6
            t_lb_hr2 = (hr2["n_s"] - N_S_PACT_LB) / SIG_PACT_LB
            dr_vs_star = hr2["r"] - st["r"]
            row = {
                "w_reh": round(w, 4),
                "T_reh_GeV": T_reh,
                "N_star": Ns,
                "star_n_s": st["n_s"],
                "star_r": st["r"],
                "hr2_n_s": hr2["n_s"],
                "hr2_r": hr2["r"],
                "hr2_alpha_s": hr2["alpha_s"],
                "delta_r_vs_star": dr_vs_star,
                "tension_PACT_DR6_sigma": t_dr6_hr2,
                "tension_PACT_LB_sigma": t_lb_hr2,
                "resolves_PACT_LB_1p5sig": abs(t_lb_hr2) <= 1.5,
                "litebird_distinguishable": abs(dr_vs_star) >= 2.0 * SIG_R_LITEBIRD,
            }
            preheat_rows.append(row)
            if T_reh in (1e15, 1e9, 1e2):
                print(f"  w={w:4.2f}, T_reh={T_reh:7.1e} GeV -> N_*={Ns:5.2f} | "
                      f"n_s={hr2['n_s']:.5f}, r={hr2['r']:.5f}, dr_star={dr_vs_star:+.5f} | "
                      f"DR6={t_dr6_hr2:+.2f}sig, LB={t_lb_hr2:+.2f}sig")

    print("\n=== PART 2(b): Non-Attractor Off-Valley Initial Conditions (Metric Higgs-R^2) ===")
    off_valley_rows = []
    # Small xi in {0.1, 1.0, 10.0}, h_offset in {0.5, 1.0, 2.0}
    for xi_v in [0.1, 1.0, 10.0]:
        for h_off in [0.5, 1.0, 2.0]:
            res = compute_higgs_r2_observables_2field(
                55.0, lam=0.01, xi=xi_v, alpha=alpha_star, h_offset_frac=h_off
            )
            st55 = compute_single_field_starobinsky_observables(55.0, alpha_star)
            res["delta_r_vs_star"] = res["r"] - st55["r"]
            res["delta_ns_vs_star"] = res["n_s"] - st55["n_s"]
            res["tension_PACT_LB_sigma"] = (res["n_s"] - N_S_PACT_LB) / SIG_PACT_LB
            off_valley_rows.append(res)
            print(f"  xi={xi_v:4.1f}, h_off={h_off:3.1f} | n_s={res['n_s']:.5f}, r={res['r']:.5f}, "
                  f"alpha_s={res['alpha_s']:.6f}, f_NL^loc={res['f_NL_local']:+.4f}, "
                  f"omega_max/H={res['omega_max_over_H']:.3f}, ms2_min/H2={res['ms2_min_over_H2']:.3f}, "
                  f"mf_ratio={res['mf_power_ratio']:.4f}")

    print("\n=== PART 2(c): Palatini vs Metric Higgs-R^2 Comparison (N_* = 55 and 60) ===")
    pal_rows = []
    st55 = compute_single_field_starobinsky_observables(55.0, alpha_star)
    st60 = compute_single_field_starobinsky_observables(60.0, alpha_star)
    for N_s, st_ref in [(55.0, st55), (60.0, st60)]:
        for xi_p, alpha_p, lam_p in [
            (10.0, 4.93e8, 0.01),
            (100.0, 4.93e8, 0.01),
            (1e3, 4.93e8, 0.01),
            (1e4, 0.0, 0.01),       # pure Palatini Higgs (CMB-normalized xi ~ 1e4)
            (5e3, 1.0e8, 0.01),     # Palatini Higgs-R^2
        ]:
            p_res = palatini_higgs_r2(N_s, lam=lam_p, xi=xi_p, alpha=alpha_p)
            p_res["model"] = "Palatini_Higgs" if alpha_p == 0 else "Palatini_Higgs_R2"
            p_res["delta_r_vs_star"] = p_res["r"] - st_ref["r"]
            p_res["tension_PACT_DR6_sigma"] = (p_res["n_s"] - N_S_PACT_DR6) / SIG_PACT_DR6
            p_res["tension_PACT_LB_sigma"] = (p_res["n_s"] - N_S_PACT_LB) / SIG_PACT_LB
            p_res["litebird_distinguishable"] = abs(p_res["delta_r_vs_star"]) >= 2.0 * SIG_R_LITEBIRD
            pal_rows.append(p_res)
            print(f"  N_*={N_s:4.1f}, xi={xi_p:6.0f}, alpha={alpha_p:7.2e} | n_s={p_res['n_s']:.5f}, "
                  f"r={p_res['r']:.3e}, dr_star={p_res['delta_r_vs_star']:+.5f}, "
                  f"LB={p_res['tension_PACT_LB_sigma']:+.2f}sig, A_s={p_res['A_s_computed']:.2e}")

    # Save CSV and JSON
    with open("preheating_observables.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(preheat_rows[0].keys()))
        w.writeheader()
        w.writerows(preheat_rows)

    with open("off_valley_2field.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(off_valley_rows[0].keys()))
        w.writeheader()
        w.writerows(off_valley_rows)

    with open("palatini_vs_metric.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pal_rows[0].keys()))
        w.writeheader()
        w.writerows(pal_rows)

    summary = {
        "observational_targets": {
            "P_ACT_DR6": {"n_s": N_S_PACT_DR6, "sigma": SIG_PACT_DR6},
            "P_ACT_LB": {"n_s": N_S_PACT_LB, "sigma": SIG_PACT_LB},
            "A_s": A_S_OBS,
            "LiteBIRD_sigma_r": SIG_R_LITEBIRD,
        },
        "starobinsky_benchmarks": {
            "N_50": compute_single_field_starobinsky_observables(50.0, alpha_star),
            "N_55": st55,
            "N_60": st60,
            "N_65": compute_single_field_starobinsky_observables(65.0, alpha_star),
        },
        "part_2a_preheating": preheat_rows,
        "part_2b_off_valley": off_valley_rows,
        "part_2c_palatini": pal_rows,
    }
    with open("higgs_r2_inflation_ms.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved higgs_r2_inflation_ms.json and CSV tables.")


if __name__ == "__main__":
    main()
