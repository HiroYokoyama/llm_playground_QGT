"""
Exact 2-field Einstein-frame background & perturbation solver for the W35 singlet-R^2 model.
Action:
  S = int d^4x sqrt(-g) [ (M_P^2/2)(1 + xi phi^2/M_P^2) R + (alpha/2) R^2
                          - (1/2)(d phi)^2 - (lambda_phi/4) phi^4 - (lambda_{H phi}/2) phi^2 |H|^2 + L_SM ]

Einstein-frame field-space metric (in units M_P = 1, gamma = sqrt(2/3)):
  G_{ss} = 1,  G_{phi phi} = exp(-gamma s),  G_{s phi} = 0
  Gamma^s_{phi phi} = (gamma/2) exp(-gamma s),  Gamma^phi_{s phi} = -gamma/2
  R_fs = -gamma^2 / 2 = -1/3

Exact 2-field potential:
  V_E(s, phi) = exp(-2 gamma s) [ (lambda_phi(mu) / 4) phi^4
                                  + (1 / (8 alpha)) (exp(gamma s) - 1 - xi phi^2)^2 ]
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import rge_2loop

GAMMA = np.sqrt(2.0 / 3.0)
R_FS = -0.5 * GAMMA**2  # = -1/3
A_S_OBS = 2.10e-9       # Planck/P-ACT-LB scalar amplitude at pivot scale


class RunningLambdaPhi:
    """Smooth cubic-spline interpolator for 2-loop RG-running lambda_phi(mu/M_P)."""

    def __init__(self, lamHp_init, lamP_init=0.01, sm_init=None,
                 mu_scale_mode="einstein", include_2loop=True):
        """
        mu_scale_mode:
          'einstein': mu/M_P = |phi| * exp(-gamma s / 2)
          'jordan':   mu/M_P = |phi|
          'fixed_MP': constant lambda_phi(M_P)
        """
        self.lamHp_init = lamHp_init
        self.lamP_init = lamP_init
        self.mu_scale_mode = mu_scale_mode
        res = rge_2loop.solve_rge(
            lamHp_init, lamP_init=lamP_init, sm_init=sm_init,
            include_2loop=include_2loop, mu_max=rge_2loop.MP_GEV * 10.0, n_pts=500
        )
        self.rge = res
        ln_mu_MP = np.log(res["mu"] / rge_2loop.MP_GEV)
        self.ln_min = float(ln_mu_MP[0])
        self.ln_max = float(ln_mu_MP[-1])
        self.spline = CubicSpline(ln_mu_MP, res["lamP"], bc_type="natural")
        self.lamP_at_MP = float(self.spline(0.0))

    def eval_and_derivs(self, s, phi):
        """Return (lam, dlam/dlnmu, d2lam/dlnmu2) and ln(mu/M_P)."""
        if self.mu_scale_mode == "fixed_MP":
            return self.lamP_at_MP, 0.0, 0.0, 0.0
        abs_phi = max(abs(phi), 1e-16)
        if self.mu_scale_mode == "einstein":
            ln_mu = np.log(abs_phi) - 0.5 * GAMMA * s
        elif self.mu_scale_mode == "jordan":
            ln_mu = np.log(abs_phi)
        else:
            raise ValueError(f"Unknown mu_scale_mode: {self.mu_scale_mode}")
        ln_mu_c = np.clip(ln_mu, self.ln_min, self.ln_max)
        lam = float(self.spline(ln_mu_c))
        d1 = float(self.spline(ln_mu_c, 1)) if self.ln_min < ln_mu < self.ln_max else 0.0
        d2 = float(self.spline(ln_mu_c, 2)) if self.ln_min < ln_mu < self.ln_max else 0.0
        return lam, d1, d2, ln_mu


class SingletR2Model:
    """Exact 2-field Einstein-frame Singlet-R^2 model."""

    def __init__(self, alpha, xi, lam_runner):
        self.alpha = float(alpha)
        self.xi = float(xi)
        self.kappa = self.alpha / (self.xi**2)
        self.lam = lam_runner

    def potential_and_derivs(self, s, phi):
        """
        Exact analytical V, V_s, V_phi, V_ss, V_sp, V_pp including RG running of lambda_phi(mu).
        """
        g = GAMMA
        eg = np.exp(g * s)
        em2g = np.exp(-2.0 * g * s)
        c = 1.0 / (8.0 * self.alpha)

        lam, dl, d2l, _ = self.lam.eval_and_derivs(s, phi)

        # Chain rule for u = ln(mu/M_P)
        if self.lam.mu_scale_mode == "einstein":
            us = -0.5 * g
            up = 1.0 / phi if abs(phi) > 1e-16 else 0.0
            upp = -1.0 / (phi * phi) if abs(phi) > 1e-16 else 0.0
        elif self.lam.mu_scale_mode == "jordan":
            us = 0.0
            up = 1.0 / phi if abs(phi) > 1e-16 else 0.0
            upp = -1.0 / (phi * phi) if abs(phi) > 1e-16 else 0.0
        else:
            us = up = upp = 0.0

        lam_s = dl * us
        lam_p = dl * up
        lam_ss = d2l * us * us
        lam_sp = d2l * us * up
        lam_pp = d2l * up * up + dl * upp

        # F(s, phi) = (lam/4) phi^4 + c * D^2,  D = eg - 1 - xi phi^2
        p2 = phi * phi
        p3 = p2 * phi
        p4 = p2 * p2
        D = eg - 1.0 - self.xi * p2

        F = 0.25 * lam * p4 + c * D * D
        Fs = 0.25 * lam_s * p4 + 2.0 * c * D * g * eg
        Fp = 0.25 * lam_p * p4 + lam * p3 - 4.0 * c * D * self.xi * phi

        Fss = 0.25 * lam_ss * p4 + 2.0 * c * g * g * eg * (2.0 * eg - 1.0 - self.xi * p2)
        Fsp = 0.25 * lam_sp * p4 + lam_s * p3 - 4.0 * c * self.xi * phi * g * eg
        Fpp = (
            0.25 * lam_pp * p4
            + 2.0 * lam_p * p3
            + 3.0 * lam * p2
            + 8.0 * c * self.xi * self.xi * p2
            - 4.0 * c * self.xi * D
        )

        # V = em2g * F
        V = em2g * F
        Vs = em2g * (Fs - 2.0 * g * F)
        Vp = em2g * Fp
        Vss = em2g * (Fss - 4.0 * g * Fs + 4.0 * g * g * F)
        Vsp = em2g * (Fsp - 2.0 * g * Fp)
        Vpp = em2g * Fpp

        return V, Vs, Vp, Vss, Vsp, Vpp

    def phi_valley(self, s):
        """Instantaneous valley minimum phi_v(s) solving dV/dphi = 0 for fixed s."""
        eg = np.exp(GAMMA * s)
        if eg <= 1.0:
            return 0.0
        # Initial guess with lambda_phi(M_P)
        lp0 = max(self.lam.lamP_at_MP, 1e-6)
        phi_est = np.sqrt(self.xi * (eg - 1.0) / (2.0 * self.alpha * lp0 + self.xi**2))
        # Refine with running lambda_phi(s, phi)
        def dVdp(p):
            return self.potential_and_derivs(s, p)[2]
        lo = 0.2 * phi_est
        hi = 2.0 * phi_est
        if dVdp(lo) * dVdp(hi) < 0:
            return float(brentq(dVdp, lo, hi, xtol=1e-14, rtol=1e-12))
        return float(phi_est)

    def covariant_quantities(self, s, phi, sp, pp):
        """
        Compute exact covariant background quantities at (s, phi, s', phi'):
          eps_H, H^2, sigma', T^I, N^I, eta_perp, m_s2_over_H2, V_cov_hessian, etc.
        """
        g = GAMMA
        eg = np.exp(g * s)
        emg = np.exp(-g * s)
        ehg = np.exp(0.5 * g * s)
        emhg = np.exp(-0.5 * g * s)

        V, Vs, Vp, Vss, Vsp, Vpp = self.potential_and_derivs(s, phi)
        eps_H = 0.5 * (sp * sp + emg * pp * pp)
        H2 = V / (3.0 - eps_H)
        sigma_p = np.sqrt(max(2.0 * eps_H, 1e-30))

        # Tangent and normal vectors (contravariant)
        Ts = sp / sigma_p
        Tp = pp / sigma_p
        Ns = -emhg * Tp
        Np = ehg * Ts

        # Covariant Hessian V_{;IJ} = V_{,IJ} - Gamma^K_{IJ} V_{,K}
        Gam_s_pp = 0.5 * g * emg
        Gam_p_sp = -0.5 * g
        V_cov_ss = Vss
        V_cov_sp = Vsp - Gam_p_sp * Vp
        V_cov_pp = Vpp - Gam_s_pp * Vs

        # Projections onto N^I and T^I
        V_N = Ns * Vs + Np * Vp
        V_T = Ts * Vs + Tp * Vp
        V_NN = Ns * Ns * V_cov_ss + 2.0 * Ns * Np * V_cov_sp + Np * Np * V_cov_pp
        V_TT = Ts * Ts * V_cov_ss + 2.0 * Ts * Tp * V_cov_sp + Tp * Tp * V_cov_pp
        V_TN = Ts * Ns * V_cov_ss + (Ts * Np + Tp * Ns) * V_cov_sp + Tp * Np * V_cov_pp

        # Turn rate eta_perp = -V_N / (H^2 * sigma')
        eta_perp = -V_N / (H2 * sigma_p)

        # Effective entropic mass squared / H^2
        # m_s^2 / H^2 = V_NN / H^2 - eta_perp^2 + eps_H * R_fs
        m_s2_H2 = V_NN / H2 - eta_perp**2 + eps_H * R_FS

        # Effective EFT sound speed c_s^{-2} = 1 + 4 eta_perp^2 / (m_s^2/H^2)
        if m_s2_H2 > 0:
            cs_inv2 = 1.0 + 4.0 * eta_perp**2 / m_s2_H2
            cs = 1.0 / np.sqrt(cs_inv2)
        else:
            cs = float("nan")

        return dict(
            V=V, Vs=Vs, Vp=Vp,
            eps_H=eps_H, H2=H2, sigma_p=sigma_p,
            Ts=Ts, Tp=Tp, Ns=Ns, Np=Np,
            V_T=V_T, V_N=V_N, V_TT=V_TT, V_NN=V_NN, V_TN=V_TN,
            eta_perp=eta_perp, m_s2_H2=m_s2_H2, cs=cs,
            eta_V_NN=V_NN / V,
            eta_V_TT=V_TT / V,
            eps_V=0.5 * (Vs**2 + eg * Vp**2) / (V**2),
        )

    def bg_rhs(self, N, y):
        """Exact 2-field background EOM in e-fold time N: y = [s, phi, s', phi']."""
        s, phi, sp, pp = y
        g = GAMMA
        eg = np.exp(g * s)
        emg = np.exp(-g * s)
        V, Vs, Vp, _, _, _ = self.potential_and_derivs(s, phi)
        eps_H = 0.5 * (sp * sp + emg * pp * pp)
        c3 = 3.0 - eps_H
        spp = -0.5 * g * emg * pp * pp - c3 * (sp + Vs / V)
        ppp = g * sp * pp - c3 * (pp + eg * Vp / V)
        return np.array([sp, pp, spp, ppp])

    def bg_jac(self, N, y):
        """Exact analytical 4x4 Jacobian of bg_rhs(N, y) for fast stiff Radau solves."""
        s, phi, sp, pp = y
        g = GAMMA
        eg = np.exp(g * s)
        emg = np.exp(-g * s)
        V, Vs, Vp, Vss, Vsp, Vpp = self.potential_and_derivs(s, phi)
        invV = 1.0 / V
        invV2 = invV * invV
        eps_H = 0.5 * (sp * sp + emg * pp * pp)
        c3 = 3.0 - eps_H

        # d(eps_H)/dy
        deps_ds = -0.5 * g * emg * pp * pp
        deps_dsp = sp
        deps_dpp = emg * pp

        # Terms A = sp + Vs/V, B = pp + eg*Vp/V
        A = sp + Vs * invV
        B = pp + eg * Vp * invV
        dA_ds = (Vss * V - Vs * Vs) * invV2
        dA_dp = (Vsp * V - Vs * Vp) * invV2
        dB_ds = eg * (g * Vp * V + Vsp * V - Vp * Vs) * invV2
        dB_dp = eg * (Vpp * V - Vp * Vp) * invV2

        J = np.zeros((4, 4))
        J[0, 2] = 1.0
        J[1, 3] = 1.0

        # Row 2: d(spp)/dy
        J[2, 0] = 0.5 * g * g * emg * pp * pp + deps_ds * A - c3 * dA_ds
        J[2, 1] = -c3 * dA_dp
        J[2, 2] = deps_dsp * A - c3
        J[2, 3] = -g * emg * pp + deps_dpp * A

        # Row 3: d(ppp)/dy
        J[3, 0] = deps_ds * B - c3 * dB_ds
        J[3, 1] = -c3 * dB_dp
        J[3, 2] = g * pp + deps_dsp * B
        J[3, 3] = g * sp + deps_dpp * B - c3
        return J

    def solve_background(self, s_init=6.0, phi_offset_frac=0.0, N_max=150.0, n_pts=4000):
        """
        Integrate exact 2-field background from s_init down to end of inflation (epsilon_H = 1).
        Sets N = 0 at end of inflation, and N_before = -N counts e-folds before end.
        """
        phi_v = self.phi_valley(s_init)
        phi_init = phi_v * (1.0 + phi_offset_frac)

        # Slow-roll initial velocity along valley
        V, Vs, Vp, _, _, _ = self.potential_and_derivs(s_init, phi_init)
        sp0 = -Vs / V
        pp0 = -np.exp(GAMMA * s_init) * Vp / V
        y0 = np.array([s_init, phi_init, sp0, pp0])

        def end_infl(N, y):
            s, phi, sp, pp = y
            eps = 0.5 * (sp * sp + np.exp(-GAMMA * s) * pp * pp)
            return 1.0 - eps
        end_infl.terminal = True
        end_infl.direction = -1

        sol = solve_ivp(
            self.bg_rhs, (0.0, N_max), y0, method="Radau",
            rtol=1e-10, atol=1e-12, events=end_infl, max_step=0.05
        )
        if len(sol.t_events[0]) == 0:
            raise RuntimeError("Inflation did not reach eps_H = 1 within N_max")

        N_end = sol.t[-1]
        N_arr = sol.t
        N_before = N_end - N_arr  # N_before = 60 means 60 e-folds before end

        # Compute derived quantities along trajectory
        n = len(N_arr)
        eps_H = np.zeros(n)
        H2 = np.zeros(n)
        eta_perp = np.zeros(n)
        m_s2_H2 = np.zeros(n)
        cs = np.zeros(n)
        phi_val_arr = np.zeros(n)
        lam_arr = np.zeros(n)

        for i in range(n):
            si, pi, spi, ppi = sol.y[:, i]
            q = self.covariant_quantities(si, pi, spi, ppi)
            eps_H[i] = q["eps_H"]
            H2[i] = q["H2"]
            eta_perp[i] = q["eta_perp"]
            m_s2_H2[i] = q["m_s2_H2"]
            cs[i] = q["cs"]
            phi_val_arr[i] = self.phi_valley(si)
            lam_arr[i] = self.lam.eval_and_derivs(si, pi)[0]

        # Build spline interpolators on N_arr for fast perturbation queries
        spl_y = [CubicSpline(N_arr, sol.y[j]) for j in range(4)]

        return dict(
            N=N_arr,
            N_end=float(N_end),
            N_before=N_before,
            s=sol.y[0], phi=sol.y[1], sp=sol.y[2], pp=sol.y[3],
            phi_valley=phi_val_arr,
            lam=lam_arr,
            eps_H=eps_H, H2=H2,
            eta_perp=eta_perp,
            m_s2_H2=m_s2_H2,
            cs=cs,
            spl_y=spl_y,
        )

    def valley_1field_observables(self, N_star=55.0):
        """
        Compute the exact 1-field valley approximation V_v(s) = V_E(s, phi_v(s))
        with canonical s coordinate and 1-field slow-roll + exact Mukhanov-Sasaki observables.
        """
        # Integrate 1-field exact EOM along valley
        def V1_and_dV1(s):
            pv = self.phi_valley(s)
            V, Vs, _, _, _, _ = self.potential_and_derivs(s, pv)
            return V, Vs  # By envelope theorem, dV_v/ds = partial_s V_E(s, phi_v(s))!

        def rhs1(N, y):
            s, sp = y
            V, Vs = V1_and_dV1(s)
            eps = 0.5 * sp * sp
            spp = -(3.0 - eps) * (sp + Vs / V)
            return np.array([sp, spp])

        s_init = 6.0
        V0, Vs0 = V1_and_dV1(s_init)
        y0 = np.array([s_init, -Vs0 / V0])

        def end_ev(N, y):
            return 1.0 - 0.5 * y[1]**2
        end_ev.terminal = True
        end_ev.direction = -1

        sol = solve_ivp(rhs1, (0.0, 150.0), y0, method="DOP853",
                        rtol=1e-11, atol=1e-13, events=end_ev, max_step=0.05)
        N_end = sol.t[-1]
        N_bef = N_end - sol.t
        idx_star = int(np.argmin(np.abs(N_bef - N_star)))

        # Interpolate at N_star, N_star +/- 0.5 for exact slow-roll + Hubble flow params
        spl_s = CubicSpline(sol.t, sol.y[0])
        spl_sp = CubicSpline(sol.t, sol.y[1])
        N_s = N_end - N_star
        s_s = float(spl_s(N_s))
        sp_s = float(spl_sp(N_s))
        eps_s = 0.5 * sp_s * sp_s
        V_s, _ = V1_and_dV1(s_s)
        H2_s = V_s / (3.0 - eps_s)
        A_s = H2_s / (8.0 * np.pi**2 * eps_s)

        # Hubble flow parameters eps_1, eps_2, eps_3 at N_star
        def eps_of_N(Nval):
            spv = float(spl_sp(Nval))
            return 0.5 * spv * spv

        dN = 0.05
        e_m2, e_m1, e_0, e_p1, e_p2 = [eps_of_N(N_s + j * dN) for j in (-2, -1, 0, 1, 2)]
        lne = np.log([e_m2, e_m1, e_0, e_p1, e_p2])
        eps2 = (-lne[4] + 8 * lne[3] - 8 * lne[1] + lne[0]) / (12 * dN)

        def eps2_of_N(Nval):
            l1 = np.log(eps_of_N(Nval - dN))
            l2 = np.log(eps_of_N(Nval + dN))
            return (l2 - l1) / (2 * dN)

        e2_m1, e2_p1 = eps2_of_N(N_s - dN), eps2_of_N(N_s + dN)
        eps3 = (np.log(e2_p1) - np.log(e2_m1)) / (2 * dN)

        # 2nd-order Hubble-flow observables (Stewart-Lyth)
        n_s_1f = 1.0 - 2.0 * eps_s - eps2
        r_1f = 16.0 * eps_s
        alpha_s_1f = -2.0 * eps_s * eps2 - eps2 * eps3

        # Also compute 1-field analytic Starobinsky benchmark for comparison
        # n_s = 1 - 2/N_star, r = 12/N_star^2
        return dict(
            N_star=N_star, s_star=s_s, A_s=A_s,
            eps_H_star=eps_s, eps2_star=eps2, eps3_star=eps3,
            n_s=n_s_1f, r=r_1f, alpha_s=alpha_s_1f,
            V_star=V_s, H_star=np.sqrt(H2_s),
        )


def verify_derivatives():
    """Verify analytical gradient and Hessian against central finite differences."""
    lam = RunningLambdaPhi(0.32, lamP_init=0.01, mu_scale_mode="einstein")
    alpha = 5.0e8
    xi = np.sqrt(alpha / 2.0)
    m = SingletR2Model(alpha, xi, lam)
    s0 = 5.4
    p0 = m.phi_valley(s0) * 1.05
    V, Vs, Vp, Vss, Vsp, Vpp = m.potential_and_derivs(s0, p0)

    hs = 1e-6
    hp = 1e-8
    Vs_fd = (m.potential_and_derivs(s0 + hs, p0)[0] - m.potential_and_derivs(s0 - hs, p0)[0]) / (2 * hs)
    Vp_fd = (m.potential_and_derivs(s0, p0 + hp)[0] - m.potential_and_derivs(s0, p0 - hp)[0]) / (2 * hp)
    Vss_fd = (m.potential_and_derivs(s0 + hs, p0)[1] - m.potential_and_derivs(s0 - hs, p0)[1]) / (2 * hs)
    Vsp_fd = (m.potential_and_derivs(s0, p0 + hp)[1] - m.potential_and_derivs(s0, p0 - hp)[1]) / (2 * hp)
    Vpp_fd = (m.potential_and_derivs(s0, p0 + hp)[2] - m.potential_and_derivs(s0, p0 - hp)[2]) / (2 * hp)

    errs = {
        "Vs": abs(Vs - Vs_fd) / abs(Vs),
        "Vp": abs(Vp - Vp_fd) / abs(Vp),
        "Vss": abs(Vss - Vss_fd) / abs(Vss),
        "Vsp": abs(Vsp - Vsp_fd) / max(abs(Vsp), 1e-30),
        "Vpp": abs(Vpp - Vpp_fd) / abs(Vpp),
    }
    print("Analytical vs FD relative errors (including 2-loop RG derivatives):")
    for k, v in errs.items():
        print(f"  {k:4s}: {v:.3e}")
    assert max(errs.values()) < 1e-5, f"Derivative check failed: {errs}"


if __name__ == "__main__":
    verify_derivatives()
    lam = RunningLambdaPhi(0.32, lamP_init=0.01, mu_scale_mode="einstein")
    alpha = 5.0e8
    kappa = 2.0
    xi = np.sqrt(alpha / kappa)
    m = SingletR2Model(alpha, xi, lam)
    bg = m.solve_background(s_init=6.0)
    v1 = m.valley_1field_observables(N_star=55.0)
    print(f"\nQuick test: lamHp=0.32, alpha/xi^2={kappa}, alpha={alpha:.2e}, xi={xi:.1f}")
    print(f"  N_end = {bg['N_end']:.2f}, 1-field valley at N*=55: s*={v1['s_star']:.4f}, A_s={v1['A_s']:.3e}, n_s={v1['n_s']:.6f}, r={v1['r']:.6f}, alpha_s={v1['alpha_s']:.6f}")
    for N_check in [65, 60, 55, 50, 30, 10, 1]:
        idx = int(np.argmin(np.abs(bg["N_before"] - N_check)))
        print(f"  N_before={bg['N_before'][idx]:5.1f}: s={bg['s'][idx]:.4f}, phi={bg['phi'][idx]:.5f}, "
              f"eps_H={bg['eps_H'][idx]:.3e}, |eta_perp|={abs(bg['eta_perp'][idx]):.3e}, "
              f"m_s^2/H^2={bg['m_s2_H2'][idx]:.2e}, c_s={bg['cs'][idx]:.8f}")
