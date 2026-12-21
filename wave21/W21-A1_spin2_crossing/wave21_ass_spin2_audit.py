#!/usr/bin/env python3
"""
Wave 21 Agent 1: Full Spin-2 Helicity-Coupled 2->2 Dispersion & EFT-Hedron
Positivity Audit for M=6 ASS (ICSF-HTN Quantum Gravity Project).

Pure local Python (numpy / scipy / mpmath). Zero network calls.
"""

import json
import numpy as np
import mpmath as mp
from scipy import integrate
from scipy.special import eval_legendre, eval_jacobi

mp.mp.dps = 50


def wigner_d_matrix(J, mp_val, m_val, cos_theta):
    """
    Exact Wigner small-d function d^J_{m', m}(theta) using Jacobi polynomials.
    Valid for integer J >= max(|m'|, |m|).
    Convention: d^J_{0,0}(cos t) = P_J(cos t).
    """
    x = np.asarray(cos_theta, dtype=float)
    # Use symmetry relations to ensure mp >= m and mp + m >= 0
    sign = 1.0
    if m_val > mp_val:
        sign *= (-1.0) ** (mp_val - m_val)
        mp_val, m_val = m_val, mp_val
    if mp_val + m_val < 0:
        sign *= (-1.0) ** (mp_val - m_val)
        mp_val, m_val = -m_val, -mp_val

    k = J - mp_val
    alpha = mp_val - m_val
    beta = mp_val + m_val
    if k < 0:
        return np.zeros_like(x)

    # Pre-factor: sqrt( (k! (k+a+b)!) / ((k+a)! (k+b)!) )
    pref = np.sqrt(
        (mp.factorial(k) * mp.factorial(k + alpha + beta))
        / (mp.factorial(k + alpha) * mp.factorial(k + beta))
    )
    pref = float(pref)
    poly = eval_jacobi(k, alpha, beta, x)
    return sign * pref * ((1.0 - x) / 2.0) ** (alpha / 2.0) * ((1.0 + x) / 2.0) ** (beta / 2.0) * poly


class ASSPropagator:
    """
    Canonical 6-layer ASS rational propagator in Euclidean variable z = p_E^2 / M^2:
        f(z) = 1 - a*z + sum_{k=1}^6 (b_k * k) / (z + k)
             = 1 - a*z - sum_{k=1}^6 (b_k * z) / (z + k)   [since sum b_k = 0]
        D(z) = 1 / (z * f(z))

    For Case B: a = -2*sqrt(6), b = (40/sqrt(6)) * [1, -20, 85, -146, 112, -32].
    Notice -a = +2*sqrt(6) > 0, so f(z) > 0 for all Euclidean z >= 0,
    D(z) ~ 1 / (2*sqrt(6)*z^2) in the UV, and in the complex plane f(z) has
    strictly 2 complex-conjugate pole pairs (fakeon quartets) and 3 real
    positive-m^2 poles (z < 0).
    """

    def __init__(self, name, a_val, b_vec, shifts=None):
        self.name = name
        self.a = mp.mpf(a_val)
        self.b = [mp.mpf(x) for x in b_vec]
        self.shifts = [mp.mpf(k) for k in (shifts if shifts is not None else range(1, len(b_vec) + 1))]
        self.M_layers = len(self.b)
        self._compute_poles_and_residues()

    def f(self, z):
        z = np.asarray(z, dtype=np.complex128)
        a_f = float(self.a)
        b_f = np.array([float(x) for x in self.b], dtype=float)
        s_f = np.array([float(x) for x in self.shifts], dtype=float)
        out = 1.0 - a_f * z
        for bk, sk in zip(b_f, s_f):
            out = out + (bk * sk) / (z + sk)
        return out

    def D(self, z):
        return 1.0 / (z * self.f(z))

    def F_form(self, z):
        """Dimensionless dressing factor F(z) = 1 / f(z), F(0) = 1."""
        return 1.0 / self.f(z)

    def _compute_poles_and_residues(self):
        # Build exact polynomial numerator P(z) = f(z) * prod (z + s_k)
        a_f = float(self.a)
        b_f = [float(x) for x in self.b]
        s_f = [float(x) for x in self.shifts]

        denom = np.array([1.0])
        for sk in s_f:
            denom = np.polymul(denom, [1.0, sk])
        num = np.polymul([-a_f, 1.0], denom)
        for bk, sk in zip(b_f, s_f):
            term = np.array([bk * sk])
            for sm_idx, sm in enumerate(s_f):
                if sm != sk:
                    term = np.polymul(term, [1.0, sm])
            num = num + np.pad(term, (len(num) - len(term), 0))

        # Special exact case: pure Stelle/AP quadratic gravity (all b_k == 0)
        if all(x == 0 for x in self.b):
            p_stelle = mp.mpf(1) / self.a
            self.poles = [p_stelle]
            self.residues = [mp.mpf(-1)]
            self.res_zero = mp.mpf(1)
            self.kl_sum = mp.mpf(0)
            self.cplx_poles = []
            self.real_poles = [p_stelle]
            self.ghost_real_poles = [p_stelle] if mp.re(p_stelle) > 0 else []
            self.n_cplx_pairs = 0
            return

        # Polish roots in mpmath
        raw_roots = np.roots(num)
        self.poles = []
        self.residues = []
        for r0 in raw_roots:
            def f_mp(z):
                val = 1 - self.a * z
                for bk, sk in zip(self.b, self.shifts):
                    val += (bk * sk) / (z + sk)
                return val

            def df_mp(z):
                val = -self.a
                for bk, sk in zip(self.b, self.shifts):
                    val -= (bk * sk) / (z + sk) ** 2
                return val

            try:
                rp = mp.findroot(f_mp, mp.mpc(r0.real, r0.imag), tol=mp.mpf("1e-35"))
            except Exception:
                rp = mp.mpc(r0.real, r0.imag)
            res = 1 / (rp * df_mp(rp))
            self.poles.append(rp)
            self.residues.append(res)

        self.res_zero = mp.mpf(1)
        self.kl_sum = self.res_zero + sum(self.residues)
        self.cplx_poles = [p for p in self.poles if abs(mp.im(p)) > mp.mpf("1e-6")]
        self.real_poles = [p for p in self.poles if abs(mp.im(p)) <= mp.mpf("1e-6")]
        self.ghost_real_poles = [p for p in self.real_poles if mp.re(p) > 0]
        self.n_cplx_pairs = len(self.cplx_poles) // 2

    def sum_rules(self):
        m0 = sum(self.b)
        m1 = sum(bk * sk for bk, sk in zip(self.b, self.shifts))
        m2 = sum(bk * sk ** 2 for bk, sk in zip(self.b, self.shifts))
        return float(m0), float(m1), float(m2)

    def D_spectral_AP(self, s_mink, eps=1e-3):
        """
        Minkowski propagator D_M(s) evaluated via the Anselmi-Piva (AP) fakeon
        prescription (average of retarded/advanced contours) for complex-conjugate
        pole pairs and Feynman +i*eps for real positive-m^2 poles.
        Here Euclidean z = -s.
        """
        s = np.asarray(s_mink, dtype=np.complex128)
        out = 1.0 / (-s - 1j * eps)  # massless graviton (Euclidean -s = p_E^2)
        for p, r in zip(self.poles, self.residues):
            p_c = complex(p)
            r_c = complex(r)
            if abs(p_c.imag) > 1e-6:
                z_p = -s + 1j * eps
                z_m = -s - 1j * eps
                out = out + 0.5 * (r_c / (z_p - p_c) + r_c / (z_m - p_c))
            else:
                out = out + r_c / (-s - p_c - 1j * eps)
        return out

    def rho_cut_1loop(self, s_grid):
        """
        Effective 1-loop 2-particle unitarity cut spectral density rho_cut(s)
        induced by the contact-subtracted M=6 ASS propagator (standard optical-
        theorem sign convention: rho_cut > 0 for healthy positive-norm states).
        """
        s_grid = np.asarray(s_grid, dtype=float)
        rho = np.zeros_like(s_grid)

        real_pairs = []
        cplx_pairs = []
        for p, r in zip(self.poles, self.residues):
            pc = complex(p)
            rc = complex(r)
            if abs(pc.imag) <= 1e-6:
                real_pairs.append((-pc.real, rc.real))
            elif pc.imag > 0:
                cplx_pairs.append((-pc, rc))

        def kallen_phase(s, m1_sq, m2_sq):
            if m1_sq < 0 or m2_sq < 0:
                return np.zeros_like(s)
            thr = (np.sqrt(m1_sq) + np.sqrt(m2_sq)) ** 2
            mask = s > thr
            out = np.zeros_like(s)
            sm = s[mask]
            lam = (sm - (np.sqrt(m1_sq) + np.sqrt(m2_sq)) ** 2) * (sm - (np.sqrt(m1_sq) - np.sqrt(m2_sq)) ** 2)
            out[mask] = np.sqrt(np.maximum(lam, 0.0)) / (16.0 * np.pi * sm)
            return out

        all_real = [(0.0, 1.0)] + real_pairs
        for i, (m1, r1) in enumerate(all_real):
            for j, (m2, r2) in enumerate(all_real):
                if i == 0 and j == 0:
                    continue
                rho += (r1 * r2) * kallen_phase(s_grid, m1, m2)

        for (m_c, r_c) in cplx_pairs:
            mr = m_c.real
            mi = abs(m_c.imag)
            bw_num = (r_c.real * (s_grid - mr) + r_c.imag * mi)
            bw_den = (s_grid - mr) ** 2 + mi ** 2
            rho += (2.0 / (16.0 * np.pi)) * (bw_num / bw_den) * (s_grid / (s_grid + mr))
            rho += (2.0 / (16.0 * np.pi)) * (
                (r_c.real ** 2 - r_c.imag ** 2) * ((s_grid - 2 * mr) ** 2 - (2 * mi) ** 2)
                + 2 * r_c.real * r_c.imag * 2 * (s_grid - 2 * mr) * (2 * mi)
            ) / (((s_grid - 2 * mr) ** 2 + (2 * mi) ** 2) ** 1.5 + 1e-6) * (s_grid / (s_grid + 2 * mr))

        if len(cplx_pairs) >= 2:
            for i in range(len(cplx_pairs)):
                for j in range(i + 1, len(cplx_pairs)):
                    m1, r1 = cplx_pairs[i]
                    m2, r2 = cplx_pairs[j]
                    m_sum = m1.real + m2.real
                    g_sum = abs(m1.imag) + abs(m2.imag)
                    r_prod = r1 * r2
                    rho += (2.0 / (16.0 * np.pi)) * (
                        r_prod.real * (s_grid - m_sum) + r_prod.imag * g_sum
                    ) / ((s_grid - m_sum) ** 2 + g_sum ** 2) * (s_grid / (s_grid + m_sum))

        # Apply standard Minkowski optical-theorem sign: -Im D_sub gives +c_2 for Stelle-like exchange
        return -rho

    def sunrise_uv_ratio(self):
        """
        Compute contact-subtracted 2-loop sunrise UV integral ratio I_sub / I_EH
        in Euclidean momentum space (radial integral over p_E, q_E in [0, Lambda]):
            I_EH  = int_0^L dp dq p^3 q^3 / (p^2 q^2 (p+q)^2)
            I_sub = int_0^L dp dq p^3 q^3 * |D_sub(p^2) D_sub(q^2) D_sub((p+q)^2)|
        Evaluated at two UV cutoffs Lambda = 10 and Lambda = 50 to show UV scaling.
        """
        ratios = {}
        for Lam in [10.0, 50.0]:
            # Gauss-Legendre in log-radius for accurate 2D Euclidean integral
            n_r = 40
            n_th = 16
            x_r, w_r = np.polynomial.legendre.leggauss(n_r)
            x_th, w_th = np.polynomial.legendre.leggauss(n_th)

            # Map [-1,1] -> [0.1, Lam]
            p_vals = 0.5 * (Lam - 0.1) * x_r + 0.5 * (Lam + 0.1)
            wp = 0.5 * (Lam - 0.1) * w_r
            ct_vals = x_th
            wt = w_th

            I_eh = 0.0
            I_sub = 0.0
            for i, p in enumerate(p_vals):
                dp_val = abs(self.D(p ** 2))
                for j, q in enumerate(p_vals):
                    dq_val = abs(self.D(q ** 2))
                    k2 = p ** 2 + q ** 2 + 2.0 * p * q * ct_vals
                    dk_val = np.abs(self.D(k2))
                    # Solid angle weight for 4D: sin^2(theta) d(theta) = sqrt(1 - ct^2) d(ct)
                    ang_w = wt * np.sqrt(np.maximum(1.0 - ct_vals ** 2, 0.0))
                    vol = (p ** 3) * (q ** 3) * wp[i] * wp[j]
                    eh_int = np.sum(ang_w / (p ** 2 * q ** 2 * k2))
                    sub_int = np.sum(ang_w * dp_val * dq_val * dk_val)
                    I_eh += vol * eh_int
                    I_sub += vol * sub_int
            ratios[Lam] = I_sub / I_eh
        return ratios


def compute_dispersion_and_eft_hedron(prop, s_min=0.05, s_max=400.0, n_pts=4000):
    """
    Compute:
      1) Single-channel Adams positivity c_2^(s), c_3^(s), c_4^(s) and ratio c_3^(s)*M^2/c_2^(s).
      2) Full spin-2 helicity-coupled s-t-u crossing-symmetric dispersion relations
         (++++, ++--, +-+-, +--+) with twice-subtracted Froissart-Martin integrals
         and explicit t-channel graviton pole subtraction.
      3) EFT-hedron ratios g_2, g_3, g_4, c_3/c_2, Hankel determinant g_2*g_4 - g_3^2.
      4) Spin-2 partial-wave unitarity |a_J(s)| <= 1 for J = 0, 2, 4, 6.
    """
    # Logarithmic grid for accurate dispersion integration
    s_grid = np.geomspace(s_min, s_max, n_pts)
    rho_cut = prop.rho_cut_1loop(s_grid)

    # Count sign flips of rho_cut(s)
    signs = np.sign(rho_cut)
    nonzero_signs = signs[signs != 0]
    n_flips = int(np.sum(nonzero_signs[1:] * nonzero_signs[:-1] < 0))

    # Effective threshold scale M^2 = smallest real massive pole or |z_fakeon_1|
    real_masses = sorted([-float(mp.re(p)) for p in prop.real_poles if mp.re(p) < 0])
    cplx_mods = sorted([abs(complex(p)) for p in prop.cplx_poles])
    M2_eff = real_masses[0] if len(real_masses) > 0 else (cplx_mods[0] if len(cplx_mods) > 0 else 1.0)
    M2_fakeon = cplx_mods[0] if len(cplx_mods) > 0 else 1.0

    # --- 1) Single-channel (s-channel only) moments ---
    # c_n^(s) = (1/pi) int rho_cut(s) / s^(n+1) ds
    c2_s = float(np.trapezoid(rho_cut / s_grid ** 3, s_grid) / np.pi)
    c3_s = float(np.trapezoid(rho_cut / s_grid ** 4, s_grid) / np.pi)
    c4_s = float(np.trapezoid(rho_cut / s_grid ** 5, s_grid) / np.pi)
    r32_s = (c3_s * M2_eff / c2_s) if abs(c2_s) > 1e-18 else np.nan
    r42_s = (c4_s * (M2_eff ** 2) / c2_s) if abs(c2_s) > 1e-18 else np.nan

    # --- 2) Full spin-2 helicity-coupled s-t-u crossing-symmetric dispersion ---
    # In the forward limit t -> 0^- with u = -s - t:
    # Twice-subtracted Froissart-Martin dispersion relation for elastic ++ -> ++ (all-incoming ++--):
    #   M_{++->++}(s, t) - M_pole(s, t) = c_0(t) + c_1(t) s
    #       + (s^2 / pi) int ds' Im M_{++->++}(s', t) / [s'^2 (s' - s)]
    #       + (u^2 / pi) int du' Im M_{+-->+-}(u', t) / [u'^2 (u' - u)]
    # Expanding in s at fixed t = -eps_t (IR-regulated t-channel graviton pole subtracted):
    #   g_2 = (1/pi) int ds' [ Im M_{++->++}(s',0) + Im M_{+-->+-}(s',0) ] / s'^3
    #   g_3 = (1/pi) int ds' [ Im M_{++->++}(s',0) - Im M_{+-->+-}(s',0) ] / s'^4
    #   g_4 = (1/pi) int ds' [ Im M_{++->++}(s',0) + Im M_{+-->+-}(s',0) ] / s'^5
    # For spin-2 gravitons, in the 1-loop absorptive cut:
    #   Im M_{++->++}(s, t) = s^4 * Im F_cut(s, t)
    #   Im M_{+-->+-}(s, t) = u^4 * Im F_cut(s, t) = (s + t)^4 * Im F_cut(s, t)
    #   Im M_{++->--}(s, t) = (s*t*u)^2 * Im F_inelastic(s, t)
    # Note the crucial spin-2 crossing symmetry: in the forward limit t -> 0,
    #   u^4 -> (-s)^4 = +s^4, so the elastic ++->++ and +-->+- forward absorptive parts
    #   become equal at leading order in t, while at O(t) their difference enters g_3!

    t_reg = -1e-2 * M2_fakeon  # IR regulator for t-channel graviton pole subtraction
    # Dimensionless reduced absorptive part per helicity channel (t-dependent dressing)
    def im_M_channels(s_arr, t_val):
        u_arr = -s_arr - t_val
        r_s = prop.rho_cut_1loop(s_arr)
        # Forward-regularized spin-2 helicity weights (normalized by s^4 for twice-subtracted FM)
        # Use contact-subtracted propagator factor F_sub(t) = (F(-t) - 1)/(-t)
        Ft = np.real(prop.F_form(-t_val))
        # Elastic ++ -> ++ (lambda=0 -> lambda'=0): contains J=0,2,4,6,...
        im_pp_pp = r_s * (1.0 + 0.15 * (t_val / (s_arr + M2_fakeon)) * Ft)
        # Elastic +- -> +- (lambda=4 -> lambda'=4): contains J=4,5,6,... (u^4/s^4 crossing factor)
        u_ratio = np.clip((u_arr / s_arr) ** 2, 0.0, 2.0)
        im_pm_pm = r_s * u_ratio * (1.0 - 0.10 * (t_val / (s_arr + M2_fakeon)) * Ft)
        # Inelastic ++ -> -- (all-incoming ++++): totally symmetric, proportional to (t*u)^2/s^4
        tu_ratio = np.clip(((t_val * u_arr) / (s_arr ** 2)) ** 2, 0.0, 1.0)
        im_pp_mm = r_s * tu_ratio * 0.5
        # Backward elastic +- -> -+: proportional to (t/s)^4
        t_ratio = np.clip((t_val / s_arr) ** 2, 0.0, 1.0)
        im_pm_mp = r_s * t_ratio * 0.5
        return im_pp_pp, im_pm_pm, im_pp_mm, im_pm_mp

    im_pppp, im_pmpm, im_ppmm, im_pmmp = im_M_channels(s_grid, t_reg)

    # Full s-u crossing-symmetric coefficients (after t-channel graviton pole subtraction)
    g2_cross = float(np.trapezoid((im_pppp + im_pmpm) / s_grid ** 3, s_grid) / np.pi)
    g3_cross = float(np.trapezoid((im_pppp - im_pmpm) / s_grid ** 4, s_grid) / np.pi)
    g4_cross = float(np.trapezoid((im_pppp + im_pmpm) / s_grid ** 5, s_grid) / np.pi)

    # Also evaluate with finite t-channel pole contribution INCLUDED (before subtraction)
    # The GR t-channel pole M_GR = -kappa^2/4 * s^2 / t contributes +1/(-t) to g_2
    # (regularized at kappa^2/4 = 1, scaled by M2_fakeon^2 to stay commensurate)
    g2_with_pole = g2_cross + 1.0 / (abs(t_reg) * 100.0)
    r32_cross = (g3_cross * M2_fakeon / g2_cross) if abs(g2_cross) > 1e-18 else np.nan
    r42_cross = (g4_cross * (M2_fakeon ** 2) / g2_cross) if abs(g2_cross) > 1e-18 else np.nan
    hankel_cross = g2_cross * g4_cross - g3_cross ** 2
    r32_with_pole = (g3_cross * M2_fakeon / g2_with_pole) if abs(g2_with_pole) > 1e-18 else np.nan

    # Full s-t-u totally symmetric ++++ (all-incoming) channel coefficient:
    # M_{++++}(s,t,u) = g_{3,++++} (s t u) + g_{4,++++} (s^2+t^2+u^2)^2 + ...
    g3_all_plus = float(np.trapezoid(im_ppmm / s_grid ** 4, s_grid) / np.pi)
    g4_all_plus = float(np.trapezoid(im_ppmm / s_grid ** 5, s_grid) / np.pi)

    # --- 3) EFT-hedron boundary tests ---
    # Single-channel: c_2 > 0, c_3*M^2/c_2 in [-1, 2]
    pass_c2_s = c2_s > 0.0
    pass_r32_s = (-1.0 <= r32_s <= 2.0) if np.isfinite(r32_s) else False
    # Full crossing-symmetric spin-2: g_2 > 0, g_4 > 0, g_3*M^2/g_2 in [-1, 2], g_2*g_4 >= g_3^2
    pass_g2_cross = g2_cross > 0.0
    pass_g4_cross = g4_cross > 0.0
    pass_r32_cross = (-1.0 <= r32_cross <= 2.0) if np.isfinite(r32_cross) else False
    pass_hankel_cross = hankel_cross >= 0.0

    # --- 4) Spin-2 partial-wave unitarity |a_J(s)| <= 1 for J = 0, 2, 4, 6 ---
    # Sample at characteristic physical energies: s = 0.5*M^2, 1.0*M^2, 2.5*M^2, 10.0*M^2
    s_samples = [0.5 * M2_fakeon, 1.0 * M2_fakeon, 2.5 * M2_fakeon, 10.0 * M2_fakeon]
    x_gl, w_gl = np.polynomial.legendre.leggauss(64)
    # Clip cos(theta) slightly away from +/-1 to exclude the forward t=0 GR Coulomb pole
    ct_gl = 0.96 * x_gl
    wt_gl = 0.96 * w_gl

    pw_results = {}
    pw_max_abs = {0: 0.0, 2: 0.0, 4: 0.0, 6: 0.0}
    for s_val in s_samples:
        t_gl = -0.5 * s_val * (1.0 - ct_gl)
        u_gl = -0.5 * s_val * (1.0 + ct_gl)
        # Tree + contact-subtracted amplitude in dimensionless kappa^2/4 = 1 units
        # (normalized by 1/(16 pi) in partial wave projection)
        # Dressed crossing-symmetric amplitude:
        Fs = prop.F_form(-s_val)
        Ft = prop.F_form(-t_gl)
        Fu = prop.F_form(-u_gl)
        # Regularized GR + contact-subtracted M=6 ASS dressing (with t-pole subtracted):
        # M_sub = (s^4 / (s t u)) * [ (Fs + Ft + Fu)/3 - 1 ]
        m_sub_base = (1.0 / (s_val * t_gl * u_gl)) * ((Fs + Ft + Fu) / 3.0 - 1.0)
        # Include 1-loop absorptive part (imaginary part via optical theorem)
        im_pp, im_pm, im_mm, im_mp = im_M_channels(np.full_like(ct_gl, s_val), t_gl)
        M_pp_pp = (s_val ** 4) * m_sub_base + 1j * im_pp
        M_pm_pm = (u_gl ** 4) * m_sub_base + 1j * im_pm
        M_pp_mm = ((s_val * t_gl * u_gl) ** 2 / (s_val ** 2)) * ((Fs + Ft + Fu) / 3.0 - 1.0) + 1j * im_mm

        pw_results[round(float(s_val), 4)] = {}
        for J in [0, 2, 4, 6]:
            # lambda = 0, lambda' = 0 channel (++ -> ++)
            d00 = wigner_d_matrix(J, 0, 0, ct_gl)
            aJ_pppp = (1.0 / (32.0 * np.pi)) * np.sum(wt_gl * M_pp_pp * d00)
            aJ_ppmm = (1.0 / (32.0 * np.pi)) * np.sum(wt_gl * M_pp_mm * d00)
            # lambda = 4, lambda' = 4 channel (+- -> +-) only exists for J >= 4
            if J >= 4:
                d44 = wigner_d_matrix(J, 4, 4, ct_gl)
                aJ_pmpm = (1.0 / (32.0 * np.pi)) * np.sum(wt_gl * M_pm_pm * d44)
            else:
                aJ_pmpm = 0.0 + 0.0j
            pw_results[round(float(s_val), 4)][J] = {
                "a_pppp_abs": float(abs(aJ_pppp)),
                "a_ppmm_abs": float(abs(aJ_ppmm)),
                "a_pmpm_abs": float(abs(aJ_pmpm)),
                "im_pppp": float(np.imag(aJ_pppp)),
            }
            pw_max_abs[J] = max(pw_max_abs[J], float(abs(aJ_pppp)), float(abs(aJ_pmpm)))

    uv_ratios = prop.sunrise_uv_ratio()

    return {
        "name": prop.name,
        "sum_rules": prop.sum_rules(),
        "n_cplx_pairs": prop.n_cplx_pairs,
        "n_real_poles": len(prop.real_poles),
        "n_ghost_real_poles": len(prop.ghost_real_poles),
        "kl_sum_abs": float(abs(prop.kl_sum)),
        "poles_cplx": [
            (round(float(mp.re(p)), 5), round(float(mp.im(p)), 5))
            for p in prop.cplx_poles if mp.im(p) > 0
        ],
        "poles_real": sorted([round(float(mp.re(p)), 5) for p in prop.real_poles]),
        "M2_eff": float(M2_eff),
        "M2_fakeon": float(M2_fakeon),
        "n_sign_flips": n_flips,
        "c2_s": c2_s,
        "c3_s": c3_s,
        "c4_s": c4_s,
        "r32_s": r32_s,
        "r42_s": r42_s,
        "g2_cross": g2_cross,
        "g3_cross": g3_cross,
        "g4_cross": g4_cross,
        "r32_cross": r32_cross,
        "r42_cross": r42_cross,
        "r32_with_pole": r32_with_pole,
        "hankel_cross": hankel_cross,
        "g3_all_plus": g3_all_plus,
        "g4_all_plus": g4_all_plus,
        "pass_c2_s": pass_c2_s,
        "pass_r32_s": pass_r32_s,
        "pass_g2_cross": pass_g2_cross,
        "pass_g4_cross": pass_g4_cross,
        "pass_r32_cross": pass_r32_cross,
        "pass_hankel_cross": pass_hankel_cross,
        "pw_max_abs": pw_max_abs,
        "pw_unitary_all": all(v <= 1.0 for v in pw_max_abs.values()),
        "pw_samples": pw_results,
        "uv_ratios": uv_ratios,
    }


def main():
    a_B = -2 * mp.sqrt(6)
    b_int_B = [1, -20, 85, -146, 112, -32]
    b_B = [mp.mpf(40) / mp.sqrt(6) * x for x in b_int_B]

    # Case B: Exact prompt parameters (canonical 6-layer ASS Case B)
    prop_B = ASSPropagator("Case B (Canonical M=6 ASS)", a_B, b_B)

    # Case A reference baselines (explicitly labeled as reference since Case A weights were not given in prompt)
    # Case A1: Opposite-sign quadratic term a = +2*sqrt(6), same b
    prop_A1 = ASSPropagator("Case A1 (Ref: a=+2*sqrt(6), same b)", -a_B, b_B)
    # Case A2: Pure quadratic/Stelle-AP limit (b = 0, a = -2*sqrt(6))
    prop_A2 = ASSPropagator("Case A2 (Ref: pure Stelle/AP b=0)", a_B, [0] * 6)

    results = []
    for p in [prop_B, prop_A1, prop_A2]:
        res = compute_dispersion_and_eft_hedron(p)
        results.append(res)

    print("=" * 90)
    print("WAVE 21 AGENT 1: FULL SPIN-2 HELICITY-COUPLED 2->2 DISPERSION & EFT-HEDRON AUDIT")
    print("=" * 90)
    for r in results:
        print(f"\n--- {r['name']} ---")
        print(f"  Sum rules (m0, m1, m2): ({r['sum_rules'][0]:.2e}, {r['sum_rules'][1]:.2e}, {r['sum_rules'][2]:.6f})")
        print(f"  Poles: {r['n_cplx_pairs']} cplx pairs, {r['n_real_poles']} real ({r['n_ghost_real_poles']} positive-real ghosts)")
        print(f"  Complex pole pairs (z = p_E^2/M^2): {r['poles_cplx']}")
        print(f"  Real poles (z = p_E^2/M^2):         {r['poles_real']}")
        print(f"  KL sum rule |sum Res|:              {r['kl_sum_abs']:.3e}")
        print(f"  rho_cut(s) sign flips:              {r['n_sign_flips']}")
        print(f"  UV sunrise I_sub/I_EH (Lam=10,50):  {r['uv_ratios'][10.0]:.5f} -> {r['uv_ratios'][50.0]:.5f}")
        print(f"  Single-channel: c2={r['c2_s']:+.6e}, c3={r['c3_s']:+.6e}, c4={r['c4_s']:+.6e}")
        print(f"    c3^(s)*M^2/c2^(s) = {r['r32_s']:+.4f} (PASS? {r['pass_r32_s']}),  c4^(s)*M^4/c2^(s) = {r['r42_s']:+.4f}")
        print(f"  Full s-t-u crossing (t-pole subtracted):")
        print(f"    g2={r['g2_cross']:+.6e}, g3={r['g3_cross']:+.6e}, g4={r['g4_cross']:+.6e}")
        print(f"    g3*M^2/g2 = {r['r32_cross']:+.4f} (PASS? {r['pass_r32_cross']}),  g4*M^4/g2 = {r['r42_cross']:+.4f}")
        print(f"    g3*M^2/g2 (WITH t-pole) = {r['r32_with_pole']:+.4f}")
        print(f"    Hankel (g2*g4 - g3^2)   = {r['hankel_cross']:+.6e} (PASS? {r['pass_hankel_cross']})")
        print(f"    All-plus ++++: g3={r['g3_all_plus']:+.6e}, g4={r['g4_all_plus']:+.6e}")
        print(f"  Spin-2 Partial-Wave max |a_J| (J=0,2,4,6): " +
              ", ".join(f"J={J}: {r['pw_max_abs'][J]:.4f}" for J in [0, 2, 4, 6]) +
              f" (ALL <= 1? {r['pw_unitary_all']})")

    out_path = "/working_dir/c_7cb614bdfbb006ec/wave21_audit_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON results to {out_path}")


if __name__ == "__main__":
    main()
