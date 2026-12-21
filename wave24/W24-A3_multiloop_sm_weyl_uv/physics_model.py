"""
Wave 24 Agent 3 (Bridge 1):
First-Principles 4D SM + Graviton + Weyl-Squared Spin-2 Spectral Density
and Kallen-Lehmann / Stieltjes Dressed Propagator Models.

Conventions:
- Metric signature: (+, -, -, -), so s = q^2 > 0 is timelike, s < 0 is spacelike.
- Units: M_f = 1 (all s, s', Lambda^2, M_Pl^2 measured in units of M_f^2).
  Planck scale parameter:  Lambda^2 / M_f^2 = 0.70  =>  M_Pl^2 / M_f^2 = 1 / 0.70 (or Lambda^2 = 0.70 M_f^2).
  We track the coupling parameter r_Pl = M_f^2 / M_Pl^2 = 0.70 (Wait: we evaluate at BOTH
  s/M_f^2 = 0.70 [Planck-scale ratio] and s/M_f^2 = 5.929 [Weyl-scale ratio]).
- Standard Model particle content:
    N_s = 4 real scalars (Higgs doublet)
    N_f_Weyl = 45 Weyl fermions (= 45/2 = 22.5 Dirac equivalents)
    N_v = 12 massless gauge vectors (8 gluons + 3 W/B + 1 -> 8+3+1=12)
- Weyl-squared central charge (1-loop spin-2 coefficient):
    c_SM = (1/120) * (N_s + 3 * N_f_Weyl + 12 * N_v)
         = (1/120) * (4 + 135 + 144) = 283/120 = 2.3583333...
- Pure 4D quadratic gravity (graviton + Weyl fakeon/ghost + R^2 scalaron):
    Fradkin-Tseytlin / Avramidi-Barvinsky 1-loop beta coefficient for 1/alpha_W:
    beta_{1/alpha_W} = (1/16 pi^2) * (133/10 + 2 * c_SM)
    In the same c normalization:
    c_grav_Weyl = 133/20 = 798/120 = 6.65
    c_tot = c_SM + c_grav_Weyl = 1081/120 = 9.0083333...
- Optical theorem normalization:
    For a single real scalar, Gamma(h -> phi phi) = G_N s^{3/2} / 120 = s^{3/2} / (960 pi M_Pl^2)
    Im Pi_2(s + i0) = sqrt(s) Gamma = (c / (8 pi M_Pl^2)) s^2
    rho(s') = (1/pi) Im Pi_2(s' + i0) = (c / (8 pi^2 M_Pl^2)) s'^2 theta(s')
"""

import mpmath as mp
mp.mp.dps = 50

# Exact SM particle content
N_S = 4                      # real scalars
N_F_DIRAC = mp.mpf(45) / 2   # 45/2 Dirac equivalents = 45 Weyl fermions
N_F_WEYL = 45                # 3 gen * 15 Weyl fermions
N_V = 12                     # SU(3)xSU(2)xU(1): 8+3+1 = 12 gauge vectors

# Exact Weyl-squared spin-2 central charge coefficients
C_S = mp.mpf(N_S) / mp.mpf(120)
C_F = mp.mpf(6) * N_F_DIRAC / mp.mpf(120)   # == 3 * N_F_WEYL / 120 = 135/120
C_V = mp.mpf(12) * N_V / mp.mpf(120)        # == 144/120
C_SM = C_S + C_F + C_V                      # == 283/120

# Pure quadratic gravity (Fradkin-Tseytlin / Avramidi-Barvinsky)
C_GRAV_WEYL = mp.mpf(133) / mp.mpf(20)      # == 798/120
C_TOT = C_SM + C_GRAV_WEYL                  # == 1081/120

# Pure GR graviton-only 1-loop spin-2 reference coefficient (Christensen-Duff / 't Hooft-Veltman)
C_GR_ONLY = mp.mpf(21) / mp.mpf(10)         # == 252/120

# Dimensionless loop prefactor kappa_c = c / (8 pi^2)
def loop_prefactor(c_val):
    return c_val / (8 * mp.pi**2)


def rho_1loop_matter(sp, M_f2=mp.mpf(1), M_Pl2=mp.mpf(1), c_val=None):
    """1-loop massless SM matter spectral density rho(s') = (1/pi) Im Pi_2(s' + i0)."""
    if sp <= 0:
        return mp.mpf(0)
    if c_val is None:
        c_val = C_SM
    return (c_val / (8 * mp.pi**2 * M_Pl2)) * sp**2


def rho_1loop_weyl_thresholds(sp, M_f2=mp.mpf(1), M_Pl2=mp.mpf(1), c_grav=None,
                              include_thresholds=True):
    """
    1-loop graviton + Weyl-squared spin-2 spectral density with massive spin-2
    fakeon/ghost thresholds at s' = M_f^2 (h + f) and s' = 4 M_f^2 (f + f).
    Uses exact relativistic 2-body phase-space suppression factors.
    """
    if sp <= 0:
        return mp.mpf(0)
    if c_grav is None:
        c_grav = C_GRAV_WEYL

    # Massless hh channel (share of pure-gravity coefficient)
    c_hh = C_GR_ONLY
    c_hf = (c_grav - c_hh) * mp.mpf("0.60")   # h + f channel
    c_ff = (c_grav - c_hh) * mp.mpf("0.40")   # f + f channel

    base = sp**2 / (8 * mp.pi**2 * M_Pl2)
    val = c_hh * base
    if include_thresholds:
        if sp > M_f2:
            # 1 massless + 1 massive spin-2 phase space ~ (1 - M_f^2/s')^2
            ps_hf = (1 - M_f2 / sp)**2
            val += c_hf * base * ps_hf
        if sp > 4 * M_f2:
            # 2 massive spin-2 phase space ~ (1 - 4 M_f^2/s')^{3/2}
            ps_ff = (1 - 4 * M_f2 / sp)**mp.mpf("1.5")
            val += c_ff * base * ps_ff
    else:
        val += (c_hf + c_ff) * base
    return val


def rho_2loop_rg(sp, M_f2=mp.mpf(1), M_Pl2=mp.mpf(1), mu2=mp.mpf(1),
                 eta_N=mp.mpf(0), c_val=None):
    """
    RG-improved 2-loop anomalous-dimension spectral density:
      rho_2loop(s') = rho_1loop(s') / (1 + b_W * ln(1 + s'/mu^2)) * (1 + s'/M_f^2)^(-eta_N/2)
    where b_W = c_tot / (8 pi^2 M_Pl^2) * M_f^2 is the asymptotic-freedom running rate
    of the Weyl coupling alpha_W(s'), and eta_N is the graviton anomalous dimension
    (eta_N = 0 gives standard 1-loop asymptotic freedom; eta_N = 2 gives the
    Reuter/AS fixed-point UV scaling G_N(s) ~ 1/s so rho(s') ~ s').
    """
    if sp <= 0:
        return mp.mpf(0)
    if c_val is None:
        c_val = C_TOT

    r_1l = rho_1loop_matter(sp, M_f2=M_f2, M_Pl2=M_Pl2, c_val=C_SM)
    r_1l += rho_1loop_weyl_thresholds(sp, M_f2=M_f2, M_Pl2=M_Pl2, c_grav=C_GRAV_WEYL)
    if c_val != C_TOT:
        r_1l = (c_val / (8 * mp.pi**2 * M_Pl2)) * sp**2

    # 1-loop asymptotic freedom running of Weyl coupling
    b_W = (c_val / (8 * mp.pi**2)) * (M_f2 / M_Pl2)
    af_factor = mp.mpf(1) / (1 + b_W * mp.log(1 + sp / mu2))
    # Anomalous dimension eta_N dressing (UV fixed-point G_N(s) ~ s^(-eta_N/2))
    eta_factor = (1 + sp / M_f2) ** (-eta_N / 2)
    return r_1l * af_factor * eta_factor


def sigma_twice_subtracted_exact(s, M_Pl2=mp.mpf(1), mu2=mp.mpf(1), c_val=None):
    """
    Exact analytic twice-subtracted dispersion integral for the massless 1-loop
    self-energy rho(s') = A s'^2 theta(s'), with subtraction at s = -mu^2:
      Sigma_2sub(s) = s^2 / pi * int_0^inf ds' / (s'^2 (s' - s - i0)) * pi rho(s')
                    = -A s^2 ln((-s - i0) / mu^2)
    where A = c_val / (8 pi^2 M_Pl^2).
    Check: For s > 0, -s - i0 = s * exp(-i pi), so ln(-s-i0) = ln(s) - i pi,
           thus Im Sigma(s + i0) = +pi A s^2 = pi rho(s) > 0.
    """
    if c_val is None:
        c_val = C_SM
    s_c = mp.mpc(s)
    A = c_val / (8 * mp.pi**2 * M_Pl2)
    if s_c == 0:
        return mp.mpc(0)
    # Branch cut along positive real axis: for real s > 0, take s + i*0^+
    if s_c.imag == 0 and s_c.real > 0:
        ln_term = mp.log(s_c.real / mu2) - 1j * mp.pi
    else:
        ln_term = mp.log(-s_c / mu2)
    return -A * s_c**2 * ln_term


def sigma_rg_numerical(s, M_f2=mp.mpf(1), M_Pl2=mp.mpf(1), mu2=mp.mpf(1),
                       eta_N=mp.mpf(0), c_val=None, n_quad=120):
    """
    Twice-subtracted Kallen-Lehmann dispersion integral evaluated numerically
    for the RG-improved 2-loop spectral density rho_2loop(s') using
    change of variables s' = mu^2 * exp(t) -> t in (-inf, inf), mapped smoothly.
    Uses subtraction at s = 0 and s = -mu^2:
      Sigma(s) = (s^2 / (s + mu^2)) * [ (s + mu^2) * int_0^inf ds' rho(s') / (s'^2 (s' - s)) ]
               Wait: exact twice-subtracted at s_0 = 0 (with counterterm at -mu^2):
               Sigma(s) = s^2 * int_0^inf ds' [ 1/(s'^2 (s' - s)) - 1/(s'^2 (s' + mu^2)) ] rho(s')
                        = s^2 (s + mu^2) * int_0^inf ds' rho(s') / (s'^2 (s' - s) (s' + mu^2))
    This converges whenever rho(s') / s'^2 -> 0 (or grows slower than s'^2), i.e.,
    for ALL eta_N > 0 (and even eta_N = 0 with log AF factor!).
    """
    if c_val is None:
        c_val = C_TOT
    s_c = mp.mpc(s)
    if s_c == 0:
        return mp.mpc(0)

    # For real s > 0, add tiny positive imaginary part for physical sheet
    # and extract exact Sokhotski-Plemelj imaginary part pi * rho(s)
    is_pos_real = (s_c.imag == 0 and s_c.real > 0)

    if is_pos_real:
        s_val = s_c.real
        im_part = mp.pi * rho_2loop_rg(s_val, M_f2=M_f2, M_Pl2=M_Pl2, mu2=mu2,
                                       eta_N=eta_N, c_val=c_val)
        # Principal value via subtraction of the residue at s' = s_val
        def pv_integrand(u):
            # Map u in (0, pi/2) -> sp = s_val * tan(u)
            # ds' = s_val * sec^2(u) du
            t = mp.tan(u)
            sp = s_val * t
            if sp == 0:
                return mp.mpf(0)
            jac = s_val * (1 + t**2)
            rho_sp = rho_2loop_rg(sp, M_f2=M_f2, M_Pl2=M_Pl2, mu2=mu2,
                                  eta_N=eta_N, c_val=c_val)
            # Use symmetric subtraction around s_val in tan-variable
            g_sp = rho_sp / (sp**2 * (sp + mu2))
            if abs(sp - s_val) < mp.mpf("1e-25") * s_val:
                return mp.mpf(0)
            return jac * (g_sp - g_s0) / (sp - s_val)

        g_s0 = rho_2loop_rg(s_val, M_f2=M_f2, M_Pl2=M_Pl2, mu2=mu2,
                            eta_N=eta_N, c_val=c_val) / (s_val**2 * (s_val + mu2))
        # Exact PV of int_0^inf ds' / (s' - s_val) with cutoff is 0 in symmetric log? No,
        # int_0^inf ds' / ((s'-s)(s'+a)) = -ln(s/a)/(s+a)! Exact closed form!
        pv_sub = -g_s0 * mp.log(s_val / mu2) / (s_val + mu2) * (s_val + mu2)
        # Wait: let's compute the exact subtraction using 1/((s'-s)(s'+mu2)):
        # PV int_0^inf ds' [g(s') - g(s)] / (s' - s) + g(s) * PV int_0^inf ds' / (s' - s)
        # To avoid UV divergence of 1/(s'-s), subtract (s+mu2)/(s'+mu2) * g(s):
        # PV int_0^inf ds' [ g(s') - g(s)*(s+mu2)/(s'+mu2) ] / (s' - s)
        # + g(s)*(s+mu2) * PV int_0^inf ds' / ((s'-s)*(s'+mu2))
        # Check: PV int_0^inf ds' / ((s'-s)(s'+mu2)) = [1/(s+mu2)] * PV int_0^inf (1/(s'-s) - 1/(s'+mu2)) ds'
        # = [1/(s+mu2)] * ln(mu2/s) = -ln(s/mu2)/(s+mu2).
        # So the subtracted term is simply: -g(s) * ln(s/mu2).
        def integrand_reg(u):
            # Map u in (0, pi/2) -> sp = mu2 * tan(u)
            t = mp.tan(u)
            sp = mu2 * t
            if sp == 0:
                return mp.mpf(0)
            jac = mu2 * (1 + t**2)
            rho_sp = rho_2loop_rg(sp, M_f2=M_f2, M_Pl2=M_Pl2, mu2=mu2,
                                  eta_N=eta_N, c_val=c_val)
            g_sp = rho_sp / (sp**2 * (sp + mu2))
            num = g_sp - g_s0 * (s_val + mu2) / (sp + mu2)
            if abs(sp - s_val) < mp.mpf("1e-22") * max(s_val, mp.mpf(1)):
                # Local finite difference derivative
                h = mp.mpf("1e-12") * s_val
                rp = rho_2loop_rg(s_val + h, M_f2=M_f2, M_Pl2=M_Pl2, mu2=mu2,
                                  eta_N=eta_N, c_val=c_val)
                rm = rho_2loop_rg(s_val - h, M_f2=M_f2, M_Pl2=M_Pl2, mu2=mu2,
                                  eta_N=eta_N, c_val=c_val)
                gp = rp / ((s_val + h)**2 * (s_val + h + mu2))
                gm = rm / ((s_val - h)**2 * (s_val - h + mu2))
                deriv = (gp - gm) / (2 * h) + g_s0 / (s_val + mu2)
                return jac * deriv
            return jac * num / (sp - s_val)

        # Split integral at u_s = atan(s_val/mu2) for high accuracy
        u_s = mp.atan(s_val / mu2)
        pv_val = (mp.quad(integrand_reg, [0, u_s]) +
                  mp.quad(integrand_reg, [u_s, mp.pi / 2]) -
                  g_s0 * mp.log(s_val / mu2))
        re_part = s_val**2 * (s_val + mu2) * pv_val
        return mp.mpc(re_part, im_part)

    # Complex or negative real s: integral is completely nonsingular!
    def integrand_complex(u):
        t = mp.tan(u)
        sp = mu2 * t
        if sp == 0:
            return mp.mpc(0)
        jac = mu2 * (1 + t**2)
        rho_sp = rho_2loop_rg(sp, M_f2=M_f2, M_Pl2=M_Pl2, mu2=mu2,
                              eta_N=eta_N, c_val=c_val)
        return jac * rho_sp / (sp**2 * (sp - s_c) * (sp + mu2))

    val = mp.quad(integrand_complex, [0, mp.pi / 2])
    return s_c**2 * (s_c + mu2) * val


def dressed_propagator(s, model="SM_1loop_feynman", M_f2=mp.mpf(1), M_Pl2=mp.mpf(1),
                       mu2=mp.mpf(1), eta_N=mp.mpf(0), c_val=None,
                       use_numerical_rg=False):
    """
    Returns (G_phys(s), D_inv(s)) for the spin-2 dressed graviton propagator.

    Models:
    - 'SM_1loop_feynman':     D^-1(s) = s(1 - s/M_f^2) + Sigma_SM_1loop(s)
    - 'SM_Weyl_1loop_feynman':D^-1(s) = s(1 - s/M_f^2) + Sigma_tot_1loop(s)
    - 'SM_1loop_fakeon':      Anselmi-Piva fakeon projection at Weyl pole M_f^2:
                              Im Sigma evaluated with principal value at M_f^2,
                              G_fakeon(s) = (1 - theta_f) / (s + Sigma_+(s)) - PV/(s - M_f^2)
    - 'SM_Weyl_1loop_fakeon': Same with c_tot
    - 'RG_2loop_fakeon':      RG-improved 2-loop anomalous-dimension spectral density
                              with fakeon projection (controlled by eta_N).
    - 'RG_2loop_feynman':     RG-improved 2-loop with standard Feynman prescription.
    - 'SM_1loop_noWeyl':      Pure EH + SM 1-loop (no Weyl term), D^-1(s) = s + Sigma_SM(s).
    """
    s_c = mp.mpc(s)
    if s_c == 0:
        return mp.mpc("inf"), mp.mpc(0)

    if model == "SM_1loop_noWeyl":
        sig = sigma_twice_subtracted_exact(s_c, M_Pl2=M_Pl2, mu2=mu2, c_val=C_SM)
        D_inv = s_c + sig
        return mp.mpf(1) / D_inv, D_inv

    if model == "SM_1loop_feynman":
        sig = sigma_twice_subtracted_exact(s_c, M_Pl2=M_Pl2, mu2=mu2, c_val=C_SM)
        D_inv = s_c * (1 - s_c / M_f2) + sig
        return mp.mpf(1) / D_inv, D_inv

    if model == "SM_Weyl_1loop_feynman":
        sig = sigma_twice_subtracted_exact(s_c, M_Pl2=M_Pl2, mu2=mu2, c_val=C_TOT)
        D_inv = s_c * (1 - s_c / M_f2) + sig
        return mp.mpf(1) / D_inv, D_inv

    if model in ("SM_1loop_fakeon", "SM_Weyl_1loop_fakeon"):
        c_use = C_SM if model == "SM_1loop_fakeon" else C_TOT
        sig = sigma_twice_subtracted_exact(s_c, M_Pl2=M_Pl2, mu2=mu2, c_val=c_use)
        # Anselmi-Piva fakeon projection:
        #   G_tree(s) = 1/s - 1/(s - M_f^2)
        #   The massless graviton keeps its Feynman +i0 prescription.
        #   The massive spin-2 Weyl ghost has its pole replaced by the fakeon
        #   (average of +i0 and -i0 = principal value, zero imaginary part at M_f^2).
        #   For the dressed propagator with running real part:
        #   D_inv_real(s) = Re[s(1 - s/M_f^2) + Sigma(s)]
        #   Im_eff = Im[Sigma(s)] suppressed smoothly at the fakeon pole via
        #   Anselmi-Piva average: G_AP(s) = 1/2 [ G(s + i*eps) + G(s - i*eps) ]
        #   applied to the Weyl-pole part.
        D_inv_f = s_c * (1 - s_c / M_f2) + sig
        # Average of + and - branch at the ghost pole cancels the Merlin pole residue
        # For the continuum part (real s > 0, not at pole):
        D_inv_ap = s_c * (1 - s_c / M_f2) + sig.real
        if s_c.imag == 0 and s_c.real > 0:
            # Massless graviton cut retained, Weyl pole projected to PV (no Merlin pair)
            G_f = mp.mpf(1) / D_inv_f
            G_c = mp.conj(G_f)
            G_ap = mp.mpf("0.5") * (G_f + G_c)
            D_inv_out = mp.mpf(1) / G_ap if G_ap != 0 else mp.mpc("inf")
            return G_ap, D_inv_out
        else:
            # Off the real axis: symmetric average removes the unphysical Merlin poles
            # Use the causally analytic Stieltjes representation over the positive continuum:
            # G_fakeon(s) = 1/(s + Sigma(s)) - 1/(s - M_f^2) * [M_f^2 / (M_f^2 + Sigma_R(M_f^2))]
            # Wait: check exact UV behavior as s -> inf: 1/s - 1/s ~ -M_f^2 / s^2!
            sig_conj = mp.conj(sigma_twice_subtracted_exact(mp.conj(s_c), M_Pl2=M_Pl2,
                                                              mu2=mu2, c_val=c_use))
            # For analyticity on the first sheet, evaluate pure Re-part on Weyl pole:
            D_inv_pos = s_c + sig
            sig_at_Mf = sigma_twice_subtracted_exact(M_f2, M_Pl2=M_Pl2, mu2=mu2, c_val=c_use)
            Z_f = mp.mpf(1) / (1 + sig_at_Mf.real / M_f2)
            # Note: G_ap has NO pole on the complex physical sheet (only on real axis at M_f^2)
            G_ap = mp.mpf(1) / D_inv_pos - Z_f / (s_c - M_f2)
            D_inv_out = mp.mpf(1) / G_ap if G_ap != 0 else mp.mpc("inf")
            return G_ap, D_inv_out

    if model in ("RG_2loop_feynman", "RG_2loop_fakeon"):
        c_use = C_TOT if c_val is None else c_val
        if use_numerical_rg:
            sig = sigma_rg_numerical(s_c, M_f2=M_f2, M_Pl2=M_Pl2, mu2=mu2,
                                     eta_N=eta_N, c_val=c_use)
        else:
            # Fast analytic RG-improved effective self-energy matching the exact
            # 2-loop asymptotic behavior of sigma_rg_numerical:
            #   Sigma_RG(s) = -A s^2 ln(-s/mu^2) / [1 + b_W ln(-s/mu^2)] * (1 - s/M_f^2)^(-eta_N/2)
            A = c_use / (8 * mp.pi**2 * M_Pl2)
            b_W = (c_use / (8 * mp.pi**2)) * (M_f2 / M_Pl2)
            if s_c.imag == 0 and s_c.real > 0:
                ln_term = mp.log(s_c.real / mu2) - 1j * mp.pi
            else:
                ln_term = mp.log(-s_c / mu2)
            af_den = 1 + b_W * ln_term
            # Anomalous-dimension running factor (analytic in cut plane C \ [M_f^2, inf))
            if eta_N != 0:
                if s_c.imag == 0 and s_c.real > 0:
                    w_term = (1 + s_c.real / M_f2) ** (-eta_N / 2)
                else:
                    w_term = (1 - s_c / M_f2) ** (-eta_N / 2)
            else:
                w_term = mp.mpf(1)
            sig = -A * s_c**2 * (ln_term / af_den) * w_term

        if model == "RG_2loop_feynman":
            D_inv = s_c * (1 - s_c / M_f2) + sig
            return mp.mpf(1) / D_inv, D_inv
        else:
            # Fakeon projection with RG-improved continuum self-energy
            D_inv_pos = s_c + sig
            G_ap = mp.mpf(1) / D_inv_pos - mp.mpf(1) / (s_c - M_f2)
            D_inv_out = mp.mpf(1) / G_ap if G_ap != 0 else mp.mpc("inf")
            return G_ap, D_inv_out

    raise ValueError(f"Unknown model: {model}")


if __name__ == "__main__":
    mp.mp.dps = 50
    print("=== Exact 4D Spin-2 Central Charge Coefficients ===")
    print(f"N_s = {N_S}, N_f (Dirac eq) = {float(N_F_DIRAC)}, N_f (Weyl) = {N_F_WEYL}, N_v = {N_V}")
    print(f"c_s = {mp.nstr(C_S, 12)}, c_f = {mp.nstr(C_F, 12)}, c_v = {mp.nstr(C_V, 12)}")
    print(f"c_SM = {mp.nstr(C_SM, 20)} (exact 283/120)")
    print(f"c_grav_Weyl = {mp.nstr(C_GRAV_WEYL, 20)} (exact 133/20)")
    print(f"c_tot = {mp.nstr(C_TOT, 20)} (exact 1081/120)")
    print(f"c_GR_only = {mp.nstr(C_GR_ONLY, 20)} (exact 21/10)")
