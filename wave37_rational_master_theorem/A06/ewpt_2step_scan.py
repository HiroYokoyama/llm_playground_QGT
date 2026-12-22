import json
import time
import csv
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

# ==============================================================================
# 1. PHYSICAL CONSTANTS & SM INPUTS
# ==============================================================================
V_EW = 246.22
M_H = 125.10
M_T = 172.69
M_W = 80.377
M_Z = 91.1876

G2 = 2.0 * M_W / V_EW
G1 = 2.0 * np.sqrt(M_Z**2 - M_W**2) / V_EW
YT = np.sqrt(2.0) * M_T / V_EW
LAM_H = M_H**2 / (2.0 * V_EW**2)
MU_H2 = -LAM_H * V_EW**2
GS_2 = 4.0 * np.pi * 0.1179

G_STAR = 107.75

# ==============================================================================
# 2. FAST SPLINE-CACHED THERMAL INTEGRALS J_B(x), J_F(x)
# ==============================================================================
def _jb_exact(y2):
    if y2 >= 0.0:
        if y2 > 300.0:
            return 0.0
        def integrand(x):
            arg = np.sqrt(x*x + y2)
            if arg > 100.0:
                return 0.0
            return x*x * np.log(-np.expm1(-arg))
        val, _ = quad(integrand, 0.0, max(30.0, np.sqrt(max(y2, 0.0)) + 25.0), epsabs=1e-10, epsrel=1e-8)
        return val
    ln_ab = 1.5 - 2.0*np.euler_gamma + 2.0*np.log(4.0*np.pi)
    abs_y2 = max(-y2, 1e-12)
    return -np.pi**4/45.0 + np.pi**2/12.0 * y2 - (y2**2)/32.0 * np.log(abs_y2 / np.exp(ln_ab))

def _jf_exact(y2):
    if y2 >= 0.0:
        if y2 > 300.0:
            return 0.0
        def integrand(x):
            arg = np.sqrt(x*x + y2)
            if arg > 100.0:
                return 0.0
            return -x*x * np.log1p(np.exp(-arg))
        val, _ = quad(integrand, 0.0, max(30.0, np.sqrt(max(y2, 0.0)) + 25.0), epsabs=1e-10, epsrel=1e-8)
        return val
    ln_af = 1.5 - 2.0*np.euler_gamma + 2.0*np.log(np.pi)
    abs_y2 = max(-y2, 1e-12)
    return -7.0*np.pi**4/360.0 + np.pi**2/24.0 * y2 + (y2**2)/32.0 * np.log(abs_y2 / np.exp(ln_af))

def build_thermal_splines():
    xg = np.unique(np.concatenate([
        np.linspace(-2.5, -1e-4, 40),
        np.linspace(0.0, 2.0, 120),
        np.linspace(2.05, 20.0, 120),
        np.linspace(21.0, 250.0, 80),
    ]))
    jb = np.array([_jb_exact(float(x)) for x in xg])
    jf = np.array([_jf_exact(float(x)) for x in xg])
    return CubicSpline(xg, jb, extrapolate=False), CubicSpline(xg, jf, extrapolate=False)

SP_JB, SP_JF = build_thermal_splines()

def J_B(x):
    x = np.asarray(x, dtype=float)
    res = SP_JB(np.clip(x, -2.5, 250.0))
    return np.where(x > 250.0, 0.0, res)

def J_F(x):
    x = np.asarray(x, dtype=float)
    res = SP_JF(np.clip(x, -2.5, 250.0))
    return np.where(x > 250.0, 0.0, res)

# ==============================================================================
# 3. xSM EFFECTIVE POTENTIAL: ARNOLD-ESPINOSA (AE) & 3D EFT DIM REDUCTION
# ==============================================================================
class XSMModel:
    def __init__(self, M_phi, lam_Hp, lam_p, mu3=0.0, scheme="AE", mu_T_factor=7.0555):
        self.M_phi = float(M_phi)
        self.lam_Hp = float(lam_Hp)
        self.lam_p = float(lam_p)
        self.mu3 = float(mu3)
        self.scheme = scheme
        self.mu_T_factor = float(mu_T_factor)
        self.mu_ren = V_EW

        self.lam_H = LAM_H
        self.mu_H2 = MU_H2
        self.mu_p2 = self.M_phi**2 - 0.5 * self.lam_Hp * V_EW**2

        self.c_h = (3.0/16.0)*G2**2 + (1.0/16.0)*G1**2 + 0.25*YT**2 + 0.5*self.lam_H + (1.0/12.0)*self.lam_Hp
        self.c_p = 0.25*self.lam_p + (1.0/3.0)*self.lam_Hp
        self.c_W = (11.0/6.0)*G2**2
        self.c_B = (11.0/6.0)*G1**2

        self.dmu_H2 = 0.0
        self.dlam_H = 0.0
        self.dmu_p2 = 0.0
        self._calibrate_counterterms()

    def _scalar_eigs(self, h, phi, pi_h=0.0, pi_p=0.0):
        a = self.mu_H2 + 3.0*self.lam_H*h*h + self.lam_Hp*phi*phi + pi_h
        d = self.mu_p2 + 3.0*self.lam_p*phi*phi + self.lam_Hp*h*h + 2.0*self.mu3*phi + pi_p
        b = 2.0*self.lam_Hp*h*phi
        tr = 0.5*(a + d)
        diff = 0.5*(a - d)
        disc = np.sqrt(diff*diff + b*b)
        return tr - disc, tr + disc

    def _v_cw_raw(self, h, phi):
        m1, m2 = self._scalar_eigs(h, phi)
        mG = self.mu_H2 + self.lam_H*h*h + self.lam_Hp*phi*phi
        mW = 0.25 * G2**2 * h*h
        mZ = 0.25 * (G2**2 + G1**2) * h*h
        mt = 0.5 * YT**2 * h*h
        mu2 = self.mu_ren**2

        def cw(m2_val, n, c):
            mp = np.maximum(m2_val, 1e-12)
            return n / (64.0*np.pi**2) * mp*mp * (np.log(mp / mu2) - c)

        return (cw(m1, 1.0, 1.5) + cw(m2, 1.0, 1.5) + cw(mG, 3.0, 1.5)
                + cw(mW, 6.0, 5.0/6.0) + cw(mZ, 3.0, 5.0/6.0) + cw(mt, -12.0, 1.5))

    def _calibrate_counterterms(self):
        v = V_EW
        eps = 1e-2
        d1h = (self._v_cw_raw(v + eps, 0.0) - self._v_cw_raw(v - eps, 0.0)) / (2.0*eps)
        d2h = (self._v_cw_raw(v + eps, 0.0) - 2.0*self._v_cw_raw(v, 0.0) + self._v_cw_raw(v - eps, 0.0)) / (eps*eps)
        d2p = (self._v_cw_raw(v, eps) - 2.0*self._v_cw_raw(v, 0.0) + self._v_cw_raw(v, -eps)) / (eps*eps)
        self.dlam_H = (d1h / v - d2h) / (2.0 * v * v)
        self.dmu_H2 = -d1h / v - self.dlam_H * v * v
        self.dmu_p2 = -d2p

    def v_eff_ae(self, h, phi, T):
        h = np.asarray(h, dtype=float)
        phi = np.asarray(phi, dtype=float)
        V0 = (0.5*self.mu_H2*h*h + 0.25*self.lam_H*h**4
              + 0.5*self.mu_p2*phi*phi + 0.25*self.lam_p*phi**4
              + 0.5*self.lam_Hp*h*h*phi*phi + (self.mu3/3.0)*phi**3)
        Vct = 0.5*self.dmu_H2*h*h + 0.25*self.dlam_H*h**4 + 0.5*self.dmu_p2*phi*phi
        Vcw = self._v_cw_raw(h, phi) + Vct
        if T <= 1e-6:
            return V0 + Vcw

        T2 = T*T
        T4 = T2*T2
        m1, m2 = self._scalar_eigs(h, phi)
        mG = self.mu_H2 + self.lam_H*h*h + self.lam_Hp*phi*phi
        mW = 0.25 * G2**2 * h*h
        mZ = 0.25 * (G2**2 + G1**2) * h*h
        mt = 0.5 * YT**2 * h*h

        VT = (T4 / (2.0*np.pi**2)) * (
            J_B(m1/T2) + J_B(m2/T2) + 3.0*J_B(mG/T2)
            + 6.0*J_B(mW/T2) + 3.0*J_B(mZ/T2)
            + 12.0*J_F(mt/T2)
        )

        pi_h = self.c_h * T2
        pi_p = self.c_p * T2
        m1_d, m2_d = self._scalar_eigs(h, phi, pi_h=pi_h, pi_p=pi_p)
        mG_d = mG + pi_h
        mWL_d = mW + self.c_W * T2
        a_g = 0.25*G2**2*h*h + self.c_W*T2
        d_g = 0.25*G1**2*h*h + self.c_B*T2
        b_g = -0.25*G1*G2*h*h
        tr_g = 0.5*(a_g + d_g)
        disc_g = np.sqrt((0.5*(a_g - d_g))**2 + b_g*b_g)
        mZL_d, mAL_d = tr_g + disc_g, tr_g - disc_g

        def daisy(m_d, m_0, n):
            return -T/(12.0*np.pi) * n * (np.maximum(m_d, 0.0)**1.5 - np.maximum(m_0, 0.0)**1.5)

        Vd = (daisy(m1_d, m1, 1.0) + daisy(m2_d, m2, 1.0) + daisy(mG_d, mG, 3.0)
              + daisy(mWL_d, mW, 2.0) + daisy(mZL_d, mZ, 1.0) + daisy(mAL_d, 0.0, 1.0))
        return V0 + Vcw + VT + Vd

    def eft_3d_params(self, T):
        T2 = T*T
        mu_T = self.mu_T_factor * T
        k1 = 1.0 / (16.0 * np.pi**2)
        lr = np.log((mu_T / self.mu_ren)**2)

        b_H = (24.0*self.lam_H**2 + 2.0*self.lam_Hp**2 - 6.0*YT**4
               + (3.0/8.0)*(2.0*G2**4 + (G2**2 + G1**2)**2)
               - self.lam_H*(9.0*G2**2 + 3.0*G1**2 - 12.0*YT**2))
        b_Hp = self.lam_Hp*(12.0*self.lam_H + 6.0*self.lam_p + 8.0*self.lam_Hp
                            - 4.5*G2**2 - 1.5*G1**2 + 6.0*YT**2)
        b_p = 18.0*self.lam_p**2 + 8.0*self.lam_Hp**2

        lamH_mu = self.lam_H + 0.5*k1*b_H*lr
        lamHp_mu = self.lam_Hp + 0.5*k1*b_Hp*lr
        lamp_mu = self.lam_p + 0.5*k1*b_p*lr

        mD_W = np.sqrt(self.c_W) * T
        mD_B = np.sqrt(self.c_B) * T
        dlamH_temp = -1.0/(16.0*np.pi) * (3.0*G2**4*T/(4.0*mD_W) + G1**4*T/(4.0*mD_B))
        dlamH_fin = k1 * (2.0/3.0*G2**4 + 1.0/3.0*G1**4 + 2.0/3.0*G1**2*G2**2 - 12.0*YT**4*np.log(2.0))

        muH2_1L = self.mu_H2 * (1.0 + 0.5*k1*(12.0*self.lam_H - 4.5*G2**2 - 1.5*G1**2 + 6.0*YT**2)*lr) + self.c_h*T2
        mup2_1L = self.mu_p2 * (1.0 + 0.5*k1*(6.0*self.lam_p + 4.0*self.lam_Hp)*lr) + self.c_p*T2

        L_scale = np.log(mu_T / (2.0*np.pi*T))
        dm_h2_2L = k1 * T2 * (
            (2.0/3.0)*GS_2*YT**2*(3.0*L_scale + 1.0)
            + G2**2*(0.75*G2**2 + 0.125*G1**2 + 1.5*self.lam_H)*(2.0*L_scale + 1.0)
            - (2.0/3.0)*self.lam_Hp**2*(np.log(mu_T / (np.sqrt(max(self.c_p, 1e-4))*T)) + 0.5)
            - 2.0*self.lam_H**2*(np.log(mu_T / (np.sqrt(max(self.c_h, 1e-4))*T)) + 0.5)
        )
        dm_p2_2L = k1 * T2 * (
            - (4.0/3.0)*self.lam_Hp**2*(np.log(mu_T / (np.sqrt(max(self.c_h, 1e-4))*T)) + 0.5)
            + 2.0*self.lam_Hp*(0.25*YT**2 + (3.0/16.0)*G2**2 + (1.0/16.0)*G1**2)*(L_scale + 0.5)
            - 1.5*self.lam_p**2*(np.log(mu_T / (np.sqrt(max(self.c_p, 1e-4))*T)) + 0.5)
        )
        dmuH2_temp = -1.0/(8.0*np.pi) * (3.0*G2**2*mD_W + G1**2*mD_B) * T

        return {
            "muH2_3": muH2_1L + dm_h2_2L + dmuH2_temp,
            "mup2_3": mup2_1L + dm_p2_2L,
            "lamH_3": lamH_mu + dlamH_temp + dlamH_fin,
            "lamHp_3": lamHp_mu,
            "lamp_3": lamp_mu,
            "dm_h2_2L": dm_h2_2L,
            "dm_p2_2L": dm_p2_2L,
        }

    def v_eff_3deft(self, h, phi, T):
        h = np.asarray(h, dtype=float)
        phi = np.asarray(phi, dtype=float)
        if T <= 1e-6:
            return self.v_eff_ae(h, phi, 0.0)
        p = self.eft_3d_params(T)
        Vtree = (0.5*p["muH2_3"]*h*h + 0.25*p["lamH_3"]*h**4
                 + 0.5*p["mup2_3"]*phi*phi + 0.25*p["lamp_3"]*phi**4
                 + 0.5*p["lamHp_3"]*h*h*phi*phi + (self.mu3/3.0)*phi**3)
        a = p["muH2_3"] + 3.0*p["lamH_3"]*h*h + p["lamHp_3"]*phi*phi
        d = p["mup2_3"] + 3.0*p["lamp_3"]*phi*phi + p["lamHp_3"]*h*h + 2.0*self.mu3*phi
        b = 2.0*p["lamHp_3"]*h*phi
        tr = 0.5*(a + d)
        disc = np.sqrt((0.5*(a - d))**2 + b*b)
        m1, m2 = tr - disc, tr + disc
        mG = p["muH2_3"] + p["lamH_3"]*h*h + p["lamHp_3"]*phi*phi
        mW = 0.25 * G2**2 * h*h
        mZ = 0.25 * (G2**2 + G1**2) * h*h
        V3_1L = -T/(12.0*np.pi) * (
            np.maximum(m1, 0.0)**1.5 + np.maximum(m2, 0.0)**1.5
            + 3.0*np.maximum(mG, 0.0)**1.5
            + 4.0*np.maximum(mW, 0.0)**1.5 + 2.0*np.maximum(mZ, 0.0)**1.5
        )
        return Vtree + V3_1L

    def V(self, h, phi, T):
        return self.v_eff_3deft(h, phi, T) if self.scheme == "3DEFT" else self.v_eff_ae(h, phi, T)

    def t0_global_ew_ok(self):
        v_ew = float(self.V(V_EW, 0.0, 0.0))
        ws = np.linspace(-400.0, 400.0, 161)
        v_p = self.V(np.zeros_like(ws), ws, 0.0)
        return bool(v_ew < float(np.min(v_p)) - 1.0)

    def find_minima_axes(self, T):
        """Pure vectorized axis scan + parabolic polish (zero scipy.optimize overhead)."""
        hs = np.linspace(0.0, 260.0, 131)
        vh = self.V(hs, np.zeros_like(hs), T)
        ih = int(np.argmin(vh))
        h_min, v_hmin = float(hs[ih]), float(vh[ih])
        if 0 < ih < len(hs) - 1:
            dx = hs[1] - hs[0]
            denom = vh[ih-1] - 2.0*vh[ih] + vh[ih+1]
            if denom > 1e-12:
                shift = np.clip(0.5*(vh[ih-1] - vh[ih+1])/denom, -0.5, 0.5)
                hc = h_min + shift*dx
                vc = float(self.V(hc, 0.0, T))
                if vc < v_hmin:
                    h_min, v_hmin = hc, vc

        if self.mu3 == 0.0:
            ws = np.linspace(0.0, 320.0, 161)
        else:
            ws = np.linspace(-400.0, 320.0, 241)
        vp = self.V(np.zeros_like(ws), ws, T)
        ip = int(np.argmin(vp))
        w_min, v_wmin = float(ws[ip]), float(vp[ip])
        if 0 < ip < len(ws) - 1:
            dx = ws[1] - ws[0]
            denom = vp[ip-1] - 2.0*vp[ip] + vp[ip+1]
            if denom > 1e-12:
                shift = np.clip(0.5*(vp[ip-1] - vp[ip+1])/denom, -0.5, 0.5)
                wc = w_min + shift*dx
                vc = float(self.V(0.0, wc, T))
                if vc < v_wmin:
                    w_min, v_wmin = wc, vc
        return (h_min, v_hmin), (w_min, v_wmin)

# ==============================================================================
# 4. FAST EXACT 1D BOUNCE + 2D PATH-DEFORMATION BOUNCE
# ==============================================================================
def solve_1d_bounce(V_func, phi_false, phi_true, n_shoot=42):
    L = abs(phi_true - phi_false)
    if L < 1.0:
        return None
    sgn = 1.0 if phi_true > phi_false else -1.0
    s_grid = np.linspace(0.0, L, 200)
    v_grid = V_func(phi_false + sgn * s_grid)
    v_grid = v_grid - v_grid[0]
    v_true = float(v_grid[-1])
    if v_true >= 0.0:
        return None

    v_max_idx = int(np.argmax(v_grid))
    v_max = float(v_grid[v_max_idx])
    if v_max <= 1e-4:
        return None
    neg_after = np.where(v_grid[v_max_idx:] < 0.0)[0]
    if len(neg_after) == 0:
        return None
    s_exit = s_grid[v_max_idx + int(neg_after[0])]

    sp = CubicSpline(s_grid, v_grid)
    dsp = sp.derivative(1)
    v_scale = max(v_max, abs(v_true), 1.0)
    s3_pref = (L**3) / np.sqrt(v_scale)

    def v_hat(u):
        return float(sp(u * L)) / v_scale

    def dv_hat(u):
        return float(dsp(u * L)) * L / v_scale

    u_lo = s_exit / L
    u_hi = 1.0
    if u_lo >= u_hi - 1e-6:
        return None

    def shoot(u0, return_action=False):
        r = 1e-4
        dv0 = dv_hat(u0)
        u = u0 + (1.0/6.0)*dv0*r*r
        du = (1.0/3.0)*dv0*r
        dr = 0.025
        s3_int = 0.0
        for _ in range(700):
            k1u = du
            k1v = dv_hat(min(max(u, 0.0), 1.0)) - 2.0*du/r
            r2 = r + 0.5*dr
            u2 = u + 0.5*dr*k1u
            du2 = du + 0.5*dr*k1v
            k2u = du2
            k2v = dv_hat(min(max(u2, 0.0), 1.0)) - 2.0*du2/r2
            u3 = u + 0.5*dr*k2u
            du3 = du + 0.5*dr*k2v
            k3u = du3
            k3v = dv_hat(min(max(u3, 0.0), 1.0)) - 2.0*du3/r2
            r4 = r + dr
            u4 = u + dr*k3u
            du4 = du + dr*k3v
            k4u = du4
            k4v = dv_hat(min(max(u4, 0.0), 1.0)) - 2.0*du4/r4
            u_new = u + (dr/6.0)*(k1u + 2*k2u + 2*k3u + k4u)
            du_new = du + (dr/6.0)*(k1v + 2*k2v + 2*k3v + k4v)
            if return_action:
                rm = 0.5*(r + r4)
                um = 0.5*(u + u_new)
                dum = 0.5*(du + du_new)
                s3_int += 4.0*np.pi*rm*rm*dr*(0.5*dum*dum + v_hat(min(max(um, 0.0), 1.0)))
            if u_new < 0.0:
                return ("overshoot", s3_int) if return_action else "overshoot"
            if du_new > 0.0 and u_new < u0:
                return ("undershoot", s3_int) if return_action else "undershoot"
            if u_new < 1e-3 and abs(du_new) < 1e-3:
                return ("converged", s3_int) if return_action else "converged"
            if u_new > 1.05:
                return ("undershoot", s3_int) if return_action else "undershoot"
            u, du, r = u_new, du_new, r4
            if dr < 0.15:
                dr *= 1.02
        return ("undershoot", s3_int) if return_action else "undershoot"

    if shoot(u_hi - 1e-4) != "overshoot":
        found_ov = False
        for logd in np.linspace(-4, -12, 17):
            u_try = 1.0 - 10.0**logd
            if shoot(u_try) == "overshoot":
                u_hi = u_try
                found_ov = True
                break
        if not found_ov:
            sigma = float(np.trapezoid(np.sqrt(2.0*np.maximum(v_grid, 0.0)), s_grid))
            return 16.0*np.pi/3.0 * (sigma**3) / (v_true**2)

    if shoot(u_lo) == "overshoot":
        _, s3_hat = shoot(u_lo, return_action=True)
        return max(0.0, float(s3_hat * s3_pref))

    lo, hi = u_lo, u_hi
    for _ in range(n_shoot):
        mid = 0.5*(lo + hi)
        if mid == lo or mid == hi:
            break
        st = shoot(mid)
        if st == "overshoot":
            hi = mid
        elif st == "converged":
            lo = hi = mid
            break
        else:
            lo = mid

    _, s3_hat = shoot(0.5*(lo + hi), return_action=True)
    if s3_hat <= 0.0:
        sigma = float(np.trapezoid(np.sqrt(2.0*np.maximum(v_grid, 0.0)), s_grid))
        return 16.0*np.pi/3.0 * (sigma**3) / (v_true**2)
    return float(s3_hat * s3_pref)

def solve_2d_bounce(model, T, p_false, p_true, n_pts=35, n_iter=8):
    pf = np.array(p_false, dtype=float)
    pt = np.array(p_true, dtype=float)
    t_param = np.linspace(0.0, 1.0, n_pts)
    pts = pf[None, :] * (1.0 - t_param[:, None]) + pt[None, :] * t_param[:, None]

    def eval_along(s_vals, path_pts):
        ds = np.sqrt(np.sum(np.diff(path_pts, axis=0)**2, axis=1))
        arc = np.concatenate([[0.0], np.cumsum(ds)])
        return model.V(np.interp(s_vals, arc, path_pts[:, 0]), np.interp(s_vals, arc, path_pts[:, 1]), T)

    def arc_len(path_pts):
        return float(np.sum(np.sqrt(np.sum(np.diff(path_pts, axis=0)**2, axis=1))))

    L1 = arc_len(pts)
    s3_1d = solve_1d_bounce(lambda s: eval_along(s, pts), 0.0, L1)
    if s3_1d is None:
        return None, None

    best_s3 = s3_1d
    eps_g = 0.25
    step_scale = 0.16
    for _ in range(n_iter):
        hi, pi = pts[1:-1, 0], pts[1:-1, 1]
        gh = (model.V(hi + eps_g, pi, T) - model.V(hi - eps_g, pi, T)) / (2.0*eps_g)
        gp = (model.V(hi, pi + eps_g, T) - model.V(hi, pi - eps_g, T)) / (2.0*eps_g)
        grad = np.column_stack([gh, gp])
        tang = pts[2:, :] - pts[:-2, :]
        tang /= np.sqrt(np.sum(tang**2, axis=1, keepdims=True)) + 1e-12
        n_force = -(grad - np.sum(grad*tang, axis=1, keepdims=True)*tang)
        max_f = float(np.max(np.sqrt(np.sum(n_force**2, axis=1)))) + 1e-12
        delta = step_scale * (n_force / max_f) * min(L1 * 0.08, 12.0)

        cand = pts.copy()
        cand[1:-1, :] = pts[1:-1, :] + delta
        cand[:, 0] = np.maximum(cand[:, 0], 0.0)
        cand[1:-1, :] = 0.7*cand[1:-1, :] + 0.15*(cand[:-2, :] + cand[2:, :])
        ds = np.sqrt(np.sum(np.diff(cand, axis=0)**2, axis=1))
        arc = np.concatenate([[0.0], np.cumsum(ds)])
        arc_u = np.linspace(0.0, arc[-1], n_pts)
        cand_u = np.column_stack([np.interp(arc_u, arc, cand[:, 0]), np.interp(arc_u, arc, cand[:, 1])])
        s3_c = solve_1d_bounce(lambda s: eval_along(s, cand_u), 0.0, arc[-1])
        if s3_c is not None and s3_c < best_s3:
            best_s3, pts, L1 = s3_c, cand_u, arc[-1]
        else:
            step_scale *= 0.6
            if step_scale < 0.01:
                break
    return float(best_s3), float(s3_1d)

# ==============================================================================
# 5. GW SPECTRUM & LISA / DECIGO / BBO SNR
# ==============================================================================
def gw_snr(Tn, alpha, beta_H, vw=0.95):
    kappa = alpha / (0.73 + 0.083*np.sqrt(alpha) + alpha) if vw >= 0.9 else (vw**1.2)*(6.9*alpha/(1.36 - 0.037*np.sqrt(alpha) + alpha))
    kappa = min(max(kappa, 0.0), 1.0)
    U_f = np.sqrt(0.75 * kappa * alpha / (1.0 + alpha))
    H_tau_sw = (8.0*np.pi)**(1.0/3.0) * vw / (max(beta_H, 1e-3) * max(U_f, 1e-6))
    upsilon = 1.0 - 1.0 / np.sqrt(1.0 + 2.0 * H_tau_sw)
    f_sw = 1.9e-5 * (1.0/vw) * beta_H * (Tn/100.0) * (G_STAR/100.0)**(1.0/6.0)
    om_peak = 2.65e-6 * (1.0/beta_H) * (kappa*alpha/(1.0+alpha))**2 * (100.0/G_STAR)**(1.0/3.0) * vw * upsilon

    def omega_gw_h2(f):
        x = f / f_sw
        return om_peak * (x**3) * (7.0 / (4.0 + 3.0*x*x))**3.5

    H0_h = 3.24078e-18
    def omega_lisa_h2(f):
        L, f_star = 2.5e9, 19.09e-3
        P_oms = (1.5e-11)**2 * (1.0 + (2e-3/f)**4)
        P_acc = (3e-15)**2 * (1.0 + (0.4e-3/f)**2) * (1.0 + (f/8e-3)**4)
        S_n = (10.0/(3.0*L*L)) * (P_oms + 4.0*P_acc / ((2.0*np.pi*f)**4)) * (1.0 + 0.6*(f/f_star)**2)
        return (2.0*np.pi**2 / (3.0*H0_h**2)) * f**3 * S_n

    def omega_decigo_h2(f):
        fp = 7.36
        S_n = 7.05e-48*(1.0 + (f/fp)**2) + 4.8e-51*f**(-4)/(1.0 + (f/fp)**2) + 5.33e-52*f**(-4)
        return (2.0*np.pi**2 / (3.0*H0_h**2)) * f**3 * S_n

    def omega_bbo_h2(f):
        S_n = 2.0e-49*f**2 + 4.58e-49 + 1.26e-52*f**(-4)
        return (2.0*np.pi**2 / (3.0*H0_h**2)) * f**3 * S_n

    def calc_snr(fmin, fmax, noise_fn, T_yr):
        f = np.logspace(np.log10(fmin), np.log10(fmax), 400)
        return float(np.sqrt(T_yr * 3.15576e7 * np.trapezoid((omega_gw_h2(f) / noise_fn(f))**2, f)))

    return {
        "f_sw_Hz": float(f_sw),
        "Omega_sw_h2_peak": float(om_peak),
        "kappa_sw": float(kappa),
        "upsilon": float(upsilon),
        "LISA_SNR_3yr": calc_snr(1e-5, 0.5, omega_lisa_h2, 3.0),
        "LISA_SNR_4yr": calc_snr(1e-5, 0.5, omega_lisa_h2, 4.0),
        "DECIGO_SNR_4yr": calc_snr(1e-3, 100.0, omega_decigo_h2, 4.0),
        "BBO_SNR_4yr": calc_snr(1e-3, 100.0, omega_bbo_h2, 4.0),
    }

# ==============================================================================
# 6. ANALYZE A SINGLE PARAMETER POINT (FIXED DESCENDING T_c SEARCH!)
# ==============================================================================
def analyze_point(M_phi, lam_Hp, lam_p, mu3=0.0, scheme="AE", mu_T_factor=7.0555, do_2d=True):
    m = XSMModel(M_phi, lam_Hp, lam_p, mu3=mu3, scheme=scheme, mu_T_factor=mu_T_factor)
    if not m.t0_global_ew_ok():
        return {"status": "T0_SINGLET_GLOBAL", "M_phi": M_phi, "lam_Hp": lam_Hp, "lam_p": lam_p, "mu3": mu3}

    # Scan T DESCENDING from 210 down to 30 GeV
    Ts = np.linspace(210.0, 30.0, 37)
    prev_diff = None
    prev_T = None
    Tc = None
    for T in Ts:
        (hm, vh), (wm, vw) = m.find_minima_axes(T)
        if abs(wm) > 10.0:
            if hm > 20.0:
                diff = vh - vw  # >0: singlet deeper; <=0: EW deeper
                if prev_diff is not None and prev_diff > 0.0 and diff <= 0.0:
                    Tc = float(prev_T + (T - prev_T) * prev_diff / (prev_diff - diff))
                    break
                prev_diff = diff
                prev_T = float(T)
            else:
                prev_diff = 1e9  # pure singlet vacuum deeper at high T
                prev_T = float(T)

    if Tc is None:
        return {"status": "NO_2STEP_TC", "M_phi": M_phi, "lam_Hp": lam_Hp, "lam_p": lam_p, "mu3": mu3}

    # Refine below Tc to find nucleation T_n where S3/T <= 140
    T_scan = np.linspace(Tc - 1.5, max(15.0, Tc - 85.0), 40)
    min_s3T_1d, min_s3T_2d = 1e9, 1e9
    Tn, Tn_s3T, best_T = None, None, None
    prev_T, prev_s3T = None, None
    records = []

    for T in T_scan:
        (hm, vh), (wm, vw) = m.find_minima_axes(T)
        if hm < 20.0 or abs(wm) < 5.0:
            break
        if vh >= vw:
            continue

        if do_2d:
            s3_2d, s3_1d = solve_2d_bounce(m, T, (0.0, wm), (hm, 0.0), n_pts=35, n_iter=7)
        else:
            L = np.hypot(hm, wm)
            s3_1d = solve_1d_bounce(lambda s: m.V((s/L)*hm, (1.0 - s/L)*wm, T), 0.0, L)
            s3_2d = s3_1d

        if s3_1d is None or s3_2d is None:
            continue

        s3T_1d, s3T_2d = s3_1d / T, s3_2d / T
        records.append((float(T), float(s3T_1d), float(s3T_2d)))
        if s3T_1d < min_s3T_1d:
            min_s3T_1d = s3T_1d
        if s3T_2d < min_s3T_2d:
            min_s3T_2d, best_T = s3T_2d, float(T)

        if s3T_2d <= 140.0 and Tn is None:
            if prev_s3T is not None and prev_s3T > 140.0:
                frac = (prev_s3T - 140.0) / (prev_s3T - s3T_2d)
                Tn = float(prev_T + frac * (T - prev_T))
            else:
                Tn = float(T)
            Tn_s3T = float(s3T_2d)
            break
        prev_T, prev_s3T = float(T), float(s3T_2d)

    out = {
        "status": "NUCLEATING" if Tn is not None else "NO_NUCLEATION",
        "M_phi": M_phi, "lam_Hp": lam_Hp, "lam_p": lam_p, "mu3": mu3,
        "scheme": scheme, "mu_T_factor": mu_T_factor,
        "mu_p2": float(m.mu_p2),
        "Tc_GeV": float(Tc),
        "min_S3T_1D": float(min_s3T_1d) if min_s3T_1d < 1e8 else None,
        "min_S3T_2D": float(min_s3T_2d) if min_s3T_2d < 1e8 else None,
        "best_T_GeV": best_T,
    }

    if Tn is not None:
        dT = 0.25
        (hm0, vh0), (wm0, vw0) = m.find_minima_axes(Tn)
        (hmp, vhp), (wmp, vwp) = m.find_minima_axes(Tn + dT)
        (hmm, vhm), (wmm, vwm) = m.find_minima_axes(Tn - dT)
        dV0 = vw0 - vh0
        ddV_dT = ((vwp - vhp) - (vwm - vhm)) / (2.0 * dT)
        rho_rad = (np.pi**2 / 30.0) * G_STAR * Tn**4
        alpha_pt = (dV0 - 0.25 * Tn * ddV_dT) / rho_rad

        dT_b = 0.5
        if do_2d:
            s3p, _ = solve_2d_bounce(m, Tn + dT_b, (0.0, wmp), (hmp, 0.0), n_pts=35, n_iter=7)
            s3m, _ = solve_2d_bounce(m, Tn - dT_b, (0.0, wmm), (hmm, 0.0), n_pts=35, n_iter=7)
        else:
            s3p = solve_1d_bounce(lambda s: m.V((s/np.hypot(hmp,wmp))*hmp, (1-s/np.hypot(hmp,wmp))*wmp, Tn+dT_b), 0.0, np.hypot(hmp,wmp))
            s3m = solve_1d_bounce(lambda s: m.V((s/np.hypot(hmm,wmm))*hmm, (1-s/np.hypot(hmm,wmm))*wmm, Tn-dT_b), 0.0, np.hypot(hmm,wmm))
        if s3p is not None and s3m is not None:
            beta_H = Tn * (s3p/(Tn+dT_b) - s3m/(Tn-dT_b)) / (2.0*dT_b)
        elif len(records) >= 2:
            beta_H = Tn * (records[-1][2] - records[-2][2]) / (records[-1][0] - records[-2][0])
        else:
            beta_H = 1e4
        beta_H = max(float(beta_H), 1.0)
        gw = gw_snr(Tn, max(float(alpha_pt), 1e-6), beta_H, vw=0.95)
        out.update({
            "Tn_GeV": float(Tn),
            "h_n_GeV": float(hm0),
            "w_n_GeV": float(wm0),
            "v_n_over_T_n": float(hm0 / Tn),
            "alpha_PT": float(alpha_pt),
            "beta_over_H": float(beta_H),
            **gw,
        })
    return out

if __name__ == "__main__":
    t0 = time.time()
    print("=== Wave 37 Track A6 (Fixed): Fast 2-Step EWPT Corner Scan & 3D EFT Check ===")

    M_grid = [110.0, 120.0, 125.0, 130.0, 135.0, 140.0, 145.0, 150.0]
    lamHp_grid = [0.40, 0.45, 0.50, 0.54, 0.58, 0.62, 0.657, 0.70]
    lamp_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]

    n_total = len(M_grid) * len(lamHp_grid) * len(lamp_grid)
    print(f"Scanning {n_total} points (mu3=0, Arnold-Espinosa 1-loop daisy)...")

    all_rows, nuc_points = [], []
    n_t0_fail = n_no_tc = n_tc_no_nuc = 0

    for M_phi in M_grid:
        for lhp in lamHp_grid:
            for lp in lamp_grid:
                r = analyze_point(M_phi, lhp, lp, mu3=0.0, scheme="AE", do_2d=False)
                st = r["status"]
                if st == "T0_SINGLET_GLOBAL":
                    n_t0_fail += 1
                    all_rows.append(r)
                    continue
                if st == "NO_2STEP_TC":
                    n_no_tc += 1
                    all_rows.append(r)
                    continue
                if r["min_S3T_1D"] is not None and r["min_S3T_1D"] < 600.0:
                    r = analyze_point(M_phi, lhp, lp, mu3=0.0, scheme="AE", do_2d=True)
                all_rows.append(r)
                if r["status"] == "NUCLEATING":
                    nuc_points.append(r)
                else:
                    n_tc_no_nuc += 1

    print(f"Grid 1 done in {time.time() - t0:.1f}s:")
    print(f"  T0 singlet global (excluded): {n_t0_fail}")
    print(f"  No 2-step Tc:                 {n_no_tc}")
    print(f"  2-step Tc, NO nucleation:     {n_tc_no_nuc}")
    print(f"  NUCLEATING (S3_2D/T <= 140):  {len(nuc_points)}")

    if nuc_points:
        nuc_sorted = sorted(nuc_points, key=lambda x: x["LISA_SNR_4yr"], reverse=True)
        print("\nTop 15 nucleating points (mu3=0, AE 1-loop daisy, v_w=0.95):")
        print(f"{'M_phi':>5} {'l_Hp':>5} {'l_p':>5} | {'Tc':>6} {'Tn':>6} {'v/T':>5} {'alpha':>7} {'b/H':>7} | {'LISA3':>7} {'LISA4':>7} {'DECIGO':>7} {'BBO':>7}")
        for x in nuc_sorted[:15]:
            print(f"{x['M_phi']:5.1f} {x['lam_Hp']:5.3f} {x['lam_p']:5.2f} | "
                  f"{x['Tc_GeV']:6.1f} {x['Tn_GeV']:6.1f} {x['v_n_over_T_n']:5.2f} "
                  f"{x['alpha_PT']:7.4f} {x['beta_over_H']:7.1f} | "
                  f"{x['LISA_SNR_3yr']:7.2f} {x['LISA_SNR_4yr']:7.2f} "
                  f"{x['DECIGO_SNR_4yr']:7.1f} {x['BBO_SNR_4yr']:7.1f}")

    # Grid 2: Soft Z2-breaking mu3 in [2, 5, 10, 15, 20] GeV
    print("\nScanning soft Z2-breaking mu3 in [2, 5, 10, 15, 20] GeV at M_phi=130 GeV...")
    mu3_rows = []
    for mu3 in [2.0, 5.0, 10.0, 15.0, 20.0]:
        for lhp in [0.54, 0.58, 0.62, 0.657, 0.70]:
            for lp in [0.05, 0.10, 0.15, 0.20]:
                r = analyze_point(130.0, lhp, lp, mu3=mu3, scheme="AE", do_2d=True)
                mu3_rows.append(r)

    nuc_mu3 = [x for x in mu3_rows if x["status"] == "NUCLEATING"]
    print(f"mu3 > 0 scan: {len(nuc_mu3)} / {len(mu3_rows)} nucleating")
    if nuc_mu3:
        top_m = sorted(nuc_mu3, key=lambda x: x["LISA_SNR_4yr"], reverse=True)[:8]
        for x in top_m:
            print(f"  mu3={x['mu3']:4.1f} l_Hp={x['lam_Hp']:.3f} l_p={x['lam_p']:.2f} | "
                  f"Tc={x['Tc_GeV']:.1f} Tn={x['Tn_GeV']:.1f} a={x['alpha_PT']:.4f} b/H={x['beta_over_H']:.1f} | "
                  f"LISA4={x['LISA_SNR_4yr']:.2f} DECIGO={x['DECIGO_SNR_4yr']:.1f}")

    # Grid 3: 3D EFT Dimensional Reduction Cross-Check
    bench = sorted(nuc_points, key=lambda x: x["LISA_SNR_4yr"], reverse=True)[:5] if nuc_points else \
            sorted([x for x in all_rows if x.get("Tc_GeV")], key=lambda x: x.get("min_S3T_2D") or 1e9)[:5]

    print("\n=== 3D EFT Dimensional Reduction Cross-Check (mu_T in [pi*T, 7.055*T, 4*pi*T]) ===")
    eft_compare = []
    for b in bench:
        M_phi, lhp, lp = b["M_phi"], b["lam_Hp"], b["lam_p"]
        print(f"\nBenchmark: M_phi={M_phi:.1f}, lam_Hp={lhp:.3f}, lam_p={lp:.2f}")
        print(f"  AE 1L daisy: Tc={b['Tc_GeV']:.2f}, " +
              (f"Tn={b['Tn_GeV']:.2f}, alpha={b['alpha_PT']:.4f}, beta/H={b['beta_over_H']:.1f}, LISA4={b['LISA_SNR_4yr']:.2f}"
               if b["status"] == "NUCLEATING" else f"NO_NUC (min S3/T={b.get('min_S3T_2D')})"))
        comp = {"AE": b, "3DEFT": {}}
        for label, fac in [("pi_T", np.pi), ("central_7.055T", 7.0555), ("4pi_T", 4.0*np.pi)]:
            reft = analyze_point(M_phi, lhp, lp, mu3=0.0, scheme="3DEFT", mu_T_factor=fac, do_2d=True)
            comp["3DEFT"][label] = reft
            if reft["status"] == "NUCLEATING":
                print(f"  3D EFT ({label:14s}): Tc={reft['Tc_GeV']:.2f}, Tn={reft['Tn_GeV']:.2f}, "
                      f"alpha={reft['alpha_PT']:.4f}, beta/H={reft['beta_over_H']:.1f}, LISA4={reft['LISA_SNR_4yr']:.2f}")
            else:
                print(f"  3D EFT ({label:14s}): status={reft['status']}, Tc={reft.get('Tc_GeV')}, min_S3T={reft.get('min_S3T_2D')}")
        eft_compare.append(comp)

    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "grid1_counts": {
            "total": n_total, "T0_singlet_global": n_t0_fail,
            "no_2step_Tc": n_no_tc, "Tc_no_nuc": n_tc_no_nuc,
            "nucleating": len(nuc_points),
        },
        "grid1_top_nucleating": sorted(nuc_points, key=lambda x: x["LISA_SNR_4yr"], reverse=True)[:15],
        "grid2_mu3_nucleating": sorted(nuc_mu3, key=lambda x: x["LISA_SNR_4yr"], reverse=True)[:15],
        "eft_comparison": eft_compare,
    }
    with open("w37_a6_scan_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    csv_cols = ["M_phi", "lam_Hp", "lam_p", "mu3", "status", "mu_p2", "Tc_GeV",
                "min_S3T_1D", "min_S3T_2D", "Tn_GeV", "v_n_over_T_n",
                "alpha_PT", "beta_over_H", "f_sw_Hz", "Omega_sw_h2_peak",
                "LISA_SNR_3yr", "LISA_SNR_4yr", "DECIGO_SNR_4yr", "BBO_SNR_4yr"]
    with open("w37_a6_grid1_full.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for row in all_rows:
            w.writerow(row)
    print(f"\nTotal runtime: {time.time() - t0:.2f}s. Saved w37_a6_scan_summary.json & w37_a6_grid1_full.csv")
