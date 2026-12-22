#!/usr/bin/env python3
"""
Wave 35 Track A8: Renormalization-Scale Prescription Independence Audit
for Unitarized Singlet-R^2 Inflation (S_W35).

Compares Prescription I (Jordan-frame cutoff, p=0) vs Prescription II
(Einstein-frame cutoff, p=1) and the interpolating family p in [0, 1]
using the exact 2-field 1-loop Coleman-Weinberg potential, exact curved
valley minimization, and full 2-field covariant Klein-Gordon integration.

Units: Reduced Planck mass M_P = 1 throughout.
"""

import json
import csv
import math
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from scipy.integrate import solve_ivp

# Observational benchmarks (P-ACT-LB 2025, arXiv:2503.14454; BK18)
A_S_OBS = 2.1e-9
NS_CENTER = 0.9743
NS_1SIGMA = 0.0034
NS_1SIGMA_LOW = NS_CENTER - NS_1SIGMA   # 0.9709
NS_1SIGMA_HIGH = NS_CENTER + NS_1SIGMA  # 0.9777
NS_2SIGMA_LOW = NS_CENTER - 2 * NS_1SIGMA  # 0.9675
NS_2SIGMA_HIGH = NS_CENTER + 2 * NS_1SIGMA # 0.9811
R_UPPER_95 = 0.036

SQRT_2_3 = math.sqrt(2.0 / 3.0)
INV_SQRT_6 = 1.0 / math.sqrt(6.0)
PI2_16 = 16.0 * math.pi**2


class SW35Model:
    """
    Unitarized Singlet-R^2 Einstein-frame potential:
      Omega^2(s) = exp(sqrt(2/3) * s)
      V_tree(s, phi) = [ (lam_phi/4)*phi^4 + (1/(8*alpha))*(Omega^2 - 1 - xi*phi^2)^2 ] / Omega^4
      M_H^2(s, phi)  = lam_Hphi * phi^2 / Omega^2
      V_1loop(s, phi)= (4 / (64*pi^2)) * M_H^4 * [ ln(M_H^2 / mu^2) - 3/2 ]

    Two renormalization-scale prescriptions supported:
      mode='standard_bs':
        mu_E(s, phi) = mu_0 * Omega^{-(1 - p)}
        -> M_H^2 / mu_E^2 = lam_Hphi * phi^2 / (mu_0^2 * Omega^{2p})
        p=0: Prescription I (fixed Jordan-frame scale mu_J = mu_0 -> +ln(Omega^2) positive tilt)
        p=1: Prescription II (fixed Einstein-frame scale mu_E = mu_0 -> log freezes as Omega->inf)
        Note: mu_0 is chosen so that ln(lam_Hphi * phi_ref^2 / mu_0^2) - 3/2 = c0 at s_ref.
      mode='literal_prompt':
        mu(s, phi) = y * phi / Omega^p
        -> M_H^2 / mu^2 = (lam_Hphi / y^2) * Omega^{2*(p - 1)}
        p=0: mu_I = y * phi -> -(ln(Omega^2)) negative tilt
        p=1: mu_II = y * phi / Omega -> exact constant log
    """

    def __init__(self, lam_Hphi, alpha_over_xi2, lam_phi, p=0.0,
                 xi=1.0e4, mode='standard_bs', c0=0.0, delta_lam_phi=0.0,
                 mu_ref_s=4.5):
        self.lam_Hphi = float(lam_Hphi)
        self.kappa = float(alpha_over_xi2)  # alpha / xi^2
        self.lam_phi = float(lam_phi) + float(delta_lam_phi)
        self.p = float(p)
        self.xi = float(xi)
        self.alpha = self.kappa * self.xi**2
        self.mode = mode
        self.c0 = float(c0)
        self.mu_ref_s = float(mu_ref_s)
        self.c_cw = self.lam_Hphi**2 / PI2_16  # 4/(64*pi^2) * lam_Hphi^2

        # Reference Omega^2 and tree-level valley phi^2 for c0 anchoring
        om2_ref = math.exp(SQRT_2_3 * self.mu_ref_s)
        self.phi2_ref = self.tree_valley_phi2(om2_ref)
        self.om2_ref = om2_ref

        # Rescaled variable z = xi * phi^2 / Omega^2 in [0, 1] makes numerics scale-invariant in xi!
        # Let's define dimensionless ratio u = (lam_phi) / (xi^2 / (2*alpha)) = 2 * kappa * lam_phi
        # and V_hat(s, z) = 8 * alpha * V_E(s, phi):
        #   8*alpha * (lam_phi/4)*phi^4/Omega^4 = 2*kappa*lam_phi * z^2
        #   8*alpha * (1/(8*alpha))*(Omega^2 - 1 - xi*phi^2)^2/Omega^4 = (1 - 1/Omega^2 - z)^2
        #   8*alpha * V_1loop = 8*kappa * c_cw * z^2 * [log_term]
        # Notice everything depends ONLY on (kappa, lam_phi, lam_Hphi, p), strictly independent of xi
        # (and overall scale alpha only sets A_s via V_0 = 1/(8*alpha))!

    def tree_valley_phi2(self, om2):
        # phi_v^2 = xi*(om2 - 1) / (xi^2 + 2*alpha*lam_phi)
        return self.xi * max(om2 - 1.0, 0.0) / (self.xi**2 + 2.0 * self.alpha * self.lam_phi)

    def tree_valley_z(self, om2):
        # z = xi * phi^2 / om2
        return (1.0 - 1.0 / om2) / (1.0 + 2.0 * self.kappa * self.lam_phi)

    def log_term(self, s, z):
        """Returns ln(M_H^2 / mu^2) - 3/2."""
        om2 = math.exp(SQRT_2_3 * s)
        z_safe = max(z, 1e-30)
        if self.mode == 'standard_bs':
            # M_H^2 / mu^2 = (lam_Hphi * phi^2) / (mu_0^2 * om2^p)
            # Anchor at (om2_ref, z_ref) so log_term = c0 there when p=0:
            z_ref = self.tree_valley_z(self.om2_ref)
            # phi^2 / phi_ref^2 = (z * om2) / (z_ref * om2_ref)
            ratio = (z_safe / z_ref) * ((om2 / self.om2_ref) ** (1.0 - self.p))
            return self.c0 + math.log(max(ratio, 1e-300))
        elif self.mode == 'literal_prompt':
            # M_H^2 / mu^2 = (lam_Hphi / y^2) * om2^{p - 1}
            # Anchor at om2_ref so log_term = c0 there when p=1:
            return self.c0 + (self.p - 1.0) * math.log(om2 / self.om2_ref)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def V_hat_sz(self, s, z):
        """Dimensionless potential V_hat = 8*alpha*V_E(s, z) where z = xi*phi^2/Omega^2."""
        om2 = math.exp(SQRT_2_3 * s)
        x = 1.0 / om2
        v_tree = 2.0 * self.kappa * self.lam_phi * z**2 + (1.0 - x - z)**2
        v_1loop = 8.0 * self.kappa * self.c_cw * z**2 * self.log_term(s, z)
        return v_tree + v_1loop

    def dlog_dz_s(self, s, z):
        """Partial derivative of log_term w.r.t. z at fixed s."""
        if self.mode == 'standard_bs':
            return 1.0 / max(z, 1e-30)
        else:
            return 0.0

    def dlog_ds_z(self, s, z):
        """Partial derivative of log_term w.r.t. s at fixed z."""
        if self.mode == 'standard_bs':
            return SQRT_2_3 * (1.0 - self.p)
        else:
            return SQRT_2_3 * (self.p - 1.0)

    def minimize_valley_z(self, s):
        """Exact numerical minimization of V_hat(s, z) over z >= 0 at fixed s."""
        om2 = math.exp(SQRT_2_3 * s)
        x = 1.0 / om2
        z_max = max(1.0 - x, 1e-8)
        z_tree = self.tree_valley_z(om2)
        upper = min(max(z_max * 1.15, z_tree * 1.5, 1e-4), 1.5)
        res = minimize_scalar(
            lambda z: self.V_hat_sz(s, z),
            bounds=(1e-12, upper),
            method='bounded',
            options={'xatol': 1e-9}
        )
        return float(res.x), float(res.fun)

    def valley_dV_ds_exact(self, s, z):
        """Exact total derivative dV_hat/ds along the valley using the envelope theorem."""
        om2 = math.exp(SQRT_2_3 * s)
        x = 1.0 / om2
        dx_ds = -SQRT_2_3 * x
        dvh_dx = -2.0 * (1.0 - x - z)
        dlt_ds_z = self.dlog_ds_z(s, z)
        return dvh_dx * dx_ds + 8.0 * self.kappa * self.c_cw * z**2 * dlt_ds_z

    def valley_potential_and_metric(self, s, ds=1e-4):
        """
        Returns (V_hat, dV/ds, d2V/ds2, z_v, K_eff) along the exact numerically
        minimized valley, using the envelope theorem for dV/ds and central
        finite difference of dV/ds for d2V/ds2.
        """
        z0, v0 = self.minimize_valley_z(s)
        dv = self.valley_dV_ds_exact(s, z0)
        zp, _ = self.minimize_valley_z(s + ds)
        zm, _ = self.minimize_valley_z(s - ds)
        dvp = self.valley_dV_ds_exact(s + ds, zp)
        dvm = self.valley_dV_ds_exact(s - ds, zm)
        d2v = (dvp - dvm) / (2.0 * ds)
        dz = (zp - zm) / (2.0 * ds)
        dphi_om_ds = (math.sqrt(z0) * INV_SQRT_6 + dz / (2.0 * math.sqrt(max(z0, 1e-30))))
        k_eff = 1.0 + (dphi_om_ds**2) / self.xi
        return v0, dv, d2v, z0, k_eff

    def slow_roll_observables(self, N_star=55.0):
        """
        Exact 1-field effective slow-roll along the numerically minimized curved valley.
        Returns dict with s_end, s_star, n_s, r, alpha_s, eps, eta, alpha_cmb, xi_cmb, z_star.
        """
        def eps_of_s_fast(s):
            z0, v0 = self.minimize_valley_z(s)
            if v0 <= 0.0:
                return 10.0
            dv = self.valley_dV_ds_exact(s, z0)
            return 0.5 * (dv / v0)**2

        # Find end of inflation (epsilon = 1)
        s_grid = np.linspace(0.4, 2.0, 18)
        eps_vals = [eps_of_s_fast(s) for s in s_grid]
        s_end = None
        for i in range(len(s_grid) - 1):
            if eps_vals[i] >= 1.0 and eps_vals[i + 1] < 1.0:
                s_end = brentq(lambda s: eps_of_s_fast(s) - 1.0, s_grid[i], s_grid[i + 1], xtol=1e-5)
                break
        if s_end is None:
            return {'valid': False, 'reason': 'No inflation end found'}

        # Integrate dN/ds = v / dv from s_end upward to find s_star where N = N_star
        def dN_ds(s, N):
            z0, v0 = self.minimize_valley_z(s)
            dv = self.valley_dV_ds_exact(s, z0)
            if dv <= 1e-18 or v0 <= 0.0:
                return 0.0
            return v0 / dv

        def reach_N(s, N):
            return N[0] - N_star
        reach_N.terminal = True
        reach_N.direction = 1

        sol = solve_ivp(
            dN_ds, [s_end, 10.0], [0.0],
            method='RK45', rtol=1e-6, atol=1e-8, max_step=0.2,
            events=reach_N
        )
        if len(sol.t_events[0]) == 0:
            return {'valid': False, 'reason': 'Did not reach N_star (hilltop or flat)'}

        s_star = float(sol.t_events[0][0])
        v, dv, d2v, z_star, k_star = self.valley_potential_and_metric(s_star, ds=1e-3)

        eps = 0.5 * (dv / v)**2 / k_star
        eta = (d2v / k_star) / v

        ds_k = 2e-3
        def eps_eta_at(s):
            vs, dvs, d2vs, _, ks = self.valley_potential_and_metric(s, ds=1e-3)
            return 0.5 * (dvs / vs)**2 / ks, (d2vs / ks) / vs

        ep, etp = eps_eta_at(s_star + ds_k)
        em, etm = eps_eta_at(s_star - ds_k)
        dns_ds = (2.0 * (etp - etm) - 6.0 * (ep - em)) / (2.0 * ds_k)
        alpha_s = -(dv / (v * k_star)) * dns_ds

        n_s = 1.0 - 6.0 * eps + 2.0 * eta
        r = 16.0 * eps

        # CMB normalization: A_s = V_hat / (192*pi^2 * alpha * eps)
        alpha_cmb = v / (192.0 * math.pi**2 * A_S_OBS * eps)
        xi_cmb = math.sqrt(alpha_cmb / self.kappa)

        return {
            'valid': True,
            's_end': s_end,
            's_star': s_star,
            'n_s': n_s,
            'r': r,
            'alpha_s': alpha_s,
            'eps': eps,
            'eta': eta,
            'z_star': z_star,
            'k_star': k_star,
            'V_hat_star': v,
            'alpha_cmb': alpha_cmb,
            'xi_cmb': xi_cmb,
            'in_1sigma': (NS_1SIGMA_LOW <= n_s <= NS_1SIGMA_HIGH),
            'in_2sigma': (NS_2SIGMA_LOW <= n_s <= NS_2SIGMA_HIGH),
        }

    def full_2field_kg_check(self, s_star, N_back=1.0, N_fwd=60.0):
        """
        Full 2-field covariant Klein-Gordon integration in (s, phi) with metric:
          G_{ss} = 1, G_{phi,phi} = exp(-sqrt(2/3)*s)
          Gamma^s_{phi,phi} = (1/sqrt(6))*exp(-sqrt(2/3)*s)
          Gamma^phi_{s,phi} = -1/sqrt(6)
        Uses physical alpha_cmb, xi_cmb from slow-roll.
        Time variable: number of e-folds N.
        """
        sr = self.slow_roll_observables(N_star=55.0)
        if not sr['valid']:
            return {'valid': False}
        xi_phys = sr['xi_cmb']
        alpha_phys = sr['alpha_cmb']
        s0 = sr['s_star'] + 0.05  # start slightly before s_star so trajectory settles
        z0, _ = self.minimize_valley_z(s0)
        om0 = math.exp(s0 * INV_SQRT_6)
        phi0 = om0 * math.sqrt(z0 / xi_phys)

        # Helper: physical V_E and exact partial derivatives in (s, phi)
        def v_and_grads(s, phi):
            om2 = math.exp(SQRT_2_3 * s)
            x = 1.0 / om2
            z = xi_phys * phi**2 * x
            lt = self.log_term(s, z)
            dlt_ds = self.dlog_ds_z(s, z) + self.dlog_dz_s(s, z) * (-SQRT_2_3 * z)
            dlt_dphi = self.dlog_dz_s(s, z) * (2.0 * xi_phys * phi * x)

            # V_hat = 2*kappa*lam_phi*z^2 + (1 - x - z)^2 + 8*kappa*c_cw*z^2 * lt
            v_hat = 2.0 * self.kappa * self.lam_phi * z**2 + (1.0 - x - z)**2 + 8.0 * self.kappa * self.c_cw * z**2 * lt
            dvh_dz = 4.0 * self.kappa * self.lam_phi * z - 2.0 * (1.0 - x - z) + 16.0 * self.kappa * self.c_cw * z * lt
            dvh_dx = -2.0 * (1.0 - x - z)

            dz_ds = -SQRT_2_3 * z
            dx_ds = -SQRT_2_3 * x
            dz_dphi = 2.0 * xi_phys * phi * x

            dv_ds = dvh_dz * dz_ds + dvh_dx * dx_ds + 8.0 * self.kappa * self.c_cw * z**2 * dlt_ds
            dv_dphi = dvh_dz * dz_dphi + 8.0 * self.kappa * self.c_cw * z**2 * dlt_dphi
            return v_hat, dv_ds, dv_dphi

        # Initial slow-roll velocities in e-fold time (ds/dN = -V_s/V, dphi/dN = -G^{phiphi} V_phi/V)
        v0, dvs0, dvp0 = v_and_grads(s0, phi0)
        om2_0 = math.exp(SQRT_2_3 * s0)
        ps0 = -dvs0 / v0
        pp0 = -om2_0 * dvp0 / v0

        def rhs(N, y):
            s, phi, ps, pp = y
            om2 = math.exp(SQRT_2_3 * s)
            v, dv_ds, dv_dphi = v_and_grads(s, phi)
            # Kinetic term: K = 0.5*(ps^2 + pp^2 / om2)
            eps_H = 0.5 * (ps**2 + pp**2 / om2)
            # H^2 = V / (3 - eps_H) -> V / H^2 = 3 - eps_H
            v_over_h2 = max(3.0 - eps_H, 1e-6)
            dps = -(3.0 - eps_H) * (ps + dv_ds / v) - INV_SQRT_6 * (pp**2 / om2)
            dpp = -(3.0 - eps_H) * (pp + om2 * dv_dphi / v) + 2.0 * INV_SQRT_6 * ps * pp
            return [ps, pp, dps, dpp]

        def end_event(N, y):
            s, phi, ps, pp = y
            om2 = math.exp(SQRT_2_3 * s)
            eps_H = 0.5 * (ps**2 + pp**2 / om2)
            return eps_H - 1.0
        end_event.terminal = True
        end_event.direction = 1

        sol = solve_ivp(
            rhs, [0.0, 80.0], [s0, phi0, ps0, pp0],
            method='RK45', rtol=1e-9, atol=1e-11, max_step=0.1,
            events=end_event
        )
        if len(sol.t_events[0]) == 0:
            return {'valid': False, 'reason': 'KG did not reach eps_H=1'}

        N_end = float(sol.t_events[0][0])
        N_star_kg = N_end - 55.0
        if N_star_kg < 0:
            return {'valid': False, 'reason': 'N_end < 55'}

        # Dense evaluation around N_star_kg for eps_H, eta_H = d ln eps_H / dN, n_s = 1 - 2*eps_H - eta_H
        def eps_H_at(N_val):
            # Re-integrate quickly or interpolate using dense_output
            pass

        sol_d = solve_ivp(
            rhs, [0.0, N_end], [s0, phi0, ps0, pp0],
            method='RK45', rtol=1e-10, atol=1e-12, max_step=0.05, dense_output=True
        )
        dN = 1e-3
        def eps_h_val(nv):
            s, phi, ps, pp = sol_d.sol(nv)
            om2 = math.exp(SQRT_2_3 * s)
            return 0.5 * (ps**2 + pp**2 / om2)

        eh = eps_h_val(N_star_kg)
        eh_p = eps_h_val(N_star_kg + dN)
        eh_m = eps_h_val(N_star_kg - dN)
        eh_p2 = eps_h_val(N_star_kg + 2.0 * dN)
        eh_m2 = eps_h_val(N_star_kg - 2.0 * dN)
        deh_dN = (-eh_p2 + 8.0 * eh_p - 8.0 * eh_m + eh_m2) / (12.0 * dN)
        eta_H = deh_dN / eh  # Hubble flow eta_H = eps_2
        n_s_kg = 1.0 - 2.0 * eh - eta_H
        r_kg = 16.0 * eh

        # Running alpha_s = dn_s / dN
        def eta_h_at(nv):
            e0 = eps_h_val(nv)
            ep = eps_h_val(nv + dN)
            em = eps_h_val(nv - dN)
            return ((ep - em) / (2.0 * dN)) / e0

        alpha_s_kg = -2.0 * deh_dN - (eta_h_at(N_star_kg + dN) - eta_h_at(N_star_kg - dN)) / (2.0 * dN)
        s_kg_star, phi_kg_star, ps_s, pp_s = sol_d.sol(N_star_kg)
        return {
            'valid': True,
            'N_end': N_end,
            's_star_kg': float(s_kg_star),
            'n_s_kg': float(n_s_kg),
            'r_kg': float(r_kg),
            'alpha_s_kg': float(alpha_s_kg),
            'eps_H': float(eh),
            'eps_2': float(eta_H),
            'delta_ns_kg_minus_sr': float(n_s_kg - sr['n_s']),
        }


def run_audit():
    results = {
        'metadata': {
            'track': 'Wave 35 Track A8',
            'title': 'Renormalization-Scale Prescription Independence Audit (S_W35)',
            'date': '2026-12-22',
            'benchmarks': {
                'A_s': A_S_OBS,
                'P_ACT_LB_ns_center': NS_CENTER,
                'P_ACT_LB_ns_1sigma': [NS_1SIGMA_LOW, NS_1SIGMA_HIGH],
                'P_ACT_LB_ns_2sigma': [NS_2SIGMA_LOW, NS_2SIGMA_HIGH],
                'BK18_r_95': R_UPPER_95,
            }
        },
        'prescription_scan': [],
        'p_max_thresholds': [],
        'literal_prompt_check': [],
        'threshold_jump_test': [],
        'kg_crosschecks': [],
    }

    # Baseline singlet quartic scan to identify realistic S_W35 regime where Prescription I hits P-ACT-LB 1-sigma
    # For lam_Hphi in [0.30, 0.40], c_cw = lam_Hphi^2/(16*pi^2) in [5.7e-4, 1.01e-3].
    # Effective beta = 4*c_cw / (lam_phi*(1 + 2*kappa*lam_phi)).
    # For beta ~ 0.02, we need lam_phi ~ 0.01 - 0.15 depending on kappa and lam_Hphi.
    lam_Hphi_list = [0.30, 0.35, 0.40]
    kappa_list = [1.0, 2.0, 3.0, 5.0]
    p_list = [0.0, 0.25, 0.50, 0.75, 1.0]
    lam_phi_fid = 0.05  # fiducial singlet quartic (tests moderate loop/tree ratio)

    print("=== 1. STANDARD BS PRESCRIPTION I (p=0) vs II (p=1) SCAN (N*=55, lam_phi=0.05) ===")
    print(f"{'lam_Hphi':>8} {'a/xi^2':>6} {'p':>5} | {'n_s':>8} {'r':>9} {'alpha_s':>10} {'s*':>6} {'alpha_CMB':>10} {'1sig':>5}")
    print("-" * 82)
    for lh in lam_Hphi_list:
        for kap in kappa_list:
            for p in p_list:
                m = SW35Model(lh, kap, lam_phi=lam_phi_fid, p=p, mode='standard_bs', c0=0.0)
                sr = m.slow_roll_observables(N_star=55.0)
                if sr['valid']:
                    row = {
                        'mode': 'standard_bs',
                        'lam_Hphi': lh,
                        'alpha_over_xi2': kap,
                        'lam_phi': lam_phi_fid,
                        'p': p,
                        'N_star': 55.0,
                        **{k: (round(v, 8) if isinstance(v, float) else v) for k, v in sr.items()}
                    }
                    results['prescription_scan'].append(row)
                    print(f"{lh:8.2f} {kap:6.1f} {p:5.2f} | {sr['n_s']:8.5f} {sr['r']:9.6f} {sr['alpha_s']:10.6f} {sr['s_star']:6.3f} {sr['alpha_cmb']:10.3e} {str(sr['in_1sigma']):>5}")

    # Also test N*=60 and stronger loop regime (lam_phi = 0.02, where Prescription I lands right in P-ACT-LB 1-sigma!)
    lam_phi_strong = 0.02
    print("\n=== 2. STRONG 1-LOOP / P-ACT-LB HIT REGIME (N*=55, lam_phi=0.02) ===")
    print(f"{'lam_Hphi':>8} {'a/xi^2':>6} {'p':>5} | {'n_s':>8} {'r':>9} {'alpha_s':>10} {'s*':>6} {'alpha_CMB':>10} {'1sig':>5}")
    print("-" * 82)
    for lh in lam_Hphi_list:
        for kap in kappa_list:
            for p in p_list:
                m = SW35Model(lh, kap, lam_phi=lam_phi_strong, p=p, mode='standard_bs', c0=0.0)
                sr = m.slow_roll_observables(N_star=55.0)
                if sr['valid']:
                    row = {
                        'mode': 'standard_bs',
                        'lam_Hphi': lh,
                        'alpha_over_xi2': kap,
                        'lam_phi': lam_phi_strong,
                        'p': p,
                        'N_star': 55.0,
                        **{k: (round(v, 8) if isinstance(v, float) else v) for k, v in sr.items()}
                    }
                    results['prescription_scan'].append(row)
                    print(f"{lh:8.2f} {kap:6.1f} {p:5.2f} | {sr['n_s']:8.5f} {sr['r']:9.6f} {sr['alpha_s']:10.6f} {sr['s_star']:6.3f} {sr['alpha_cmb']:10.3e} {str(sr['in_1sigma']):>5}")

    # Exact p_max root-finding where n_s crosses P-ACT-LB 1-sigma lower bound (0.9709)
    print("\n=== 3. EXACT THRESHOLD p_max WHERE n_s EXITS P-ACT-LB 1-SIGMA (0.9709) ===")
    print(f"{'lam_phi':>7} {'lam_Hphi':>8} {'a/xi^2':>6} {'N*':>4} | {'n_s(p=0)':>8} {'n_s(p=1)':>8} {'p_max_1sig':>10} {'p_max_2sig':>10}")
    print("-" * 78)
    for lp in [0.02, 0.05]:
        for lh in lam_Hphi_list:
            for kap in kappa_list:
                for N_st in [55.0, 60.0]:
                    sr0 = SW35Model(lh, kap, lp, p=0.0, mode='standard_bs').slow_roll_observables(N_st)
                    sr1 = SW35Model(lh, kap, lp, p=1.0, mode='standard_bs').slow_roll_observables(N_st)
                    if not (sr0['valid'] and sr1['valid']):
                        continue
                    def f_ns(pv, target):
                        return SW35Model(lh, kap, lp, p=pv, mode='standard_bs').slow_roll_observables(N_st)['n_s'] - target

                    p_max_1 = None
                    if sr0['n_s'] >= NS_1SIGMA_LOW and sr1['n_s'] < NS_1SIGMA_LOW:
                        p_max_1 = brentq(lambda pv: f_ns(pv, NS_1SIGMA_LOW), 0.0, 1.0, xtol=1e-4)
                    elif sr1['n_s'] >= NS_1SIGMA_LOW:
                        p_max_1 = 1.0
                    else:
                        p_max_1 = 0.0  # never reaches 1-sigma even at p=0

                    p_max_2 = None
                    if sr0['n_s'] >= NS_2SIGMA_LOW and sr1['n_s'] < NS_2SIGMA_LOW:
                        p_max_2 = brentq(lambda pv: f_ns(pv, NS_2SIGMA_LOW), 0.0, 1.0, xtol=1e-4)
                    elif sr1['n_s'] >= NS_2SIGMA_LOW:
                        p_max_2 = 1.0
                    else:
                        p_max_2 = 0.0

                    rec = {
                        'lam_phi': lp, 'lam_Hphi': lh, 'alpha_over_xi2': kap, 'N_star': N_st,
                        'ns_p0': round(sr0['n_s'], 6), 'ns_p1': round(sr1['n_s'], 6),
                        'r_p0': round(sr0['r'], 6), 'r_p1': round(sr1['r'], 6),
                        'p_max_1sigma': round(p_max_1, 4),
                        'p_max_2sigma': round(p_max_2, 4),
                    }
                    results['p_max_thresholds'].append(rec)
                    if N_st == 55.0:
                        print(f"{lp:7.2f} {lh:8.2f} {kap:6.1f} {N_st:4.0f} | {sr0['n_s']:8.5f} {sr1['n_s']:8.5f} {p_max_1:10.4f} {p_max_2:10.4f}")

    # 4. Literal prompt formula cross-check: mu = y * phi / Omega^p
    print("\n=== 4. LITERAL PROMPT FORMULA CROSS-CHECK: mu = y*phi/Omega^p (N*=55, lam_phi=0.05) ===")
    print(f"{'lam_Hphi':>8} {'a/xi^2':>6} {'p':>5} | {'n_s':>8} {'r':>9} {'alpha_s':>10} {'delta_ns_vs_p1':>14}")
    print("-" * 74)
    for lh in [0.30, 0.35, 0.40]:
        for kap in [1.0, 5.0]:
            sr_p1 = SW35Model(lh, kap, 0.05, p=1.0, mode='literal_prompt').slow_roll_observables(55.0)
            for p in p_list:
                sr = SW35Model(lh, kap, 0.05, p=p, mode='literal_prompt').slow_roll_observables(55.0)
                if sr['valid']:
                    dns = sr['n_s'] - sr_p1['n_s']
                    results['literal_prompt_check'].append({
                        'lam_Hphi': lh, 'alpha_over_xi2': kap, 'lam_phi': 0.05, 'p': p,
                        'n_s': round(sr['n_s'], 6), 'r': round(sr['r'], 6),
                        'alpha_s': round(sr['alpha_s'], 6), 'delta_ns_vs_p1': round(dns, 6)
                    })
                    print(f"{lh:8.2f} {kap:6.1f} {p:5.2f} | {sr['n_s']:8.5f} {sr['r']:9.6f} {sr['alpha_s']:10.6f} {dns:+14.6f}")

    # 5. Finite threshold jump delta_lam_phi at the unitarity/scalaron scale M_s under Prescription II (p=1)
    print("\n=== 5. THRESHOLD JUMP TEST delta_lam_phi UNDER PRESCRIPTION II (p=1, lam_Hphi=0.35, a/xi^2=2, N*=55) ===")
    print(f"{'lam_phi0':>8} {'d_lam_phi':>10} | {'n_s':>8} {'r':>9} {'alpha_s':>10} {'alpha_CMB':>10}")
    print("-" * 68)
    for dlam in [0.0, 0.01, 0.05, 0.1, 0.5, -0.01, -0.015]:
        m = SW35Model(0.35, 2.0, lam_phi=0.02, p=1.0, mode='standard_bs', delta_lam_phi=dlam)
        sr = m.slow_roll_observables(55.0)
        if sr['valid']:
            results['threshold_jump_test'].append({
                'lam_phi0': 0.02, 'delta_lam_phi': dlam,
                'n_s': round(sr['n_s'], 6), 'r': round(sr['r'], 6),
                'alpha_s': round(sr['alpha_s'], 6), 'alpha_cmb': sr['alpha_cmb']
            })
            print(f"{0.02:8.3f} {dlam:+10.3f} | {sr['n_s']:8.5f} {sr['r']:9.6f} {sr['alpha_s']:10.6f} {sr['alpha_cmb']:10.3e}")

    # 6. Full 2-field covariant Klein-Gordon verification on benchmark points
    print("\n=== 6. FULL 2-FIELD COVARIANT KLEIN-GORDON CROSS-CHECK (lam_phi=0.02, lam_Hphi=0.35, a/xi^2=2) ===")
    print(f"{'p':>5} | {'n_s(SR)':>8} {'n_s(KG)':>8} {'diff':>9} | {'r(SR)':>8} {'r(KG)':>8} {'alpha_s(KG)':>11}")
    print("-" * 72)
    for p in p_list:
        m = SW35Model(0.35, 2.0, lam_phi=0.02, p=p, mode='standard_bs')
        sr = m.slow_roll_observables(55.0)
        kg = m.full_2field_kg_check(sr['s_star'])
        if sr['valid'] and kg['valid']:
            results['kg_crosschecks'].append({
                'p': p, 'lam_phi': 0.02, 'lam_Hphi': 0.35, 'alpha_over_xi2': 2.0,
                'n_s_sr': round(sr['n_s'], 6), 'n_s_kg': round(kg['n_s_kg'], 6),
                'delta_ns_kg_sr': round(kg['delta_ns_kg_minus_sr'], 6),
                'r_sr': round(sr['r'], 6), 'r_kg': round(kg['r_kg'], 6),
                'alpha_s_kg': round(kg['alpha_s_kg'], 6),
                's_star_kg': round(kg['s_star_kg'], 4),
            })
            print(f"{p:5.2f} | {sr['n_s']:8.5f} {kg['n_s_kg']:8.5f} {kg['delta_ns_kg_minus_sr']:+9.6f} | {sr['r']:8.5f} {kg['r_kg']:8.5f} {kg['alpha_s_kg']:11.6f}")

    # Save JSON and CSV outputs
    out_dir = '/working_dir/c_32061158181c3e71'
    with open(f'{out_dir}/w35_a8_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    if results['prescription_scan']:
        keys = list(results['prescription_scan'][0].keys())
        with open(f'{out_dir}/w35_a8_prescription_scan.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(results['prescription_scan'])

    if results['p_max_thresholds']:
        keys = list(results['p_max_thresholds'][0].keys())
        with open(f'{out_dir}/w35_a8_p_max.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(results['p_max_thresholds'])

    print(f"\nSaved all outputs to {out_dir}/")


if __name__ == '__main__':
    run_audit()
