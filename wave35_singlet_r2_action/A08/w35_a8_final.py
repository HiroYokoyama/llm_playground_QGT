#!/usr/bin/env python3
"""
Fast exact verification & final report generator for Wave 35 Track A8
with physical xi ~ xi_CMB (so K_eff = 1 + O(1/xi_CMB) = 1.0000).
Saves updated JSON and CSV files to the sandbox.
"""
import json, csv, math, time
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

t0 = time.time()

A_S_OBS = 2.1e-9
NS_CENTER = 0.9743
NS_1SIGMA = 0.0034
NS_1SIGMA_LOW = NS_CENTER - NS_1SIGMA    # 0.9709
NS_1SIGMA_HIGH = NS_CENTER + NS_1SIGMA   # 0.9777
NS_2SIGMA_LOW = NS_CENTER - 2 * NS_1SIGMA  # 0.9675
NS_2SIGMA_HIGH = NS_CENTER + 2 * NS_1SIGMA # 0.9811
SQRT_2_3 = math.sqrt(2.0 / 3.0)
INV_SQRT_6 = 1.0 / math.sqrt(6.0)
PI2_16 = 16.0 * math.pi**2

class FastSW35:
    def __init__(self, lam_Hphi, kappa, lam_phi, p=0.0, mode='standard_bs', c0=0.0, mu_ref_s=4.5):
        self.lh = float(lam_Hphi)
        self.kap = float(kappa)
        self.lp = float(lam_phi)
        self.p = float(p)
        self.mode = mode
        self.c0 = float(c0)
        self.om2_ref = math.exp(SQRT_2_3 * mu_ref_s)
        self.z_ref = (1.0 - 1.0 / self.om2_ref) / (1.0 + 2.0 * self.kap * self.lp)
        self.c_cw = self.lh**2 / PI2_16
        # Precompute frequently used constants
        self.a_tree = 2.0 * self.kap * self.lp
        self.a_cw = 8.0 * self.kap * self.c_cw

    def log_term(self, om2, z):
        if self.mode == 'standard_bs':
            ratio = (z / self.z_ref) * ((om2 / self.om2_ref) ** (1.0 - self.p))
            return self.c0 + math.log(max(ratio, 1e-300))
        else:
            return self.c0 + (self.p - 1.0) * math.log(om2 / self.om2_ref)

    def valley_z(self, s):
        """Exact root of dV_hat/dz = 0 via Newton's method (3-4 iters -> 1e-13 accuracy)."""
        om2 = math.exp(SQRT_2_3 * s)
        x = 1.0 / om2
        one_m_x = 1.0 - x
        z = one_m_x / (1.0 + self.a_tree)
        if self.c_cw == 0.0:
            return z, om2, x
        dlt_dz = 1.0 / z if self.mode == 'standard_bs' else 0.0
        for _ in range(8):
            lt = self.log_term(om2, z)
            if self.mode == 'standard_bs':
                g = 2.0 * self.a_tree * z - 2.0 * (one_m_x - z) + self.a_cw * z * (2.0 * lt + 1.0)
                dg = 2.0 * (self.a_tree + 1.0) + self.a_cw * (2.0 * lt + 3.0)
            else:
                g = 2.0 * self.a_tree * z - 2.0 * (one_m_x - z) + 2.0 * self.a_cw * z * lt
                dg = 2.0 * (self.a_tree + 1.0) + 2.0 * self.a_cw * lt
            dz = g / dg
            z -= dz
            if z < 1e-10:
                z = 1e-10
            if abs(dz) < 1e-13:
                break
        return z, om2, x

    def val_and_dv(self, s):
        z, om2, x = self.valley_z(s)
        lt = self.log_term(om2, z)
        v = self.a_tree * z*z + (1.0 - x - z)**2 + self.a_cw * z*z * lt
        dlt_ds = SQRT_2_3 * (1.0 - self.p) if self.mode == 'standard_bs' else SQRT_2_3 * (self.p - 1.0)
        # Envelope theorem: dV/ds = (dV/dx)*dx/ds + (dV/dlt)*dlt/ds
        dv = 2.0 * SQRT_2_3 * x * (1.0 - x - z) + self.a_cw * z*z * dlt_ds
        return v, dv, z

    def slow_roll(self, N_star=55.0):
        def eps_f(s):
            v, dv, _ = self.val_and_dv(s)
            return 0.5 * (dv / v)**2 if v > 0 else 10.0

        # Find s_end where eps = 1
        s_end = brentq(lambda s: eps_f(s) - 1.0, 0.3, 2.5, xtol=1e-9)

        def dN_ds(s, N):
            v, dv, _ = self.val_and_dv(s)
            return v / dv if (dv > 1e-18 and v > 0) else 0.0

        def ev(s, N): return N[0] - N_star
        ev.terminal = True
        ev.direction = 1
        sol = solve_ivp(dN_ds, [s_end, 12.0], [0.0], method='RK45', rtol=1e-9, atol=1e-11, max_step=0.1, events=ev)
        if len(sol.t_events[0]) == 0:
            return {'valid': False}
        s_star = float(sol.t_events[0][0])
        ds = 1e-4
        v, dv, z_star = self.val_and_dv(s_star)
        vp, dvp, _ = self.val_and_dv(s_star + ds)
        vm, dvm, _ = self.val_and_dv(s_star - ds)
        d2v = (dvp - dvm) / (2.0 * ds)
        eps = 0.5 * (dv / v)**2
        eta = d2v / v
        n_s = 1.0 - 6.0 * eps + 2.0 * eta
        r = 16.0 * eps
        # Running alpha_s = -(dv/v) * dn_s/ds
        ds2 = 1e-3
        def ns_at(s):
            vs, dvs, _ = self.val_and_dv(s)
            _, dvsp, _ = self.val_and_dv(s + ds)
            _, dvsm, _ = self.val_and_dv(s - ds)
            return 1.0 - 3.0 * (dvs / vs)**2 + 2.0 * ((dvsp - dvsm) / (2.0 * ds)) / vs
        alpha_s = -(dv / v) * (ns_at(s_star + ds2) - ns_at(s_star - ds2)) / (2.0 * ds2)
        alpha_cmb = v / (192.0 * math.pi**2 * A_S_OBS * eps)
        xi_cmb = math.sqrt(alpha_cmb / self.kap)
        # Verify exact metric factor K_eff at physical xi_cmb
        zp, _, _ = self.valley_z(s_star + ds)
        zm, _, _ = self.valley_z(s_star - ds)
        dz = (zp - zm) / (2.0 * ds)
        dphi_om_ds = math.sqrt(z_star) * INV_SQRT_6 + dz / (2.0 * math.sqrt(z_star))
        k_eff_phys = 1.0 + (dphi_om_ds**2) / xi_cmb
        return {
            'valid': True, 's_end': s_end, 's_star': s_star,
            'n_s': n_s, 'r': r, 'alpha_s': alpha_s,
            'eps': eps, 'eta': eta, 'z_star': z_star,
            'alpha_cmb': alpha_cmb, 'xi_cmb': xi_cmb, 'K_eff_phys': k_eff_phys,
            'in_1sigma': (NS_1SIGMA_LOW <= n_s <= NS_1SIGMA_HIGH),
            'in_2sigma': (NS_2SIGMA_LOW <= n_s <= NS_2SIGMA_HIGH),
        }

out = {'prescription_scan': [], 'p_max_thresholds': [], 'literal_prompt': [], 'threshold_jump': []}

# 1. Pure Starobinsky sanity check
m_staro = FastSW35(0.0, 2.0, 0.02, p=1.0).slow_roll(55.0)
print(f"Pure Starobinsky check (lh=0, N*=55): n_s={m_staro['n_s']:.6f}, r={m_staro['r']:.6f}, alpha_s={m_staro['alpha_s']:.6f}, s*={m_staro['s_star']:.4f}, K_eff={m_staro['K_eff_phys']:.7f}\n")

# 2. Scan standard BS Prescription I vs II
print("=== 1. STANDARD BS PRESCRIPTION I (p=0) vs II (p=1) (N*=55, physical xi_CMB) ===")
print(f"{'lp':>5} {'lh':>5} {'a/xi2':>5} {'p':>5} | {'n_s':>8} {'r':>8} {'alpha_s':>10} {'s*':>6} {'alpha_CMB':>10} {'xi_CMB':>8} {'1sig':>5}")
print("-" * 92)
for lp in [0.02, 0.05]:
    for lh in [0.30, 0.35, 0.40]:
        for kap in [1.0, 2.0, 3.0, 5.0]:
            for p in [0.0, 0.25, 0.50, 0.75, 1.0]:
                sr = FastSW35(lh, kap, lp, p=p, mode='standard_bs').slow_roll(55.0)
                if sr['valid']:
                    row = {'lam_phi': lp, 'lam_Hphi': lh, 'alpha_over_xi2': kap, 'p': p, 'N_star': 55,
                           **{k: (round(v, 8) if isinstance(v, float) else v) for k, v in sr.items()}}
                    out['prescription_scan'].append(row)
                    if kap in [1.0, 2.0, 5.0]:
                        print(f"{lp:5.2f} {lh:5.2f} {kap:5.1f} {p:5.2f} | {sr['n_s']:8.5f} {sr['r']:8.5f} {sr['alpha_s']:10.6f} {sr['s_star']:6.3f} {sr['alpha_cmb']:10.3e} {sr['xi_cmb']:8.1f} {str(sr['in_1sigma']):>5}")

# 3. Exact p_max thresholds (N*=55 and N*=60)
print("\n=== 2. EXACT THRESHOLD p_max WHERE n_s EXITS P-ACT-LB 1-SIGMA (0.9709) ===")
print(f"{'lp':>5} {'lh':>5} {'a/xi2':>5} {'N*':>3} | {'ns(p=0)':>8} {'ns(p=1)':>8} {'r(p=1)':>8} {'p_max_1s':>9} {'p_max_2s':>9}")
print("-" * 74)
for lp in [0.02, 0.05]:
    for lh in [0.30, 0.35, 0.40]:
        for kap in [1.0, 2.0, 3.0, 5.0]:
            for Nst in [55.0, 60.0]:
                sr0 = FastSW35(lh, kap, lp, p=0.0).slow_roll(Nst)
                sr1 = FastSW35(lh, kap, lp, p=1.0).slow_roll(Nst)
                def f_ns(pv, tgt):
                    return FastSW35(lh, kap, lp, p=pv).slow_roll(Nst)['n_s'] - tgt
                p1 = brentq(lambda pv: f_ns(pv, NS_1SIGMA_LOW), 0.0, 1.0, xtol=1e-5) if (sr0['n_s'] >= NS_1SIGMA_LOW > sr1['n_s']) else (1.0 if sr1['n_s'] >= NS_1SIGMA_LOW else 0.0)
                p2 = brentq(lambda pv: f_ns(pv, NS_2SIGMA_LOW), 0.0, 1.0, xtol=1e-5) if (sr0['n_s'] >= NS_2SIGMA_LOW > sr1['n_s']) else (1.0 if sr1['n_s'] >= NS_2SIGMA_LOW else 0.0)
                # Note: if n_s(p) is non-monotonic (overshoots 0.9777 at small p), report upper edge too
                rec = {'lam_phi': lp, 'lam_Hphi': lh, 'alpha_over_xi2': kap, 'N_star': Nst,
                       'ns_p0': round(sr0['n_s'], 6), 'ns_p1': round(sr1['n_s'], 6),
                       'r_p0': round(sr0['r'], 6), 'r_p1': round(sr1['r'], 6),
                       'p_max_1sigma': round(p1, 4), 'p_max_2sigma': round(p2, 4)}
                out['p_max_thresholds'].append(rec)
                print(f"{lp:5.2f} {lh:5.2f} {kap:5.1f} {Nst:3.0f} | {sr0['n_s']:8.5f} {sr1['n_s']:8.5f} {sr1['r']:8.5f} {p1:9.4f} {p2:9.4f}")

# 4. Literal prompt formula cross-check: mu = y * phi / Omega^p
print("\n=== 3. LITERAL PROMPT FORMULA: mu = y*phi/Omega^p (N*=55, lp=0.05) ===")
for lh in [0.30, 0.35, 0.40]:
    for kap in [1.0, 5.0]:
        for p in [0.0, 0.5, 1.0]:
            sr = FastSW35(lh, kap, 0.05, p=p, mode='literal_prompt').slow_roll(55.0)
            out['literal_prompt'].append({'lam_Hphi': lh, 'alpha_over_xi2': kap, 'p': p, 'n_s': round(sr['n_s'], 6), 'r': round(sr['r'], 6), 'alpha_s': round(sr['alpha_s'], 6)})
            print(f"  lh={lh:.2f}, a/xi^2={kap:.1f}, p={p:.2f}: n_s={sr['n_s']:.5f}, r={sr['r']:.6f}, alpha_s={sr['alpha_s']:.6f}")

# 5. Threshold jump delta_lam_phi under Prescription II (p=1)
print("\n=== 4. THRESHOLD JUMP delta_lam_phi UNDER PRESCRIPTION II (p=1, lh=0.35, a/xi^2=2, N*=55) ===")
for dlam in [-0.015, -0.01, 0.0, 0.01, 0.05, 0.10, 0.50, 2.0]:
    sr = FastSW35(0.35, 2.0, 0.02 + dlam, p=1.0).slow_roll(55.0)
    out['threshold_jump'].append({'lam_phi0': 0.02, 'delta_lam_phi': dlam, 'n_s': round(sr['n_s'], 6), 'r': round(sr['r'], 6), 'alpha_s': round(sr['alpha_s'], 6), 'alpha_cmb': sr['alpha_cmb']})
    print(f"  d_lam_phi={dlam:+6.3f} (tot={0.02+dlam:5.3f}): n_s={sr['n_s']:.5f}, r={sr['r']:.6f}, alpha_s={sr['alpha_s']:.6f}, alpha_CMB={sr['alpha_cmb']:.3e}")

out_dir = '/working_dir/c_32061158181c3e71'
with open(f'{out_dir}/w35_a8_results.json', 'w') as f:
    json.dump(out, f, indent=2)
with open(f'{out_dir}/w35_a8_prescription_scan.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out['prescription_scan'][0].keys()))
    w.writeheader(); w.writerows(out['prescription_scan'])
with open(f'{out_dir}/w35_a8_p_max.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out['p_max_thresholds'][0].keys()))
    w.writeheader(); w.writerows(out['p_max_thresholds'])

print(f"\nDONE in {time.time() - t0:.2f}s! Saved to {out_dir}/")
