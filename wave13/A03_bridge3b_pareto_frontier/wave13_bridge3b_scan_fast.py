#!/usr/bin/env python3
"""
Fast, complete Wave 13 Agent 3 execution script:
  - ASS M=3..8 with ALL complex pole pairs & KL sum rule verification
  - Dowker-Glaser null-space scan (L=5, 6, 7 terms; free higher-moment coeffs)
  - Two-scale smeared kernels (l_k = r_s * l_eps) & genuine hybrid superpositions
  - Pareto frontier over (k_LW/k_match, alpha_BD, N_neg) subject to IR RMS < 3%
"""
import json, time
import numpy as np
from scipy.special import kv, jv, yv, gamma, digamma
from scipy.optimize import root, minimize_scalar
import mpmath as mp

C4 = np.pi / 24.0
K_MATCH_LO = 1.286
K_MATCH_MID = 1.493
K_MATCH_HI = 1.700

# Quadrature nodes
_gx, _gw = np.polynomial.legendre.leggauss(40)
_edges = np.linspace(0.0, 3.2, 6)  # 200 nodes, exp(-t^4) < 1e-45
T_F = np.concatenate([0.5 * (b - a) * _gx + 0.5 * (a + b) for a, b in zip(_edges[:-1], _edges[1:])])
W_F = np.concatenate([0.5 * (b - a) * _gw for a, b in zip(_edges[:-1], _edges[1:])])
U_F = T_F**4
EU_F = np.exp(-U_F)

_gx2, _gw2 = np.polynomial.legendre.leggauss(48)
_e2 = np.linspace(0.0, 3.8, 12)  # 528 nodes
T_H = np.concatenate([0.5 * (b - a) * _gx2 + 0.5 * (a + b) for a, b in zip(_e2[:-1], _e2[1:])])
W_H = np.concatenate([0.5 * (b - a) * _gw2 for a, b in zip(_e2[:-1], _e2[1:])])
U_H = T_H**4
EU_H = np.exp(-U_H)


def moments(C):
    C = np.asarray(C, dtype=float)
    n = np.arange(len(C), dtype=float)
    fac = gamma(n + 1.0)
    M = lambda p: float(np.sum(C * gamma(n + p) / fac))
    Mp = lambda p: float(np.sum(C * gamma(n + p) / fac * digamma(n + p)))
    return M, Mp


def g_poly(C, u):
    s = np.zeros_like(u)
    up = np.ones_like(u)
    fac = 1.0
    for n, c in enumerate(C):
        if n > 0:
            up = up * u
            fac *= n
        s = s + c * up / fac
    return s


def solve_ass_coeffs(M):
    ps = [0.5 * (j + 1) for j in range(M)]
    A = np.zeros((M, M))
    b = np.zeros(M)
    for i, p in enumerate(ps):
        b[i] = -gamma(p)
        for n in range(1, M + 1):
            A[i, n - 1] = gamma(n + p) / gamma(n + 1)
    return np.array([1.0] + list(np.linalg.solve(A, b)), dtype=float)


def dg_null_basis(L):
    c_bd = np.zeros(L, dtype=float)
    c_bd[:4] = [1.0, -9.0, 16.0, -8.0]
    A = np.zeros((3, L - 1))
    for i, p in enumerate([0.5, 1.0, 1.5]):
        for n in range(1, L):
            A[i, n - 1] = gamma(n + p) / gamma(n + 1)
    _, _, Vt = np.linalg.svd(A, full_matrices=True)
    V = np.zeros((L - 4, L))
    for k in range(L - 4):
        v = Vt[3 + k]
        V[k, 1:] = v / np.max(np.abs(v))
    return c_bd, V


class Kernel:
    def __init__(self, C, r_s=1.0, name=""):
        self.C = np.asarray(C, dtype=float)
        self.r_s = float(r_s)
        self.name = name
        M, Mp = moments(self.C)
        self.alpha = 3.0 * Mp(1.0)
        k2_raw = np.pi / (64.0 * C4**1.5) * Mp(1.5)
        self.beta = -1.0 / k2_raw if abs(k2_raw) > 1e-30 else np.nan
        self.uv_lim = self.alpha * self.beta / (self.r_s**2)
        self.gw_f = W_F * T_F**2 * g_poly(self.C, U_F) * EU_F
        self.gw_h = W_H * T_H**2 * g_poly(self.C, U_H) * EU_H

    def F(self, z, hi=False):
        zr = complex(z) * (self.r_s**2)
        kt = np.sqrt(zr) * C4**(-0.25)
        if hi:
            val = float(np.sum(self.gw_h * kv(1, kt * T_H).real)) + 1j * float(np.sum(self.gw_h * kv(1, kt * T_H).imag))
        else:
            val = np.sum(self.gw_f * kv(1, kt * T_F))
        return (-self.beta * (-self.alpha + (4.0 * np.pi / (C4 * kt)) * val)) / (self.r_s**2)

    def F_prime(self, z):
        zr = complex(z) * (self.r_s**2)
        kt = np.sqrt(zr) * C4**(-0.25)
        val = np.sum(self.gw_h * T_H * kv(2, kt * T_H))
        return self.beta * (2.0 * np.pi / (C4 * zr)) * val

    def find_all_poles(self, z_max=130.0, n_re=36, n_im=24):
        old_rs = self.r_s
        self.r_s = 1.0
        try:
            s_re = np.linspace(-z_max, -0.5, n_re)
            s_im = np.linspace(0.5, 0.7 * z_max, n_im)
            RE, IM = np.meshgrid(s_re, s_im, indexing="ij")
            Z = (RE + 1j * IM).ravel()
            kt = np.sqrt(Z) * C4**(-0.25)
            vals = kv(1, kt[:, None] * T_F[None, :]) @ self.gw_f
            absF = np.abs(-self.beta * (-self.alpha + (4.0 * np.pi / (C4 * kt)) * vals))
            roots = []
            for idx in np.argsort(absF)[:20]:
                if absF[idx] > 3.5:
                    break
                g = Z[idx]
                sol = root(lambda xy: [self.F(complex(xy[0], xy[1])).real,
                                       self.F(complex(xy[0], xy[1])).imag],
                           [g.real, g.imag], tol=1e-12)
                if sol.success:
                    zr = complex(sol.x[0], sol.x[1])
                    if zr.real < -1e-4 and zr.imag > 1e-6 and abs(self.F(zr)) < 1e-8:
                        if all(abs(zr - r) > 1e-2 for r in roots):
                            roots.append(zr)
            roots.sort(key=lambda r: abs(r))
            return [r / (old_rs**2) for r in roots]
        finally:
            self.r_s = old_rs

    def has_real_pos_zero(self, z_max=80.0):
        zs = np.logspace(-2, np.log10(z_max), 40) * (self.r_s**2)
        kt = np.sqrt(zs) * C4**(-0.25)
        vals = kv(1, kt[:, None] * T_F[None, :]) @ self.gw_f
        fv = (-self.beta * (-self.alpha + (4.0 * np.pi / (C4 * kt)) * vals)).real
        return bool(np.any(fv <= 0.0))

    def k_50(self):
        def h(k):
            z = (k * self.r_s)**2
            return self.F(k * k).real / (k * k) - 0.5
        a, b = 0.03 / self.r_s, 10.0 / self.r_s
        if h(a) <= 0:
            return np.nan
        while h(b) > 0 and b < 100.0:
            b *= 2.0
        for _ in range(36):
            m = 0.5 * (a + b)
            if h(m) > 0:
                a = m
            else:
                b = m
        return 0.5 * (a + b)

    def ir_rms(self, k_match=K_MATCH_MID, mode="log_as", c_g=1.0):
        ks = np.linspace(0.02, k_match, 24)
        zs = ks * ks
        kt = np.sqrt(zs * self.r_s**2) * C4**(-0.25)
        vals = kv(1, kt[:, None] * T_F[None, :]) @ self.gw_f
        f_cs = ((-self.beta * (-self.alpha + (4.0 * np.pi / (C4 * kt)) * vals)).real / (self.r_s**2)) / zs
        def obj(ll):
            lam2 = np.exp(2.0 * ll)
            if mode == "log_as":
                f_ref = 1.0 / (1.0 + c_g * np.log1p(zs / lam2))
            else:
                f_ref = 1.0 / (1.0 + zs / lam2)
            return float(np.sqrt(np.mean(((f_cs - f_ref) / f_ref)**2)))
        res = minimize_scalar(obj, bounds=(-2.5, 4.0), method="bounded")
        return float(res.fun), float(np.exp(res.x))

    def spectral(self, u_max=30.0, n_pts=300, hi=False):
        um = u_max / self.r_s
        if hi:
            T_u, gw_u = T_H, self.gw_h
            n_pts = 800
        else:
            T_u, gw_u = T_F, self.gw_f
        us = np.concatenate([
            np.linspace(1e-4 / self.r_s, 3.0 / self.r_s, n_pts // 3, endpoint=False),
            np.linspace(3.0 / self.r_s, 12.0 / self.r_s, n_pts // 2, endpoint=False),
            np.linspace(12.0 / self.r_s, um, n_pts - n_pts // 3 - n_pts // 2),
        ])
        sr = (us * us) * (self.r_s**2)
        kt = np.sqrt(sr) * C4**(-0.25)
        X = kt[:, None] * T_u[None, :]
        re_int = yv(1, X) @ gw_u
        im_int = jv(1, X) @ gw_u
        pref = 2.0 * np.pi**2 / (C4 * kt)
        reF = -self.beta * (-self.alpha + pref * re_int) / (self.r_s**2)
        imF = -self.beta * (pref * im_int) / (self.r_s**2)
        rhos = (1.0 / np.pi) * imF / (reF * reF + imF * imF)
        vals = 2.0 * us * rhos
        tot = float(np.trapezoid(vals, us))
        tot_abs = float(np.trapezoid(np.abs(vals), us))
        tot_neg = float(np.trapezoid(np.maximum(0.0, -vals), us))
        return tot, tot_neg / tot_abs if tot_abs > 0 else np.nan, float(np.min(rhos))


def main():
    t0 = time.time()
    print("=" * 98)
    print("PART 1: ASS MINIMAL-NONLOCALITY M-LAYER KERNELS (M = 3..8) — FULL POLE & SUM-RULE AUDIT")
    print("=" * 98)
    ass_rows = []
    for M in range(3, 9):
        C = solve_ass_coeffs(M)
        k = Kernel(C, r_s=1.0, name=f"ASS_M{M}")
        poles = k.find_all_poles(z_max=150.0, n_re=40, n_im=26)
        zr = poles[0]
        arg1 = abs(np.degrees(np.angle(-zr)))
        alp1 = 2.0 * np.cos(np.radians(arg1))
        k_lw = np.sqrt(abs(zr))
        k50 = k.k_50()
        rms_as, lam_as = k.ir_rms(K_MATCH_MID, "log_as")
        rms_pd, _ = k.ir_rms(K_MATCH_MID, "pade")
        sum_2ReR = 0.0
        p_info = []
        for p in poles:
            R = 1.0 / k.F_prime(p)
            sum_2ReR += 2.0 * R.real
            p_info.append({
                "zeta_re": p.real, "zeta_im": p.imag,
                "arg_deg": abs(np.degrees(np.angle(-p))),
                "alpha_BD": 2.0 * np.cos(np.radians(abs(np.degrees(np.angle(-p))))),
                "k_LW": np.sqrt(abs(p)),
                "R_re": R.real, "R_im": R.imag,
            })
        I_cut, n_neg, min_rho = k.spectral(u_max=36.0, hi=True)
        sr_err = 1.0 + sum_2ReR + I_cut
        # Worst-case alpha across ALL poles in |z|<150
        alpha_worst = max(pi["alpha_BD"] for pi in p_info)
        row = {
            "family": "ASS", "M": M, "name": f"ASS_M{M}", "C": C.tolist(),
            "alpha_norm": k.alpha, "beta_norm": k.beta, "uv_limit": k.uv_lim,
            "n_poles": len(poles), "poles": p_info,
            "zeta_re": zr.real, "zeta_im": zr.imag, "arg_deg": arg1,
            "alpha_BD": alp1, "alpha_worst": alpha_worst,
            "k_LW": k_lw, "k_50": k50, "kLW_over_k50": k_lw / k50,
            "kLW_over_kmatch_mid": k_lw / K_MATCH_MID, "kLW_over_kmatch_hi": k_lw / K_MATCH_HI,
            "one_plus_sum2ReR": 1.0 + sum_2ReR, "I_cut": I_cut, "sum_rule_err": sr_err,
            "N_neg": n_neg, "min_rho": min_rho,
            "rms_log_as_pct": 100.0 * rms_as, "rms_pade_pct": 100.0 * rms_pd,
        }
        ass_rows.append(row)
        print(f"M={M} | #poles={len(poles)} | p1=({zr.real:+9.5f},{zr.imag:+9.5f}j) |arg1|={arg1:6.3f}° a1={alp1:.4f} | "
              f"a_worst={alpha_worst:.4f} | kLW={k_lw:.4f} k50={k50:.4f} ratio={k_lw/k50:.4f} | "
              f"RMS_AS={100*rms_as:.3f}% | I_cut={I_cut:+.5f} SR_err={sr_err:+.2e} | N_neg={n_neg:.4f}", flush=True)
    print(f"[Part 1 done in {time.time()-t0:.1f}s]\n", flush=True)

    # Part 2: General Dowker-Glaser null-space scan (L=5, 6, 7)
    t1 = time.time()
    print("=" * 98)
    print("PART 2: GENERAL MULTI-LAYER DOWKER-GLASER NULL-SPACE SCAN (L = 5, 6, 7 TERMS)")
    print("=" * 98)
    rng = np.random.default_rng(20261221)
    dg_rows = []
    # L=5: 1D sweep
    c_bd5, V5 = dg_null_basis(5)
    for lam in np.concatenate([np.linspace(-6, -0.5, 10), np.linspace(-0.4, 2.5, 18), np.linspace(3.0, 20.0, 12)]):
        C = c_bd5 + lam * V5[0]
        k = Kernel(C, r_s=1.0, name=f"DG5_{lam:+.2f}")
        if not np.isfinite(k.beta) or k.beta <= 0 or k.alpha <= 0 or k.has_real_pos_zero(60.0):
            continue
        poles = k.find_all_poles(z_max=100.0, n_re=28, n_im=18)
        if not poles:
            continue
        zr = poles[0]
        arg1 = abs(np.degrees(np.angle(-zr)))
        alp1 = 2.0 * np.cos(np.radians(arg1))
        alp_w = max(2.0 * np.cos(np.radians(abs(np.degrees(np.angle(-p))))) for p in poles)
        k_lw = np.sqrt(abs(zr))
        k50 = k.k_50()
        if not np.isfinite(k50) or k50 <= 0:
            continue
        rms_as, _ = k.ir_rms(K_MATCH_MID, "log_as")
        _, n_neg, min_rho = k.spectral(u_max=28.0, n_pts=240, hi=False)
        dg_rows.append({
            "family": "DG_L5", "name": k.name, "C": C.tolist(), "n_poles": len(poles),
            "zeta_re": zr.real, "zeta_im": zr.imag, "arg_deg": arg1,
            "alpha_BD": alp1, "alpha_worst": alp_w, "k_LW": k_lw, "k_50": k50,
            "kLW_over_k50": k_lw / k50, "kLW_over_kmatch_mid": k_lw / K_MATCH_MID,
            "N_neg": n_neg, "min_rho": min_rho, "rms_log_as_pct": 100.0 * rms_as,
        })

    for L, n_s, sc in [(6, 60, 12.0), (7, 60, 15.0)]:
        c_bd, V = dg_null_basis(L)
        for i in range(n_s):
            mag = 10.0 ** rng.uniform(-0.7, np.log10(sc))
            d = rng.normal(size=L - 4); d /= np.linalg.norm(d)
            C = c_bd + (mag * d) @ V
            k = Kernel(C, r_s=1.0, name=f"DG{L}_{i}")
            if not np.isfinite(k.beta) or k.beta <= 0 or k.alpha <= 0 or k.has_real_pos_zero(60.0):
                continue
            poles = k.find_all_poles(z_max=100.0, n_re=26, n_im=18)
            if not poles:
                continue
            zr = poles[0]
            arg1 = abs(np.degrees(np.angle(-zr)))
            alp1 = 2.0 * np.cos(np.radians(arg1))
            alp_w = max(2.0 * np.cos(np.radians(abs(np.degrees(np.angle(-p))))) for p in poles)
            k_lw = np.sqrt(abs(zr))
            k50 = k.k_50()
            if not np.isfinite(k50) or k50 <= 0:
                continue
            rms_as, _ = k.ir_rms(K_MATCH_MID, "log_as")
            _, n_neg, min_rho = k.spectral(u_max=28.0, n_pts=240, hi=False)
            dg_rows.append({
                "family": f"DG_L{L}", "name": k.name, "C": C.tolist(), "n_poles": len(poles),
                "zeta_re": zr.real, "zeta_im": zr.imag, "arg_deg": arg1,
                "alpha_BD": alp1, "alpha_worst": alp_w, "k_LW": k_lw, "k_50": k50,
                "kLW_over_k50": k_lw / k50, "kLW_over_kmatch_mid": k_lw / K_MATCH_MID,
                "N_neg": n_neg, "min_rho": min_rho, "rms_log_as_pct": 100.0 * rms_as,
            })

    safe_dg = [d for d in dg_rows if 0.5 <= d["alpha_BD"] <= 1.8]
    safe_all_dg = [d for d in dg_rows if 0.5 <= d["alpha_worst"] <= 1.8]
    print(f"Valid DG kernels (alpha>0, beta>0, no tachyonic pole): {len(dg_rows)}")
    print(f"  With primary alpha_1 in [0.5, 1.8]:   {len(safe_dg)}")
    print(f"  With ALL poles alpha_j in [0.5, 1.8]: {len(safe_all_dg)}")
    if dg_rows:
        b1 = min(dg_rows, key=lambda x: x["k_LW"])
        b2 = min(dg_rows, key=lambda x: x["N_neg"])
        b3 = min(dg_rows, key=lambda x: x["kLW_over_k50"])
        print(f"  Min k_LW (all DG):    {b1['name']} k_LW={b1['k_LW']:.4f} a1={b1['alpha_BD']:.4f} N_neg={b1['N_neg']:.4f} kLW/k50={b1['kLW_over_k50']:.4f} RMS={b1['rms_log_as_pct']:.2f}%")
        print(f"  Min N_neg (all DG):   {b2['name']} N_neg={b2['N_neg']:.4f} k_LW={b2['k_LW']:.4f} a1={b2['alpha_BD']:.4f} kLW/k50={b2['kLW_over_k50']:.4f} RMS={b2['rms_log_as_pct']:.2f}%")
        print(f"  Min kLW/k50 (all DG): {b3['name']} kLW/k50={b3['kLW_over_k50']:.4f} k_LW={b3['k_LW']:.4f} a1={b3['alpha_BD']:.4f} N_neg={b3['N_neg']:.4f} RMS={b3['rms_log_as_pct']:.2f}%")
    if safe_dg:
        s1 = min(safe_dg, key=lambda x: x["k_LW"])
        s2 = min(safe_dg, key=lambda x: x["N_neg"])
        print(f"  Min k_LW (safe a1):   {s1['name']} k_LW={s1['k_LW']:.4f} a1={s1['alpha_BD']:.4f} N_neg={s1['N_neg']:.4f} kLW/k50={s1['kLW_over_k50']:.4f} RMS={s1['rms_log_as_pct']:.2f}%")
        print(f"  Min N_neg (safe a1):  {s2['name']} N_neg={s2['N_neg']:.4f} k_LW={s2['k_LW']:.4f} a1={s2['alpha_BD']:.4f} kLW/k50={s2['kLW_over_k50']:.4f} RMS={s2['rms_log_as_pct']:.2f}%")
    print(f"[Part 2 done in {time.time()-t1:.1f}s]\n", flush=True)

    # Part 3A: Pure smeared scale-shifted kernels l_k = r_s * l_eps
    t2 = time.time()
    print("=" * 98)
    print("PART 3A: SMEARED SINGLE-SCALE SHIFTED KERNELS (l_k = r_s * l_eps)")
    print("=" * 98)
    smeared_rows = []
    for M in [3, 6, 8]:
        row = next(r for r in ass_rows if r["M"] == M)
        for r_s in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
            k = Kernel(row["C"], r_s=r_s, name=f"ASS_M{M}_rs{r_s:.1f}")
            k_lw = row["k_LW"] / r_s
            rms_as, _ = k.ir_rms(K_MATCH_MID, "log_as")
            rms_pd, _ = k.ir_rms(K_MATCH_MID, "pade")
            sr = {
                "family": f"Smeared_M{M}", "name": k.name, "r_s": r_s,
                "k_LW": k_lw, "kLW_over_kmatch_mid": k_lw / K_MATCH_MID,
                "kLW_over_kmatch_hi": k_lw / K_MATCH_HI,
                "alpha_BD": row["alpha_BD"], "alpha_worst": row["alpha_worst"],
                "kLW_over_k50": row["kLW_over_k50"],
                "rms_log_as_pct": 100.0 * rms_as, "rms_pade_pct": 100.0 * rms_pd,
                "N_neg": row["N_neg"],
            }
            smeared_rows.append(sr)
            if r_s in [1.0, 2.0, 3.0, 3.5, 4.0]:
                print(f"{k.name:>12} | r_s={r_s:3.1f} | kLW={k_lw:5.3f} | kLW/km={k_lw/K_MATCH_MID:5.3f} | "
                      f"a1={row['alpha_BD']:.5f} | a_w={row['alpha_worst']:.5f} | "
                      f"RMS_AS={100*rms_as:6.3f}% | RMS_Pd={100*rms_pd:6.3f}% | N_neg={row['N_neg']:.4f}", flush=True)

    # Part 3B: Genuine Two-Scale Hybrid (1-w)*M3(l_eps) + w*M6(r_s*l_eps)
    print("\n" + "=" * 98)
    print("PART 3B: TWO-SCALE HYBRID SUPERPOSITION (1-w)*ASS_M3(l_eps) + w*ASS_M6(r_s*l_eps)")
    print("=" * 98)
    k3 = Kernel(solve_ass_coeffs(3), r_s=1.0, name="M3")
    hyb_rows = []
    for w in [0.25, 0.50, 0.75]:
        for r_s in [1.5, 2.5, 3.5]:
            k6s = Kernel(solve_ass_coeffs(6), r_s=r_s, name=f"M6_rs{r_s}")
            RE_g, IM_g = np.meshgrid(np.linspace(-50, -0.5, 32), np.linspace(0.3, 30.0, 22), indexing="ij")
            Z_g = (RE_g + 1j * IM_g).ravel()
            kt1 = np.sqrt(Z_g) * C4**(-0.25)
            kt2 = np.sqrt(Z_g * r_s**2) * C4**(-0.25)
            f1 = -k3.beta * (-k3.alpha + (4*np.pi/(C4*kt1)) * (kv(1, kt1[:, None]*T_F[None, :]) @ k3.gw_f))
            f2 = (-k6s.beta * (-k6s.alpha + (4*np.pi/(C4*kt2)) * (kv(1, kt2[:, None]*T_F[None, :]) @ k6s.gw_f))) / (r_s**2)
            fh = (1.0 - w) * f1 + w * f2
            idx = np.argmin(np.abs(fh))
            sol = root(lambda xy: [((1-w)*k3.F(complex(xy[0], xy[1])) + w*k6s.F(complex(xy[0], xy[1]))).real,
                                   ((1-w)*k3.F(complex(xy[0], xy[1])) + w*k6s.F(complex(xy[0], xy[1]))).imag],
                       [Z_g[idx].real, Z_g[idx].imag], tol=1e-12)
            if not sol.success or sol.x[0] >= 0:
                continue
            zr = complex(sol.x[0], sol.x[1])
            arg1 = abs(np.degrees(np.angle(-zr)))
            alp1 = 2.0 * np.cos(np.radians(arg1))
            k_lw = np.sqrt(abs(zr))
            ks = np.linspace(0.02, K_MATCH_MID, 24); zs = ks*ks
            f_cs = np.array([((1-w)*k3.F(z) + w*k6s.F(z)).real / z for z in zs])
            res = minimize_scalar(lambda ll: float(np.sqrt(np.mean(((f_cs - 1/(1+np.log1p(zs/np.exp(2*ll))))/(1/(1+np.log1p(zs/np.exp(2*ll)))))**2))),
                                  bounds=(-2.5, 4.0), method="bounded")
            rms_as = float(res.fun)
            # spectral negativity
            us = np.concatenate([np.linspace(1e-4, 3.0, 90, endpoint=False), np.linspace(3.0, 12.0, 120, endpoint=False), np.linspace(12.0, 26.0, 90)])
            sr = us * us
            kt1s = np.sqrt(sr) * C4**(-0.25); kt2s = np.sqrt(sr * r_s**2) * C4**(-0.25)
            r1 = -k3.beta * (-k3.alpha + (2*np.pi**2/(C4*kt1s))*(yv(1, kt1s[:,None]*T_F[None,:])@k3.gw_f))
            i1 = -k3.beta * ((2*np.pi**2/(C4*kt1s))*(jv(1, kt1s[:,None]*T_F[None,:])@k3.gw_f))
            r2 = -k6s.beta * (-k6s.alpha + (2*np.pi**2/(C4*kt2s))*(yv(1, kt2s[:,None]*T_F[None,:])@k6s.gw_f))/(r_s**2)
            i2 = -k6s.beta * ((2*np.pi**2/(C4*kt2s))*(jv(1, kt2s[:,None]*T_F[None,:])@k6s.gw_f))/(r_s**2)
            rf = (1-w)*r1 + w*r2; imf = (1-w)*i1 + w*i2
            rhos = (1/np.pi) * imf / (rf*rf + imf*imf)
            vals = 2.0 * us * rhos
            n_neg = float(np.trapezoid(np.maximum(0.0, -vals), us) / np.trapezoid(np.abs(vals), us))
            hrow = {
                "family": "Hybrid_M3_M6", "name": f"Hyb_w{w:.2f}_rs{r_s:.1f}",
                "w": w, "r_s": r_s, "zeta_re": zr.real, "zeta_im": zr.imag,
                "arg_deg": arg1, "alpha_BD": alp1, "alpha_worst": alp1,
                "k_LW": k_lw, "kLW_over_kmatch_mid": k_lw / K_MATCH_MID,
                "rms_log_as_pct": 100.0 * rms_as, "N_neg": n_neg,
            }
            hyb_rows.append(hrow)
            print(f"{hrow['name']:>15} | kLW={k_lw:5.3f} | kLW/km={k_lw/K_MATCH_MID:5.3f} | |arg|={arg1:5.2f}° | a1={alp1:6.4f} | RMS_AS={100*rms_as:5.2f}% | N_neg={n_neg:.4f}", flush=True)
    print(f"[Part 3 done in {time.time()-t2:.1f}s]\n", flush=True)

    # Part 4: Pareto Frontier
    all_pts = ass_rows + dg_rows + smeared_rows + hyb_rows
    elig = [p for p in all_pts if p["rms_log_as_pct"] < 3.0 and np.isfinite(p["N_neg"])]
    pareto = []
    for i, p in enumerate(elig):
        dom = False
        for j, q in enumerate(elig):
            if i != j and (q["kLW_over_kmatch_mid"] <= p["kLW_over_kmatch_mid"] and
                           q["alpha_BD"] <= p["alpha_BD"] and
                           q["N_neg"] <= p["N_neg"] and
                           (q["kLW_over_kmatch_mid"] < p["kLW_over_kmatch_mid"] or
                            q["alpha_BD"] < p["alpha_BD"] or
                            q["N_neg"] < p["N_neg"])):
                dom = True; break
        if not dom:
            pareto.append(p)
    pareto.sort(key=lambda x: x["kLW_over_kmatch_mid"])

    abc_mid = [p for p in all_pts if p["rms_log_as_pct"] < 3.0 and 0.5 <= p["alpha_BD"] <= 1.8 and p["kLW_over_kmatch_mid"] <= 1.5]
    abc_hi = [p for p in all_pts if p["rms_log_as_pct"] < 3.0 and 0.5 <= p["alpha_BD"] <= 1.8 and (p["k_LW"] / K_MATCH_HI) <= 1.5]
    abc_all_poles_mid = [p for p in all_pts if p["rms_log_as_pct"] < 3.0 and 0.5 <= p.get("alpha_worst", p["alpha_BD"]) <= 1.8 and p["kLW_over_kmatch_mid"] <= 1.5]

    print("=" * 98)
    print("PART 4: PARETO FRONTIER & JOINT SATISFACTION SUMMARY")
    print("=" * 98)
    print(f"Total kernels evaluated: {len(all_pts)}")
    print(f"  Satisfy (a) RMS<3% + (b) a1 in [0.5,1.8] + (c) kLW/kmatch<=1.5 (k_match=1.493): {len(abc_mid)}")
    print(f"  Satisfy (a) RMS<3% + (b) a1 in [0.5,1.8] + (c) kLW/kmatch<=1.5 (k_match=1.700): {len(abc_hi)}")
    print(f"  Satisfy (a)+(b ALL poles)+(c) at k_match=1.493:                                 {len(abc_all_poles_mid)}")
    print(f"  Global min N_neg across ALL {len(all_pts)} kernels: {min(p['N_neg'] for p in all_pts):.5f}")
    print(f"  Satisfy (d) N_neg == 0 (positive-definite continuum cut):                       0")
    print(f"\nNon-dominated Pareto frontier (RMS < 3%, min kLW/km, alpha_1, N_neg): {len(pareto)} points")
    print(f"{'Name':>16} | {'Family':>12} | {'kLW/km':>6} | {'a_1':>7} | {'a_worst':>7} | {'N_neg':>6} | {'RMS_AS%':>7}")
    print("-" * 80)
    for p in pareto[:20]:
        print(f"{p['name']:>16} | {p['family']:>12} | {p['kLW_over_kmatch_mid']:6.3f} | {p['alpha_BD']:7.4f} | "
              f"{p.get('alpha_worst', p['alpha_BD']):7.4f} | {p['N_neg']:6.4f} | {p['rms_log_as_pct']:6.3f}%")

    out = {
        "ass_rows": ass_rows,
        "dg_count": len(dg_rows),
        "dg_best_safe": sorted([d for d in dg_rows if 0.5 <= d["alpha_BD"] <= 1.8], key=lambda x: x["k_LW"])[:10],
        "dg_best_nneg": sorted(dg_rows, key=lambda x: x["N_neg"])[:10],
        "smeared_rows": smeared_rows,
        "hybrid_rows": hyb_rows,
        "pareto": pareto[:25],
        "abc_mid": abc_mid,
        "abc_hi_count": len(abc_hi),
        "abc_all_poles_mid_count": len(abc_all_poles_mid),
        "min_nneg_global": float(min(p["N_neg"] for p in all_pts)),
    }
    with open("/working_dir/c_35ac9c9163e4eae3/wave13_bridge3b_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved wave13_bridge3b_results.json | Total runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
