#!/usr/bin/env python3
"""
Wave 33 Track A7: Bonanno-Reuter (2000) ASQG RG-Improved Black Hole Audit.
Uses high-precision mpmath (dps=200) to avoid catastrophic cancellation at
macroscopic masses M ~ 10^38 - 10^48 M_P.
"""
import json
import csv
import mpmath as mp

mp.mp.dps = 200

# Physical constants (CODATA 2018/2022)
G_SI = mp.mpf("6.67430e-11")
C_SI = mp.mpf("2.99792458e8")
HBAR_SI = mp.mpf("1.054571817e-34")
M_SUN_KG = mp.mpf("1.98847e30")

L_P_SI = mp.sqrt(HBAR_SI * G_SI / C_SI**3)
T_P_SI = L_P_SI / C_SI
M_P_KG = mp.sqrt(HBAR_SI * C_SI / G_SI)
M_SUN_IN_MP = M_SUN_KG / M_P_KG

# Canonical Bonanno-Reuter (2000) parameters
OMEGA_BR = mp.mpf(118) / (15 * mp.pi)   # ~ 2.50404
GAMMA_BR = mp.mpf(9) / 2                # 4.5


def make_br_funcs(omega, gamma):
    """Return mpmath functions for f(r), f'(r), f''(r), K(r), G(r), G'(r), G''(r)."""
    def G(r, M):
        return r**3 / (r**3 + omega * (r + gamma * M))

    def f(r, M):
        return 1 - 2 * M * r**2 / (r**3 + omega * (r + gamma * M))

    def df(r, M):
        return mp.diff(lambda x: f(x, M), r)

    def d2f(r, M):
        return mp.diff(lambda x: f(x, M), r, 2)

    def f_exact_derivs(r, M):
        D = r**3 + omega * r + omega * gamma * M
        P = r**3 - 2 * M * r**2 + omega * r + omega * gamma * M
        N = 2 * M * r**2
        D1 = 3 * r**2 + omega
        N1 = 4 * M * r
        D2 = 6 * r
        N2 = 4 * M
        fv = 1 - N / D
        fp = -(N1 * D - N * D1) / D**2
        fpp = -((N2 * D - N * D2) * D - 2 * (N1 * D - N * D1) * D1) / D**3
        return fv, fp, fpp

    def kretschmann(r, M):
        fv, fp, fpp = f_exact_derivs(r, M)
        return fpp**2 + 4 * fp**2 / r**2 + 4 * (1 - fv)**2 / r**4

    def energy_conds(r, M):
        fv, fp, fpp = f_exact_derivs(r, M)
        rho = (1 - fv - r * fp) / (8 * mp.pi * r**2)
        p_r = -rho
        p_t = (r * fpp + 2 * fp) / (16 * mp.pi * r)
        nec_r = rho + p_r
        nec_t = rho + p_t
        sec = rho + p_r + 2 * p_t  # = 2 p_t
        return rho, p_r, p_t, nec_r, nec_t, sec

    return G, f, f_exact_derivs, kretschmann, energy_conds


def find_m_crit(omega, gamma):
    """
    Solve P(r) = 0 and P'(r) = 0 simultaneously for (r_ext, M_crit).
    P(r)  = r^3 - 2 M r^2 + omega r + omega gamma M = 0
    P'(r) = 3 r^2 - 4 M r + omega = 0
    From P'(r)=0: M = (3 r^2 + omega) / (4 r).
    Substitute into P(r)=0:
      r^3 - (3r^2+omega)r/2 + omega r + omega gamma (3r^2+omega)/(4r) = 0
      4r^4 - 6r^4 - 2 omega r^2 + 4 omega r^2 + 3 omega gamma r^2 + omega^2 gamma = 0
      -2 r^4 + omega (2 + 3 gamma) r^2 + omega^2 gamma = 0
    Exact quadratic in u = r^2!
    """
    if gamma == 0:
        r_ext = mp.sqrt(omega)
        m_crit = mp.sqrt(omega)
        return r_ext, m_crit
    a = mp.mpf(-2)
    b = omega * (2 + 3 * gamma)
    c = omega**2 * gamma
    u_pos = (-b - mp.sqrt(b**2 - 4 * a * c)) / (2 * a)  # positive root since a < 0, c > 0
    r_ext = mp.sqrt(u_pos)
    m_crit = (3 * r_ext**2 + omega) / (4 * r_ext)
    return r_ext, m_crit


def find_horizons(M, omega, gamma):
    """Find outer r_+ and inner r_- positive real roots of P(r) = 0."""
    def P_plus(r):
        return (r**3 - 2 * M * r**2 + omega * r + omega * gamma * M) / M**3

    def P_minus(r):
        return (r**3 - 2 * M * r**2 + omega * r + omega * gamma * M) / M

    # Outer horizon near 2M
    r_ext, m_crit = find_m_crit(omega, gamma)
    if abs(M - m_crit) / m_crit < mp.mpf("1e-30"):
        return r_ext, r_ext

    r_plus_guess = 2 * M - omega * (2 + gamma) / (4 * M)
    if M < 10 * m_crit:
        r_plus_guess = r_ext * mp.mpf("1.1")
    r_plus = mp.findroot(P_plus, r_plus_guess, tol=mp.mpf("1e-150"))

    # Inner horizon
    if gamma > 0:
        r_minus_guess = mp.sqrt(omega * gamma / 2)
        if M < 10 * m_crit:
            r_minus_guess = r_ext * mp.mpf("0.9")
        r_minus = mp.findroot(P_minus, r_minus_guess, tol=mp.mpf("1e-150"))
    else:
        # gamma = 0: P(r) = r(r^2 - 2Mr + omega) = 0 => r_- = M - sqrt(M^2 - omega)
        r_minus = M - mp.sqrt(M**2 - omega)
    return r_plus, r_minus


def photon_ring_and_qnm(M, omega, gamma, f_exact_derivs):
    """
    Exact photon sphere r_ph from 2 f(r) - r f'(r) = 0,
    shadow radius r_sh = r_ph / sqrt(f(r_ph)),
    eikonal l=2 QNM omega_R = l / r_sh, omega_I = 0.5 * lambda_c,
    plus 1st-order Schutz-Will WKB l=2, n=0 scalar potential shift.
    """
    def ph_eq(r):
        fv, fp, _ = f_exact_derivs(r, M)
        return 2 * fv - r * fp

    r_ph_schw = 3 * M
    # Exact leading shift: r_ph - 3M ~ -omega*(3+gamma)/(9M)
    r_ph_guess = 3 * M - omega * (3 + gamma) / (9 * M)
    r_ph = mp.findroot(ph_eq, r_ph_guess, tol=mp.mpf("1e-170"))
    f_ph, fp_ph, fpp_ph = f_exact_derivs(r_ph, M)
    r_sh = r_ph / mp.sqrt(f_ph)
    r_sh_schw = 3 * mp.sqrt(3) * M
    delta_rsh_rel = (r_sh - r_sh_schw) / r_sh_schw

    # Eikonal Lyapunov exponent lambda_c = sqrt(f_ph/(2 r_ph^2) * (2 f_ph - r_ph^2 fpp_ph))
    lam_c = mp.sqrt(f_ph / (2 * r_ph**2) * (2 * f_ph - r_ph**2 * fpp_ph))
    lam_c_schw = 1 / (3 * mp.sqrt(3) * M)
    delta_omega_R_eik = (1 / r_sh - 1 / r_sh_schw) / (1 / r_sh_schw)
    delta_omega_I_eik = (lam_c - lam_c_schw) / lam_c_schw

    # Effective potential for massless scalar (s=0), l=2: V(r) = f(r) * (l(l+1)/r^2 + f'(r)/r)
    # In tortoise coordinate r*: d/dr* = f d/dr
    ell = mp.mpf(2)
    ll1 = ell * (ell + 1)

    def V_eff(r, f_fn):
        fv, fp, _ = f_fn(r)
        return fv * (ll1 / r**2 + fp / r)

    def f_schw(r):
        return (1 - 2 * M / r, 2 * M / r**2, -4 * M / r**3)

    def f_br(r):
        return f_exact_derivs(r, M)

    def wkb_omega_l2(f_fn, r_guess):
        # Peak r_0 of V(r): dV/dr = 0
        dV = lambda r: mp.diff(lambda x: V_eff(x, f_fn), r)
        r0 = mp.findroot(dV, r_guess, tol=mp.mpf("1e-120"))
        V0 = V_eff(r0, f_fn)
        fv, fp, fpp = f_fn(r0)
        d2V_dr2 = mp.diff(lambda x: V_eff(x, f_fn), r0, 2)
        V0_pp = fv**2 * d2V_dr2  # since dV/dr = 0 at r0
        # 1st order Schutz-Will WKB: omega^2 = V0 - i (n + 1/2) sqrt(-2 V0'')
        omega_sq = V0 - 1j * mp.mpf("0.5") * mp.sqrt(-2 * V0_pp)
        return mp.sqrt(omega_sq), r0

    w_br, _ = wkb_omega_l2(f_br, r_ph)
    w_sc, _ = wkb_omega_l2(f_schw, r_ph_schw)
    delta_wkb_R = (mp.re(w_br) - mp.re(w_sc)) / mp.re(w_sc)
    delta_wkb_I = (mp.im(w_br) - mp.im(w_sc)) / mp.im(w_sc)

    return {
        "r_ph_over_M": float(r_ph / M),
        "delta_rsh_rel": mp.nstr(delta_rsh_rel, 8),
        "log10_abs_delta_rsh_rel": float(mp.log10(abs(delta_rsh_rel))),
        "delta_omega_R_eikonal": mp.nstr(delta_omega_R_eik, 8),
        "delta_omega_I_eikonal": mp.nstr(delta_omega_I_eik, 8),
        "delta_omega_R_wkb_l2": mp.nstr(delta_wkb_R, 8),
        "delta_omega_I_wkb_l2": mp.nstr(delta_wkb_I, 8),
        "log10_abs_delta_wkb_R": float(mp.log10(abs(delta_wkb_R))),
    }


def fmt(x, sig=8):
    return mp.nstr(x, sig)


def run_case(label, omega, gamma, masses):
    G, f, f_derivs, K_fn, ec_fn = make_br_funcs(omega, gamma)
    r_ext, m_crit = find_m_crit(omega, gamma)
    K0_analytic = 96 / (omega**2 * gamma**2) if gamma > 0 else mp.inf

    results = {
        "label": label,
        "omega": float(omega),
        "gamma": float(gamma),
        "r_ext_lP": fmt(r_ext, 10),
        "M_crit_MP": fmt(m_crit, 10),
        "M_crit_kg": fmt(m_crit * M_P_KG, 8),
        "K0_analytic_MP4": fmt(K0_analytic, 10) if gamma > 0 else "INF",
        "asymptotic_r_minus_lP": fmt(mp.sqrt(omega * gamma / 2), 10) if gamma > 0 else "0 (omega/(2M))",
        "asymptotic_kappa_minus_tPinv": fmt(mp.sqrt(2 / (omega * gamma)), 10) if gamma > 0 else "2M^2/omega -> INF",
        "asymptotic_tau_MI_s": fmt(mp.sqrt(omega * gamma / 2) * T_P_SI, 8) if gamma > 0 else "omega/(2M^2)*t_P -> 0",
        "masses": [],
    }

    for m_name, M_val in masses:
        entry = {"name": m_name, "M_MP": fmt(M_val, 8)}
        r_p, r_m = find_horizons(M_val, omega, gamma)
        _, fp_p, _ = f_derivs(r_p, M_val)
        _, fp_m, _ = f_derivs(r_m, M_val)
        kappa_p = abs(fp_p) / 2
        kappa_m = abs(fp_m) / 2
        tau_mi_tp = 1 / kappa_m if kappa_m > 0 else mp.inf
        tau_mi_s = tau_mi_tp * T_P_SI if kappa_m > 0 else mp.inf

        K_rp = K_fn(r_p, M_val)
        K_rm = K_fn(r_m, M_val)
        # Check K at tiny r = 1e-10 l_P
        K_tiny = K_fn(mp.mpf("1e-10"), M_val) if gamma > 0 else mp.inf

        # Energy conditions at r = r_-, 0.5*r_+, r_+, 2*r_+
        ec_rm = ec_fn(r_m, M_val)
        ec_rp = ec_fn(r_p, M_val)
        # SEC violation transition radius: solve p_t(r) = 0 <=> G''(r) = 0
        # For large M, G''(r) = 0 at r_sec ~ (omega*gamma*M/2)^(1/3)
        if gamma > 0 and M_val > 10 * m_crit:
            r_sec_guess = (omega * gamma * M_val / 2) ** (mp.mpf(1) / 3)
            try:
                r_sec = mp.findroot(lambda x: ec_fn(x, M_val)[5], r_sec_guess, tol=mp.mpf("1e-80"))
                r_sec_str = fmt(r_sec, 8)
                r_sec_over_rs = fmt(r_sec / (2 * M_val), 8)
            except Exception:
                r_sec_str = "NA"
                r_sec_over_rs = "NA"
        else:
            r_sec_str = "NA"
            r_sec_over_rs = "NA"

        entry.update({
            "r_plus_lP": fmt(r_p, 10),
            "r_plus_m": fmt(r_p * L_P_SI, 8),
            "r_minus_lP": fmt(r_m, 10),
            "r_minus_m": fmt(r_m * L_P_SI, 8),
            "kappa_plus_tPinv": fmt(kappa_p, 10),
            "kappa_minus_tPinv": fmt(kappa_m, 10),
            "tau_MI_tP": fmt(tau_mi_tp, 10) if kappa_m > 0 else "INF",
            "tau_MI_s": fmt(tau_mi_s, 8) if kappa_m > 0 else "INF",
            "K_r_plus_MP4": fmt(K_rp, 8),
            "K_r_minus_MP4": fmt(K_rm, 8),
            "K_1e-10_MP4": fmt(K_tiny, 8) if gamma > 0 else "INF",
            "rho_rm_MP4": fmt(ec_rm[0], 6),
            "nec_t_rm_MP4": fmt(ec_rm[4], 6),
            "sec_rm_MP4": fmt(ec_rm[5], 6),
            "rho_rp_MP4": fmt(ec_rp[0], 6),
            "nec_t_rp_MP4": fmt(ec_rp[4], 6),
            "sec_rp_MP4": fmt(ec_rp[5], 6),
            "r_SEC_lP": r_sec_str,
            "r_SEC_over_rs": r_sec_over_rs,
        })

        if M_val > 10 * m_crit:
            entry["obs"] = photon_ring_and_qnm(M_val, omega, gamma, f_derivs)
        results["masses"].append(entry)
    return results


def main():
    masses_std = [
        ("M_crit", None),  # placeholder, replaced per model
        ("1_Msun", 1 * M_SUN_IN_MP),
        ("10_Msun", 10 * M_SUN_IN_MP),
        ("SgrA_4e6_Msun", mp.mpf("4e6") * M_SUN_IN_MP),
        ("M87_6.5e9_Msun", mp.mpf("6.5e9") * M_SUN_IN_MP),
    ]

    configs = [
        ("BR2000_canonical", OMEGA_BR, GAMMA_BR),
        ("BR_gamma0_sensitivity", OMEGA_BR, mp.mpf(0)),
        ("BR_omega1_gamma4.5", mp.mpf(1), GAMMA_BR),
    ]

    all_out = {}
    for label, w, g in configs:
        _, m_crit = find_m_crit(w, g)
        m_list = [(n, m_crit if v is None else v) for n, v in masses_std]
        all_out[label] = run_case(label, w, g, m_list)

    with open("br2000_audit_results.json", "w") as fp:
        json.dump(all_out, fp, indent=2)

    # Also write compact CSV for canonical model
    with open("br2000_canonical_summary.csv", "w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow([
            "Mass", "M_MP", "r_plus_lP", "r_minus_lP", "kappa_plus_tPinv",
            "kappa_minus_tPinv", "tau_MI_s", "K_r_minus_MP4", "K_1e-10_MP4",
            "r_SEC_lP", "delta_rsh_rel", "delta_omega_R_wkb_l2"
        ])
        for row in all_out["BR2000_canonical"]["masses"]:
            obs = row.get("obs", {})
            writer.writerow([
                row["name"], row["M_MP"], row["r_plus_lP"], row["r_minus_lP"],
                row["kappa_plus_tPinv"], row["kappa_minus_tPinv"], row["tau_MI_s"],
                row["K_r_minus_MP4"], row["K_1e-10_MP4"], row["r_SEC_lP"],
                obs.get("delta_rsh_rel", "NA"), obs.get("delta_omega_R_wkb_l2", "NA"),
            ])

    # Print concise stdout summary
    print("=== BONANNO-REUTER (2000) CANONICAL AUDIT ===")
    canon = all_out["BR2000_canonical"]
    print(f"omega = {canon['omega']:.8f}, gamma = {canon['gamma']}")
    print(f"M_crit = {canon['M_crit_MP']} M_P = {canon['M_crit_kg']} kg")
    print(f"r_ext  = {canon['r_ext_lP']} l_P")
    print(f"K(0) analytic = {canon['K0_analytic_MP4']} M_P^4")
    print(f"Asymptotic (M>>M_P): r_- -> {canon['asymptotic_r_minus_lP']} l_P, "
          f"kappa_- -> {canon['asymptotic_kappa_minus_tPinv']} t_P^-1, "
          f"tau_MI -> {canon['asymptotic_tau_MI_s']} s")
    for r in canon["masses"]:
        print(f"\n[{r['name']}] M={r['M_MP']} M_P")
        print(f"  r_+ = {r['r_plus_lP']} l_P | r_- = {r['r_minus_lP']} l_P")
        print(f"  kappa_+ = {r['kappa_plus_tPinv']} t_P^-1 | kappa_- = {r['kappa_minus_tPinv']} t_P^-1")
        print(f"  tau_MI = {r['tau_MI_tP']} t_P = {r['tau_MI_s']} s")
        print(f"  K(r_-) = {r['K_r_minus_MP4']} M_P^4 | K(1e-10) = {r['K_1e-10_MP4']} M_P^4 | K(r_+) = {r['K_r_plus_MP4']} M_P^4")
        print(f"  EC(r_-): rho={r['rho_rm_MP4']}, NEC_t={r['nec_t_rm_MP4']}, SEC={r['sec_rm_MP4']} | r_SEC={r['r_SEC_lP']} l_P ({r['r_SEC_over_rs']} r_s)")
        if "obs" in r:
            o = r["obs"]
            print(f"  delta_rsh/rsh = {o['delta_rsh_rel']} (10^{o['log10_abs_delta_rsh_rel']:.2f})")
            print(f"  delta_wR/wR (eikonal) = {o['delta_omega_R_eikonal']} | (WKB l=2) = {o['delta_omega_R_wkb_l2']} (10^{o['log10_abs_delta_wkb_R']:.2f})")
            print(f"  delta_wI/wI (eikonal) = {o['delta_omega_I_eikonal']} | (WKB l=2) = {o['delta_omega_I_wkb_l2']}")

    print("\n=== SENSITIVITY SUMMARY ===")
    for lbl in ["BR_gamma0_sensitivity", "BR_omega1_gamma4.5"]:
        c = all_out[lbl]
        print(f"\n[{lbl}] M_crit = {c['M_crit_MP']} M_P, r_- asymp = {c['asymptotic_r_minus_lP']}, tau_MI asymp = {c['asymptotic_tau_MI_s']} s")
        for r in c["masses"]:
            if r["name"] in ("1_Msun", "M87_6.5e9_Msun"):
                print(f"  {r['name']}: r_-={r['r_minus_lP']} l_P, kappa_-={r['kappa_minus_tPinv']} t_P^-1, tau_MI={r['tau_MI_s']} s")


if __name__ == "__main__":
    main()
