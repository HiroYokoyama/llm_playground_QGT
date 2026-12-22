#!/usr/bin/env python3
"""
Wave 29 Track A7 — Script 2:
Gravitational-Wave Propagation Dispersion & Phase Shift Delta Psi(f)
from BD4 F_4(k^2 ell_s^2) (both k^4 and k^4 ln k terms) for:
  - GW170817 (d_L = 40 Mpc, z = 0.0098)
  - LIGO O4/O5 (30+30 M_sun at 400 Mpc)
  - ET/CE (30+30 M_sun at 400 Mpc)
  - LISA (10^6+10^6 M_sun at 1 Gpc)
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import quad

# Physical & cosmological constants
c = 2.99792458e8              # m/s
hbar = 1.054571817e-34        # J s
eV_to_J = 1.602176634e-19
hbar_c_eV_m = 1.973269804e-7  # eV * m
Mpc_m = 3.085677581491367e22  # m
Gpc_m = 1e3 * Mpc_m
G_N = 6.67430e-11             # m^3 kg^-1 s^-2
M_sun = 1.98840987e30         # kg
L_pl_m = 1.616255e-35         # m

# Planck 2018-like flat LCDM for distance integrals D_alpha
H0_km_s_Mpc = 67.4
H0_s = H0_km_s_Mpc * 1e3 / Mpc_m
Omega_m = 0.315
Omega_L = 1.0 - Omega_m

# BD4 parameters from Wave 28
RE_MLW_DIM = 5.05224
IM_MLW_DIM = -0.37560
ABS_MLW_DIM = math.hypot(RE_MLW_DIM, IM_MLW_DIM)
C2_LOG = -0.38985
# Effective local k^4 coefficient from the Lee-Wick pole:
# In F(k^2) = 1 + c_2 * k^2 ell_s^2 + ..., a pole at k^2 = -M_LW^2 gives |c_2| ~ 1/|M_LW_dim|^2
C2_LW_EFF = 1.0 / (ABS_MLW_DIM ** 2)  # ~ 0.038961


def E_z(z):
    return math.sqrt(Omega_m * (1.0 + z) ** 3 + Omega_L)


def D_L_Mpc(z):
    if z <= 0:
        return 0.0
    val, _ = quad(lambda zp: 1.0 / E_z(zp), 0.0, z)
    return (1.0 + z) * (c / H0_s) * val / Mpc_m


def z_from_DL_Mpc(d_L_target):
    """Simple bisection to invert luminosity distance in flat LCDM."""
    lo, hi = 1e-6, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if D_L_Mpc(mid) < d_L_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def D_alpha_m(z, alpha):
    """
    Mirshekari-Yunes-Will (MYW 2012, PRD 85, 024041) cosmological distance D_alpha:
      D_alpha = (1+z)/(H_0) * c * int_0^z (1+z')^(alpha - 2) / E(z') dz'
    For alpha = 4 (k^4 term in omega^2 = k^2 + A k^4), integrand has (1+z')^2 / E(z').
    """
    val, _ = quad(lambda zp: (1.0 + zp) ** (alpha - 2.0) / E_z(zp), 0.0, z)
    return (1.0 + z) * (c / H0_s) * val


def D_alpha_log_m(z, alpha):
    """
    Exact redshift-weighted distance for a k^alpha ln(k ell_s) term, where the redshifted
    momentum is k(z') = (1+z') k_obs.
    """
    val, _ = quad(lambda zp: (1.0 + zp) ** (alpha - 2.0) * math.log(1.0 + zp) / E_z(zp), 0.0, z)
    return (1.0 + z) * (c / H0_s) * val


def gw_observables_exact(f_obs, z, ell_s, c_pow=C2_LW_EFF, c_log=C2_LOG, power=4):
    """
    Compute exact fractional group velocity shift (v_g - c)/c, propagation time delay dt(f),
    and GW phase shift Delta Psi(f) [radians] for the modified dispersion relation:
      omega^2 = c^2 k^2 [ 1 + (c_pow + c_log * ln(k ell_s)) * (k ell_s)^(power - 2) ]
    For power = 4 (BD4 wave operator k^2 F_4 = k^2 + c_2 ell_s^2 k^4 + c_{2,log} ell_s^2 k^4 ln(k ell_s)):
      omega/c = k [ 1 + 0.5 * (c_pow + c_log * ln(k ell_s)) * (k ell_s)^2 ]
      v_g/c - 1 = d(omega)/(c dk) - 1 = 0.5 * [ 3*c_pow + c_log + 3*c_log * ln(k ell_s) ] * (k ell_s)^2
    For power = 6 (alternative F_4 = 1 + c_2 ell_s^4 k^4 + c_{2,log} ell_s^4 k^4 ln(k ell_s)):
      omega/c = k [ 1 + 0.5 * (c_pow + c_log * ln(k ell_s)) * (k ell_s)^4 ]
      v_g/c - 1 = 0.5 * [ 5*c_pow + c_log + 5*c_log * ln(k ell_s) ] * (k ell_s)^4

    In the stationary-phase approximation (MYW 2012), the phase shift relative to GR is:
      Delta Psi(f) = -2 pi int_0^f dt(f') df'
    For omega^2 = k^2 (1 + A k^{alpha-2}), (v_g - c)/c = (alpha-1)/2 * A * k^{alpha-2},
      Delta t_a(f) = - (D_alpha / c) * (alpha-1)/2 * A * k_obs^{alpha-2}
      Delta Psi(f) = + (pi D_alpha / c) * A * k_obs^{alpha-2} * f_obs
                   = + 0.5 * (D_alpha * k_obs^{alpha-1}) * A  (Wait: check factor!)
    Let's verify:
      dt = -(D_alpha / c) * (alpha-1)/2 * A * (2 pi f / c)^{alpha-2}
      int_0^f (-2 pi dt) df' = (2 pi D_alpha / c) * (alpha-1)/2 * A * (2 pi / c)^{alpha-2} * f^{alpha-1} / (alpha-1)
                             = (D_alpha / 2) * A * k_obs^{alpha-1}
      Wait: double check sign/factor for massive graviton (alpha = 0, A = m_g^2):
        omega^2 = k^2 + m_g^2 => v_g/c = 1 - m_g^2/(2 k^2) => dt = +(D_0 / (2 c)) * m_g^2 / k^2
        Delta Psi(f) = -2 pi int dt df = - (pi D_0 m_g^2 c) / (4 pi^2 f) = - (D_0 / 2) * m_g^2 / k_obs
        Wait: in MYW (2012) eq. (27): Delta Psi = - (pi D_alpha / lambda_A^{2-alpha}) * (1/(alpha-1)) * f^{alpha-1} (Wait: for alpha=4, dPsi/df = -2 pi dt).
        Since k = 2 pi f / c, dk = 2 pi df / c:
          Delta Psi(f) = - int (D_alpha / c) * [ -(alpha-1)/2 * A * k^{alpha-2} ] * c dk
                       = + D_alpha * (alpha-1)/2 * A * k^{alpha-1} / (alpha-1)
                       = + (1/2) * D_alpha * k_obs * A * (k_obs)^{alpha-2}  [radians!]
    Exact check at alpha = 0 (massive graviton):
      Delta Psi = +(1/2) D_0 k * (m_g^2 / k^2) * (-1) [since d(k^{-1})/dk = -k^{-2}] -> indeed - D_0 m_g^2 / (2 k) = - pi D_0 / (lambda_g^2 f / c).
    Exact check at alpha = 4 (quartic dispersion):
      Delta Psi = +(1/2) D_4 * k_obs * A_4 * (k_obs)^2 = +(1/2) D_4 * k_obs * (c_pow * ell_s^2 * k_obs^2).
      Notice D_4 * k_obs = 2 pi D_4 / lambda_GW (total number of GW phase cycles!), times 1/2 * (delta v_p / c)!
    Exact formula for logarithmic term A_log * k^{alpha-2} ln(k ell_s):
      d/dk [ (k^{alpha-1}/(alpha-1)) * (ln(k ell_s) - 1/(alpha-1)) ] = k^{alpha-2} ln(k ell_s).
      And at redshift z', ln(k(z') ell_s) = ln(k_obs ell_s) + ln(1+z').
      So:
        Delta Psi_log(f) = (1/2) * c_log * (k_obs ell_s)^{alpha-2} * k_obs * [
            D_alpha * (ln(k_obs ell_s) + 1/(alpha-1) - 1/(alpha-1) ... )
        ]
      Let's be exact! Since (v_g - c)/c = 0.5 * c_log * (k ell_s)^{alpha-2} * [ (alpha-1) ln(k ell_s) + 1 ]:
      Integrating -2 pi dt df = + int (v_g - c) dk:
        int k^{alpha-2} [ (alpha-1) ln(k ell_s) + 1 ] dk = k^{alpha-1} * ln(k ell_s) !
      Differentiate to double check:
        d/dk [ k^{alpha-1} ln(k ell_s) ] = (alpha-1) k^{alpha-2} ln(k ell_s) + k^{alpha-2} = k^{alpha-2} [ (alpha-1) ln(k ell_s) + 1 ]!
      EXACT! So the logarithmic phase shift is remarkably clean:
        Delta Psi_log(f) = (1/2) * c_log * k_obs * (k_obs ell_s)^{alpha-2} * [ D_alpha * ln(k_obs ell_s) + D_alpha_log ]
      (and note that for a constant phase offset / linear in f shift, in GW parameter estimation only the f-dependent non-linear part matters; here k_obs^{alpha-1} = f^{alpha-1} is strongly non-linear for alpha = 4, 6!).
    """
    n = power - 2  # 2 for k^4, 4 for k^6
    k_obs = 2.0 * math.pi * f_obs / c
    x = k_obs * ell_s  # dimensionless

    D_a = D_alpha_m(z, power)
    D_al = D_alpha_log_m(z, power)

    ln_x = math.log(max(x, 1e-300))

    # Fractional group velocity shift at z=0 (observed frequency)
    dvg_pow = 0.5 * (power - 1.0) * c_pow * (x ** n)
    dvg_log = 0.5 * c_log * (x ** n) * ((power - 1.0) * ln_x + 1.0)
    dvg_tot = dvg_pow + dvg_log

    # Exact propagation time delay relative to c (negative = superluminal arrival earlier)
    dt_pow = -(D_a / c) * dvg_pow
    dt_log = -(1.0 / c) * 0.5 * c_log * (x ** n) * (
        D_a * ((power - 1.0) * ln_x + 1.0) + D_al * (power - 1.0)
    )
    dt_tot = dt_pow + dt_log

    # Exact phase shift Delta Psi(f) [rad]
    dpsi_pow = 0.5 * c_pow * k_obs * (x ** n) * D_a
    dpsi_log = 0.5 * c_log * k_obs * (x ** n) * (D_a * ln_x + D_al)
    dpsi_tot = dpsi_pow + dpsi_log

    return {
        "k_obs_inv_m": k_obs,
        "x_k_ell_s": x,
        "dvg_over_c_pow": dvg_pow,
        "dvg_over_c_log": dvg_log,
        "dvg_over_c_tot": dvg_tot,
        "dt_s_pow": dt_pow,
        "dt_s_log": dt_log,
        "dt_s_tot": dt_tot,
        "dpsi_rad_pow": dpsi_pow,
        "dpsi_rad_log": dpsi_log,
        "dpsi_rad_tot": dpsi_tot,
    }


def solve_ell_s_for_dpsi(f_obs, z, dpsi_target_rad, mode="log", power=4, c_pow=C2_LW_EFF, c_log=C2_LOG):
    """
    Solve |Delta Psi(f_obs; ell_s)| = dpsi_target_rad for ell_s using bisection in log10(ell_s).
    mode in {"pow", "log", "tot"}.
    """
    def abs_dpsi(log10_ell):
        ell = 10.0 ** log10_ell
        res = gw_observables_exact(f_obs, z, ell, c_pow=c_pow, c_log=c_log, power=power)
        return abs(res[f"dpsi_rad_{mode}"])

    lo, hi = -30.0, 6.0  # 1e-30 m to 1e6 m
    # Ensure bracket (monotone for small x where |ln x| varies slowly)
    target_log = math.log10(dpsi_target_rad)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = abs_dpsi(mid)
        if val <= 0:
            lo = mid
        elif math.log10(val) < target_log:
            lo = mid
        else:
            hi = mid
    return 10.0 ** (0.5 * (lo + hi))


def solve_ell_s_for_dvg(f_obs, z, dvg_target, mode="log", power=4, c_pow=C2_LW_EFF, c_log=C2_LOG):
    """Solve |dv_g/c| = dvg_target for ell_s using bisection in log10(ell_s)."""
    def abs_dvg(log10_ell):
        ell = 10.0 ** log10_ell
        res = gw_observables_exact(f_obs, z, ell, c_pow=c_pow, c_log=c_log, power=power)
        return abs(res[f"dvg_over_c_{mode}"])

    lo, hi = -30.0, 6.0
    target_log = math.log10(dvg_target)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = abs_dvg(mid)
        if val <= 0:
            lo = mid
        elif math.log10(val) < target_log:
            lo = mid
        else:
            hi = mid
    return 10.0 ** (0.5 * (lo + hi))


def summarize_ell(ell_s_m):
    return {
        "ell_s_m": ell_s_m,
        "ell_s_km": ell_s_m / 1e3,
        "ell_s_over_L_pl": ell_s_m / L_pl_m,
        "Re_M_LW_eV": (RE_MLW_DIM * hbar_c_eV_m) / ell_s_m,
        "Abs_M_LW_eV": (ABS_MLW_DIM * hbar_c_eV_m) / ell_s_m,
    }


def main():
    detectors = [
        {
            "name": "GW170817_speed",
            "d_L_Mpc": 40.0,
            "z": 0.0098,
            "f_low_Hz": 30.0,
            "f_ref_Hz": 100.0,
            "f_high_Hz": 500.0,
            "dvg_bound": 3.0e-15,  # Abbott et al. 2017 GW170817 + GRB170817A upper bound on |v_g - c|/c
            "dpsi_sens_rad": 0.5,
        },
        {
            "name": "LIGO_O4_O5_30Msun_400Mpc",
            "d_L_Mpc": 400.0,
            "z": z_from_DL_Mpc(400.0),
            "f_low_Hz": 20.0,
            "f_ref_Hz": 150.0,
            "f_high_Hz": 300.0,
            "dvg_bound": None,
            "dpsi_sens_rad": 0.1,  # ~1/SNR for SNR~10-30 (O4/O5)
        },
        {
            "name": "ET_CE_30Msun_400Mpc",
            "d_L_Mpc": 400.0,
            "z": z_from_DL_Mpc(400.0),
            "f_low_Hz": 2.0,
            "f_ref_Hz": 150.0,
            "f_high_Hz": 300.0,
            "dvg_bound": None,
            "dpsi_sens_rad": 0.01,  # ~1/SNR for SNR~100-500 (ET/CE at 400 Mpc)
        },
        {
            "name": "LISA_1e6Msun_1Gpc",
            "d_L_Mpc": 1000.0,
            "z": z_from_DL_Mpc(1000.0),
            "f_low_Hz": 1.0e-4,
            "f_ref_Hz": 2.0e-3,
            "f_high_Hz": 1.0e-2,
            "dvg_bound": None,
            "dpsi_sens_rad": 0.001,  # ~1/SNR for SNR~1000+ (SMBH merger at 1 Gpc)
        },
    ]

    results = {"parameters": {"C2_LW_EFF": C2_LW_EFF, "C2_LOG": C2_LOG, "RE_MLW_DIM": RE_MLW_DIM, "H0": H0_km_s_Mpc, "Omega_m": Omega_m}, "bounds": {}}

    for det in detectors:
        name = det["name"]
        z = det["z"]
        f_hi = det["f_high_Hz"]
        f_ref = det["f_ref_Hz"]
        dpsi_sens = det["dpsi_sens_rad"]

        entry = {
            "d_L_Mpc": det["d_L_Mpc"],
            "z": z,
            "D_4_Gpc": D_alpha_m(z, 4) / Gpc_m,
            "D_6_Gpc": D_alpha_m(z, 6) / Gpc_m,
            "f_ref_Hz": f_ref,
            "f_high_Hz": f_hi,
            "dpsi_sens_rad": dpsi_sens,
            "power_4_k4": {},
            "power_6_k6": {},
        }

        for power, key in [(4, "power_4_k4"), (6, "power_6_k6")]:
            for mode in ["pow", "log", "tot"]:
                ell_hi = solve_ell_s_for_dpsi(f_hi, z, dpsi_sens, mode=mode, power=power)
                entry[key][f"dpsi_at_f_high_{mode}"] = summarize_ell(ell_hi)
            if det["dvg_bound"] is not None:
                for mode in ["pow", "log", "tot"]:
                    ell_vg = solve_ell_s_for_dvg(f_ref, z, det["dvg_bound"], mode=mode, power=power)
                    entry[key][f"dvg_bound_at_f_ref_{mode}"] = summarize_ell(ell_vg)

        # Also evaluate Delta Psi at the Eot-Wash Yukawa bound ell_s = 192 um and dim2 log bound ell_s = 26 um
        entry["eval_at_EW_192um_k4"] = gw_observables_exact(f_hi, z, 192e-6, power=4)
        entry["eval_at_EW_26um_k4"] = gw_observables_exact(f_hi, z, 26e-6, power=4)
        entry["eval_at_1m_k4"] = gw_observables_exact(f_hi, z, 1.0, power=4)

        results["bounds"][name] = entry

    # Save frequency curves CSV for ET/CE and LISA at benchmark ell_s = 1 m and 192 um
    with open("gw_dispersion_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["detector", "f_Hz", "ell_s_m", "power", "dvg_over_c_tot", "dt_s_tot", "dpsi_rad_pow", "dpsi_rad_log", "dpsi_rad_tot"])
        for det in detectors:
            freqs = np.geomspace(det["f_low_Hz"], det["f_high_Hz"], 40)
            for ell_m in [192e-6, 1.0, 1e3]:
                for f_hz in freqs:
                    r4 = gw_observables_exact(f_hz, det["z"], ell_m, power=4)
                    w.writerow([det["name"], f"{f_hz:.6g}", f"{ell_m:.6g}", 4, f"{r4['dvg_over_c_tot']:.6e}", f"{r4['dt_s_tot']:.6e}", f"{r4['dpsi_rad_pow']:.6e}", f"{r4['dpsi_rad_log']:.6e}", f"{r4['dpsi_rad_tot']:.6e}"])

    with open("gw_dispersion_bounds.json", "w") as f:
        json.dump(results, f, indent=2)

    print("=== GW DISPERSION BOUNDS SUMMARY (power=4: k^4 + k^4 ln k) ===")
    for name, entry in results["bounds"].items():
        b_pow = entry["power_4_k4"]["dpsi_at_f_high_pow"]
        b_log = entry["power_4_k4"]["dpsi_at_f_high_log"]
        b_tot = entry["power_4_k4"]["dpsi_at_f_high_tot"]
        print(f"  {name} (z={entry['z']:.4f}, f_hi={entry['f_high_Hz']} Hz, dPsi={entry['dpsi_sens_rad']} rad):")
        print(f"    k^4 only:      ell_s <= {b_pow['ell_s_m']:.4e} m (M_LW >= {b_pow['Re_M_LW_eV']:.4e} eV)")
        print(f"    k^4 ln k only: ell_s <= {b_log['ell_s_m']:.4e} m (M_LW >= {b_log['Re_M_LW_eV']:.4e} eV)")
        print(f"    combined:      ell_s <= {b_tot['ell_s_m']:.4e} m (M_LW >= {b_tot['Re_M_LW_eV']:.4e} eV)")
        if "dvg_bound_at_f_ref_tot" in entry["power_4_k4"]:
            vg_tot = entry["power_4_k4"]["dvg_bound_at_f_ref_tot"]
            print(f"    speed |dv_g/c|<=3e-15 (combined): ell_s <= {vg_tot['ell_s_m']:.4e} m (M_LW >= {vg_tot['Re_M_LW_eV']:.4e} eV)")
        print(f"    At Eot-Wash ell_s=192 um: |dPsi| = {abs(entry['eval_at_EW_192um_k4']['dpsi_rad_tot']):.3e} rad")

    print("\n=== GW DISPERSION BOUNDS SUMMARY (power=6: k^6 + k^6 ln k) ===")
    for name, entry in results["bounds"].items():
        b_tot = entry["power_6_k6"]["dpsi_at_f_high_tot"]
        print(f"  {name}: combined ell_s <= {b_tot['ell_s_m']:.4e} m (M_LW >= {b_tot['Re_M_LW_eV']:.4e} eV)")


if __name__ == "__main__":
    main()
