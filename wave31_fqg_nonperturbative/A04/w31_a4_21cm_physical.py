#!/usr/bin/env python3
"""
Exact physical correction for 21cm dark-ages tidal shear / lensing quadrupole:
Restrict the external tensor mode k1 <= k1_max (0.02, 0.05, 0.1 Mpc^-1) while
allowing the short scalar modes k2, k3 up to k_max = 1, 3, 10 Mpc^-1.
"""
import json
import math
import numpy as np
from w31_a4_tensor_ng import fqg_params, I_maldacena_analytic, I_C2_tss_shape, A_S

V_21CM_FULL = 2.58e12  # Mpc^3 (z = 30 to 100)
K_MIN = 0.005          # Mpc^-1

def fisher_21cm_tidal_shear(xi_F, k1_max, k_max, f_sky=0.7, efficiency=1.0):
    p = fqg_params(xi_F)
    c_C2 = 3.0
    amp_sq = (c_C2 * p["H_over_mchi_sq"])**2

    # Gauss-Legendre over x1 = k1/k_max in [K_MIN/k_max, k1_max/k_max], x3 in [K_MIN/k_max, 1], mu in [-1, 1]
    x1_min = K_MIN / k_max
    x1_max = min(k1_max / k_max, 1.0)
    x3_min = K_MIN / k_max

    lx1, wx1 = np.polynomial.legendre.leggauss(48)
    lx1_vals = 0.5 * (np.log(x1_max) - np.log(x1_min)) * lx1 + 0.5 * (np.log(x1_max) + np.log(x1_min))
    w_lx1 = 0.5 * (np.log(x1_max) - np.log(x1_min)) * wx1
    x1_vals = np.exp(lx1_vals)

    x3_gl, wx3_gl = np.polynomial.legendre.leggauss(32)
    x3_vals = 0.5 * (1.0 - x3_min) * x3_gl + 0.5 * (1.0 + x3_min)
    w_x3 = 0.5 * (1.0 - x3_min) * wx3_gl

    mu_vals, w_mu = np.polynomial.legendre.leggauss(24)

    I_gr_tot = 0.0
    I_c2_tot = 0.0
    for ix1, x1 in enumerate(x1_vals):
        w1 = w_lx1[ix1]
        for ix3, x3 in enumerate(x3_vals):
            w3 = w_x3[ix3] * x3**2
            for imu, mu in enumerate(mu_vals):
                x2 = math.sqrt(max(x1**2 + x3**2 + 2.0 * x1 * x3 * mu, 1e-30))
                if x2 > 1.0 or x2 < x3_min:
                    continue
                sin2 = 1.0 - mu**2
                I_gr = I_maldacena_analytic(x1, x2, x3)
                I_c2 = I_C2_tss_shape(x1, x2, x3)
                geom = (x2 / x3) * (sin2**2)
                common = w1 * w3 * w_mu[imu] * geom
                I_gr_tot += common * (I_gr / x3)**2
                I_c2_tot += common * (I_c2 / x3)**2

    pref = (p["r"] * A_S) / (8.0 * np.pi**2) * f_sky * efficiency * V_21CM_FULL * (k_max**3)
    F_gr = pref * I_gr_tot
    F_c2 = pref * amp_sq * I_c2_tot
    return {
        "k1_max": k1_max,
        "k_max": k_max,
        "F_GR": float(F_gr),
        "SNR_GR": float(math.sqrt(F_gr)),
        "F_delta_FQG": float(F_c2),
        "SNR_delta_FQG": float(math.sqrt(F_c2)),
        "C2_over_GR": float(F_c2 / F_gr) if F_gr > 0 else 0.0,
    }

def main():
    print("=" * 80)
    print("PHYSICAL 21cm DARK AGES TIDAL SHEAR / LENSING QUADRUPOLE CHECK")
    print("With realistic tensor-mode cutoff k1_max in [0.02, 0.05, 0.1] Mpc^-1")
    print("=" * 80)
    results = []
    for xi_F in [0.71, 0.85, 1.0]:
        print(f"\n--- xi_F = {xi_F:.2f} ---")
        for k1_max in [0.05, 0.1]:
            for k_max in [1.0, 3.0, 10.0]:
                res = fisher_21cm_tidal_shear(xi_F, k1_max, k_max)
                res["xi_F"] = xi_F
                results.append(res)
                print(
                    f"  k1_max={k1_max:4.2f}, k_max={k_max:4.1f} Mpc^-1 | "
                    f"SNR(GR)={res['SNR_GR']:.3e} | SNR(d_tss_FQG)={res['SNR_delta_FQG']:.3e} | "
                    f"C2/GR={res['C2_over_GR']:.3e}"
                )
    out = "/working_dir/c_c40db8a9819a2d76/w31_a4_21cm_physical.json"
    with open(out, "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nSaved {out}")

if __name__ == "__main__":
    main()
