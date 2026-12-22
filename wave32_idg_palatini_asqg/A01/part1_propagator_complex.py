#!/usr/bin/env python3
"""
Wave 32 Track A1 - Part 1:
Complex-plane analysis of IDG graviton propagator Pi^{-1}(z) = z * a(z), z = k_E^2 / M_s^2.
Form factors:
  (a) Gaussian: a_G(z) = exp(z)
  (b) Degree-2 polynomial-exponential: a_P2(z) = exp(z^2)
  (c) Tomboulis/Kuzmin (degree-2 polynomial): a_TK(z) = exp(Ein(z^2)),
      where Ein(w) = gamma_E + Gamma(0, w) + ln(w) = sum_{k>=1} (-1)^{k-1} w^k / (k * k!) is entire.
Checks:
  1. Argument principle winding number W = (1/(2 pi i)) oint (f'/f) dz for f(z) = Pi^{-1}(z)
     (verifying W = 1 around z=0 and W = 0 for off-origin contours).
  2. Asymptotic |G(z)| = |1 / (z a(z))| along rays z = R * exp(i * theta) for theta in [0, 2*pi).
"""
import json
import math
import mpmath as mp

mp.mp.dps = 50


def Ein(w):
    """Entire exponential integral: gamma_E + Gamma(0, w) + ln(w) = -sum_{k>=1} (-w)^k / (k * k!)."""
    w = mp.mpc(w)
    if abs(w) < 15:
        s = mp.mpc(0)
        term = w
        k = 1
        while True:
            add = ((-1) ** (k - 1)) * term / (k * k)
            s += add
            if abs(add) < mp.mpf("1e-45") * (1 + abs(s)):
                break
            k += 1
            term = term * w / k
        return s
    # For large |w|, use Gamma(0, w) = gammainc(0, w) + principal logs.
    # For w near negative real axis, mp.ei(-w) is real and avoids branch cut ambiguity.
    if abs(mp.im(w)) < mp.mpf("1e-40") and mp.re(w) < 0:
        u = -mp.re(w)
        return mp.euler + mp.log(u) - mp.ei(u)
    return mp.euler + mp.log(w) + mp.gammainc(0, w)


def inv_prop(model, z):
    z = mp.mpc(z)
    if model == "gaussian":
        return z * mp.exp(z)
    elif model == "poly2":
        return z * mp.exp(z * z)
    elif model == "tomboulis_kuzmin_n2":
        return z * mp.exp(Ein(z * z))
    else:
        raise ValueError(model)


def log_deriv(model, z):
    """Exact logarithmic derivative f'(z)/f(z) = 1/z + d/dz ln(a(z))."""
    z = mp.mpc(z)
    if model == "gaussian":
        return 1 / z + 1
    elif model == "poly2":
        return 1 / z + 2 * z
    elif model == "tomboulis_kuzmin_n2":
        # d/dw Ein(w) = (1 - exp(-w)) / w; with w = z^2, dw/dz = 2z
        # so d/dz Ein(z^2) = 2 * (1 - exp(-z^2)) / z
        if abs(z) < mp.mpf("1e-20"):
            return 1 / z + 2 * z
        return 1 / z + 2 * (1 - mp.exp(-z * z)) / z
    else:
        raise ValueError(model)


def winding_number_circle(model, center, radius, n_quad=128):
    """Compute (1/(2 pi i)) oint (f'/f) dz along |z - center| = radius using periodic trapezoid rule."""
    center = mp.mpc(center)
    radius = mp.mpf(radius)
    total = mp.mpc(0)
    for j in range(n_quad):
        theta = 2 * mp.pi * j / n_quad
        eit = mp.exp(1j * theta)
        z = center + radius * eit
        dz_dt = 1j * radius * eit
        total += log_deriv(model, z) * dz_dt
    return total / (1j * n_quad)


def main():
    models = ["gaussian", "poly2", "tomboulis_kuzmin_n2"]
    results = {
        "precision_dps": mp.mp.dps,
        "winding_numbers": {},
        "ray_asymptotics": {},
        "essential_singularity_blowup": {},
    }

    # 1. Argument principle winding numbers
    origin_radii = [0.5, 2.0, 5.0, 10.0]
    off_origin_contours = [
        {"name": "Q1_(3+3i)_r2", "center": complex(3.0, 3.0), "radius": 2.0},
        {"name": "Q2_(-3+3i)_r2", "center": complex(-3.0, 3.0), "radius": 2.0},
        {"name": "Q3_(-3-3i)_r2", "center": complex(-3.0, -3.0), "radius": 2.0},
        {"name": "Q4_(3-3i)_r2", "center": complex(3.0, -3.0), "radius": 2.0},
        {"name": "Eucl_(5+0i)_r2", "center": complex(5.0, 0.0), "radius": 2.0},
        {"name": "Lor_(-5+0i)_r2", "center": complex(-5.0, 0.0), "radius": 2.0},
        {"name": "Imag_(0+5i)_r2", "center": complex(0.0, 5.0), "radius": 2.0},
        {"name": "Imag_(0-5i)_r2", "center": complex(0.0, -5.0), "radius": 2.0},
    ]

    for m in models:
        res_m = {"origin_centered": [], "off_origin": []}
        for r in origin_radii:
            if m == "tomboulis_kuzmin_n2" and r >= 5.0:
                with mp.workdps(120):
                    w = winding_number_circle(m, 0, r, n_quad=1024 if r == 5.0 else 2048)
            else:
                w = winding_number_circle(m, 0, r, n_quad=256 if m == "tomboulis_kuzmin_n2" else 128)
            res_m["origin_centered"].append({
                "radius": r,
                "winding_re": float(mp.re(w)),
                "winding_im": float(mp.im(w)),
                "error_from_1": float(abs(w - 1)),
            })
        for c in off_origin_contours:
            n_q = 256 if m == "tomboulis_kuzmin_n2" else 128
            w = winding_number_circle(m, c["center"], c["radius"], n_quad=n_q)
            res_m["off_origin"].append({
                "name": c["name"],
                "center": [c["center"].real, c["center"].imag],
                "radius": c["radius"],
                "winding_re": float(mp.re(w)),
                "winding_im": float(mp.im(w)),
                "error_from_0": float(abs(w)),
            })
        results["winding_numbers"][m] = res_m

    # 2. Asymptotic growth / log10|G(z)| along rays arg(z) in [0, 2*pi)
    angles_deg = [0, 30, 45, 60, 90, 120, 135, 150, 180, 225, 270, 315]
    radii = [1.0, 2.0, 5.0, 10.0, 20.0]

    for m in models:
        ray_table = {}
        for deg in angles_deg:
            theta = mp.mpf(deg) * mp.pi / 180
            entries = []
            for R in radii:
                z = R * mp.exp(1j * theta)
                inv_p = inv_prop(m, z)
                # log10|G(z)| = -log10|inv_p|
                if abs(inv_p) == 0:
                    log10_G = float("inf")
                else:
                    log10_G = float(-mp.log10(abs(inv_p)))
                entries.append({
                    "R": R,
                    "log10_abs_G": log10_G,
                    "abs_G_sci": mp.nstr(1 / abs(inv_p), 6) if (m != "tomboulis_kuzmin_n2" or deg not in (90, 270) or R <= 5) else f"10^({log10_G:.3e})",
                })
            ray_table[f"{deg}deg"] = entries
        results["ray_asymptotics"][m] = ray_table

    # 3. Quantitative blow-up summary
    results["essential_singularity_blowup"] = {
        "gaussian": {
            "decay_sector": "Re(z) > 0: arg(z) in (-pi/2, pi/2)",
            "neutral_rays": "arg(z) = +-pi/2 (|e^{-z}| = 1, |G| = 1/R)",
            "blowup_sector": "Re(z) < 0: arg(z) in (pi/2, 3*pi/2), max along Lorentzian timelike arg(z)=pi",
            "G_lorentzian_R10": mp.nstr(mp.exp(10) / 10, 6),
            "G_lorentzian_R20": mp.nstr(mp.exp(20) / 20, 6),
            "G_lorentzian_R100": mp.nstr(mp.exp(100) / 100, 6),
            "G_euclidean_R10": mp.nstr(mp.exp(-10) / 10, 6),
            "G_euclidean_R20": mp.nstr(mp.exp(-20) / 20, 6),
        },
        "poly2": {
            "decay_sector": "cos(2*theta) > 0: arg(z) in (-pi/4, pi/4) U (3*pi/4, 5*pi/4) (covers BOTH Eucl & Lor axes)",
            "neutral_rays": "arg(z) = pi/4, 3*pi/4, 5*pi/4, 7*pi/4",
            "blowup_sector": "cos(2*theta) < 0: arg(z) in (pi/4, 3*pi/4) U (5*pi/4, 7*pi/4), max along imag axis",
            "G_imag_R5": mp.nstr(mp.exp(25) / 5, 6),
            "G_imag_R10": mp.nstr(mp.exp(100) / 10, 6),
            "G_eucl_or_lor_R10": mp.nstr(mp.exp(-100) / 10, 6),
        },
        "tomboulis_kuzmin_n2": {
            "decay_sector": "Real axes arg(z)=0, pi: |G(+-R)| ~ exp(-gamma_E) / R^3 (polynomial UV damping!)",
            "blowup_sector": "Imaginary axis arg(z)=+-pi/2: Ein(-R^2) ~ ln(R^2) + gamma_E - Ei(R^2), doubly-exponential blow-up!",
            "log10_G_imag_R5": float(-mp.log10(abs(inv_prop("tomboulis_kuzmin_n2", 5j)))),
            "log10_G_imag_R10": float(-mp.log10(abs(inv_prop("tomboulis_kuzmin_n2", 10j)))),
            "G_eucl_or_lor_R10": mp.nstr(1 / abs(inv_prop("tomboulis_kuzmin_n2", 10)), 6),
            "G_eucl_or_lor_R20": mp.nstr(1 / abs(inv_prop("tomboulis_kuzmin_n2", 20)), 6),
        },
    }

    with open("part1_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("=== PART 1 SUMMARY ===")
    for m in models:
        max_err1 = max(x["error_from_1"] for x in results["winding_numbers"][m]["origin_centered"])
        max_err0 = max(x["error_from_0"] for x in results["winding_numbers"][m]["off_origin"])
        print(f"Model: {m:22s} | max |W-1| (origin) = {max_err1:.3e} | max |W-0| (off-origin) = {max_err0:.3e}")
    print("\nKey log10|G(z)| at R=10:")
    print(f"{'theta':>6s} | {'gaussian':>12s} | {'poly2':>12s} | {'tomboulis_kuzmin_n2':>20s}")
    for deg in [0, 30, 45, 60, 90, 120, 135, 150, 180]:
        key = f"{deg}deg"
        g_val = results["ray_asymptotics"]["gaussian"][key][3]["log10_abs_G"]
        p_val = results["ray_asymptotics"]["poly2"][key][3]["log10_abs_G"]
        t_val = results["ray_asymptotics"]["tomboulis_kuzmin_n2"][key][3]["log10_abs_G"]
        print(f"{deg:5d}° | {g_val:12.4f} | {p_val:12.4f} | {t_val:20.4e}")


if __name__ == "__main__":
    main()
