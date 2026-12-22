#!/usr/bin/env python3
"""
Wave 28 Track A9 — Observable 2: Lorentz-Invariant Causal-Set Swerves (Momentum Diffusion)
Dowker, Henson & Sorkin (2004, gr-qc/0311055)
Kaloper & Mattingly (2006, Phys. Rev. D 74, 106001)
Philpott, Dowker & Sorkin (2009, arXiv:0810.5591)

Massive particle diffusion on the mass shell H^3:
  d rho / d tau = k_swerve * nabla^2_{H^3} rho
  (where k_swerve has units of [proper_time^{-1}] = [GeV], OR equivalently
   k_DHS = k_swerve * m^2 has units [GeV^3] for dp^2/dtau ~ 6 k_DHS)

In the lab/cosmic frame (d tau = (m/E) dt):
  d<E>/dt = 3 * k_swerve * m = 3 * k_DHS / m   (CONSTANT heating rate!)
  Var(Delta p_perp) / t = 2 * k_swerve * m * E = 2 * k_DHS * (E / m)

Massless photon diffusion on the future lightcone (Philpott et al. 2009):
  d rho / d lambda = k_gamma * d/d(omega) (omega^3 d rho / d omega)
  (where d lambda = dt / omega, so fractional distortion ~ k_gamma * t)
  Leads to CMB blackbody distortion: y ~ (k_gamma * t_0)  (exact relation below)
"""
import json
import math
import csv

# Unit conversions (natural units hbar = c = k_B = 1)
EV_TO_GEV = 1e-9
GEV_TO_S_INV = 1.519267e24          # 1 GeV = 1.519e24 s^-1
S_TO_GEV_INV = GEV_TO_S_INV         # 1 s = 1.519e24 GeV^-1
MPC_TO_S = 1.02927e14               # 1 Mpc / c in seconds
GPC_TO_S = 1e3 * MPC_TO_S
M_PLANCK_GEV = 1.2209e19            # full Planck mass
M_PL_RED_GEV = 2.435e18             # reduced Planck mass
K_B_EV_PER_K = 8.617333e-5          # eV / K

# Particle masses (GeV)
M_PROTON = 0.938272                 # GeV
M_ELECTRON = 5.109989e-4            # GeV
M_NEUTRINO = 5.0e-11                # GeV (0.05 eV normal hierarchy scale)
M_HYDROGEN = M_PROTON + M_ELECTRON

# Cosmic times
T_UNIVERSE_S = 4.35e17              # 13.8 Gyr in seconds
T_REC_TO_NOW_S = T_UNIVERSE_S       # dominant weight at late times; also compute z=1100 integral

# Natural causal-set Planck scales
# Case A: k_swerve ~ m_P (un-suppressed random walk per Planck proper time)
# Case B: k_DHS ~ m^2 * (m/m_P)^2 => k_swerve ~ m^2 / m_P (1-power Planck suppressed)
# Case C: k_DHS ~ m^4 / m_P => k_swerve ~ m^2 / m_P (same for dim-5)
K_SWERVE_PLANCK_UNSUP = M_PLANCK_GEV
K_SWERVE_P_1SUP = M_PROTON**2 / M_PLANCK_GEV
K_SWERVE_NU_1SUP = M_NEUTRINO**2 / M_PLANCK_GEV


def bound_from_heating(name, mass_gev, delta_E_ev, time_s, notes):
    """d<E>/dt = 3 * k_swerve * m  =>  k_swerve < delta_E / (3 * m * time)"""
    dE_gev = delta_E_ev * EV_TO_GEV
    dt_gev_inv = time_s * S_TO_GEV_INV
    k_swerve_max = dE_gev / (3.0 * mass_gev * dt_gev_inv)   # GeV
    k_DHS_max = k_swerve_max * mass_gev**2                  # GeV^3
    # Dimensionless ratio to Planck expectation k_swerve_max / m_P
    # and to 1-power Planck-suppressed m^2 / m_P
    ratio_to_mP = k_swerve_max / M_PLANCK_GEV
    ratio_to_m2_mP = k_swerve_max / (mass_gev**2 / M_PLANCK_GEV)
    return {
        "channel": name,
        "species": "massive",
        "mass_GeV": mass_gev,
        "k_swerve_max_GeV": k_swerve_max,
        "k_DHS_max_GeV3": k_DHS_max,
        "log10_k_swerve_GeV": round(math.log10(k_swerve_max), 2),
        "log10_k_DHS_GeV3": round(math.log10(k_DHS_max), 2),
        "log10_ratio_to_mP": round(math.log10(ratio_to_mP), 2),
        "log10_ratio_to_m2_over_mP": round(math.log10(ratio_to_m2_mP), 2),
        "notes": notes,
    }


def bound_from_uhecr_energy_or_angle(name, mass_gev, E_gev, dist_mpc, frac_dE_max, theta_rms_rad, notes):
    """
    For ultrarelativistic particle:
      Mean energy shift: delta_E / E = 3 * k_swerve * (m / E) * t  < frac_dE_max
      Angular diffusion: theta_rms^2 = 2 * k_swerve * (m / E) * t  < theta_rms_rad^2
    Note: for transverse momentum diffusion dp_perp^2 = 2 k_DHS (E/m) t,
      theta_rms^2 = dp_perp^2 / E^2 = 2 k_DHS t / (m E) = 2 k_swerve (m / E) t!
    Both give the same scaling: k_swerve < (E / m) / t * O(delta).
    """
    dt_gev_inv = dist_mpc * MPC_TO_S * S_TO_GEV_INV
    k_from_dE = frac_dE_max * (E_gev / mass_gev) / (3.0 * dt_gev_inv)
    k_from_angle = (theta_rms_rad**2) * (E_gev / mass_gev) / (2.0 * dt_gev_inv)
    k_swerve_max = min(k_from_dE, k_from_angle)
    k_DHS_max = k_swerve_max * mass_gev**2
    return {
        "channel": name,
        "species": "ultrarelativistic",
        "mass_GeV": mass_gev,
        "k_swerve_max_GeV": k_swerve_max,
        "k_DHS_max_GeV3": k_DHS_max,
        "log10_k_swerve_GeV": round(math.log10(k_swerve_max), 2),
        "log10_k_DHS_GeV3": round(math.log10(k_DHS_max), 2),
        "log10_ratio_to_mP": round(math.log10(k_swerve_max / M_PLANCK_GEV), 2),
        "log10_ratio_to_m2_over_mP": round(math.log10(k_swerve_max / (mass_gev**2 / M_PLANCK_GEV)), 2),
        "notes": notes + f" (angle: {k_from_angle:.2e} GeV, dE: {k_from_dE:.2e} GeV)",
    }


def bound_from_cmb_photon_diffusion(name, y_max, notes):
    """
    Philpott, Dowker & Sorkin (2009, arXiv:0810.5591) massless diffusion:
      In the CMB frame, d_t n = k_gamma * (1/omega^2) d/d(omega) (omega^4 d n/d omega)
      Using dimensionless parameter y_swerve = k_gamma * t_eff (where k_gamma has units [GeV^0]?
      In affine parameter d lambda = dt / omega, [k_gamma] = [omega^2 / t] = [GeV^3]? Wait:
      Let's be exact: for a Planck spectrum n = 1/(e^x - 1), x = omega / T,
      d/dx(x^4 dn/dx) / x^2 generates a Kompaneets-like y-distortion with
        y_eff ~ k_gamma * T_0 * t_0  (since [k_gamma] = [energy / time] = [GeV^2]).
      Actually check the Philpott et al. (2009) Eq. (5.5):
        partial_t f = k_gamma * (1/p^2) partial_p (p^3 partial_p f)  =>  [k_gamma] = [GeV^2]!
        Then dimensionless distortion parameter kappa_CMB = k_gamma * int_{t_rec}^{t_0} dt / T(t)
        ~ (k_gamma / T_0) * (2/5) * t_0  (actually T(z) = T_0(1+z), so int dt/(T_0(1+z)) ~ t_0 / T_0 * O(0.5))!
      Check: with y_max = 1.5e-5 (COBE/FIRAS),
        k_gamma_max ~ y_max * T_0 / (0.5 * t_0)  [GeV^2]
        And compare to natural Planckian k_gamma_nat ~ m_P^2? Or in units of k_gamma / T_CMB: [GeV].
    """
    T0_gev = 2.7255 * K_B_EV_PER_K * EV_TO_GEV   # 2.348e-13 GeV
    # Exact redshift integral int_{0}^{1100} dz / ((1+z)^2 H(z))
    # In MD: H(z) = H0 sqrt(Om_m) (1+z)^{3/2}, so int_0^{1100} dz / (1+z)^{7/2} = (2/5)*(1 - 1101^-2.5) ~ 0.40
    # H0 = 67.36 km/s/Mpc = 2.183e-18 s^-1
    H0_s_inv = 67.36 / 3.08567758e19
    om_m = 0.3153
    t_eff_s = (2.0 / 5.0) / (H0_s_inv * math.sqrt(om_m))
    t_eff_gev_inv = t_eff_s * S_TO_GEV_INV
    # Kompaneets y-distortion equivalence: delta(p^2) / p^2 ~ 2 * k_gamma * t_eff / T_0 < y_max
    k_gamma_max_gev2 = y_max * T0_gev / (2.0 * t_eff_gev_inv)  # GeV^2
    # Also express dimensionless k_gamma / M_Pl^2
    # Note: in Philpott et al. 2009 they also check a frequency-independent diffusion coefficient D_p = k_gamma_p [GeV^3]:
    # partial_t f = k_gamma_p / p^2 partial_p(p^2 partial_p f) -> y ~ k_gamma_p * t_0 / T_0^2
    k_gamma_p_max_gev3 = y_max * (T0_gev**2) / t_eff_gev_inv
    return {
        "channel": name,
        "species": "photon",
        "mass_GeV": 0.0,
        "k_gamma_max_GeV2": k_gamma_max_gev2,
        "k_gamma_p_max_GeV3": k_gamma_p_max_gev3,
        "log10_k_gamma_GeV2": round(math.log10(k_gamma_max_gev2), 2),
        "log10_k_gamma_p_GeV3": round(math.log10(k_gamma_p_max_gev3), 2),
        "log10_ratio_k_gamma_to_mP2": round(math.log10(k_gamma_max_gev2 / M_PLANCK_GEV**2), 2),
        "notes": notes,
    }


def main():
    massive_bounds = [
        # Kaloper & Mattingly (2006) style cold hydrogen gas heating (e.g. liquid He / cold H2 / lab)
        bound_from_heating(
            "Cold H2 / lab gas (T=10 K, 1 yr)",
            M_HYDROGEN, 10.0 * K_B_EV_PER_K, 3.156e7,
            "Heating rate < k_B T / t_obs"
        ),
        bound_from_heating(
            "ISM cold neutral gas (T=100 K, 10 Myr)",
            M_HYDROGEN, 100.0 * K_B_EV_PER_K, 3.156e14,
            "Kaloper & Mattingly (2006) HI cloud heating bound"
        ),
        bound_from_heating(
            "Cold neutron / proton trap (T=1 mK, 1000 s)",
            M_PROTON, 1e-3 * K_B_EV_PER_K, 1e3,
            "Ultracold nucleon heating bound"
        ),
        # Pierre Auger UHECR protons (E = 10^20 eV = 10^11 GeV, L = 100 Mpc)
        bound_from_uhecr_energy_or_angle(
            "Pierre Auger UHECR p (10^20 eV, 100 Mpc)",
            M_PROTON, 1e11, 100.0, 0.1, math.radians(1.0),
            "Extragalactic UHECR energy/pointing conservation"
        ),
        # IceCube PeV astrophysical neutrinos (E = 1 PeV = 1e6 GeV, m = 0.05 eV, L = 1 Gpc)
        bound_from_uhecr_energy_or_angle(
            "IceCube PeV nu (1 PeV, m=0.05 eV, 1 Gpc)",
            M_NEUTRINO, 1e6, 1000.0, 0.1, math.radians(1.0),
            "TXS 0506+056 / NGC 1068 pointing & spectrum"
        ),
        # IceCube PeV neutrino if m = 0.05 eV, universal proton-like k_DHS (same k_DHS for all species)
        bound_from_heating(
            "White dwarf / NS cooling (T~10^7 K, 1 Gyr)",
            M_PROTON, 1e7 * K_B_EV_PER_K, 3.156e16,
            "Compact object thermalization ceiling"
        ),
    ]

    photon_bounds = [
        bound_from_cmb_photon_diffusion(
            "COBE/FIRAS CMB |y| < 1.5e-5", 1.5e-5,
            "Current best absolute CMB blackbody distortion bound"
        ),
        bound_from_cmb_photon_diffusion(
            "PIXIE-class forecast |y| < 1e-8", 1.0e-8,
            "Future CMB spectral-distortion sensitivity (2035+)"
        ),
    ]

    print("=== MASSIVE PARTICLE SWERVES BOUNDS (d rho/d tau = k_swerve nabla^2_{H^3} rho) ===")
    for b in massive_bounds:
        print(
            f"{b['channel']:42s} | k_swerve < 10^{b['log10_k_swerve_GeV']:6.2f} GeV "
            f"| k_DHS < 10^{b['log10_k_DHS_GeV3']:6.2f} GeV^3 "
            f"| vs m_P: 10^{b['log10_ratio_to_mP']:6.2f} "
            f"| vs m^2/m_P: 10^{b['log10_ratio_to_m2_over_mP']:6.2f}"
        )

    print("\n=== PHOTON (MASSLESS) SWERVES BOUNDS (CMB Blackbody) ===")
    for b in photon_bounds:
        print(
            f"{b['channel']:42s} | k_gamma < 10^{b['log10_k_gamma_GeV2']:6.2f} GeV^2 "
            f"| k_gamma_p < 10^{b['log10_k_gamma_p_GeV3']:6.2f} GeV^3 "
            f"| vs m_P^2: 10^{b['log10_ratio_k_gamma_to_mP2']:6.2f}"
        )

    # Check if there is any window between m^2/m_P and current bounds!
    print("\n=== NATURALNESS GAP CHECK ===")
    print(f"Proton m_p^2 / m_P = {K_SWERVE_P_1SUP:.3e} GeV  (log10 = {math.log10(K_SWERVE_P_1SUP):.2f})")
    print(f"Neutrino m_nu^2 / m_P = {K_SWERVE_NU_1SUP:.3e} GeV (log10 = {math.log10(K_SWERVE_NU_1SUP):.2f})")
    tightest_p = min((b for b in massive_bounds if b["mass_GeV"] == M_PROTON or b["mass_GeV"] == M_HYDROGEN),
                     key=lambda x: x["k_swerve_max_GeV"])
    print(f"Tightest proton/H bound: {tightest_p['channel']} -> k_swerve < {tightest_p['k_swerve_max_GeV']:.3e} GeV")
    print(f"Exclusion below m_p^2/m_P: 10^{tightest_p['log10_ratio_to_m2_over_mP']:.2f} (RULED OUT BY ~{abs(tightest_p['log10_ratio_to_m2_over_mP']):.1f} orders of magnitude!)")
    print(f"Exclusion below m_P:       10^{tightest_p['log10_ratio_to_mP']:.2f}")

    out_dir = "/working_dir/c_2f4c7ac2c98493b2"
    with open(f"{out_dir}/swerves_bounds.json", "w") as f:
        json.dump({
            "massive_bounds": massive_bounds,
            "photon_bounds": photon_bounds,
            "natural_scales": {
                "m_P_GeV": M_PLANCK_GEV,
                "m_p2_over_mP_GeV": K_SWERVE_P_1SUP,
                "m_nu2_over_mP_GeV": K_SWERVE_NU_1SUP,
            }
        }, f, indent=2)

    with open(f"{out_dir}/swerves_massive_bounds.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(massive_bounds[0].keys()))
        writer.writeheader()
        writer.writerows(massive_bounds)
    print(f"\nSaved JSON and CSV to {out_dir}/swerves_*")


if __name__ == "__main__":
    main()
