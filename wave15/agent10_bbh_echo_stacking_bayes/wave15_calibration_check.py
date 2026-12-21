import numpy as np
from scipy import integrate

def kerr_params(a_star):
    """Return dimensionless r+, Omega_H, T_H, omega_R, omega_I, Q for l=m=2, n=0 Kerr BH (M=1)."""
    a = np.clip(a_star, 0.0, 0.9999)
    sq = np.sqrt(1.0 - a**2)
    r_plus = 1.0 + sq
    Omega_H = a / (2.0 * r_plus)
    T_H = sq / (4.0 * np.pi * r_plus)
    # Berti, Cardoso, Starinets (2009) Table VIII for (l=2, m=2, n=0)
    f1, f2, f3 = 1.5251, -1.1568, 0.1292
    q1, q2, q3 = 0.7000, 1.4187, -0.4990
    omega_R = f1 + f2 * (1.0 - a)**f3
    Q = q1 + q2 * (1.0 - a)**q3
    omega_I = omega_R / (2.0 * Q)
    return r_plus, Omega_H, T_H, omega_R, omega_I, Q

def boltzmann_R(omega, a_star, m=2):
    _, Omega_H, T_H, _, _, _ = kerr_params(a_star)
    return np.exp(-np.abs(omega - m * Omega_H) / (2.0 * T_H))

def effective_R_rms(a_star, m=2):
    """RMS reflectivity weighted by Lorentzian ringdown power spectrum |h_220(w)|^2."""
    _, Omega_H, T_H, wR, wI, _ = kerr_params(a_star)
    def num(w):
        lor = 1.0 / ((w - wR)**2 + wI**2)
        return (boltzmann_R(w, a_star, m)**2) * lor
    def den(w):
        return 1.0 / ((w - wR)**2 + wI**2)
    lo = max(0.0, wR - 15.0 * wI)
    hi = wR + 15.0 * wI
    n_val, _ = integrate.quad(num, lo, hi, limit=200)
    d_val, _ = integrate.quad(den, lo, hi, limit=200)
    return np.sqrt(n_val / d_val)

print(f"{'a*':>6} {'2*Om_H':>8} {'w_220':>8} {'T_H':>8} {'R_mono':>10} {'R_rms':>10} {'ratio_rms/0':>12}")
r0_mono = boltzmann_R(kerr_params(0.0)[3], 0.0)
r0_rms = effective_R_rms(0.0)
for a in [0.0, 0.3, 0.5, 0.68, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99]:
    _, OmH, TH, wR, wI, Q = kerr_params(a)
    rm = boltzmann_R(wR, a)
    rr = effective_R_rms(a)
    print(f"{a:6.2f} {2*OmH:8.4f} {wR:8.4f} {TH:8.4f} {rm:10.5f} {rr:10.5f} {rr/r0_rms:12.3f}")

print("\nMonochromatic R(0.90)/R(0.00) =", boltzmann_R(kerr_params(0.90)[3], 0.90) / r0_mono)
print("Wave 14 target (5/0.197)/0.994 =", (5.0 / 0.197) / 0.994)
print("ET+CE implied single-event base SNR_0 (R=1, no damping) from a*=0.90:", (5.0 / 0.197) / effective_R_rms(0.90))
print("LISA implied single-event base SNR_0 (R=1, no damping) from a*=0.90:", (5.0 / 0.030) / effective_R_rms(0.90))
