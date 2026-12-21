import json
import math
import re
from pathlib import Path

TEX_PATH = Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/output/quantum_gravity_icsf_htn_v11.tex")
text = TEX_PATH.read_text(encoding="utf-8")
lines = text.splitlines()

print(f"Loaded {TEX_PATH.name}: {len(lines)} lines, {len(text)} bytes")

# ---------------------------------------------------------------------------
# 1. Exact regex scan of all target tokens across quantum_gravity_icsf_htn_v11.tex
# ---------------------------------------------------------------------------
patterns = {
    "M_P": r"M_\{?P\}?",
    "m_P": r"m_\{?P\}?",
    "M_inf": r"M_\{?(?:\\rm\s*|\\mathrm\{)?inf\}?",
    "M_f": r"M_\{?f\}?",
    "l_P": r"(?:\\ell|l)_\{?P\}?",
    "Delta_t_echo": r"\\Delta\s*t_\{?(?:\\rm\s*|\\mathrm\{)?echo\}?",
    "delta_r": r"\\delta\s*_?\s*r\b",
    "chi2_dof": r"\\chi\^2\s*/\s*(?:\\mathrm\{|\\rm\s*)?dof\}?",
    "dof_any": r"\bdof\b",
    "k_eff": r"k_\{?(?:\\rm\s*|\\mathrm\{)?eff\}?",
    "alpha_R": r"\\alpha_\{?R\}?",
    "8pi": r"8\\pi",
    "25_1": r"25\.1",
    "2_02": r"2\.02",
    "9_86": r"9\.86",
    "1_3e5": r"1\.3\\times\s*10\^\{-5\}",
}

scan_results = {}
for name, pat in patterns.items():
    matches = []
    for idx, line in enumerate(lines, start=1):
        for m in re.finditer(pat, line):
            start = max(0, m.start() - 35)
            end = min(len(line), m.end() + 35)
            matches.append({
                "line": idx,
                "match": m.group(0),
                "context": line[start:end].strip(),
            })
    scan_results[name] = {
        "count": len(matches),
        "lines": sorted(set(x["line"] for x in matches)),
        "occurrences": matches,
    }
    print(f"  {name:14s}: {len(matches):2d} occurrences on lines {scan_results[name]['lines']}")

# Also check version/agent-count carryover inconsistencies
meta_patterns = {
    "v10_mentions": r"\bv10\b",
    "v11_mentions": r"\bv11\b",
    "193_agents": r"193",
    "190_193": r"190/193",
    "203_agents": r"203",
    "200_203": r"200/203",
    "W24_A10": r"W24-A10",
}
meta_results = {}
print("\nVersion / metadata consistency scan:")
for name, pat in meta_patterns.items():
    hits = [i for i, l in enumerate(lines, 1) if re.search(pat, l)]
    meta_results[name] = hits
    print(f"  {name:14s}: lines {hits}")

# ---------------------------------------------------------------------------
# 2. Numerical verification: Planck units & Starobinsky inflation
# ---------------------------------------------------------------------------
hbar = 1.054571817e-34       # J*s
c = 2.99792458e8             # m/s
G = 6.67430e-11              # m^3/(kg*s^2)
eV = 1.602176634e-19         # J
M_sun = 1.98840987e30        # kg (IAU nominal solar mass)

M_P_kg = math.sqrt(hbar * c / G)
m_P_kg = M_P_kg / math.sqrt(8.0 * math.pi)
l_P_m = math.sqrt(hbar * G / c**3)
t_P_s = math.sqrt(hbar * G / c**5)

M_P_GeV = (M_P_kg * c**2) / (eV * 1e9)
m_P_GeV = (m_P_kg * c**2) / (eV * 1e9)
sqrt_8pi = math.sqrt(8.0 * math.pi)
eight_pi = 8.0 * math.pi

print("\n=== Planck Unit Conversions ===")
print(f"M_P = {M_P_kg:.6e} kg = {M_P_GeV:.6e} GeV")
print(f"m_P = M_P/sqrt(8*pi) = {m_P_kg:.6e} kg = {m_P_GeV:.6e} GeV")
print(f"sqrt(8*pi) = {sqrt_8pi:.6f},  8*pi = {eight_pi:.6f}")
print(f"l_P = {l_P_m:.6e} m,  t_P = {t_P_s:.6e} s")

# Starobinsky R^2 inflation:
# S = int d^4x sqrt(-g) [ (m_P^2 / 2) R + (m_P^2 / (12 M_inf^2)) R^2 ]
#   = int d^4x sqrt(-g) [ (m_P^2 / 2) (R + R^2 / (6 M_inf^2)) ]
#   = int d^4x sqrt(-g) [ (m_P^2 / 2) R + (alpha_R / 2) R^2 ]  with alpha_R = m_P^2 / (6 M_inf^2)
# Note: Some authors define S = int d^4x sqrt(-g) [ (m_P^2/2) R + alpha_R_alt R^2 ] => alpha_R_alt = m_P^2/(12 M_inf^2) = 4.93e8.
M_inf_over_mP = 1.3e-5
N_star = 55.0

# Leading slow-roll formula: A_s = (N_*^2 / (24 pi^2)) * (M_inf / m_P)^2
A_s_correct = (N_star**2 / (24.0 * math.pi**2)) * (M_inf_over_mP)**2
# Error if M_inf = 1.3e-5 M_P is mistakenly plugged into the m_P formula:
A_s_wrong = (N_star**2 / (24.0 * math.pi**2)) * (M_inf_over_mP * sqrt_8pi)**2
ratio_As = A_s_wrong / A_s_correct

# Exact M_inf / m_P for Planck 2018 A_s = 2.10e-9 at N_* = 50, 55, 60
A_s_planck = 2.10e-9
M_inf_exact = {}
for N in [50, 55, 60]:
    r_mP = math.sqrt(A_s_planck * 24.0 * math.pi**2) / N
    r_MP = r_mP / sqrt_8pi
    alpha_R_6 = 1.0 / (6.0 * r_mP**2)      # coeff of (1/2) R^2 in m_P^2/2 (R + R^2/(6 M^2))
    alpha_R_12 = 1.0 / (12.0 * r_mP**2)    # coeff of R^2 directly
    ns = 1.0 - 2.0 / N
    r_tensor = 12.0 / N**2
    M_inf_exact[N] = {
        "M_inf_over_mP": r_mP,
        "M_inf_over_MP": r_MP,
        "M_inf_GeV": r_mP * m_P_GeV,
        "alpha_R_mP2_over_6M2": alpha_R_6,
        "alpha_R_mP2_over_12M2": alpha_R_12,
        "n_s": ns,
        "r": r_tensor,
    }

alpha_R_from_1p3e5 = 1.0 / (6.0 * M_inf_over_mP**2)
alpha_R_from_1p3e5_alt = 1.0 / (12.0 * M_inf_over_mP**2)
M_f_in_mP = sqrt_8pi  # 1 M_P = sqrt(8 pi) m_P

print("\n=== Starobinsky Inflation Verification ===")
print(f"For M_inf = 1.3e-5 m_P, N_* = 55:")
print(f"  A_s (correct, m_P)      = {A_s_correct:.4e} (Planck 2018: 2.10e-9)")
print(f"  A_s (wrong, using M_P)  = {A_s_wrong:.4e}")
print(f"  Ratio A_s_wrong/correct = {ratio_As:.4f} (= 8*pi = {eight_pi:.4f})")
print(f"  alpha_R = m_P^2/(6 M_inf^2)  = {alpha_R_from_1p3e5:.4e}")
print(f"  alpha_R_alt = m_P^2/(12 M^2) = {alpha_R_from_1p3e5_alt:.4e}")
print(f"  M_inf / M_f (M_f = 1 M_P)    = {M_inf_over_mP / M_f_in_mP:.4e}")
print(f"  (M_inf / M_f)^2              = {(M_inf_over_mP / M_f_in_mP)**2:.4e}")
print(f"  M_inf in GeV                 = {M_inf_over_mP * m_P_GeV:.4e} GeV")
for N, d in M_inf_exact.items():
    print(f"  N_*={N}: M_inf={d['M_inf_over_mP']:.4e} m_P = {d['M_inf_over_MP']:.4e} M_P, "
          f"alpha_R(1/6)={d['alpha_R_mP2_over_6M2']:.4e}, n_s={d['n_s']:.4f}, r={d['r']:.4f}")

# ---------------------------------------------------------------------------
# 3. Numerical verification: Proper-distance echo wall regularization
# ---------------------------------------------------------------------------
print("\n=== Black Hole Echo Delay (Proper-Distance vs Coordinate-Offset) ===")
echo_table = []
for M_sol in [30.0, 60.0]:
    M_kg = M_sol * M_sun
    t_G = G * M_kg / c**3          # G M / c^3 in seconds
    r_g = G * M_kg / c**2          # G M / c^2 in meters
    r_s = 2.0 * r_g                # 2 G M / c^2 in meters
    delta_r_proper_schw = l_P_m**2 / (4.0 * r_s)
    ln_coord_schw = math.log(r_s / l_P_m)
    ln_proper_schw = math.log(r_s / delta_r_proper_schw)
    ratio_schw = ln_proper_schw / ln_coord_schw

    print(f"\nBH Mass = {M_sol:.0f} M_sun: r_s = {r_s:.3e} m, G M/c^3 = {t_G*1e3:.4f} ms")
    print(f"  delta_r (proper, Schwarzschild) = l_P^2 / (4 r_s) = {delta_r_proper_schw:.4e} m")
    print(f"  ln(r_s / l_P)              = {ln_coord_schw:.4f}")
    print(f"  ln(r_s / delta_r_proper)   = {ln_proper_schw:.4f}  (= 2 ln(r_s/l_P) + ln 4)")
    print(f"  ratio (proper / coord)     = {ratio_schw:.5f}")

    for a_star in [0.0, 0.68, 0.70, 0.90, 0.98, 0.99]:
        sq = math.sqrt(1.0 - a_star**2)
        prefac_s = 2.0 * t_G * (1.0 + 1.0 / sq)  # (2GM/c^3)*(1 + 1/sqrt(1-a^2))
        r_plus = r_g * (1.0 + sq)
        # Equatorial Kerr proper distance Delta s = int_{r_+}^{r_++delta_r} sqrt(r^2/Delta) dr
        # Near r_+: Delta ≈ (r - r_+)(r_+ - r_-) = 2 r_g sqrt(1-a^2) (r - r_+)
        # => Delta s ≈ 2 r_+ sqrt(delta_r / (2 r_g sqrt(1-a^2)))
        # Setting Delta s = l_P gives:
        # delta_r_Kerr = l_P^2 * (2 r_g sqrt(1-a^2)) / (4 r_+^2) = l_P^2 * sqrt(1-a^2) / (2 r_g (1+sqrt(1-a^2))^2)
        delta_r_kerr = (l_P_m**2 * 2.0 * r_g * sq) / (4.0 * r_plus**2)
        # Standard Kerr echo log term: ln(M / l_P) with exact surface-gravity wall offset
        # Coordinate offset (naive): delta_r = l_P => ln(r_+ / l_P)
        # Proper-distance offset (Kerr): ln(r_+ / delta_r_kerr)
        dt_coord_ms = prefac_s * math.log(r_plus / l_P_m) * 1e3
        dt_proper_ms = prefac_s * math.log(r_plus / delta_r_kerr) * 1e3
        # Using Schwarzschild-like wall l_P^2/(4 r_s) inside Kerr prefactor (as written in W24-A10 shorthand)
        dt_proper_rs_ms = prefac_s * math.log(r_s / delta_r_proper_schw) * 1e3
        ratio_kerr = dt_proper_ms / dt_coord_ms
        # Also include characteristic echo frequency f_echo = 1 / Delta t_echo
        f_proper_Hz = 1.0 / (dt_proper_ms * 1e-3)
        f_coord_Hz = 1.0 / (dt_coord_ms * 1e-3)
        echo_table.append({
            "M_sol": M_sol,
            "a_star": a_star,
            "r_plus_m": r_plus,
            "delta_r_kerr_m": delta_r_kerr,
            "dt_coord_ms": dt_coord_ms,
            "dt_proper_kerr_ms": dt_proper_ms,
            "dt_proper_rs_ms": dt_proper_rs_ms,
            "ratio_proper_to_coord": ratio_kerr,
            "f_echo_proper_Hz": f_proper_Hz,
            "f_echo_coord_Hz": f_coord_Hz,
        })
        print(f"  a*={a_star:4.2f}: dt_coord={dt_coord_ms:7.2f} ms | dt_proper(Kerr)={dt_proper_ms:7.2f} ms "
              f"| ratio={ratio_kerr:.4f} | f_proper={f_proper_Hz:5.2f} Hz")

# ---------------------------------------------------------------------------
# 4. Numerical verification: chi^2/dof = 0.639 (p=0.746) & 0.665 (p=0.723), dof=8
# ---------------------------------------------------------------------------
print("\n=== chi^2 / dof = 8 Accounting & Sensitivity ===")
def chi2_sf(x, k):
    """Upper-tail survival function P(chi2_k >= x) for even k using exact Poisson sum."""
    assert k % 2 == 0 and k >= 2
    half = k // 2
    s = 0.0
    for j in range(half):
        s += (x / 2.0)**j / math.factorial(j)
    return math.exp(-x / 2.0) * s

try:
    from scipy.stats import chi2 as sp_chi2
    def pval(x, k):
        return float(sp_chi2.sf(x, k))
    have_scipy = True
except Exception:
    def pval(x, k):
        return chi2_sf(x, k) if k % 2 == 0 else float("nan")
    have_scipy = False

print(f"scipy available: {have_scipy}")
dof_ref = 8
chi2_hw = 0.639 * dof_ref
chi2_unif = 0.665 * dof_ref
print(f"Half-width: chi2 = {chi2_hw:.4f}, dof=8 => chi2/dof={chi2_hw/8:.3f}, p={pval(chi2_hw, 8):.4f} (v11 text: p=0.746)")
print(f"Uniform:    chi2 = {chi2_unif:.4f}, dof=8 => chi2/dof={chi2_unif/8:.3f}, p={pval(chi2_unif, 8):.4f} (v11 text: p=0.723)")

sensitivity = []
for k_eff in [4, 5, 6, 7]:
    dof = 12 - k_eff
    row = {
        "k_eff": k_eff,
        "dof": dof,
        "chi2_hw": chi2_hw,
        "chi2_dof_hw": chi2_hw / dof,
        "p_hw": pval(chi2_hw, dof),
        "chi2_unif": chi2_unif,
        "chi2_dof_unif": chi2_unif / dof,
        "p_unif": pval(chi2_unif, dof),
    }
    sensitivity.append(row)
    print(f"  k_eff={k_eff}, dof={dof}: HW chi2/dof={row['chi2_dof_hw']:.3f} (p={row['p_hw']:.4f}) | "
          f"Unif chi2/dof={row['chi2_dof_unif']:.3f} (p={row['p_unif']:.4f})")

# Save intermediate raw verification data
out = {
    "scan_results": scan_results,
    "meta_results": meta_results,
    "planck_units": {
        "M_P_kg": M_P_kg,
        "m_P_kg": m_P_kg,
        "M_P_GeV": M_P_GeV,
        "m_P_GeV": m_P_GeV,
        "sqrt_8pi": sqrt_8pi,
        "8pi": eight_pi,
        "l_P_m": l_P_m,
        "t_P_s": t_P_s,
    },
    "starobinsky": {
        "M_inf_over_mP_canonical": M_inf_over_mP,
        "N_star_ref": N_star,
        "A_s_correct": A_s_correct,
        "A_s_wrong_if_MP": A_s_wrong,
        "A_s_error_factor": ratio_As,
        "alpha_R_mP2_over_6M2": alpha_R_from_1p3e5,
        "alpha_R_mP2_over_12M2": alpha_R_from_1p3e5_alt,
        "M_inf_over_Mf": M_inf_over_mP / M_f_in_mP,
        "exact_by_Nstar": M_inf_exact,
    },
    "echo_table": echo_table,
    "chi2_sensitivity": sensitivity,
}
Path("/working_dir/c_95ade33abed7cdfa/audit_raw.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\nWrote audit_raw.json")
