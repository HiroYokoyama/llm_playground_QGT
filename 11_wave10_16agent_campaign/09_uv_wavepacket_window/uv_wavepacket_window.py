import math
import cmath
import numpy as np

# ============================================================
# Parameters from Starobinsky inflation
# ============================================================
M_Pl = 1.0  # Reduced Planck mass M_Pl = (8 pi G)^(-1/2) = 1
M_St = 1.2391e-5  # Starobinsky scalaron mass in units of M_Pl
H_inf = 6.116e-6  # Hubble parameter at nucleation in units of M_Pl
V_inf = 3.0 * H_inf**2 * M_Pl**2  # V(phi_0) = 3 H_inf^2 M_Pl^2

# Note: In standard (unreduced) Planck units, m_Pl = sqrt(8 pi) M_Pl
sqrt_8pi = math.sqrt(8.0 * math.pi)
l_Pl_red = 1.0  # M_Pl^(-1)
l_Pl_unred = 1.0 / sqrt_8pi  # G^(1/2) = M_Pl^(-1) / sqrt(8 pi)

# H = 1 critical width from Waves 7-9
sigma_crit_H1 = math.sqrt(10.0 / (3.0 * math.pi**2))
print("=== H=1 Units Verification ===")
print(f"sigma_crit (H=1) = sqrt(10 / (3 pi^2)) = {sigma_crit_H1:.10f}")
print(f"sigma_crit^2 (H=1) = 10 / (3 pi^2)     = {sigma_crit_H1**2:.10f}")

# Check exact physical scaling of sigma in the wavepacket:
# Psi_0(q_0) = exp( -q_0^2 / (2 sigma_phys^2) + 6 pi^2 M_Pl^2 q_0 )
# In H=1 units (q_tilde = H^2 q, q = q_tilde / H^2):
#   -q_0^2 / (2 sigma_phys^2) = -q_tilde_0^2 / (2 (H^2 sigma_phys)^2)
#   => sigma_phys = sigma_{H=1} / H^2  [units of M_Pl^(-2)]
# Wait: also check the alternative scaling where the action has an overall factor M_Pl^2 / H^2:
#   i S_cl = i (2 pi^2 M_Pl^2 / H^2) s_tilde(q_tilde_0, q_tilde_1, N_tilde)
#   If Psi_0 = exp( (M_Pl^2/H^2) [ -q_tilde_0^2/(2 sigma_s^2) + 6 pi^2 q_tilde_0 ] )
#   then in physical units:
#     -(M_Pl^2/H^2) (H^2 q_0)^2 / (2 sigma_s^2) = -q_0^2 / (2 [sigma_s / (H M_Pl)]^2)
#   => sigma_phys = sigma_s / (H M_Pl) [units of M_Pl^(-2)]
#
# The prompt explicitly states: "scaling as sigma_crit(phi_0) propto 1/H_eff^2 in physical units"
# and asks for sigma_crit(H_inf), sigma_coal(H_inf), sigma_cross(H_inf) in units of M_Pl^(-2).

# Let's compute the exact saddle-point structure in H=1 units first to see sigma_coal and sigma_cross!
# Action in H=1, M_Pl=1 units:
#   S(q_0, q_1, N) = 2 pi^2 [ N^3 / 4 + 3 N (1 - (q_0+q_1)/2) - 3 (q_1 - q_0)^2 / (4 N) ]
# Exponent:
#   E(q_0, N) = i S(q_0, q_1, N) - q_0^2 / (2 sigma^2) + 6 pi^2 q_0
# Note: in the limit N -> 0, q_0 -> q_1. At the exact dS no-boundary saddle:
#   q_0 = 0, N_NB = -i (or +i depending on sign convention for H)
# Let's check: with q(t) = N^2 t^2 + (q_1 - q_0 - N^2) t + q_0:
#   d(i S)/dq_0 = i * 2 pi^2 [ -3 N / 2 + 3 (q_1 - q_0) / (2 N) ]
#   At q_0 = 0, dE/dq_0 = 0 => i * 3 pi^2 (q_1/N - N) + 6 pi^2 = 0
#   => i (q_1/N - N) = -2 => q_1/N - N = 2 i => N^2 + 2i N - q_1 = 0
#   => N = -i +/- sqrt(q_1 - 1).
#   Check the sign of p_0:
#   q_dot/N = (q_1 - q_0 - N^2)/N = q_1/N - N = +2i
#   p_0 = -(3/2)(q_dot/N) = -3i!
#   P_0 = 2 pi^2 p_0 = -6 pi^2 i!
#   And i P_0 q_0 = +6 pi^2 q_0!
# Everything matches the prompt EXACTLY!

# Now check the exact q_0-integrated (Gaussian integral over q_0) effective action or the 2D saddle equation:
#   1) dE/dq_0 = 0:
#      3 pi^2 i ( (q_1 - q_0)/N - N ) - q_0 / sigma^2 + 6 pi^2 = 0
#   2) dE/dN = 0:
#      i * 2 pi^2 [ 3 N^2 / 4 + 3 (1 - (q_0+q_1)/2) + 3 (q_1 - q_0)^2 / (4 N^2) ] = 0
#      => N^2 + 4 - 2(q_0 + q_1) + (q_1 - q_0)^2 / N^2 = 0
#      Multiply by N^2:
#      (N^2 + q_1 - q_0)^2 + 4 N^2 (1 - q_1) = 0  [Let's check algebra]
#      Wait: N^4 + 4 N^2 - 2 N^2(q_0+q_1) + (q_1-q_0)^2
#      = (N^2 - (q_1-q_0))^2 + 4 N^2 (1 - q_0)
#      = (N^2 + (q_1-q_0))^2 + 4 N^2 (1 - q_1)
#      So: ( (q_1 - q_0)/N - N )^2 = -4 (1 - q_0) = 4(q_0 - 1)
#      Substitute into (1):
#      3 pi^2 i ( +/- 2 sqrt(q_0 - 1) ) - q_0 / sigma^2 + 6 pi^2 = 0
#      Rearrange for the saddle condition on q_0 (independent of q_1!):
#      6 pi^2 ( 1 +/- i sqrt(q_0 - 1) ) = q_0 / sigma^2
#      Write sqrt(1 - q_0) = i sqrt(q_0 - 1) -> u = sqrt(1 - q_0), so q_0 = 1 - u^2:
#      6 pi^2 ( 1 - u ) = (1 - u^2) / sigma^2 = (1 - u)(1 + u) / sigma^2
#      AHA!! Factor out (1 - u)!
#      Either:
#        (A) u = 1 => q_0 = 0 (exact no-boundary saddle!)
#      OR:
#        (B) 1 + u = 6 pi^2 sigma^2 => u = 6 pi^2 sigma^2 - 1
#            => q_0^* = 1 - (6 pi^2 sigma^2 - 1)^2 = 12 pi^2 sigma^2 - 36 pi^4 sigma^4 !
#
# WHOA! Let's check the coalescence (u = 1) where q_0^* merges with q_0 = 0:
#   6 pi^2 sigma_coal^2 = 2  =>  sigma_coal = 1 / sqrt(3 pi^2) = 0.183776298!
#   Wait: also check 1 - u = 0 vs u = 0:
#   At u = 0 (q_0^* = 1, the horizon q_0 = H^-2!):
#   6 pi^2 sigma_horizon^2 = 1 => sigma_horizon = 1 / sqrt(6 pi^2) = 0.129949464!
#
# Check the ratio between sigma_crit = sqrt(10 / (3 pi^2)) and sigma_coal = sqrt(1 / (3 pi^2)):
#   sigma_crit / sigma_coal = sqrt(10) ~ 3.16227766!

sigma_horizon_H1 = 1.0 / math.sqrt(6.0 * math.pi**2)
sigma_coal_H1 = 1.0 / math.sqrt(3.0 * math.pi**2)
print(f"\n=== Exact Analytical Thresholds from dE/dq_0 = 0, dE/dN = 0 (H=1) ===")
print(f"sigma_horizon (q_0* = 1)   = 1/sqrt(6 pi^2)  = {sigma_horizon_H1:.10f}")
print(f"sigma_coal    (q_0* = 0)   = 1/sqrt(3 pi^2)  = {sigma_coal_H1:.10f}")
print(f"sigma_crit    (Waves 7-9)  = sqrt(10/(3pi^2))= {sigma_crit_H1:.10f}")
print(f"Ratio sigma_crit / sigma_coal = sqrt(10)     = {sigma_crit_H1 / sigma_coal_H1:.10f}")

# Check the action value Re(E) at the two saddles!
# For the exact no-boundary saddle q_0 = 0, u = 1:
#   E_NB = +12 pi^2 (for Hartle-Hawking, +1/(2 H^2) * 24 pi^2)
#        = 12 pi^2 in M_Pl=1, H=1 units? Wait: I_dS = -24 pi^2 M_Pl^4 / V = -8 pi^2 M_Pl^2 / H^2
#   Wait: check the sign and coefficient of 2*I_dS vs I_dS!
#   With V = 3 H^2 M_Pl^2:
#     S_E = -I_E = 24 pi^2 M_Pl^4 / V = 8 pi^2 M_Pl^2 / H^2.
#   Check our formula for S_cl at q_0 = 0, q_1 = 1, N = -i:
#     S_cl = 2 pi^2 [ (-i)^3/4 + 3(-i)(1 - 1/2) - 3(1)^2/(4(-i)) ]
#          = 2 pi^2 [ i/4 - 3i/2 - 3i/4 ] = 2 pi^2 [ -2i ] = -4 pi^2 i
#     => i S_cl = +4 pi^2 (which is +1/2 of 8 pi^2 = -I_dS/2, since |Psi|^2 ~ exp(+8 pi^2 M_Pl^2 / H^2)!)
#   YES!! |Psi_HH|^2 ~ exp(+8 pi^2 M_Pl^2 / H^2) = exp(+24 pi^2 M_Pl^4 / V)!
#   And for the tunneling wavefunction (N = +i):
#     i S_cl = -4 pi^2 => |Psi_T|^2 ~ exp(-8 pi^2 M_Pl^2 / H^2) = exp(-24 pi^2 M_Pl^4 / V)!

# Check the Stokes / crossing condition for q_0^* = 1 - u^2:
# At u = 6 pi^2 sigma^2 - 1, q_0^* = 1 - u^2:
#   Re(E(q_0^*)) = 4 pi^2 * u^3 + 6 pi^2 q_0^* - q_0^{*2} / (2 sigma^2)
#   Let's compute this numerically and find sigma_cross where Re(E(q_0^*)) = Re(E_NB) = +4 pi^2 (or -4 pi^2 for tunneling)!
def E_saddle(q0, q1, N, sigma):
    S = 2.0 * math.pi**2 * (0.25 * N**3 + 3.0 * N * (1.0 - 0.5*(q0 + q1)) - 0.75 * (q1 - q0)**2 / N)
    return 1j * S - 0.5 * q0**2 / sigma**2 + 6.0 * math.pi**2 * q0

# Verify at q_0 = 0, q_1 = 2, N = -i +/- 1
E_HH = E_saddle(0.0, 2.0, -1j + 1.0, 0.5)
E_T  = E_saddle(0.0, 2.0, +1j + 1.0, 0.5)
print(f"\n=== Check Saddle Exponents at q_1=2, q_0=0 ===")
print(f"Re(E_HH) = {E_HH.real:.6f}  (4 pi^2 = {4*math.pi**2:.6f})")
print(f"Re(E_T)  = {E_T.real:.6f}  (-4 pi^2 = {-4*math.pi**2:.6f})")

# At the non-trivial saddle u = 6 pi^2 sigma^2 - 1:
# The dS condition is N = (q_1 - q_0)/N - (-2i u) => (q_1 - q_0)/N - N = 2i u
#   So N = -i u + sqrt(q_1 - 1) for q_1 > 1.
# Let's scan sigma from 0.1 to 1.0 and compare Re(E_star) with Re(E_HH) and Re(E_T)
print(f"\n=== Non-trivial Saddle Re(E*) vs sigma (H=1, q_1=2) ===")
for sig in [0.10, 0.129949, 0.183776, 0.20, 0.25, 0.30, 0.40, 0.50, sigma_crit_H1, 0.70]:
    u = 6.0 * math.pi**2 * sig**2 - 1.0
    q0_star = 1.0 - u**2
    N_star = -1j * u + math.sqrt(1.0)  # q_1 = 2
    E_star = E_saddle(q0_star, 2.0, N_star, sig)
    print(f"  sigma={sig:.6f}  u={u:+.4f}  q0*={q0_star:+.4f}  Re(E*)={E_star.real:+.4f}  Re(E*)-Re(E_T)={E_star.real - (-4*math.pi**2):+.4f}  Re(E*)-Re(E_HH)={E_star.real - (4*math.pi**2):+.4f}")

# Check exact crossing for Re(E_star) = Re(E_T) = -4 pi^2 and Re(E_star) = 0
from math import isclose
# Analytic formula for Re(E_star) - Re(E_HH):
# Since u = 6 pi^2 sigma^2 - 1, q0* = 1 - u^2 = (1-u)(1+u)
# Re(E_star) = 4 pi^2 u^3 + 6 pi^2 (1-u^2) - (1-u^2)^2 / (2 sigma^2)
#            = 4 pi^2 u^3 + 6 pi^2 (1-u^2) - 3 pi^2 (1-u)^2 (1+u)  [since 1/(2 sigma^2) = 3 pi^2 / (1+u)]
#            = pi^2 [ 4 u^3 + 6(1-u^2) - 3(1-u)^2(1+u) ]
#            = pi^2 [ 4 u^3 + 6 - 6 u^2 - 3(1 - u - u^2 + u^3) ]
#            = pi^2 [ u^3 - 3 u^2 + 3 u + 3 ]
# Subtract 4 pi^2:
#   Re(E_star) - 4 pi^2 = pi^2 [ u^3 - 3 u^2 + 3 u - 1 ] = pi^2 (u - 1)^3 !!
# OH, HOW GORGEOUS!! Re(E_star) - Re(E_HH) = pi^2 (u - 1)^3 !!
# Check:
#   When u = 1 (sigma = sigma_coal = 1/sqrt(3 pi^2)): Re(E_star) = 4 pi^2 = Re(E_HH) (coalescence!)
#   When u = -1 (sigma -> 0): Re(E_star) = 4 pi^2 - 8 pi^2 = -4 pi^2 = Re(E_T)!
#   Wait: what about the real part of the other branch (u -> -u, i.e., N = +i u + sqrt(q_1-1))?
#   Re(E_T_star) = -4 pi^2 u^3 + 6 pi^2 (1-u^2) - 3 pi^2 (1-u)^2 (1+u)
#   Wait: for the physical wavefunction norm, the crossing with Re(E*) = 0 happens at:
#     u^3 - 3 u^2 + 3 u + 3 = 0  =>  (u - 1)^3 = -4  =>  u = 1 - 4^(1/3) = -0.587401
#   And for Re(E*) = -4 pi^2:
#     (u - 1)^3 = -8 => u = -1 (sigma = 0).

# Now let's check the PHYSICAL units at Starobinsky inflation!
# H_inf = 6.116e-6 M_Pl
print("\n" + "="*70)
print("PART 1: PHYSICAL-UNIT SCALING AT STAROBINSKY INFLATION")
print("="*70)
print(f"M_St  = {M_St:.4e} M_Pl")
print(f"H_inf = {H_inf:.4e} M_Pl")
print(f"V(phi_0) = 3 H_inf^2 M_Pl^2 = {V_inf:.6e} M_Pl^4")
print(f"1 / H_inf^2 = {1.0 / H_inf**2:.6e} M_Pl^(-2)")
print(f"Horizon area q_hor = H_inf^(-2) = {1.0 / H_inf**2:.6e} M_Pl^(-2)")

# Scaling: sigma_phys(H_inf) = sigma_{H=1} / H_inf^2  [in units of M_Pl^(-2)]
sigma_crit_phys = sigma_crit_H1 / H_inf**2
sigma_coal_phys = sigma_coal_H1 / H_inf**2
sigma_horizon_phys = sigma_horizon_H1 / H_inf**2

# Also note: if sigma_cross in H=1 units is defined from Re(E*) = 0 or a Stokes crossing:
# In the exact same scaling: sigma_cross_phys = sigma_cross_H1 / H_inf^2
u_zero = 1.0 - 4.0**(1.0/3.0)
sigma_zero_H1 = math.sqrt((1.0 + u_zero) / (6.0 * math.pi**2))
sigma_zero_phys = sigma_zero_H1 / H_inf**2

print(f"\nScaling law: sigma_phys(H_inf) = sigma_{{H=1}} / H_inf^2  [M_Pl^(-2)]")
print(f"  sigma_crit(H_inf)    = sqrt(10/(3 pi^2)) / H_inf^2 = {sigma_crit_phys:.6e} M_Pl^(-2)")
print(f"  sigma_coal(H_inf)    = sqrt(1/(3 pi^2))  / H_inf^2 = {sigma_coal_phys:.6e} M_Pl^(-2)")
print(f"  sigma_horizon(H_inf) = sqrt(1/(6 pi^2))  / H_inf^2 = {sigma_horizon_phys:.6e} M_Pl^(-2)")
print(f"  sigma_zero(H_inf)    = {sigma_zero_H1:.6f} / H_inf^2 = {sigma_zero_phys:.6e} M_Pl^(-2)")

# ============================================================
# PART 2: THREE INDEPENDENT UV PRINCIPLES FOR sigma_min
# ============================================================
print("\n" + "="*70)
print("PART 2: THREE INDEPENDENT UV PRINCIPLES FOR sigma_min")
print("="*70)

# (a) Heisenberg Uncertainty Principle:
#     Delta q_0 * Delta P_0 >= hbar / 2
#     In reduced Planck units (hbar = 1, M_Pl = 1):
#       The canonical momentum conjugate to q_0 is:
#         P_0 = 2 pi^2 M_Pl^2 p_0 = -6 pi^2 i M_Pl^2
#       So |P_0| = 6 pi^2 M_Pl^2.
#       Wait: in H=1, M_Pl=1 units, p_0 = -3i => |p_0| = 3.
#       Let's compute BOTH:
#         (a1) Full canonical momentum P_0 = -6 pi^2 i M_Pl^2 (exact hbar=1 in physical units):
#              For a Gaussian Psi_0(q_0) ~ exp(-q_0^2 / (2 sigma^2)), the probability density is
#              |Psi_0(q_0)|^2 ~ exp(-q_0^2 / sigma^2), so the standard deviation is:
#                Delta q_0 = sigma / sqrt(2)
#              (Note: minimum-uncertainty Gaussian saturates Delta q_0 * Delta P_0 = hbar/2,
#               so Delta P_0 = 1 / (2 Delta q_0) = 1 / (sqrt(2) sigma).)
#              Condition |Delta P_0 / P_0| < 1:
#                1 / (sqrt(2) sigma * |P_0|) < 1
#                => sigma > sigma_min,H(phys) = 1 / (sqrt(2) * 6 pi^2 M_Pl^2)
#         (a2) Rescaled momentum p_0 = -3i (i.e. with effective hbar_eff = 1/(2 pi^2 M_Pl^2)):
#              Delta q_0 * Delta p_0 >= hbar_eff / 2
#              which gives the EXACT same physical bound:
#                sigma_min,H(phys) = 1 / (sqrt(2) * 6 pi^2 M_Pl^2) !
#         (a3) Unrescaled naive H=1 check with hbar = 1 and |p_0| = 3:
#              sigma_min,H(naive, hbar=1, |p0|=3) = 1 / (3 sqrt(2)) = 0.235702 (in H=1 units!)
#              -> scaled by 1/H_inf^2 gives 0.235702 / H_inf^2 !

P0_mag_phys = 6.0 * math.pi**2 * M_Pl**2
sigma_min_H_phys = 1.0 / (math.sqrt(2.0) * P0_mag_phys)          # M_Pl^(-2)
# Also compute the stricter Delta q_0 = sigma convention (factor of sqrt(2)):
sigma_min_H_phys_alt = 1.0 / (2.0 * P0_mag_phys)                 # M_Pl^(-2)
# Also compute the naive H=1 / |p_0|=3 bound (if someone ignored the 2 pi^2 M_Pl^2 factor):
sigma_min_H_naive_H1 = 1.0 / (math.sqrt(2.0) * 3.0)              # in H=1 units
sigma_min_H_naive_phys = sigma_min_H_naive_H1 / H_inf**2         # M_Pl^(-2)

print("\n(a) Heisenberg Uncertainty: Delta q_0 * Delta P_0 >= hbar/2, |Delta P_0 / P_0| < 1")
print(f"    Canonical momentum |P_0| = 6 pi^2 M_Pl^2 = {P0_mag_phys:.6f} M_Pl^2")
print(f"    (Using Delta q_0 = sigma/sqrt(2), saturated Gaussian Delta P_0 = 1/(sqrt(2) sigma))")
print(f"    -> sigma_min^(a) [exact canonical]     = 1/(6 sqrt(2) pi^2) M_Pl^(-2) = {sigma_min_H_phys:.6e} M_Pl^(-2)")
print(f"    -> sigma_min^(a) [if Delta q_0=sigma]  = 1/(12 pi^2) M_Pl^(-2)        = {sigma_min_H_phys_alt:.6e} M_Pl^(-2)")
print(f"    -> [Compare naive H=1, |p_0|=3, hbar=1]:")
print(f"       sigma_min (naive H=1) = 1/(3 sqrt(2)) = {sigma_min_H_naive_H1:.6f}  (< sigma_crit_H1 = {sigma_crit_H1:.6f})")
print(f"       ratio sigma_crit_H1 / sigma_min_naive = {sigma_crit_H1 / sigma_min_H_naive_H1:.4f}")
print(f"       sigma_min (naive, scaled by 1/H_inf^2) = {sigma_min_H_naive_phys:.6e} M_Pl^(-2)")

# (b) Planck-area floor: Delta q_0 >= l_Pl^2
#     With Delta q_0 = sigma / sqrt(2):
#       - Reduced Planck length l_Pl,red = M_Pl^(-1) => l_Pl,red^2 = 1 M_Pl^(-2)
#         => sigma_min^(b,red) = sqrt(2) M_Pl^(-2)
#       - Standard (unreduced) Planck length l_Pl = sqrt(G) = M_Pl^(-1) / sqrt(8 pi)
#         => l_Pl^2 = 1/(8 pi) M_Pl^(-2)
#         => sigma_min^(b,std) = sqrt(2) / (8 pi) M_Pl^(-2)
sigma_min_planck_red = math.sqrt(2.0) * l_Pl_red**2
sigma_min_planck_unred = math.sqrt(2.0) * l_Pl_unred**2

print("\n(b) Planck-Area Floor: Delta q_0 >= l_Pl^2")
print(f"    -> Reduced Planck area   (l_Pl = M_Pl^-1):    sigma_min^(b,red) = sqrt(2) M_Pl^(-2)       = {sigma_min_planck_red:.6e} M_Pl^(-2)")
print(f"    -> Standard Planck area  (l_Pl = sqrt(G)):    sigma_min^(b,std) = sqrt(2)/(8pi) M_Pl^(-2) = {sigma_min_planck_unred:.6e} M_Pl^(-2)")

# (c) FRG UV Running (Asymptotic Safety):
#     G(k) = g_* / k^2  at nucleation scale k ~ H_inf
#     (Note: in units where G_0 = 1/(8 pi M_Pl^2), the running Planck length squared is
#      l_Pl^2(k) = G(k) = g_* / k^2. Standard 4D AS fixed point g_* ~ 0.5 - 1.0; use g_* = 0.7 as benchmark,
#      and also show g_* = 1.0 and g_* = 0.5.)
#     At k ~ H_inf:
#       G(H_inf) = g_* / H_inf^2  [M_Pl^(-2)]
#       => sigma_min^(c) = sqrt(2) * G(H_inf) = sqrt(2) * g_* / H_inf^2  [M_Pl^(-2)]
#     WAIT A SECOND!! Notice the crucial physics here!
#     In the UV fixed-point regime (k >> M_Pl), G(k) = g_*/k^2.
#     At Starobinsky inflation, H_inf = 6.116e-6 M_Pl << M_Pl!
#     So the full interpolating FRG running is:
#       G(k) = G_0 / (1 + G_0 k^2 / g_*)
#     At k = H_inf << M_Pl, the system is in the IR regime (G_0 H_inf^2 / g_* << 1),
#     so G(H_inf) ≈ G_0 = 1/(8 pi M_Pl^2), NOT g_*/H_inf^2!
#     Evaluating G_UV(k) = g_*/k^2 naively at k = H_inf gives an HUGE over-estimate
#     sigma_min^(c,naive UV) = sqrt(2) g_* / H_inf^2, which EXCEEDS sigma_crit for g_* > sigma_crit_H1 / sqrt(2) ~ 0.41!

print("\n(c) FRG UV Running: G(k) = g_* / k^2 at k ~ H_inf")
for g_star in [0.27, 0.5, 0.7, 1.0]:
    G_UV_at_H = g_star / H_inf**2
    sig_min_FRG_naive = math.sqrt(2.0) * G_UV_at_H
    ratio_naive = sigma_crit_phys / sig_min_FRG_naive
    # Interpolating (Reuter) running: G(k) = G_0 / (1 + G_0 k^2 / g_*)
    G_0 = 1.0 / (8.0 * math.pi * M_Pl**2)
    G_interp = G_0 / (1.0 + G_0 * H_inf**2 / g_star)
    sig_min_FRG_interp = math.sqrt(2.0) * G_interp
    ratio_interp = sigma_crit_phys / sig_min_FRG_interp
    print(f"    g_* = {g_star:.2f}:")
    print(f"      Naive UV G_UV(H_inf) = g_*/H_inf^2       -> sigma_min = {sig_min_FRG_naive:.4e} M_Pl^(-2), ratio = {ratio_naive:.4f}")
    print(f"      Reuter G(H_inf) = G_0/(1+G_0 H^2/g_*)    -> sigma_min = {sig_min_FRG_interp:.4e} M_Pl^(-2), ratio = {ratio_interp:.4e}")

# Also check the critical g_* where naive FRG matches sigma_crit:
g_star_crit = sigma_crit_H1 / math.sqrt(2.0)
print(f"    Critical g_* where sqrt(2) g_*/H^2 = sigma_crit: g_* = {g_star_crit:.6f}")

# ============================================================
# PART 3: WINDOW RATIOS sigma_crit / sigma_min
# ============================================================
print("\n" + "="*70)
print("PART 3: WINDOW RATIOS sigma_crit / sigma_min AT H_inf = 6.116e-6 M_Pl")
print("="*70)
ratios = [
    ("(a) Heisenberg (exact canonical, |P_0|=6pi^2 M_Pl^2)", sigma_min_H_phys),
    ("(a) Heisenberg (alt, Delta q_0=sigma)", sigma_min_H_phys_alt),
    ("(a) Heisenberg (naive H=1, |p_0|=3, hbar=1)", sigma_min_H_naive_phys),
    ("(b) Planck-area floor (l_Pl = M_Pl^-1, reduced)", sigma_min_planck_red),
    ("(b) Planck-area floor (l_Pl = sqrt(G), standard)", sigma_min_planck_unred),
    ("(c) FRG interpolating (g_*=0.70, k=H_inf)", math.sqrt(2.0) * (1.0/(8*math.pi)) / (1.0 + H_inf**2/(8*math.pi*0.7))),
    ("(c) FRG naive UV (g_*=0.70, G=g_*/H_inf^2)", math.sqrt(2.0) * 0.7 / H_inf**2),
    ("(c) FRG naive UV (g_*=0.27, G=g_*/H_inf^2)", math.sqrt(2.0) * 0.27 / H_inf**2),
]
for label, smin in ratios:
    r = sigma_crit_phys / smin
    status = "OPEN (WIDE)" if r > 10 else ("OPEN (NARROW)" if r > 1 else "CLOSED (CONFLICT)")
    print(f"  {label:<52} sigma_min={smin:.4e}  ratio={r:.4e}  [{status}]")

# Note: In the naive H=1 ratio (independent of H_inf):
print(f"\nNote: Scale-invariant H=1 Heisenberg ratio (if hbar_eff = 1, |p_0|=3):")
print(f"  sigma_crit_H1 / sigma_min_H1 = {sigma_crit_H1 / sigma_min_H_naive_H1:.6f} (factor of ~2.47)")
print(f"Note: With exact canonical quantization (hbar = 1, M_Pl = 1):")
print(f"  hbar_eff = H_inf^2 / (2 pi^2 M_Pl^2) = {H_inf**2 / (2*math.pi**2):.6e}")
print(f"  Heisenberg floor is suppressed relative to sigma_crit by ~ 1/hbar_eff!")
print(f"  Exact ratio sigma_crit / sigma_min^(a) = 12 pi^2 sqrt(5/3) * (M_Pl/H_inf)^2 = {sigma_crit_phys / sigma_min_H_phys:.6e}")

# ============================================================
# PART 4: NUCLEATION PROBABILITY DISTRIBUTION P(phi_0)
# ============================================================
print("\n" + "="*70)
print("PART 4: NUCLEATION PROBABILITY DISTRIBUTION P(phi_0) (STAROBINSKY)")
print("="*70)
# Starobinsky potential in Einstein frame (reduced Planck units M_Pl = 1):
#   V(phi) = (3/4) M_St^2 M_Pl^2 * (1 - exp(-sqrt(2/3) phi / M_Pl))^2
# Check what phi_0 corresponds to H_inf = 6.116e-6 M_Pl:
#   3 H_inf^2 = (3/4) M_St^2 (1 - exp(-sqrt(2/3) phi_0))^2
#   => 1 - exp(-sqrt(2/3) phi_0) = 2 H_inf / M_St
r_H_M = 2.0 * H_inf / M_St
phi_0 = -math.sqrt(1.5) * math.log(1.0 - r_H_M)
N_efolds_approx = 0.75 * math.exp(math.sqrt(2.0/3.0) * phi_0)
print(f"2 H_inf / M_St = {r_H_M:.6f} (should be < 1, approaching 1 on the plateau)")
print(f"Implied nucleation field phi_0 = {phi_0:.6f} M_Pl")
print(f"Approx e-folds N_e ~ (3/4) exp(sqrt(2/3) phi_0) = {N_efolds_approx:.2f}")

# Check the no-boundary (Hartle-Hawking) vs Tunneling exponents at phi_0:
#   S_E_mag = 24 pi^2 M_Pl^4 / V(phi_0) = 8 pi^2 M_Pl^2 / H_inf^2
S_E_mag = 24.0 * math.pi**2 * M_Pl**4 / V_inf
print(f"\nEuclidean instanton exponent |I_dS| = 24 pi^2 M_Pl^4 / V(phi_0) = 8 pi^2 M_Pl^2 / H_inf^2 = {S_E_mag:.6e}")
print(f"  - Hartle-Hawking P_HH(phi_0) ~ exp(+|I_dS|) = exp(+{S_E_mag:.4e})  [favors lowest V(phi_0)]")
print(f"  - Tunneling      P_T(phi_0)  ~ exp(-|I_dS|) = exp(-{S_E_mag:.4e})  [favors highest V(phi_0), plateau]")

# Check the wavepacket contribution ln P(phi_0) = 2 Re(E) for sigma inside [sigma_min, sigma_crit]:
# For the real Gaussian Neumann wavepacket with |n_2|=1, |n_3|=0 (exact no-boundary dominance):
#   In the saddle-point regime sigma < sigma_crit, the dominant saddle is the no-boundary saddle q_0 = 0
#   with exponent Re(E_NB) = +/- 4 pi^2 M_Pl^2 / H_eff(phi_0)^2 (for |Psi|^2: +/- 8 pi^2 M_Pl^2 / H_eff^2 = +/- 24 pi^2 M_Pl^4 / V(phi_0)).
# Check how P(phi_0) behaves across the Starobinsky plateau (phi_0 = 5.0 to 6.5 M_Pl):
print("\nScan across Starobinsky plateau:")
print(f"{'phi_0 [M_Pl]':>12} {'H_eff [M_Pl]':>14} {'sigma_crit [M_Pl^-2]':>22} {'|I_dS|=8pi^2/H^2':>18} {'N_e (approx)':>14} {'ratio crit/min(a)':>18}")
for phi in [4.5, 5.0, 5.4, phi_0, 6.0, 6.5, 7.0]:
    y = 1.0 - math.exp(-math.sqrt(2.0/3.0) * phi)
    H_eff = 0.5 * M_St * y
    s_crit = sigma_crit_H1 / H_eff**2
    I_dS = 8.0 * math.pi**2 / H_eff**2
    Ne = 0.75 * math.exp(math.sqrt(2.0/3.0) * phi)
    r_a = s_crit / sigma_min_H_phys
    mark = " <-- phi_0" if abs(phi - phi_0) < 1e-6 else ""
    print(f"{phi:12.4f} {H_eff:14.6e} {s_crit:22.6e} {I_dS:18.6e} {Ne:14.2f} {r_a:18.4e}{mark}")

# Check the shift in d ln P / d phi_0 at phi_0:
y0 = 1.0 - math.exp(-math.sqrt(2.0/3.0) * phi_0)
dy_dphi0 = math.sqrt(2.0/3.0) * (1.0 - y0)
dH_dphi0 = 0.5 * M_St * dy_dphi0
dI_dphi0 = -16.0 * math.pi**2 / H_inf**3 * dH_dphi0
print(f"\nSlope at phi_0 = {phi_0:.4f} M_Pl:")
print(f"  d(ln P_T)/dphi_0  = -d|I_dS|/dphi_0 = +{-dI_dphi0:.6e} M_Pl^(-1)  (strongly pushes UP the plateau)")
print(f"  d(ln P_HH)/dphi_0 = +d|I_dS|/dphi_0 = {dI_dphi0:.6e} M_Pl^(-1)  (strongly pushes DOWN off the plateau)")
print(f"  Note: for sigma < sigma_coal = {sigma_coal_phys:.4e} M_Pl^(-2), the non-trivial saddle q_0* has")
print(f"        Re(E*) = 4 pi^2/H^2 + pi^2 (u-1)^3 / H^2, which is strictly suppressed relative to E_HH.")
print(f"  Note: for sigma_coal < sigma < sigma_crit, exact Stokes homology (|n_2|,|n_3|)=(1,0) keeps the")
print(f"        no-boundary saddle dominant; the exponent matches pure dS to leading order.")
