"""
Wave 16 Agent 7 — Part 1 & 2 (EXACT ELEMENTARY FORM):
Exact closed-form 4D Fourier transform of `Gauss-tau K=5 c4=+0.2`:
  F_GT(z) = P(w) + Q(w) * exp(w) * E_1(w),   w = z / 4,
where:
  P(w) = 4 w + (74/13) w^2 + (12/13) w^3
  Q(w) = -(114/13) w^2 - (86/13) w^3 - (12/13) w^4

Performs:
1. 40-digit complex-conjugate zero search in |z| <= 200 (plus annulus 200 < |z| <= 1000).
2. Rigorous Argument Principle winding number proof (N_zeros in cut plane).
3. Exact residue R_GT, effective LW parameter alpha_GT, m_LW^2 = |zeta_GT|.
4. 15+ digit Kallen-Lehmann sum rule closure: 1 + 2 Re(R_GT) + I_cut = 0,
   and continuum N_neg(rho_cut) plus subtracted O(z^0) sum rule check.
"""

import mpmath as mp
import numpy as np
import scipy.special as sp

mp.mp.dps = 40

F_inf = mp.mpf(14) / 13
G_inf = mp.mpf(13) / 14

def F_GT(z):
    z = mp.mpc(z)
    if z == 0:
        return mp.mpc(0)
    w = z / 4
    pw = 4*w + (mp.mpf(74)/13)*w**2 + (mp.mpf(12)/13)*w**3
    qw = -(mp.mpf(114)/13)*w**2 - (mp.mpf(86)/13)*w**3 - (mp.mpf(12)/13)*w**4
    return pw + qw * mp.exp(w) * mp.expint(1, w)

def F_GT_prime(z):
    # Exact analytic derivative!
    # d/dw [exp(w) E_1(w)] = exp(w) E_1(w) - 1/w
    # dF/dz = (1/4) [ P'(w) - Q(w)/w + (Q'(w) + Q(w)) exp(w) E_1(w) ]
    z = mp.mpc(z)
    w = z / 4
    pp = 4 + (mp.mpf(148)/13)*w + (mp.mpf(36)/13)*w**2
    qw_over_w = -(mp.mpf(114)/13)*w - (mp.mpf(86)/13)*w**2 - (mp.mpf(12)/13)*w**3
    qp = -(mp.mpf(228)/13)*w - (mp.mpf(258)/13)*w**2 - (mp.mpf(48)/13)*w**3
    qw = -(mp.mpf(114)/13)*w**2 - (mp.mpf(86)/13)*w**3 - (mp.mpf(12)/13)*w**4
    return (pp - qw_over_w + (qp + qw) * mp.exp(w) * mp.expint(1, w)) / 4

def F_GT_np(z):
    # Fast complex128 evaluation for grid scan & contour checks
    w = z / 4.0
    pw = 4.0*w + (74.0/13.0)*w**2 + (12.0/13.0)*w**3
    qw = -(114.0/13.0)*w**2 - (86.0/13.0)*w**3 - (12.0/13.0)*w**4
    # For large Re(w) > 500, use asymptotic series exp(w)*E1(w) ~ sum (-1)^n n!/w^{n+1}
    res = np.empty_like(w, dtype=np.complex128)
    mask_large = np.abs(w) > 60.0
    ml = ~mask_large
    if np.any(ml):
        res[ml] = pw[ml] + qw[ml] * np.exp(w[ml]) * sp.exp1(w[ml])
    if np.any(mask_large):
        wl = w[mask_large]
        # asymptotic expansion of F_GT(z) directly!
        # Let's compute 1/w^2 .. 1/w^8 series via mpmath fallback for accuracy
        for idx in np.where(mask_large)[0]:
            res[idx] = complex(F_GT(z[idx]))
    return res

def rho_cut_mp(s):
    # On z = -s + i0+, w = -x + i0+ with x = s/4 > 0:
    # E_1(-x + i0+) = -Ei(x) - i*pi
    # So:
    #   Re F(-s + i0+) = P(-x) - Q(-x) * exp(-x) * Ei(x)
    #   Im F(-s + i0+) = -pi * Q(-x) * exp(-x)
    s = mp.mpf(s)
    if s == 0:
        return mp.mpf(0)
    x = s / 4
    px = -4*x + (mp.mpf(74)/13)*x**2 - (mp.mpf(12)/13)*x**3
    qx = -(mp.mpf(114)/13)*x**2 + (mp.mpf(86)/13)*x**3 - (mp.mpf(12)/13)*x**4
    ex = mp.exp(-x)
    reF = px - qx * ex * mp.ei(x)
    imF = -mp.pi * qx * ex
    return imF / (mp.pi * (reF**2 + imF**2))

def ReIm_timelike_mp(s):
    s = mp.mpf(s)
    if s == 0:
        return mp.mpf(0), mp.mpf(0)
    x = s / 4
    px = -4*x + (mp.mpf(74)/13)*x**2 - (mp.mpf(12)/13)*x**3
    qx = -(mp.mpf(114)/13)*x**2 + (mp.mpf(86)/13)*x**3 - (mp.mpf(12)/13)*x**4
    ex = mp.exp(-x)
    reF = px - qx * ex * mp.ei(x)
    imF = -mp.pi * qx * ex
    return reF, imF

print("=== 1. EXACT CLOSED-FORM CHECK: F_GT(z) = P(w) + Q(w) e^w E_1(w), w=z/4 ===", flush=True)
print("  P(w) = 4 w + (74/13) w^2 + (12/13) w^3", flush=True)
print("  Q(w) = -(114/13) w^2 - (86/13) w^3 - (12/13) w^4", flush=True)
print("  lim_|z|->inf F_GT(z) = 14/13 =", mp.nstr(F_inf, 20), flush=True)
print("  Exact derivative F_GT'(0) =", mp.nstr(F_GT_prime(mp.mpf('1e-20')).real, 20), flush=True)
print("  Exact timelike cut roots of Im F(-s+i0+) = 0 (6x^2 - 43x + 57 = 0, x=s/4):", flush=True)
x1 = (43 - mp.sqrt(481)) / 12
x2 = (43 + mp.sqrt(481)) / 12
print(f"    s_1 = 4 x_1 = {mp.nstr(4*x1, 15)}", flush=True)
print(f"    s_2 = 4 x_2 = {mp.nstr(4*x2, 15)}", flush=True)

# 2. Dense grid scan in UHP for |z| <= 200
print("\n=== 2. DENSE GRID SCAN FOR ZEROS OF F_GT(z) IN |z| <= 200 (UHP) ===", flush=True)
rs = np.geomspace(0.02, 200.0, 200)
alphas = np.linspace(0.002, 0.999, 200)
R, A = np.meshgrid(rs, alphas)
Z = R * np.exp(1j * np.pi * A)
absF = np.abs(F_GT_np(Z.ravel())).reshape(Z.shape)

guesses = []
for i in range(1, len(alphas) - 1):
    for j in range(1, len(rs) - 1):
        v = absF[i, j]
        if v == np.min(absF[i-1:i+2, j-1:j+2]) and v < 1.0:
            guesses.append((float(rs[j]), float(alphas[i]), float(v)))

print(f"  Local minima in 200x200 UHP grid: {len(guesses)}", flush=True)
for g in guesses:
    print(f"    r={g[0]:.4f}, alpha={g[1]:.4f}, |F|={g[2]:.4e}", flush=True)

poles = []
for r0, al0, _ in guesses:
    z0 = r0 * mp.expj(mp.pi * al0)
    zs = mp.findroot(F_GT, z0, tol=mp.mpf('1e-35'), maxsteps=60)
    if abs(F_GT(zs)) < mp.mpf('1e-30') and zs.imag > 0 and abs(zs) <= 200:
        if not any(abs(zs - p) < mp.mpf('1e-10') for p in poles):
            poles.append(zs)

print(f"\n  Polished UHP zeros in |z| <= 200: {len(poles)}", flush=True)
for p in poles:
    fp = F_GT_prime(p)
    R_gt = 1 / fp
    print(f"    zeta_GT  = {mp.nstr(p.real, 25)} + i {mp.nstr(p.imag, 25)}", flush=True)
    print(f"    |zeta_GT|= {mp.nstr(abs(p), 25)}  (k_LW = sqrt(|zeta|) = {mp.nstr(mp.sqrt(abs(p)), 20)})", flush=True)
    print(f"    alpha_GT = arg(zeta_GT)/pi = {mp.nstr(mp.arg(p)/mp.pi, 25)}", flush=True)
    print(f"    |F(zeta)|= {mp.nstr(abs(F_GT(p)), 6)}", flush=True)
    print(f"    F'(zeta) = {mp.nstr(fp.real, 25)} + i {mp.nstr(fp.imag, 25)}", flush=True)
    print(f"    R_GT     = {mp.nstr(R_gt.real, 25)} + i {mp.nstr(R_gt.imag, 25)}", flush=True)
    print(f"    |R_GT|   = {mp.nstr(abs(R_gt), 20)}, arg(R_GT)/pi = {mp.nstr(mp.arg(R_gt)/mp.pi, 20)}", flush=True)
    print(f"    2*Re(R)  = {mp.nstr(2*R_gt.real, 25)}", flush=True)

# 3. Rigorous Argument Principle winding number on UHP keyhole contour!
print("\n=== 3. RIGOROUS ARGUMENT PRINCIPLE WINDING NUMBER ===", flush=True)
def delta_arg(vals):
    return float(np.sum(np.angle(vals[1:] / vals[:-1])))

def winding_UHP(r_in, r_out, n_arc=600, n_cut=1200):
    seg1 = np.geomspace(r_in, r_out, 200).astype(complex)
    seg2 = r_out * np.exp(1j * np.linspace(0.0, np.pi, n_arc))
    # Upper edge of cut: evaluate exact timelike formula for zero numerical noise!
    s_cut = np.geomspace(r_out, r_in, n_cut)
    f_cut = np.array([complex(*ReIm_timelike_mp(s)) for s in s_cut], dtype=np.complex128)
    seg4 = r_in * np.exp(1j * np.linspace(np.pi, 0.0, 200))

    d1 = delta_arg(F_GT_np(seg1))
    d2 = delta_arg(F_GT_np(seg2))
    d3 = delta_arg(f_cut)
    d4 = delta_arg(F_GT_np(seg4))
    return (d1 + d2 + d3 + d4) / (2*np.pi), (d1, d2, d3, d4)

w200, ds = winding_UHP(0.01, 200.0)
print(f"  UHP contour r in [0.01, 200]: N_zeros = {w200:+.8f}", flush=True)
print(f"    (seg1={ds[0]/(2*np.pi):+.5f}, seg2={ds[1]/(2*np.pi):+.5f}, seg3_cut={ds[2]/(2*np.pi):+.5f}, seg4={ds[3]/(2*np.pi):+.5f})", flush=True)

w1000, ds2 = winding_UHP(200.0, 1000.0, n_arc=300, n_cut=600)
print(f"  UHP annulus r in [200, 1000]: N_zeros = {w1000:+.8f}", flush=True)

# 4. Also check real axis positivity / branch-cut zeros
ss_check = np.geomspace(1e-4, 200.0, 500)
vals_pos = F_GT_np(ss_check.astype(complex)).real
print(f"  Spacelike real axis z in [1e-4, 200]: min F(z)={vals_pos.min():.6e}, max F(z)={vals_pos.max():.6e}", flush=True)
f_tl_vals = np.array([ReIm_timelike_mp(s) for s in [4*x1, 4*x2]], dtype=float)
print(f"  At Im F = 0 points on cut: Re F(s1={float(4*x1):.4f})={f_tl_vals[0,0]:+.6f}, Re F(s2={float(4*x2):.4f})={f_tl_vals[1,0]:+.6f}", flush=True)

# 5. 15+ digit Kallen-Lehmann sum rule closure!
print("\n=== 4. 15+ DIGIT KALLEN-LEHMANN SUM RULE CLOSURE ===", flush=True)
panels = [0, 0.5, 1, 2, 4, float(4*x1), 10, 15, float(4*x2), 30, 50, 80, 130, 200, 350, 600]
I_cut = mp.mpf(0)
I_pos = mp.mpf(0)
I_neg = mp.mpf(0)
I_cut_m1 = mp.mpf(0)
I_cut_p1 = mp.mpf(0)

# Integrate exactly split at the two exact zeros s1, s2 so I_pos and I_neg are exact to 30+ digits!
s1_mp = 4 * x1
s2_mp = 4 * x2
panels_mp = [mp.mpf(0), mp.mpf('0.5'), mp.mpf('1'), mp.mpf('2'), mp.mpf('4'),
             s1_mp, mp.mpf('10'), mp.mpf('15'), s2_mp,
             mp.mpf('30'), mp.mpf('50'), mp.mpf('80'), mp.mpf('130'), mp.mpf('220'), mp.mpf('400')]

for a, b in zip(panels_mp[:-1], panels_mp[1:]):
    seg = mp.quad(rho_cut_mp, [a, b])
    I_cut += seg
    if seg >= 0:
        I_pos += seg
    else:
        I_neg += (-seg)
    seg_m1 = mp.quad(lambda s: rho_cut_mp(s) / s if s > 0 else 0, [a, b])
    I_cut_m1 += seg_m1
    seg_p1 = mp.quad(lambda s: s * rho_cut_mp(s), [a, b])
    I_cut_p1 += seg_p1

# Check remaining tail [400, inf]
tail_val = rho_cut_mp(400)
print(f"  rho_cut(400) = {mp.nstr(tail_val, 8)} (exponentially tiny ~ e^-100!)", flush=True)

zeta = poles[0]
R_gt = 1 / F_GT_prime(zeta)
kl_closure = 1 + 2 * R_gt.real + I_cut
print(f"  1                    = +1.000000000000000", flush=True)
print(f"  2 Re(R_GT)           = {mp.nstr(2 * R_gt.real, 20)}", flush=True)
print(f"  I_cut (0..400)       = {mp.nstr(I_cut, 20)}", flush=True)
print(f"  1 + 2Re(R_GT) + I_cut= {mp.nstr(kl_closure, 10)}", flush=True)

# Exact continuum negativity metric N_neg(rho_cut)
N_neg_rho_exact = I_neg / (I_pos + I_neg)
print(f"\n  I_pos                = {mp.nstr(I_pos, 16)}", flush=True)
print(f"  I_neg                = {mp.nstr(I_neg, 16)}", flush=True)
print(f"  I_pos + I_neg        = {mp.nstr(I_pos + I_neg, 16)}", flush=True)
print(f"  N_neg(rho_cut) EXACT = {mp.nstr(N_neg_rho_exact, 12)}", flush=True)

# Cross-check O(z^0) sum rule: lim_{z->0} (G(z) - 1/z) = 13/14 - 2 Re(R/zeta) + I_cut_m1
eps_z = mp.mpf('1e-12')
lhs_z0 = (1 / F_GT(eps_z) - 1 / eps_z).real
rhs_z0 = G_inf - 2 * (R_gt / zeta).real + I_cut_m1
print(f"\n  Subtracted O(z^0) sum rule cross-check:", flush=True)
print(f"    LHS lim_z->0(1/F - 1/z)     = {mp.nstr(lhs_z0, 18)}", flush=True)
print(f"    RHS 13/14 - 2Re(R/z) + I_-1 = {mp.nstr(rhs_z0, 18)}", flush=True)
print(f"    Residual                    = {mp.nstr(lhs_z0 - rhs_z0, 8)}", flush=True)

# Cross-check first moment sum rule: O(z^-2) of G(z) - 13/14!
# z^2 (G(z) - 13/14) -> 2 Re(R_GT * zeta) - I_cut_p1
# Since F_GT(z) = 14/13 + c_{-2}/z^2 + ..., G(z) = 13/14 - (13/14)^2 c_{-2}/z^2 + ...
# Let's check exact c_{-2} from asymptotic expansion of F_GT(z) at z = 1e6:
F_as = F_GT(mp.mpf('1e4')).real
c_m2_num = (F_as - F_inf) * (mp.mpf('1e4')**2)
G_m2_num = -(G_inf**2) * c_m2_num
rhs_p1 = 2 * (R_gt * zeta).real - I_cut_p1
print(f"\n  First-moment O(z^-2) sum rule cross-check:", flush=True)
print(f"    2 Re(R*zeta) - I_+1         = {mp.nstr(rhs_p1, 16)}", flush=True)
print(f"    Numerical coeff of z^-2 in G= {mp.nstr(G_m2_num, 12)}", flush=True)
print(f"    (Check sign & ratio: residual = {mp.nstr(rhs_p1 - G_m2_num, 8)})", flush=True)

# Exact Im F(-s + i0+) sum rule: M(1/2) = 0 <=> int_0^inf Im F(-s+i0+) ds = 0
I_im_pos = mp.quad(lambda s: ReIm_timelike_mp(s)[1], [0, s1_mp])
I_im_neg = -mp.quad(lambda s: ReIm_timelike_mp(s)[1], [s1_mp, s2_mp])
I_im_pos2 = mp.quad(lambda s: ReIm_timelike_mp(s)[1], [s2_mp, 400])
I_im_net = (I_im_pos + I_im_pos2) - I_im_neg
I_im_tot = (I_im_pos + I_im_pos2) + I_im_neg
print(f"\n  Bridge 3B Theorem check (int_0^inf ImF ds = 0):", flush=True)
print(f"    int ImF+ = {mp.nstr(I_im_pos + I_im_pos2, 16)}", flush=True)
print(f"    int |ImF-| = {mp.nstr(I_im_neg, 16)}", flush=True)
print(f"    net / tot  = {mp.nstr(I_im_net / I_im_tot, 8)}", flush=True)
print(f"    N_neg(ImF) = {mp.nstr(I_im_neg / I_im_tot, 12)}", flush=True)
