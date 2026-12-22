import numpy as np
from fractions import Fraction
import sys
sys.path.insert(0, '/working_dir/c_763879e45df5cf45')
from derive_weyl_volume import (
    build_riemann_dS4, build_riemann_ESU,
    build_riemann_electric_weyl, build_riemann_magnetic_weyl,
    compute_diamond_volume_rnc_O2_vec
)

eta = np.diag([-1.0, 1.0, 1.0, 1.0])

def build_riemann_product(k1, k2):
    """Product of two 2D constant-curvature spaces:
    (t, x) with curvature k1 (e.g. dS2 if k1>0, AdS2 if k1<0)
    (y, z) with curvature k2 (e.g. S2 if k2>0, H2 if k2<0)."""
    R = np.zeros((4, 4, 4, 4))
    for a, b in [(0, 1)]:
        R[a,b,a,b] = k1 * eta[a,a] * eta[b,b]
        R[b,a,b,a] = R[a,b,a,b]
        R[a,b,b,a] = -R[a,b,a,b]
        R[b,a,a,b] = -R[a,b,a,b]
    for a, b in [(2, 3)]:
        R[a,b,a,b] = k2 * eta[a,a] * eta[b,b]
        R[b,a,b,a] = R[a,b,a,b]
        R[a,b,b,a] = -R[a,b,a,b]
        R[b,a,a,b] = -R[a,b,a,b]
    return R

def build_riemann_S2_only(k=1.0):
    """R^{1,1} x S^2."""
    return build_riemann_product(0.0, k)

def build_riemann_dS2_only(k=1.0):
    """dS^2 x R^2."""
    return build_riemann_product(k, 0.0)

def build_riemann_dS3_x_R(k=1.0):
    """dS^3 x R (curvature in 0,1,2)."""
    R = np.zeros((4, 4, 4, 4))
    for a in range(3):
        for b in range(3):
            for c in range(3):
                for d in range(3):
                    R[a,b,c,d] = k * (eta[a,c]*eta[b,d] - eta[a,d]*eta[b,c])
    return R

def invariants(R):
    """Return basis vector of all 7 O(tau^4) quadratic curvature invariants
    (for constant R_{abcd} and diamond tangent u = (1,0,0,0)):
    [R^2, R_{00}^2, R*R_{00}, Ric^2, R_{0a}R^a_0, E^2, B^2]"""
    Ric = np.einsum('ac,abcd->bd', eta, R)
    R_sc = float(np.einsum('bd,bd->', eta, Ric))
    R00 = float(Ric[0, 0])
    Ric2 = float(np.einsum('ab,ac,bd,cd->', Ric, eta, eta, Ric))
    # R_{0a} R^a_0 = eta^{ab} R_{0a} R_{0b}
    R0a2 = float(np.einsum('ab,a,b->', eta, Ric[0,:], Ric[0,:]))
    K = float(np.einsum('abcd,ae,bf,cg,dh,efgh->', R, eta, eta, eta, eta, R))
    C2 = K - 2*Ric2 + R_sc**2 / 3.0
    # Electric Weyl E_{ij} = C_{0i0j}
    C = np.zeros((4,4,4,4))
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    C[a,b,c,d] = (R[a,b,c,d]
                        - 0.5*(eta[a,c]*Ric[b,d] - eta[a,d]*Ric[b,c] - eta[b,c]*Ric[a,d] + eta[b,d]*Ric[a,c])
                        + (R_sc/6.0)*(eta[a,c]*eta[b,d] - eta[a,d]*eta[b,c]))
    E = C[0, 1:4, 0, 1:4]
    E2 = float(np.sum(E * E))
    # Since C^2 = 8(E^2 - B^2), B^2 = E^2 - C^2/8
    B2 = E2 - C2 / 8.0
    return np.array([R_sc**2, R00**2, R_sc*R00, Ric2, R0a2, E2, B2])

if __name__ == "__main__":
    names = ["R^2", "R00^2", "R*R00", "Ric^2", "R0a*R^a0", "E^2", "B^2"]

    # Build 10 independent constant-curvature geometries (overdetermined system for 7 unknowns!)
    geoms = [
        ("dS4",       build_riemann_dS4(1.0)),
        ("ESU",       build_riemann_ESU(1.0)),
        ("dS2xR2",    build_riemann_product(1.0, 0.0)),
        ("R11xS2",    build_riemann_product(0.0, 1.0)),
        ("dS2xS2",    build_riemann_product(1.0, 1.0)),
        ("dS2xH2",    build_riemann_product(1.0, -1.0)),
        ("dS3xR",     build_riemann_dS3_x_R(1.0)),
        ("dS4+E",     build_riemann_dS4(1.0) + build_riemann_electric_weyl([1.,-1.,0.])),
        ("E(1,-1,0)", build_riemann_electric_weyl([1., -1., 0.])),
        ("B(1,-1,0)", build_riemann_magnetic_weyl(np.diag([1., -1., 0.]))),
    ]

    A_rows = []
    b_rows = []
    print("=== Computing V(tau)/V0(tau) O(tau^4) on 10 Constant-Curvature Geometries ===")
    for gname, R_mat in geoms:
        inv = invariants(R_mat)
        _, c1, c2 = compute_diamond_volume_rnc_O2_vec(R_mat, tau=1.0, n_theta=16, n_phi=32, n_t=20)
        A_rows.append(inv)
        b_rows.append(c2)
        print(f"{gname:10s}: c1={c1:+.8f}, c2={c2:+.12f} | inv={np.round(inv,2)}")

    A = np.array(A_rows)
    b = np.array(b_rows)
    print(f"\nMatrix A rank: {np.linalg.matrix_rank(A)} (out of {len(names)} basis invariants)")

    # Note: for diagonal static geometries, R0a*R^a0 = -R00^2, so let's add a non-diagonal Ricci boost!
    # Boost dS2xS2 or ESU by a Lorentz boost along x!
    def boost_riemann(R, v=0.5):
        g = 1.0 / np.sqrt(1.0 - v*v)
        L = np.eye(4)
        L[0,0] = g; L[0,1] = -g*v; L[1,0] = -g*v; L[1,1] = g
        return np.einsum('ai,bj,ck,dl,ijkl->abcd', L, L, L, L, R)

    extra_geoms = [
        ("ESU_boost", boost_riemann(build_riemann_ESU(1.0), 0.5)),
        ("S2_boost",  boost_riemann(build_riemann_product(0.0, 1.0), 0.5)),
        ("dS2xS2_b",  boost_riemann(build_riemann_product(1.0, 1.0), 0.6)),
    ]
    for gname, R_mat in extra_geoms:
        inv = invariants(R_mat)
        _, c1, c2 = compute_diamond_volume_rnc_O2_vec(R_mat, tau=1.0, n_theta=16, n_phi=32, n_t=20)
        A_rows.append(inv)
        b_rows.append(c2)
        print(f"{gname:10s}: c1={c1:+.8f}, c2={c2:+.12f} | inv={np.round(inv,2)}")

    A = np.array(A_rows)
    b = np.array(b_rows)
    print(f"\nExtended Matrix A rank: {np.linalg.matrix_rank(A)} (out of {len(names)} basis invariants)")

    coeffs, residuals, rank, svals = np.linalg.lstsq(A, b, rcond=None)
    max_err = np.max(np.abs(A @ coeffs - b))
    print(f"Least-squares fit max residual across ALL {len(b)} geometries: {max_err:.3e}")

    print("\n=== EXACT O(tau^4) Gibbons-Solodukhin Coefficients in 4D (nabla R = 0) ===")
    for nm, val in zip(names, coeffs):
        frac = Fraction(val).limit_denominator(1000000)
        print(f"  {nm:10s}: {val:+.15f}  ≈ {str(frac):>12s}  (diff={abs(val - float(frac)):.2e})")
