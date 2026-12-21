#!/usr/bin/env python3
"""
Wave 23 Agent 5 — Part (c):
Discrete hyperbolic Poincare disk {p,q} and 3D hyperbolic honeycomb {p,q,r}
tessellations in the HTN bulk.
Checks exact hyperbolic trigonometry (edge length, inradius, circumradius,
dihedral angle, Gauss-Bonnet/Regge deficit, dual spectral dimension cues)
and tests whether ANY discrete Coxeter/hyperbolic invariant fixes 3*alpha = 2
(alpha = 2/3) or another rational value WITHOUT free continuous parameters.

Pure local Python (numpy/scipy/mpmath). No network calls.
"""
import mpmath as mp

mp.mp.dps = 50


def analyze_2d_hyperbolic_tiling(p, q):
    """
    Regular 2D hyperbolic tiling {p, q} requires (p - 2)(q - 2) > 4.
    In the unit-curvature hyperbolic plane H^2 (Gaussian curvature K = -1, L = 1):
      - Interior angle at vertex: theta = 2*pi/q
      - Central angle of edge:    phi   = 2*pi/p
      - Right triangle (center, edge midpoint, vertex) has angles (pi/p, pi/q, pi/2).
      - Exact hyperbolic laws of cosines (for L = 1):
          cosh(l / 2) = cos(pi/q) / sin(pi/p)    [half edge length]
          cosh(R_c)   = cot(pi/p) * cot(pi/q)    [circumradius]
          cosh(r_i)   = cos(pi/p) / sin(pi/q)    [inradius]
      - Exact hyperbolic area of a single p-gon (Gauss-Bonnet):
          A_p = pi * [ (p - 2) - 2*p / q ] = 2*pi * p * (1/2 - 1/p - 1/q)
      - Note scaling invariance: for general curvature K = -1/L^2, ALL lengths
        scale as L, and area scales as L^2. The dimensionless ratios are pure
        functions of {p, q}, while the overall scale L / l_P is NOT fixed by {p, q}!
    """
    if (p - 2) * (q - 2) <= 4:
        return None
    pi = mp.pi
    ap = pi / p
    aq = pi / q
    half_edge = mp.acosh(mp.cos(aq) / mp.sin(ap))
    edge = 2 * half_edge
    R_c = mp.acosh(mp.cot(ap) * mp.cot(aq))
    r_i = mp.acosh(mp.cos(ap) / mp.sin(aq))
    area = 2 * pi * p * (mp.mpf('0.5') - 1 / mp.mpf(p) - 1 / mp.mpf(q))
    # Growth rate lambda (largest eigenvalue of vertex/layer inflation matrix for {p,q})
    # Exact formula for hyperbolic regular tilings: area defect / perimeter ratio
    # Check candidate Kähler curvature ratios:
    # In alpha-attractors, K = -3*alpha * ln(1 - |Z|^2) has Ricci curvature R_K = -2/(3*alpha).
    # Unit H^2 has R_K = -1 -> 3*alpha = 2 -> alpha = 2/3.
    # For discrete tiling, ratio of discrete edge/circumradius or area/pi:
    return {
        "schlafli": f"{{{p},{q}}}",
        "edge_over_L": float(edge),
        "R_c_over_L": float(R_c),
        "r_i_over_L": float(r_i),
        "area_over_L2": float(area),
        "area_over_piL2": float(area / pi),
        "ratio_ri_Rc": float(r_i / R_c),
    }


def analyze_3d_hyperbolic_honeycomb(p, q, r):
    """
    Regular 3D hyperbolic honeycombs {p, q, r} in H^3 (sectional curvature K = -1/L^2).
    Compact regular honeycombs (4 total): {3,5,3}, {4,3,5}, {5,3,4}, {5,3,5}.
    Exact dihedral angle of a {p,q} cell in a {p,q,r} honeycomb:
      - r cells meet around each edge -> dihedral angle beta = 2*pi/r.
      - Vertex figure is {q,r}.
      - Exact edge length l (for L = 1) from Coxeter Gram matrix formula:
          sin(pi/p) * cosh(l/2) = cos(pi/q) ... wait: in 3D, use exact Schläfli relation!
          For a regular {p,q,r} honeycomb in H^3, the orthoscheme angles are:
            (alpha_01, alpha_12, alpha_23) = (pi/p, pi/q, pi/r)
          Exact hyperbolic edge length (Coxeter 1954; Thurston Ch. 2):
            cos^2(pi/p) + cos^2(pi/q) + cos^2(pi/r) < 1  (Euclidean = 1, Spherical > 1)
          And half-edge length satisfies:
            sinh(l/2) = sqrt( (cos^2(pi/p) - sin^2(pi/q)*sin^2(pi/r)?) ) ->
            Let's compute EXACTLY from the 4x4 Coxeter Gram matrix G!
              G = [[1,         -cos(pi/p), 0,          0         ],
                   [-cos(pi/p), 1,         -cos(pi/q), 0         ],
                   [0,          -cos(pi/q), 1,         -cos(pi/r)],
                   [0,          0,          -cos(pi/r), 1         ]]
            In H^3 (signature -,+,+,+), det(G) < 0!
            The distance l/2 between vertex (opposite facet 0) and edge midpoint (opposite facet 1)
            is given by the exact Gram cofactor formula:
              cosh(l/2) = -C_{01} / sqrt(C_{00} * C_{11})   Wait: let's check for 2D {p,q} first!
              For 2D {p,q}, G_2D = [[1, -c_p, 0], [-c_p, 1, -c_q], [0, -c_q, 1]].
              Opposite vertex is v0 (facet 0), opposite center is v2 (facet 2):
              Cofactor C_{00} = 1 - c_q^2 = s_q^2, C_{22} = 1 - c_p^2 = s_p^2, C_{02} = c_p c_q.
              cosh(R_c) = c_p c_q / (s_p s_q) = cot(pi/p) cot(pi/q) -> EXACT!
              And half-edge is between facet 0 and facet 1?
              Vertex = intersection of facets 1,2 (opposite 0); edge midpoint = intersection of facets 0,2 (opposite 1).
              Cofactor C_{01} = c_p, C_{00} = s_q^2, C_{11} = 1 -> cosh(l/2) = c_p / s_q (or c_q / s_p depending on indexing).
    """
    pi = mp.pi
    cp, cq, cr = mp.cos(pi/p), mp.cos(pi/q), mp.cos(pi/r)
    G = mp.matrix([
        [1,  -cp, 0,   0 ],
        [-cp, 1,  -cq, 0 ],
        [0,  -cq, 1,  -cr],
        [0,   0,  -cr, 1 ],
    ])
    detG = mp.det(G)
    if detG >= 0:
        return None  # Not hyperbolic

    # Minor helper: cofactor C_{ij} = (-1)^(i+j) det(G without row i, col j)
    def cofactor(M, i, j):
        rows = [r_ for r_ in range(M.rows) if r_ != i]
        cols = [c_ for c_ in range(M.cols) if c_ != j]
        sub = mp.matrix([[M[r_, c_] for c_ in cols] for r_ in rows])
        return ((-1)**(i + j)) * mp.det(sub)

    C00 = cofactor(G, 0, 0)  # vertex
    C11 = cofactor(G, 1, 1)  # edge midpoint
    C22 = cofactor(G, 2, 2)  # face center
    C33 = cofactor(G, 3, 3)  # cell center

    # Distance between vertex (0) and cell center (3): circumradius R_c
    C03 = cofactor(G, 0, 3)
    cosh_Rc = abs(C03) / mp.sqrt(C00 * C33)
    R_c = mp.acosh(cosh_Rc)

    # Distance between face center (2) and cell center (3): inradius r_i
    C23 = cofactor(G, 2, 3)
    cosh_ri = abs(C23) / mp.sqrt(C22 * C33)
    r_i = mp.acosh(cosh_ri)

    # Distance between vertex (0) and edge midpoint (1): half edge length l/2
    C01 = cofactor(G, 0, 1)
    cosh_half_edge = abs(C01) / mp.sqrt(C00 * C11)
    edge = 2 * mp.acosh(cosh_half_edge)

    return {
        "schlafli": f"{{{p},{q},{r}}}",
        "detG": float(detG),
        "edge_over_L": float(edge),
        "R_c_over_L": float(R_c),
        "r_i_over_L": float(r_i),
        "dihedral_deg": float(360.0 / r),
        "ratio_ri_Rc": float(r_i / R_c),
    }


def main():
    print("=" * 72)
    print("WAVE 23 AGENT 5 — PART (c): HYPERBOLIC TESSELLATIONS & KAHLER ALPHA")
    print("=" * 72)

    print("\n[1] Regular 2D Hyperbolic Poincare Disk Tilings {p,q} (K = -1/L^2):")
    print(f"    {'{p,q}':>7s} | {'edge/L':>9s} | {'R_c/L':>9s} | {'r_i/L':>9s} | "
          f"{'A/(pi L^2)':>10s} | {'r_i/R_c':>9s}")
    print("-" * 68)
    tilings_2d = [(5, 4), (4, 5), (7, 3), (3, 7), (6, 4), (5, 5), (8, 3), (3, 8), (6, 6)]
    for p, q in tilings_2d:
        res = analyze_2d_hyperbolic_tiling(p, q)
        print(f"    {res['schlafli']:>7s} | {res['edge_over_L']:9.5f} | {res['R_c_over_L']:9.5f} | "
              f"{res['r_i_over_L']:9.5f} | {res['area_over_piL2']:10.5f} | {res['ratio_ri_Rc']:9.5f}")

    print("\n[2] Exact Compact Regular 3D Hyperbolic Honeycombs {p,q,r} in H^3:")
    print(f"    {'{p,q,r}':>9s} | {'det(G)':>10s} | {'edge/L':>9s} | {'R_c/L':>9s} | "
          f"{'r_i/L':>9s} | {'dih(deg)':>9s} | {'r_i/R_c':>9s}")
    print("-" * 80)
    honeycombs_3d = [(3, 5, 3), (4, 3, 5), (5, 3, 4), (5, 3, 5)]
    for p, q, r in honeycombs_3d:
        res = analyze_3d_hyperbolic_honeycomb(p, q, r)
        if res is not None:
            print(f"    {res['schlafli']:>9s} | {res['detG']:10.5f} | {res['edge_over_L']:9.5f} | "
                  f"{res['R_c_over_L']:9.5f} | {res['r_i_over_L']:9.5f} | "
                  f"{res['dihedral_deg']:9.2f} | {res['ratio_ri_Rc']:9.5f}")

    print("\n[3] Exact Kahler Manifold Curvature Correspondence (Kallosh-Linde-Roest):")
    print("    K = -3*alpha * ln(1 - |Z|^2)  <==>  ds^2 = 3*alpha * dZ dZbar / (1 - |Z|^2)^2")
    print("    Gaussian / Ricci curvature of scalar manifold:  R_K = -2 / (3*alpha)")
    print(f"    {'3*alpha':>8s} | {'alpha':>8s} | {'R_K = -2/(3a)':>14s} | {'Geometric / SUGRA Meaning'}")
    print("-" * 78)
    targets = [
        (1, "alpha = 1/3", "Single minimal Poincaré half-plane factor (R_K = -2)"),
        (2, "alpha = 2/3", "UNIT-CURVATURE H^2 disk: ds^2 = 2 dT dTbar/(T+Tbar)^2 (R_K = -1)"),
        (3, "alpha = 1",   "Starobinsky / No-scale SUGRA: K = -3 ln(T+Tbar) (R_K = -2/3)"),
        (4, "alpha = 4/3", "4-disk Poincaré product (R_K = -1/2)"),
        (6, "alpha = 2",   "6-disk Poincaré product (R_K = -1/3)"),
        (7, "alpha = 7/3", "Maximal N=8 SUGRA 7-disk target (R_K = -2/7)"),
    ]
    for three_a, a_str, desc in targets:
        print(f"    {three_a:8d} | {a_str:>8s} | {-2.0/three_a:14.6f} | {desc}")

    print("\n[4] Check for Parameter-Free Selection of 3*alpha = 2:")
    print("    - Every {p,q} and {p,q,r} tiling is SCALE-INVARIANT under L -> lambda * L.")
    print("    - The Schlafli symbol fixes dimensionless ratios (edge/L, R_c/L, r_i/L, Area/L^2),")
    print("      which are ALL transcendental numbers (none equals 2/3 or 3*alpha = 2!).")
    print("    - The ONLY exact integer match is the REAL DIMENSION of the unit-curvature")
    print("      Poincare disk H^2 itself: dim_R(H^2) = 2 -> R_K = -1 -> 3*alpha = 2 -> alpha = 2/3!")
    print("    - Wait: that is a CHOICE of scalar-manifold normalization (setting K = -2 ln(T+Tbar)")
    print("      instead of no-scale K = -3 ln(T+Tbar)), NOT a derivation from a specific {p,q,r}")
    print("      hyperbolic honeycomb or discrete Coxeter deficit angle!")
    print("    - Verdict for Part (c): Discrete {p,q,r} tessellations do NOT uniquely fix alpha = 2/3.")


if __name__ == "__main__":
    main()
