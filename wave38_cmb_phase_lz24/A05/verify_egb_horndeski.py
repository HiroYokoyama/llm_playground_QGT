"""
Verify exact KYY (2011) Horndeski quadratic action functions (G_T, F_T, Theta, Sigma, G_S, F_S)
for Einstein-Gauss-Bonnet (EGB) gravity:
    S = int d^4x sqrt(-g) [ (M_P^2/2) R - (1/2)(nabla phi)^2 - V(phi) - (1/8) xi(phi) G ]
Note: In KYY (2011) convention, +xi_KYY(phi) G => xi_KYY = -(1/8) xi(phi).
We set M_P = 1.
"""
import numpy as np


def kyy_egb_functions(H, Hdot, phi, phidot, phiddot, V, Vp, xi, xip, xipp, xippp, xipppp):
    """
    Compute exact KYY (2011) functions directly from G2, G3, G4, G5 (Eq. 44).
    """
    X = 0.5 * phidot**2
    if X < 1e-300:
        raise ValueError("X=0 singular in ln(X) representation; use simplified form.")
    lnX = np.log(X)
    # KYY convention: S_GB = +int sqrt(-g) xi_KYY G, so for -(1/8) xi G:
    k = -0.125
    g1 = k * xip
    g2 = k * xipp
    g3 = k * xippp
    g4 = k * xipppp

    # G2 = X - V + 8 g4 X^2 (3 - lnX)
    G2X = 1.0 + 8.0 * g4 * X * (5.0 - 2.0 * lnX)
    G2XX = 8.0 * g4 * (3.0 - 2.0 * lnX)

    # G3 = 4 g3 X (7 - 3 lnX)
    G3X = 4.0 * g3 * (4.0 - 3.0 * lnX)
    G3XX = -12.0 * g3 / X
    G3p = 4.0 * g4 * X * (7.0 - 3.0 * lnX)
    G3pX = 4.0 * g4 * (4.0 - 3.0 * lnX)

    # G4 = 1/2 + 4 g2 X (2 - lnX)
    G4 = 0.5 + 4.0 * g2 * X * (2.0 - lnX)
    G4X = 4.0 * g2 * (1.0 - lnX)
    G4XX = -4.0 * g2 / X
    G4p = 4.0 * g3 * X * (2.0 - lnX)
    G4pX = 4.0 * g3 * (1.0 - lnX)
    G4pXX = -4.0 * g3 / X

    # G5 = -4 g1 lnX
    G5X = -4.0 * g1 / X
    G5XX = 4.0 * g1 / (X**2)
    G5p = -4.0 * g2 * lnX
    G5pX = -4.0 * g2 / X
    G5pXX = 4.0 * g2 / (X**2)

    # Tensor coefficients (KYY Eq. 16-17)
    G_T = 2.0 * (G4 - 2.0 * X * G4X - X * (H * phidot * G5X - G5p))
    F_T = 2.0 * (G4 - X * (phiddot * G5X + G5p))

    # Theta (KYY Eq. 29)
    Theta = (
        -phidot * X * G3X
        + 2.0 * H * G4
        - 8.0 * H * X * G4X
        - 8.0 * H * X**2 * G4XX
        + phidot * G4p
        + 2.0 * X * phidot * G4pX
        - H**2 * phidot * (5.0 * X * G5X + 2.0 * X**2 * G5XX)
        + 2.0 * H * X * (3.0 * G5p + 2.0 * X * G5pX)
    )

    # Sigma (KYY Eq. 28)
    Sigma = (
        X * G2X
        + 2.0 * X**2 * G2XX
        + 12.0 * H * phidot * X * G3X
        + 6.0 * H * phidot * X**2 * G3XX
        - 2.0 * X * G3p
        - 2.0 * X**2 * G3pX
        - 6.0 * H**2 * G4
        + 6.0 * H**2 * (7.0 * X * G4X + 16.0 * X**2 * G4XX + 4.0 * X**3 * G4XXX_zero(0.0))
    )
    # Wait: include exact G4XXX = 4 g2 / X^2, G4pXX, G5XXX = -8 g1 / X^3, G5pXX!
    G4XXX = 4.0 * g2 / (X**2)
    G5XXX = -8.0 * g1 / (X**3)
    Sigma = (
        X * G2X
        + 2.0 * X**2 * G2XX
        + 12.0 * H * phidot * X * G3X
        + 6.0 * H * phidot * X**2 * G3XX
        - 2.0 * X * G3p
        - 2.0 * X**2 * G3pX
        - 6.0 * H**2 * G4
        + 6.0 * H**2 * (7.0 * X * G4X + 16.0 * X**2 * G4XX + 4.0 * X**3 * G4XXX)
        - 6.0 * H * phidot * (G4p + 5.0 * X * G4pX + 2.0 * X**2 * G4pXX)
        + 2.0 * H**3 * phidot * (15.0 * X * G5X + 13.0 * X**2 * G5XX + 2.0 * X**3 * G5XXX)
        - 6.0 * H**2 * X * (6.0 * G5p + 9.0 * X * G5pX + 2.0 * X**2 * G5pXX)
    )

    return G_T, F_T, Theta, Sigma


def G4XXX_zero(x):
    return x


def exact_simplified_egb(H, Hdot, phidot, phiddot, xip, xipp):
    """
    Exact simplified expressions for EGB action -(1/8) xi(phi) G (M_P = 1).
    """
    xidot = xip * phidot
    xiddot = xipp * phidot**2 + xip * phiddot
    G_T = 1.0 - H * xidot
    F_T = 1.0 - xiddot
    Theta = H * (1.0 - 1.5 * H * xidot)
    Sigma = 0.5 * phidot**2 - 3.0 * H**2 + 6.0 * H**3 * xidot
    return G_T, F_T, Theta, Sigma


if __name__ == "__main__":
    # Random test point (all lnX, g2, g3, g4 terms MUST cancel identically!)
    rng = np.random.default_rng(42)
    for i in range(5):
        H = rng.uniform(0.1, 2.0)
        Hdot = rng.uniform(-0.5, 0.1)
        phi = rng.uniform(0.5, 5.0)
        phidot = rng.uniform(-1.5, 1.5)
        if abs(phidot) < 0.05:
            phidot = 0.3
        phiddot = rng.uniform(-1.0, 1.0)
        V = rng.uniform(0.1, 3.0)
        Vp = rng.uniform(-1.0, 1.0)
        xi = rng.uniform(-10.0, 10.0)
        xip = rng.uniform(-5.0, 5.0)
        xipp = rng.uniform(-3.0, 3.0)
        xippp = rng.uniform(-2.0, 2.0)
        xipppp = rng.uniform(-1.0, 1.0)

        a = kyy_egb_functions(H, Hdot, phi, phidot, phiddot, V, Vp, xi, xip, xipp, xippp, xipppp)
        b = exact_simplified_egb(H, Hdot, phidot, phiddot, xip, xipp)
        diffs = [abs(x - y) for x, y in zip(a, b)]
        print(f"Test {i}: diffs (G_T, F_T, Theta, Sigma) = {[f'{d:.2e}' for d in diffs]}")
