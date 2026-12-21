import sympy as sp

r = sp.Symbol('r')
aTG, aSG, aVG = sp.symbols('aTG aSG aVG')
aSM, aDM, aV1M, aV2M = sp.symbols('aSM aDM aV1M aV2M')
NS, ND, NV = sp.symbols('NS ND NV')

# From Alkofer (2018) arXiv:1809.06162v1 eqs. (10a)-(10c), with 1/(4*pi)^2 removed (rescaled phi):
T_scalar = (NS / 2) * (1 + (aSM + sp.Rational(1, 4))*r) * (1 + (aSM + sp.Rational(1, 6))*r) / (1 + aSM*r)
T_dirac = -2 * ND * (1 + (aDM + sp.Rational(1, 6))*r)
T_vector = (NV / 2) * (
    3 * (1 + (aV1M + sp.Rational(1, 6))*r) * (1 + (aV1M + sp.Rational(1, 12))*r) / (1 + (aV1M + sp.Rational(1, 4))*r)
    - (1 + (aV2M + sp.Rational(1, 2))*r) * (1 + (aV2M - sp.Rational(1, 12))*r) / (1 + aV2M*r)
)

for name, subs in [
    ("Type II", {aSM: 0, aDM: sp.Rational(-1, 4), aV1M: sp.Rational(-1, 4), aV2M: 0}),
    ("Type I",  {aSM: 0, aDM: 0, aV1M: 0, aV2M: 0}),
]:
    print(f"=== {name} Matter Contributions (rescaled by (4*pi)^2) ===")
    for label, expr in [("scalar", T_scalar), ("dirac", T_dirac), ("vector", T_vector)]:
        s = sp.series(expr.subs(subs), r, 0, 4).removeO()
        coeffs = [sp.simplify(sp.Poly(s, r).nth(k)) for k in range(4)]
        print(f"  T_{label:6s}: r^0={coeffs[0]}, r^1={coeffs[1]}, r^2={coeffs[2]}, r^3={coeffs[3]}")
    total = sp.series((T_scalar + T_dirac + T_vector).subs(subs), r, 0, 4).removeO()
    tcoeffs = [sp.collect(sp.expand(sp.Poly(total, r).nth(k)), [NS, ND, NV]) for k in range(4)]
    print("  TOTAL:")
    for k in range(4):
        print(f"    r^{k}: {tcoeffs[k]}")
    print()
