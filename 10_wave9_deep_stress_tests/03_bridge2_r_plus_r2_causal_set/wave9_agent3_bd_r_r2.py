#!/usr/bin/env python3
"""
Wave 9 Agent 3: Bridge Conjecture 2 (Causal-Set R + R^2 Effective Action Matching Verifier)

Matched-volume (V_4 = 2*pi/3) 4D de Sitter causal diamonds across H in {0.0, 0.6, 1.0, 1.4}
at N_exp = 4000, M = 6 realizations per H, l_eps = 0.35.
Uses verified float32 BLAS C @ C for exact interval cardinalities.
"""

import json
import time
import numpy as np
from scipy import integrate, optimize, stats

# Parameters
V4_TARGET = 2.0 * np.pi / 3.0
N_EXP = 4000
M_REAL = 6
L_EPS = 0.35
H_LIST = [0.0, 0.6, 1.0, 1.4]
CORE_FRACS = [0.55, 0.70]

RHO = N_EXP / V4_TARGET
L_DISC = RHO ** (-0.25)
EPS = (L_DISC / L_EPS) ** 4  # = V4 / (N_EXP * L_EPS^4)
PREF_R = 8.0 / (np.sqrt(6.0) * L_EPS ** 2)  # -2 * 4 / (sqrt(6) * l_eps^2)

print(f"=== Simulation Configuration ===")
print(f"V4_target = {V4_TARGET:.8f}")
print(f"N_exp     = {N_EXP}, M = {M_REAL} per H")
print(f"rho       = {RHO:.6f}, l_disc = {L_DISC:.6f}")
print(f"l_eps     = {L_EPS:.4f}, k = 1/l_eps = {1.0/L_EPS:.6f}")
print(f"eps       = {EPS:.8f} (l_disc / l_eps = {L_DISC/L_EPS:.4f})")
print(f"pref_R    = {PREF_R:.6f}")
print()


def ds_diamond_volume_from_lambda(lam: float, H: float) -> float:
    """
    Exact 4-volume of a causal diamond in flat-sliced dS_4 with Hubble H,
    parameterized by u = -H*eta in [1, lam] (so eta in [-lam/H, -1/H]).
    V_4 = (4*pi / (3*H^4)) * int_1^lam min(lam - u, u - 1)^3 / u^4 du.
    """
    u_mid = 0.5 * (1.0 + lam)
    i1, _ = integrate.quad(lambda u: ((u - 1.0) ** 3) / (u ** 4), 1.0, u_mid, epsabs=1e-13, epsrel=1e-13)
    i2, _ = integrate.quad(lambda u: ((lam - u) ** 3) / (u ** 4), u_mid, lam, epsabs=1e-13, epsrel=1e-13)
    return (4.0 * np.pi / (3.0 * H ** 4)) * (i1 + i2)


def solve_ds_diamond(H: float, V4_target: float = V4_TARGET):
    """Return (eta1, eta2, lam, T_proper) for matched-volume diamond."""
    if H == 0.0:
        T = (24.0 * V4_target / np.pi) ** 0.25
        return -0.5 * T, 0.5 * T, 1.0, T
    # Bracket lambda > 1
    lo = 1.0 + 1e-6
    hi = 2.0
    while ds_diamond_volume_from_lambda(hi, H) < V4_target:
        hi *= 2.0
    lam = optimize.brentq(lambda l: ds_diamond_volume_from_lambda(l, H) - V4_target, lo, hi, xtol=1e-13)
    eta1 = -lam / H
    eta2 = -1.0 / H
    T_proper = np.log(lam) / H
    return eta1, eta2, lam, T_proper


def build_u_cdf_table(H: float, lam: float, n_grid: int = 4000):
    """Precompute exact CDF of conformal coordinate eta in [eta1, eta2] for sampling."""
    if H == 0.0:
        eta1, eta2 = -1.0, 1.0
        etas = np.linspace(eta1, eta2, n_grid)
        r = np.minimum(etas - eta1, eta2 - etas)
        pdf = r ** 3
    else:
        eta1, eta2 = -lam / H, -1.0 / H
        etas = np.linspace(eta1, eta2, n_grid)
        r = np.minimum(etas - eta1, eta2 - etas)
        pdf = (r ** 3) / ((H * etas) ** 4)
    # Trapezoidal cumulative integral
    cdf = np.zeros_like(etas)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(etas))
    cdf /= cdf[-1]
    return etas, cdf


def sample_diamond_points(N: int, H: float, eta1: float, eta2: float, etas_grid, cdf_grid, rng):
    """Exact Poisson sprinkling of N points in the causal diamond."""
    u_rand = rng.random(N)
    eta = np.interp(u_rand, cdf_grid, etas_grid)
    r_max = np.minimum(eta - eta1, eta2 - eta)
    # Uniform in 3-ball of radius r_max
    rad = r_max * (rng.random(N) ** (1.0 / 3.0))
    cos_th = 2.0 * rng.random(N) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th ** 2))
    phi = 2.0 * np.pi * rng.random(N)
    x = rad * sin_th * np.cos(phi)
    y = rad * sin_th * np.sin(phi)
    z = rad * cos_th
    # Sort by conformal time eta (topological order)
    order = np.argsort(eta)
    return np.column_stack([eta[order], x[order], y[order], z[order]])


def compute_bd_curvature_all(pts: np.ndarray, eps: float = EPS):
    """
    Build causal matrix C (float32, strictly upper triangular: C[i,j]=1 iff i precedes j),
    compute exact interval cardinalities N_mat = C @ C via float32 BLAS,
    and evaluate smeared 4D BD curvature estimator R_hat(x) for every element x.
    """
    N = pts.shape[0]
    eta = pts[:, 0].astype(np.float64)
    xyz = pts[:, 1:].astype(np.float64)

    # Pairwise conformal time difference dt[i, j] = eta[j] - eta[i]
    # Because pts is sorted by eta, i < j => dt[i, j] >= 0.
    dt = eta[None, :] - eta[:, None]
    # Spatial distance squared dr2[i, j]
    r2 = np.sum(xyz ** 2, axis=1)
    dr2 = r2[:, None] + r2[None, :] - 2.0 * (xyz @ xyz.T)
    np.maximum(dr2, 0.0, out=dr2)

    # Strictly causal relation: dt > sqrt(dr2) <=> dt > 0 and dt^2 > dr2
    C = ((dt > 0.0) & (dt * dt > dr2)).astype(np.float32)
    np.fill_diagonal(C, 0.0)

    # Exact interval cardinalities via float32 BLAS C @ C
    # For N ~ 4000, max cardinality <= 4000 << 2^24 = 16,777,216 (exact in float32!)
    N_mat = C @ C

    # Precompute f_4(n, eps) lookup table for n = 0 .. N
    ns = np.arange(N + 1, dtype=np.float64)
    om = 1.0 - eps
    q = eps / om
    qn = q * ns
    f_tab = (om ** ns) * (
        1.0
        - 9.0 * qn
        + 8.0 * q * q * ns * (ns - 1.0)
        - (4.0 / 3.0) * (q ** 3) * ns * (ns - 1.0) * (ns - 2.0)
    )

    # Sum over past elements y prec x (i.e. column x of C, with n = N_mat[y, x])
    # To avoid allocating a huge float64 copy of N_mat, accumulate column-wise in chunks
    R_hat = np.empty(N, dtype=np.float64)
    chunk = 256
    for j0 in range(0, N, chunk):
        j1 = min(N, j0 + chunk)
        c_blk = C[:, j0:j1]
        n_blk = N_mat[:, j0:j1].astype(np.int32)
        f_blk = f_tab[n_blk]
        # Zero out non-causal entries
        s = np.sum(c_blk * f_blk, axis=0)
        R_hat[j0:j1] = PREF_R * (1.0 - eps * s)

    return R_hat, C


def core_mask_subdiam(pts: np.ndarray, eta1: float, eta2: float, frac: float):
    """Concentric conformal sub-diamond of linear fraction `frac`."""
    eta_m = 0.5 * (eta1 + eta2)
    h = 0.5 * (eta2 - eta1)
    eta = pts[:, 0]
    r = np.sqrt(np.sum(pts[:, 1:] ** 2, axis=1))
    return (np.abs(eta - eta_m) + r) <= (frac * h)


def run_all():
    t0_all = time.time()
    rng_master = np.random.default_rng(20261221)

    summary = {
        "config": {
            "V4_target": V4_TARGET,
            "N_exp": N_EXP,
            "M": M_REAL,
            "l_eps": L_EPS,
            "k_eff": 1.0 / L_EPS,
            "rho": RHO,
            "l_disc": L_DISC,
            "eps": EPS,
            "H_list": H_LIST,
            "core_fracs": CORE_FRACS,
        },
        "diamonds": {},
        "results": {},
    }

    for H in H_LIST:
        t0_h = time.time()
        eta1, eta2, lam, T_prop = solve_ds_diamond(H)
        etas_grid, cdf_grid = build_u_cdf_table(H, lam)
        summary["diamonds"][str(H)] = {
            "eta1": eta1,
            "eta2": eta2,
            "lambda": lam,
            "T_proper": T_prop,
            "R_exact": 12.0 * H ** 2,
            "R2_exact": 144.0 * H ** 4,
            "H2_leps2": (H * L_EPS) ** 2,
        }
        print(f"--- H = {H:.2f} | R = {12*H**2:.4f} | R^2 = {144*H**4:.4f} | (H*l_eps)^2 = {(H*L_EPS)**2:.4f} | lam = {lam:.4f} | T_prop = {T_prop:.4f} ---")

        real_data = {f: [] for f in CORE_FRACS}
        for m in range(M_REAL):
            N_act = int(rng_master.poisson(N_EXP))
            pts = sample_diamond_points(N_act, H, eta1, eta2, etas_grid, cdf_grid, rng_master)
            R_hat, _ = compute_bd_curvature_all(pts)

            for f in CORE_FRACS:
                mask = core_mask_subdiam(pts, eta1, eta2, f)
                Rc = R_hat[mask]
                nc = int(Rc.size)
                r_mean = float(np.mean(Rc))
                r_var_elem = float(np.var(Rc, ddof=1))
                r_std_elem = float(np.sqrt(r_var_elem))
                # Element-level jackknife variance of the sample mean r_mean = s_elem^2 / nc
                r_var_jack_elem = r_var_elem / nc
                r2_naive = float(np.mean(Rc ** 2))
                r2_varsub_elem = r_mean ** 2 - r_var_jack_elem
                real_data[f].append({
                    "m": m,
                    "N_act": N_act,
                    "N_core": nc,
                    "R_core": r_mean,
                    "var_elem": r_var_elem,
                    "std_elem": r_std_elem,
                    "var_jack_elem": r_var_jack_elem,
                    "R2_naive": r2_naive,
                    "R2_varsub_elem": r2_varsub_elem,
                })

        summary["results"][str(H)] = {}
        for f in CORE_FRACS:
            arr = real_data[f]
            R_vals = np.array([d["R_core"] for d in arr])
            nc_vals = np.array([d["N_core"] for d in arr])
            var_elem_vals = np.array([d["var_elem"] for d in arr])
            var_jack_elem_vals = np.array([d["var_jack_elem"] for d in arr])
            r2_naive_vals = np.array([d["R2_naive"] for d in arr])
            r2_varsub_elem_vals = np.array([d["R2_varsub_elem"] for d in arr])

            # Ensemble statistics
            R_ens = float(np.mean(R_vals))
            R_sem = float(np.std(R_vals, ddof=1) / np.sqrt(M_REAL))
            # Ensemble-level leave-one-out jackknife variance of R_ens
            loo_means = np.array([np.mean(np.delete(R_vals, i)) for i in range(M_REAL)])
            var_jack_ens = float(((M_REAL - 1) / M_REAL) * np.sum((loo_means - R_ens) ** 2))
            R2_varsub_ens = float(R_ens ** 2 - var_jack_ens)
            # Uncertainty on R2_varsub_ens via leave-one-out jackknife
            # (or std of per-realization R2_varsub_elem / sqrt(M))
            R2_varsub_elem_mean = float(np.mean(r2_varsub_elem_vals))
            R2_varsub_elem_sem = float(np.std(r2_varsub_elem_vals, ddof=1) / np.sqrt(M_REAL))
            R2_naive_mean = float(np.mean(r2_naive_vals))
            R2_naive_sem = float(np.std(r2_naive_vals, ddof=1) / np.sqrt(M_REAL))
            var_elem_mean = float(np.mean(var_elem_vals))
            var_jack_elem_mean = float(np.mean(var_jack_elem_vals))

            summary["results"][str(H)][f"f{f:.2f}"] = {
                "N_core_mean": float(np.mean(nc_vals)),
                "R_core_mean": R_ens,
                "R_core_sem": R_sem,
                "R_core_std_M": float(np.std(R_vals, ddof=1)),
                "var_elem_mean": var_elem_mean,
                "std_elem_mean": float(np.sqrt(var_elem_mean)),
                "var_jack_elem_mean": var_jack_elem_mean,
                "var_jack_ens": var_jack_ens,
                "R2_naive_mean": R2_naive_mean,
                "R2_naive_sem": R2_naive_sem,
                "R2_varsub_elem_mean": R2_varsub_elem_mean,
                "R2_varsub_elem_sem": R2_varsub_elem_sem,
                "R2_varsub_ens": R2_varsub_ens,
                "per_realization": arr,
            }
            print(
                f"  f={f:.2f}: N_c={np.mean(nc_vals):.1f} | "
                f"<R>={R_ens:+.4f} +/- {R_sem:.4f} (exact {12*H**2:.2f}) | "
                f"sigma_elem^2={var_elem_mean:.1f} | "
                f"R2_naive={R2_naive_mean:.1f} | "
                f"R2_vsub_elem={R2_varsub_elem_mean:+.2f} +/- {R2_varsub_elem_sem:.2f} | "
                f"R2_vsub_ens={R2_varsub_ens:+.2f} (exact {144*H**4:.2f})"
            )
        print(f"  elapsed: {time.time() - t0_h:.2f}s")

    # Scaling fits
    print("\n=== SCALING FITS & NOISE-BIAS AUDIT ===")
    summary["fits"] = {}
    R_exact = np.array([12.0 * h ** 2 for h in H_LIST])
    R2_exact = np.array([144.0 * h ** 4 for h in H_LIST])

    for f in CORE_FRACS:
        fk = f"f{f:.2f}"
        R_obs = np.array([summary["results"][str(h)][fk]["R_core_mean"] for h in H_LIST])
        R_sem = np.array([summary["results"][str(h)][fk]["R_core_sem"] for h in H_LIST])
        dR_obs = R_obs - R_obs[0]

        R2_naive = np.array([summary["results"][str(h)][fk]["R2_naive_mean"] for h in H_LIST])
        R2_ve = np.array([summary["results"][str(h)][fk]["R2_varsub_elem_mean"] for h in H_LIST])
        R2_ve_sem = np.array([summary["results"][str(h)][fk]["R2_varsub_elem_sem"] for h in H_LIST])
        R2_ens = np.array([summary["results"][str(h)][fk]["R2_varsub_ens"] for h in H_LIST])

        # Linear fit: R_obs = a * R_exact + b
        lr_R = stats.linregress(R_exact, R_obs)
        # Quadratic fit: R_obs = b0 + b1 * R_exact + b2 * R_exact^2
        q_R = np.polyfit(R_exact, R_obs, 2)

        # Minkowski-subtracted R_obs: dR_obs vs R_exact (forced through origin & free)
        lr_dR = stats.linregress(R_exact, dR_obs)

        # Linear fit on R^2 estimators vs R^2_exact
        lr_R2_naive = stats.linregress(R2_exact, R2_naive)
        lr_R2_ve = stats.linregress(R2_exact, R2_ve)
        lr_R2_ens = stats.linregress(R2_exact, R2_ens)

        # Also check delta R_core(H)^2 - var_jack_ens(H) - var_jack_ens(0)
        var_j_ens = np.array([summary["results"][str(h)][fk]["var_jack_ens"] for h in H_LIST])
        dR2_ens = dR_obs ** 2 - (var_j_ens + var_j_ens[0])
        lr_dR2_ens = stats.linregress(R2_exact, dR2_ens)

        summary["fits"][fk] = {
            "R_vs_Rexact": {"slope": float(lr_R.slope), "intercept": float(lr_R.intercept), "r2": float(lr_R.rvalue ** 2), "stderr": float(lr_R.stderr)},
            "R_quad_fit_coeffs_R2_R_1": [float(x) for x in q_R],
            "dR_vs_Rexact": {"slope": float(lr_dR.slope), "intercept": float(lr_dR.intercept), "r2": float(lr_dR.rvalue ** 2), "stderr": float(lr_dR.stderr)},
            "R2_naive_vs_R2exact": {"slope": float(lr_R2_naive.slope), "intercept": float(lr_R2_naive.intercept), "r2": float(lr_R2_naive.rvalue ** 2), "stderr": float(lr_R2_naive.stderr)},
            "R2_varsub_elem_vs_R2exact": {"slope": float(lr_R2_ve.slope), "intercept": float(lr_R2_ve.intercept), "r2": float(lr_R2_ve.rvalue ** 2), "stderr": float(lr_R2_ve.stderr)},
            "R2_varsub_ens_vs_R2exact": {"slope": float(lr_R2_ens.slope), "intercept": float(lr_R2_ens.intercept), "r2": float(lr_R2_ens.rvalue ** 2), "stderr": float(lr_R2_ens.stderr)},
            "dR2_varsub_ens_vs_R2exact": {"slope": float(lr_dR2_ens.slope), "intercept": float(lr_dR2_ens.intercept), "r2": float(lr_dR2_ens.rvalue ** 2), "stderr": float(lr_dR2_ens.stderr)},
        }

        print(f"\n[{fk}]")
        print(f"  <R_core> = {lr_R.slope:.4f} * R + ({lr_R.intercept:+.4f}), R^2_fit = {lr_R.rvalue**2:.6f}, slope_se = {lr_R.stderr:.4f}")
        print(f"  <R_core> quad fit: {q_R[0]:+.5f}*R^2 + {q_R[1]:+.4f}*R + ({q_R[2]:+.4f})")
        print(f"  <R2_naive> = {lr_R2_naive.slope:.4f} * R^2 + ({lr_R2_naive.intercept:+.1f}), R^2_fit = {lr_R2_naive.rvalue**2:.6f}, slope_se = {lr_R2_naive.stderr:.4f}")
        print(f"  <R2_vsub_elem> = {lr_R2_ve.slope:.4f} * R^2 + ({lr_R2_ve.intercept:+.2f}), R^2_fit = {lr_R2_ve.rvalue**2:.6f}, slope_se = {lr_R2_ve.stderr:.4f}")
        print(f"  R2_vsub_ens    = {lr_R2_ens.slope:.4f} * R^2 + ({lr_R2_ens.intercept:+.2f}), R^2_fit = {lr_R2_ens.rvalue**2:.6f}, slope_se = {lr_R2_ens.stderr:.4f}")
        print(f"  dR2_vsub_ens   = {lr_dR2_ens.slope:.4f} * R^2 + ({lr_dR2_ens.intercept:+.2f}), R^2_fit = {lr_dR2_ens.rvalue**2:.6f}, slope_se = {lr_dR2_ens.stderr:.4f}")

    out_path = "/working_dir/c_7dd1adafd4c9a464/wave9_agent3_results.json"
    with open(out_path, "w") as fp:
        json.dump(summary, fp, indent=2)
    print(f"\nSaved full results to {out_path} in {time.time() - t0_all:.2f}s")


if __name__ == "__main__":
    run_all()
