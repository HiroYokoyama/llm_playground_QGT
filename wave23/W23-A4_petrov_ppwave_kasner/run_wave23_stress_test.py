"""
Wave 23 Agent 4: Quadrupolar Triplet Weyl Detector Q_sym Stress-Test
  - (a) N=5000, M=40 FLRW null controls at H_0=0.35 (ds4, rad_flrw, mat_flrw) vs Minkowski
  - (b) Extreme-expansion stress test (N=3000, M=40):
        rad_flrw at H_0=0.60 (vol_ratio ~1425x) and H_0=0.75 (vol_ratio ~130,321x)
        mat_flrw at H_0=0.60 and H_0=0.85
  - (c) Non-Petrov-D vacuum Weyl spacetimes (N=3000, M=40, R_munu=0, C != 0):
        1. Exact pp-wave (Petrov Type N): ds^2 = -du dv + A*(x^2 - y^2) du^2 + dx^2 + dy^2
           at A=0.25 and A=0.50 (exact analytic null geodesics, caustic-free)
        2. Exact Kasner vacuum Type D (axisymmetric): (p1, p2, p3) = (-1/3, 2/3, 2/3)
        3. Exact Kasner vacuum Type I (triaxial): (p1, p2, p3) = (-2/7, 3/7, 6/7)
           using exact convex dual / null-geodesic MM iteration in C/OpenMP.

Pure local Python/NumPy/SciPy + C/OpenMP (libcausal_fast.so).
Reuses Wave 22 Minkowski / Schwarzschild checkpoints read-only.
"""

import argparse
import ctypes
import json
import os
import sys
import time
import numpy as np
from scipy import optimize, stats
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

WAVE22_DIR = "/working_dir/c_88a3853206309dcd"
HERE = os.path.dirname(os.path.abspath(__file__))

# Load compiled C/OpenMP library
_lib = ctypes.CDLL(os.path.join(HERE, "libcausal_fast.so"))

_lib.build_flrw_causal.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
]
_lib.build_flrw_causal.restype = None

_lib.build_ppwave_causal.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_double,
    ctypes.POINTER(ctypes.c_uint8),
]
_lib.build_ppwave_causal.restype = None

_lib.build_kasner_causal.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.POINTER(ctypes.c_uint8),
]
_lib.build_kasner_causal.restype = None


def _ptr_d(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_u8(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


class FLRWConformalDiamond:
    def __init__(self, kind, tau=2.40, H0=0.35):
        self.kind = kind
        self.tau = float(tau)
        self.H0 = float(H0)
        self.T_eta = self._solve_T_eta()

        # Verify no Big Bang singularity inside diamond
        a_lo = float(self.a(-self.T_eta))
        a_hi = float(self.a(+self.T_eta))
        if a_lo <= 0.0 or not np.isfinite(a_hi):
            raise ValueError(
                f"Singularity inside diamond for {kind} tau={tau} H0={H0}: "
                f"T_eta={self.T_eta:.4f}, a_lo={a_lo:.4f}, a_hi={a_hi:.4f}"
            )
        self.a_lo = a_lo
        self.a_hi = a_hi
        self.vol_ratio = (a_hi / a_lo) ** 4

        self.eta_grid = np.linspace(-self.T_eta, self.T_eta, 8193)
        a_vals = self.a(self.eta_grid)
        pdf = (a_vals ** 4) * np.maximum(self.T_eta - np.abs(self.eta_grid), 0.0) ** 3
        cdf = np.zeros_like(pdf)
        d_eta = self.eta_grid[1] - self.eta_grid[0]
        cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * d_eta)
        cdf /= cdf[-1]
        self.cdf_grid = cdf

    def a(self, eta):
        eta = np.asarray(eta, dtype=np.float64)
        if self.kind == "minkowski":
            return np.ones_like(eta)
        elif self.kind == "ds4":
            return 1.0 / (1.0 - self.H0 * eta)
        elif self.kind == "rad_flrw":
            return 1.0 + self.H0 * eta
        elif self.kind == "mat_flrw":
            return (1.0 + 0.5 * self.H0 * eta) ** 2
        else:
            raise ValueError(f"Unknown FLRW kind: {self.kind}")

    def _proper_height(self, T_eta):
        if self.kind == "minkowski":
            return 2.0 * T_eta
        elif self.kind == "ds4":
            return (1.0 / self.H0) * np.log((1.0 + self.H0 * T_eta) / (1.0 - self.H0 * T_eta))
        elif self.kind == "rad_flrw":
            return 2.0 * T_eta
        elif self.kind == "mat_flrw":
            return 2.0 * T_eta + (self.H0 ** 2 / 6.0) * (T_eta ** 3)
        else:
            raise ValueError(f"Unknown FLRW kind: {self.kind}")

    def _solve_T_eta(self):
        if self.kind in ("minkowski", "rad_flrw"):
            return self.tau / 2.0
        elif self.kind == "ds4":
            return np.tanh(0.5 * self.H0 * self.tau) / self.H0
        elif self.kind == "mat_flrw":
            return optimize.brentq(
                lambda T: self._proper_height(T) - self.tau,
                0.0,
                self.tau / 2.0,
                xtol=1e-13,
            )
        else:
            raise ValueError(f"Unknown FLRW kind: {self.kind}")

    def sample_diamond(self, N, rng):
        u = rng.uniform(0.0, 1.0, size=N)
        eta = np.interp(u, self.cdf_grid, self.eta_grid)
        rad_max = np.maximum(self.T_eta - np.abs(eta), 0.0)
        r = rad_max * (rng.uniform(0.0, 1.0, size=N) ** (1.0 / 3.0))
        cos_th = rng.uniform(-1.0, 1.0, size=N)
        sin_th = np.sqrt(np.maximum(1.0 - cos_th * cos_th, 0.0))
        phi = rng.uniform(0.0, 2.0 * np.pi, size=N)
        x = r * sin_th * np.cos(phi)
        y = r * sin_th * np.sin(phi)
        z = r * cos_th
        pts = np.column_stack([eta, x, y, z])
        return np.ascontiguousarray(pts[np.argsort(pts[:, 0])])

    @staticmethod
    def build_causal_matrix(pts):
        N = pts.shape[0]
        t = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
        x = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
        y = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
        z = np.ascontiguousarray(pts[:, 3], dtype=np.float64)
        C = np.zeros((N, N), dtype=np.uint8)
        _lib.build_flrw_causal(N, _ptr_d(t), _ptr_d(x), _ptr_d(y), _ptr_d(z), _ptr_u8(C))
        return C


class PPWaveDiamond:
    """
    Exact Petrov Type N vacuum gravitational wave:
      ds^2 = -du dv + A*(x^2 - y^2) du^2 + dx^2 + dy^2
    with u = t - z, v = t + z, det(g) = -1 in (t, x, y, z).
    """

    def __init__(self, A=0.50, tau=2.40):
        self.A = float(A)
        self.tau = float(tau)
        self.T = tau / 2.0
        self.omega = np.sqrt(abs(self.A))
        assert self.omega * 2.0 * self.T < np.pi, (
            f"Caustic inside diamond: omega*2T={self.omega*2*self.T:.3f} >= pi"
        )
        # Marginal CDF of t in flat diamond |t| + r <= T: p(t) propto (T - |t|)^3
        self.t_grid = np.linspace(-self.T, self.T, 8193)
        pdf = np.maximum(self.T - np.abs(self.t_grid), 0.0) ** 3
        cdf = np.zeros_like(pdf)
        dt = self.t_grid[1] - self.t_grid[0]
        cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * dt)
        cdf /= cdf[-1]
        self.cdf_grid = cdf

    def sample_diamond(self, N, rng):
        u_rnd = rng.uniform(0.0, 1.0, size=N)
        t = np.interp(u_rnd, self.cdf_grid, self.t_grid)
        rad_max = np.maximum(self.T - np.abs(t), 0.0)
        r = rad_max * (rng.uniform(0.0, 1.0, size=N) ** (1.0 / 3.0))
        cos_th = rng.uniform(-1.0, 1.0, size=N)
        sin_th = np.sqrt(np.maximum(1.0 - cos_th * cos_th, 0.0))
        phi = rng.uniform(0.0, 2.0 * np.pi, size=N)
        x = r * sin_th * np.cos(phi)
        y = r * sin_th * np.sin(phi)
        z = r * cos_th
        u = t - z
        v = t + z
        pts = np.column_stack([u, v, x, y])
        # Sort by u so causal matrix is strictly upper triangular!
        return np.ascontiguousarray(pts[np.argsort(pts[:, 0])])

    def build_causal_matrix(self, pts):
        N = pts.shape[0]
        u = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
        v = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
        x = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
        y = np.ascontiguousarray(pts[:, 3], dtype=np.float64)
        C = np.zeros((N, N), dtype=np.uint8)
        _lib.build_ppwave_causal(
            N, _ptr_d(u), _ptr_d(v), _ptr_d(x), _ptr_d(y), ctypes.c_double(self.A), _ptr_u8(C)
        )
        return C


class KasnerDiamond:
    """
    Exact vacuum Kasner spacetime (R_munu = 0):
      ds^2 = -dt^2 + t^{2p1} dx^2 + t^{2p2} dy^2 + t^{2p3} dz^2
    with sum(p_i) = 1, sum(p_i^2) = 1, sqrt(-g) = t.
    Centered at t = t0 with half-height T = tau/2.
    """

    def __init__(self, p, tau=2.40, t0=1.80):
        self.p1, self.p2, self.p3 = [float(v) for v in p]
        s1 = self.p1 + self.p2 + self.p3
        s2 = self.p1 ** 2 + self.p2 ** 2 + self.p3 ** 2
        if abs(s1 - 1.0) > 1e-10 or abs(s2 - 1.0) > 1e-10:
            # Allow (0,0,0) for unit test against Minkowski
            if not (self.p1 == 0.0 and self.p2 == 0.0 and self.p3 == 0.0):
                raise ValueError(f"Not an exact Kasner triple: sum={s1}, sum_sq={s2}")
        self.tau = float(tau)
        self.t0 = float(t0)
        self.T = tau / 2.0
        assert self.t0 - self.T > 0.0, "Kasner diamond hits t=0 singularity"
        self.t_grid = np.linspace(self.t0 - self.T, self.t0 + self.T, 8193)
        vol_fac = self.t_grid ** (self.p1 + self.p2 + self.p3)
        pdf = vol_fac * np.maximum(self.T - np.abs(self.t_grid - self.t0), 0.0) ** 3
        cdf = np.zeros_like(pdf)
        dt = self.t_grid[1] - self.t_grid[0]
        cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * dt)
        cdf /= cdf[-1]
        self.cdf_grid = cdf

    def sample_diamond(self, N, rng):
        u = rng.uniform(0.0, 1.0, size=N)
        t = np.interp(u, self.cdf_grid, self.t_grid)
        rad_max = np.maximum(self.T - np.abs(t - self.t0), 0.0)
        r = rad_max * (rng.uniform(0.0, 1.0, size=N) ** (1.0 / 3.0))
        cos_th = rng.uniform(-1.0, 1.0, size=N)
        sin_th = np.sqrt(np.maximum(1.0 - cos_th * cos_th, 0.0))
        phi = rng.uniform(0.0, 2.0 * np.pi, size=N)
        # Scale by t0^{-p_i} so diamond spatial cross-section is physically isotropic at t=t0
        x = r * sin_th * np.cos(phi) * (self.t0 ** (-self.p1))
        y = r * sin_th * np.sin(phi) * (self.t0 ** (-self.p2))
        z = r * cos_th * (self.t0 ** (-self.p3))
        pts = np.column_stack([t, x, y, z])
        return np.ascontiguousarray(pts[np.argsort(pts[:, 0])])

    def build_causal_matrix(self, pts):
        N = pts.shape[0]
        t = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
        x = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
        y = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
        z = np.ascontiguousarray(pts[:, 3], dtype=np.float64)
        C = np.zeros((N, N), dtype=np.uint8)
        _lib.build_kasner_causal(
            N, _ptr_d(t), _ptr_d(x), _ptr_d(y), _ptr_d(z),
            ctypes.c_double(self.p1), ctypes.c_double(self.p2), ctypes.c_double(self.p3),
            _ptr_u8(C),
        )
        return C


def compute_triplet_observables(C, k_eig=6, tol=1e-6):
    N = C.shape[0]
    v_past = C.sum(axis=0)
    v_fut = C.sum(axis=1)
    r_total = float(v_fut.sum())
    r_global = 2.0 * r_total / (N * (N - 1))
    is_past_half = (v_past <= v_fut)

    Cf = C.astype(np.float32)
    C2 = Cf @ Cf
    del Cf
    L_bin = (C > 0) & (C2 == 0)
    del C2

    n_links = float(L_bin.sum())
    a_mid = float(L_bin[np.ix_(is_past_half, ~is_past_half)].sum())

    L_sp = csr_matrix(L_bin, dtype=np.float64)
    del L_bin

    A_sym = L_sp + L_sp.T
    evals = eigsh(A_sym, k=k_eig, which="LA", return_eigenvectors=False, tol=tol)
    evals = np.sort(evals)[::-1]
    l1, l2, l3, l4 = [float(max(v, 1e-12)) for v in evals[:4]]
    l5 = float(max(evals[4], 1e-12)) if len(evals) > 4 else np.nan
    l6 = float(max(evals[5], 1e-12)) if len(evals) > 5 else np.nan
    del A_sym, L_sp

    return {
        "n_links": n_links,
        "r_global": r_global,
        "a_mid": a_mid,
        "l1": l1,
        "l2": l2,
        "l3": l3,
        "l4": l4,
        "l5": l5,
        "l6": l6,
        "spec_sym_l1_l3": float(np.log(l1 / l3)),
        "Q_24": float(np.log(l2 / l4)),
        "Q_34": float(np.log(l3 / l4)),
        "Q_sym": float(0.5 * np.log((l2 * l3) / (l4 * l4))),
        "Q_23": float(np.log(l2 / l3)),
    }


def make_geom_spec():
    return {
        # (a) N=5000 FLRW nulls at H0=0.35
        "ds4_H035": ("flrw", {"kind": "ds4", "H0": 0.35, "tau": 2.40}),
        "rad_flrw_H035": ("flrw", {"kind": "rad_flrw", "H0": 0.35, "tau": 2.40}),
        "mat_flrw_H035": ("flrw", {"kind": "mat_flrw", "H0": 0.35, "tau": 2.40}),
        # (b) Extreme-expansion FLRW nulls
        "rad_flrw_H060": ("flrw", {"kind": "rad_flrw", "H0": 0.60, "tau": 2.40}),
        "rad_flrw_H075": ("flrw", {"kind": "rad_flrw", "H0": 0.75, "tau": 2.40}),
        "mat_flrw_H060": ("flrw", {"kind": "mat_flrw", "H0": 0.60, "tau": 2.40}),
        "mat_flrw_H085": ("flrw", {"kind": "mat_flrw", "H0": 0.85, "tau": 2.40}),
        # (c) Non-Petrov-D / vacuum Weyl spacetimes (R_munu = 0, C != 0)
        "ppwave_A025": ("ppwave", {"A": 0.25, "tau": 2.40}),
        "ppwave_A050": ("ppwave", {"A": 0.50, "tau": 2.40}),
        "kasner_D": ("kasner", {"p": (-1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0), "tau": 2.40, "t0": 1.80}),
        "kasner_I": ("kasner", {"p": (-2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0), "tau": 2.40, "t0": 1.80}),
    }


SEED_BASE = {
    "ds4_H035": 23100000,
    "rad_flrw_H035": 23200000,
    "mat_flrw_H035": 23300000,
    "rad_flrw_H060": 23400000,
    "rad_flrw_H075": 23500000,
    "mat_flrw_H060": 23600000,
    "mat_flrw_H085": 23700000,
    "ppwave_A025": 23800000,
    "ppwave_A050": 23900000,
    "kasner_D": 24000000,
    "kasner_I": 24100000,
}

OBS_KEYS = ["spec_sym_l1_l3", "Q_24", "Q_34", "Q_sym", "Q_23"]
EIG_KEYS = ["l1", "l2", "l3", "l4"]


def build_model(geom_name):
    specs = make_geom_spec()
    kind, kw = specs[geom_name]
    if kind == "flrw":
        return FLRWConformalDiamond(**kw), kind
    elif kind == "ppwave":
        return PPWaveDiamond(**kw), kind
    elif kind == "kasner":
        return KasnerDiamond(**kw), kind
    else:
        raise ValueError(kind)


def run_geometry(geom_name, N, M, out_dir, m_start=0, m_end=None):
    os.makedirs(out_dir, exist_ok=True)
    if m_end is None:
        m_end = M
    ckpt_path = os.path.join(out_dir, f"ckpt_{geom_name}_N{N}.jsonl")
    done = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done[int(rec["m"])] = rec

    model, kind = build_model(geom_name)
    extra = ""
    if kind == "flrw":
        extra = f" H0={model.H0:.2f} a=[{model.a_lo:.3f},{model.a_hi:.3f}] vol_ratio={model.vol_ratio:.1f}"
    elif kind == "ppwave":
        extra = f" A={model.A:.2f} omega*2T={model.omega*2*model.T:.3f}"
    elif kind == "kasner":
        extra = f" p=({model.p1:.4f},{model.p2:.4f},{model.p3:.4f}) t0={model.t0:.2f}"
    print(f"INIT {geom_name} N={N} M={M}{extra} already_done={len(done)}", flush=True)

    seed_base = SEED_BASE[geom_name] + N * 10
    t0 = time.time()
    n_ran = 0
    with open(ckpt_path, "a") as ckpt_f:
        for m in range(m_start, m_end):
            if m in done:
                continue
            rng = np.random.default_rng(seed_base + m)
            pts = model.sample_diamond(N, rng)
            C = model.build_causal_matrix(pts)
            obs = compute_triplet_observables(C, k_eig=6, tol=1e-6)
            del C, pts
            rec = {"m": m, "geom": geom_name, "N": N, **obs}
            done[m] = rec
            ckpt_f.write(json.dumps(rec) + "\n")
            ckpt_f.flush()
            n_ran += 1
            if n_ran % 10 == 0 or m == m_end - 1:
                el = time.time() - t0
                rate = el / max(n_ran, 1)
                rem = sum(1 for k in range(m + 1, m_end) if k not in done)
                print(
                    f"  [{geom_name} N={N}] m={m+1}/{m_end} "
                    f"(ran {n_ran}, {el:.1f}s, {rate:.2f}s/real, ETA {rate*rem:.1f}s)",
                    flush=True,
                )
    print(f"DONE {geom_name} N={N}: {len(done)} realizations in {ckpt_path}", flush=True)


def run_unit_tests():
    print("=== UNIT TESTS: exact C/OpenMP causal builders vs Minkowski ===")
    rng = np.random.default_rng(123)
    N = 600
    mink = FLRWConformalDiamond("minkowski", tau=2.40)
    pts = mink.sample_diamond(N, rng)
    C_mink = mink.build_causal_matrix(pts)

    # 1. FLRW C matches Python
    C_py = np.zeros((N, N), dtype=np.uint8)
    for i in range(N - 1):
        dt = pts[i + 1:, 0] - pts[i, 0]
        dr2 = np.sum((pts[i + 1:, 1:] - pts[i, 1:]) ** 2, axis=1)
        C_py[i, i + 1:] = (dt * dt >= dr2).astype(np.uint8)
    assert np.array_equal(C_mink, C_py), "FLRW C mismatch vs Python!"
    print(f"  PASS 1: FLRW C == Python exact ({C_mink.sum()} relations)")

    # 2. pp-wave A=0 matches Minkowski exact
    pp0 = PPWaveDiamond(A=0.0, tau=2.40)
    t, x, y, z = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
    u, v = t - z, t + z
    order = np.argsort(u)
    pts_uv = np.ascontiguousarray(np.column_stack([u[order], v[order], x[order], y[order]]))
    C_pp0 = pp0.build_causal_matrix(pts_uv)
    pts_ord = pts[order]
    C_mink_ord = np.zeros((N, N), dtype=np.uint8)
    for i in range(N - 1):
        dt = pts_ord[i + 1:, 0] - pts_ord[i, 0]
        dr2 = np.sum((pts_ord[i + 1:, 1:] - pts_ord[i, 1:]) ** 2, axis=1)
        C_mink_ord[i, i + 1:] = ((dt > 0) & (dt * dt >= dr2)).astype(np.uint8)
    # Note: strictly u_j > u_i excludes rare pairs with t_j > t_i and u_j <= u_i (spacelike anyway except u_j==u_i null)
    diff_pp = np.sum(C_pp0 != C_mink_ord)
    assert diff_pp == 0, f"pp-wave A=0 mismatch: {diff_pp} pairs"
    print(f"  PASS 2: pp-wave (A=0) == Minkowski exact (0 mismatches)")

    # 3. Kasner (0,0,0) matches Minkowski exact
    k0 = KasnerDiamond(p=(0.0, 0.0, 0.0), tau=2.40, t0=1.80)
    pts_k0 = pts.copy()
    pts_k0[:, 0] += 1.80
    C_k0 = k0.build_causal_matrix(pts_k0)
    diff_k0 = np.sum(C_k0 != C_mink)
    assert diff_k0 == 0, f"Kasner (0,0,0) mismatch: {diff_k0} pairs"
    print(f"  PASS 3: Kasner p=(0,0,0) == Minkowski exact (0 mismatches)")

    # 4. Speed benchmark at N=3000 and N=5000
    print("\n=== SPEED BENCHMARKS ===")
    for name, N_b in [("mat_flrw_H085", 3000), ("ppwave_A050", 3000), ("kasner_I", 3000), ("mat_flrw_H035", 5000)]:
        t0 = time.time()
        model, _ = build_model(name)
        pts_b = model.sample_diamond(N_b, np.random.default_rng(77))
        t1 = time.time()
        C_b = model.build_causal_matrix(pts_b)
        t2 = time.time()
        obs = compute_triplet_observables(C_b, k_eig=6, tol=1e-6)
        t3 = time.time()
        print(
            f"  BENCH {name:14s} N={N_b}: sample={t1-t0:.2f}s buildC={t2-t1:.2f}s obs={t3-t2:.2f}s "
            f"total={t3-t0:.2f}s | r_glob={obs['r_global']:.4f} n_links={obs['n_links']:.0f} "
            f"Q_sym={obs['Q_sym']:+.4f} Q_23={obs['Q_23']:+.4f}"
        )


def load_ckpt_path(path):
    if not os.path.exists(path):
        return []
    done = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done[int(rec["m"])] = rec
    return [done[k] for k in sorted(done.keys())]


def welch_test(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    return float(t_stat), float(p_val), float(a.mean() - b.mean())


def joint_residualize_welch(y_test, y_ref, X_test, X_ref):
    y = np.concatenate([y_test, y_ref])
    X = np.vstack([X_test, X_ref])
    X_std = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-12)
    design = np.column_stack([np.ones(len(y)), X_std])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    nt = len(y_test)
    return welch_test(resid[:nt], resid[nt:])


def analyze_all(out_dir):
    # Load Wave 22 references
    ref_3000 = load_ckpt_path(os.path.join(WAVE22_DIR, "ckpt_minkowski_N3000.jsonl"))
    schw_3000 = load_ckpt_path(os.path.join(WAVE22_DIR, "ckpt_schwarzschild_N3000.jsonl"))
    ref_5000 = load_ckpt_path(os.path.join(WAVE22_DIR, "ckpt_minkowski_N5000.jsonl"))
    schw_5000 = load_ckpt_path(os.path.join(WAVE22_DIR, "ckpt_schwarzschild_N5000.jsonl"))

    def col(rows, k):
        return np.array([d[k] for d in rows], dtype=np.float64)

    def cov(rows):
        return np.column_stack([col(rows, "n_links"), col(rows, "r_global"), col(rows, "a_mid")])

    suites = [
        (
            "A_N5000_FLRW_NULLS",
            ref_5000,
            [
                ("ds4_H035", os.path.join(out_dir, "ckpt_ds4_H035_N5000.jsonl")),
                ("rad_flrw_H035", os.path.join(out_dir, "ckpt_rad_flrw_H035_N5000.jsonl")),
                ("mat_flrw_H035", os.path.join(out_dir, "ckpt_mat_flrw_H035_N5000.jsonl")),
                ("schwarzschild_W22", os.path.join(WAVE22_DIR, "ckpt_schwarzschild_N5000.jsonl")),
            ],
        ),
        (
            "B_N3000_HIGH_H0",
            ref_3000,
            [
                ("rad_flrw_H060", os.path.join(out_dir, "ckpt_rad_flrw_H060_N3000.jsonl")),
                ("rad_flrw_H075", os.path.join(out_dir, "ckpt_rad_flrw_H075_N3000.jsonl")),
                ("mat_flrw_H060", os.path.join(out_dir, "ckpt_mat_flrw_H060_N3000.jsonl")),
                ("mat_flrw_H085", os.path.join(out_dir, "ckpt_mat_flrw_H085_N3000.jsonl")),
            ],
        ),
        (
            "C_N3000_VACUUM_WEYL",
            ref_3000,
            [
                ("schwarzschild_W22", os.path.join(WAVE22_DIR, "ckpt_schwarzschild_N3000.jsonl")),
                ("ppwave_A025", os.path.join(out_dir, "ckpt_ppwave_A025_N3000.jsonl")),
                ("ppwave_A050", os.path.join(out_dir, "ckpt_ppwave_A050_N3000.jsonl")),
                ("kasner_D", os.path.join(out_dir, "ckpt_kasner_D_N3000.jsonl")),
                ("kasner_I", os.path.join(out_dir, "ckpt_kasner_I_N3000.jsonl")),
            ],
        ),
    ]

    full_summary = {}
    for suite_name, ref_rows, items in suites:
        print(f"\n==================== SUITE {suite_name} ====================")
        loaded = [(label, load_ckpt_path(path)) for label, path in items]
        loaded = [(l, r) for l, r in loaded if len(r) > 0]
        if not loaded:
            print("  (no data)")
            continue
        print(f"  {'Geometry':18s} | {'M':>2s} | {'n_links':>10s} | {'r_glob':>7s} | {'a_mid':>9s} | {'l2':>6s} | {'l3':>6s} | {'l4':>6s} | {'Q_sym':>8s} | {'Q_23':>8s}")
        print("  " + "-" * 108)
        for label, rows in [("minkowski_W22_ref", ref_rows)] + loaded:
            print(
                f"  {label:18s} | {len(rows):2d} | {col(rows,'n_links').mean():10.1f} | "
                f"{col(rows,'r_global').mean():7.4f} | {col(rows,'a_mid').mean():9.1f} | "
                f"{col(rows,'l2').mean():6.2f} | {col(rows,'l3').mean():6.2f} | {col(rows,'l4').mean():6.2f} | "
                f"{col(rows,'Q_sym').mean():+8.4f} | {col(rows,'Q_23').mean():+8.4f}"
            )
        print()
        suite_dict = {}
        print(f"  {'Obs':14s} | {'Geometry':18s} | {'raw_diff':>9s} | {'raw_t':>7s} | {'raw_p':>9s} | {'jnt_diff':>9s} | {'jnt_t':>7s} | {'jnt_p':>9s}")
        print("  " + "-" * 98)
        for obs_k in ["Q_24", "Q_34", "Q_sym", "Q_23", "spec_sym_l1_l3"]:
            suite_dict[obs_k] = {}
            for label, rows in loaded:
                t_r, p_r, d_r = welch_test(col(rows, obs_k), col(ref_rows, obs_k))
                t_j, p_j, d_j = joint_residualize_welch(
                    col(rows, obs_k), col(ref_rows, obs_k), cov(rows), cov(ref_rows)
                )
                suite_dict[obs_k][label] = {
                    "M": len(rows),
                    "raw_diff": d_r, "raw_t": t_r, "raw_p": p_r,
                    "joint_diff": d_j, "joint_t": t_j, "joint_p": p_j,
                }
                print(
                    f"  {obs_k:14s} | {label:18s} | {d_r:+9.5f} | {t_r:+7.2f} | {p_r:9.2e} | "
                    f"{d_j:+9.5f} | {t_j:+7.2f} | {p_j:9.2e}"
                )
            print("  " + "-" * 98)
        full_summary[suite_name] = suite_dict

    out_json = os.path.join(out_dir, "wave23_summary.json")
    with open(out_json, "w") as f:
        json.dump(full_summary, f, indent=2)
    print(f"\nSaved summary to {out_json}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--geoms", nargs="+", default=[])
    ap.add_argument("--N", type=int, default=3000)
    ap.add_argument("--M", type=int, default=40)
    ap.add_argument("--m-start", type=int, default=0)
    ap.add_argument("--m-end", type=int, default=None)
    args = ap.parse_args()

    if args.test:
        run_unit_tests()
    elif args.analyze_only:
        analyze_all(args.out_dir)
    else:
        for g in args.geoms:
            run_geometry(g, N=args.N, M=args.M, out_dir=args.out_dir, m_start=args.m_start, m_end=args.m_end)
