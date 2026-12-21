import ctypes
import numpy as np
from scipy import stats

lib = ctypes.CDLL("./libhtn_core.so")
lib.run_batch.argtypes = [
    ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
]

def run_sim(seed, M, N, eta0, eta1, p, part_mode):
    links = np.zeros(M, dtype=np.int32)
    rels = np.zeros(M, dtype=np.int32)
    mincuts = np.zeros(M, dtype=np.int32)
    deg_vars = np.zeros(M, dtype=np.float64)
    deg_maxs = np.zeros(M, dtype=np.int32)
    int0 = np.zeros(M, dtype=np.int32)
    int1 = np.zeros(M, dtype=np.int32)
    int2 = np.zeros(M, dtype=np.int32)
    int3 = np.zeros(M, dtype=np.int32)
    mean_etas = np.zeros(M, dtype=np.float64)
    lib.run_batch(
        seed, M, N, eta0, eta1, p, part_mode,
        links.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        rels.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        mincuts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        deg_vars.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        deg_maxs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int0.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int2.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int3.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        mean_etas.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return dict(links=links, rels=rels, mincuts=mincuts, deg_vars=deg_vars, deg_maxs=deg_maxs,
                int0=int0, int1=int1, int2=int2, int3=int3, mean_etas=mean_etas)

def exact_bin_match(data_dict, rng, target_per_cosmo=400):
    # Intersect integer link counts across the 3 cosmologies
    names = ["Mink", "Rad", "Mat"]
    cnts = {}
    for k in names:
        vals, c = np.unique(data_dict[k]["links"], return_counts=True)
        cnts[k] = dict(zip(vals, c))
    common = sorted(set(cnts["Mink"]) & set(cnts["Rad"]) & set(cnts["Mat"]))
    # Max matched count per bin
    matched_idx = {k: [] for k in names}
    for b in common:
        m = min(cnts["Mink"][b], cnts["Rad"][b], cnts["Mat"][b])
        for k in names:
            idxs = np.where(data_dict[k]["links"] == b)[0]
            chosen = rng.choice(idxs, size=m, replace=False)
            matched_idx[k].extend(chosen.tolist())
    out = {}
    for k in names:
        idx = np.array(matched_idx[k], dtype=int)
        if len(idx) > target_per_cosmo:
            pass
        out[k] = {f: data_dict[k][f][idx] for f in data_dict[k]}
    return out

rng = np.random.default_rng(42)
N = 16
M_pool = 1200

for eta0, eta1 in [(0.0, 1.0), (0.2, 1.0), (0.5, 1.5)]:
    print(f"\n=== eta in [{eta0}, {eta1}], N={N}, M_pool={M_pool} ===")
    for mode in [0, 1, 2, 3, 4]:
        d = {
            "Mink": run_sim(1000 + mode*10, M_pool, N, eta0, eta1, 0.0, mode),
            "Rad":  run_sim(2000 + mode*10, M_pool, N, eta0, eta1, 4.0, mode),
            "Mat":  run_sim(3000 + mode*10, M_pool, N, eta0, eta1, 8.0, mode),
        }
        md = exact_bin_match(d, rng)
        n_m = len(md["Mink"]["mincuts"])
        if n_m < 30:
            print(f"  mode {mode}: too few exact-bin matches ({n_m})")
            continue
        mm = md["Mink"]["mincuts"]
        mr = md["Rad"]["mincuts"]
        ma = md["Mat"]["mincuts"]
        t_rm, p_rm = stats.ttest_ind(mr, mm, equal_var=False)
        t_am, p_am = stats.ttest_ind(ma, mm, equal_var=False)
        t_ar, p_ar = stats.ttest_ind(ma, mr, equal_var=False)
        print(
            f"  mode {mode}: M_match={n_m:4d} | L_raw=({d['Mink']['links'].mean():.1f}, {d['Rad']['links'].mean():.1f}, {d['Mat']['links'].mean():.1f}) | "
            f"mc=({mm.mean():.3f}, {mr.mean():.3f}, {ma.mean():.3f}) | "
            f"R-M t={t_rm:+.2f} (p={p_rm:.2g}), M-M(Mat-Mink) t={t_am:+.2f}, Mat-R t={t_ar:+.2f}"
        )
