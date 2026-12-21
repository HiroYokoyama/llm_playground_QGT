import numpy as np

def sample_flrw_diamond(N, cosmology, H0_tau=0.85, rng=None):
    """
    Sample N points uniformly by physical 4-volume dV4 = a(t)^3 dt d^3x
    inside a 4D spatially flat FLRW causal diamond with H0 * tau = H0_tau.
    Returns:
      eta: (N,) conformal times shifted to [-h, h]
      xyz: (N, 3) comoving spatial coords
      t:   (N,) cosmic times (in units where H0 = 1)
    """
    if rng is None:
        rng = np.random.default_rng()
    tau = H0_tau  # H0 = 1
    if cosmology == "minkowski":
        t0 = 1.0
        t_min, t_max = t0 - tau / 2, t0 + tau / 2
        eta_min, eta_max = t_min, t_max
        def a_of_eta(e):
            return np.ones_like(e)
        def t_of_eta(e):
            return e
    elif cosmology == "matter":
        # a(t) = (t/t0)^(2/3), H(t) = 2/(3t) => t0 = 2/3
        t0 = 2.0 / 3.0
        t_min, t_max = t0 - tau / 2, t0 + tau / 2
        eta_min = 3.0 * (t0 ** (2.0 / 3.0)) * (t_min ** (1.0 / 3.0))
        eta_max = 3.0 * (t0 ** (2.0 / 3.0)) * (t_max ** (1.0 / 3.0))
        def t_of_eta(e):
            return (e / (3.0 * t0 ** (2.0 / 3.0))) ** 3
        def a_of_eta(e):
            return (t_of_eta(e) / t0) ** (2.0 / 3.0)
    elif cosmology == "radiation":
        # a(t) = (t/t0)^(1/2), H(t) = 1/(2t) => t0 = 1/2
        t0 = 0.5
        t_min, t_max = t0 - tau / 2, t0 + tau / 2
        eta_min = 2.0 * (t0 ** 0.5) * (t_min ** 0.5)
        eta_max = 2.0 * (t0 ** 0.5) * (t_max ** 0.5)
        def t_of_eta(e):
            return (e / (2.0 * t0 ** 0.5)) ** 2
        def a_of_eta(e):
            return (t_of_eta(e) / t0) ** 0.5
    else:
        raise ValueError(cosmology)

    eta_c = 0.5 * (eta_min + eta_max)
    h = 0.5 * (eta_max - eta_min)

    # Fine grid inverse-CDF for P(eta) propto a(eta)^4 * (h - |eta - eta_c|)^3
    grid = np.linspace(eta_min, eta_max, 2001)
    w = (a_of_eta(grid) ** 4) * np.maximum(h - np.abs(grid - eta_c), 0.0) ** 3
    cdf = np.cumsum(w)
    cdf /= cdf[-1]

    u = rng.random(N)
    eta = np.interp(u, cdf, grid)
    u_r = rng.random(N)
    r = (h - np.abs(eta - eta_c)) * (u_r ** (1.0 / 3.0))

    # Uniform on S^2
    z_dir = rng.uniform(-1.0, 1.0, N)
    phi = rng.uniform(0.0, 2.0 * np.pi, N)
    sin_th = np.sqrt(np.maximum(1.0 - z_dir ** 2, 0.0))
    xyz = np.column_stack([r * sin_th * np.cos(phi), r * sin_th * np.sin(phi), r * z_dir])

    # Sort by conformal time
    order = np.argsort(eta)
    eta = eta[order]
    xyz = xyz[order]
    t = t_of_eta(eta)
    return eta - eta_c, xyz, t

def causal_and_hasse(eta, xyz):
    """
    Compute causal matrix C[i,j]=1 iff i<j and ||x_j - x_i|| <= eta_j - eta_i,
    and Hasse (link) matrix L[i,j]=1 iff C[i,j]=1 and (C @ C)[i,j] == 0.
    """
    d_eta = eta[None, :] - eta[:, None]  # eta_j - eta_i
    diff = xyz[None, :, :] - xyz[:, None, :]
    d_r2 = np.sum(diff ** 2, axis=-1)
    C = ((d_eta > 0) & (d_r2 <= d_eta ** 2)).astype(np.int32)
    C2 = C @ C
    L = ((C == 1) & (C2 == 0)).astype(np.int32)
    return C, L

def main():
    rng = np.random.default_rng(42)
    for N in [12, 16]:
        print(f"\n=== N_sub = {N}, H0*tau = 0.85, 200 samples each ===")
        for cosmo in ["minkowski", "matter", "radiation"]:
            n_links = []
            n_rels = []
            n_int1 = []
            max_deg = []
            for _ in range(200):
                eta, xyz, _ = sample_flrw_diamond(N, cosmo, 0.85, rng)
                C, L = causal_and_hasse(eta, xyz)
                C2 = C @ C
                n_links.append(int(L.sum()))
                n_rels.append(int(C.sum()))
                n_int1.append(int(((C == 1) & (C2 == 1)).sum()))
                deg = L.sum(axis=0) + L.sum(axis=1)
                max_deg.append(int(deg.max()))
            print(f"{cosmo:10s}: links={np.mean(n_links):.2f}±{np.std(n_links):.2f} "
                  f"(range {min(n_links)}-{max(n_links)}), "
                  f"rels={np.mean(n_rels):.2f}±{np.std(n_rels):.2f}, "
                  f"int1={np.mean(n_int1):.2f}±{np.std(n_int1):.2f}, "
                  f"max_deg={np.mean(max_deg):.2f}")

if __name__ == "__main__":
    main()
