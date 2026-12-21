#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

/* xoshiro256** PRNG */
static uint64_t rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

typedef struct {
    uint64_t s[4];
} rng_t;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t x = seed;
    r->s[0] = splitmix64(&x);
    r->s[1] = splitmix64(&x);
    r->s[2] = splitmix64(&x);
    r->s[3] = splitmix64(&x);
}

static uint64_t rng_next(rng_t *r) {
    const uint64_t result = rotl(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl(r->s[3], 45);
    return result;
}

static double rng_uniform(rng_t *r) {
    return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

/* Dinic's algorithm for unit-capacity undirected graph */
#define MAXN 66
#define MAXE 4200

typedef struct {
    int to, rev, cap;
} edge_t;

static edge_t edges[MAXE];
static int head[MAXN], level[MAXN], iter[MAXN], ecnt;

static void dinic_init(int n) {
    ecnt = 0;
    for (int i = 0; i < n; i++) head[i] = -1;
}

static void dinic_add_edge(int u, int v, int cap, int undirected) {
    edges[ecnt].to = v;
    edges[ecnt].cap = cap;
    edges[ecnt].rev = ecnt + 1;
    /* Wait: store linked list via separate next[] array */
    (void)undirected;
}

static int nxt_e[MAXE];

static void d_add(int u, int v, int cap_uv, int cap_vu) {
    int e1 = ecnt++;
    int e2 = ecnt++;
    edges[e1].to = v; edges[e1].cap = cap_uv; edges[e1].rev = e2; nxt_e[e1] = head[u]; head[u] = e1;
    edges[e2].to = u; edges[e2].cap = cap_vu; edges[e2].rev = e1; nxt_e[e2] = head[v]; head[v] = e2;
}

static int d_bfs(int s, int t, int n) {
    for (int i = 0; i < n; i++) level[i] = -1;
    int q[MAXN], qh = 0, qt = 0;
    level[s] = 0;
    q[qt++] = s;
    while (qh < qt) {
        int u = q[qh++];
        for (int e = head[u]; e != -1; e = nxt_e[e]) {
            if (edges[e].cap > 0 && level[edges[e].to] < 0) {
                level[edges[e].to] = level[u] + 1;
                q[qt++] = edges[e].to;
            }
        }
    }
    return level[t] >= 0;
}

static int d_dfs(int u, int t, int f) {
    if (u == t) return f;
    for (int *e = &iter[u]; *e != -1; *e = nxt_e[*e]) {
        int idx = *e;
        if (edges[idx].cap > 0 && level[u] < level[edges[idx].to]) {
            int d = d_dfs(edges[idx].to, t, f < edges[idx].cap ? f : edges[idx].cap);
            if (d > 0) {
                edges[idx].cap -= d;
                edges[edges[idx].rev].cap += d;
                return d;
            }
        }
    }
    return 0;
}

static int dinic_maxflow(int s, int t, int n) {
    int flow = 0;
    while (d_bfs(s, t, n)) {
        for (int i = 0; i < n; i++) iter[i] = head[i];
        int f;
        while ((f = d_dfs(s, t, 1000000)) > 0) flow += f;
    }
    return flow;
}

/* Sample conformal time eta in [eta0, eta1] with pdf proportional to eta^p * (min(eta-eta0, eta1-eta))^3 */
static double sample_eta(rng_t *r, double eta0, double eta1, double p, double fmax) {
    double mid = 0.5 * (eta0 + eta1);
    while (1) {
        double eta = eta0 + (eta1 - eta0) * rng_uniform(r);
        double rad = (eta < mid) ? (eta - eta0) : (eta1 - eta);
        double f = rad * rad * rad;
        if (p != 0.0) f *= pow(eta, p);
        if (rng_uniform(r) * fmax <= f) return eta;
    }
}

/*
 * Generate one 4D FLRW causal diamond realization and compute:
 * - n_links: total Hasse links
 * - n_rel: total causal relations
 * - min_cut: min edge cut for chosen partition mode:
 *     mode 0: minimal elements (S) vs maximal elements (T)
 *     mode 1: spatial hemisphere of maximal+minimal elements (x > 0 vs x < 0)
 *     mode 2: early quarter (eta < eta0 + 0.25*span) vs late quarter (eta > eta0 + 0.75*span)
 *     mode 3: spatial hemisphere of outer boundary (r/rad > 0.7, x > 0 vs x < 0)
 *     mode 4: antipodal equatorial wedges (top-x vs bottom-x of equator)
 *     mode 5: spatial hemisphere (x >= 0 vs x < 0) of all boundary-like nodes (min/max or r/rad > 0.6)
 * - deg_mean, deg_var, deg_max: undirected Hasse link degree statistics
 * - intervals[0..3]: counts of Alexandrov intervals of size k = 0 (links), 1, 2, 3
 */
static void compute_one(
    rng_t *r, int N, double eta0, double eta1, double p,
    int part_mode,
    int *out_links, int *out_rel, int *out_mincut,
    double *out_deg_var, int *out_deg_max,
    int *out_int0, int *out_int1, int *out_int2, int *out_int3,
    double *out_mean_eta
) {
    double eta[64], x[64], y[64], z[64], rad_arr[64], r_arr[64];
    double mid = 0.5 * (eta0 + eta1);
    double span = eta1 - eta0;

    /* Find fmax on a fine grid */
    double fmax = 0.0;
    for (int i = 0; i <= 200; i++) {
        double e = eta0 + span * (i / 200.0);
        double rad = (e < mid) ? (e - eta0) : (eta1 - e);
        double f = rad * rad * rad;
        if (p != 0.0) f *= pow(e, p);
        if (f > fmax) fmax = f;
    }
    fmax *= 1.01;

    double sum_eta = 0.0;
    for (int i = 0; i < N; i++) {
        double e = sample_eta(r, eta0, eta1, p, fmax);
        double rad = (e < mid) ? (e - eta0) : (eta1 - e);
        double u = rng_uniform(r);
        double rr = rad * cbrt(u);
        double ct = 2.0 * rng_uniform(r) - 1.0;
        double st = sqrt(1.0 - ct * ct);
        double phi = 6.283185307179586 * rng_uniform(r);
        eta[i] = e;
        rad_arr[i] = rad;
        r_arr[i] = rr;
        x[i] = rr * st * cos(phi);
        y[i] = rr * st * sin(phi);
        z[i] = rr * ct;
        sum_eta += e;
    }
    *out_mean_eta = sum_eta / N;

    /* Sort indices by eta ascending (simple insertion sort since N <= 64) */
    int ord[64];
    for (int i = 0; i < N; i++) ord[i] = i;
    for (int i = 1; i < N; i++) {
        int key = ord[i];
        int j = i - 1;
        while (j >= 0 && eta[ord[j]] > eta[key]) {
            ord[j + 1] = ord[j];
            j--;
        }
        ord[j + 1] = key;
    }
    double se[64], sx[64], sy[64], sz[64], srad[64], sr[64];
    for (int i = 0; i < N; i++) {
        int k = ord[i];
        se[i] = eta[k]; sx[i] = x[k]; sy[i] = y[k]; sz[i] = z[k];
        srad[i] = rad_arr[k]; sr[i] = r_arr[k];
    }

    /* Bit-packed causal relation: fut[i] has bit j set iff i < j; pst[j] has bit i set iff i < j */
    uint64_t fut[64] = {0}, pst[64] = {0};
    int n_rel = 0;
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            double dt = se[j] - se[i];
            double dx = sx[j] - sx[i];
            double dy = sy[j] - sy[i];
            double dz = sz[j] - sz[i];
            if (dt * dt > dx * dx + dy * dy + dz * dz) {
                fut[i] |= (1ULL << j);
                pst[j] |= (1ULL << i);
                n_rel++;
            }
        }
    }

    /* Transitive reduction (Hasse links) and interval abundance */
    uint64_t lnk[64] = {0};
    int n_links = 0;
    int ic0 = 0, ic1 = 0, ic2 = 0, ic3 = 0;
    for (int i = 0; i < N; i++) {
        uint64_t f = fut[i];
        while (f) {
            int j = __builtin_ctzll(f);
            f &= f - 1;
            int cnt = __builtin_popcountll(fut[i] & pst[j]);
            if (cnt == 0) {
                lnk[i] |= (1ULL << j);
                n_links++;
                ic0++;
            } else if (cnt == 1) ic1++;
            else if (cnt == 2) ic2++;
            else if (cnt == 3) ic3++;
        }
    }

    /* Undirected degree stats */
    int deg[64] = {0};
    for (int i = 0; i < N; i++) {
        uint64_t f = lnk[i];
        while (f) {
            int j = __builtin_ctzll(f);
            f &= f - 1;
            deg[i]++;
            deg[j]++;
        }
    }
    double dmean = (2.0 * n_links) / N;
    double dvar = 0.0;
    int dmax = 0;
    for (int i = 0; i < N; i++) {
        double dd = deg[i] - dmean;
        dvar += dd * dd;
        if (deg[i] > dmax) dmax = deg[i];
    }
    dvar /= N;

    /* Partition S (source) and T (sink) */
    uint64_t S = 0, T = 0;
    if (part_mode == 0) {
        /* minimal elements vs maximal elements */
        for (int i = 0; i < N; i++) {
            if (pst[i] == 0) S |= (1ULL << i);
            if (fut[i] == 0) T |= (1ULL << i);
        }
        /* remove overlap if any isolated point */
        uint64_t both = S & T;
        S &= ~both;
        T &= ~both;
    } else if (part_mode == 1) {
        /* spatial hemisphere of minimal + maximal elements */
        for (int i = 0; i < N; i++) {
            if (pst[i] == 0 || fut[i] == 0) {
                if (sx[i] >= 0.0) S |= (1ULL << i);
                else T |= (1ULL << i);
            }
        }
    } else if (part_mode == 2) {
        /* early quarter vs late quarter in conformal time */
        double e_lo = eta0 + 0.25 * span;
        double e_hi = eta0 + 0.75 * span;
        for (int i = 0; i < N; i++) {
            if (se[i] <= e_lo) S |= (1ULL << i);
            else if (se[i] >= e_hi) T |= (1ULL << i);
        }
    } else if (part_mode == 3) {
        /* outer spatial shell x>=0 vs x<0 */
        for (int i = 0; i < N; i++) {
            if (srad[i] > 0.0 && (sr[i] / srad[i]) >= 0.65) {
                if (sx[i] >= 0.0) S |= (1ULL << i);
                else T |= (1ULL << i);
            }
        }
    } else if (part_mode == 4) {
        /* fixed count: earliest N/4 vs latest N/4 */
        int k = N / 4;
        if (k < 1) k = 1;
        for (int i = 0; i < k; i++) S |= (1ULL << i);
        for (int i = N - k; i < N; i++) T |= (1ULL << i);
    } else {
        /* spatial hemisphere of ALL nodes in top/bottom 25% or min/max */
        for (int i = 0; i < N; i++) {
            if (sx[i] >= 0.0) S |= (1ULL << i);
            else T |= (1ULL << i);
        }
    }

    int mincut = 0;
    if (S != 0 && T != 0) {
        int src = N, snk = N + 1;
        dinic_init(N + 2);
        for (int i = 0; i < N; i++) {
            uint64_t f = lnk[i];
            while (f) {
                int j = __builtin_ctzll(f);
                f &= f - 1;
                d_add(i, j, 1, 1);
            }
        }
        int INF = 10000;
        for (int i = 0; i < N; i++) {
            if (S & (1ULL << i)) d_add(src, i, INF, 0);
            else if (T & (1ULL << i)) d_add(i, snk, INF, 0);
        }
        mincut = dinic_maxflow(src, snk, N + 2);
    }

    *out_links = n_links;
    *out_rel = n_rel;
    *out_mincut = mincut;
    *out_deg_var = dvar;
    *out_deg_max = dmax;
    *out_int0 = ic0;
    *out_int1 = ic1;
    *out_int2 = ic2;
    *out_int3 = ic3;
}

void run_batch(
    uint64_t seed, int M, int N, double eta0, double eta1, double p,
    int part_mode,
    int *links, int *rels, int *mincuts,
    double *deg_vars, int *deg_maxs,
    int *int0, int *int1, int *int2, int *int3,
    double *mean_etas
) {
    rng_t r;
    rng_seed(&r, seed);
    for (int m = 0; m < M; m++) {
        compute_one(
            &r, N, eta0, eta1, p, part_mode,
            &links[m], &rels[m], &mincuts[m],
            &deg_vars[m], &deg_maxs[m],
            &int0[m], &int1[m], &int2[m], &int3[m],
            &mean_etas[m]
        );
    }
}
