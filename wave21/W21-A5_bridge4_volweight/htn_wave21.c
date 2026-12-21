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
#define MAXE 6000

typedef struct {
    int to, rev, cap;
} edge_t;

static edge_t edges[MAXE];
static int nxt_e[MAXE];
static int head[MAXN], level[MAXN], iter[MAXN], ecnt;

static void dinic_init(int n) {
    ecnt = 0;
    for (int i = 0; i < n; i++) head[i] = -1;
}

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

static int compute_mincut_from_adj(int N, const uint64_t lnk[64], uint64_t S, uint64_t T) {
    if (S == 0 || T == 0) return 0;
    int src = N, snk = N + 1;
    dinic_init(N + 2);
    for (int i = 0; i < N; i++) {
        uint64_t f = lnk[i];
        while (f) {
            int j = __builtin_ctzll(f);
            f &= f - 1;
            if (j > i) d_add(i, j, 1, 1);
        }
    }
    int INF = 10000;
    for (int i = 0; i < N; i++) {
        if (S & (1ULL << i)) d_add(src, i, INF, 0);
        else if (T & (1ULL << i)) d_add(i, snk, INF, 0);
    }
    return dinic_maxflow(src, snk, N + 2);
}

/* Degree-preserving Maslov-Sneppen rewiring on undirected adjacency bitset */
static void rewire_graph(rng_t *r, int N, const uint64_t lnk_in[64], uint64_t adj_out[64]) {
    int eu[2048], ev[2048], m = 0;
    for (int i = 0; i < N; i++) adj_out[i] = 0;
    for (int i = 0; i < N; i++) {
        uint64_t f = lnk_in[i];
        while (f) {
            int j = __builtin_ctzll(f);
            f &= f - 1;
            if (j > i) {
                adj_out[i] |= (1ULL << j);
                adj_out[j] |= (1ULL << i);
                eu[m] = i; ev[m] = j;
                m++;
            }
        }
    }
    if (m < 2) return;
    int max_attempts = 15 * m;
    for (int att = 0; att < max_attempts; att++) {
        int e1 = (int)(rng_next(r) % m);
        int e2 = (int)(rng_next(r) % m);
        if (e1 == e2) continue;
        int a = eu[e1], b = ev[e1];
        int c = eu[e2], d = ev[e2];
        if (a == c || a == d || b == c || b == d) continue;
        if (rng_next(r) & 1) { int tmp = c; c = d; d = tmp; }
        /* Propose (a,c) and (b,d) */
        if ((adj_out[a] & (1ULL << c)) || (adj_out[b] & (1ULL << d))) continue;
        adj_out[a] &= ~(1ULL << b); adj_out[b] &= ~(1ULL << a);
        adj_out[c] &= ~(1ULL << d); adj_out[d] &= ~(1ULL << c);
        adj_out[a] |= (1ULL << c);  adj_out[c] |= (1ULL << a);
        adj_out[b] |= (1ULL << d);  adj_out[d] |= (1ULL << b);
        eu[e1] = a; ev[e1] = c;
        eu[e2] = b; ev[e2] = d;
    }
}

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
 * Batch runner computing:
 * - links, rels
 * - mc_T (temporal: earliest N/4 vs latest N/4)
 * - mc_S (spatial outer shell: r/rad >= 0.65, x>=0 vs x<0)
 * - mc_G (global spatial hemisphere: x>=0 vs x<0)
 * - mc_T_rewired (degree-preserving rewired min-cut for temporal partition T)
 * - mc_G_rewired (degree-preserving rewired min-cut for global spatial partition G)
 * - deg_var, deg_max
 * - int0, int1, int2, int3
 * - mean_eta, std_eta, mean_rnorm
 */
void run_batch_full(
    uint64_t seed, int M, int N, double eta0, double eta1, double p,
    int do_rewire,
    int *links, int *rels,
    int *mc_T, int *mc_S, int *mc_G,
    int *mc_T_rw, int *mc_G_rw,
    double *deg_vars, int *deg_maxs,
    int *int0, int *int1, int *int2, int *int3,
    double *mean_etas, double *std_etas, double *mean_rnorms
) {
    rng_t r;
    rng_seed(&r, seed);
    double mid = 0.5 * (eta0 + eta1);
    double span = eta1 - eta0;

    double fmax = 0.0;
    for (int i = 0; i <= 400; i++) {
        double e = eta0 + span * (i / 400.0);
        double rad = (e < mid) ? (e - eta0) : (eta1 - e);
        double f = rad * rad * rad;
        if (p != 0.0) f *= pow(e, p);
        if (f > fmax) fmax = f;
    }
    fmax *= 1.01;

    for (int m = 0; m < M; m++) {
        double eta[64], x[64], y[64], z[64], rad_arr[64], r_arr[64];
        double sum_e = 0.0, sum_e2 = 0.0, sum_rn = 0.0;
        for (int i = 0; i < N; i++) {
            double e = sample_eta(&r, eta0, eta1, p, fmax);
            double rad = (e < mid) ? (e - eta0) : (eta1 - e);
            double u = rng_uniform(&r);
            double rn = cbrt(u);
            double rr = rad * rn;
            double ct = 2.0 * rng_uniform(&r) - 1.0;
            double st = sqrt(1.0 - ct * ct);
            double phi = 6.283185307179586 * rng_uniform(&r);
            eta[i] = e;
            rad_arr[i] = rad;
            r_arr[i] = rr;
            x[i] = rr * st * cos(phi);
            y[i] = rr * st * sin(phi);
            z[i] = rr * ct;
            sum_e += e;
            sum_e2 += e * e;
            sum_rn += rn;
        }
        double me = sum_e / N;
        double ve = sum_e2 / N - me * me;
        mean_etas[m] = me;
        std_etas[m] = (ve > 0.0) ? sqrt(ve) : 0.0;
        mean_rnorms[m] = sum_rn / N;

        /* Insertion sort by eta ascending */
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

        uint64_t lnk[64] = {0};
        int n_links = 0, ic0 = 0, ic1 = 0, ic2 = 0, ic3 = 0;
        int deg[64] = {0};
        for (int i = 0; i < N; i++) {
            uint64_t f = fut[i];
            while (f) {
                int j = __builtin_ctzll(f);
                f &= f - 1;
                int cnt = __builtin_popcountll(fut[i] & pst[j]);
                if (cnt == 0) {
                    lnk[i] |= (1ULL << j);
                    lnk[j] |= (1ULL << i);
                    n_links++;
                    deg[i]++;
                    deg[j]++;
                    ic0++;
                } else if (cnt == 1) ic1++;
                else if (cnt == 2) ic2++;
                else if (cnt == 3) ic3++;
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

        /* Bipartition T: earliest N/4 vs latest N/4 */
        uint64_t ST = 0, TT = 0;
        int kq = N / 4;
        if (kq < 1) kq = 1;
        for (int i = 0; i < kq; i++) ST |= (1ULL << i);
        for (int i = N - kq; i < N; i++) TT |= (1ULL << i);

        /* Bipartition S: outer spatial shell r/rad >= 0.65, x>=0 vs x<0 */
        uint64_t SS = 0, TS = 0;
        for (int i = 0; i < N; i++) {
            if (srad[i] > 0.0 && (sr[i] / srad[i]) >= 0.65) {
                if (sx[i] >= 0.0) SS |= (1ULL << i);
                else TS |= (1ULL << i);
            }
        }

        /* Bipartition G: global spatial hemisphere x>=0 vs x<0 */
        uint64_t SG = 0, TG = 0;
        for (int i = 0; i < N; i++) {
            if (sx[i] >= 0.0) SG |= (1ULL << i);
            else TG |= (1ULL << i);
        }

        links[m] = n_links;
        rels[m] = n_rel;
        mc_T[m] = compute_mincut_from_adj(N, lnk, ST, TT);
        mc_S[m] = compute_mincut_from_adj(N, lnk, SS, TS);
        mc_G[m] = compute_mincut_from_adj(N, lnk, SG, TG);

        if (do_rewire) {
            uint64_t rw[64];
            rewire_graph(&r, N, lnk, rw);
            mc_T_rw[m] = compute_mincut_from_adj(N, rw, ST, TT);
            mc_G_rw[m] = compute_mincut_from_adj(N, rw, SG, TG);
        } else {
            mc_T_rw[m] = 0;
            mc_G_rw[m] = 0;
        }

        deg_vars[m] = dvar;
        deg_maxs[m] = dmax;
        int0[m] = ic0; int1[m] = ic1; int2[m] = ic2; int3[m] = ic3;
    }
}
