#define _GNU_SOURCE
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Fast thread-local xoshiro256** PRNG
typedef struct {
    uint64_t s[4];
} rng_t;

static inline uint64_t rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(rng_t *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&seed);
}

static inline double rng_u01(rng_t *r) {
    const uint64_t result = rotl(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl(r->s[3], 45);
    return (result >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct {
    float t, x, y, z;
} pt4_t;

typedef struct {
    float t, r, th, ph;
} bl_t;

static int cmp_pt4(const void *a, const void *b) {
    float ta = ((const pt4_t *)a)->t;
    float tb = ((const pt4_t *)b)->t;
    return (ta > tb) - (ta < tb);
}

static int cmp_bl(const void *a, const void *b) {
    float ta = ((const bl_t *)a)->t;
    float tb = ((const bl_t *)b)->t;
    return (ta > tb) - (ta < tb);
}

static inline double wrap_phi(double dphi) {
    while (dphi > M_PI) dphi -= 2.0 * M_PI;
    while (dphi < -M_PI) dphi += 2.0 * M_PI;
    return dphi;
}

// Compute top 4 algebraically largest eigenvalues of symmetric graph S = L + L^T
// using shifted subspace iteration (block power method) on CSR representation of S.
// CSR arrays: row_ptr[N+1], col_idx[2*E_L] (undirected symmetric adjacency).
static void top4_eigs_symmetric(
    int N,
    const int *row_ptr,
    const int *col_idx,
    double shift,
    double *out_evals4
) {
    const int K = 10;     // subspace dimension >= 4 for fast convergence
    const int ITERS = 70; // subspace iterations for tight convergence at high N
    double *V = (double *)aligned_alloc(64, (size_t)K * N * sizeof(double));
    double *W = (double *)aligned_alloc(64, (size_t)K * N * sizeof(double));
    double *G = (double *)calloc((size_t)K * K, sizeof(double));
    double *Q = (double *)calloc((size_t)K * K, sizeof(double));
    double *ev = (double *)calloc((size_t)K, sizeof(double));

    rng_t rng;
    rng_seed(&rng, 0xC0FFEE123456789BULL ^ (uint64_t)N);
    for (int k = 0; k < K; k++) {
        for (int i = 0; i < N; i++) {
            V[k * N + i] = rng_u01(&rng) - 0.5;
        }
    }

    // Orthonormalize columns of V using modified Gram-Schmidt
    for (int k = 0; k < K; k++) {
        for (int j = 0; j < k; j++) {
            double dot = 0.0;
            for (int i = 0; i < N; i++) dot += V[k * N + i] * V[j * N + i];
            for (int i = 0; i < N; i++) V[k * N + i] -= dot * V[j * N + i];
        }
        double nrm = 0.0;
        for (int i = 0; i < N; i++) nrm += V[k * N + i] * V[k * N + i];
        nrm = 1.0 / sqrt(nrm + 1e-30);
        for (int i = 0; i < N; i++) V[k * N + i] *= nrm;
    }

    for (int it = 0; it < ITERS; it++) {
        // W = (S + shift * I) * V
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            int p0 = row_ptr[i], p1 = row_ptr[i + 1];
            double acc[10];
            for (int k = 0; k < K; k++) acc[k] = shift * V[k * N + i];
            for (int p = p0; p < p1; p++) {
                int j = col_idx[p];
                for (int k = 0; k < K; k++) acc[k] += V[k * N + j];
            }
            for (int k = 0; k < K; k++) W[k * N + i] = acc[k];
        }

        // Orthonormalize W -> V (MGS twice against already-normalized V[0..k-1])
        for (int k = 0; k < K; k++) {
            for (int pass = 0; pass < 2; pass++) {
                for (int j = 0; j < k; j++) {
                    double dot = 0.0;
                    for (int i = 0; i < N; i++) dot += W[k * N + i] * V[j * N + i];
                    for (int i = 0; i < N; i++) W[k * N + i] -= dot * V[j * N + i];
                }
            }
            double nrm = 0.0;
            for (int i = 0; i < N; i++) nrm += W[k * N + i] * W[k * N + i];
            nrm = 1.0 / sqrt(nrm + 1e-30);
            for (int i = 0; i < N; i++) V[k * N + i] = W[k * N + i] * nrm;
        }
    }

    // Rayleigh-Ritz: W = S * V, G = V^T * W
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        int p0 = row_ptr[i], p1 = row_ptr[i + 1];
        double acc[10] = {0};
        for (int p = p0; p < p1; p++) {
            int j = col_idx[p];
            for (int k = 0; k < K; k++) acc[k] += V[k * N + j];
        }
        for (int k = 0; k < K; k++) W[k * N + i] = acc[k];
    }

    for (int a = 0; a < K; a++) {
        for (int b = a; b < K; b++) {
            double dot = 0.0;
            for (int i = 0; i < N; i++) dot += V[a * N + i] * W[b * N + i];
            G[a * K + b] = dot;
            G[b * K + a] = dot;
        }
    }

    // Jacobi eigensolver on small KxK symmetric matrix G
    for (int i = 0; i < K; i++) Q[i * K + i] = 1.0;
    for (int sweep = 0; sweep < 50; sweep++) {
        double off = 0.0;
        for (int p = 0; p < K - 1; p++) {
            for (int q = p + 1; q < K; q++) {
                double apq = G[p * K + q];
                off += apq * apq;
                if (fabs(apq) < 1e-14) continue;
                double app = G[p * K + p];
                double aqq = G[q * K + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                G[p * K + p] = app - t * apq;
                G[q * K + q] = aqq + t * apq;
                G[p * K + q] = 0.0;
                G[q * K + p] = 0.0;
                for (int r = 0; r < K; r++) {
                    if (r == p || r == q) continue;
                    double grp = G[r * K + p];
                    double grq = G[r * K + q];
                    G[r * K + p] = G[p * K + r] = c * grp - s * grq;
                    G[r * K + q] = G[q * K + r] = s * grp + c * grq;
                }
            }
        }
        if (off < 1e-24) break;
    }

    for (int i = 0; i < K; i++) ev[i] = G[i * K + i];
    // Sort descending
    for (int i = 0; i < K - 1; i++) {
        for (int j = i + 1; j < K; j++) {
            if (ev[j] > ev[i]) {
                double tmp = ev[i];
                ev[i] = ev[j];
                ev[j] = tmp;
            }
        }
    }
    for (int i = 0; i < 4; i++) out_evals4[i] = ev[i];

    free(V); free(W); free(G); free(Q); free(ev);
}

// Transitive reduction (Hasse diagram) from bit-packed strict future matrix C (upper triangular)
// Returns directed link CSR (row_ptr_fwd, col_idx_fwd) and symmetric CSR (row_ptr_sym, col_idx_sym)
static int64_t build_link_csr_from_C(
    int N,
    int W,
    const uint64_t *C,
    int **out_fwd_ptr,
    int **out_fwd_col,
    int **out_sym_ptr,
    int **out_sym_col,
    int *out_max_deg
) {
    // Store per-row link lists in parallel
    int *link_deg_out = (int *)calloc(N, sizeof(int));
    int *link_deg_in  = (int *)calloc(N, sizeof(int));
    int **row_links = (int **)calloc(N, sizeof(int *));

    #pragma omp parallel
    {
        uint64_t *covered = (uint64_t *)aligned_alloc(64, (size_t)W * sizeof(uint64_t));
        int cap = 1024;
        int *buf = (int *)malloc((size_t)cap * sizeof(int));

        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < N; i++) {
            const uint64_t *Ci = C + (size_t)i * W;
            memset(covered, 0, (size_t)W * sizeof(uint64_t));
            int nlinks = 0;
            int w_start = i >> 6;
            for (int w = w_start; w < W; w++) {
                uint64_t bits = Ci[w] & ~covered[w];
                while (bits) {
                    int b = __builtin_ctzll(bits);
                    bits &= bits - 1;
                    int j = (w << 6) + b;
                    if (j <= i || j >= N) continue;
                    // Re-check against covered (since earlier words may have updated covered[w])
                    if (covered[w] & (1ULL << b)) continue;
                    // (i, j) is a link!
                    if (nlinks >= cap) {
                        cap *= 2;
                        buf = (int *)realloc(buf, (size_t)cap * sizeof(int));
                    }
                    buf[nlinks++] = j;
                    // Mark future of j as covered
                    const uint64_t *Cj = C + (size_t)j * W;
                    for (int ww = w; ww < W; ww++) {
                        covered[ww] |= Cj[ww];
                    }
                    // Refresh current word bits
                    bits = Ci[w] & ~covered[w];
                    // Clear bits <= b already visited in this word
                    if (b < 63) bits &= (~0ULL << (b + 1));
                    else bits = 0;
                }
            }
            link_deg_out[i] = nlinks;
            if (nlinks > 0) {
                row_links[i] = (int *)malloc((size_t)nlinks * sizeof(int));
                memcpy(row_links[i], buf, (size_t)nlinks * sizeof(int));
            }
        }
        free(covered);
        free(buf);
    }

    int64_t total_links = 0;
    for (int i = 0; i < N; i++) {
        total_links += link_deg_out[i];
        int *rl = row_links[i];
        for (int p = 0; p < link_deg_out[i]; p++) {
            link_deg_in[rl[p]]++;
        }
    }

    int *fwd_ptr = (int *)malloc((size_t)(N + 1) * sizeof(int));
    int *fwd_col = (int *)malloc((size_t)(total_links > 0 ? total_links : 1) * sizeof(int));
    fwd_ptr[0] = 0;
    for (int i = 0; i < N; i++) {
        int d = link_deg_out[i];
        if (d > 0) {
            memcpy(fwd_col + fwd_ptr[i], row_links[i], (size_t)d * sizeof(int));
            free(row_links[i]);
        }
        fwd_ptr[i + 1] = fwd_ptr[i] + d;
    }
    free(row_links);

    int *sym_ptr = NULL;
    int *sym_col = NULL;
    int max_deg = 0;
    if (out_sym_ptr && out_sym_col) {
        sym_ptr = (int *)malloc((size_t)(N + 1) * sizeof(int));
        sym_col = (int *)malloc((size_t)(total_links > 0 ? 2 * total_links : 1) * sizeof(int));
        int *cursor = (int *)malloc((size_t)N * sizeof(int));
        sym_ptr[0] = 0;
        for (int i = 0; i < N; i++) {
            int d = link_deg_out[i] + link_deg_in[i];
            if (d > max_deg) max_deg = d;
            cursor[i] = sym_ptr[i];
            sym_ptr[i + 1] = sym_ptr[i] + d;
        }
        for (int i = 0; i < N; i++) {
            for (int p = fwd_ptr[i]; p < fwd_ptr[i + 1]; p++) {
                int j = fwd_col[p];
                sym_col[cursor[i]++] = j;
                sym_col[cursor[j]++] = i;
            }
        }
        free(cursor);
    }

    free(link_deg_out);
    free(link_deg_in);

    *out_fwd_ptr = fwd_ptr;
    *out_fwd_col = fwd_col;
    if (out_sym_ptr) *out_sym_ptr = sym_ptr;
    if (out_sym_col) *out_sym_col = sym_col;
    if (out_max_deg) *out_max_deg = max_deg;
    return total_links;
}

// ============================================================================
// Experiment A: Kasner (Type I) vs Matched FLRW vs Minkowski
// mode = 0: Minkowski (p = 0,0,0)
// mode = 1: FLRW (p = 1/3,1/3,1/3, sqrt(-g) = t)
// mode = 2: Axisymmetric Kasner (p = -1/3, 2/3, 2/3, sqrt(-g) = t)
// mode = 3: Generic Petrov Type I Kasner (p = -2/7, 3/7, 6/7, sqrt(-g) = t)
// ============================================================================
void run_kasner_batch(
    int mode, int N, int M, int seed_base,
    double t0, double t1, double Lx, double Ly, double Lz,
    double *out_qsym,
    double *out_q23,
    double *out_l1234, // size M * 4
    double *out_quad,  // size M * 6 (Txx, Tyy, Tzz, Txy, Txz, Tyz)
    double *out_nlinks,
    double *out_nrel
) {
    const int W = (N + 63) / 64;
    double p1 = 0.0, p2 = 0.0, p3 = 0.0;
    if (mode == 1)      { p1 = 1.0/3.0;  p2 = 1.0/3.0; p3 = 1.0/3.0; }
    else if (mode == 2) { p1 = -1.0/3.0; p2 = 2.0/3.0; p3 = 2.0/3.0; }
    else if (mode == 3) { p1 = -2.0/7.0; p2 = 3.0/7.0; p3 = 6.0/7.0; }

    double inv1mp1 = 1.0 / (1.0 - p1);
    double inv1mp2 = 1.0 / (1.0 - p2);
    double inv1mp3 = 1.0 / (1.0 - p3);

    pt4_t *pts = (pt4_t *)malloc((size_t)N * sizeof(pt4_t));
    float *F1 = (float *)aligned_alloc(64, (size_t)N * sizeof(float));
    float *F2 = (float *)aligned_alloc(64, (size_t)N * sizeof(float));
    float *F3 = (float *)aligned_alloc(64, (size_t)N * sizeof(float));
    uint64_t *C = (uint64_t *)aligned_alloc(64, (size_t)N * W * sizeof(uint64_t));

    double t02 = t0 * t0, t12 = t1 * t1;

    for (int m = 0; m < M; m++) {
        rng_t rng;
        rng_seed(&rng, 0x9E3779B97F4A7C15ULL * (uint64_t)(seed_base + m + 1) + (uint64_t)mode * 1315423911ULL + (uint64_t)N);

        for (int i = 0; i < N; i++) {
            double u = rng_u01(&rng);
            double t = (mode == 0) ? (t0 + u * (t1 - t0)) : sqrt(t02 + u * (t12 - t02));
            pts[i].t = (float)t;
            pts[i].x = (float)((rng_u01(&rng) - 0.5) * Lx);
            pts[i].y = (float)((rng_u01(&rng) - 0.5) * Ly);
            pts[i].z = (float)((rng_u01(&rng) - 0.5) * Lz);
        }
        qsort(pts, (size_t)N, sizeof(pt4_t), cmp_pt4);

        for (int i = 0; i < N; i++) {
            double t = pts[i].t;
            F1[i] = (float)(pow(t, 1.0 - p1) * inv1mp1);
            F2[i] = (float)(pow(t, 1.0 - p2) * inv1mp2);
            F3[i] = (float)(pow(t, 1.0 - p3) * inv1mp3);
        }

        // Build causal matrix C (bit-packed upper triangular)
        memset(C, 0, (size_t)N * W * sizeof(uint64_t));
        int64_t nrel = 0;

        #pragma omp parallel for schedule(dynamic, 64) reduction(+:nrel)
        for (int i = 0; i < N; i++) {
            uint64_t *Ci = C + (size_t)i * W;
            float xi = pts[i].x, yi = pts[i].y, zi = pts[i].z;
            float f1i = F1[i], f2i = F2[i], f3i = F3[i];
            int64_t local_rel = 0;

            if (mode == 0 || mode == 1) {
                for (int j = i + 1; j < N; j++) {
                    float dt = F1[j] - f1i;
                    float dx = pts[j].x - xi;
                    float dy = pts[j].y - yi;
                    float dz = pts[j].z - zi;
                    if (dx * dx + dy * dy + dz * dz <= dt * dt) {
                        Ci[j >> 6] |= (1ULL << (j & 63));
                        local_rel++;
                    }
                }
            } else if (mode == 2) {
                // p2 == p3 => F2 == F3, zero divisions!
                for (int j = i + 1; j < N; j++) {
                    float dF1 = F1[j] - f1i;
                    float dF2 = F2[j] - f2i;
                    float dx = pts[j].x - xi;
                    float dy = pts[j].y - yi;
                    float dz = pts[j].z - zi;
                    float dF1_2 = dF1 * dF1;
                    float dF2_2 = dF2 * dF2;
                    if (dx * dx * dF2_2 + (dy * dy + dz * dz) * dF1_2 <= dF1_2 * dF2_2) {
                        Ci[j >> 6] |= (1ULL << (j & 63));
                        local_rel++;
                    }
                }
            } else {
                for (int j = i + 1; j < N; j++) {
                    float dF1 = F1[j] - f1i;
                    float dF2 = F2[j] - f2i;
                    float dF3 = F3[j] - f3i;
                    float dx = pts[j].x - xi;
                    float dy = pts[j].y - yi;
                    float dz = pts[j].z - zi;
                    float u1 = dx / (dF1 + 1e-12f);
                    float u2 = dy / (dF2 + 1e-12f);
                    float u3 = dz / (dF3 + 1e-12f);
                    if (u1 * u1 + u2 * u2 + u3 * u3 <= 1.0f) {
                        Ci[j >> 6] |= (1ULL << (j & 63));
                        local_rel++;
                    }
                }
            }
            nrel += local_rel;
        }

        int *fwd_ptr = NULL, *fwd_col = NULL;
        int *sym_ptr = NULL, *sym_col = NULL;
        int max_deg = 0;
        int64_t nlinks = build_link_csr_from_C(N, W, C, &fwd_ptr, &fwd_col, &sym_ptr, &sym_col, &max_deg);

        // Compute rank-2 link quadrupole tensor T_ab = mean(dx_a * dx_b / (dx^2 + dy^2 + dz^2))
        double Txx = 0, Tyy = 0, Tzz = 0, Txy = 0, Txz = 0, Tyz = 0;
        int64_t cnt = 0;
        #pragma omp parallel for schedule(static) reduction(+:Txx,Tyy,Tzz,Txy,Txz,Tyz,cnt)
        for (int i = 0; i < N; i++) {
            double xi = pts[i].x, yi = pts[i].y, zi = pts[i].z;
            for (int p = fwd_ptr[i]; p < fwd_ptr[i + 1]; p++) {
                int j = fwd_col[p];
                double dx = pts[j].x - xi;
                double dy = pts[j].y - yi;
                double dz = pts[j].z - zi;
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > 1e-24) {
                    double ir2 = 1.0 / r2;
                    Txx += dx * dx * ir2;
                    Tyy += dy * dy * ir2;
                    Tzz += dz * dz * ir2;
                    Txy += dx * dy * ir2;
                    Txz += dx * dz * ir2;
                    Tyz += dy * dz * ir2;
                    cnt++;
                }
            }
        }
        double invc = (cnt > 0) ? (1.0 / (double)cnt) : 0.0;
        out_quad[m * 6 + 0] = Txx * invc;
        out_quad[m * 6 + 1] = Tyy * invc;
        out_quad[m * 6 + 2] = Tzz * invc;
        out_quad[m * 6 + 3] = Txy * invc;
        out_quad[m * 6 + 4] = Txz * invc;
        out_quad[m * 6 + 5] = Tyz * invc;

        // Compute top 4 algebraic eigenvalues of S = L + L^T
        double ev4[4] = {0};
        double shift = 0.40 * (double)max_deg + 10.0;
        top4_eigs_symmetric(N, sym_ptr, sym_col, shift, ev4);

        for (int k = 0; k < 4; k++) out_l1234[m * 4 + k] = ev4[k];
        if (ev4[1] > 1e-9 && ev4[2] > 1e-9 && ev4[3] > 1e-9) {
            out_qsym[m] = 0.5 * log((ev4[1] * ev4[2]) / (ev4[3] * ev4[3]));
            out_q23[m]  = log(ev4[1] / ev4[2]);
        } else {
            out_qsym[m] = NAN;
            out_q23[m]  = NAN;
        }
        out_nlinks[m] = (double)nlinks;
        out_nrel[m]   = (double)nrel;

        free(fwd_ptr); free(fwd_col);
        free(sym_ptr); free(sym_col);
    }

    free(pts); free(F1); free(F2); free(F3); free(C);
}

// ============================================================================
// Experiment B: Kerr Frame-Dragging (Boyer-Lindquist) vs Schwarzschild vs FLRW
// mode = 0: Kerr / Schwarzschild (M=1, spin = a_spin)
// mode = 1: FLRW control (a(t) = 1 + 0.15*t, zero g_tphi)
// ============================================================================
void run_kerr_batch(
    int mode, int N, int M, int seed_base,
    double a_spin, double r_min, double r_max, double th_min, double th_max, double t_max,
    double *out_Jlink,
    double *out_Cz,
    double *out_alpha,
    double *out_J2chain,
    double *out_qsym,
    double *out_q23,
    double *out_nlinks,
    double *out_nrel
) {
    const int W = (N + 63) / 64;
    const double Mbh = 1.0;
    const double a = (mode == 0) ? a_spin : 0.0;
    const double a2 = a * a;

    bl_t *pts = (bl_t *)malloc((size_t)N * sizeof(bl_t));
    float *xs = (float *)malloc((size_t)N * sizeof(float));
    float *ys = (float *)malloc((size_t)N * sizeof(float));
    uint64_t *C = (uint64_t *)aligned_alloc(64, (size_t)N * W * sizeof(uint64_t));

    // Rejection sampling upper bound for sqrt(-g)
    double w_max_kerr = (r_max * r_max + a2);
    double r3_min = r_min * r_min * r_min;
    double r3_max = r_max * r_max * r_max;
    double cth_max = cos(th_min);
    double cth_min = cos(th_max);

    for (int m = 0; m < M; m++) {
        rng_t rng;
        rng_seed(&rng, 0xD1B54A32D192ED03ULL * (uint64_t)(seed_base + m + 1) + (uint64_t)mode * 2654435761ULL + (uint64_t)(a_spin * 1000.0) + (uint64_t)N);

        for (int i = 0; i < N; i++) {
            double r, th, ph, t;
            if (mode == 0) {
                // Exact Kerr/Schwarzschild sqrt(-g) = (r^2 + a^2 cos^2 th) sin(th)
                while (1) {
                    r = r_min + rng_u01(&rng) * (r_max - r_min);
                    double cth = cth_min + rng_u01(&rng) * (cth_max - cth_min);
                    double w = r * r + a2 * cth * cth;
                    if (rng_u01(&rng) * w_max_kerr <= w) {
                        th = acos(cth);
                        break;
                    }
                }
                t = rng_u01(&rng) * t_max;
            } else {
                // Exact FLRW sqrt(-g) = a(t)^3 r^2 sin(th), a(t) = 1 + 0.15*t
                r = cbrt(r3_min + rng_u01(&rng) * (r3_max - r3_min));
                double cth = cth_min + rng_u01(&rng) * (cth_max - cth_min);
                th = acos(cth);
                double at_max = pow(1.0 + 0.15 * t_max, 3.0);
                while (1) {
                    t = rng_u01(&rng) * t_max;
                    double at3 = pow(1.0 + 0.15 * t, 3.0);
                    if (rng_u01(&rng) * at_max <= at3) break;
                }
            }
            ph = rng_u01(&rng) * 2.0 * M_PI;
            pts[i].t = (float)t;
            pts[i].r = (float)r;
            pts[i].th = (float)th;
            pts[i].ph = (float)ph;
        }
        qsort(pts, (size_t)N, sizeof(bl_t), cmp_bl);

        float *gtt_v   = (float *)malloc((size_t)N * sizeof(float));
        float *gtph_v  = (float *)malloc((size_t)N * sizeof(float));
        float *grr_v   = (float *)malloc((size_t)N * sizeof(float));
        float *gthth_v = (float *)malloc((size_t)N * sizeof(float));
        float *gphph_v = (float *)malloc((size_t)N * sizeof(float));
        float *am_v    = (float *)malloc((size_t)N * sizeof(float));
        float *sinth_v = (float *)malloc((size_t)N * sizeof(float));

        for (int i = 0; i < N; i++) {
            float r = pts[i].r;
            float th = pts[i].th;
            float sth = sinf(th);
            float cth = cosf(th);
            float s2 = sth * sth;
            float r2 = r * r;
            float rs = r * sth;
            xs[i] = rs * cosf(pts[i].ph);
            ys[i] = rs * sinf(pts[i].ph);
            sinth_v[i] = sth;
            am_v[i] = 1.0f + 0.15f * pts[i].t;

            if (mode == 0) {
                float sig = r2 + (float)a2 * cth * cth;
                float del = r2 - 2.0f * (float)Mbh * r + (float)a2;
                gtt_v[i]   = -(1.0f - (2.0f * (float)Mbh * r) / sig);
                gtph_v[i]  = -(2.0f * (float)Mbh * (float)a * r * s2) / sig;
                grr_v[i]   = sig / del;
                gthth_v[i] = sig;
                gphph_v[i] = (r2 + (float)a2 + (2.0f * (float)Mbh * (float)a2 * r * s2) / sig) * s2;
            }
        }

        // Build causal matrix C
        memset(C, 0, (size_t)N * W * sizeof(uint64_t));
        int64_t nrel = 0;

        #pragma omp parallel for schedule(dynamic, 64) reduction(+:nrel)
        for (int i = 0; i < N; i++) {
            uint64_t *Ci = C + (size_t)i * W;
            float ti = pts[i].t, ri = pts[i].r, thi = pts[i].th, phi = pts[i].ph;
            float gtt_i = gtt_v[i], gtph_i = gtph_v[i], grr_i = grr_v[i], gthth_i = gthth_v[i], gphph_i = gphph_v[i];
            float am_i = am_v[i], sth_i = sinth_v[i];
            int64_t local_rel = 0;

            for (int j = i + 1; j < N; j++) {
                float dt = pts[j].t - ti;
                if (dt <= 0.0f) continue;
                float dr = pts[j].r - ri;
                float dth = pts[j].th - thi;
                float dph = pts[j].ph - phi;
                if (dph > (float)M_PI) dph -= (float)(2.0 * M_PI);
                else if (dph < -(float)M_PI) dph += (float)(2.0 * M_PI);

                if (mode == 0) {
                    float gtt   = 0.5f * (gtt_i   + gtt_v[j]);
                    float gtph  = 0.5f * (gtph_i  + gtph_v[j]);
                    float grr   = 0.5f * (grr_i   + grr_v[j]);
                    float gthth = 0.5f * (gthth_i + gthth_v[j]);
                    float gphph = 0.5f * (gphph_i + gphph_v[j]);

                    float ds2 = gtt * dt * dt + 2.0f * gtph * dt * dph
                              + grr * dr * dr + gthth * dth * dth + gphph * dph * dph;
                    if (ds2 <= 0.0f) {
                        Ci[j >> 6] |= (1ULL << (j & 63));
                        local_rel++;
                    }
                } else {
                    float am = 0.5f * (am_i + am_v[j]);
                    float rm = 0.5f * (ri + pts[j].r);
                    float sth = 0.5f * (sth_i + sinth_v[j]);
                    float ds2 = -dt * dt + am * am * (dr * dr + rm * rm * (dth * dth + sth * sth * dph * dph));
                    if (ds2 <= 0.0f) {
                        Ci[j >> 6] |= (1ULL << (j & 63));
                        local_rel++;
                    }
                }
            }
            nrel += local_rel;
        }
        free(gtt_v); free(gtph_v); free(grr_v); free(gthth_v); free(gphph_v);
        free(am_v); free(sinth_v);

        int *fwd_ptr = NULL, *fwd_col = NULL;
        int *sym_ptr = NULL, *sym_col = NULL;
        int max_deg = 0;
        int64_t nlinks = build_link_csr_from_C(N, W, C, &fwd_ptr, &fwd_col, &sym_ptr, &sym_col, &max_deg);

        // Parity-odd / chiral link observables from A = L - L^T
        double sum_dph = 0.0, sum_cz = 0.0;
        int64_t n_pos = 0, n_neg = 0;
        #pragma omp parallel for schedule(static) reduction(+:sum_dph,sum_cz,n_pos,n_neg)
        for (int i = 0; i < N; i++) {
            double phi = pts[i].ph;
            double xi = xs[i], yi = ys[i];
            for (int p = fwd_ptr[i]; p < fwd_ptr[i + 1]; p++) {
                int j = fwd_col[p];
                double dph = wrap_phi((double)pts[j].ph - phi);
                sum_dph += dph;
                sum_cz += (xi * (double)ys[j] - yi * (double)xs[j]);
                if (dph > 0.0) n_pos++;
                else if (dph < 0.0) n_neg++;
            }
        }

        // 2-chain chiral flux: (L^2 - (L^T)^2) contracted with wrap(dphi)
        double sum_dph2 = 0.0;
        int64_t cnt2 = 0;
        #pragma omp parallel for schedule(dynamic, 64) reduction(+:sum_dph2,cnt2)
        for (int i = 0; i < N; i++) {
            double phi = pts[i].ph;
            int p0 = fwd_ptr[i], p1 = fwd_ptr[i + 1];
            double local_s = 0.0;
            int64_t local_c = 0;
            for (int p = p0; p < p1; p++) {
                int k = fwd_col[p];
                int q0 = fwd_ptr[k], q1 = fwd_ptr[k + 1];
                for (int q = q0; q < q1; q++) {
                    int j = fwd_col[q];
                    local_s += wrap_phi((double)pts[j].ph - phi);
                    local_c++;
                }
            }
            sum_dph2 += local_s;
            cnt2 += local_c;
        }

        out_Jlink[m]   = (nlinks > 0) ? (sum_dph / (double)nlinks) : 0.0;
        out_Cz[m]      = (nlinks > 0) ? (sum_cz  / (double)nlinks) : 0.0;
        out_alpha[m]   = (n_pos + n_neg > 0) ? ((double)(n_pos - n_neg) / (double)(n_pos + n_neg)) : 0.0;
        out_J2chain[m] = (cnt2 > 0) ? (sum_dph2 / (double)cnt2) : 0.0;

        // Also compute intrinsic Q_sym, Q_23 of L + L^T
        double ev4[4] = {0};
        double shift = (double)max_deg + 10.0;
        top4_eigs_symmetric(N, sym_ptr, sym_col, shift, ev4);
        if (ev4[1] > 1e-9 && ev4[2] > 1e-9 && ev4[3] > 1e-9) {
            out_qsym[m] = 0.5 * log((ev4[1] * ev4[2]) / (ev4[3] * ev4[3]));
            out_q23[m]  = log(ev4[1] / ev4[2]);
        } else {
            out_qsym[m] = NAN;
            out_q23[m]  = NAN;
        }
        out_nlinks[m] = (double)nlinks;
        out_nrel[m]   = (double)nrel;

        free(fwd_ptr); free(fwd_col);
        free(sym_ptr); free(sym_col);
    }

    free(pts); free(xs); free(ys); free(C);
}
