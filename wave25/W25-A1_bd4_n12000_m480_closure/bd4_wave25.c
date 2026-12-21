#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s) {
    return (splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

// Geometry IDs: 0 = Mink, 1 = Rad, 2 = Mat
static inline double scale_factor(int geom, double eta, double eta_c) {
    if (geom == 0) return 1.0;
    double r = eta / eta_c;
    if (geom == 1) return r;
    return r * r;
}

static inline double ricci_true(int geom, double eta, double eta_c) {
    if (geom != 2) return 0.0;
    double r = eta / eta_c;
    double r6 = r * r * r;
    r6 *= r6;
    return 12.0 / (eta_c * eta_c * r6);
}

#define CDF_GRID 4096

typedef struct {
    double eta_c;
    double h;
    double eta_min;
    double eta_max;
    double vol_phys;
    double eta_grid[CDF_GRID + 1];
    double cdf_grid[CDF_GRID + 1];
} CdfTable;

static void build_cdf(CdfTable *tab, int geom, double eta_c, double h) {
    tab->eta_c = eta_c;
    tab->h = h;
    tab->eta_min = eta_c - h;
    tab->eta_max = eta_c + h;

    double dx = (2.0 * h) / (double)CDF_GRID;
    double cum = 0.0;
    tab->eta_grid[0] = tab->eta_min;
    tab->cdf_grid[0] = 0.0;

    for (int i = 0; i < CDF_GRID; i++) {
        double e0 = tab->eta_min + i * dx;
        double e1 = e0 + dx;
        double em = 0.5 * (e0 + e1);
        double a0 = scale_factor(geom, e0, eta_c);
        double am = scale_factor(geom, em, eta_c);
        double a1 = scale_factor(geom, e1, eta_c);
        double r0 = h - fabs(e0 - eta_c); if (r0 < 0.0) r0 = 0.0;
        double rm = h - fabs(em - eta_c); if (rm < 0.0) rm = 0.0;
        double r1 = h - fabs(e1 - eta_c); if (r1 < 0.0) r1 = 0.0;
        double f0 = (4.0 * M_PI / 3.0) * a0 * a0 * a0 * a0 * r0 * r0 * r0;
        double fm = (4.0 * M_PI / 3.0) * am * am * am * am * rm * rm * rm;
        double f1 = (4.0 * M_PI / 3.0) * a1 * a1 * a1 * a1 * r1 * r1 * r1;
        cum += (dx / 6.0) * (f0 + 4.0 * fm + f1);
        tab->eta_grid[i + 1] = e1;
        tab->cdf_grid[i + 1] = cum;
    }

    tab->vol_phys = cum;
    for (int i = 0; i <= CDF_GRID; i++) {
        tab->cdf_grid[i] /= cum;
    }
    tab->cdf_grid[CDF_GRID] = 1.0;
}

static inline double invert_cdf(const CdfTable *tab, double u) {
    if (u <= 0.0) return tab->eta_min;
    if (u >= 1.0) return tab->eta_max;
    int lo = 0, hi = CDF_GRID;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (tab->cdf_grid[mid] <= u) lo = mid;
        else hi = mid;
    }
    double c0 = tab->cdf_grid[lo];
    double c1 = tab->cdf_grid[hi];
    double frac = (c1 > c0) ? (u - c0) / (c1 - c0) : 0.0;
    return tab->eta_grid[lo] + frac * (tab->eta_grid[hi] - tab->eta_grid[lo]);
}

#define N_MAX_CAP 2048
#define MAX_EPS 8

static int build_bd4_weights(double eps, double *w, double tol) {
    memset(w, 0, N_MAX_CAP * sizeof(double));
    if (eps >= 1.0) {
        w[0] = 1.0;
        w[1] = -9.0;
        w[2] = 16.0;
        w[3] = -8.0;
        return 4;
    }
    double q = 1.0 - eps;
    double r = eps / q;
    double qn = 1.0;
    int last_sig = 0;
    for (int n = 0; n < N_MAX_CAP; n++) {
        double fn = qn * (1.0
                        - 9.0 * r * (double)n
                        + 8.0 * r * r * (double)n * (double)(n - 1)
                        - (4.0 / 3.0) * r * r * r * (double)n * (double)(n - 1) * (double)(n - 2));
        double val = eps * fn;
        w[n] = val;
        if (fabs(val) > tol) last_sig = n;
        qn *= q;
    }
    return last_sig + 1;
}

#define NUM_CUTS 10
static const char *CUT_NAMES[NUM_CUTS] = {
    "np1000", "frac08", "frac10", "frac12", "frac125",
    "frac15", "frac18", "frac20",
    "ub_15_55_f12", "ub_15_55_f15"
};

static inline int passes_cut(int cut, int np, int N, double eta, double eta_c) {
    double d = eta - eta_c;
    double f = (double)np / (double)N;
    switch (cut) {
        case 0: return np >= 1000;
        case 1: return f >= 0.08;
        case 2: return f >= 0.10;
        case 3: return f >= 0.12;
        case 4: return f >= 0.125;
        case 5: return f >= 0.15;
        case 6: return f >= 0.18;
        case 7: return f >= 0.20;
        case 8: return d >= 0.15 && d <= 0.55 && f >= 0.12;
        case 9: return d >= 0.15 && d <= 0.55 && f >= 0.15;
        default: return 0;
    }
}

static inline int is_active_elem(int np, int N, double eta, double eta_c, int use_np1000) {
    double f = (double)np / (double)N;
    if (f >= 0.12) return 1;
    if (use_np1000 && np >= 1000) return 1;
    return 0;
}

static void compute_bd4_multi_eps(
    int N, int W, int geom, const CdfTable *tab,
    int n_eps, const double *eps_arr,
    const double (*w_bd4)[N_MAX_CAP], int n_cut_max,
    int use_np1000,
    const double *u_sorted, const double *s_rad,
    const double *nx, const double *ny, const double *nz,
    double *eta, double *px, double *py, double *pz,
    uint64_t * __restrict__ past, uint64_t * __restrict__ fut,
    int *n_past, uint8_t *active,
    double *R_est_mat, // [n_eps * N]
    double (*cut_Rmean)[NUM_CUTS], double *cut_Rtrue, int *cut_cnt, double *cut_npmean
) {
    double eta_c = tab->eta_c;
    double h = tab->h;
    double rho = (double)N / tab->vol_phys;
    double prefactor[MAX_EPS];
    for (int e = 0; e < n_eps; e++) {
        prefactor[e] = (8.0 / sqrt(6.0)) * sqrt(eps_arr[e] * rho);
    }

    for (int i = 0; i < N; i++) {
        double e = invert_cdf(tab, u_sorted[i]);
        double r_max = h - fabs(e - eta_c);
        if (r_max < 0.0) r_max = 0.0;
        double r = cbrt(s_rad[i]) * r_max;
        eta[i] = e;
        px[i] = r * nx[i];
        py[i] = r * ny[i];
        pz[i] = r * nz[i];
    }

    memset(past, 0, (size_t)N * (size_t)W * sizeof(uint64_t));
    memset(fut,  0, (size_t)N * (size_t)W * sizeof(uint64_t));

    // Build past bitset in parallel (AVX-512 vectorized distance check)
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < N; i++) {
        uint64_t *pi = past + (size_t)i * (size_t)W;
        double ei = eta[i], xi = px[i], yi = py[i], zi = pz[i];
        int np = 0;

#ifdef __AVX512F__
        __m512d vei = _mm512_set1_pd(ei);
        __m512d vxi = _mm512_set1_pd(xi);
        __m512d vyi = _mm512_set1_pd(yi);
        __m512d vzi = _mm512_set1_pd(zi);

        int j = 0;
        for (; j + 63 < i; j += 64) {
            uint64_t word = 0;
            for (int k = 0; k < 8; k++) {
                int idx = j + (k << 3);
                __m512d dt = _mm512_sub_pd(vei, _mm512_load_pd(eta + idx));
                __m512d dx = _mm512_sub_pd(vxi, _mm512_load_pd(px + idx));
                __m512d dy = _mm512_sub_pd(vyi, _mm512_load_pd(py + idx));
                __m512d dz = _mm512_sub_pd(vzi, _mm512_load_pd(pz + idx));
                __m512d dt2 = _mm512_mul_pd(dt, dt);
                __m512d dr2 = _mm512_fmadd_pd(dx, dx, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dz, dz)));
                __mmask8 m = _mm512_cmp_pd_mask(dt2, dr2, _CMP_GT_OQ);
                word |= ((uint64_t)m) << (k << 3);
            }
            pi[j >> 6] = word;
            np += __builtin_popcountll(word);
        }
        for (; j < i; j++) {
            double dt = ei - eta[j];
            double dx = xi - px[j];
            double dy = yi - py[j];
            double dz = zi - pz[j];
            if (dt * dt > dx * dx + dy * dy + dz * dz) {
                pi[j >> 6] |= (1ULL << (j & 63));
                np++;
            }
        }
#else
        for (int j = 0; j < i; j++) {
            double dt = ei - eta[j];
            double dx = xi - px[j];
            double dy = yi - py[j];
            double dz = zi - pz[j];
            if (dt * dt > dx * dx + dy * dy + dz * dz) {
                pi[j >> 6] |= (1ULL << (j & 63));
                np++;
            }
        }
#endif
        n_past[i] = np;
        active[i] = (uint8_t)is_active_elem(np, N, ei, eta_c, use_np1000);
    }

    // Transpose past -> fut in parallel (race-free by j-word block)
    #pragma omp parallel for schedule(dynamic, 4)
    for (int wj = 0; wj < W; wj++) {
        int j_start = wj << 6;
        for (int i = j_start + 1; i < N; i++) {
            uint64_t word = past[(size_t)i * (size_t)W + (size_t)wj];
            if (!word) continue;
            int wi = i >> 6;
            uint64_t bit = 1ULL << (i & 63);
            while (word) {
                int b = __builtin_ctzll(word);
                int j = j_start + b;
                fut[(size_t)j * (size_t)W + (size_t)wi] |= bit;
                word &= word - 1;
            }
        }
    }

    // Compute smeared BD4 estimator for ALL eps simultaneously in one pass
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < N; i++) {
        if (!active[i]) {
            for (int e = 0; e < n_eps; e++) R_est_mat[e * N + i] = 0.0;
            continue;
        }
        const uint64_t * __restrict__ pi = past + (size_t)i * (size_t)W;
        int wi = i >> 6;
        int wi8 = (wi + 8) & ~7; // exclusive upper bound, multiple of 8

        double sum_w[MAX_EPS];
        for (int e = 0; e < n_eps; e++) sum_w[e] = 0.0;

        // Scan wj descending (nearest elements first -> hottest in L2/L3 cache)
        for (int wj = wi; wj >= 0; wj--) {
            uint64_t word = pi[wj];
            if (!word) continue;
            int w0 = wj & ~7; // inclusive lower bound, multiple of 8
            while (word) {
                int b = __builtin_ctzll(word);
                int j = (wj << 6) + b;
                word &= word - 1;
                if (word) {
                    int jnext = (wj << 6) + __builtin_ctzll(word);
                    _mm_prefetch((const char *)(fut + (size_t)jnext * (size_t)W + w0), _MM_HINT_T0);
                }
                const uint64_t * __restrict__ fj = fut + (size_t)j * (size_t)W;
                int cnt = 0;

#if defined(__AVX512VPOPCNTDQ__) && defined(__AVX512F__)
                int w = w0;
                for (; w + 31 < wi8; w += 32) {
                    __m512i v0 = _mm512_popcnt_epi64(_mm512_and_si512(_mm512_load_si512((const __m512i *)(pi + w)),      _mm512_load_si512((const __m512i *)(fj + w))));
                    __m512i v1 = _mm512_popcnt_epi64(_mm512_and_si512(_mm512_load_si512((const __m512i *)(pi + w + 8)),  _mm512_load_si512((const __m512i *)(fj + w + 8))));
                    __m512i v2 = _mm512_popcnt_epi64(_mm512_and_si512(_mm512_load_si512((const __m512i *)(pi + w + 16)), _mm512_load_si512((const __m512i *)(fj + w + 16))));
                    __m512i v3 = _mm512_popcnt_epi64(_mm512_and_si512(_mm512_load_si512((const __m512i *)(pi + w + 24)), _mm512_load_si512((const __m512i *)(fj + w + 24))));
                    __m512i s = _mm512_add_epi64(_mm512_add_epi64(v0, v1), _mm512_add_epi64(v2, v3));
                    cnt += (int)_mm512_reduce_add_epi64(s);
                    if (cnt >= n_cut_max) break;
                }
                if (cnt < n_cut_max) {
                    __m512i s = _mm512_setzero_si512();
                    for (; w < wi8; w += 8) {
                        s = _mm512_add_epi64(s, _mm512_popcnt_epi64(_mm512_and_si512(_mm512_load_si512((const __m512i *)(pi + w)), _mm512_load_si512((const __m512i *)(fj + w)))));
                    }
                    cnt += (int)_mm512_reduce_add_epi64(s);
                }
#else
                for (int w = wj; w <= wi; w++) {
                    cnt += __builtin_popcountll(pi[w] & fj[w]);
                    if (cnt >= n_cut_max) break;
                }
#endif
                if (cnt < n_cut_max) {
                    for (int e = 0; e < n_eps; e++) {
                        sum_w[e] += w_bd4[e][cnt];
                    }
                }
            }
        }
        for (int e = 0; e < n_eps; e++) {
            R_est_mat[e * N + i] = prefactor[e] * (1.0 - sum_w[e]);
        }
    }

    for (int c = 0; c < NUM_CUTS; c++) {
        cut_Rtrue[c] = 0.0;
        cut_cnt[c] = 0;
        cut_npmean[c] = 0.0;
        for (int e = 0; e < n_eps; e++) cut_Rmean[e][c] = 0.0;
    }
    for (int i = 0; i < N; i++) {
        if (!active[i]) continue;
        double rt = ricci_true(geom, eta[i], eta_c);
        for (int c = 0; c < NUM_CUTS; c++) {
            if (passes_cut(c, n_past[i], N, eta[i], eta_c)) {
                for (int e = 0; e < n_eps; e++) {
                    cut_Rmean[e][c] += R_est_mat[e * N + i];
                }
                cut_Rtrue[c] += rt;
                cut_npmean[c] += (double)n_past[i];
                cut_cnt[c]++;
            }
        }
    }
    for (int c = 0; c < NUM_CUTS; c++) {
        if (cut_cnt[c] > 0) {
            double inv = 1.0 / (double)cut_cnt[c];
            for (int e = 0; e < n_eps; e++) cut_Rmean[e][c] *= inv;
            cut_Rtrue[c] *= inv;
            cut_npmean[c] *= inv;
        } else {
            for (int e = 0; e < n_eps; e++) cut_Rmean[e][c] = NAN;
            cut_Rtrue[c] = NAN;
            cut_npmean[c] = NAN;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 8) {
        fprintf(stderr, "Usage: %s <N> <M> <seed> <eta_c> <eps_csv> <use_np1000:0|1> <out_csv> [tol]\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    int M = atoi(argv[2]);
    uint64_t base_seed = strtoull(argv[3], NULL, 10);
    double eta_c = atof(argv[4]);
    char eps_buf[256];
    strncpy(eps_buf, argv[5], sizeof(eps_buf) - 1);
    eps_buf[sizeof(eps_buf) - 1] = '\0';
    int use_np1000 = atoi(argv[6]);
    const char *out_csv = argv[7];
    double tol = (argc >= 9) ? atof(argv[8]) : 1e-4;

    double eps_arr[MAX_EPS];
    int n_eps = 0;
    char *tok = strtok(eps_buf, ",");
    while (tok && n_eps < MAX_EPS) {
        eps_arr[n_eps++] = atof(tok);
        tok = strtok(NULL, ",");
    }
    if (n_eps == 0) {
        fprintf(stderr, "No eps values parsed\n");
        return 1;
    }

    double h = 1.0;
    int W_raw = (N + 63) / 64;
    int W = (W_raw + 7) & ~7;

    static double w_bd4[MAX_EPS][N_MAX_CAP];
    int n_cut_max = 0;
    for (int e = 0; e < n_eps; e++) {
        int nc = build_bd4_weights(eps_arr[e], w_bd4[e], tol);
        if (nc > n_cut_max) n_cut_max = nc;
    }

    CdfTable tabs[3];
    for (int g = 0; g < 3; g++) build_cdf(&tabs[g], g, eta_c, h);

    fprintf(stderr, "BD4_W24 N=%d M=%d W=%d(raw=%d) eta_c=%.2f n_eps=%d tol=%.1e n_cut_max=%d use_np1000=%d threads=%d | eps=",
            N, M, W, W_raw, eta_c, n_eps, tol, n_cut_max, use_np1000, omp_get_max_threads());
    for (int e = 0; e < n_eps; e++) fprintf(stderr, "%.5f%s", eps_arr[e], (e + 1 < n_eps) ? "," : "\n");
    fflush(stderr);

    FILE *fp = fopen(out_csv, "w");
    if (!fp) { perror("fopen"); return 1; }
    fprintf(fp, "triplet,N,eta_c,eps,cut,R_mink,R_rad,R_mat,R_true_mat,cnt_mink,cnt_rad,cnt_mat,npmean_mink,npmean_rad,npmean_mat\n");

    size_t Npad = (size_t)((N + 7) & ~7);
    double *u_sorted  = malloc((size_t)N * sizeof(double));
    double *s_rad     = malloc((size_t)N * sizeof(double));
    double *nx        = malloc((size_t)N * sizeof(double));
    double *ny        = malloc((size_t)N * sizeof(double));
    double *nz        = malloc((size_t)N * sizeof(double));
    double *eta       = aligned_alloc(64, Npad * sizeof(double));
    double *px        = aligned_alloc(64, Npad * sizeof(double));
    double *py        = aligned_alloc(64, Npad * sizeof(double));
    double *pz        = aligned_alloc(64, Npad * sizeof(double));
    uint64_t *past    = aligned_alloc(64, (size_t)N * (size_t)W * sizeof(uint64_t));
    uint64_t *fut     = aligned_alloc(64, (size_t)N * (size_t)W * sizeof(uint64_t));
    int *n_past       = malloc((size_t)N * sizeof(int));
    uint8_t *active   = malloc((size_t)N * sizeof(uint8_t));
    double *R_est_mat = malloc((size_t)n_eps * (size_t)N * sizeof(double));

    if (!past || !fut || !eta || !px || !py || !pz || !R_est_mat) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    double t_start = omp_get_wtime();

    for (int m = 0; m < M; m++) {
        uint64_t rng = base_seed + (uint64_t)m * 1000003ULL;
        for (int i = 0; i < N; i++) u_sorted[i] = rng_u01(&rng);
        qsort(u_sorted, (size_t)N, sizeof(double), cmp_double);

        for (int i = 0; i < N; i++) {
            s_rad[i] = rng_u01(&rng);
            double z = 2.0 * rng_u01(&rng) - 1.0;
            double phi = 2.0 * M_PI * rng_u01(&rng);
            double st = sqrt(1.0 - z * z);
            nx[i] = st * cos(phi);
            ny[i] = st * sin(phi);
            nz[i] = z;
        }

        double Rmean[3][MAX_EPS][NUM_CUTS];
        double Rtrue[3][NUM_CUTS], npmean[3][NUM_CUTS];
        int cnt[3][NUM_CUTS];

        for (int g = 0; g < 3; g++) {
            compute_bd4_multi_eps(
                N, W, g, &tabs[g], n_eps, eps_arr,
                w_bd4, n_cut_max, use_np1000,
                u_sorted, s_rad, nx, ny, nz,
                eta, px, py, pz, past, fut, n_past, active, R_est_mat,
                Rmean[g], Rtrue[g], cnt[g], npmean[g]
            );
        }

        for (int e = 0; e < n_eps; e++) {
            for (int c = 0; c < NUM_CUTS; c++) {
                fprintf(fp, "%d,%d,%.4f,%.5f,%s,%.8f,%.8f,%.8f,%.8f,%d,%d,%d,%.2f,%.2f,%.2f\n",
                        m, N, eta_c, eps_arr[e], CUT_NAMES[c],
                        Rmean[0][e][c], Rmean[1][e][c], Rmean[2][e][c], Rtrue[2][c],
                        cnt[0][c], cnt[1][c], cnt[2][c],
                        npmean[0][c], npmean[1][c], npmean[2][c]);
            }
        }

        if ((m + 1) % 10 == 0 || m == 0 || m == M - 1) {
            fflush(fp);
            double elapsed = omp_get_wtime() - t_start;
            fprintf(stderr, "  [%d/%d] elapsed=%.2fs (%.3fs/triplet)\n",
                    m + 1, M, elapsed, elapsed / (double)(m + 1));
            fflush(stderr);
        }
    }

    fclose(fp);
    double total = omp_get_wtime() - t_start;
    fprintf(stderr, "DONE N=%d M=%d total=%.2fs (%.3fs/triplet)\n", N, M, total, total / (double)M);

    free(u_sorted); free(s_rad); free(nx); free(ny); free(nz);
    free(eta); free(px); free(py); free(pz);
    free(past); free(fut); free(n_past); free(active); free(R_est_mat);
    return 0;
}
