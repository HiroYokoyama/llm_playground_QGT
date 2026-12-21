#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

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

#define N_MAX_CAP 512

static int build_bd4_weights(double eps, double *w, double tol) {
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
        w[n] = eps * fn;
        if (fabs(w[n]) > tol) last_sig = n;
        qn *= q;
    }
    return last_sig + 1;
}

#define NUM_CUTS 10
static const char *CUT_NAMES[NUM_CUTS] = {
    "np600", "np800", "np1000", "np1200",
    "frac10", "frac15", "frac20", "frac25",
    "core35", "core35_f10"
};

static inline int passes_cut(int cut, int np, int N, double eta, double eta_c) {
    switch (cut) {
        case 0: return np >= 600;
        case 1: return np >= 800;
        case 2: return np >= 1000;
        case 3: return np >= 1200;
        case 4: return (double)np >= 0.10 * (double)N;
        case 5: return (double)np >= 0.15 * (double)N;
        case 6: return (double)np >= 0.20 * (double)N;
        case 7: return (double)np >= 0.25 * (double)N;
        case 8: return fabs(eta - eta_c) <= 0.35;
        case 9: return fabs(eta - eta_c) <= 0.35 && (double)np >= 0.10 * (double)N;
        default: return 0;
    }
}

static void compute_bd4_single(
    int N, int W, int geom, const CdfTable *tab,
    double eps, const double *w_bd4, int n_cut,
    const double *u_sorted, const double *s_rad,
    const double *nx, const double *ny, const double *nz,
    double *eta, double *px, double *py, double *pz,
    uint64_t *past, uint64_t *fut,
    int *n_past, double *R_est, uint8_t *active,
    double *cut_Rmean, double *cut_Rtrue, int *cut_cnt, double *cut_npmean
) {
    double eta_c = tab->eta_c;
    double h = tab->h;
    double rho = (double)N / tab->vol_phys;
    double prefactor = (8.0 / sqrt(6.0)) * sqrt(eps * rho);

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

    // Build past bitset in parallel
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < N; i++) {
        uint64_t *pi = past + (size_t)i * (size_t)W;
        double ei = eta[i], xi = px[i], yi = py[i], zi = pz[i];
        int np = 0;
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
        n_past[i] = np;
        active[i] = (np >= 600 || fabs(ei - eta_c) <= 0.35) ? 1 : 0;
    }

    // Transpose past -> fut in parallel (race-free by j-word block)
    #pragma omp parallel for schedule(static)
    for (int wj = 0; wj < W; wj++) {
        int j_start = wj << 6;
        for (int i = j_start + 1; i < N; i++) {
            uint64_t word = past[(size_t)i * (size_t)W + (size_t)wj];
            while (word) {
                int b = __builtin_ctzll(word);
                int j = j_start + b;
                fut[(size_t)j * (size_t)W + (size_t)(i >> 6)] |= (1ULL << (i & 63));
                word &= word - 1;
            }
        }
    }

    // Compute smeared BD4 estimator ONLY for active elements
    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < N; i++) {
        if (!active[i]) {
            R_est[i] = 0.0;
            continue;
        }
        const uint64_t *pi = past + (size_t)i * (size_t)W;
        int wi = i >> 6;
        double sum_w = 0.0;

        for (int wj = 0; wj <= wi; wj++) {
            uint64_t word = pi[wj];
            while (word) {
                int b = __builtin_ctzll(word);
                int j = (wj << 6) + b;
                const uint64_t *fj = fut + (size_t)j * (size_t)W;
                int cnt = 0;
                int w = wj;
                for (; w + 3 <= wi; w += 4) {
                    cnt += __builtin_popcountll(pi[w]     & fj[w])
                         + __builtin_popcountll(pi[w + 1] & fj[w + 1])
                         + __builtin_popcountll(pi[w + 2] & fj[w + 2])
                         + __builtin_popcountll(pi[w + 3] & fj[w + 3]);
                    if (cnt >= n_cut) break;
                }
                if (cnt < n_cut) {
                    for (; w <= wi; w++) {
                        cnt += __builtin_popcountll(pi[w] & fj[w]);
                        if (cnt >= n_cut) break;
                    }
                }
                if (cnt < n_cut) {
                    sum_w += w_bd4[cnt];
                }
                word &= word - 1;
            }
        }
        R_est[i] = prefactor * (1.0 - sum_w);
    }

    for (int c = 0; c < NUM_CUTS; c++) {
        cut_Rmean[c] = 0.0;
        cut_Rtrue[c] = 0.0;
        cut_cnt[c] = 0;
        cut_npmean[c] = 0.0;
    }
    for (int i = 0; i < N; i++) {
        if (!active[i]) continue;
        double rt = ricci_true(geom, eta[i], eta_c);
        for (int c = 0; c < NUM_CUTS; c++) {
            if (passes_cut(c, n_past[i], N, eta[i], eta_c)) {
                cut_Rmean[c] += R_est[i];
                cut_Rtrue[c] += rt;
                cut_npmean[c] += (double)n_past[i];
                cut_cnt[c]++;
            }
        }
    }
    for (int c = 0; c < NUM_CUTS; c++) {
        if (cut_cnt[c] > 0) {
            cut_Rmean[c] /= (double)cut_cnt[c];
            cut_Rtrue[c] /= (double)cut_cnt[c];
            cut_npmean[c] /= (double)cut_cnt[c];
        } else {
            cut_Rmean[c] = NAN;
            cut_Rtrue[c] = NAN;
            cut_npmean[c] = NAN;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <N> <M> <seed> <eta_c> <eps> <out_csv>\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    int M = atoi(argv[2]);
    uint64_t base_seed = strtoull(argv[3], NULL, 10);
    double eta_c = atof(argv[4]);
    double eps = atof(argv[5]);
    const char *out_csv = argv[6];

    double h = 1.0;
    int W = (N + 63) / 64;

    double w_bd4[N_MAX_CAP];
    int n_cut = build_bd4_weights(eps, w_bd4, 1e-5);

    CdfTable tabs[3];
    for (int g = 0; g < 3; g++) {
        build_cdf(&tabs[g], g, eta_c, h);
    }
    fprintf(stderr, "N=%d M=%d W=%d eta_c=%.2f eps=%.3f n_cut=%d threads=%d | V_mink=%.4f V_rad=%.4f V_mat=%.4f\n",
            N, M, W, eta_c, eps, n_cut, omp_get_max_threads(),
            tabs[0].vol_phys, tabs[1].vol_phys, tabs[2].vol_phys);

    FILE *fp = fopen(out_csv, "w");
    if (!fp) { perror("fopen"); return 1; }
    fprintf(fp, "triplet,N,eta_c,eps,cut,R_mink,R_rad,R_mat,R_true_mat,cnt_mink,cnt_rad,cnt_mat,npmean_mink,npmean_rad,npmean_mat\n");

    double *u_sorted = malloc((size_t)N * sizeof(double));
    double *s_rad    = malloc((size_t)N * sizeof(double));
    double *nx       = malloc((size_t)N * sizeof(double));
    double *ny       = malloc((size_t)N * sizeof(double));
    double *nz       = malloc((size_t)N * sizeof(double));
    double *eta      = malloc((size_t)N * sizeof(double));
    double *px       = malloc((size_t)N * sizeof(double));
    double *py       = malloc((size_t)N * sizeof(double));
    double *pz       = malloc((size_t)N * sizeof(double));
    uint64_t *past   = malloc((size_t)N * (size_t)W * sizeof(uint64_t));
    uint64_t *fut    = malloc((size_t)N * (size_t)W * sizeof(uint64_t));
    int *n_past      = malloc((size_t)N * sizeof(int));
    double *R_est    = malloc((size_t)N * sizeof(double));
    uint8_t *active  = malloc((size_t)N * sizeof(uint8_t));

    double t_start = omp_get_wtime();

    for (int m = 0; m < M; m++) {
        uint64_t rng = base_seed + (uint64_t)m * 1000003ULL;
        for (int i = 0; i < N; i++) {
            u_sorted[i] = rng_u01(&rng);
        }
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

        double Rmean[3][NUM_CUTS], Rtrue[3][NUM_CUTS], npmean[3][NUM_CUTS];
        int cnt[3][NUM_CUTS];

        for (int g = 0; g < 3; g++) {
            compute_bd4_single(
                N, W, g, &tabs[g], eps, w_bd4, n_cut,
                u_sorted, s_rad, nx, ny, nz,
                eta, px, py, pz, past, fut, n_past, R_est, active,
                Rmean[g], Rtrue[g], cnt[g], npmean[g]
            );
        }

        for (int c = 0; c < NUM_CUTS; c++) {
            fprintf(fp, "%d,%d,%.4f,%.4f,%s,%.8f,%.8f,%.8f,%.8f,%d,%d,%d,%.2f,%.2f,%.2f\n",
                    m, N, eta_c, eps, CUT_NAMES[c],
                    Rmean[0][c], Rmean[1][c], Rmean[2][c], Rtrue[2][c],
                    cnt[0][c], cnt[1][c], cnt[2][c],
                    npmean[0][c], npmean[1][c], npmean[2][c]);
        }

        if ((m + 1) % 10 == 0 || m == 0 || m == M - 1) {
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
    free(past); free(fut); free(n_past); free(R_est); free(active);
    return 0;
}
