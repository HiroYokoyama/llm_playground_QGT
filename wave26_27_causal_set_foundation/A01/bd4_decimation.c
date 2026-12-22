/*
 * bd4_decimation.c
 *
 * Pure-local C/OpenMP discrete causal-set decimation RG flow simulator.
 * Sprinkles N points uniformly w.r.t. sqrt(-g) d^4x in conformally flat
 * causal diamonds:
 *   0: Minkowski (R = 0)
 *   1: de Sitter dS4, a(eta) = -1/(H eta), R = 12 H^2 (exact constant)
 *   2: Matter-dominated FLRW, a(eta) = eta^2, R(eta) = 12 / eta^6
 *
 * Evaluates the exact 4D Benincasa-Dowker (BD4) action / operator
 *   B^(4)_p(1)(x) = (4/sqrt(6)) * sqrt(rho_p) * (-1 + sum_{k=0}^3 alpha_k n_k(x))
 *   alpha = {1, -9, 16, -8}
 * AND the Sorkin-BD4 smeared non-local estimator (eps = 0.15)
 * across Poisson decimation fractions p in {1.0, 0.75, 0.50, 0.35, 0.25, 0.15}.
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp bd4_decimation.c -lm -o bd4_decimation
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <omp.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const double ALPHA_BD4[4] = {1.0, -9.0, 16.0, -8.0};
static const double PREFAC_BD4 = 4.0 / 2.449489742783178098197; /* 4 / sqrt(6) */

/* Fast xorshift64* PRNG */
static inline uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static inline double rng_uniform(uint64_t *state) {
    return (double)(rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct {
    double eta;
    double x, y, z;
} Point4D;

static int cmp_point_eta(const void *a, const void *b) {
    const Point4D *pa = (const Point4D *)a;
    const Point4D *pb = (const Point4D *)b;
    if (pa->eta < pb->eta) return -1;
    if (pa->eta > pb->eta) return 1;
    return 0;
}

/* Scale factor a(eta) for the 3 spacetimes */
static inline double scale_factor(int metric, double eta) {
    if (metric == 0) return 1.0;              /* Minkowski */
    if (metric == 1) return -1.0 / eta;       /* dS4 with H = 1 */
    return eta * eta;                         /* Matter-FLRW with c = 1 */
}

/* Exact Ricci scalar R(eta) */
static inline double ricci_scalar(int metric, double eta) {
    if (metric == 0) return 0.0;
    if (metric == 1) return 12.0;             /* 12 H^2 with H = 1 */
    double e2 = eta * eta;
    return 12.0 / (e2 * e2 * e2);             /* 12 / eta^6 */
}

/* Compute exact volume and build CDF table for exact eta sampling */
static double build_eta_cdf(int metric, double eta0, double eta1,
                            int nbins, double *cdf, double *eta_grid) {
    double etac = 0.5 * (eta0 + eta1);
    double half = 0.5 * (eta1 - eta0);
    double de = (eta1 - eta0) / nbins;
    cdf[0] = 0.0;
    eta_grid[0] = eta0;
    for (int i = 0; i < nbins; i++) {
        double e_mid = eta0 + (i + 0.5) * de;
        double e_hi = eta0 + (i + 1) * de;
        double r = half - fabs(e_mid - etac);
        if (r < 0.0) r = 0.0;
        double a = scale_factor(metric, e_mid);
        double a4 = a * a * a * a;
        double dV = a4 * (4.0 * M_PI / 3.0) * (r * r * r) * de;
        cdf[i + 1] = cdf[i] + dV;
        eta_grid[i + 1] = e_hi;
    }
    double total_V = cdf[nbins];
    for (int i = 0; i <= nbins; i++) {
        cdf[i] /= total_V;
    }
    return total_V;
}

static double sample_eta(uint64_t *rng, int nbins, const double *cdf, const double *eta_grid) {
    double u = rng_uniform(rng);
    int lo = 0, hi = nbins;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (cdf[mid] <= u) lo = mid;
        else hi = mid;
    }
    double f = (u - cdf[lo]) / (cdf[hi] - cdf[lo] + 1e-30);
    return eta_grid[lo] + f * (eta_grid[hi] - eta_grid[lo]);
}

static void sprinkle_diamond(Point4D *pts, int N, int metric,
                             double eta0, double eta1,
                             uint64_t seed, double *out_V) {
    const int nbins = 4096;
    double *cdf = (double *)malloc((nbins + 1) * sizeof(double));
    double *eta_grid = (double *)malloc((nbins + 1) * sizeof(double));
    *out_V = build_eta_cdf(metric, eta0, eta1, nbins, cdf, eta_grid);

    double etac = 0.5 * (eta0 + eta1);
    double half = 0.5 * (eta1 - eta0);
    uint64_t rng = seed ^ 0x9E3779B97F4A7C15ULL;

    for (int i = 0; i < N; i++) {
        double e = sample_eta(&rng, nbins, cdf, eta_grid);
        double rmax = half - fabs(e - etac);
        if (rmax < 0.0) rmax = 0.0;
        /* Uniform inside 3-ball of radius rmax */
        double u = rng_uniform(&rng);
        double r = rmax * cbrt(u);
        double cos_th = 2.0 * rng_uniform(&rng) - 1.0;
        double sin_th = sqrt(fmax(0.0, 1.0 - cos_th * cos_th));
        double phi = 2.0 * M_PI * rng_uniform(&rng);
        pts[i].eta = e;
        pts[i].x = r * sin_th * cos(phi);
        pts[i].y = r * sin_th * sin(phi);
        pts[i].z = r * cos_th;
    }

    qsort(pts, N, sizeof(Point4D), cmp_point_eta);
    free(cdf);
    free(eta_grid);
}

/* Smeared BD4 weight function (Sorkin 2007 / Benincasa-Dowker 2010) */
static double smeared_weight(int k, double eps) {
    /*
     * f_eps(k) = eps * (1-eps)^k * [ 1 - 9*(eps/(1-eps))*k
     *            + 8*(eps/(1-eps))^2 * k*(k-1)
     *            - (4/3)*(eps/(1-eps))^3 * k*(k-1)*(k-2) ]
     * Note: for stability, factor out (1-eps)^(k-3) carefully.
     */
    if (k < 0) return 0.0;
    double om = 1.0 - eps;
    /* Binomial-scaled terms avoiding division by zero */
    double t0 = pow(om, k);
    double t1 = (k >= 1) ? (-9.0 * eps * k * pow(om, k - 1)) : 0.0;
    double t2 = (k >= 2) ? (8.0 * eps * eps * (double)k * (k - 1) * pow(om, k - 2)) : 0.0;
    double t3 = (k >= 3) ? (-(4.0 / 3.0) * eps * eps * eps * (double)k * (k - 1) * (k - 2) * pow(om, k - 3)) : 0.0;
    return eps * (t0 + t1 + t2 + t3);
}

/* Run one metric across all realizations and p values */
static void run_metric(const char *name, int metric,
                       double eta0, double eta1,
                       double target_lo, double target_hi,
                       int N, int n_realizations, int n_thin_per_real,
                       double eps_smear,
                       const double *p_vals, int n_p,
                       FILE *fp, int is_last_metric) {

    fprintf(fp, "    \"%s\": {\n", name);
    fprintf(fp, "      \"N\": %d,\n", N);
    fprintf(fp, "      \"eta_range\": [%.4f, %.4f],\n", eta0, eta1);
    fprintf(fp, "      \"target_eta_range\": [%.4f, %.4f],\n", target_lo, target_hi);
    fprintf(fp, "      \"eps_smear\": %.4f,\n", eps_smear);
    fprintf(fp, "      \"n_realizations\": %d,\n", n_realizations);
    fprintf(fp, "      \"n_thin_per_real\": %d,\n", n_thin_per_real);
    fprintf(fp, "      \"results\": [\n");

    int nwords = (N + 63) / 64;

    /* Accumulators per p */
    double *sum_B_bare    = (double *)calloc(n_p, sizeof(double));
    double *sum2_B_bare   = (double *)calloc(n_p, sizeof(double));
    double *sum_B_smear   = (double *)calloc(n_p, sizeof(double));
    double *sum2_B_smear  = (double *)calloc(n_p, sizeof(double));
    double *sum_R_true    = (double *)calloc(n_p, sizeof(double));
    double *sum_rho_p     = (double *)calloc(n_p, sizeof(double));
    double *sum_S_bd4     = (double *)calloc(n_p, sizeof(double));
    double *sum_N_kept    = (double *)calloc(n_p, sizeof(double));
    double *sum_N_target  = (double *)calloc(n_p, sizeof(double));
    double *sum_n0        = (double *)calloc(n_p, sizeof(double));
    double *sum_n1        = (double *)calloc(n_p, sizeof(double));
    double *sum_n2        = (double *)calloc(n_p, sizeof(double));
    double *sum_n3        = (double *)calloc(n_p, sizeof(double));
    int    *count_samples = (int *)calloc(n_p, sizeof(int));

    /* Precompute smeared weights up to k_max = 160 (tail is < 1e-10 for eps=0.15) */
    const int k_max_smear = 200;
    double *w_smear = (double *)malloc((k_max_smear + 1) * sizeof(double));
    for (int k = 0; k <= k_max_smear; k++) {
        w_smear[k] = smeared_weight(k, eps_smear);
    }

    for (int r = 0; r < n_realizations; r++) {
        Point4D *pts = (Point4D *)malloc(N * sizeof(Point4D));
        double V_tot = 0.0;
        uint64_t seed = 1000003ULL * (uint64_t)(metric + 1) + 7919ULL * (uint64_t)(r + 1);
        sprinkle_diamond(pts, N, metric, eta0, eta1, seed, &V_tot);
        double rho0 = (double)N / V_tot;

        /* Build causal matrix bitsets: past[i] and future[j] */
        uint64_t *past = (uint64_t *)calloc((size_t)N * nwords, sizeof(uint64_t));
        uint64_t *future = (uint64_t *)calloc((size_t)N * nwords, sizeof(uint64_t));

        #pragma omp parallel for schedule(dynamic, 64)
        for (int i = 0; i < N; i++) {
            double ei = pts[i].eta;
            double xi = pts[i].x, yi = pts[i].y, zi = pts[i].z;
            uint64_t *pi = past + (size_t)i * nwords;
            for (int j = 0; j < i; j++) {
                double de = ei - pts[j].eta;
                double dx = xi - pts[j].x;
                double dy = yi - pts[j].y;
                double dz = zi - pts[j].z;
                if (de * de > dx * dx + dy * dy + dz * dz) {
                    pi[j >> 6] |= (1ULL << (j & 63));
                }
            }
        }
        /* Transpose past -> future */
        for (int i = 0; i < N; i++) {
            uint64_t *pi = past + (size_t)i * nwords;
            for (int w = 0; w <= (i >> 6); w++) {
                uint64_t word = pi[w];
                while (word) {
                    int b = __builtin_ctzll(word);
                    int j = (w << 6) + b;
                    future[(size_t)j * nwords + (i >> 6)] |= (1ULL << (i & 63));
                    word &= word - 1;
                }
            }
        }

        /* Loop over decimation fractions p */
        for (int ip = 0; ip < n_p; ip++) {
            double p = p_vals[ip];
            int n_thin = (p >= 0.9999) ? 1 : n_thin_per_real;

            for (int t = 0; t < n_thin; t++) {
                uint64_t *keep = (uint64_t *)calloc(nwords, sizeof(uint64_t));
                uint64_t trng = seed ^ ((uint64_t)(ip + 1) * 2654435761ULL) ^ ((uint64_t)(t + 1) * 40503ULL);
                int N_kept = 0;
                for (int i = 0; i < N; i++) {
                    if (p >= 0.9999 || rng_uniform(&trng) < p) {
                        keep[i >> 6] |= (1ULL << (i & 63));
                        N_kept++;
                    }
                }

                double rho_p = p * rho0;
                double prefac_bare = PREFAC_BD4 * sqrt(rho_p);
                double prefac_smear = PREFAC_BD4 * sqrt(eps_smear * rho_p);

                double local_sum_bare = 0.0;
                double local_sum_smear = 0.0;
                double local_sum_R = 0.0;
                long long local_n0 = 0, local_n1 = 0, local_n2 = 0, local_n3 = 0;
                int local_ntarget = 0;

                /* Evaluate BD4 on target slice points in C_p */
                #pragma omp parallel for schedule(dynamic, 32) reduction(+:local_sum_bare,local_sum_smear,local_sum_R,local_n0,local_n1,local_n2,local_n3,local_ntarget)
                for (int i = 0; i < N; i++) {
                    if (!((keep[i >> 6] >> (i & 63)) & 1ULL)) continue;
                    double ei = pts[i].eta;
                    if (ei < target_lo || ei > target_hi) continue;

                    local_ntarget++;
                    local_sum_R += ricci_scalar(metric, ei);

                    long long c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    double smear_acc = 0.0;
                    const uint64_t *pi = past + (size_t)i * nwords;
                    int wi_max = (i >> 6);

                    for (int wj = 0; wj <= wi_max; wj++) {
                        uint64_t word = pi[wj] & keep[wj];
                        while (word) {
                            int b = __builtin_ctzll(word);
                            int j = (wj << 6) + b;
                            word &= word - 1;
                            /* Count |I(j, i) intersect C_p| */
                            const uint64_t *fj = future + (size_t)j * nwords;
                            int cnt = 0;
                            for (int w = wj; w <= wi_max; w++) {
                                cnt += __builtin_popcountll(fj[w] & pi[w] & keep[w]);
                                if (cnt > k_max_smear) break;
                            }
                            if (cnt == 0) c0++;
                            else if (cnt == 1) c1++;
                            else if (cnt == 2) c2++;
                            else if (cnt == 3) c3++;

                            if (cnt <= k_max_smear) {
                                smear_acc += w_smear[cnt];
                            }
                        }
                    }

                    double b_bare = prefac_bare * (-1.0 + ALPHA_BD4[0] * c0 + ALPHA_BD4[1] * c1
                                                        + ALPHA_BD4[2] * c2 + ALPHA_BD4[3] * c3);
                    double b_smear = prefac_smear * (-1.0 + smear_acc);

                    local_sum_bare += b_bare;
                    local_sum_smear += b_smear;
                    local_n0 += c0;
                    local_n1 += c1;
                    local_n2 += c2;
                    local_n3 += c3;
                }

                if (local_ntarget > 0) {
                    double mean_bare = local_sum_bare / local_ntarget;
                    double mean_smear = local_sum_smear / local_ntarget;
                    double mean_R = local_sum_R / local_ntarget;
                    /* Discrete BD4 action per unit volume proxy: -2 <B^(4)(1)> ~ R */
                    double S_proxy = (1.0 - (double)(local_n0 - 9*local_n1 + 16*local_n2 - 8*local_n3) / local_ntarget);

                    sum_B_bare[ip]   += mean_bare;
                    sum2_B_bare[ip]  += mean_bare * mean_bare;
                    sum_B_smear[ip]  += mean_smear;
                    sum2_B_smear[ip] += mean_smear * mean_smear;
                    sum_R_true[ip]   += mean_R;
                    sum_rho_p[ip]    += rho_p;
                    sum_S_bd4[ip]    += S_proxy;
                    sum_N_kept[ip]   += (double)N_kept;
                    sum_N_target[ip] += (double)local_ntarget;
                    sum_n0[ip]       += (double)local_n0 / local_ntarget;
                    sum_n1[ip]       += (double)local_n1 / local_ntarget;
                    sum_n2[ip]       += (double)local_n2 / local_ntarget;
                    sum_n3[ip]       += (double)local_n3 / local_ntarget;
                    count_samples[ip]++;
                }

                free(keep);
            }
        }

        free(past);
        free(future);
        free(pts);
    }

    for (int ip = 0; ip < n_p; ip++) {
        int ns = count_samples[ip];
        double mb = sum_B_bare[ip] / ns;
        double vb = fmax(0.0, sum2_B_bare[ip] / ns - mb * mb);
        double seb = sqrt(vb / ns);

        double ms = sum_B_smear[ip] / ns;
        double vs = fmax(0.0, sum2_B_smear[ip] / ns - ms * ms);
        double ses = sqrt(vs / ns);

        double mR = sum_R_true[ip] / ns;
        double mrho = sum_rho_p[ip] / ns;
        double k_scale = pow(mrho, 0.25);

        /* Convention: <B^(4)(1)> = -0.5 * R  =>  R_hat = -2 * <B^(4)(1)> */
        double Rhat_bare = -2.0 * mb;
        double Rhat_bare_se = 2.0 * seb;
        double Rhat_smear = -2.0 * ms;
        double Rhat_smear_se = 2.0 * ses;

        fprintf(fp, "        {\n");
        fprintf(fp, "          \"p\": %.4f,\n", p_vals[ip]);
        fprintf(fp, "          \"n_samples\": %d,\n", ns);
        fprintf(fp, "          \"mean_N_kept\": %.2f,\n", sum_N_kept[ip] / ns);
        fprintf(fp, "          \"mean_N_target\": %.2f,\n", sum_N_target[ip] / ns);
        fprintf(fp, "          \"rho_p\": %.6f,\n", mrho);
        fprintf(fp, "          \"k_scale\": %.6f,\n", k_scale);
        fprintf(fp, "          \"R_true\": %.6f,\n", mR);
        fprintf(fp, "          \"B_bare_mean\": %.6f,\n", mb);
        fprintf(fp, "          \"B_bare_se\": %.6f,\n", seb);
        fprintf(fp, "          \"Rhat_bare\": %.6f,\n", Rhat_bare);
        fprintf(fp, "          \"Rhat_bare_se\": %.6f,\n", Rhat_bare_se);
        fprintf(fp, "          \"B_smear_mean\": %.6f,\n", ms);
        fprintf(fp, "          \"B_smear_se\": %.6f,\n", ses);
        fprintf(fp, "          \"Rhat_smear\": %.6f,\n", Rhat_smear);
        fprintf(fp, "          \"Rhat_smear_se\": %.6f,\n", Rhat_smear_se);
        fprintf(fp, "          \"S_bd4_per_elem\": %.6f,\n", sum_S_bd4[ip] / ns);
        fprintf(fp, "          \"avg_n0\": %.4f,\n", sum_n0[ip] / ns);
        fprintf(fp, "          \"avg_n1\": %.4f,\n", sum_n1[ip] / ns);
        fprintf(fp, "          \"avg_n2\": %.4f,\n", sum_n2[ip] / ns);
        fprintf(fp, "          \"avg_n3\": %.4f\n", sum_n3[ip] / ns);
        fprintf(fp, "        }%s\n", (ip + 1 < n_p) ? "," : "");

        printf("[%s] p=%.2f | k=%.3f | R_true=%.3f | Rhat_bare=%.3f+-%.3f | Rhat_smear=%.3f+-%.3f\n",
               name, p_vals[ip], k_scale, mR, Rhat_bare, Rhat_bare_se, Rhat_smear, Rhat_smear_se);
    }

    fprintf(fp, "      ]\n");
    fprintf(fp, "    }%s\n", is_last_metric ? "" : ",");

    free(w_smear);
    free(sum_B_bare); free(sum2_B_bare);
    free(sum_B_smear); free(sum2_B_smear);
    free(sum_R_true); free(sum_rho_p); free(sum_S_bd4);
    free(sum_N_kept); free(sum_N_target);
    free(sum_n0); free(sum_n1); free(sum_n2); free(sum_n3);
    free(count_samples);
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 6000;
    int n_real = (argc > 2) ? atoi(argv[2]) : 16;
    int n_thin = (argc > 3) ? atoi(argv[3]) : 4;
    double eps_smear = (argc > 4) ? atof(argv[4]) : 0.15;

    const double p_vals[6] = {1.00, 0.75, 0.50, 0.35, 0.25, 0.15};
    const int n_p = 6;

    printf("Running BD4 Discrete Decimation RG Flow: N=%d, realizations=%d, thinnings/real=%d, eps_smear=%.2f, threads=%d\n",
           N, n_real, n_thin, eps_smear, omp_get_max_threads());

    FILE *fp = fopen("bd4_decimation_results.json", "w");
    if (!fp) { perror("fopen"); return 1; }

    fprintf(fp, "{\n");
    fprintf(fp, "  \"meta\": {\n");
    fprintf(fp, "    \"N\": %d,\n", N);
    fprintf(fp, "    \"n_realizations\": %d,\n", n_real);
    fprintf(fp, "    \"n_thin_per_real\": %d,\n", n_thin);
    fprintf(fp, "    \"eps_smear\": %.4f,\n", eps_smear);
    fprintf(fp, "    \"p_values\": [1.0, 0.75, 0.5, 0.35, 0.25, 0.15]\n");
    fprintf(fp, "  },\n");
    fprintf(fp, "  \"spacetimes\": {\n");

    double t0 = omp_get_wtime();

    /* 1. Minkowski: eta in [-1, 1], target slice top 25% [0.5, 1.0] */
    run_metric("minkowski", 0, -1.0, 1.0, 0.45, 0.95,
               N, n_real, n_thin, eps_smear, p_vals, n_p, fp, 0);

    /* 2. dS4: eta in [-4.0, -1.0], H=1, R=12 exact constant, target [-1.8, -1.0] */
    run_metric("ds4", 1, -4.0, -1.0, -1.8, -1.0,
               N, n_real, n_thin, eps_smear, p_vals, n_p, fp, 0);

    /* 3. Matter-FLRW: a(eta)=eta^2, eta in [0.5, 1.5], target [0.95, 1.35] */
    run_metric("matter_flrw", 2, 0.5, 1.5, 0.95, 1.35,
               N, n_real, n_thin, eps_smear, p_vals, n_p, fp, 1);

    fprintf(fp, "  }\n}\n");
    fclose(fp);

    double elapsed = omp_get_wtime() - t0;
    printf("Done in %.2f seconds. Saved bd4_decimation_results.json\n", elapsed);
    return 0;
}
