#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <omp.h>

#define MAX_N 64

/* Fast xoshiro256** PRNG per thread */
typedef struct {
    uint64_t s[4];
} rng_t;

static inline uint64_t rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_next(rng_t *r) {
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

static void rng_seed(rng_t *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
}

static inline double rng_uniform(rng_t *r) {
    return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int rng_int(rng_t *r, int n) {
    return (int)(rng_next(r) % (uint64_t)n);
}

/* Precompute Benincasa-Dowker 2D smearing function f2(k; eps) */
static void precompute_f2(double *f2_table, int N, double eps) {
    if (eps >= 1.0 - 1e-12) {
        for (int k = 0; k < N; k++) {
            if (k == 0) f2_table[k] = 1.0;
            else if (k == 1) f2_table[k] = -2.0;
            else if (k == 2) f2_table[k] = 1.0;
            else f2_table[k] = 0.0;
        }
        return;
    }
    double q = 1.0 - eps;
    for (int k = 0; k < N; k++) {
        double t0 = pow(q, k);
        double t1 = (k >= 1) ? -2.0 * eps * (double)k * pow(q, k - 1) : 0.0;
        double t2 = (k >= 2) ? 0.5 * eps * eps * (double)k * (double)(k - 1) * pow(q, k - 2) : 0.0;
        f2_table[k] = t0 + t1 + t2;
    }
}

/* Myrheim-Meyer f_ord(d) = Gamma(d+1)*Gamma(d/2) / (2*Gamma(3d/2)) */
static double mm_ford(double d) {
    return exp(lgamma(d + 1.0) + lgamma(0.5 * d) - lgamma(1.5 * d) - log(2.0));
}

static double invert_mm_dim(double f_ord) {
    if (f_ord >= 0.999999) return 1.0;
    if (f_ord <= 1e-9) return 50.0;
    double lo = 1.0, hi = 50.0;
    for (int it = 0; it < 50; it++) {
        double mid = 0.5 * (lo + hi);
        if (mm_ford(mid) > f_ord) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

typedef struct {
    double S;
    int R;          /* total causal relations */
    int N0;         /* links */
    int height;     /* number of layers = 1 + max_x h(x) */
    int is_2layer;
    int is_3layer;
    int is_kr_strict;
} obs_t;

/* Compute exact causal matrix, BD action, and optional poset diagnostics */
static obs_t eval_poset(const int *pi, int N, double eps, const double *f2_table, int full_obs) {
    uint64_t future[MAX_N];
    uint64_t past[MAX_N];
    memset(future, 0, sizeof(uint64_t) * N);
    memset(past, 0, sizeof(uint64_t) * N);

    int R = 0;
    for (int i = 0; i < N; i++) {
        int pii = pi[i];
        for (int j = i + 1; j < N; j++) {
            if (pii < pi[j]) {
                future[i] |= (1ULL << j);
                past[j] |= (1ULL << i);
                R++;
            }
        }
    }

    double sum_f = 0.0;
    int N0 = 0;
    for (int i = 0; i < N; i++) {
        uint64_t fi = future[i];
        while (fi) {
            int j = __builtin_ctzll(fi);
            fi &= fi - 1;
            int k = __builtin_popcountll(future[i] & past[j]);
            sum_f += f2_table[k];
            if (k == 0) N0++;
        }
    }

    obs_t res;
    res.S = 2.0 * ((double)N - 2.0 * eps * sum_f);
    res.R = R;
    res.N0 = N0;
    res.height = 0;
    res.is_2layer = 0;
    res.is_3layer = 0;
    res.is_kr_strict = 0;

    if (full_obs) {
        int h[MAX_N];
        int max_h = 0;
        int layer_cnt[4] = {0, 0, 0, 0};
        for (int i = 0; i < N; i++) {
            int hi = 0;
            uint64_t pi_mask = past[i];
            while (pi_mask) {
                int j = __builtin_ctzll(pi_mask);
                pi_mask &= pi_mask - 1;
                if (h[j] + 1 > hi) hi = h[j] + 1;
            }
            h[i] = hi;
            if (hi > max_h) max_h = hi;
            if (hi < 4) layer_cnt[hi]++;
        }
        int H = max_h + 1;
        res.height = H;
        res.is_2layer = (H == 2);
        res.is_3layer = (H == 3);
        if (H == 3) {
            double f0 = (double)layer_cnt[0] / N;
            double f1 = (double)layer_cnt[1] / N;
            double f2 = (double)layer_cnt[2] / N;
            if (f1 >= 0.30 && f1 <= 0.70 && f0 >= 0.10 && f0 <= 0.40 && f2 >= 0.10 && f2 <= 0.40) {
                res.is_kr_strict = 1;
            }
        }
    }
    return res;
}

static inline void propose_move(int *pi, int N, rng_t *rng, int *mtype, int *a, int *b) {
    double u = rng_uniform(rng);
    if (u < 0.60) {
        /* Random swap */
        *mtype = 0;
        *a = rng_int(rng, N);
        *b = rng_int(rng, N - 1);
        if (*b >= *a) (*b)++;
        int tmp = pi[*a];
        pi[*a] = pi[*b];
        pi[*b] = tmp;
    } else if (u < 0.80) {
        /* Adjacent swap */
        *mtype = 1;
        *a = rng_int(rng, N - 1);
        *b = *a + 1;
        int tmp = pi[*a];
        pi[*a] = pi[*b];
        pi[*b] = tmp;
    } else {
        /* Sub-interval reversal */
        *mtype = 2;
        *a = rng_int(rng, N);
        *b = rng_int(rng, N - 1);
        if (*b >= *a) (*b)++;
        if (*a > *b) { int t = *a; *a = *b; *b = t; }
        int i = *a, j = *b;
        while (i < j) {
            int tmp = pi[i]; pi[i] = pi[j]; pi[j] = tmp;
            i++; j--;
        }
    }
}

static inline void revert_move(int *pi, int mtype, int a, int b) {
    if (mtype == 0 || mtype == 1) {
        int tmp = pi[a]; pi[a] = pi[b]; pi[b] = tmp;
    } else {
        int i = a, j = b;
        while (i < j) {
            int tmp = pi[i]; pi[i] = pi[j]; pi[j] = tmp;
            i++; j--;
        }
    }
}

static void init_random_perm(int *pi, int N, rng_t *rng) {
    for (int i = 0; i < N; i++) pi[i] = i;
    for (int i = N - 1; i > 0; i--) {
        int j = rng_int(rng, i + 1);
        int tmp = pi[i]; pi[i] = pi[j]; pi[j] = tmp;
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <mode: scan|sign> [N] [eps] [n_therm] [n_meas] [stride] [beta_min] [beta_max] [n_beta]\n", argv[0]);
        return 1;
    }
    const char *mode = argv[1];

    if (strcmp(mode, "scan") == 0) {
        int N = (argc > 2) ? atoi(argv[2]) : 24;
        double eps = (argc > 3) ? atof(argv[3]) : 0.10;
        int n_therm = (argc > 4) ? atoi(argv[4]) : 30000;
        int n_meas = (argc > 5) ? atoi(argv[5]) : 4000;
        int stride = (argc > 6) ? atoi(argv[6]) : 20;
        double beta_min = (argc > 7) ? atof(argv[7]) : 0.0;
        double beta_max = (argc > 8) ? atof(argv[8]) : 2.5;
        int n_beta = (argc > 9) ? atoi(argv[9]) : 26;

        double f2_table[MAX_N];
        precompute_f2(f2_table, N, eps);
        double max_pairs = 0.5 * (double)N * (double)(N - 1);

        /* Allocate result arrays */
        double *out_beta = calloc(n_beta, sizeof(double));
        double *out_S_mean = calloc(n_beta, sizeof(double));
        double *out_S_var = calloc(n_beta, sizeof(double));
        double *out_ford_mean = calloc(n_beta, sizeof(double));
        double *out_dmm_mean = calloc(n_beta, sizeof(double));
        double *out_flink_mean = calloc(n_beta, sizeof(double));
        double *out_h_mean = calloc(n_beta, sizeof(double));
        double *out_f2layer = calloc(n_beta, sizeof(double));
        double *out_f3layer = calloc(n_beta, sizeof(double));
        double *out_fkr = calloc(n_beta, sizeof(double));
        double *out_acc = calloc(n_beta, sizeof(double));
        double *out_cos_b = calloc(n_beta, sizeof(double));
        double *out_sin_b = calloc(n_beta, sizeof(double));

        #pragma omp parallel for schedule(dynamic, 1)
        for (int bi = 0; bi < n_beta; bi++) {
            double beta = (n_beta > 1) ? beta_min + (beta_max - beta_min) * bi / (n_beta - 1) : beta_min;
            out_beta[bi] = beta;

            rng_t rng;
            rng_seed(&rng, 123456789ULL + (uint64_t)N * 1000003ULL + (uint64_t)bi * 99991ULL + (uint64_t)(eps * 10000));

            int pi[MAX_N];
            init_random_perm(pi, N, &rng);
            obs_t cur = eval_poset(pi, N, eps, f2_table, 0);

            /* Thermalization */
            for (int step = 0; step < n_therm; step++) {
                int mtype, a, b;
                propose_move(pi, N, &rng, &mtype, &a, &b);
                obs_t prop = eval_poset(pi, N, eps, f2_table, 0);
                double dS = prop.S - cur.S;
                if (dS <= 0.0 || rng_uniform(&rng) < exp(-beta * dS)) {
                    cur = prop;
                } else {
                    revert_move(pi, mtype, a, b);
                }
            }

            /* Measurement */
            double sum_S = 0.0, sum_S2 = 0.0;
            double sum_ford = 0.0, sum_dmm = 0.0, sum_flink = 0.0, sum_h = 0.0;
            double sum_2l = 0.0, sum_3l = 0.0, sum_kr = 0.0;
            double sum_cos = 0.0, sum_sin = 0.0;
            long long accepted = 0, proposed = 0;

            for (int m = 0; m < n_meas; m++) {
                for (int s = 0; s < stride; s++) {
                    int mtype, a, b;
                    propose_move(pi, N, &rng, &mtype, &a, &b);
                    obs_t prop = eval_poset(pi, N, eps, f2_table, 0);
                    double dS = prop.S - cur.S;
                    proposed++;
                    if (dS <= 0.0 || rng_uniform(&rng) < exp(-beta * dS)) {
                        cur = prop;
                        accepted++;
                    } else {
                        revert_move(pi, mtype, a, b);
                    }
                }
                obs_t fo = eval_poset(pi, N, eps, f2_table, 1);
                double ford = (double)fo.R / max_pairs;
                double flink = (fo.R > 0) ? (double)fo.N0 / (double)fo.R : 0.0;
                double dmm = invert_mm_dim(ford);

                sum_S += fo.S;
                sum_S2 += fo.S * fo.S;
                sum_ford += ford;
                sum_dmm += dmm;
                sum_flink += flink;
                sum_h += (double)fo.height;
                sum_2l += (double)fo.is_2layer;
                sum_3l += (double)fo.is_3layer;
                sum_kr += (double)fo.is_kr_strict;
                double phase = beta * fo.S;
                sum_cos += cos(phase);
                sum_sin += sin(phase);
            }

            double invM = 1.0 / (double)n_meas;
            double meanS = sum_S * invM;
            double varS = sum_S2 * invM - meanS * meanS;
            if (varS < 0.0) varS = 0.0;

            out_S_mean[bi] = meanS;
            out_S_var[bi] = varS;
            out_ford_mean[bi] = sum_ford * invM;
            out_dmm_mean[bi] = sum_dmm * invM;
            out_flink_mean[bi] = sum_flink * invM;
            out_h_mean[bi] = sum_h * invM;
            out_f2layer[bi] = sum_2l * invM;
            out_f3layer[bi] = sum_3l * invM;
            out_fkr[bi] = sum_kr * invM;
            out_acc[bi] = (double)accepted / (double)proposed;
            out_cos_b[bi] = sum_cos * invM;
            out_sin_b[bi] = sum_sin * invM;
        }

        printf("beta,S_mean,S_var,f_ord,d_MM,f_link,height,f_2layer,f_3layer,f_KR_strict,acc_rate,re_exp_ibS,im_exp_ibS,abs_exp_ibS\n");
        for (int bi = 0; bi < n_beta; bi++) {
            double abs_p = sqrt(out_cos_b[bi] * out_cos_b[bi] + out_sin_b[bi] * out_sin_b[bi]);
            printf("%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                out_beta[bi], out_S_mean[bi], out_S_var[bi], out_ford_mean[bi],
                out_dmm_mean[bi], out_flink_mean[bi], out_h_mean[bi],
                out_f2layer[bi], out_f3layer[bi], out_fkr[bi], out_acc[bi],
                out_cos_b[bi], out_sin_b[bi], abs_p);
        }

        free(out_beta); free(out_S_mean); free(out_S_var); free(out_ford_mean);
        free(out_dmm_mean); free(out_flink_mean); free(out_h_mean); free(out_f2layer);
        free(out_f3layer); free(out_fkr); free(out_acc); free(out_cos_b); free(out_sin_b);
    } else if (strcmp(mode, "sign") == 0) {
        /* Exact uniform ensemble sampling over Omega_N for Lorentzian sign problem diagnostic */
        int N = (argc > 2) ? atoi(argv[2]) : 24;
        double eps = (argc > 3) ? atof(argv[3]) : 0.10;
        int n_samples = (argc > 4) ? atoi(argv[4]) : 50000;
        double beta_min = (argc > 5) ? atof(argv[5]) : 0.0;
        double beta_max = (argc > 6) ? atof(argv[6]) : 2.5;
        int n_beta = (argc > 7) ? atoi(argv[7]) : 26;

        double f2_table[MAX_N];
        precompute_f2(f2_table, N, eps);
        double *S_vals = malloc(sizeof(double) * n_samples);

        #pragma omp parallel
        {
            rng_t rng;
            rng_seed(&rng, 987654321ULL + (uint64_t)N * 31337ULL + (uint64_t)omp_get_thread_num() * 7919ULL);
            int pi[MAX_N];
            #pragma omp for
            for (int i = 0; i < n_samples; i++) {
                init_random_perm(pi, N, &rng);
                obs_t res = eval_poset(pi, N, eps, f2_table, 0);
                S_vals[i] = res.S;
            }
        }

        double meanS = 0.0, meanS2 = 0.0;
        for (int i = 0; i < n_samples; i++) {
            meanS += S_vals[i];
            meanS2 += S_vals[i] * S_vals[i];
        }
        meanS /= n_samples;
        double varS = meanS2 / n_samples - meanS * meanS;
        double stdS = sqrt(varS > 0.0 ? varS : 0.0);

        printf("# N=%d eps=%.4f n_samples=%d mean_S=%.6f std_S=%.6f var_S=%.6f\n",
               N, eps, n_samples, meanS, stdS, varS);
        printf("beta,re_avg_phase,im_avg_phase,abs_avg_phase,gaussian_pred,se_abs_phase\n");
        for (int bi = 0; bi < n_beta; bi++) {
            double beta = (n_beta > 1) ? beta_min + (beta_max - beta_min) * bi / (n_beta - 1) : beta_min;
            double sum_c = 0.0, sum_s = 0.0;
            for (int i = 0; i < n_samples; i++) {
                double ph = beta * S_vals[i];
                sum_c += cos(ph);
                sum_s += sin(ph);
            }
            double mc = sum_c / n_samples;
            double ms = sum_s / n_samples;
            double ab = sqrt(mc * mc + ms * ms);
            double gpred = exp(-0.5 * beta * beta * varS);
            double se = 1.0 / sqrt(2.0 * (double)n_samples);
            printf("%.4f,%.6f,%.6f,%.6f,%.6f,%.6f\n", beta, mc, ms, ab, gpred, se);
        }
        free(S_vals);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        return 1;
    }
    return 0;
}
