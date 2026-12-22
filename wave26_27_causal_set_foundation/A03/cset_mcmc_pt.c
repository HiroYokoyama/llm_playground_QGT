#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <omp.h>

#define MAX_N 64

/* Fast xoshiro256** PRNG */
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
    int R;
    int N0;
    int height;
    int is_2layer;
    int is_3layer;
    int is_kr_strict;
} obs_t;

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
            uint64_t pm = past[i];
            while (pm) {
                int j = __builtin_ctzll(pm);
                pm &= pm - 1;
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
    if (u < 0.55) {
        *mtype = 0;
        *a = rng_int(rng, N);
        *b = rng_int(rng, N - 1);
        if (*b >= *a) (*b)++;
        int tmp = pi[*a]; pi[*a] = pi[*b]; pi[*b] = tmp;
    } else if (u < 0.75) {
        *mtype = 1;
        *a = rng_int(rng, N - 1);
        *b = *a + 1;
        int tmp = pi[*a]; pi[*a] = pi[*b]; pi[*b] = tmp;
    } else {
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

typedef struct {
    int pi[MAX_N];
    double S;
    long long acc;
    long long prop;
    long long swap_acc;
    long long swap_prop;
} replica_t;

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <N> [eps] [n_beta] [n_therm_rounds] [n_meas_rounds] [local_steps]\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    double eps = (argc > 2) ? atof(argv[2]) : 0.10;
    int n_beta = (argc > 3) ? atoi(argv[3]) : 41;
    int n_therm = (argc > 4) ? atoi(argv[4]) : 800;
    int n_meas = (argc > 5) ? atoi(argv[5]) : 2500;
    int local_steps = (argc > 6) ? atoi(argv[6]) : 30;
    double beta_min = 0.0, beta_max = 2.5;

    double f2_table[MAX_N];
    precompute_f2(f2_table, N, eps);
    double max_pairs = 0.5 * (double)N * (double)(N - 1);

    double *betas = malloc(sizeof(double) * n_beta);
    replica_t *reps = calloc(n_beta, sizeof(replica_t));
    rng_t *rngs = malloc(sizeof(rng_t) * n_beta);
    rng_t swap_rng;
    rng_seed(&swap_rng, 20261222ULL + (uint64_t)N * 1009ULL);

    for (int k = 0; k < n_beta; k++) {
        betas[k] = beta_min + (beta_max - beta_min) * k / (n_beta - 1);
        rng_seed(&rngs[k], 424242ULL + (uint64_t)N * 100003ULL + (uint64_t)k * 7919ULL);
        init_random_perm(reps[k].pi, N, &rngs[k]);
        reps[k].S = eval_poset(reps[k].pi, N, eps, f2_table, 0).S;
    }

    /* Observable accumulators */
    double *sum_S = calloc(n_beta, sizeof(double));
    double *sum_S2 = calloc(n_beta, sizeof(double));
    double *sum_S4 = calloc(n_beta, sizeof(double));
    double *sum_ford = calloc(n_beta, sizeof(double));
    double *sum_dmm = calloc(n_beta, sizeof(double));
    double *sum_flink = calloc(n_beta, sizeof(double));
    double *sum_h = calloc(n_beta, sizeof(double));
    double *sum_2l = calloc(n_beta, sizeof(double));
    double *sum_3l = calloc(n_beta, sizeof(double));
    double *sum_kr = calloc(n_beta, sizeof(double));
    double *sum_cos = calloc(n_beta, sizeof(double));
    double *sum_sin = calloc(n_beta, sizeof(double));

    int total_rounds = n_therm + n_meas;
    for (int r = 0; r < total_rounds; r++) {
        /* Parallel local MCMC updates for each replica */
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < n_beta; k++) {
            double beta = betas[k];
            replica_t *rep = &reps[k];
            rng_t *rng = &rngs[k];
            for (int s = 0; s < local_steps; s++) {
                int mtype, a, b;
                propose_move(rep->pi, N, rng, &mtype, &a, &b);
                obs_t prop = eval_poset(rep->pi, N, eps, f2_table, 0);
                double dS = prop.S - rep->S;
                if (r >= n_therm) rep->prop++;
                if (dS <= 0.0 || rng_uniform(rng) < exp(-beta * dS)) {
                    rep->S = prop.S;
                    if (r >= n_therm) rep->acc++;
                } else {
                    revert_move(rep->pi, mtype, a, b);
                }
            }
        }

        /* Replica exchange sweeps (alternate even/odd pairs) */
        int start = r & 1;
        for (int k = start; k + 1 < n_beta; k += 2) {
            double db = betas[k + 1] - betas[k];
            double dS = reps[k + 1].S - reps[k].S;
            double log_acc = db * dS;
            if (r >= n_therm) reps[k].swap_prop++;
            if (log_acc >= 0.0 || rng_uniform(&swap_rng) < exp(log_acc)) {
                /* Swap replica states */
                int tmp_pi[MAX_N];
                memcpy(tmp_pi, reps[k].pi, sizeof(int) * N);
                memcpy(reps[k].pi, reps[k + 1].pi, sizeof(int) * N);
                memcpy(reps[k + 1].pi, tmp_pi, sizeof(int) * N);
                double tmp_S = reps[k].S;
                reps[k].S = reps[k + 1].S;
                reps[k + 1].S = tmp_S;
                if (r >= n_therm) reps[k].swap_acc++;
            }
        }

        /* Measurements after thermalization */
        if (r >= n_therm) {
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < n_beta; k++) {
                obs_t fo = eval_poset(reps[k].pi, N, eps, f2_table, 1);
                double ford = (double)fo.R / max_pairs;
                double flink = (fo.R > 0) ? (double)fo.N0 / (double)fo.R : 0.0;
                double dmm = invert_mm_dim(ford);
                double S = fo.S;
                double S2 = S * S;
                double ph = betas[k] * S;

                sum_S[k] += S;
                sum_S2[k] += S2;
                sum_S4[k] += S2 * S2;
                sum_ford[k] += ford;
                sum_dmm[k] += dmm;
                sum_flink[k] += flink;
                sum_h[k] += (double)fo.height;
                sum_2l[k] += (double)fo.is_2layer;
                sum_3l[k] += (double)fo.is_3layer;
                sum_kr[k] += (double)fo.is_kr_strict;
                sum_cos[k] += cos(ph);
                sum_sin[k] += sin(ph);
            }
        }
    }

    printf("beta,S_mean,S_var,binder_S,f_ord,d_MM,f_link,height,f_2layer,f_3layer,f_KR_strict,acc_rate,swap_rate,re_exp_ibS,im_exp_ibS,abs_exp_ibS\n");
    double invM = 1.0 / (double)n_meas;
    for (int k = 0; k < n_beta; k++) {
        double mS = sum_S[k] * invM;
        double mS2 = sum_S2[k] * invM;
        double mS4 = sum_S4[k] * invM;
        double vS = mS2 - mS * mS;
        if (vS < 0.0) vS = 0.0;
        double binder = (mS2 > 1e-12) ? (1.0 - mS4 / (3.0 * mS2 * mS2)) : 0.0;
        double acc_r = (reps[k].prop > 0) ? (double)reps[k].acc / reps[k].prop : 0.0;
        double swp_r = (reps[k].swap_prop > 0) ? (double)reps[k].swap_acc / reps[k].swap_prop : 0.0;
        double mc = sum_cos[k] * invM;
        double ms = sum_sin[k] * invM;
        double ab = sqrt(mc * mc + ms * ms);

        printf("%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
               betas[k], mS, vS, binder,
               sum_ford[k] * invM, sum_dmm[k] * invM, sum_flink[k] * invM,
               sum_h[k] * invM, sum_2l[k] * invM, sum_3l[k] * invM, sum_kr[k] * invM,
               acc_r, swp_r, mc, ms, ab);
    }

    free(betas); free(reps); free(rngs);
    free(sum_S); free(sum_S2); free(sum_S4); free(sum_ford); free(sum_dmm);
    free(sum_flink); free(sum_h); free(sum_2l); free(sum_3l); free(sum_kr);
    free(sum_cos); free(sum_sin);
    return 0;
}
