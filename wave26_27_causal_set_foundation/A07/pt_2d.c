#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>

#define MAX_N 64
#define MAX_REPLICAS 64
#define MAX_HIST 256

/* Fast xoshiro256** PRNG */
static uint64_t rng_s[4];

static inline uint64_t rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_next(void) {
    const uint64_t result = rotl(rng_s[1] * 5, 7) * 9;
    const uint64_t t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0];
    rng_s[3] ^= rng_s[1];
    rng_s[1] ^= rng_s[2];
    rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t;
    rng_s[3] = rotl(rng_s[3], 45);
    return result;
}

static void rng_seed(uint64_t seed) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 4; i++) {
        z += 0x9e3779b97f4a7c15ULL;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        rng_s[i] = x ^ (x >> 31);
    }
}

static inline double rng_uniform(void) {
    return (rng_next() >> 11) * 0x1.0p-53;
}

static inline int rng_int(int n) {
    return (int)(rng_next() % (uint64_t)n);
}

/* Precomputed smearing weights for 2D BD action:
 * S_BD(C, eps) = 4*eps * (N - 2*eps * sum_{k=0}^{N-2} f(k, eps) * N_k)
 * where f(k, eps) = (1-eps)^k * [1 - 2*eps*k/(1-eps) + eps^2*k*(k-1)/(2*(1-eps)^2)]
 */
static double f_weight[MAX_N];

static void precompute_f(int N, double eps) {
    if (eps >= 1.0 - 1e-12) {
        for (int k = 0; k < N; k++) f_weight[k] = 0.0;
        f_weight[0] = 1.0;
        if (N > 1) f_weight[1] = -2.0;
        if (N > 2) f_weight[2] = 1.0;
        return;
    }
    double om = 1.0 - eps;
    double r = eps / om;
    double pow_om = 1.0;
    for (int k = 0; k < N; k++) {
        double poly = 1.0 - 2.0 * r * k + 0.5 * r * r * k * (k - 1);
        f_weight[k] = pow_om * poly;
        pow_om *= om;
    }
}

typedef struct {
    int perm[MAX_N];
    uint64_t fut[MAX_N];
    uint64_t past[MAX_N];
    double S_bd;
    double S_eff;
    int R_tot;
    int N0;
} Replica;

static inline void compute_bitmasks(int N, const int *perm, uint64_t *fut, uint64_t *past) {
    for (int i = 0; i < N; i++) {
        fut[i] = 0ULL;
        past[i] = 0ULL;
    }
    for (int i = 0; i < N; i++) {
        int pi = perm[i];
        uint64_t fi = 0ULL;
        uint64_t bi = 1ULL << i;
        for (int j = i + 1; j < N; j++) {
            if (pi < perm[j]) {
                fi |= (1ULL << j);
                past[j] |= bi;
            }
        }
        fut[i] = fi;
    }
}

static inline double compute_action_from_perm(int N, double eps, double lambda2,
                                              const int *perm,
                                              uint64_t *fut, uint64_t *past,
                                              int *out_Rtot, int *out_N0) {
    compute_bitmasks(N, perm, fut, past);
    double sum = 0.0;
    int R_tot = 0;
    int N0 = 0;
    for (int i = 0; i < N; i++) {
        uint64_t fi = fut[i];
        while (fi) {
            int j = __builtin_ctzll(fi);
            fi &= fi - 1ULL;
            int k = __builtin_popcountll(fut[i] & past[j]);
            sum += f_weight[k];
            R_tot++;
            if (k == 0) N0++;
        }
    }
    double S_bd = 4.0 * eps * ((double)N - 2.0 * eps * sum);
    if (out_Rtot) *out_Rtot = R_tot;
    if (out_N0) *out_N0 = N0;
    return S_bd;
}

static inline double calc_S_eff(double S_bd, int N, double lambda2) {
    return S_bd + lambda2 * (S_bd * S_bd) / (double)N;
}

/* Invert R(d) = Gamma(d+1)*Gamma(d/2) / (2*Gamma(3d/2)) via bisection */
static double R_of_d(double d) {
    double logR = lgamma(d + 1.0) + lgamma(0.5 * d) - log(2.0) - lgamma(1.5 * d);
    return exp(logR);
}

static double d_MM(double R) {
    if (R >= 0.9999) return 1.0;
    if (R <= 1e-8) return 20.0;
    double lo = 1.0, hi = 20.0;
    for (int it = 0; it < 60; it++) {
        double mid = 0.5 * (lo + hi);
        if (R_of_d(mid) > R) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

/* Compute height and KR-like fraction (fraction of elements in top 3 layers) */
static void compute_layer_stats(int N, const uint64_t *past, int *out_height, double *out_fkr, double *out_is3) {
    int layer[MAX_N];
    int count[MAX_N];
    for (int i = 0; i < N; i++) count[i] = 0;
    int max_l = 0;
    for (int i = 0; i < N; i++) {
        int l = 0;
        uint64_t p = past[i];
        while (p) {
            int j = __builtin_ctzll(p);
            p &= p - 1ULL;
            if (layer[j] + 1 > l) l = layer[j] + 1;
        }
        layer[i] = l;
        count[l]++;
        if (l > max_l) max_l = l;
    }
    int height = max_l + 1;
    /* Find sum of top 3 largest layers */
    int t1 = 0, t2 = 0, t3 = 0;
    for (int l = 0; l < height; l++) {
        int c = count[l];
        if (c > t1) { t3 = t2; t2 = t1; t1 = c; }
        else if (c > t2) { t3 = t2; t2 = c; }
        else if (c > t3) { t3 = c; }
    }
    *out_height = height;
    *out_fkr = (double)(t1 + t2 + t3) / (double)N;
    *out_is3 = (height <= 3) ? 1.0 : 0.0;
}

typedef struct {
    long n_samp;
    double sum_S, sum_S2, sum_S3, sum_S4;
    double sum_Se, sum_Se2;
    double sum_R, sum_N0, sum_h, sum_fkr, sum_is3;
    double S_min, S_max;
    long n_acc, n_prop;
    long n_swap_acc, n_swap_prop;
    /* For histogram (collected after burn-in with dynamic or fixed range) */
    double *samples_S;
    long max_samples;
    long stored_samples;
} Stats;

int main(int argc, char **argv) {
    if (argc < 9) {
        fprintf(stderr, "Usage: %s N eps lambda2 beta_min beta_max n_rep n_burn n_meas [seed] [out_hist_file] [sign_mode]\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    double eps = atof(argv[2]);
    double lambda2 = atof(argv[3]);
    double beta_min = atof(argv[4]);
    double beta_max = atof(argv[5]);
    int n_rep = atoi(argv[6]);
    long n_burn = atol(argv[7]);
    long n_meas = atol(argv[8]);
    uint64_t seed = (argc > 9) ? (uint64_t)strtoull(argv[9], NULL, 10) : 42ULL;
    const char *hist_file = (argc > 10 && strcmp(argv[10], "-") != 0) ? argv[10] : NULL;
    /* sign_mode = 0 -> weight exp(+beta * S_eff) (default test)
     * sign_mode = 1 -> weight exp(-beta * S_eff) */
    int sign_mode = (argc > 11) ? atoi(argv[11]) : 0;
    double sgn = (sign_mode == 0) ? 1.0 : -1.0;

    if (N < 4 || N > MAX_N) { fprintf(stderr, "Invalid N=%d\n", N); return 1; }
    if (n_rep < 1 || n_rep > MAX_REPLICAS) { fprintf(stderr, "Invalid n_rep=%d\n", n_rep); return 1; }

    rng_seed(seed);
    precompute_f(N, eps);

    double betas[MAX_REPLICAS];
    if (n_rep == 1) {
        betas[0] = beta_min;
    } else {
        for (int r = 0; r < n_rep; r++) {
            betas[r] = beta_min + (beta_max - beta_min) * (double)r / (double)(n_rep - 1);
        }
    }

    Replica reps[MAX_REPLICAS];
    Stats stats[MAX_REPLICAS];
    memset(stats, 0, sizeof(stats));

    long max_store = hist_file ? (n_meas < 20000 ? n_meas : 20000) : 0;
    int store_stride = (max_store > 0 && n_meas > max_store) ? (int)(n_meas / max_store) : 1;

    for (int r = 0; r < n_rep; r++) {
        for (int i = 0; i < N; i++) reps[r].perm[i] = i;
        /* Random initial permutation (Fisher-Yates) */
        for (int i = N - 1; i > 0; i--) {
            int j = rng_int(i + 1);
            int tmp = reps[r].perm[i]; reps[r].perm[i] = reps[r].perm[j]; reps[r].perm[j] = tmp;
        }
        reps[r].S_bd = compute_action_from_perm(N, eps, lambda2, reps[r].perm,
                                                reps[r].fut, reps[r].past,
                                                &reps[r].R_tot, &reps[r].N0);
        reps[r].S_eff = calc_S_eff(reps[r].S_bd, N, lambda2);
        stats[r].S_min = 1e30;
        stats[r].S_max = -1e30;
        if (max_store > 0) {
            stats[r].samples_S = (double *)malloc(sizeof(double) * (size_t)max_store);
            stats[r].max_samples = max_store;
        }
    }

    /* 1 sweep = N proposed local moves (swap two random elements) */
    int moves_per_sweep = N;
    int swap_every = 2;
    int meas_every = 2;

    uint64_t tmp_fut[MAX_N], tmp_past[MAX_N];

    long total_sweeps = n_burn + n_meas;
    for (long sw = 0; sw < total_sweeps; sw++) {
        int measuring = (sw >= n_burn);
        for (int r = 0; r < n_rep; r++) {
            double beta = betas[r];
            for (int m = 0; m < moves_per_sweep; m++) {
                int a = rng_int(N);
                int b = rng_int(N - 1);
                if (b >= a) b++;
                /* Swap */
                int ta = reps[r].perm[a];
                reps[r].perm[a] = reps[r].perm[b];
                reps[r].perm[b] = ta;

                int nR, nN0;
                double new_Sbd = compute_action_from_perm(N, eps, lambda2, reps[r].perm,
                                                          tmp_fut, tmp_past, &nR, &nN0);
                double new_Seff = calc_S_eff(new_Sbd, N, lambda2);
                double dE = sgn * beta * (new_Seff - reps[r].S_eff);
                /* Metropolis: accept if exp(dE) > u */
                if (dE >= 0.0 || rng_uniform() < exp(dE)) {
                    reps[r].S_bd = new_Sbd;
                    reps[r].S_eff = new_Seff;
                    reps[r].R_tot = nR;
                    reps[r].N0 = nN0;
                    memcpy(reps[r].fut, tmp_fut, sizeof(uint64_t) * N);
                    memcpy(reps[r].past, tmp_past, sizeof(uint64_t) * N);
                    if (measuring) stats[r].n_acc++;
                } else {
                    /* Revert */
                    reps[r].perm[b] = reps[r].perm[a];
                    reps[r].perm[a] = ta;
                }
                if (measuring) stats[r].n_prop++;
            }
        }

        /* Parallel Tempering replica exchange */
        if (n_rep > 1 && (sw % swap_every == 0)) {
            int start = (int)((sw / swap_every) & 1);
            for (int r = start; r < n_rep - 1; r += 2) {
                double dbeta = betas[r + 1] - betas[r];
                double dE = sgn * dbeta * (reps[r].S_eff - reps[r + 1].S_eff);
                /* P_acc = min(1, exp(sgn*(beta2-beta1)*(S1-S2)))
                 * Wait: old = sgn*(b1*S1 + b2*S2), new = sgn*(b1*S2 + b2*S1)
                 * new - old = sgn*(b2 - b1)*(S1 - S2). Correct! */
                if (dE >= 0.0 || rng_uniform() < exp(dE)) {
                    Replica tmp = reps[r];
                    reps[r] = reps[r + 1];
                    reps[r + 1] = tmp;
                    if (measuring) stats[r].n_swap_acc++;
                }
                if (measuring) stats[r].n_swap_prop++;
            }
        }

        if (measuring && ((sw - n_burn) % meas_every == 0)) {
            long idx = (sw - n_burn) / meas_every;
            for (int r = 0; r < n_rep; r++) {
                double S = reps[r].S_bd;
                double Se = reps[r].S_eff;
                double S2 = S * S;
                stats[r].n_samp++;
                stats[r].sum_S += S;
                stats[r].sum_S2 += S2;
                stats[r].sum_S3 += S2 * S;
                stats[r].sum_S4 += S2 * S2;
                stats[r].sum_Se += Se;
                stats[r].sum_Se2 += Se * Se;
                if (S < stats[r].S_min) stats[r].S_min = S;
                if (S > stats[r].S_max) stats[r].S_max = S;

                double R = (2.0 * reps[r].R_tot) / (double)(N * (N - 1));
                stats[r].sum_R += R;
                stats[r].sum_N0 += (double)reps[r].N0;
                int h; double fkr, is3;
                compute_layer_stats(N, reps[r].past, &h, &fkr, &is3);
                stats[r].sum_h += (double)h;
                stats[r].sum_fkr += fkr;
                stats[r].sum_is3 += is3;

                if (stats[r].samples_S && (idx % store_stride == 0) && stats[r].stored_samples < stats[r].max_samples) {
                    stats[r].samples_S[stats[r].stored_samples++] = S;
                }
            }
        }
    }

    printf("# N=%d eps=%.6f lambda2=%.6f sign_mode=%d n_rep=%d n_burn=%ld n_meas=%ld\n",
           N, eps, lambda2, sign_mode, n_rep, n_burn, n_meas);
    printf("beta,S_mean,S_std,chi_S,var_S,U4_cent,B_S_unc,R_mean,d_MM,N0_mean,height_mean,f_KR,f_is3,acc_rate,swap_rate,S_min,S_max,n_samp\n");

    for (int r = 0; r < n_rep; r++) {
        double n = (double)stats[r].n_samp;
        double mS = stats[r].sum_S / n;
        double mS2 = stats[r].sum_S2 / n;
        double mS3 = stats[r].sum_S3 / n;
        double mS4 = stats[r].sum_S4 / n;
        double varS = mS2 - mS * mS;
        if (varS < 1e-18) varS = 1e-18;
        double stdS = sqrt(varS);
        double chiS = betas[r] * betas[r] * varS;
        /* Centered 4th central moment: mu4 = m4 - 4*m*m3 + 6*m^2*m2 - 3*m^4 */
        double mu4 = mS4 - 4.0 * mS * mS3 + 6.0 * mS * mS * mS2 - 3.0 * mS * mS * mS * mS;
        double U4_cent = 1.0 - mu4 / (3.0 * varS * varS);
        double B_S_unc = 1.0 - mS4 / (3.0 * mS2 * mS2 + 1e-30);
        double mR = stats[r].sum_R / n;
        double dmm = d_MM(mR);
        double mN0 = stats[r].sum_N0 / n;
        double mh = stats[r].sum_h / n;
        double mfkr = stats[r].sum_fkr / n;
        double mis3 = stats[r].sum_is3 / n;
        double acc = stats[r].n_prop > 0 ? (double)stats[r].n_acc / (double)stats[r].n_prop : 0.0;
        double swp = stats[r].n_swap_prop > 0 ? (double)stats[r].n_swap_acc / (double)stats[r].n_swap_prop : 0.0;

        printf("%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%.6f,%.6f,%ld\n",
               betas[r], mS, stdS, chiS, varS, U4_cent, B_S_unc, mR, dmm, mN0, mh, mfkr, mis3, acc, swp,
               stats[r].S_min, stats[r].S_max, stats[r].n_samp);
    }

    if (hist_file) {
        FILE *fp = fopen(hist_file, "w");
        if (fp) {
            for (int r = 0; r < n_rep; r++) {
                fprintf(fp, "%.6f", betas[r]);
                for (long i = 0; i < stats[r].stored_samples; i++) {
                    fprintf(fp, ",%.5f", stats[r].samples_S[i]);
                }
                fprintf(fp, "\n");
            }
            fclose(fp);
        }
    }

    for (int r = 0; r < n_rep; r++) {
        if (stats[r].samples_S) free(stats[r].samples_S);
    }
    return 0;
}
