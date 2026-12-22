#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Fast xoshiro256** PRNG */
static uint64_t rng_s[4] = {0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL, 0x94d049bb133111ebULL, 0x517cc1b727220a95ULL};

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

static inline double rng_uniform(void) {
    return (rng_next() >> 11) * (1.0 / 9007199254740992.0);
}

static inline int rng_int(int n) {
    return (int)(rng_uniform() * n);
}

static void rng_seed(uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        rng_s[i] = z ^ (z >> 31);
    }
}

typedef struct {
    int N;
    int R;      /* total causal relations */
    int N0;     /* links (0 elements between) */
    int N1;     /* 1 element between */
    int N2;     /* 2 elements between */
    int S_bd2;  /* N - 2*N0 + 4*N1 - 2*N2 */
    double f;   /* ordering fraction 2*R / (N*(N-1)) */
} Obs;

/* Compute exact BD2 observables for 2D order encoded by permutation p[0..N-1] */
static Obs compute_obs(const int *p, int N) {
    Obs o = {N, 0, 0, 0, 0, 0, 0.0};
    if (N < 2) {
        o.S_bd2 = N;
        return o;
    }
    int R = 0, N0 = 0, N1 = 0, N2 = 0;
    for (int i = 0; i < N; i++) {
        int pi = p[i];
        for (int j = i + 1; j < N; j++) {
            int pj = p[j];
            if (pj > pi) {
                R++;
                int cnt = 0;
                for (int k = i + 1; k < j; k++) {
                    int pk = p[k];
                    if (pk > pi && pk < pj) {
                        cnt++;
                        if (cnt > 2) break;
                    }
                }
                if (cnt == 0) N0++;
                else if (cnt == 1) N1++;
                else if (cnt == 2) N2++;
            }
        }
    }
    o.R = R;
    o.N0 = N0;
    o.N1 = N1;
    o.N2 = N2;
    o.S_bd2 = N - 2 * N0 + 4 * N1 - 2 * N2;
    o.f = (2.0 * R) / (double)(N * (N - 1));
    return o;
}

/* Compute BD2 action with early exit optimization */
static int compute_S_bd2(const int *p, int N) {
    int N0 = 0, N1 = 0, N2 = 0;
    for (int i = 0; i < N; i++) {
        int pi = p[i];
        for (int j = i + 1; j < N; j++) {
            int pj = p[j];
            if (pj > pi) {
                int cnt = 0;
                for (int k = i + 1; k < j; k++) {
                    int pk = p[k];
                    if (pk > pi && pk < pj) {
                        cnt++;
                        if (cnt > 2) break;
                    }
                }
                if (cnt == 0) N0++;
                else if (cnt == 1) N1++;
                else if (cnt == 2) N2++;
            }
        }
    }
    return N - 2 * N0 + 4 * N1 - 2 * N2;
}

static void random_perm(int *p, int N) {
    for (int i = 0; i < N; i++) p[i] = i;
    for (int i = N - 1; i > 0; i--) {
        int j = rng_int(i + 1);
        int tmp = p[i]; p[i] = p[j]; p[j] = tmp;
    }
}

/* Poisson thinning / causal decimation retaining each element with prob prob */
static int decimate_perm(const int *p, int N, double prob, int *out_p) {
    int m = 0;
    for (int i = 0; i < N; i++) {
        if (rng_uniform() < prob) {
            out_p[m++] = p[i];
        }
    }
    /* Note: compute_obs only compares relative order of p[i], so no re-ranking needed! */
    return m;
}

/* Run MCMC at given (N, beta) with weight exp(-beta * S_bd2).
   If dec_probs != NULL, also measure thinned observables at each probability. */
static void run_point(
    const char *mode,
    int N,
    double beta,
    int therm_steps,
    int sample_steps,
    int sample_every,
    const double *dec_probs,
    int n_dec,
    FILE *fp
) {
    int *p = (int *)malloc(sizeof(int) * N);
    int *trial = (int *)malloc(sizeof(int) * N);
    int *sub = (int *)malloc(sizeof(int) * N);
    random_perm(p, N);
    int S = compute_S_bd2(p, N);

    int total_steps = therm_steps + sample_steps;
    int accepted = 0;
    int n_samp = 0;

    /* Accumulators for bare observable */
    double sum_S = 0, sum_S2 = 0, sum_f = 0, sum_f2 = 0, sum_N0 = 0, sum_N1 = 0, sum_N2 = 0;

    /* Accumulators for decimated observables */
    double *d_sum_N = (double *)calloc(n_dec, sizeof(double));
    double *d_sum_S = (double *)calloc(n_dec, sizeof(double));
    double *d_sum_S2 = (double *)calloc(n_dec, sizeof(double));
    double *d_sum_s = (double *)calloc(n_dec, sizeof(double));
    double *d_sum_s2 = (double *)calloc(n_dec, sizeof(double));
    double *d_sum_f = (double *)calloc(n_dec, sizeof(double));
    double *d_sum_f2 = (double *)calloc(n_dec, sizeof(double));
    int *d_cnt = (int *)calloc(n_dec, sizeof(int));

    for (int step = 0; step < total_steps; step++) {
        memcpy(trial, p, sizeof(int) * N);
        if (rng_uniform() < 0.70) {
            /* Symmetric swap move */
            int i = rng_int(N);
            int j = rng_int(N - 1);
            if (j >= i) j++;
            int tmp = trial[i]; trial[i] = trial[j]; trial[j] = tmp;
        } else {
            /* Symmetric shift/insertion move */
            int i = rng_int(N);
            int j = rng_int(N - 1);
            if (j >= i) j++;
            int val = trial[i];
            if (i < j) {
                for (int k = i; k < j; k++) trial[k] = trial[k + 1];
            } else {
                for (int k = i; k > j; k--) trial[k] = trial[k - 1];
            }
            trial[j] = val;
        }

        int S_new = compute_S_bd2(trial, N);
        int dS = S_new - S;
        int accept = 0;
        if (beta == 0.0) {
            accept = 1;
        } else {
            double arg = -beta * (double)dS;
            if (arg >= 0.0 || rng_uniform() < exp(arg)) {
                accept = 1;
            }
        }
        if (accept) {
            memcpy(p, trial, sizeof(int) * N);
            S = S_new;
            if (step >= therm_steps) accepted++;
        }

        if (step >= therm_steps && ((step - therm_steps) % sample_every == 0)) {
            Obs o = compute_obs(p, N);
            n_samp++;
            sum_S += o.S_bd2;
            sum_S2 += (double)o.S_bd2 * o.S_bd2;
            sum_f += o.f;
            sum_f2 += o.f * o.f;
            sum_N0 += o.N0;
            sum_N1 += o.N1;
            sum_N2 += o.N2;

            for (int d = 0; d < n_dec; d++) {
                double pr = dec_probs[d];
                Obs od;
                if (pr >= 0.999999) {
                    od = o;
                } else {
                    int m = decimate_perm(p, N, pr, sub);
                    if (m < 4) continue;
                    od = compute_obs(sub, m);
                }
                double s_val = (double)od.S_bd2 / (double)od.N;
                d_sum_N[d] += od.N;
                d_sum_S[d] += od.S_bd2;
                d_sum_S2[d] += (double)od.S_bd2 * od.S_bd2;
                d_sum_s[d] += s_val;
                d_sum_s2[d] += s_val * s_val;
                d_sum_f[d] += od.f;
                d_sum_f2[d] += od.f * od.f;
                d_cnt[d]++;
            }
        }
    }

    double acc_rate = (sample_steps > 0) ? (double)accepted / (double)sample_steps : 0.0;
    if (strcmp(mode, "bare") == 0) {
        double mS = sum_S / n_samp;
        double varS = sum_S2 / n_samp - mS * mS;
        double mf = sum_f / n_samp;
        double varf = sum_f2 / n_samp - mf * mf;
        double cv = beta * beta * varS / N;
        double chif = N * varf;
        fprintf(fp, "bare,%d,%.4f,1.0000,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%.4f,%d,%.4f\n",
                N, beta, (double)N, mS, varS, mS / N, cv, mf, varf, chif,
                sum_N0 / n_samp, sum_N1 / n_samp, sum_N2 / n_samp, n_samp, acc_rate);
    } else {
        for (int d = 0; d < n_dec; d++) {
            int c = d_cnt[d];
            if (c < 10) continue;
            double mN = d_sum_N[d] / c;
            double mS = d_sum_S[d] / c;
            double varS = d_sum_S2[d] / c - mS * mS;
            double ms = d_sum_s[d] / c;
            double vars = d_sum_s2[d] / c - ms * ms;
            double mf = d_sum_f[d] / c;
            double varf = d_sum_f2[d] / c - mf * mf;
            double cv = beta * beta * varS / mN;
            double chif = mN * varf;
            fprintf(fp, "%s,%d,%.4f,%.4f,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,0,0,0,%d,%.4f\n",
                    mode, N, beta, dec_probs[d], mN, mS, varS, ms, cv, mf, varf, chif, c, acc_rate);
        }
    }
    fflush(fp);

    free(p); free(trial); free(sub);
    free(d_sum_N); free(d_sum_S); free(d_sum_S2);
    free(d_sum_s); free(d_sum_s2); free(d_sum_f); free(d_sum_f2); free(d_cnt);
}

int main(int argc, char **argv) {
    rng_seed(2026122201ULL);
    const char *out_path = (argc > 1) ? argv[1] : "mcrg_2d_raw.csv";
    FILE *fp = fopen(out_path, "w");
    if (!fp) { perror("fopen"); return 1; }
    fprintf(fp, "mode,N,beta,p,mean_N_eff,mean_S,var_S,mean_s,C_V,mean_f,var_f,chi_f,mean_N0,mean_N1,mean_N2,n_samp,acc_rate\n");

    /* Part 1: Bare phase diagram scan at N=36 to locate beta_c and calibrate */
    double betas_scan[] = {0.00, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.53, 0.56, 0.59, 0.62, 0.66, 0.70, 0.75, 0.80, 0.90};
    int n_bscan = sizeof(betas_scan) / sizeof(betas_scan[0]);
    for (int i = 0; i < n_bscan; i++) {
        run_point("bare", 36, betas_scan[i], 30000, 80000, 20, NULL, 0, fp);
    }

    /* Part 2: Bare calibration curves for MCRG matching at N_target in {12, 16, 20, 24, 28, 32, 36, 40} */
    int cal_N[] = {12, 16, 20, 24, 28, 32, 40};
    int n_calN = sizeof(cal_N) / sizeof(cal_N[0]);
    double cal_betas[] = {0.00, 0.15, 0.30, 0.42, 0.50, 0.56, 0.62, 0.68, 0.75, 0.85};
    int n_calb = sizeof(cal_betas) / sizeof(cal_betas[0]);
    for (int a = 0; a < n_calN; a++) {
        for (int b = 0; b < n_calb; b++) {
            run_point("bare", cal_N[a], cal_betas[b], 15000, 40000, 15, NULL, 0, fp);
        }
    }

    /* Part 3: Dynamical MCRG decimation from N=40 thermalized near beta_c vs passive (beta=0) */
    double dec_probs[] = {1.00, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30};
    int n_dec = sizeof(dec_probs) / sizeof(dec_probs[0]);
    double mcrg_betas[] = {0.00, 0.45, 0.52, 0.58, 0.64};
    int n_mb = sizeof(mcrg_betas) / sizeof(mcrg_betas[0]);
    for (int i = 0; i < n_mb; i++) {
        const char *label = (mcrg_betas[i] == 0.00) ? "passive" : "dynamical";
        run_point(label, 40, mcrg_betas[i], 40000, 120000, 20, dec_probs, n_dec, fp);
    }

    fclose(fp);
    printf("Wrote %s successfully.\n", out_path);
    return 0;
}
