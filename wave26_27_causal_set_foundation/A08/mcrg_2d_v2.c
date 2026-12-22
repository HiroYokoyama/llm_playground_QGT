#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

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
    int R;
    int N0;
    int N1;
    int N2;
    int S_bd2;
    double f;
} Obs;

static Obs compute_obs(const int *p, int N) {
    Obs o = {N, 0, 0, 0, 0, 0, 0.0};
    if (N < 2) { o.S_bd2 = N; return o; }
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
    o.R = R; o.N0 = N0; o.N1 = N1; o.N2 = N2;
    o.S_bd2 = N - 2 * N0 + 4 * N1 - 2 * N2;
    o.f = (2.0 * R) / (double)(N * (N - 1));
    return o;
}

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

static int decimate_perm(const int *p, int N, double prob, int *out_p) {
    int m = 0;
    for (int i = 0; i < N; i++) {
        if (rng_uniform() < prob) out_p[m++] = p[i];
    }
    return m;
}

static void propose_move(const int *p, int *trial, int N) {
    memcpy(trial, p, sizeof(int) * N);
    if (rng_uniform() < 0.70) {
        int i = rng_int(N);
        int j = rng_int(N - 1);
        if (j >= i) j++;
        int tmp = trial[i]; trial[i] = trial[j]; trial[j] = tmp;
    } else {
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
}

/* Parallel-tempering simulation for fixed N across beta[0..nB-1] */
static void run_pt(
    int N,
    const double *betas,
    int nB,
    int therm_sweeps,
    int meas_sweeps,
    int steps_per_sweep,
    const double *dec_probs,
    int n_dec,
    FILE *fp_bare,
    FILE *fp_mcrg
) {
    int **perms = (int **)malloc(sizeof(int *) * nB);
    int *S = (int *)malloc(sizeof(int) * nB);
    int *trial = (int *)malloc(sizeof(int) * N);
    int *sub = (int *)malloc(sizeof(int) * N);
    int *acc = (int *)calloc(nB, sizeof(int));
    int *pt_acc = (int *)calloc(nB, sizeof(int));

    for (int b = 0; b < nB; b++) {
        perms[b] = (int *)malloc(sizeof(int) * N);
        random_perm(perms[b], N);
        S[b] = compute_S_bd2(perms[b], N);
    }

    double *sum_S = (double *)calloc(nB, sizeof(double));
    double *sum_S2 = (double *)calloc(nB, sizeof(double));
    double *sum_s = (double *)calloc(nB, sizeof(double));
    double *sum_s2 = (double *)calloc(nB, sizeof(double));
    double *sum_f = (double *)calloc(nB, sizeof(double));
    double *sum_f2 = (double *)calloc(nB, sizeof(double));
    double *sum_N0 = (double *)calloc(nB, sizeof(double));
    double *sum_N1 = (double *)calloc(nB, sizeof(double));
    double *sum_N2 = (double *)calloc(nB, sizeof(double));
    int *cnt = (int *)calloc(nB, sizeof(int));

    /* Optional MCRG decimation accumulators [b * n_dec + d] */
    int sz = nB * n_dec;
    double *d_sum_N = (n_dec > 0) ? (double *)calloc(sz, sizeof(double)) : NULL;
    double *d_sum_S = (n_dec > 0) ? (double *)calloc(sz, sizeof(double)) : NULL;
    double *d_sum_S2 = (n_dec > 0) ? (double *)calloc(sz, sizeof(double)) : NULL;
    double *d_sum_s = (n_dec > 0) ? (double *)calloc(sz, sizeof(double)) : NULL;
    double *d_sum_s2 = (n_dec > 0) ? (double *)calloc(sz, sizeof(double)) : NULL;
    double *d_sum_f = (n_dec > 0) ? (double *)calloc(sz, sizeof(double)) : NULL;
    double *d_sum_f2 = (n_dec > 0) ? (double *)calloc(sz, sizeof(double)) : NULL;
    int *d_cnt = (n_dec > 0) ? (int *)calloc(sz, sizeof(int)) : NULL;

    int total_sweeps = therm_sweeps + meas_sweeps;
    for (int sw = 0; sw < total_sweeps; sw++) {
        /* Local Metropolis moves on each replica */
        for (int b = 0; b < nB; b++) {
            double beta = betas[b];
            for (int st = 0; st < steps_per_sweep; st++) {
                propose_move(perms[b], trial, N);
                int S_new = compute_S_bd2(trial, N);
                int dS = S_new - S[b];
                if (beta == 0.0 || dS <= 0 || rng_uniform() < exp(-beta * (double)dS)) {
                    memcpy(perms[b], trial, sizeof(int) * N);
                    S[b] = S_new;
                    if (sw >= therm_sweeps) acc[b]++;
                }
            }
        }
        /* Adjacent replica swaps (alternating parity) */
        int start = sw & 1;
        for (int b = start; b < nB - 1; b += 2) {
            double delta = (betas[b + 1] - betas[b]) * (double)(S[b + 1] - S[b]);
            /* Weight ratio: exp(-b1*S2 - b2*S1) / exp(-b1*S1 - b2*S2) = exp((b2-b1)*(S2-S1)) */
            if (delta >= 0.0 || rng_uniform() < exp(delta)) {
                int *tmp_p = perms[b]; perms[b] = perms[b + 1]; perms[b + 1] = tmp_p;
                int tmp_S = S[b]; S[b] = S[b + 1]; S[b + 1] = tmp_S;
                if (sw >= therm_sweeps) pt_acc[b]++;
            }
        }

        if (sw >= therm_sweeps) {
            for (int b = 0; b < nB; b++) {
                Obs o = compute_obs(perms[b], N);
                double s_val = (double)o.S_bd2 / (double)N;
                sum_S[b] += o.S_bd2;
                sum_S2[b] += (double)o.S_bd2 * o.S_bd2;
                sum_s[b] += s_val;
                sum_s2[b] += s_val * s_val;
                sum_f[b] += o.f;
                sum_f2[b] += o.f * o.f;
                sum_N0[b] += o.N0;
                sum_N1[b] += o.N1;
                sum_N2[b] += o.N2;
                cnt[b]++;

                if (n_dec > 0 && fp_mcrg != NULL) {
                    for (int d = 0; d < n_dec; d++) {
                        double pr = dec_probs[d];
                        Obs od;
                        if (pr >= 0.999999) {
                            od = o;
                        } else {
                            int m = decimate_perm(perms[b], N, pr, sub);
                            if (m < 4) continue;
                            od = compute_obs(sub, m);
                        }
                        int idx = b * n_dec + d;
                        double sv = (double)od.S_bd2 / (double)od.N;
                        d_sum_N[idx] += od.N;
                        d_sum_S[idx] += od.S_bd2;
                        d_sum_S2[idx] += (double)od.S_bd2 * od.S_bd2;
                        d_sum_s[idx] += sv;
                        d_sum_s2[idx] += sv * sv;
                        d_sum_f[idx] += od.f;
                        d_sum_f2[idx] += od.f * od.f;
                        d_cnt[idx]++;
                    }
                }
            }
        }
    }

    for (int b = 0; b < nB; b++) {
        int c = cnt[b];
        double mS = sum_S[b] / c;
        double varS = sum_S2[b] / c - mS * mS;
        double ms = sum_s[b] / c;
        double vars = sum_s2[b] / c - ms * ms;
        double mf = sum_f[b] / c;
        double varf = sum_f2[b] / c - mf * mf;
        double cv = betas[b] * betas[b] * varS / N;
        double chif = N * varf;
        double acc_rate = (double)acc[b] / (double)(meas_sweeps * steps_per_sweep);
        fprintf(fp_bare, "%d,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%.4f,%d,%.4f\n",
                N, betas[b], mS, varS, ms, vars, cv, mf, varf, chif,
                sum_N0[b] / c, sum_N1[b] / c, sum_N2[b] / c, c, acc_rate);

        if (n_dec > 0 && fp_mcrg != NULL) {
            for (int d = 0; d < n_dec; d++) {
                int idx = b * n_dec + d;
                int dc = d_cnt[idx];
                if (dc < 10) continue;
                double dmN = d_sum_N[idx] / dc;
                double dmS = d_sum_S[idx] / dc;
                double dvarS = d_sum_S2[idx] / dc - dmS * dmS;
                double dms = d_sum_s[idx] / dc;
                double dvars = d_sum_s2[idx] / dc - dms * dms;
                double dmf = d_sum_f[idx] / dc;
                double dvarf = d_sum_f2[idx] / dc - dmf * dmf;
                double dchif = dmN * dvarf;
                const char *mode = (betas[b] == 0.0) ? "passive" : "dynamical";
                fprintf(fp_mcrg, "%s,%d,%.4f,%.4f,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d\n",
                        mode, N, betas[b], dec_probs[d], dmN, dmS, dvarS, dms, dvars, dmf, dvarf, dchif, dc);
            }
        }
    }
    fflush(fp_bare);
    if (fp_mcrg) fflush(fp_mcrg);

    for (int b = 0; b < nB; b++) free(perms[b]);
    free(perms); free(S); free(trial); free(sub); free(acc); free(pt_acc);
    free(sum_S); free(sum_S2); free(sum_s); free(sum_s2);
    free(sum_f); free(sum_f2); free(sum_N0); free(sum_N1); free(sum_N2); free(cnt);
    if (d_sum_N) {
        free(d_sum_N); free(d_sum_S); free(d_sum_S2);
        free(d_sum_s); free(d_sum_s2); free(d_sum_f); free(d_sum_f2); free(d_cnt);
    }
}

int main(void) {
    rng_seed(2026122202ULL);
    FILE *fp_bare = fopen("mcrg_2d_bare_pt.csv", "w");
    FILE *fp_mcrg = fopen("mcrg_2d_flow_pt.csv", "w");
    if (!fp_bare || !fp_mcrg) { perror("fopen"); return 1; }

    fprintf(fp_bare, "N,beta,mean_S,var_S,mean_s,var_s,C_V,mean_f,var_f,chi_f,mean_N0,mean_N1,mean_N2,n_samp,acc_rate\n");
    fprintf(fp_mcrg, "mode,N0,beta0,p,mean_N_eff,mean_S,var_S,mean_s,var_s,mean_f,var_f,chi_f,n_samp\n");

    double betas[] = {
        0.000, 0.010, 0.020, 0.030, 0.040, 0.050, 0.060, 0.070, 0.080, 0.090,
        0.100, 0.110, 0.120, 0.130, 0.140, 0.155, 0.170, 0.190, 0.210, 0.240
    };
    int nB = sizeof(betas) / sizeof(betas[0]);
    double dec_probs[] = {1.00, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30};
    int n_dec = sizeof(dec_probs) / sizeof(dec_probs[0]);

    /* Bare calibration grid across sizes N = 12, 16, 20, 24, 28, 32, 36 */
    int cal_N[] = {12, 16, 20, 24, 28, 32, 36};
    int n_calN = sizeof(cal_N) / sizeof(cal_N[0]);
    for (int i = 0; i < n_calN; i++) {
        printf("Running PT bare N=%d...\n", cal_N[i]);
        run_pt(cal_N[i], betas, nB, 2500, 6000, 10, NULL, 0, fp_bare, NULL);
    }

    /* Main dynamical + passive MCRG ensemble at N0 = 40 with full PT */
    printf("Running PT MCRG N0=40...\n");
    run_pt(40, betas, nB, 3000, 8000, 12, dec_probs, n_dec, fp_bare, fp_mcrg);

    fclose(fp_bare);
    fclose(fp_mcrg);
    printf("Done! Wrote mcrg_2d_bare_pt.csv and mcrg_2d_flow_pt.csv\n");
    return 0;
}
