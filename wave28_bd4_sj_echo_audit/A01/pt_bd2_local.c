#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

/*
 * Fast Parallel Tempering MCMC for 2D-orders (N <= 64)
 * with smeared 2D Benincasa-Dowker action S_BD and local curvature-squared stabilizer:
 *   S_eff = S_BD + lambda_loc * sum_{i=0}^{N-1} [R_loc(i)]^2
 *
 * Modes (flag --mode):
 *   0 = symmetric past+future local curvature:
 *       R_loc(i) = eps - eps^2 * sum_n (N_n^-(i) + N_n^+(i)) * f2(n, eps)
 *       Sum_i R_loc(i) == S_BD identically.
 *   1 = past-only local curvature:
 *       R_loc(i) = eps - 2*eps^2 * sum_n N_n^-(i) * f2(n, eps)
 *       Sum_i R_loc(i) == S_BD identically.
 *   2 = global Wave-27 control stabilizer:
 *       S_eff = S_BD + (lambda_loc / N) * S_BD^2
 *
 * Note: S_BD = eps * N - 2 * eps^2 * sum_{n=0}^{N-2} N_n * f2(n, eps)
 *       f2(n, eps) = (1 - eps)^n * (1 - 2*eps*n/(1-eps) + eps^2*n*(n-1)/(2*(1-eps)^2))
 */

#define MAX_N 64

/* Fast xoshiro256** PRNG per replica */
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

static inline double rng_uniform(rng_t *r) {
    return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&x);
}

typedef struct {
    int p[MAX_N];
    double s_bd;
    double r2_sum;
    double s_eff;
    double r_var;     /* spatial variance of R_loc(i) across elements */
    int n_rel;
    int n_links;
} state_t;

typedef struct {
    int N;
    double eps;
    double lambda_loc;
    int mode; /* 0=sym, 1=past, 2=global */
    double f2[MAX_N];
} model_t;

static void model_init(model_t *m, int N, double eps, double lambda_loc, int mode) {
    m->N = N;
    m->eps = eps;
    m->lambda_loc = lambda_loc;
    m->mode = mode;
    double ome = 1.0 - eps;
    double inv_ome = 1.0 / ome;
    double p_n = 1.0;
    for (int n = 0; n < N; n++) {
        double x = eps * n * inv_ome;
        double y = eps * eps * n * (n - 1) * 0.5 * inv_ome * inv_ome;
        m->f2[n] = p_n * (1.0 - 2.0 * x + y);
        p_n *= ome;
    }
}

static void evaluate_state(const model_t *m, state_t *st) {
    const int N = m->N;
    const double eps = m->eps;
    const double eps2 = eps * eps;
    const int *p = st->p;

    uint64_t future[MAX_N];
    uint64_t past[MAX_N];
    for (int i = 0; i < N; i++) {
        future[i] = 0ULL;
        past[i] = 0ULL;
    }

    int n_rel = 0;
    for (int i = 0; i < N; i++) {
        int pi = p[i];
        uint64_t fi = 0ULL;
        for (int j = i + 1; j < N; j++) {
            if (pi < p[j]) {
                fi |= (1ULL << j);
                past[j] |= (1ULL << i);
                n_rel++;
            }
        }
        future[i] = fi;
    }

    double sum_f[MAX_N];
    if (m->mode == 0) {
        /* symmetric past+future */
        for (int i = 0; i < N; i++) sum_f[i] = 0.0;
        int n_links = 0;
        for (int i = 0; i < N; i++) {
            uint64_t fi = future[i];
            while (fi) {
                int j = __builtin_ctzll(fi);
                fi &= fi - 1ULL;
                int n = __builtin_popcountll(future[i] & past[j]);
                if (n == 0) n_links++;
                double fv = m->f2[n];
                sum_f[i] += fv;
                sum_f[j] += fv;
            }
        }
        double s_bd = 0.0;
        double r2_sum = 0.0;
        for (int i = 0; i < N; i++) {
            double ri = eps - eps2 * sum_f[i];
            s_bd += ri;
            r2_sum += ri * ri;
        }
        double r_mean = s_bd / N;
        double r_var = (r2_sum / N) - r_mean * r_mean;
        if (r_var < 0.0) r_var = 0.0;
        st->s_bd = s_bd;
        st->r2_sum = r2_sum;
        st->s_eff = s_bd + m->lambda_loc * r2_sum;
        st->r_var = r_var;
        st->n_rel = n_rel;
        st->n_links = n_links;
    } else if (m->mode == 1) {
        /* past-only */
        for (int i = 0; i < N; i++) sum_f[i] = 0.0;
        int n_links = 0;
        for (int i = 0; i < N; i++) {
            uint64_t fi = future[i];
            while (fi) {
                int j = __builtin_ctzll(fi);
                fi &= fi - 1ULL;
                int n = __builtin_popcountll(future[i] & past[j]);
                if (n == 0) n_links++;
                sum_f[j] += m->f2[n];
            }
        }
        double s_bd = 0.0;
        double r2_sum = 0.0;
        for (int i = 0; i < N; i++) {
            double ri = eps - 2.0 * eps2 * sum_f[i];
            s_bd += ri;
            r2_sum += ri * ri;
        }
        double r_mean = s_bd / N;
        double r_var = (r2_sum / N) - r_mean * r_mean;
        if (r_var < 0.0) r_var = 0.0;
        st->s_bd = s_bd;
        st->r2_sum = r2_sum;
        st->s_eff = s_bd + m->lambda_loc * r2_sum;
        st->r_var = r_var;
        st->n_rel = n_rel;
        st->n_links = n_links;
    } else {
        /* global Wave-27 control: (lambda/N) * S_BD^2 */
        double total_f = 0.0;
        int n_links = 0;
        for (int i = 0; i < N; i++) {
            uint64_t fi = future[i];
            while (fi) {
                int j = __builtin_ctzll(fi);
                fi &= fi - 1ULL;
                int n = __builtin_popcountll(future[i] & past[j]);
                if (n == 0) n_links++;
                total_f += m->f2[n];
            }
        }
        double s_bd = eps * N - 2.0 * eps2 * total_f;
        double r2_sum = (s_bd * s_bd) / N;
        st->s_bd = s_bd;
        st->r2_sum = r2_sum;
        st->s_eff = s_bd + m->lambda_loc * r2_sum;
        st->r_var = 0.0;
        st->n_rel = n_rel;
        st->n_links = n_links;
    }
}

static void init_random_state(const model_t *m, state_t *st, rng_t *rng) {
    int N = m->N;
    for (int i = 0; i < N; i++) st->p[i] = i;
    /* Fisher-Yates shuffle */
    for (int i = N - 1; i > 0; i--) {
        int j = (int)(rng_next(rng) % (uint64_t)(i + 1));
        int tmp = st->p[i];
        st->p[i] = st->p[j];
        st->p[j] = tmp;
    }
    evaluate_state(m, st);
}

int main(int argc, char **argv) {
    if (argc < 12) {
        fprintf(stderr, "Usage: %s N eps lambda_loc mode beta_min beta_max n_rep n_therm n_meas thin seed [samples_out] [summary_out]\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    double eps = atof(argv[2]);
    double lambda_loc = atof(argv[3]);
    int mode = atoi(argv[4]);
    double beta_min = atof(argv[5]);
    double beta_max = atof(argv[6]);
    int n_rep = atoi(argv[7]);
    int n_therm = atoi(argv[8]);
    int n_meas = atoi(argv[9]);
    int thin = atoi(argv[10]);
    uint64_t base_seed = (uint64_t)strtoull(argv[11], NULL, 10);
    const char *samples_out = (argc >= 13 && strlen(argv[12]) > 0) ? argv[12] : NULL;
    const char *summary_out = (argc >= 14 && strlen(argv[13]) > 0) ? argv[13] : NULL;

    if (N < 4 || N > MAX_N) {
        fprintf(stderr, "N must be in [4, %d]\n", MAX_N);
        return 1;
    }

    model_t model;
    model_init(&model, N, eps, lambda_loc, mode);

    double *betas = (double *)malloc(sizeof(double) * n_rep);
    state_t *states = (state_t *)malloc(sizeof(state_t) * n_rep);
    rng_t *rngs = (rng_t *)malloc(sizeof(rng_t) * n_rep);
    long *acc_move = (long *)calloc(n_rep, sizeof(long));
    long *tot_move = (long *)calloc(n_rep, sizeof(long));
    long *acc_swap = (long *)calloc(n_rep > 1 ? n_rep - 1 : 1, sizeof(long));
    long *tot_swap = (long *)calloc(n_rep > 1 ? n_rep - 1 : 1, sizeof(long));

    for (int r = 0; r < n_rep; r++) {
        if (n_rep == 1) {
            betas[r] = beta_min;
        } else {
            double t = (double)r / (double)(n_rep - 1);
            betas[r] = beta_min + t * (beta_max - beta_min);
        }
        rng_seed(&rngs[r], base_seed + (uint64_t)(r + 1) * 1000003ULL);
        init_random_state(&model, &states[r], &rngs[r]);
    }

    /* Observable accumulators using raw moments via shifted variables */
    /* Actually store samples in memory for exact centered moments & KDE/BC in Python */
    float *s_bd_buf = (float *)malloc(sizeof(float) * (size_t)n_rep * (size_t)n_meas);
    float *s_eff_buf = (float *)malloc(sizeof(float) * (size_t)n_rep * (size_t)n_meas);
    float *r2_buf = (float *)malloc(sizeof(float) * (size_t)n_rep * (size_t)n_meas);
    float *rvar_buf = (float *)malloc(sizeof(float) * (size_t)n_rep * (size_t)n_meas);
    float *ord_buf = (float *)malloc(sizeof(float) * (size_t)n_rep * (size_t)n_meas);

    rng_t swap_rng;
    rng_seed(&swap_rng, base_seed + 987654321ULL);

    const double inv_pairs = 2.0 / (double)(N * (N - 1));
    int total_sweeps = n_therm + n_meas * thin;
    int moves_per_sweep = N; /* 1 sweep = N attempted swaps */
    int meas_idx = 0;

    for (int sw = 0; sw < total_sweeps; sw++) {
        /* Parallel update of all replicas */
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < n_rep; r++) {
            double beta = betas[r];
            state_t *st = &states[r];
            rng_t *rng = &rngs[r];
            long am = 0;
            for (int mv = 0; mv < moves_per_sweep; mv++) {
                int a = (int)(rng_next(rng) % (uint64_t)N);
                int b = (int)(rng_next(rng) % (uint64_t)(N - 1));
                if (b >= a) b++;

                state_t trial = *st;
                int tmp = trial.p[a];
                trial.p[a] = trial.p[b];
                trial.p[b] = tmp;

                evaluate_state(&model, &trial);
                double dS = trial.s_eff - st->s_eff;
                if (dS <= 0.0 || rng_uniform(rng) < exp(-beta * dS)) {
                    *st = trial;
                    am++;
                }
            }
            if (sw >= n_therm) {
                acc_move[r] += am;
                tot_move[r] += moves_per_sweep;
            }
        }

        /* Parallel tempering replica exchanges (alternating even/odd pairs) */
        int parity = sw & 1;
        for (int r = parity; r < n_rep - 1; r += 2) {
            double db = betas[r + 1] - betas[r];
            double dE = states[r + 1].s_eff - states[r].s_eff;
            double log_acc = db * dE; /* exp( (b_{r+1}-b_r)*(E_{r+1}-E_r) ) */
            if (log_acc >= 0.0 || rng_uniform(&swap_rng) < exp(log_acc)) {
                state_t tmp = states[r];
                states[r] = states[r + 1];
                states[r + 1] = tmp;
                if (sw >= n_therm) acc_swap[r]++;
            }
            if (sw >= n_therm) tot_swap[r]++;
        }

        if (sw >= n_therm && ((sw - n_therm) % thin == 0) && meas_idx < n_meas) {
            for (int r = 0; r < n_rep; r++) {
                size_t idx = (size_t)r * (size_t)n_meas + (size_t)meas_idx;
                s_bd_buf[idx] = (float)states[r].s_bd;
                s_eff_buf[idx] = (float)states[r].s_eff;
                r2_buf[idx] = (float)states[r].r2_sum;
                rvar_buf[idx] = (float)states[r].r_var;
                ord_buf[idx] = (float)(states[r].n_rel * inv_pairs);
            }
            meas_idx++;
        }
    }

    /* Optional binary dump of raw samples for exact KDE/autocorrelation/bootstrap in Python */
    if (samples_out) {
        FILE *fb = fopen(samples_out, "wb");
        if (fb) {
            int32_t hdr[4] = {N, n_rep, n_meas, mode};
            fwrite(hdr, sizeof(int32_t), 4, fb);
            fwrite(betas, sizeof(double), n_rep, fb);
            size_t tot = (size_t)n_rep * (size_t)n_meas;
            fwrite(s_bd_buf, sizeof(float), tot, fb);
            fwrite(s_eff_buf, sizeof(float), tot, fb);
            fwrite(r2_buf, sizeof(float), tot, fb);
            fwrite(rvar_buf, sizeof(float), tot, fb);
            fwrite(ord_buf, sizeof(float), tot, fb);
            fclose(fb);
        }
    }

    /* Compute and write summary CSV */
    FILE *fs = summary_out ? fopen(summary_out, "w") : stdout;
    if (fs) {
        fprintf(fs, "N,eps,lambda_loc,mode,beta,s_bd_mean,s_bd_var,chi_S,u4_cent_S,skew_S,kurt_S,bc_S,s_eff_mean,chi_eff,u4_cent_eff,r2_mean,r_var_mean,ord_mean,acc_move,acc_swap\n");
        for (int r = 0; r < n_rep; r++) {
            size_t off = (size_t)r * (size_t)n_meas;
            double m1 = 0.0, m1_eff = 0.0, m1_r2 = 0.0, m1_rvar = 0.0, m1_ord = 0.0;
            for (int k = 0; k < n_meas; k++) {
                m1 += s_bd_buf[off + k];
                m1_eff += s_eff_buf[off + k];
                m1_r2 += r2_buf[off + k];
                m1_rvar += rvar_buf[off + k];
                m1_ord += ord_buf[off + k];
            }
            m1 /= n_meas; m1_eff /= n_meas; m1_r2 /= n_meas; m1_rvar /= n_meas; m1_ord /= n_meas;

            double mu2 = 0.0, mu3 = 0.0, mu4 = 0.0;
            double e2 = 0.0, e4 = 0.0;
            for (int k = 0; k < n_meas; k++) {
                double dx = s_bd_buf[off + k] - m1;
                double dx2 = dx * dx;
                mu2 += dx2;
                mu3 += dx2 * dx;
                mu4 += dx2 * dx2;

                double de = s_eff_buf[off + k] - m1_eff;
                double de2 = de * de;
                e2 += de2;
                e4 += de2 * de2;
            }
            mu2 /= n_meas; mu3 /= n_meas; mu4 /= n_meas;
            e2 /= n_meas; e4 /= n_meas;

            double chi_S = mu2 / N;
            double chi_eff = e2 / N;
            double u4_S = (mu2 > 1e-18) ? (1.0 - mu4 / (3.0 * mu2 * mu2)) : 0.0;
            double u4_eff = (e2 > 1e-18) ? (1.0 - e4 / (3.0 * e2 * e2)) : 0.0;
            double skew_S = (mu2 > 1e-18) ? (mu3 / pow(mu2, 1.5)) : 0.0;
            double kurt_S = (mu2 > 1e-18) ? (mu4 / (mu2 * mu2)) : 3.0;
            double n_d = (double)n_meas;
            double bc_denom = (kurt_S - 3.0) + 3.0 * ((n_d - 1.0) * (n_d - 1.0)) / ((n_d - 2.0) * (n_d - 3.0));
            double bc_S = (bc_denom > 1e-18) ? ((skew_S * skew_S + 1.0) / bc_denom) : 0.0;

            double am = tot_move[r] > 0 ? (double)acc_move[r] / (double)tot_move[r] : 0.0;
            double asw = (r < n_rep - 1 && tot_swap[r] > 0) ? (double)acc_swap[r] / (double)tot_swap[r] : -1.0;

            fprintf(fs, "%d,%.4f,%.4f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f\n",
                    N, eps, lambda_loc, mode, betas[r],
                    m1 / N, mu2, chi_S, u4_S, skew_S, kurt_S, bc_S,
                    m1_eff / N, chi_eff, u4_eff, m1_r2 / N, m1_rvar, m1_ord,
                    am, asw);
        }
        if (summary_out) fclose(fs);
    }

    free(betas); free(states); free(rngs);
    free(acc_move); free(tot_move); free(acc_swap); free(tot_swap);
    free(s_bd_buf); free(s_eff_buf); free(r2_buf); free(rvar_buf); free(ord_buf);
    return 0;
}
