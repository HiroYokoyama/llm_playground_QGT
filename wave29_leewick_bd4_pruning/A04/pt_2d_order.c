#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define MAXN 128

// 2-word uint64_t bitset
typedef struct {
    uint64_t w[2];
} bitset128;

static inline void bs_clear(bitset128 *b) { b->w[0] = 0; b->w[1] = 0; }
static inline void bs_set(bitset128 *b, int i) { b->w[i >> 6] |= (1ULL << (i & 63)); }
static inline int bs_test(const bitset128 *b, int i) { return (b->w[i >> 6] >> (i & 63)) & 1ULL; }
static inline int bs_popcount_and(const bitset128 *a, const bitset128 *b) {
    return __builtin_popcountll(a->w[0] & b->w[0]) + __builtin_popcountll(a->w[1] & b->w[1]);
}
static inline int bs_popcount(const bitset128 *a) {
    return __builtin_popcountll(a->w[0]) + __builtin_popcountll(a->w[1]);
}

// Fast xoshiro256** PRNG per replica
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

static inline void rng_seed(rng_t *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
}

// Precomputed f_2(n, eps) table
static double f2_tab[MAXN];

static void init_f2(double eps) {
    double one_m = 1.0 - eps;
    double ratio = eps / one_m;
    double p = 1.0;
    for (int n = 0; n < MAXN; n++) {
        double poly = 1.0 - 2.0 * ratio * n + 0.5 * ratio * ratio * n * (n - 1);
        f2_tab[n] = p * poly;
        p *= one_m;
    }
}

typedef struct {
    int N;
    int U[MAXN];      // U[i] = u-rank of element i (0..N-1)
    int V[MAXN];      // V[i] = v-rank of element i (0..N-1)
    int invU[MAXN];   // invU[r] = element with u-rank r
    int invV[MAXN];   // invV[r] = element with v-rank r
    bitset128 fut[MAXN];
    bitset128 past[MAXN];
    // Observables
    double S_BD;
    double sum_Rloc2;
    int R_tot;        // total causal relations
    int N_links;      // number of links (n=0 intervals)
    double deg_var_sum; // sum_i (deg_link(i) - <deg>)^2
    int height;       // longest chain length
    double S_eff;
} state_t;

// Mode:
// 0 = S_BD + lam * sum_i [R_loc(i)]^2  (with R_loc(i) = 1 - 2*eps * sum_{j<i} f2(n(j,i)))
// 1 = S_BD + gamma_A * sum_i (deg_link(i) - <deg>)^2
// 2 = S_BD + gamma_2 * N_links / N
// 3 = S_BD + lam * sum_i [R_loc_scaled(i)]^2 (with R_loc_scaled = 2*eps * R_loc)
static int g_mode = 0;
static double g_eps = 0.20;
static double g_param = 0.0;
static int g_compute_height = 0;
static int g_beta_outside = 1; // 1: exp(-beta * S_eff), 0: exp(-beta * S_BD - param * stab)

static void build_causal(state_t *st) {
    int N = st->N;
    for (int i = 0; i < N; i++) {
        bs_clear(&st->fut[i]);
        bs_clear(&st->past[i]);
    }
    int R = 0;
    for (int i = 0; i < N; i++) {
        int ui = st->U[i], vi = st->V[i];
        for (int j = i + 1; j < N; j++) {
            int uj = st->U[j], vj = st->V[j];
            if (ui < uj && vi < vj) {
                bs_set(&st->fut[i], j);
                bs_set(&st->past[j], i);
                R++;
            } else if (uj < ui && vj < vi) {
                bs_set(&st->fut[j], i);
                bs_set(&st->past[i], j);
                R++;
            }
        }
    }
    st->R_tot = R;
}

static void eval_state(state_t *st, int need_height) {
    int N = st->N;
    build_causal(st);

    double sum_Rloc = 0.0;
    double sum_Rloc2 = 0.0;
    int deg[MAXN];
    memset(deg, 0, N * sizeof(int));
    int nlinks = 0;
    double two_eps = 2.0 * g_eps;

    for (int i = 0; i < N; i++) {
        uint64_t p0 = st->past[i].w[0];
        uint64_t p1 = st->past[i].w[1];
        double s_i = 0.0;
        while (p0) {
            int j = __builtin_ctzll(p0);
            p0 &= p0 - 1;
            int n = bs_popcount_and(&st->fut[j], &st->past[i]);
            s_i += f2_tab[n];
            if (n == 0) {
                nlinks++;
                deg[i]++;
                deg[j]++;
            }
        }
        while (p1) {
            int j = 64 + __builtin_ctzll(p1);
            p1 &= p1 - 1;
            int n = bs_popcount_and(&st->fut[j], &st->past[i]);
            s_i += f2_tab[n];
            if (n == 0) {
                nlinks++;
                deg[i]++;
                deg[j]++;
            }
        }
        double r_i = 1.0 - two_eps * s_i;
        sum_Rloc += r_i;
        sum_Rloc2 += r_i * r_i;
    }

    // Standard 2D BD action: S_BD = 2*eps * (N - 2*eps * sum_n N_n f_2(n, eps))
    // Note: sum_Rloc = N - 2*eps * sum_n N_n f_2(n, eps)
    // With alpha = 2*eps, S_BD = 2*eps * sum_Rloc, and R_loc(i) = 2*eps * r_i
    double S_BD = two_eps * sum_Rloc;
    double Rloc2_scaled = (two_eps * two_eps) * sum_Rloc2;

    double mean_deg = (2.0 * nlinks) / (double)N;
    double deg_var_sum = 0.0;
    for (int i = 0; i < N; i++) {
        double d = (double)deg[i] - mean_deg;
        deg_var_sum += d * d;
    }

    st->S_BD = S_BD;
    st->sum_Rloc2 = Rloc2_scaled;
    st->N_links = nlinks;
    st->deg_var_sum = deg_var_sum;

    if (g_mode == 0) {
        st->S_eff = S_BD + g_param * sum_Rloc2; // unscaled r_i^2
    } else if (g_mode == 3) {
        st->S_eff = S_BD + g_param * Rloc2_scaled; // scaled (2*eps*r_i)^2
    } else if (g_mode == 1) {
        st->S_eff = S_BD + g_param * deg_var_sum;
    } else if (g_mode == 2) {
        st->S_eff = S_BD + g_param * ((double)nlinks / (double)N);
    }

    if (need_height) {
        // Compute longest chain via topological order invU[0..N-1]
        int dp[MAXN];
        int hmax = 1;
        for (int r = 0; r < N; r++) {
            int i = st->invU[r];
            int best = 1;
            uint64_t p0 = st->past[i].w[0];
            uint64_t p1 = st->past[i].w[1];
            while (p0) {
                int j = __builtin_ctzll(p0);
                p0 &= p0 - 1;
                if (dp[j] + 1 > best) best = dp[j] + 1;
            }
            while (p1) {
                int j = 64 + __builtin_ctzll(p1);
                p1 &= p1 - 1;
                if (dp[j] + 1 > best) best = dp[j] + 1;
            }
            dp[i] = best;
            if (best > hmax) hmax = best;
        }
        st->height = hmax;
    }
}

static void init_random(state_t *st, int N, rng_t *rng) {
    st->N = N;
    for (int i = 0; i < N; i++) {
        st->invU[i] = i;
        st->invV[i] = i;
    }
    for (int i = N - 1; i > 0; i--) {
        int j = (int)(rng_uniform(rng) * (i + 1));
        int tmp = st->invU[i]; st->invU[i] = st->invU[j]; st->invU[j] = tmp;
        j = (int)(rng_uniform(rng) * (i + 1));
        tmp = st->invV[i]; st->invV[i] = st->invV[j]; st->invV[j] = tmp;
    }
    for (int i = 0; i < N; i++) {
        st->U[st->invU[i]] = i;
        st->V[st->invV[i]] = i;
    }
    eval_state(st, 0);
}

static double energy_of(const state_t *st, double beta) {
    if (g_beta_outside) {
        return beta * st->S_eff;
    } else {
        double stab = 0.0;
        if (g_mode == 0) stab = st->sum_Rloc2 / (4.0 * g_eps * g_eps);
        else if (g_mode == 3) stab = st->sum_Rloc2;
        else if (g_mode == 1) stab = st->deg_var_sum;
        else if (g_mode == 2) stab = (double)st->N_links / (double)st->N;
        return beta * st->S_BD + g_param * stab;
    }
}

static int mc_step(state_t *st, double beta, rng_t *rng) {
    int N = st->N;
    state_t cand = *st; // fast copy (~4KB)
    // Choose move: 50% swap in U, 50% swap in V
    int which = (int)(rng_next(rng) & 1ULL);
    int a = (int)(rng_uniform(rng) * N);
    int b = (int)(rng_uniform(rng) * (N - 1));
    if (b >= a) b++;

    if (which == 0) {
        int ea = cand.invU[a], eb = cand.invU[b];
        cand.invU[a] = eb; cand.invU[b] = ea;
        cand.U[ea] = b; cand.U[eb] = a;
    } else {
        int ea = cand.invV[a], eb = cand.invV[b];
        cand.invV[a] = eb; cand.invV[b] = ea;
        cand.V[ea] = b; cand.V[eb] = a;
    }

    eval_state(&cand, 0);
    double dE = energy_of(&cand, beta) - energy_of(st, beta);
    if (dE <= 0.0 || rng_uniform(rng) < exp(-dE)) {
        *st = cand;
        return 1;
    }
    return 0;
}

typedef struct {
    int n;
    int n_h;
    double sumS, sumS2, sumS3, sumS4;
    double sumSe, sumSe2, sumSe3, sumSe4;
    double sumR, sumL, sumH, sumR2, sumLdegvar;
    double acc_moves;
    double n_moves;
} accum_t;

static void accum_add(accum_t *ac, state_t *st, int do_h) {
    double s = st->S_BD;
    double s2 = s * s;
    ac->sumS += s;
    ac->sumS2 += s2;
    ac->sumS3 += s2 * s;
    ac->sumS4 += s2 * s2;

    double se = st->S_eff;
    double se2 = se * se;
    ac->sumSe += se;
    ac->sumSe2 += se2;
    ac->sumSe3 += se2 * se;
    ac->sumSe4 += se2 * se2;

    ac->sumR += (double)st->R_tot;
    ac->sumL += (double)st->N_links;
    ac->sumR2 += st->sum_Rloc2;
    ac->sumLdegvar += st->deg_var_sum;
    if (do_h) {
        ac->sumH += (double)st->height;
        ac->n_h++;
    }
    ac->n++;
}

int main(int argc, char **argv) {
    int N = 24;
    double eps = 0.20;
    int mode = 0;
    double param = 0.0;
    double bmin = 0.1, bmax = 1.5;
    int M = 16; // replicas
    int therm_sweeps = 500;
    int meas_sweeps = 2000;
    int sample_every = 2;
    uint64_t seed = 42;
    int beta_outside = 1;
    const char *outpath = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--N") == 0) N = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eps") == 0) eps = atof(argv[++i]);
        else if (strcmp(argv[i], "--mode") == 0) mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--param") == 0) param = atof(argv[++i]);
        else if (strcmp(argv[i], "--bmin") == 0) bmin = atof(argv[++i]);
        else if (strcmp(argv[i], "--bmax") == 0) bmax = atof(argv[++i]);
        else if (strcmp(argv[i], "--M") == 0) M = atoi(argv[++i]);
        else if (strcmp(argv[i], "--therm") == 0) therm_sweeps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--meas") == 0) meas_sweeps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--every") == 0) sample_every = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0) seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--beta_out") == 0) beta_outside = atoi(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0) outpath = argv[++i];
    }

    if (N > MAXN) { fprintf(stderr, "N=%d > MAXN\n", N); return 1; }
    g_eps = eps;
    g_mode = mode;
    g_param = param;
    g_beta_outside = beta_outside;
    init_f2(eps);

    double *betas = (double *)malloc(M * sizeof(double));
    for (int k = 0; k < M; k++) {
        betas[k] = (M == 1) ? bmin : bmin + (bmax - bmin) * ((double)k / (double)(M - 1));
    }

    state_t *states = (state_t *)malloc(M * sizeof(state_t));
    rng_t *rngs = (rng_t *)malloc(M * sizeof(rng_t));
    accum_t *accs = (accum_t *)calloc(M, sizeof(accum_t));
    long *swap_acc = (long *)calloc(M, sizeof(long));
    long *swap_try = (long *)calloc(M, sizeof(long));

    for (int k = 0; k < M; k++) {
        rng_seed(&rngs[k], seed + 1000003ULL * (uint64_t)(k + 1) + 7ULL * (uint64_t)N);
        init_random(&states[k], N, &rngs[k]);
    }

    rng_t pt_rng;
    rng_seed(&pt_rng, seed ^ 0xdeadbeefULL);

    int steps_per_sweep = N;
    int total_sweeps = therm_sweeps + meas_sweeps;

    for (int sw = 0; sw < total_sweeps; sw++) {
        // Parallel local updates across replicas
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < M; k++) {
            int acc = 0;
            for (int t = 0; t < steps_per_sweep; t++) {
                acc += mc_step(&states[k], betas[k], &rngs[k]);
            }
            if (sw >= therm_sweeps) {
                accs[k].acc_moves += acc;
                accs[k].n_moves += steps_per_sweep;
            }
        }

        // Parallel Tempering swap attempts (even-odd alternating)
        int start = sw & 1;
        for (int k = start; k < M - 1; k += 2) {
            double E_k_bk = energy_of(&states[k], betas[k]);
            double E_kp_bkp = energy_of(&states[k+1], betas[k+1]);
            double E_k_bkp = energy_of(&states[k], betas[k+1]);
            double E_kp_bk = energy_of(&states[k+1], betas[k]);
            double dE = (E_k_bkp + E_kp_bk) - (E_k_bk + E_kp_bkp);
            swap_try[k]++;
            if (dE <= 0.0 || rng_uniform(&pt_rng) < exp(-dE)) {
                state_t tmp = states[k];
                states[k] = states[k+1];
                states[k+1] = tmp;
                swap_acc[k]++;
            }
        }

        // Measurement
        if (sw >= therm_sweeps && ((sw - therm_sweeps) % sample_every == 0)) {
            int do_h = ((sw - therm_sweeps) % (sample_every * 5) == 0);
            for (int k = 0; k < M; k++) {
                if (do_h) eval_state(&states[k], 1);
                accum_add(&accs[k], &states[k], do_h);
            }
        }
    }

    FILE *fp = stdout;
    if (outpath) {
        fp = fopen(outpath, "w");
        if (!fp) { perror("fopen"); return 1; }
    }

    fprintf(fp, "N,eps,mode,param,beta,n_samp,mean_S,chi_S,U4_S,BC_S,mean_Seff,chi_Seff,U4_Seff,BC_Seff,ord_frac,link_frac,mean_H,mean_Rloc2,mean_degvar,acc_rate,swap_rate\n");
    for (int k = 0; k < M; k++) {
        accum_t *ac = &accs[k];
        double n = (double)ac->n;
        double mS = ac->sumS / n;
        double vS = ac->sumS2 / n - mS * mS;
        double mu3S = (ac->sumS3 / n) - 3.0 * mS * (ac->sumS2 / n) + 2.0 * mS * mS * mS;
        double mu4S = (ac->sumS4 / n) - 4.0 * mS * (ac->sumS3 / n) + 6.0 * mS * mS * (ac->sumS2 / n) - 3.0 * mS * mS * mS * mS;
        double U4_S = (vS > 1e-18) ? (1.0 - mu4S / (3.0 * vS * vS)) : 0.0;
        double skewS = (vS > 1e-18) ? (mu3S / pow(vS, 1.5)) : 0.0;
        double kurtS = (vS > 1e-18) ? (mu4S / (vS * vS)) : 3.0;
        double BC_S = (kurtS > 1e-18) ? ((skewS * skewS + 1.0) / kurtS) : 0.0;

        double mSe = ac->sumSe / n;
        double vSe = ac->sumSe2 / n - mSe * mSe;
        double mu3Se = (ac->sumSe3 / n) - 3.0 * mSe * (ac->sumSe2 / n) + 2.0 * mSe * mSe * mSe;
        double mu4Se = (ac->sumSe4 / n) - 4.0 * mSe * (ac->sumSe3 / n) + 6.0 * mSe * mSe * (ac->sumSe2 / n) - 3.0 * mSe * mSe * mSe * mSe;
        double U4_Se = (vSe > 1e-18) ? (1.0 - mu4Se / (3.0 * vSe * vSe)) : 0.0;
        double skewSe = (vSe > 1e-18) ? (mu3Se / pow(vSe, 1.5)) : 0.0;
        double kurtSe = (vSe > 1e-18) ? (mu4Se / (vSe * vSe)) : 3.0;
        double BC_Se = (kurtSe > 1e-18) ? ((skewSe * skewSe + 1.0) / kurtSe) : 0.0;

        double ord_frac = (2.0 * (ac->sumR / n)) / (double)(N * (N - 1));
        double link_frac = (ac->sumR > 0) ? (ac->sumL / ac->sumR) : 0.0;
        double mean_H = (ac->n_h > 0) ? (ac->sumH / (double)ac->n_h) : 0.0;
        double mean_R2 = ac->sumR2 / n;
        double mean_dv = ac->sumLdegvar / n;
        double acc_r = ac->acc_moves / ac->n_moves;
        double sw_r = (k < M - 1 && swap_try[k] > 0) ? ((double)swap_acc[k] / (double)swap_try[k]) : 0.0;

        fprintf(fp, "%d,%.4f,%d,%.4f,%.5f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.6f,%.6f,%.4f,%.4f\n",
                N, eps, mode, param, betas[k], ac->n,
                mS, vS / N, U4_S, BC_S,
                mSe, vSe / N, U4_Se, BC_Se,
                ord_frac, link_frac, mean_H, mean_R2, mean_dv, acc_r, sw_r);
    }

    if (outpath) fclose(fp);
    free(betas); free(states); free(rngs); free(accs); free(swap_acc); free(swap_try);
    return 0;
}
