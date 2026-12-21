#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline void compute_f4_lut(double eps, int n_max, double *lut) {
    double one_m = 1.0 - eps;
    double r = eps / one_m;
    double r2 = r * r;
    double r3 = r2 * r;
    double pow_om = 1.0;
    for (int n = 0; n <= n_max; ++n) {
        double dn = (double)n;
        double term = 1.0
            - 9.0 * dn * r
            + 8.0 * dn * (dn - 1.0) * r2
            - (4.0 / 3.0) * dn * (dn - 1.0) * (dn - 2.0) * r3;
        lut[n] = pow_om * term;
        pow_om *= one_m;
    }
}

void build_causal_matrices(
    int N,
    const double *eta,
    const double *x,
    const double *y,
    const double *z,
    uint64_t *P,
    uint64_t *F,
    int *n_past
) {
    int W = (N + 63) / 64;
    size_t total = (size_t)N * (size_t)W;
    memset(P, 0, total * sizeof(uint64_t));
    memset(F, 0, total * sizeof(uint64_t));
    memset(n_past, 0, (size_t)N * sizeof(int));

    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < N; ++i) {
        double ei = eta[i], xi = x[i], yi = y[i], zi = z[i];
        uint64_t *Pi = P + (size_t)i * W;
        int cnt = 0;
        for (int j = 0; j < i; ++j) {
            double dt = ei - eta[j];
            double dx = xi - x[j];
            double dy = yi - y[j];
            double dz = zi - z[j];
            if (dt * dt >= dx * dx + dy * dy + dz * dz) {
                Pi[j >> 6] |= (1ULL << (j & 63));
                cnt++;
            }
        }
        n_past[i] = cnt;
    }

    #pragma omp parallel for schedule(static)
    for (int wj = 0; wj < W; ++wj) {
        int j_start = wj * 64;
        for (int i = j_start + 1; i < N; ++i) {
            uint64_t word = P[(size_t)i * W + wj];
            if (!word) continue;
            uint64_t i_bit = 1ULL << (i & 63);
            int wi = i >> 6;
            while (word) {
                int bit = __builtin_ctzll(word);
                int j = j_start + bit;
                F[(size_t)j * W + wi] |= i_bit;
                word &= word - 1;
            }
        }
    }
}

void compute_bd4_all(
    int N,
    const uint64_t *P,
    const uint64_t *F,
    const int *n_past,
    double rho,
    double eps,
    int n_cut,
    int min_n_past,
    int use_cut,
    double *R_hat,
    uint8_t *evaluated
) {
    int W = (N + 63) / 64;
    double *lut = (double *)malloc((size_t)(n_cut + 1) * sizeof(double));
    compute_f4_lut(eps, n_cut, lut);

    double prefactor = (8.0 / sqrt(6.0)) * sqrt(eps * rho);

    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < N; ++i) {
        if (n_past[i] < min_n_past) {
            R_hat[i] = NAN;
            if (evaluated) evaluated[i] = 0;
            continue;
        }
        const uint64_t *Pi = P + (size_t)i * W;
        int wi_end = i >> 6;
        double s = 0.0;

        for (int wj = wi_end; wj >= 0; --wj) {
            uint64_t word = Pi[wj];
            while (word) {
                int bit = 63 - __builtin_clzll(word);
                int j = (wj << 6) + bit;
                word ^= (1ULL << bit);

                const uint64_t *Fj = F + (size_t)j * W;
                int cnt = 0;
                int w = wj;
                if (use_cut) {
                    /* Unrolled 4-word popcount with early exit */
                    for (; w + 3 <= wi_end; w += 4) {
                        cnt += __builtin_popcountll(Pi[w]     & Fj[w])
                             + __builtin_popcountll(Pi[w + 1] & Fj[w + 1])
                             + __builtin_popcountll(Pi[w + 2] & Fj[w + 2])
                             + __builtin_popcountll(Pi[w + 3] & Fj[w + 3]);
                        if (cnt > n_cut) goto skip_pair;
                    }
                    for (; w <= wi_end; ++w) {
                        cnt += __builtin_popcountll(Pi[w] & Fj[w]);
                        if (cnt > n_cut) goto skip_pair;
                    }
                    s += lut[cnt];
                skip_pair:
                    ;
                } else {
                    for (; w <= wi_end; ++w) {
                        cnt += __builtin_popcountll(Pi[w] & Fj[w]);
                    }
                    if (cnt <= n_cut) {
                        s += lut[cnt];
                    } else {
                        double one_m = 1.0 - eps;
                        double r = eps / one_m;
                        double dn = (double)cnt;
                        double term = 1.0
                            - 9.0 * dn * r
                            + 8.0 * dn * (dn - 1.0) * r * r
                            - (4.0 / 3.0) * dn * (dn - 1.0) * (dn - 2.0) * r * r * r;
                        s += pow(one_m, dn) * term;
                    }
                }
            }
        }
        R_hat[i] = prefactor * (1.0 - eps * s);
        if (evaluated) evaluated[i] = 1;
    }

    free(lut);
}

void run_single_bd4(
    int N,
    const double *eta,
    const double *x,
    const double *y,
    const double *z,
    double rho,
    double eps,
    int n_cut,
    int min_n_past,
    uint64_t *P,
    uint64_t *F,
    int *n_past,
    double *R_hat
) {
    build_causal_matrices(N, eta, x, y, z, P, F, n_past);
    compute_bd4_all(N, P, F, n_past, rho, eps, n_cut, min_n_past, 1, R_hat, NULL);
}
