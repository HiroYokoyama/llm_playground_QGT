#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

#define MAX_N 64

static uint64_t rng_s[4];
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(void) {
    const uint64_t result = rotl(rng_s[1] * 5, 7) * 9;
    const uint64_t t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0]; rng_s[3] ^= rng_s[1]; rng_s[1] ^= rng_s[2]; rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t; rng_s[3] = rotl(rng_s[3], 45);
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
static inline int rng_int(int n) { return (int)(rng_next() % (uint64_t)n); }

static double f_weight[MAX_N];
static void precompute_f(int N, double eps) {
    double om = 1.0 - eps, r = eps / om, pow_om = 1.0;
    for (int k = 0; k < N; k++) {
        f_weight[k] = pow_om * (1.0 - 2.0 * r * k + 0.5 * r * r * k * (k - 1));
        pow_om *= om;
    }
}

static inline double compute_S(int N, double eps, const int *perm) {
    uint64_t fut[MAX_N], past[MAX_N];
    for (int i = 0; i < N; i++) { fut[i] = 0ULL; past[i] = 0ULL; }
    for (int i = 0; i < N; i++) {
        int pi = perm[i];
        uint64_t fi = 0ULL, bi = 1ULL << i;
        for (int j = i + 1; j < N; j++) {
            if (pi < perm[j]) { fi |= (1ULL << j); past[j] |= bi; }
        }
        fut[i] = fi;
    }
    double sum = 0.0;
    for (int i = 0; i < N; i++) {
        uint64_t fi = fut[i];
        while (fi) {
            int j = __builtin_ctzll(fi);
            fi &= fi - 1ULL;
            int k = __builtin_popcountll(fut[i] & past[j]);
            sum += f_weight[k];
        }
    }
    return 4.0 * eps * ((double)N - 2.0 * eps * sum);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s N eps n_samples seed out_file\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    double eps = atof(argv[2]);
    long M = atol(argv[3]);
    uint64_t seed = (uint64_t)strtoull(argv[4], NULL, 10);
    const char *out = argv[5];

    rng_seed(seed);
    precompute_f(N, eps);
    FILE *fp = fopen(out, "w");
    if (!fp) { perror("fopen"); return 1; }

    int perm[MAX_N];
    for (long s = 0; s < M; s++) {
        for (int i = 0; i < N; i++) perm[i] = i;
        for (int i = N - 1; i > 0; i--) {
            int j = rng_int(i + 1);
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        double S = compute_S(N, eps, perm);
        fprintf(fp, "%.6f\n", S);
    }
    fclose(fp);
    return 0;
}
