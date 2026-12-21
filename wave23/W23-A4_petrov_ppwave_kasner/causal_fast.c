#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/*
 * Fast OpenMP causal matrix builders for Wave 23:
 *   1. FLRW / Minkowski conformally flat diamonds
 *   2. Exact pp-wave (Petrov Type N): ds^2 = -du dv + A*(x^2 - y^2) du^2 + dx^2 + dy^2
 *   3. Exact Kasner vacuum (Petrov Type I / Type D):
 *        ds^2 = -dt^2 + t^{2p1} dx^2 + t^{2p2} dy^2 + t^{2p3} dz^2
 *      using the exact convex dual / null-geodesic MM iteration with 6-pt Gauss-Legendre.
 */

/* 6-point Gauss-Legendre nodes and weights on [0, 1] */
static const double GL_X[6] = {
    0.033765242898423986,
    0.16939530676686774,
    0.38069040695840155,
    0.6193095930415985,
    0.8306046932331323,
    0.966234757101576
};
static const double GL_W[6] = {
    0.08566224618958517,
    0.1803807865240693,
    0.23395696728634552,
    0.23395696728634552,
    0.1803807865240693,
    0.08566224618958517
};

void build_flrw_causal(int N, const double *t, const double *x,
                       const double *y, const double *z, uint8_t *C) {
    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < N - 1; ++i) {
        double ti = t[i], xi = x[i], yi = y[i], zi = z[i];
        uint8_t *row = C + (size_t)i * (size_t)N;
        for (int j = i + 1; j < N; ++j) {
            double dt = t[j] - ti;
            double dx = x[j] - xi;
            double dy = y[j] - yi;
            double dz = z[j] - zi;
            row[j] = (dt * dt >= dx * dx + dy * dy + dz * dz) ? 1 : 0;
        }
    }
}

void build_ppwave_causal(int N, const double *u, const double *v,
                         const double *x, const double *y,
                         double A, uint8_t *C) {
    double omega = sqrt(fabs(A));
    int sign_A = (A >= 0.0) ? 1 : -1;

    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < N - 1; ++i) {
        double ui = u[i], vi = v[i], xi = x[i], yi = y[i];
        uint8_t *row = C + (size_t)i * (size_t)N;
        for (int j = i + 1; j < N; ++j) {
            double du = u[j] - ui;
            if (du <= 0.0) {
                row[j] = 0;
                continue;
            }
            double dv = v[j] - vi;
            if (dv < 0.0) {
                row[j] = 0;
                continue;
            }
            double xj = x[j], yj = y[j];
            double wdu = omega * du;
            double Sx, Sy;
            if (wdu < 1e-4) {
                double dx = xj - xi;
                double dy = yj - yi;
                double sA = A;
                Sx = (dx * dx) / du + sA * (xi * xi + xi * xj + xj * xj) * du / 3.0;
                Sy = (dy * dy) / du - sA * (yi * yi + yi * yj + yj * yj) * du / 3.0;
            } else {
                double sh = sinh(wdu);
                double ch = cosh(wdu);
                double sn = sin(wdu);
                double cs = cos(wdu);
                if (sign_A >= 0) {
                    Sx = (omega / sh) * ((xi * xi + xj * xj) * ch - 2.0 * xi * xj);
                    Sy = (omega / sn) * ((yi * yi + yj * yj) * cs - 2.0 * yi * yj);
                } else {
                    Sx = (omega / sn) * ((xi * xi + xj * xj) * cs - 2.0 * xi * xj);
                    Sy = (omega / sh) * ((yi * yi + yj * yj) * ch - 2.0 * yi * yj);
                }
            }
            row[j] = (dv >= Sx + Sy) ? 1 : 0;
        }
    }
}

void build_kasner_causal(int N, const double *t, const double *x,
                         const double *y, const double *z,
                         double p1, double p2, double p3, uint8_t *C) {
    double e1 = -2.0 * p1, e2 = -2.0 * p2, e3 = -2.0 * p3;
    double q1 = 1.0 - 2.0 * p1, q2 = 1.0 - 2.0 * p2, q3 = 1.0 - 2.0 * p3;
    double inv_q1 = 1.0 / q1, inv_q2 = 1.0 / q2, inv_q3 = 1.0 / q3;

    /* Precompute powers of t for fast exact energy lower bound */
    double *t_q1 = (double *)malloc((size_t)N * sizeof(double));
    double *t_q2 = (double *)malloc((size_t)N * sizeof(double));
    double *t_q3 = (double *)malloc((size_t)N * sizeof(double));
    double *t_2p1 = (double *)malloc((size_t)N * sizeof(double));
    double *t_2p2 = (double *)malloc((size_t)N * sizeof(double));
    double *t_2p3 = (double *)malloc((size_t)N * sizeof(double));

    for (int i = 0; i < N; ++i) {
        double ti = t[i];
        t_q1[i] = pow(ti, q1);
        t_q2[i] = pow(ti, q2);
        t_q3[i] = pow(ti, q3);
        t_2p1[i] = pow(ti, 2.0 * p1);
        t_2p2[i] = pow(ti, 2.0 * p2);
        t_2p3[i] = pow(ti, 2.0 * p3);
    }

    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < N - 1; ++i) {
        double ti = t[i], xi = x[i], yi = y[i], zi = z[i];
        double iq1 = t_q1[i], iq2 = t_q2[i], iq3 = t_q3[i];
        double i2p1 = t_2p1[i], i2p2 = t_2p2[i], i2p3 = t_2p3[i];
        uint8_t *row = C + (size_t)i * (size_t)N;

        for (int j = i + 1; j < N; ++j) {
            double tj = t[j];
            double dt = tj - ti;
            if (dt <= 0.0) {
                row[j] = 0;
                continue;
            }
            double ax = fabs(x[j] - xi);
            double ay = fabs(y[j] - yi);
            double az = fabs(z[j] - zi);

            /* Analytic exact integral I_m = int_{ti}^{tj} t^{-2p_m} dt */
            double I1 = (t_q1[j] - iq1) * inv_q1;
            double I2 = (t_q2[j] - iq2) * inv_q2;
            double I3 = (t_q3[j] - iq3) * inv_q3;

            /* 1. Necessary condition (Cauchy-Schwarz): E_min <= dt */
            double E_min = (ax * ax) / I1 + (ay * ay) / I2 + (az * az) / I3;
            if (E_min > dt * 1.0000001) {
                row[j] = 0;
                continue;
            }

            /* 2. Sufficient condition (max metric coeff on [ti, tj]): straight line length <= dt */
            double m1 = (i2p1 > t_2p1[j]) ? i2p1 : t_2p1[j];
            double m2 = (i2p2 > t_2p2[j]) ? i2p2 : t_2p2[j];
            double m3 = (i2p3 > t_2p3[j]) ? i2p3 : t_2p3[j];
            double L_upper2 = m1 * ax * ax + m2 * ay * ay + m3 * az * az;
            if (L_upper2 <= dt * dt) {
                row[j] = 1;
                continue;
            }

            /* 3. Exact convex dual / null-geodesic MM iteration on light-cone shell */
            double f1[6], f2[6], f3[6];
            for (int g = 0; g < 6; ++g) {
                double tg = ti + GL_X[g] * dt;
                double wg = GL_W[g] * dt;
                f1[g] = pow(tg, e1) * wg;
                f2[g] = pow(tg, e2) * wg;
                f3[g] = pow(tg, e3) * wg;
            }

            double k1 = ax / I1;
            double k2 = ay / I2;
            double k3 = az / I3;
            double ksum = k1 + k2 + k3;
            if (ksum <= 0.0) {
                row[j] = 1;
                continue;
            }
            k1 /= ksum; k2 /= ksum; k3 /= ksum;

            int causal = 1;
            for (int it = 0; it < 12; ++it) {
                double k1sq = k1 * k1, k2sq = k2 * k2, k3sq = k3 * k3;
                double J1 = 0.0, J2 = 0.0, J3 = 0.0, F = 0.0;
                for (int g = 0; g < 6; ++g) {
                    /* f_m[g] = t_g^{-2p_m} * w_g, so w_g cancels in k_m^2 * f_m / sqrt(...) */
                    double s = k1sq * f1[g] + k2sq * f2[g] + k3sq * f3[g];
                    if (s > 0.0) {
                        double wg = GL_W[g] * dt;
                        double r = sqrt(s / wg); /* sqrt(sum k_m^2 t^{-2p_m}) */
                        double inv_r = 1.0 / r;
                        F += wg * r;
                        J1 += f1[g] * inv_r;
                        J2 += f2[g] * inv_r;
                        J3 += f3[g] * inv_r;
                    }
                }
                double dot = k1 * ax + k2 * ay + k3 * az;
                if (dot > F * (1.0 + 1e-10)) {
                    causal = 0;
                    break;
                }
                double nk1 = (J1 > 0.0) ? ax / J1 : 0.0;
                double nk2 = (J2 > 0.0) ? ay / J2 : 0.0;
                double nk3 = (J3 > 0.0) ? az / J3 : 0.0;
                double nks = nk1 + nk2 + nk3;
                if (nks <= 0.0) break;
                nk1 /= nks; nk2 /= nks; nk3 /= nks;
                double diff = fabs(nk1 - k1) + fabs(nk2 - k2) + fabs(nk3 - k3);
                k1 = nk1; k2 = nk2; k3 = nk3;
                if (diff < 1e-7) {
                    /* Final exact check */
                    double F2 = 0.0;
                    double a1sq = k1 * k1, a2sq = k2 * k2, a3sq = k3 * k3;
                    for (int g = 0; g < 6; ++g) {
                        double s = a1sq * f1[g] + a2sq * f2[g] + a3sq * f3[g];
                        if (s > 0.0) {
                            double wg = GL_W[g] * dt;
                            F2 += sqrt(s * wg);
                        }
                    }
                    double dot2 = k1 * ax + k2 * ay + k3 * az;
                    causal = (dot2 <= F2) ? 1 : 0;
                    break;
                }
            }
            row[j] = causal ? 1 : 0;
        }
    }

    free(t_q1); free(t_q2); free(t_q3);
    free(t_2p1); free(t_2p2); free(t_2p3);
}
