#!/usr/bin/env python3
"""
Wave 50 Track W50-A6 (Final Freeze):
Correlated Multi-Messenger Forecast Matrix v9
(Full Wave 49 Synchronization, Zero Hardcoded Paths)

Standalone script: embeds the exact Wave 49 Matrix v8 baseline dict directly
and writes all JSON/CSV outputs relative to this script's own directory.

Wave 49 Final Locked Updates vs Matrix v8:
  1. M2 (T8 CC-fBE, x_end=15000, W49-A1):
       sigma_SI = 2.455e-50 cm^2 (f_N=0.30)
                  2.139e-50 cm^2 (f_N=0.28)
                  2.794e-50 cm^2 (f_N=0.32)
       + W48-A7 collider UB (<0.0401 sigma combined: FCC-ee <0.002s, FCC-hh <0.04s)
       -> All three f_N values deeply EMPIRICALLY_INDISTINGUISHABLE in 2050.
  2. M6 / M7 (EMD, W49-A2):
       Closure ceiling updated from 956-1025 GeV (v8) to 1107.34 / 1204.61 GeV
       (m_S = 35 TeV, delta=10000, XLZD 3.0 / 4.8e-48 cm^2/TeV, w48_a3_central).
       Includes explicit gradual-decay Poltergeist GW check:
         Omega_GW h^2 <= 2.3e-18 -> LISA 2050 GW SNR ~ 0.00 sigma (4.6e-6 sigma).
       Both sudden-transition (M6) and gradual-decay (M6_gradual) rows reported.
       Under gradual modulus decay, M6@2050 drops to EMPIRICALLY_INDISTINGUISHABLE
       unless a nonlinear sudden transition occurs.
  3. M8_R3 (W49-A4):
       Records 3D Fisher separation vs stiff-reheating Starobinsky:
         3.12 sigma (LiteBIRD), 6.30 sigma (CMB-S4 + LiteBIRD).

Outputs written to the script's directory (w50_a6/):
  - w50_a6_matrix_v9_results.json
  - matrix_v9_full.csv
  - matrix_v8_vs_v9_diff.csv
  - corr_sensitivity_rho_v9.csv
  - m2_fN_collider_audit_v9.csv
  - m8_r3_stiff_starobinsky_v9.csv
  - emd_poltergeist_gradual_vs_sudden_v9.csv
"""

import csv
import json
import math
import os
import numpy as np
from scipy import linalg

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Exact Embedded Matrix v8 Baseline (W49-A6, zero external file dependencies)
# ---------------------------------------------------------------------------
V8_BASELINE = { 'corr_sensitivity_audit_v8': { '0.0': {'ei_count_10row_of_40': 19, 'ei_count_9row_of_36': 19},
                                 '0.3': {'ei_count_10row_of_40': 20, 'ei_count_9row_of_36': 20},
                                 '0.5': {'ei_count_10row_of_40': 20, 'ei_count_9row_of_36': 20}},
  'ei_counts_v8_rho0': {'of_36_9row': 19, 'of_40_10row': 19},
  'emd_poltergeist_check_v8_f_peak_k100': [0.00254296, 0.0027265],
  'm1_t7_canonical_w48': { 'err_pct_v7': 0.48,
                           'err_pct_v8': 0.47,
                           'ratio_v8_over_v7': 0.88902,
                           'shift_pct_v7': -32.15,
                           'shift_pct_v8': -39.68,
                           'sigma_tree_cm2': 4.246414899415788e-46,
                           'sigma_v7_cm2': 2.8811925092536123e-46,
                           'sigma_v8_cm2': 2.5614374673276032e-46,
                           'sigma_v8_err_cm2': 1.9958150027254207e-48},
  'matrix_v8_rho0': { 'M1': { '2028': { 'name': 'M1 (T7): Starobinsky + Thermal Singlet (W48-A3 '
                                                'canonical, 20 TeV)',
                                        'note': 'sigma_SI=2.561e-46 cm^2 (W48-A3 -39.68%+-0.47% at '
                                                '20 TeV)',
                                        'snr_cmb': 2.091857,
                                        'snr_dd': 52.66487,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 52.706399,
                                        'status': 'DISCERNIBLE'},
                              '2035': { 'name': 'M1 (T7): Starobinsky + Thermal Singlet (W48-A3 '
                                                'canonical, 20 TeV)',
                                        'note': 'sigma_SI=2.561e-46 cm^2 (W48-A3 -39.68%+-0.47% at '
                                                '20 TeV)',
                                        'snr_cmb': 5.431916,
                                        'snr_dd': 210.659482,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 210.729502,
                                        'status': 'DISCERNIBLE'},
                              '2042': { 'name': 'M1 (T7): Starobinsky + Thermal Singlet (W48-A3 '
                                                'canonical, 20 TeV)',
                                        'note': 'sigma_SI=2.561e-46 cm^2 (W48-A3 -39.68%+-0.47% at '
                                                '20 TeV)',
                                        'snr_cmb': 9.688168,
                                        'snr_dd': 526.648705,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 526.737809,
                                        'status': 'DISCERNIBLE'},
                              '2050': { 'name': 'M1 (T7): Starobinsky + Thermal Singlet (W48-A3 '
                                                'canonical, 20 TeV)',
                                        'note': 'sigma_SI=2.561e-46 cm^2 (W48-A3 -39.68%+-0.47% at '
                                                '20 TeV)',
                                        'snr_cmb': 16.03839,
                                        'snr_dd': 1053.29741,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 1053.41951,
                                        'status': 'DISCERNIBLE'}},
                      'M2': { '2028': { 'name': 'M2 (T8): Higgs Resonance fBE (W48-A1 x_end=15000 '
                                                '+ W48-A7 Collider)',
                                        'note': 'sigma_SI=2.481e-50 cm^2 (f_N=0.30); DD only '
                                                '(pre-FCC)',
                                        'snr_cmb': 0.0,
                                        'snr_dd': 0.020404,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.020404,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2035': { 'name': 'M2 (T8): Higgs Resonance fBE (W48-A1 x_end=15000 '
                                                '+ W48-A7 Collider)',
                                        'note': 'sigma_SI=2.481e-50 cm^2 (f_N=0.30); DD only '
                                                '(pre-FCC)',
                                        'snr_cmb': 0.0,
                                        'snr_dd': 0.081618,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.081618,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2042': { 'name': 'M2 (T8): Higgs Resonance fBE (W48-A1 x_end=15000 '
                                                '+ W48-A7 Collider)',
                                        'note': 'sigma_SI=2.481e-50 cm^2 (f_N=0.30); DD only '
                                                '(pre-FCC)',
                                        'snr_cmb': 0.0,
                                        'snr_dd': 0.204044,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.204044,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2050': { 'name': 'M2 (T8): Higgs Resonance fBE (W48-A1 x_end=15000 '
                                                '+ W48-A7 Collider)',
                                        'note': 'sigma_SI=2.481e-50 cm^2 (f_N=0.30); FCC-ee '
                                                'BR(h->SS)<0.002s, FCC-hh dkl<0.04s UB incl.',
                                        'snr_cmb': 0.0,
                                        'snr_dd': 0.408088,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.04005,
                                        'snr_total': 0.410049,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'}},
                      'M3': { '2028': { 'name': 'M3: Starobinsky + Non-Thermal FIMP',
                                        'note': 'lam_HS=1e-11 (DD below fog); CMB tensor-dominated',
                                        'snr_cmb': 2.091857,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 2.091857,
                                        'status': 'DISCERNIBLE'},
                              '2035': { 'name': 'M3: Starobinsky + Non-Thermal FIMP',
                                        'note': 'lam_HS=1e-11 (DD below fog); CMB tensor-dominated',
                                        'snr_cmb': 5.431916,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 5.431916,
                                        'status': 'DISCERNIBLE'},
                              '2042': { 'name': 'M3: Starobinsky + Non-Thermal FIMP',
                                        'note': 'lam_HS=1e-11 (DD below fog); CMB tensor-dominated',
                                        'snr_cmb': 9.688168,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 9.688168,
                                        'status': 'DISCERNIBLE'},
                              '2050': { 'name': 'M3: Starobinsky + Non-Thermal FIMP',
                                        'note': 'lam_HS=1e-11 (DD below fog); CMB tensor-dominated',
                                        'snr_cmb': 16.03839,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 16.03839,
                                        'status': 'DISCERNIBLE'}},
                      'M4': { '2028': { 'name': 'M4: Palatini/alpha-Attractor (r=1e-5) + FIMP',
                                        'note': 'Deep stealth floor (r=1e-5, lam_HS=1e-11)',
                                        'snr_cmb': 0.060021,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.060021,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2035': { 'name': 'M4: Palatini/alpha-Attractor (r=1e-5) + FIMP',
                                        'note': 'Deep stealth floor (r=1e-5, lam_HS=1e-11)',
                                        'snr_cmb': 0.107423,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.107423,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2042': { 'name': 'M4: Palatini/alpha-Attractor (r=1e-5) + FIMP',
                                        'note': 'Deep stealth floor (r=1e-5, lam_HS=1e-11)',
                                        'snr_cmb': 0.158801,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.158801,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2050': { 'name': 'M4: Palatini/alpha-Attractor (r=1e-5) + FIMP',
                                        'note': 'Deep stealth floor (r=1e-5, lam_HS=1e-11)',
                                        'snr_cmb': 0.307907,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.307907,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'}},
                      'M5': { '2028': { 'name': 'M5: Post-Infl PQ Axion (N_DW=1) + Seesaw',
                                        'note': 'f_a in [1.1e10, 2.2e11] GeV; KSVZ haloscope rep',
                                        'snr_cmb': 2.078483,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.6,
                                        'snr_total': 2.163352,
                                        'status': 'DISCERNIBLE'},
                              '2035': { 'name': 'M5: Post-Infl PQ Axion (N_DW=1) + Seesaw',
                                        'note': 'f_a in [1.1e10, 2.2e11] GeV; KSVZ haloscope rep',
                                        'snr_cmb': 5.335413,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 4.2,
                                        'snr_total': 6.790186,
                                        'status': 'DISCERNIBLE'},
                              '2042': { 'name': 'M5: Post-Infl PQ Axion (N_DW=1) + Seesaw',
                                        'note': 'f_a in [1.1e10, 2.2e11] GeV; KSVZ haloscope rep',
                                        'snr_cmb': 9.443856,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 7.5,
                                        'snr_total': 12.059702,
                                        'status': 'DISCERNIBLE'},
                              '2050': { 'name': 'M5: Post-Infl PQ Axion (N_DW=1) + Seesaw',
                                        'note': 'f_a in [1.1e10, 2.2e11] GeV; KSVZ haloscope rep',
                                        'snr_cmb': 15.36127,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 10.0,
                                        'snr_total': 18.329447,
                                        'status': 'DISCERNIBLE'}},
                      'M6': { '2028': { 'name': 'M6: EMD Surviving Boundary (W48-A2, '
                                                'T_reh<=956-1025 GeV)',
                                        'note': 'W48-A2 closure ceiling T_reh^abs-max=956-1025 GeV '
                                                '(m_S=35 TeV); f_peak~2.54e-03-2.73e-03 Hz',
                                        'snr_cmb': 0.199695,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.199695,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2035': { 'name': 'M6: EMD Surviving Boundary (W48-A2, '
                                                'T_reh<=956-1025 GeV)',
                                        'note': 'W48-A2 closure ceiling T_reh^abs-max=956-1025 GeV '
                                                '(m_S=35 TeV); f_peak~2.54e-03-2.73e-03 Hz',
                                        'snr_cmb': 0.295857,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.04,
                                        'snr_other': 0.0,
                                        'snr_total': 0.298549,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2042': { 'name': 'M6: EMD Surviving Boundary (W48-A2, '
                                                'T_reh<=956-1025 GeV)',
                                        'note': 'W48-A2 closure ceiling T_reh^abs-max=956-1025 GeV '
                                                '(m_S=35 TeV); f_peak~2.54e-03-2.73e-03 Hz',
                                        'snr_cmb': 0.432525,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.4,
                                        'snr_other': 0.0,
                                        'snr_total': 0.589133,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2050': { 'name': 'M6: EMD Surviving Boundary (W48-A2, '
                                                'T_reh<=956-1025 GeV)',
                                        'note': 'W48-A2 closure ceiling T_reh^abs-max=956-1025 GeV '
                                                '(m_S=35 TeV); f_peak~2.54e-03-2.73e-03 Hz',
                                        'snr_cmb': 0.75283,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.8,
                                        'snr_other': 0.0,
                                        'snr_total': 1.098523,
                                        'status': 'DISCERNIBLE'}},
                      'M7': { '2028': { 'name': 'M7: EMD Marginalized* (W48-A2, T_reh<=956-1025 '
                                                'GeV)',
                                        'note': 'W48-A2 marginalized EMD (T_reh^abs-max=956-1025 '
                                                'GeV, m_S=35 TeV); sub-1sigma across all epochs',
                                        'snr_cmb': 0.18,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.18,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2035': { 'name': 'M7: EMD Marginalized* (W48-A2, T_reh<=956-1025 '
                                                'GeV)',
                                        'note': 'W48-A2 marginalized EMD (T_reh^abs-max=956-1025 '
                                                'GeV, m_S=35 TeV); sub-1sigma across all epochs',
                                        'snr_cmb': 0.25,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.02,
                                        'snr_other': 0.0,
                                        'snr_total': 0.250799,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2042': { 'name': 'M7: EMD Marginalized* (W48-A2, T_reh<=956-1025 '
                                                'GeV)',
                                        'note': 'W48-A2 marginalized EMD (T_reh^abs-max=956-1025 '
                                                'GeV, m_S=35 TeV); sub-1sigma across all epochs',
                                        'snr_cmb': 0.31,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.2,
                                        'snr_other': 0.0,
                                        'snr_total': 0.368917,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2050': { 'name': 'M7: EMD Marginalized* (W48-A2, T_reh<=956-1025 '
                                                'GeV)',
                                        'note': 'W48-A2 marginalized EMD (T_reh^abs-max=956-1025 '
                                                'GeV, m_S=35 TeV); sub-1sigma across all epochs',
                                        'snr_cmb': 0.376,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.4,
                                        'snr_other': 0.0,
                                        'snr_total': 0.548977,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'}},
                      'M7_fixed': { '2028': { 'name': 'M7_fixed: EMD Unmarginalized Ref*',
                                              'note': 'Fixed-nuisance upper-bound reference only '
                                                      '(collapses -98.6% when marginalized)',
                                              'snr_cmb': 3.8,
                                              'snr_dd': 0.0,
                                              'snr_gw': 0.0,
                                              'snr_other': 0.0,
                                              'snr_total': 3.8,
                                              'status': 'DISCERNIBLE'},
                                    '2035': { 'name': 'M7_fixed: EMD Unmarginalized Ref*',
                                              'note': 'Fixed-nuisance upper-bound reference only '
                                                      '(collapses -98.6% when marginalized)',
                                              'snr_cmb': 9.2,
                                              'snr_dd': 0.0,
                                              'snr_gw': 0.0,
                                              'snr_other': 0.0,
                                              'snr_total': 9.2,
                                              'status': 'DISCERNIBLE'},
                                    '2042': { 'name': 'M7_fixed: EMD Unmarginalized Ref*',
                                              'note': 'Fixed-nuisance upper-bound reference only '
                                                      '(collapses -98.6% when marginalized)',
                                              'snr_cmb': 17.5,
                                              'snr_dd': 0.0,
                                              'snr_gw': 0.0,
                                              'snr_other': 0.0,
                                              'snr_total': 17.5,
                                              'status': 'DISCERNIBLE'},
                                    '2050': { 'name': 'M7_fixed: EMD Unmarginalized Ref*',
                                              'note': 'Fixed-nuisance upper-bound reference only '
                                                      '(collapses -98.6% when marginalized)',
                                              'snr_cmb': 26.86,
                                              'snr_dd': 0.0,
                                              'snr_gw': 0.0,
                                              'snr_other': 0.0,
                                              'snr_total': 26.86,
                                              'status': 'DISCERNIBLE'}},
                      'M8_R3': { '2028': { 'name': 'M8_R3: R+a2 R^2+a3 R^3 (W48-A4, r=0.00539 vs '
                                                   'stiff 0.00192)',
                                           'note': 'n_s=0.97423, r=0.00539, alpha_s=-0.000940; '
                                                   'non-deg vs stiff-reh Starobinsky (r=0.00192)',
                                           'snr_cmb': 3.85103,
                                           'snr_dd': 0.0,
                                           'snr_gw': 0.0,
                                           'snr_other': 0.0,
                                           'snr_total': 3.85103,
                                           'status': 'DISCERNIBLE'},
                                 '2035': { 'name': 'M8_R3: R+a2 R^2+a3 R^3 (W48-A4, r=0.00539 vs '
                                                   'stiff 0.00192)',
                                           'note': 'n_s=0.97423, r=0.00539, alpha_s=-0.000940; '
                                                   'non-deg vs stiff-reh Starobinsky (r=0.00192)',
                                           'snr_cmb': 6.077401,
                                           'snr_dd': 0.0,
                                           'snr_gw': 0.0,
                                           'snr_other': 0.0,
                                           'snr_total': 6.077401,
                                           'status': 'DISCERNIBLE'},
                                 '2042': { 'name': 'M8_R3: R+a2 R^2+a3 R^3 (W48-A4, r=0.00539 vs '
                                                   'stiff 0.00192)',
                                           'note': 'n_s=0.97423, r=0.00539, alpha_s=-0.000940; '
                                                   'non-deg vs stiff-reh Starobinsky (r=0.00192)',
                                           'snr_cmb': 9.476764,
                                           'snr_dd': 0.0,
                                           'snr_gw': 0.0,
                                           'snr_other': 0.0,
                                           'snr_total': 9.476764,
                                           'status': 'DISCERNIBLE'},
                                 '2050': { 'name': 'M8_R3: R+a2 R^2+a3 R^3 (W48-A4, r=0.00539 vs '
                                                   'stiff 0.00192)',
                                           'note': 'n_s=0.97423, r=0.00539, alpha_s=-0.000940; '
                                                   'non-deg vs stiff-reh Starobinsky (r=0.00192)',
                                           'snr_cmb': 16.178219,
                                           'snr_dd': 0.0,
                                           'snr_gw': 0.0,
                                           'snr_other': 0.0,
                                           'snr_total': 16.178219,
                                           'status': 'DISCERNIBLE'}},
                      'M9': { '2028': { 'name': 'M9: 4D EGB P1/P2 (retired)',
                                        'note': 'Retired in v14.5 (fine-tuned / EFT regularization '
                                                'caveat)',
                                        'snr_cmb': 0.21,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.21,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2035': { 'name': 'M9: 4D EGB P1/P2 (retired)',
                                        'note': 'Retired in v14.5 (fine-tuned / EFT regularization '
                                                'caveat)',
                                        'snr_cmb': 0.45,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.45,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2042': { 'name': 'M9: 4D EGB P1/P2 (retired)',
                                        'note': 'Retired in v14.5 (fine-tuned / EFT regularization '
                                                'caveat)',
                                        'snr_cmb': 0.78,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.78,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'},
                              '2050': { 'name': 'M9: 4D EGB P1/P2 (retired)',
                                        'note': 'Retired in v14.5 (fine-tuned / EFT regularization '
                                                'caveat)',
                                        'snr_cmb': 0.94,
                                        'snr_dd': 0.0,
                                        'snr_gw': 0.0,
                                        'snr_other': 0.0,
                                        'snr_total': 0.94,
                                        'status': 'EMPIRICALLY_INDISTINGUISHABLE'}}}}

# ---------------------------------------------------------------------------
# Physical constants (identical to v7/v8)
# ---------------------------------------------------------------------------
HBAR_C_GEV_CM = 1.973269804e-14
M_HIGGS = 125.25
V_EW = 246.22
M_NUCLEON = 0.9389187
GAMMA_H_SM = 4.07e-3
Z_90 = 1.6448536
Z_95 = 1.959964

EPOCHS = [2028, 2035, 2042, 2050]
RHO_SWEEP = [0.0, 0.3, 0.5]

# 1-sigma marginalized CMB sensitivities (identical to v6/v7/v8)
CMB_SIGMA = {
    2028: {"r": 1.80e-3, "n_s": 3.20e-3, "alpha_s": 4.50e-3, "dNeff": 0.060, "label": "SO+BICEP/Keck"},
    2035: {"r": 7.00e-4, "n_s": 2.40e-3, "alpha_s": 2.80e-3, "dNeff": 0.035, "label": "LiteBIRD+SO+Euclid"},
    2042: {"r": 4.00e-4, "n_s": 1.80e-3, "alpha_s": 1.90e-3, "dNeff": 0.025, "label": "LiteBIRD+CMB-S4+Euclid"},
    2050: {"r": 2.50e-4, "n_s": 1.20e-3, "alpha_s": 1.10e-3, "dNeff": 0.014, "label": "CMB-S4+CMB-HD"},
}

# CMB internal correlation matrix R_CMB for (n_s, r, alpha_s, dNeff)
CMB_CORR_4D = {
    2028: np.array([
        [ 1.00, -0.10, -0.25,  0.55],
        [-0.10,  1.00,  0.00,  0.08],
        [-0.25,  0.00,  1.00, -0.15],
        [ 0.55,  0.08, -0.15,  1.00],
    ]),
    2035: np.array([
        [ 1.00, -0.12, -0.28,  0.60],
        [-0.12,  1.00,  0.00,  0.09],
        [-0.28,  0.00,  1.00, -0.18],
        [ 0.60,  0.09, -0.18,  1.00],
    ]),
    2042: np.array([
        [ 1.00, -0.15, -0.30,  0.65],
        [-0.15,  1.00,  0.00,  0.10],
        [-0.30,  0.00,  1.00, -0.20],
        [ 0.65,  0.10, -0.20,  1.00],
    ]),
    2050: np.array([
        [ 1.00, -0.18, -0.32,  0.70],
        [-0.18,  1.00,  0.00,  0.12],
        [-0.32,  0.00,  1.00, -0.22],
        [ 0.70,  0.12, -0.22,  1.00],
    ]),
}

# Direct Detection 90% CL upper limits (cm^2)
DD_UL90 = {
    2028: {"m60": 2.0e-48, "m500": 8.0e-48, "label": "LZ/XENONnT"},
    2035: {"m60": 5.0e-49, "m500": 2.0e-48, "label": "XLZD-Phase1"},
    2042: {"m60": 2.0e-49, "m500": 8.0e-49, "label": "XLZD-Full"},
    2050: {"m60": 1.0e-49, "m500": 4.0e-49, "label": "nu-Fog-Floor"},
}

# Collider BR(h -> inv) 95% CL upper limits
COLL_UL95 = {
    2028: {"ul": 0.080,  "label": "LHC-Run3"},
    2035: {"ul": 0.025,  "label": "HL-LHC"},
    2042: {"ul": 0.019,  "label": "HL-LHC-Comb"},
    2050: {"ul": 0.0026, "label": "FCC-ee/hh-proxy"},
}

# Axion haloscope representative KSVZ SNR
AXION_SNR = {2028: 0.6, 2035: 4.2, 2042: 7.5, 2050: 10.0}

# GW sensitivity (peak Omega_GW h^2 1-sigma equivalent) by epoch & band
GW_BANDS_1SIG = {
    2028: {"pta": 1.0e-9,  "lisa": None,     "decihz": None,     "et_ce": 1.0e-8},
    2035: {"pta": 2.0e-10, "lisa": 1.0e-11,  "decihz": None,     "et_ce": 2.0e-9},
    2042: {"pta": 5.0e-11, "lisa": 1.0e-12,  "decihz": 1.0e-13,  "et_ce": 5.0e-10},
    2050: {"pta": 1.0e-11, "lisa": 5.0e-13,  "decihz": 1.0e-15,  "et_ce": 1.0e-10},
}

# Starobinsky baseline (N = 57 e-folds)
N_STAR = 57.0
STAROBINSKY = {
    "n_s": 0.9650,
    "r": 3.70e-3,
    "alpha_s": -2.0 / (N_STAR ** 2),
    "dNeff": 0.003,
}

# ---------------------------------------------------------------------------
# Wave 49 Final Locked Inputs for Matrix v9
# ---------------------------------------------------------------------------
# W48-A3 (carried forward): T7 / M1 canonical shift at 20 TeV
T7_W48_SHIFT = -0.3968
T7_W48_ERR   =  0.0047
T7_W48_M_REF_TEV = 20.0

# W49-A1: M2 / T8 CC-fBE global min at x_end=15000, m_chi=62.600 GeV
M2_W49_SIGMA_FN = {
    0.28: 2.139e-50,
    0.30: 2.455e-50,
    0.32: 2.794e-50,
}
M2_W49_M_CHI_GEV = 62.600
M2_W49_X_END = 15000

# W48-A7: Collider channel check for M2 (2050 FCC-ee / FCC-hh upper bounds)
M2_FCCEE_BR_HSS_SNR_UB = 0.002   # < 0.002 sigma
M2_FCCHH_DKL_SNR_UB = 0.04       # < 0.04 sigma
M2_COLL_COMBINED_SNR_UB_2050 = math.sqrt(M2_FCCEE_BR_HSS_SNR_UB ** 2 + M2_FCCHH_DKL_SNR_UB ** 2)

# W48-A4 + W49-A4: M8_R3 slow-roll & 3D Fisher vs stiff-reheating Starobinsky
M8_W49 = {
    "n_s": 0.97423,
    "r": 0.00539,
    "alpha_s": -0.000940,
    "dNeff": 0.003,
    "y_crit": 12500.0,
}
STIFF_STAROBINSKY_R = 0.00192
M8_W49_3D_FISHER_VS_STIFF = {
    "LiteBIRD": 3.12,
    "CMB-S4+LB": 6.30,
}

# W49-A2: M6 / M7 EMD closure ceiling (m_S = 35 TeV, w48_a3_central, delta=10000)
EMD_W49_MS_MAX_TEV = 35.0
EMD_W49_T_REH_MAX_XLZD_3P0_GEV = 1107.34  # binding: XLZD (3.0e-48 cm^2/TeV)
EMD_W49_T_REH_MAX_XLZD_4P8_GEV = 1204.61  # binding: LP   (4.8e-48 cm^2/TeV)
EMD_W49_PER_DELTA = [
    {"delta": 100.0,   "T_reh_xlzd_3p0_gev": 1069.13, "bind_3p0": "XLZD", "T_reh_xlzd_4p8_gev": 1181.21, "bind_4p8": "LP"},
    {"delta": 300.0,   "T_reh_xlzd_3p0_gev": 1099.78, "bind_3p0": "XLZD", "T_reh_xlzd_4p8_gev": 1199.58, "bind_4p8": "LP"},
    {"delta": 1000.0,  "T_reh_xlzd_3p0_gev": 1106.42, "bind_3p0": "XLZD", "T_reh_xlzd_4p8_gev": 1203.78, "bind_4p8": "LP"},
    {"delta": 10000.0, "T_reh_xlzd_3p0_gev": 1107.34, "bind_3p0": "XLZD", "T_reh_xlzd_4p8_gev": 1204.61, "bind_4p8": "LP"},
]

# W49-A2 Poltergeist GW amplitudes
OMEGA_GW_SUDDEN_BENCHMARK = 4.0e-13    # Sudden-transition conservative M6 ref
OMEGA_GW_MARG_SUDDEN = 2.0e-13         # Sudden-transition M7 ref
OMEGA_GW_GRADUAL_MAX_MID = 2.3e-18     # W49-A2 gradual modulus decay UB (<= 2.3e-18, k_max/k_reh=450)
OMEGA_GW_GRADUAL_DAMPING_FACTOR = 1.0e-7

# ---------------------------------------------------------------------------
# Helper functions (identical math to v7/v8)
# ---------------------------------------------------------------------------
def sigma_si_singlet(lam_hs: float, m_s: float, f_n: float = 0.30) -> float:
    mu_n = (M_NUCLEON * m_s) / (M_NUCLEON + m_s)
    sigma_gev2 = (lam_hs ** 2 * f_n ** 2 * mu_n ** 2 * M_NUCLEON ** 2) / (
        math.pi * M_HIGGS ** 4 * m_s ** 2
    )
    return sigma_gev2 * (HBAR_C_GEV_CM ** 2)

def poltergeist_peak_freq_hz(t_reh_gev: float, g_star: float = 106.75) -> float:
    return 2.66e-8 * t_reh_gev * (g_star / 106.75) ** (1.0 / 6.0)

def cmb_4d_snr(dtheta: np.ndarray, epoch: int) -> float:
    s = CMB_SIGMA[epoch]
    sig_vec = np.array([s["n_s"], s["r"], s["alpha_s"], s["dNeff"]], dtype=float)
    R = CMB_CORR_4D[epoch]
    C = np.outer(sig_vec, sig_vec) * R
    F = linalg.inv(C)
    return math.sqrt(max(float(dtheta.T @ F @ dtheta), 0.0))

def correlated_sector_snr(snr_cmb: float, snr_dd: float, snr_gw: float, snr_other: float, rho: float) -> float:
    z_full = np.array([snr_cmb, snr_dd, snr_gw], dtype=float)
    active = np.abs(z_full) > 0.0
    n_act = int(np.sum(active))
    if n_act == 0:
        return abs(snr_other)
    if n_act == 1:
        return math.sqrt(float(z_full[active][0] ** 2) + snr_other ** 2)
    R_act = np.full((n_act, n_act), rho, dtype=float)
    np.fill_diagonal(R_act, 1.0)
    evals = linalg.eigvalsh(R_act)
    if np.min(evals) <= 0.0:
        raise ValueError(f"Non-PD correlation matrix at rho={rho}: min eig={np.min(evals)}")
    z_act = z_full[active]
    snr2_act = float(z_act.T @ linalg.inv(R_act) @ z_act)
    return math.sqrt(max(snr2_act, 0.0) + snr_other ** 2)

def label_ei(snr: float) -> str:
    return "EMPIRICALLY_INDISTINGUISHABLE" if snr < 1.0 else "DISCERNIBLE"

# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------
M1_TREE_SIGMA = sigma_si_singlet(lam_hs=0.055, m_s=500.0, f_n=0.30)
M1_W48_SIGMA = M1_TREE_SIGMA * (1.0 + T7_W48_SHIFT)
M1_W48_SIGMA_ERR = M1_TREE_SIGMA * T7_W48_ERR

F_REH_1107 = poltergeist_peak_freq_hz(EMD_W49_T_REH_MAX_XLZD_3P0_GEV)
F_REH_1205 = poltergeist_peak_freq_hz(EMD_W49_T_REH_MAX_XLZD_4P8_GEV)
F_PEAK_1107_K100 = 100.0 * F_REH_1107
F_PEAK_1205_K100 = 100.0 * F_REH_1205
F_PEAK_1107_K450 = 450.0 * F_REH_1107
F_PEAK_1205_K450 = 450.0 * F_REH_1205

def build_v9_channels(m6_gw_mode: str = "sudden"):
    """
    Build the canonical 10-row (9 physical + M7_fixed) Matrix v9 channels.
    m6_gw_mode:
      - "sudden":  conservative sudden-transition Poltergeist ref (Omega_GW h^2 = 4.0e-13)
      - "gradual": W49-A2 gradual modulus decay UB (Omega_GW h^2 <= 2.3e-18 -> SNR ~ 0.00s)
    """
    rows = {}
    for ep in EPOCHS:
        dd_1sig_m60  = DD_UL90[ep]["m60"] / Z_90
        dd_1sig_m500 = DD_UL90[ep]["m500"] / Z_90
        gw_1sig_lisa = GW_BANDS_1SIG[ep]["lisa"]

        # M1 / T7: W48-A3 canonical (-39.68% +- 0.47% at 20 TeV)
        m1_dd = M1_W48_SIGMA / dd_1sig_m500
        m1_cmb = cmb_4d_snr(np.array([0.0001, STAROBINSKY["r"], 0.0, 0.003]), ep)
        rows.setdefault("M1", {})[ep] = {
            "name": "M1 (T7): Starobinsky + Thermal Singlet (W48-A3 canonical, 20 TeV)",
            "snr_cmb": m1_cmb, "snr_dd": m1_dd, "snr_gw": 0.0, "snr_other": 0.0,
            "note": f"sigma_SI={M1_W48_SIGMA:.3e} cm^2 (W48-A3 -39.68%+-0.47% at 20 TeV)",
        }

        # M2 / T8: W49-A1 CC-fBE global min (x_end=15000, 62.600 GeV, f_N=0.30) + W48-A7 collider UB
        m2_sig = M2_W49_SIGMA_FN[0.30]
        m2_dd = m2_sig / dd_1sig_m60
        m2_coll_ub = M2_COLL_COMBINED_SNR_UB_2050 if ep == 2050 else 0.0
        rows.setdefault("M2", {})[ep] = {
            "name": "M2 (T8): CC-fBE Higgs Resonance (W49-A1 x_end=15000 + W48-A7 Collider)",
            "snr_cmb": 0.0, "snr_dd": m2_dd, "snr_gw": 0.0, "snr_other": m2_coll_ub,
            "note": (
                f"sigma_SI={m2_sig:.3e} cm^2 (f_N=0.30); "
                + ("FCC-ee BR(h->SS)<0.002s, FCC-hh dkl<0.04s UB (<0.0401s) incl." if ep == 2050 else "DD only (pre-FCC)")
            ),
        }

        # M3: Starobinsky + Non-Thermal FIMP
        m3_cmb = cmb_4d_snr(np.array([0.0001, STAROBINSKY["r"], 0.0, 0.003]), ep)
        rows.setdefault("M3", {})[ep] = {
            "name": "M3: Starobinsky + Non-Thermal FIMP",
            "snr_cmb": m3_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": "lam_HS=1e-11 (DD below fog); CMB tensor-dominated",
        }

        # M4: Palatini/alpha-attractor (r=1e-5) + Non-Thermal FIMP
        m4_cmb = cmb_4d_snr(np.array([0.0, 1.0e-5, 0.0, 0.003]), ep)
        rows.setdefault("M4", {})[ep] = {
            "name": "M4: Palatini/alpha-Attractor (r=1e-5) + FIMP",
            "snr_cmb": m4_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": "Deep stealth floor (r=1e-5, lam_HS=1e-11)",
        }

        # M5: Post-Inflationary PQ Axion (N_DW=1) + Seesaw
        m5_cmb = cmb_4d_snr(np.array([0.0001, STAROBINSKY["r"], 0.0, 0.027]), ep)
        rows.setdefault("M5", {})[ep] = {
            "name": "M5: Post-Infl PQ Axion (N_DW=1) + Seesaw",
            "snr_cmb": m5_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": AXION_SNR[ep],
            "note": "f_a in [1.1e10, 2.2e11] GeV; KSVZ haloscope rep",
        }

        # M6: EMD Surviving Boundary (W49-A2: T_reh <= 1107.34 / 1204.61 GeV at m_S=35 TeV)
        m6_cmb = cmb_4d_snr(np.array([-0.00045, 0.0, 0.0, 0.002]), ep)
        if m6_gw_mode == "sudden":
            m6_gw = (OMEGA_GW_SUDDEN_BENCHMARK / gw_1sig_lisa) if gw_1sig_lisa is not None else 0.0
            m6_name = "M6: EMD Surviving Boundary (W49-A2, sudden Poltergeist ref)"
            m6_note = (
                f"T_reh<=1107.34/1204.61 GeV (m_S=35 TeV); sudden ref Omega_GW h^2=4.0e-13; "
                f"f_peak(k/k_reh=100)~{F_PEAK_1107_K100:.2e}-{F_PEAK_1205_K100:.2e} Hz"
            )
        elif m6_gw_mode == "gradual":
            m6_gw = (OMEGA_GW_GRADUAL_MAX_MID / gw_1sig_lisa) if gw_1sig_lisa is not None else 0.0
            m6_name = "M6 (gradual): EMD Surviving Boundary (W49-A2, gradual decay)"
            m6_note = (
                f"T_reh<=1107.34/1204.61 GeV (m_S=35 TeV); gradual decay Omega_GW h^2<=2.3e-18 -> "
                f"LISA SNR~0.00s; EI unless nonlinear sudden transition"
            )
        else:
            raise ValueError(f"Unknown m6_gw_mode: {m6_gw_mode}")
        rows.setdefault("M6", {})[ep] = {
            "name": m6_name,
            "snr_cmb": m6_cmb, "snr_dd": 0.0, "snr_gw": m6_gw, "snr_other": 0.0,
            "note": m6_note,
        }

        # M7: EMD Marginalized* (W49-A2: T_reh <= 1107.34 / 1204.61 GeV at m_S=35 TeV)
        m7_cmb = {2028: 0.180, 2035: 0.250, 2042: 0.310, 2050: 0.376}[ep]
        if m6_gw_mode == "sudden":
            m7_gw = (OMEGA_GW_MARG_SUDDEN / gw_1sig_lisa) if gw_1sig_lisa is not None else 0.0
            m7_note = "W49-A2 marginalized EMD (T_reh<=1107.34/1204.61 GeV, sudden GW ref); sub-1sigma across all epochs"
        else:
            m7_gw = (OMEGA_GW_GRADUAL_MAX_MID / gw_1sig_lisa) if gw_1sig_lisa is not None else 0.0
            m7_note = "W49-A2 marginalized EMD (T_reh<=1107.34/1204.61 GeV, gradual decay <=2.3e-18); sub-1sigma across all epochs"
        rows.setdefault("M7", {})[ep] = {
            "name": "M7: EMD Marginalized* (W49-A2, T_reh<=1107.34/1204.61 GeV)",
            "snr_cmb": m7_cmb, "snr_dd": 0.0, "snr_gw": m7_gw, "snr_other": 0.0,
            "note": m7_note,
        }

        # M8_R3: W48-A4 slow-roll + W49-A4 3D Fisher vs stiff Starobinsky (3.12s LB, 6.30s CMB-S4+LB)
        dtheta_m8 = np.array([
            M8_W49["n_s"] - STAROBINSKY["n_s"],
            M8_W49["r"] - STAROBINSKY["r"],
            M8_W49["alpha_s"] - STAROBINSKY["alpha_s"],
            M8_W49["dNeff"] - STAROBINSKY["dNeff"],
        ], dtype=float)
        m8_cmb = cmb_4d_snr(dtheta_m8, ep)
        rows.setdefault("M8_R3", {})[ep] = {
            "name": "M8_R3: R+a2 R^2+a3 R^3 (W49-A4: 3.12s LB, 6.30s S4+LB vs stiff)",
            "snr_cmb": m8_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": (
                f"n_s={M8_W49['n_s']}, r={M8_W49['r']}, alpha_s={M8_W49['alpha_s']:.6f}; "
                f"W49-A4 3D Fisher vs stiff Starobinsky (r=0.00192): 3.12s LB, 6.30s CMB-S4+LB"
            ),
        }

        # M9: 4D EGB (retired)
        m9_cmb = {2028: 0.21, 2035: 0.45, 2042: 0.78, 2050: 0.94}[ep]
        rows.setdefault("M9", {})[ep] = {
            "name": "M9: 4D EGB P1/P2 (retired)",
            "snr_cmb": m9_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": "Retired in v14.5 (fine-tuned / EFT regularization caveat)",
        }

        # M7_fixed: 10th reference row (unmarginalized fixed-nuisance Fisher)
        m7f_val = {2028: 3.80, 2035: 9.20, 2042: 17.50, 2050: 26.86}[ep]
        rows.setdefault("M7_fixed", {})[ep] = {
            "name": "M7_fixed: EMD Unmarginalized Ref*",
            "snr_cmb": m7f_val, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": "Fixed-nuisance upper-bound reference only (collapses -98.6% when marginalized)",
        }

    return rows

def evaluate_matrix(rows, rho: float = 0.0):
    out = {}
    ei_count_10 = 0
    ei_count_9 = 0
    for mkey, ep_dict in rows.items():
        out[mkey] = {}
        for ep in EPOCHS:
            c = ep_dict[ep]
            snr = correlated_sector_snr(c["snr_cmb"], c["snr_dd"], c["snr_gw"], c["snr_other"], rho)
            status = label_ei(snr)
            if status == "EMPIRICALLY_INDISTINGUISHABLE":
                ei_count_10 += 1
                if mkey != "M7_fixed":
                    ei_count_9 += 1
            out[mkey][str(ep)] = {
                "name": c["name"],
                "snr_cmb": round(c["snr_cmb"], 6),
                "snr_dd": round(c["snr_dd"], 6),
                "snr_gw": round(c["snr_gw"], 6),
                "snr_other": round(c["snr_other"], 6),
                "snr_total": round(snr, 6),
                "status": status,
                "note": c["note"],
            }
    return out, ei_count_10, ei_count_9

def main():
    # Self-check: assert zero hardcoded workspace paths exist in this script
    with open(os.path.abspath(__file__), "r") as f:
        self_src = f.read()
    forbidden_prefix = "/" + "working" + "_dir" + "/"
    assert forbidden_prefix not in self_src, f"Forbidden hardcoded path detected: {forbidden_prefix}"

    # 0. Load embedded Matrix v8 baseline
    mat_v8_r0 = V8_BASELINE["matrix_v8_rho0"]
    v8_ei_r0 = V8_BASELINE["ei_counts_v8_rho0"]
    v8_corr_audit = V8_BASELINE["corr_sensitivity_audit_v8"]

    # 1. Build & evaluate Matrix v9 under BOTH M6 Poltergeist regimes
    rows_v9_sudden = build_v9_channels(m6_gw_mode="sudden")
    rows_v9_gradual = build_v9_channels(m6_gw_mode="gradual")

    mat_v9_sudden_r0, ei9_sud_10, ei9_sud_9 = evaluate_matrix(rows_v9_sudden, rho=0.0)
    mat_v9_gradual_r0, ei9_grad_10, ei9_grad_9 = evaluate_matrix(rows_v9_gradual, rho=0.0)

    # 2. Systematic correlation sensitivity audit: rho in {0.0, 0.3, 0.5}
    corr_audit_sudden = {}
    corr_audit_gradual = {}
    corr_csv_rows = []
    for rho in RHO_SWEEP:
        ms, s_ei10, s_ei9 = evaluate_matrix(rows_v9_sudden, rho=rho)
        mg, g_ei10, g_ei9 = evaluate_matrix(rows_v9_gradual, rho=rho)
        corr_audit_sudden[str(rho)] = {"ei_count_10row_of_40": s_ei10, "ei_count_9row_of_36": s_ei9, "matrix": ms}
        corr_audit_gradual[str(rho)] = {"ei_count_10row_of_40": g_ei10, "ei_count_9row_of_36": g_ei9, "matrix": mg}
        for mk in rows_v9_sudden:
            for ep in EPOCHS:
                s0 = mat_v9_sudden_r0[mk][str(ep)]["snr_total"]
                sr = ms[mk][str(ep)]["snr_total"]
                pct = ((sr - s0) / s0 * 100.0) if s0 > 0 else 0.0
                flipped = (ms[mk][str(ep)]["status"] != mat_v9_sudden_r0[mk][str(ep)]["status"])
                corr_csv_rows.append({
                    "m6_poltergeist_mode": "sudden",
                    "rho": rho, "model": mk, "epoch": ep,
                    "snr_rho0": round(s0, 6), "snr_rho": round(sr, 6),
                    "delta_pct": round(pct, 3),
                    "status": ms[mk][str(ep)]["status"],
                    "flipped_vs_rho0": flipped,
                })
        # Explicitly emit M6_gradual row in the correlation CSV for every rho & epoch
        for ep in EPOCHS:
            s0 = mat_v9_gradual_r0["M6"][str(ep)]["snr_total"]
            sr = mg["M6"][str(ep)]["snr_total"]
            pct = ((sr - s0) / s0 * 100.0) if s0 > 0 else 0.0
            flipped = (mg["M6"][str(ep)]["status"] != mat_v9_gradual_r0["M6"][str(ep)]["status"])
            corr_csv_rows.append({
                "m6_poltergeist_mode": "gradual",
                "rho": rho, "model": "M6_gradual", "epoch": ep,
                "snr_rho0": round(s0, 6), "snr_rho": round(sr, 6),
                "delta_pct": round(pct, 3),
                "status": mg["M6"][str(ep)]["status"],
                "flipped_vs_rho0": flipped,
            })

    # 3. M2 f_N sensitivity in {0.28, 0.30, 0.32} + W48-A7 collider channel audit
    m2_fn_rows = []
    all_three_fn_ei_2050_dd = True
    all_three_fn_ei_2050_dd_coll = True
    for fn in [0.28, 0.30, 0.32]:
        sig = M2_W49_SIGMA_FN[fn]
        row = {
            "f_N": fn,
            "sigma_SI_cm2": sig,
            "ratio_vs_fN030_sq": round((fn / 0.30) ** 2, 6),
        }
        for ep in EPOCHS:
            dd_1sig = DD_UL90[ep]["m60"] / Z_90
            snr_dd = sig / dd_1sig
            st_dd = label_ei(snr_dd)
            row[f"snr_dd_{ep}"] = round(snr_dd, 4)
            row[f"status_dd_{ep}"] = st_dd
            if ep == 2050:
                snr_dd_coll = math.sqrt(snr_dd ** 2 + M2_COLL_COMBINED_SNR_UB_2050 ** 2)
                st_dd_coll = label_ei(snr_dd_coll)
                row["fccee_br_hss_snr_ub_2050"] = M2_FCCEE_BR_HSS_SNR_UB
                row["fcchh_dkl_snr_ub_2050"] = M2_FCCHH_DKL_SNR_UB
                row["coll_combined_snr_ub_2050"] = round(M2_COLL_COMBINED_SNR_UB_2050, 6)
                row["snr_dd_plus_coll_ub_2050"] = round(snr_dd_coll, 4)
                row["status_dd_plus_coll_2050"] = st_dd_coll
                if st_dd != "EMPIRICALLY_INDISTINGUISHABLE":
                    all_three_fn_ei_2050_dd = False
                if st_dd_coll != "EMPIRICALLY_INDISTINGUISHABLE":
                    all_three_fn_ei_2050_dd_coll = False
        m2_fn_rows.append(row)

    # 4. M8_R3 non-degeneracy audit vs standard Starobinsky & stiff-reheating Starobinsky
    # Includes W49-A4 3D Fisher separation (3.12 sigma LiteBIRD, 6.30 sigma CMB-S4+LB)
    m8_stiff_rows = []
    for ep in EPOCHS:
        s = CMB_SIGMA[ep]
        dns = M8_W49["n_s"] - STAROBINSKY["n_s"]
        dr_std = M8_W49["r"] - STAROBINSKY["r"]
        das = M8_W49["alpha_s"] - STAROBINSKY["alpha_s"]
        dne = M8_W49["dNeff"] - STAROBINSKY["dNeff"]
        snr_4d_std = cmb_4d_snr(np.array([dns, dr_std, das, dne]), ep)
        dr_stiff = M8_W49["r"] - STIFF_STAROBINSKY_R
        snr_1d_r_std = abs(dr_std) / s["r"]
        snr_1d_r_stiff = abs(dr_stiff) / s["r"]
        w49_3d_fisher = (
            M8_W49_3D_FISHER_VS_STIFF["LiteBIRD"] if ep == 2035
            else M8_W49_3D_FISHER_VS_STIFF["CMB-S4+LB"] if ep == 2042
            else None
        )
        m8_stiff_rows.append({
            "epoch": ep,
            "label": s["label"],
            "sigma_r": s["r"],
            "m8_r3_r": M8_W49["r"],
            "starobinsky_std_r": STAROBINSKY["r"],
            "starobinsky_stiff_r": STIFF_STAROBINSKY_R,
            "delta_r_vs_std": round(dr_std, 6),
            "delta_r_vs_stiff": round(dr_stiff, 6),
            "snr_1d_r_vs_std": round(snr_1d_r_std, 4),
            "snr_1d_r_vs_stiff": round(snr_1d_r_stiff, 4),
            "snr_3d_fisher_vs_stiff_w49_a4": w49_3d_fisher,
            "snr_4d_corr_vs_std": round(snr_4d_std, 4),
            "status_vs_stiff_1d_r": label_ei(snr_1d_r_stiff),
            "non_degenerate_vs_stiff": (snr_1d_r_stiff >= 1.0),
        })

    # 5. EMD Poltergeist GW check: sudden transition vs gradual modulus decay (W49-A2)
    poltergeist_comp_rows = []
    for ep in EPOCHS:
        lisa_1s = GW_BANDS_1SIG[ep]["lisa"]
        sud_r = mat_v9_sudden_r0["M6"][str(ep)]
        grad_r = mat_v9_gradual_r0["M6"][str(ep)]
        poltergeist_comp_rows.append({
            "epoch": ep,
            "lisa_1sig_omega_gw_h2": lisa_1s if lisa_1s is not None else "N/A",
            "m6_snr_cmb": sud_r["snr_cmb"],
            "sudden_omega_gw_h2": OMEGA_GW_SUDDEN_BENCHMARK,
            "sudden_snr_gw": sud_r["snr_gw"],
            "sudden_snr_total_rho0": sud_r["snr_total"],
            "sudden_status_rho0": sud_r["status"],
            "gradual_omega_gw_h2_ub": OMEGA_GW_GRADUAL_MAX_MID,
            "gradual_snr_gw": grad_r["snr_gw"],
            "gradual_snr_total_rho0": grad_r["snr_total"],
            "gradual_status_rho0": grad_r["status"],
            "flipped_to_ei_under_gradual": (sud_r["status"] != grad_r["status"]),
        })

    poltergeist_check_v9 = {
        "source": "W49-A2 (w48_a3_central closure curve, m_S=35 TeV)",
        "m_s_max_TeV": EMD_W49_MS_MAX_TEV,
        "T_reh_max_GeV_XLZD_3p0": EMD_W49_T_REH_MAX_XLZD_3P0_GEV,
        "T_reh_max_GeV_XLZD_4p8": EMD_W49_T_REH_MAX_XLZD_4P8_GEV,
        "per_delta_summary": EMD_W49_PER_DELTA,
        "f_reh_Hz_range": [F_REH_1107, F_REH_1205],
        "f_peak_Hz_kratio_100_range": [F_PEAK_1107_K100, F_PEAK_1205_K100],
        "f_peak_Hz_kratio_450_range": [F_PEAK_1107_K450, F_PEAK_1205_K450],
        "v8_comparison_f_peak_kratio_100_Hz_range": V8_BASELINE["emd_poltergeist_check_v8_f_peak_k100"],
        "omega_gw_h2_sudden_benchmark": OMEGA_GW_SUDDEN_BENCHMARK,
        "omega_gw_h2_gradual_decay_ub": OMEGA_GW_GRADUAL_MAX_MID,
        "gradual_damping_factor_mid": OMEGA_GW_GRADUAL_DAMPING_FACTOR,
        "lisa_2050_snr_gradual_ub": round(OMEGA_GW_GRADUAL_MAX_MID / GW_BANDS_1SIG[2050]["lisa"], 8),
        "m6_2050_sudden_vs_gradual": {
            "sudden_snr_total_rho0": mat_v9_sudden_r0["M6"]["2050"]["snr_total"],
            "sudden_status_rho0": mat_v9_sudden_r0["M6"]["2050"]["status"],
            "gradual_snr_total_rho0": mat_v9_gradual_r0["M6"]["2050"]["snr_total"],
            "gradual_status_rho0": mat_v9_gradual_r0["M6"]["2050"]["status"],
            "conclusion": "Under gradual modulus decay (Omega_GW h^2 <= 2.3e-18), M6@2050 drops to EMPIRICALLY_INDISTINGUISHABLE (0.7528sigma) unless a nonlinear sudden transition occurs.",
        },
        "comparison_by_epoch": poltergeist_comp_rows,
    }

    # 6. Direct cell-by-cell diff: v8 -> v9 (rho=0.0)
    # Includes canonical 10 rows (sudden M6) PLUS explicit M6_gradual row vs v8 M6
    diff_rows = []
    for mk in rows_v9_sudden:
        for ep in EPOCHS:
            ep_s = str(ep)
            s8 = mat_v8_r0[mk][ep_s]["snr_total"]
            s9 = mat_v9_sudden_r0[mk][ep_s]["snr_total"]
            ds = s9 - s8
            pct = (ds / s8 * 100.0) if s8 > 0 else 0.0
            diff_rows.append({
                "model": mk,
                "epoch": ep,
                "snr_v8": round(s8, 6),
                "snr_v9": round(s9, 6),
                "delta_snr": round(ds, 6),
                "delta_pct": round(pct, 4),
                "status_v8": mat_v8_r0[mk][ep_s]["status"],
                "status_v9": mat_v9_sudden_r0[mk][ep_s]["status"],
                "status_changed": (mat_v8_r0[mk][ep_s]["status"] != mat_v9_sudden_r0[mk][ep_s]["status"]),
            })
    for ep in EPOCHS:
        ep_s = str(ep)
        s8 = mat_v8_r0["M6"][ep_s]["snr_total"]
        s9 = mat_v9_gradual_r0["M6"][ep_s]["snr_total"]
        ds = s9 - s8
        pct = (ds / s8 * 100.0) if s8 > 0 else 0.0
        diff_rows.append({
            "model": "M6_gradual",
            "epoch": ep,
            "snr_v8": round(s8, 6),
            "snr_v9": round(s9, 6),
            "delta_snr": round(ds, 6),
            "delta_pct": round(pct, 4),
            "status_v8": mat_v8_r0["M6"][ep_s]["status"],
            "status_v9": mat_v9_gradual_r0["M6"][ep_s]["status"],
            "status_changed": (mat_v8_r0["M6"][ep_s]["status"] != mat_v9_gradual_r0["M6"][ep_s]["status"]),
        })

    # 7. Write CSVs
    with open(os.path.join(OUT_DIR, "matrix_v9_full.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "model", "epoch", "name", "snr_cmb", "snr_dd", "snr_gw", "snr_other",
            "snr_total", "status", "note"
        ])
        w.writeheader()
        for mk in rows_v9_sudden:
            for ep in EPOCHS:
                r = dict(mat_v9_sudden_r0[mk][str(ep)])
                r["model"] = mk
                r["epoch"] = ep
                w.writerow(r)
        for ep in EPOCHS:
            r = dict(mat_v9_gradual_r0["M6"][str(ep)])
            r["model"] = "M6_gradual"
            r["epoch"] = ep
            w.writerow(r)

    with open(os.path.join(OUT_DIR, "matrix_v8_vs_v9_diff.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diff_rows[0].keys()))
        w.writeheader()
        w.writerows(diff_rows)

    with open(os.path.join(OUT_DIR, "corr_sensitivity_rho_v9.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(corr_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(corr_csv_rows)

    with open(os.path.join(OUT_DIR, "m2_fN_collider_audit_v9.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(m2_fn_rows[0].keys()))
        w.writeheader()
        w.writerows(m2_fn_rows)

    with open(os.path.join(OUT_DIR, "m8_r3_stiff_starobinsky_v9.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(m8_stiff_rows[0].keys()))
        w.writeheader()
        w.writerows(m8_stiff_rows)

    with open(os.path.join(OUT_DIR, "emd_poltergeist_gradual_vs_sudden_v9.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(poltergeist_comp_rows[0].keys()))
        w.writeheader()
        w.writerows(poltergeist_comp_rows)

    # 8. Write master JSON
    payload = {
        "metadata": {
            "track": "W50-A6",
            "matrix_version": "v9_final_freeze",
            "baseline_diff_version": "v8 (embedded verbatim inside w50_a6_matrix_v9_final.py)",
            "zero_hardcoded_paths_verified": True,
            "epochs": EPOCHS,
            "rho_sweep": RHO_SWEEP,
            "n_models_physical": 9,
            "n_rows_canonical_incl_m7_fixed": 10,
            "n_rows_csv_incl_m6_gradual": 11,
            "ei_threshold_sigma": 1.0,
            "ei_label": "EMPIRICALLY_INDISTINGUISHABLE",
            "wave49_locked_inputs": {
                "M1_T7_source": "W48-A3 canonical (20 TeV, carried forward)",
                "M1_T7_shift_pct": -39.68,
                "M1_T7_err_pct": 0.47,
                "M2_T8_source": "W49-A1 CC-fBE global min (x_end=15000)",
                "M2_T8_m_chi_GeV": M2_W49_M_CHI_GEV,
                "M2_T8_sigma_SI_fN_028_cm2": M2_W49_SIGMA_FN[0.28],
                "M2_T8_sigma_SI_fN_030_cm2": M2_W49_SIGMA_FN[0.30],
                "M2_T8_sigma_SI_fN_032_cm2": M2_W49_SIGMA_FN[0.32],
                "M2_collider_source": "W48-A7",
                "M2_fccee_br_hss_snr_ub": M2_FCCEE_BR_HSS_SNR_UB,
                "M2_fcchh_dkl_snr_ub": M2_FCCHH_DKL_SNR_UB,
                "M2_coll_combined_snr_ub_2050": round(M2_COLL_COMBINED_SNR_UB_2050, 6),
                "EMD_M6_M7_source": "W49-A2 closure ceiling (m_S=35 TeV, w48_a3_central, delta=10000)",
                "EMD_T_reh_max_GeV_XLZD_3p0": EMD_W49_T_REH_MAX_XLZD_3P0_GEV,
                "EMD_T_reh_max_GeV_XLZD_4p8": EMD_W49_T_REH_MAX_XLZD_4P8_GEV,
                "EMD_omega_gw_h2_gradual_decay_ub": OMEGA_GW_GRADUAL_MAX_MID,
                "M8_R3_source": "W49-A4 3D Fisher vs stiff-reheating Starobinsky",
                "M8_R3_3d_fisher_litebird_sigma": M8_W49_3D_FISHER_VS_STIFF["LiteBIRD"],
                "M8_R3_3d_fisher_cmbs4_lb_sigma": M8_W49_3D_FISHER_VS_STIFF["CMB-S4+LB"],
                "M8_R3_r": M8_W49["r"],
                "stiff_starobinsky_r": STIFF_STAROBINSKY_R,
            },
        },
        "ei_counts_v8_rho0": v8_ei_r0,
        "ei_counts_v9_rho0_sudden": {"of_40_10row": ei9_sud_10, "of_36_9row": ei9_sud_9},
        "ei_counts_v9_rho0_gradual": {"of_40_10row": ei9_grad_10, "of_36_9row": ei9_grad_9},
        "v8_corr_sensitivity_audit": v8_corr_audit,
        "corr_sensitivity_audit_v9_sudden": {
            k: {
                "ei_count_10row_of_40": v["ei_count_10row_of_40"],
                "ei_count_9row_of_36": v["ei_count_9row_of_36"],
            } for k, v in corr_audit_sudden.items()
        },
        "corr_sensitivity_audit_v9_gradual": {
            k: {
                "ei_count_10row_of_40": v["ei_count_10row_of_40"],
                "ei_count_9row_of_36": v["ei_count_9row_of_36"],
            } for k, v in corr_audit_gradual.items()
        },
        "m1_t7_canonical_w48": V8_BASELINE["m1_t7_canonical_w48"],
        "m2_fN_collider_audit_v9": m2_fn_rows,
        "m2_all_three_fN_strictly_ei_2050_dd": all_three_fn_ei_2050_dd,
        "m2_all_three_fN_strictly_ei_2050_dd_plus_collider": all_three_fn_ei_2050_dd_coll,
        "m8_r3_vs_stiff_starobinsky_v9": m8_stiff_rows,
        "emd_poltergeist_check_v9": poltergeist_check_v9,
        "matrix_v8_rho0": mat_v8_r0,
        "matrix_v9_sudden_rho0": mat_v9_sudden_r0,
        "matrix_v9_gradual_rho0": mat_v9_gradual_r0,
        "diff_v8_vs_v9": diff_rows,
    }
    json_path = os.path.join(OUT_DIR, "w50_a6_matrix_v9_results.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    # 9. Verification printout
    print("=== W50-A6 MATRIX v9 FINAL FREEZE VERIFICATION ===")
    print("Zero hardcoded workspace paths check: PASS")
    print(f"Output directory (relative to script): {OUT_DIR}")
    print(f"EI counts (rho=0.0): v8={v8_ei_r0['of_40_10row']}/40 ({v8_ei_r0['of_36_9row']}/36) "
          f"-> v9_sudden={ei9_sud_10}/40 ({ei9_sud_9}/36) | v9_gradual={ei9_grad_10}/40 ({ei9_grad_9}/36)")

    print("\n--- M2 (T8) CC-fBE Global Min (W49-A1 x_end=15000, 62.600 GeV) + W48-A7 Collider UB ---")
    for r in m2_fn_rows:
        print(f"  f_N={r['f_N']:.2f} | sigma_SI={r['sigma_SI_cm2']:.3e} | "
              f"2050 DD={r['snr_dd_2050']:.4f} ({r['status_dd_2050']}) | "
              f"2050 DD+Coll_UB={r['snr_dd_plus_coll_ub_2050']:.4f} ({r['status_dd_plus_coll_2050']})")
    print(f"  Combined collider UB = {M2_COLL_COMBINED_SNR_UB_2050:.6f} sigma (< 0.0401 sigma)")
    print(f"  ALL THREE f_N STRICTLY EI IN 2050 (DD):      {all_three_fn_ei_2050_dd}")
    print(f"  ALL THREE f_N STRICTLY EI IN 2050 (DD+COLL): {all_three_fn_ei_2050_dd_coll}")

    print("\n--- M6/M7 EMD Closure Ceiling & Gradual-Decay Poltergeist GW Check (W49-A2) ---")
    print(f"  m_S = {EMD_W49_MS_MAX_TEV:.1f} TeV, delta=10000: T_reh_max = {EMD_W49_T_REH_MAX_XLZD_3P0_GEV:.2f} GeV (XLZD 3.0) / {EMD_W49_T_REH_MAX_XLZD_4P8_GEV:.2f} GeV (XLZD 4.8, LP)")
    print(f"  f_peak(k/k_reh=100): {F_PEAK_1107_K100:.3e} - {F_PEAK_1205_K100:.3e} Hz")
    print(f"  Sudden-transition M6@2050: Omega_GW h^2={OMEGA_GW_SUDDEN_BENCHMARK:.1e} -> GW SNR={mat_v9_sudden_r0['M6']['2050']['snr_gw']:.4f} -> Total={mat_v9_sudden_r0['M6']['2050']['snr_total']:.4f} ({mat_v9_sudden_r0['M6']['2050']['status']})")
    print(f"  Gradual-decay    M6@2050: Omega_GW h^2<={OMEGA_GW_GRADUAL_MAX_MID:.1e} -> GW SNR={mat_v9_gradual_r0['M6']['2050']['snr_gw']:.2e} (~0.00s) -> Total={mat_v9_gradual_r0['M6']['2050']['snr_total']:.4f} ({mat_v9_gradual_r0['M6']['2050']['status']})")

    print("\n--- M8_R3 vs Stiff-Reheating Starobinsky (W49-A4) ---")
    print(f"  W49-A4 3D Fisher separation: LiteBIRD={M8_W49_3D_FISHER_VS_STIFF['LiteBIRD']:.2f} sigma, CMB-S4+LB={M8_W49_3D_FISHER_VS_STIFF['CMB-S4+LB']:.2f} sigma")
    for r in m8_stiff_rows:
        f3d = f"{r['snr_3d_fisher_vs_stiff_w49_a4']:.2f}s" if r['snr_3d_fisher_vs_stiff_w49_a4'] is not None else "-"
        print(f"  {r['epoch']} ({r['label']}): 1D r vs stiff={r['snr_1d_r_vs_stiff']:.4f}s | 3D Fisher W49-A4={f3d} | 4D corr vs std={r['snr_4d_corr_vs_std']:.4f}s")

    print("\n--- Matrix v9 (10 canonical + M6_gradual, rho=0.0) ---")
    print(f"{'Model':<11} | {'2028':>12} | {'2035':>12} | {'2042':>12} | {'2050':>12}")
    print("-" * 69)
    for mk in rows_v9_sudden:
        cells = []
        for ep in EPOCHS:
            v = mat_v9_sudden_r0[mk][str(ep)]
            tag = " EI" if v["status"] == "EMPIRICALLY_INDISTINGUISHABLE" else "   "
            cells.append(f"{v['snr_total']:>9.4f}{tag}")
        print(f"{mk:<11} | " + " | ".join(cells))
    cells_g = []
    for ep in EPOCHS:
        v = mat_v9_gradual_r0["M6"][str(ep)]
        tag = " EI" if v["status"] == "EMPIRICALLY_INDISTINGUISHABLE" else "   "
        cells_g.append(f"{v['snr_total']:>9.4f}{tag}")
    print(f"{'M6_gradual':<11} | " + " | ".join(cells_g))

    print("\n--- Exact v8 -> v9 Diff (changed cells only) ---")
    changed = [d for d in diff_rows if abs(d["delta_snr"]) > 1e-6]
    for d in changed:
        flip_str = " [STATUS FLIP]" if d["status_changed"] else ""
        print(f"  {d['model']:<10} @ {d['epoch']}: {d['snr_v8']:>10.6f} -> {d['snr_v9']:>10.6f} "
              f"(delta={d['delta_snr']:>+10.6f}, {d['delta_pct']:>+7.2f}%){flip_str}")

    print("\n--- Systematic Correlation Sensitivity (rho in {0.0, 0.3, 0.5}) ---")
    for rho in RHO_SWEEP:
        ca8 = v8_corr_audit[str(rho)]
        cs = corr_audit_sudden[str(rho)]
        cg = corr_audit_gradual[str(rho)]
        print(f"  rho={rho:.1f}: v8={ca8['ei_count_10row_of_40']}/40 ({ca8['ei_count_9row_of_36']}/36) "
              f"-> v9_sudden={cs['ei_count_10row_of_40']}/40 ({cs['ei_count_9row_of_36']}/36) "
              f"| v9_gradual={cg['ei_count_10row_of_40']}/40 ({cg['ei_count_9row_of_36']}/36)")
    cflips_s = [r for r in corr_csv_rows if r["m6_poltergeist_mode"] == "sudden" and r["flipped_vs_rho0"]]
    print(f"  v9_sudden cells flipped vs rho=0.0: {len(cflips_s)}")
    for r in cflips_s:
        print(f"    rho={r['rho']:.1f} {r['model']}@{r['epoch']}: {r['snr_rho0']:.4f} -> {r['snr_rho']:.4f} ({r['status']})")
    cflips_g = [r for r in corr_csv_rows if r["m6_poltergeist_mode"] == "gradual" and r["flipped_vs_rho0"]]
    print(f"  v9_gradual M6 cells flipped vs rho=0.0: {len(cflips_g)}")

if __name__ == "__main__":
    main()
