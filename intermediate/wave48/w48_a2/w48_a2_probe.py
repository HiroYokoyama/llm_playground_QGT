#!/usr/bin/env python3
"""
Quick probe for W48-A2: exact 3-eq Radau solver checks at T_reh = 500, 1000, 1500 GeV
and RD limit across m_S in [10, 35] TeV for Delta in {100, 300, 1000, 10000}.
"""
import sys
import time
import numpy as np

sys.path.insert(0, "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a3")
import w47_a3_emd_solver as w47

S2_W46 = 1.0 - 0.3019        # 0.6981 (+- 0.0419)
S2_W47 = 1.0 - 0.3215        # 0.6785 (+- 0.0048)

t0 = time.time()
print("=== RD limit (Delta=1) ===")
for m_tev in [10, 15, 20, 25, 30, 35]:
    r = w47.match_lambda_hs(m_tev * 1000.0, 100.0, 1.0)
    xlzd = w47.sigma_xlzd_cm2(m_tev * 1000.0)
    s_w46 = r["sigma_si_tree_cm2"] * S2_W46
    s_w47 = r["sigma_si_tree_cm2"] * S2_W47
    print(f"m_S={m_tev:2d} TeV: lam={r['lam_hs']:.4f}, a0={r['a0']:.4f}, LP/mS={r['lp_ratio']:.1f} (ok={r['lp_ok']}), "
          f"sig_W46/XLZD={s_w46/xlzd:.3f}, sig_W47/XLZD={s_w47/xlzd:.3f}")

print("\n=== T_reh = 1000 GeV exact 3-eq Radau ===")
for D in [100.0, 300.0, 1000.0, 10000.0]:
    for m_tev in [10, 20, 30, 35]:
        r = w47.match_lambda_hs(m_tev * 1000.0, 1000.0, D)
        xlzd = w47.sigma_xlzd_cm2(m_tev * 1000.0)
        s_w46 = r["sigma_si_tree_cm2"] * S2_W46
        s_w47 = r["sigma_si_tree_cm2"] * S2_W47
        surv46 = r["theo_ok"] if "theo_ok" in r else (r["bbn_ok"] and r["unit_ok"] and r["lp_ok"])
        print(f"D={D:5.0f}, m_S={m_tev:2d} TeV: D_ach={r['delta_achieved']:.1f}, lam={r['lam_hs']:.4f}, "
              f"a0={r['a0']:.4f}, LP/mS={r['lp_ratio']:.1f}, "
              f"W46/XLZD={s_w46/xlzd:.3f} (ok={surv46 and s_w46<xlzd}), "
              f"W47/XLZD={s_w47/xlzd:.3f} (ok={surv46 and s_w47<xlzd})")

print(f"\n=== T_reh = 1500 GeV exact 3-eq Radau (m_S = 35 TeV) ===")
for D in [100.0, 300.0, 1000.0, 10000.0]:
    r = w47.match_lambda_hs(35000.0, 1500.0, D)
    xlzd = w47.sigma_xlzd_cm2(35000.0)
    s_w46 = r["sigma_si_tree_cm2"] * S2_W46
    s_w47 = r["sigma_si_tree_cm2"] * S2_W47
    print(f"D={D:5.0f}, m_S=35 TeV: lam={r['lam_hs']:.4f}, a0={r['a0']:.4f}, LP/mS={r['lp_ratio']:.1f}, "
          f"W46/XLZD={s_w46/xlzd:.3f}, W47/XLZD={s_w47/xlzd:.3f}")

print(f"\nElapsed: {time.time() - t0:.2f} s")
