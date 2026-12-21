#!/usr/bin/env python3
"""
Wave 20 Agent 10: Realism Ablation & Sub-Threshold Echo Marginalization Check.
Compares:
  - Idealized coherent stacking (eps_OWA = 0.35, no single-event look-elsewhere penalty)
  - Realistic greybody-coupled stacking (eps_OWA = 0.12, sub-threshold marginalization)
  - Pessimistic single-event / high-mismatch case (eps_OWA = 0.06)
Also breaks down LVK O5 vs LISA (5-yr) vs ET+CE (5-yr) separately.
Pure local Python (numpy / scipy only). No network calls.
"""

import numpy as np
from scipy import stats
import json
import w20_a10_bayesian_forecast as wf

RNG = np.random.default_rng(20261221)


def effective_echo_lnB_event(rho_echo, trials_ln=2.0):
    """
    Effective expected contribution to ln B_{k0} from a single event with echo SNR rho_echo.
    - When rho_echo >= sqrt(2 * trials_ln) (~2.0): coherent matched-filter regime,
      <ln B> ~ 0.5 * rho_echo^2 - trials_ln (net positive).
    - When rho_echo << 1 (deep sub-threshold): phase/time-delay marginalization yields
      an incoherent chi^2-like scaling suppressed by the prior/trials volume, approximated smoothly
      as 0.5 * rho_echo^4 / (rho_echo^2 + 2 * trials_ln) (exact crossover matching 0.5*rho^2 at large rho).
    """
    r2 = rho_echo ** 2
    return 0.5 * (r2 ** 2) / (r2 + 2.0 * trials_ln)


def run_ablation():
    eps_cases = [
        ("Idealized (coherent, eps=0.35)", 0.35, False),
        ("Realistic (greybody, eps=0.12, marg)", 0.12, True),
        ("Pessimistic (eps=0.06, marg)", 0.06, True),
    ]
    hyps = [
        ("H1_mod", 0.1, 1.0, 1.0, wf.OCCAM["H1"]),
        ("H1_fid", 0.1, wf.ETA_REF, 1.0, wf.OCCAM["H1"]),
        ("H1_abs", 0.1, 20.0, 1.0, wf.OCCAM["H1"]),
        ("H2(MSS)", 1.0, wf.ETA_REF, 1.0, wf.OCCAM["H2"]),
        ("H3(noCh)", 0.1, wf.ETA_REF, wf.PENALTY_OWA_H3, wf.OCCAM["H3"]),
    ]

    # Sample each GW epoch once (same seed)
    n_mc = 400
    samples = {}
    for ep in wf.EPOCHS:
        n_ev = int(round(ep["n_bbh_per_yr"]))
        if n_ev == 0:
            continue
        mu = np.log(ep["rd_snr_med"])
        sig = ep["rd_snr_sigma_ln"]
        spins = np.clip(RNG.normal(ep["spin_mean"], ep["spin_std"], size=(n_mc, n_ev)), 0.60, 0.99)
        rhos = np.clip(RNG.lognormal(mu, sig, size=(n_mc, n_ev)), 10.0, 500.0)
        samples[ep["name"]] = (spins, rhos)

    results = {}
    for cname, eps, use_marg in eps_cases:
        print(f"\n=== {cname} ===")
        print(f"{'Hyp':10s} | {'O5 lnL':>8} | {'LISA lnL':>9} | {'ET+CE lnL':>10} | {'CMB lnL':>7} | {'Tot lnB':>9} | {'P(5sig)':>7} | {'P(>5)':>6}")
        print("-" * 88)
        results[cname] = {}
        for hname, lam, eta, pdeg, occ in hyps:
            ep_lnL = {}
            for ep in wf.EPOCHS:
                if ep["n_bbh_per_yr"] == 0:
                    continue
                sp, rh = samples[ep["name"]]
                re = np.minimum(wf.r_echo(sp, lam, eta), wf.r_crit_ergoregion(sp))
                rho_e = eps * rh * re / pdeg
                if use_marg:
                    ev_lnL = effective_echo_lnB_event(rho_e, trials_ln=2.0)
                else:
                    ev_lnL = 0.5 * (rho_e ** 2)
                ep_lnL[ep["name"]] = ep["duration_yr"] * float(np.mean(np.sum(ev_lnL, axis=1)))

            cmb_key = "H1" if hname.startswith("H1") else ("H2" if hname.startswith("H2") else "H3")
            cmb_lnL = 0.5 * (wf.CMB_SNR_TOTAL[cmb_key] ** 2)
            tot_lnL = sum(ep_lnL.values()) + cmb_lnL
            tot_lnB = tot_lnL + occ
            eff_rho2 = max(2.0 * tot_lnL, 0.0)
            p5s = wf.prob_discovery_lnB(eff_rho2, occ, threshold=12.5)
            pdec = wf.prob_discovery_lnB(eff_rho2, occ, threshold=5.0)
            print(
                f"{hname:10s} | {ep_lnL['LVK O5']:8.2f} | {ep_lnL['LISA (5-yr)']:9.2f} | "
                f"{ep_lnL['ET+CE (5-yr)']:10.2f} | {cmb_lnL:7.2f} | {tot_lnB:9.2f} | {p5s:7.3f} | {pdec:6.3f}"
            )
            results[cname][hname] = {
                "o5_lnL": round(ep_lnL["LVK O5"], 3),
                "lisa_lnL": round(ep_lnL["LISA (5-yr)"], 3),
                "etce_lnL": round(ep_lnL["ET+CE (5-yr)"], 3),
                "cmb_lnL": round(cmb_lnL, 3),
                "tot_lnB": round(tot_lnB, 3),
                "P_5sig": round(p5s, 4),
                "P_dec": round(pdec, 4),
            }

    # Check 2D plane coverage under Realistic (greybody, eps=0.12, marg)
    lam_grid = np.linspace(0.0, 1.0, 41)
    eta_grid = np.geomspace(0.5, 40.0, 41)
    tot_lnL_real = np.zeros((len(lam_grid), len(eta_grid)))
    tot_lnL_pess = np.zeros((len(lam_grid), len(eta_grid)))
    for ii, lam in enumerate(lam_grid):
        for jj, eta in enumerate(eta_grid):
            s_real = 0.0
            s_pess = 0.0
            for ep in wf.EPOCHS:
                if ep["n_bbh_per_yr"] == 0:
                    continue
                sp, rh = samples[ep["name"]]
                re = np.minimum(wf.r_echo(sp, lam, eta), wf.r_crit_ergoregion(sp))
                r_e_real = 0.12 * rh * re
                r_e_pess = 0.06 * rh * re
                s_real += ep["duration_yr"] * float(np.mean(np.sum(effective_echo_lnB_event(r_e_real, 2.0), axis=1)))
                s_pess += ep["duration_yr"] * float(np.mean(np.sum(effective_echo_lnB_event(r_e_pess, 2.0), axis=1)))
            tot_lnL_real[ii, jj] = s_real
            tot_lnL_pess[ii, jj] = s_pess

    print("\n=== 2D (lambda_L in [0,1], eta in [0.5,40]) GW-Only Coverage (Realistic vs Pessimistic) ===")
    for lbl, arr in [("Realistic (eps=0.12, marg)", tot_lnL_real), ("Pessimistic (eps=0.06, marg)", tot_lnL_pess)]:
        excl95 = arr >= 0.5 * (1.645 ** 2)
        excl95s = arr >= 3.0
        dec = (arr + wf.OCCAM["H1"]) >= 5.0
        sig5 = (arr + wf.OCCAM["H1"]) >= 12.5
        print(
            f"  {lbl:30s}: 95%CL(1.645)={100*np.mean(excl95):5.1f}%, "
            f"95%CL(lnB>3)={100*np.mean(excl95s):5.1f}%, "
            f"Decisive(lnB>5)={100*np.mean(dec):5.1f}%, "
            f"5-sig(lnB>12.5)={100*np.mean(sig5):5.1f}%"
        )

    with open("w20_a10_ablation.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved ablation to w20_a10_ablation.json")


if __name__ == "__main__":
    run_ablation()
