# Coupled Multi-Sector EFT Compatibility Audit Framework (ICSF-HTN Program — Wave 50 / v15.0 Final Freeze)

**Author:** Hiromichi Yokoyama  
**Repository:** [HiroYokoyama/llm_playground_QGT](https://github.com/HiroYokoyama/llm_playground_QGT)  
**Permanent Archive (Software Heritage):** [SWH Directory Snapshot](https://archive.softwareheritage.org/browse/origin/directory/?origin_url=https://github.com/HiroYokoyama/llm_playground_QGT&visit_type=git) (early rev `af77fd3f41e8acca5584e482eddf07a40a132a81`)  
**Status:** **FROZEN (Wave 50 / Manuscript `v15.0`)** — 50-Wave iterative verification and adversarial-referee cycle completed.

---

## Scope & Honest Framing

This repository documents a 50-Wave computational audit (originally explored under the working label *ICSF-HTN* and reframed from Wave 41 onward as an **Externally Auditable Coupled Multi-Sector EFT Compatibility Audit Framework**).

- **What this project IS:** A self-contained, error-corrected multi-sector phenomenological benchmark linking inflationary cosmology ($R + R^2 + R^3$), real-singlet Higgs-portal dark matter (resonance funnel and high-mass WIMP), early matter domination (EMD) with induced gravitational waves, 3-scalar vacuum stability / flavored leptogenesis, exact `sympy.Rational` Farkas feasibility/infeasibility certificates, and a correlated 2028–2050 multi-messenger forecast matrix highlighting empirically indistinguishable (`EMPIRICALLY_INDISTINGUISHABLE`) regions.
- **What this project is NOT:** It is **not** a fundamental theory of quantum gravity. It does not derive the Standard Model or dark matter from a single unified action, does not establish a non-perturbative UV continuum limit, and does not produce a unique pre-2050 smoking-gun quantum-gravity signature distinct from established IR effective field theories.

---

## Final Frozen Deliverables (Wave 50 / `v15.0`)

| Deliverable | Description | Size / Contents |
| :--- | :--- | :--- |
| `quantum_gravity_icsf_htn_v15_0.pdf` | Final frozen 6-page manuscript (`pdflatex` 0 errors, 0 warnings, PDG 2024 $m_h = 125.20 \pm 0.11\,\mathrm{GeV}$ unified throughout) | 6 pages, 798 KB |
| `icsf_htn_wave50_final_repro_pack.zip` | Zero-hardcoded-path standalone reproducibility pack (`v15.0` PDF/LaTeX/figures, Suite v4.0, Farkas v13, Matrix v9, T7/T8/EMD/$R^3$ standalone scripts, adversarial checks, `SHA256SUMS.txt`) | 32 files, 1.08 MiB |
| `icsf_htn_wave43_50_full_delta.zip` | Complete historical delta archive for Waves 43–50 (`v14_2`–`v15_0` PDFs, all intermediate scripts/data, manifest, `SHA256SUMS.txt`) | 194 files, 18.19 MiB |

### Complete Historical Archive Chain (Waves 1–50)

1. `icsf_htn_wave1_23_complete_archive.zip` — Waves 1–23 baseline
2. `icsf_htn_wave24_delta.zip` — Wave 24 delta
3. `icsf_htn_wave25_delta.zip` — Wave 25 delta
4. `icsf_htn_wave26_42_full_delta.zip` — Waves 26–42 delta (includes the Wave 41 de-hyping pivot)
5. `icsf_htn_wave43_50_full_delta.zip` — Waves 43–50 full delta
6. `icsf_htn_wave50_final_repro_pack.zip` — Clean standalone Wave 50 reproduction pack

---

## Quick Verification (~20 Seconds)

Requires Python 3.10+ with `numpy`, `scipy`, `sympy`, `mpmath`, and `matplotlib`.

```bash
unzip icsf_htn_wave50_final_repro_pack.zip -d wave50_repro
cd wave50_repro

# 1. Verify cryptographic checksums
sha256sum -c SHA256SUMS.txt

# 2. Run the core 5-stage audit suite (~20 s):
#    Suite v4.0 (T1-T10) + Farkas v13 (209/209) + Matrix v9 + T7 + R^3
bash run_all_audits.sh

# 3. (Optional, ~6 min) Also re-run full 14-point Chang-Cooper x_end=15000
#    and exact 3-equation Radau EMD ODE solvers from scratch:
bash run_all_audits.sh --full
```

All scripts in `icsf_htn_wave50_final_repro_pack.zip` are verified to contain **zero hardcoded local paths** and pass end-to-end in an isolated directory.

---

## Final Locked Benchmarks (PDG 2024 Inputs)

Inputs locked globally: $m_t = 172.57 \pm 0.29\,\mathrm{GeV}$, $m_h = 125.20 \pm 0.11\,\mathrm{GeV}$, $\alpha_s(M_Z) = 0.1180 \pm 0.0009$, $v = 246.22\,\mathrm{GeV}$, $\Gamma_h^{\rm SM} = 4.07\,\mathrm{MeV}$, $M_P = 2.435 \times 10^{18}\,\mathrm{GeV}$.

| Sector | Audit Module | Locked Wave 50 Result |
| :--- | :--- | :--- |
| **T1–T6** | Exact Benchmarks (`50-dps`) | Starobinsky ODE $N_*^{\max} = 62.558 \pm 0.005$; KL/OS ghost ratio `-1`; positivity $c_s = 0.913829$; VdW `0`; Virasoro–Shapiro $2\zeta(3)$; Weyl anomaly $541/(960\pi^2)$ |
| **T7** | High-Mass Singlet WIMP (Canonical Scheme II, physical $-(L_2+1)$) | $-39.68\% \pm 0.47\%$ at $20\,\mathrm{TeV}, \lambda_S=0$ ($\sigma_{\rm SI} = 5.040 \times 10^{-46}\,\mathrm{cm}^2$); **100% XLZD closure** across $f_N \in [0.26, 0.34]$ ($\ge 2.975\times$ strict $4\pi$, $\ge 1.317\times$ extreme optimistic corner); $\mathrm{BSF} = 0$, $S_0 = 1.00073$ |
| **T8** | Higgs Resonance Funnel (Exact Tridiagonal Chang–Cooper, $x_{\rm end}=15000$) | Global min at $m_S^* = 62.600\,\mathrm{GeV}$: $2.139 / 2.456 / 2.794 \times 10^{-50}\,\mathrm{cm}^2$ ($f_N = 0.28 / 0.30 / 0.32$); XLZD windows closed on both edges: $194.93 / 134.80 / 94.24\,\mathrm{MeV}$ (`brentq`, fine-tuning $0.311\% / 0.215\% / 0.151\%$); $T_\chi/T = 2.042 \times 10^{-3}$ at $x=15000$; number conservation $< 5.2 \times 10^{-15}$ |
| **EMD & GW** | Exact 3-Equation EMD Closure & Poltergeist GWs | Mass-dependent Scheme II ceilings at $m_S = 35\,\mathrm{TeV}$: $T_{\rm reh}^{\max} = 1107.34\,\mathrm{GeV}$ (XLZD $3.0\times 10^{-48}$) / $1204.61\,\mathrm{GeV}$ (XLZD $4.8\times 10^{-48}$, Landau-pole bound). Gradual exponential decay yields $\Omega_{\rm GW}h^2 \le 2.3 \times 10^{-18}$ (**unobservable** at LISA/DECIGO/ET-CE); LISA $10^{-13}$ requires nonlinear sudden transition $k_{\max}/k_{\rm reh} \gtrsim 207\text{--}225$ |
| **Inflation** | Negative-$\delta$ $R^3$ ($f(R) = R + R^2/(6M^2) + c_3 R^3/M^4$) | $\delta \equiv 18c_3 = -8.0\times 10^{-5}$, $y_{\rm crit} = -1/\delta = +12{,}500.0$, $\Lambda_{f''=0} = 4.11\times 10^{15}\,\mathrm{GeV}$, $n_s = 0.97422$, $r = 0.00539$, $\alpha_s = -0.000956$; 9/9 reheating grid points viable; two-tier Higgs coupling: benign preheating $\xi_H \in [0.354, 2.0]$ vs. strong tachyonic onset $\xi_H \sim 3.0\text{--}3.53$ and 1-loop $c_4$ ceiling $\xi_H \le 3.528$; 3D Fisher vs. stiff Starobinsky: $3.12\sigma$ (LiteBIRD), $6.30\sigma$ (CMB-S4+LB) |
| **T9** | Stability, Leptogenesis & Collider NO-GO | 32/32 NO & IO flavored leptogenesis survival ($3.661\text{--}5.094\,\mathrm{dex}$); 3-scalar stability $\lambda_{HS}^{\rm crit} = 0.5929$; $\mathrm{BR}(h \to SS) \le 3.384 \times 10^{-4}\%$ ($561\times$ below FCC-ee); $\delta\kappa_\lambda \le +0.1956\%$ ($25.6\times$ below FCC-hh) |
| **Certificates** | Exact Rational Farkas Suite `v13` | **209/209** certificates (`45` feasible, `164` infeasible; `0` status flips vs. v12) verified in exact `sympy.Rational` arithmetic (`0.68 s`) |
| **Forecast** | Correlated Multi-Messenger Matrix `v9` | `19/40` (`rho=0`, sudden EMD) to `20/40` (`rho=0` gradual EMD, or `rho=0.3, 0.5`) model-epoch cells are `EMPIRICALLY_INDISTINGUISHABLE` through 2050, including `M2` (all $f_N$) and `M6_gradual` ($0.7528\sigma$) |
| **Suite** | Unified Audit Suite `v4.0` | **10/10 PASS** (`3.06 s`, zero hardcoded paths) |

---

## Summary of 50-Wave Adversarial Referee Verdict

Every Wave included a mandatory first-principles adversarial referee auditing five axes plus four independent from-scratch numerical spot-checks:

1. **Single Fundamental Action vs. Patchwork EFT:** **FAIL** (as fundamental QG) / **PASS** (as coupled-EFT benchmark).
2. **Non-Perturbative Quantization & UV Continuum Limit:** **FAIL** (no UV fixed-point proof or continuum path integral).
3. **Hidden Classical GR / SM Assumptions:** **PARTIAL** (FLRW background and PDG 2024 inputs are external; stale PDG 2022 `125.25` values caught in `v14_8` were scrubbed to `0` occurrences in `v15_0`).
4. **Originality vs. Established Literature:** **PARTIAL** (physics modules are established literature; genuine contribution is the cross-sector rational Farkas audit, error-correction log, and negative-result map).
5. **Surviving Pre-2050 Uniquely Falsifiable Predictions:** **PARTIAL / WEAK** (high-mass WIMP is fully closed by XLZD; funnel DM and gradual-decay Poltergeist GWs remain empirically indistinguishable through 2050; CMB $R^3$ separation distinguishes IR inflation EFTs rather than unique QG physics).

---

## Error-Correction & Self-Audit Log (Selected Milestones)

- **Early-truncation bug (Wave 45):** Fixed premature $x_{\rm end} = 150$ kinetic-decoupling cutoff and elastic-rate $1/T$ factor; extended exact tridiagonal Chang–Cooper integration to $x_{\rm end} = 15000$.
- **Coarse-midpoint resonance artifact (Waves 48–49):** Resolved an artificial shrink of the XLZD funnel window to `58.26 MeV` caused by midpoint evaluation of $S_{\rm ann} \propto e^{-2x}$; exact `CC-fBE` and `RTA-fBE` now agree within `4.5%–5.2%`.
- **1-loop finite threshold sign (Waves 46–48):** Corrected `-(L_2 - 1)` to the physical `-(L_2 + 1)` threshold in canonical Scheme II.
- **$R^3$ sign & stale critical curvature (Waves 45–48):** Fixed positive-$\delta$ sign error to negative $\delta = -8.0 \times 10^{-5}$ with exact $y_{\rm crit} = +12{,}500.0$ (zero occurrences of stale `+6667`).
- **PDG 2024 consistency & path hygiene (Waves 49–50):** Unified $m_h = 125.20 \pm 0.11\,\mathrm{GeV}$ across all scripts and `v15_0.pdf`, and eliminated all hardcoded container paths from the final reproducibility pack.

---

## License & Citation

Provided for open inspection, independent verification, and educational/methodological reuse. If referencing the coupled-EFT audit scripts or rational Farkas certificates, cite the repository URL and the frozen Wave 50 (`v15.0`) release tag.
