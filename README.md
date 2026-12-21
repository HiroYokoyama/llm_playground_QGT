# ICSF-HTN: Integrated Causal-Set Functional Holographic Tensor Network

Numerical, analytical, and adversarial-falsification repository for the **ICSF-HTN** 4D quantum gravity framework (**Waves 1–25: 207 specialist agents, 204 completed, 3 legacy W14–15 superseded**).

> **Note on Scope:** This repository documents an exploratory, computationally stress-tested theoretical framework built by combining ideas from Asymptotic Safety, Causal Set Theory, Holographic Tensor Networks, and gravitational-wave phenomenology. It is released openly for transparency, reproducibility, and community inspection rather than as an established theory of nature.

## Latest Release: Monograph v12

- **PDF:** `monograph_v12/quantum_gravity_icsf_htn_v12.pdf` (18 pages, 2.26 MB)
- **LaTeX Source:** `monograph_v12/quantum_gravity_icsf_htn_v12.tex` + `monograph_v12/v12_convention_table.tex`
- **Errata & Patch Ledger:** `monograph_v12/v12_errata_and_patches.json`

## Key Verified Results (Waves 1–25)

| Sector | Status | Highlight |
| :--- | :--- | :--- |
| **UV Unitarity & Analyticity (Bridge 1)** | `PASS` / `PARTIAL` | 5-gate simultaneous pass (`Disp Stieltjes direct`, `Disp bounded α=1.5`, `Fakeon LW θ_p=π/3`) across Planck (`0.70 M_f^2`) to Weyl (`5.929 M_f^2`). Exact 1-loop SM+Weyl central charge `c_tot = 1081/120` with Fakeon + `η_N = 2` conformal UV behavior. |
| **Inflation (Branch A)** | `PASS` | Canonical Starobinsky `α = 1` (`n_s = 0.9616–0.9678`, `r = 0.0030–0.0042`); `c_3 R^3` constrained to `[-2.5e-5, +1.5e-5]` by Planck 2018 (`c_3 = -2e-5` reconciles Planck + ACT DR6). |
| **Causal Sets: BD4 & Petrov Classification (Bridge 2)** | `PASS` | AVX-512 BD4 simultaneous 3-gate closure at `N=12k, M=480` (`frac125`: `R_cal = 1.017 ± 0.125`, `t_MR = +8.12σ`, `t_RM = -1.48σ`). Zero-FLRW-leakage Weyl detection across Type D (`+14.83σ`), Type N (`+10.43σ`), Type I Kasner (`Q_sym = +94.3σ, Q_23 = +46.6σ`), and Kerr frame-dragging (`J_link = +177.4σ`). |
| **Regular Interior & SM120 Hawking (Bridge 3)** | `PASS` / `PARTIAL` | OpenMP `__float128` vs `ld80` parity `<1e-15` across `N_v = 400..2400`, exact `O(h^2)` convergence (`IntAll B_u = 5.81e-10`). Local monogamous SM120 coupling passes for all `M ≥ 1 M_P`; global flux rescued on Hayward `l = 1 M_P` within `[1.299, 1.503] M_P`. |
| **GW Echoes & Bayesian Mimicker Audit (Bridge 4)** | `PASS` / `PARTIAL` | Multi-harmonic Stage-2 echo optimizer lifts extremal-spin (`a = 0.98–0.99`) pass rate to `12/12` (`ε_OWA = 0.408–0.411`). Logit-space ABMIS raises Pure GR ESS from `23.3` to `1,293.2`; true prior-predictive SBC passes KS `p > 0.05` on all 3 parameters; head-to-head FPR is `0/60` against GR, Env/DM spike, and EdGB/KN. |

## Critical Conventions (Locked in v12)

1. **Planck mass units:** Inflationary normalization uses **reduced** Planck mass `m_P = M_P / sqrt(8π) = 2.4353e18 GeV` (`M_inf = 1.3e-5 m_P` → `A_s = 2.16e-9`; confusing with full `M_P` introduces a `25.13×` error).
2. **Scale separation:** Starobinsky `R^2` coupling `α_R = m_P^2 / (6 M_inf^2) ≈ 9.86e8` is explicitly separated from the UV dispersion cutoff `M_f ~ 1 M_P`.
3. **Echo cavity wall:** Echo delay formulas use proper-distance regularization `δr = l_P^2 / (4 r_s)` (avoiding a `2.015–2.031×` coordinate-offset underestimate).
4. **Statistical accounting:** `χ^2 / dof = 0.639` (`p = 0.746`) uses `12` gates and `k_eff = 4` fitted continuous parameters (`dof = 8`).

## Archive Layout

Apply the delta archives sequentially on top of the base archive:
1. `icsf_htn_wave1_23_complete_archive.zip` — Waves 1–23 scripts, numerical outputs, and Monograph v10.
2. `icsf_htn_wave24_delta.zip` — Wave 24 specialist runs (`wave24/`) and Monograph v11.
3. `icsf_htn_wave25_delta.zip` — Wave 25 final closure runs (`wave25/`), Monograph v12 (`monograph_v12/`), and this `README.md`.

## Quick Reproduction Requirements

- **Python:** `python3 >= 3.10`, `numpy`, `scipy`, `matplotlib`, `mpmath`
- **C / OpenMP (optional high-precision engines):** `gcc >= 11` with `-O3 -march=native -fopenmp -lquadmath -lm`
- **LaTeX:** `pdflatex` (standard TeX Live installation)

```bash
cd monograph_v12
pdflatex quantum_gravity_icsf_htn_v12.tex
pdflatex quantum_gravity_icsf_htn_v12.tex
```

## Known Open Theoretical Limits

- Exact covariant Newman–Penrose linearization of a strictly self-consistent rotating Einstein-NED metric (beyond Newman–Janis Hayward) remains an open problem.
- Deriving the `α_R ≈ 10^9` Starobinsky hierarchy from first-principles non-perturbative RG running remains an open question in quantum gravity.
