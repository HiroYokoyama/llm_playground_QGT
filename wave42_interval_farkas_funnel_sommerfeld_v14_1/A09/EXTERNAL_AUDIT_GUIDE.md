# External Audit Guide — Paper v14.1 (`quantum_gravity_icsf_htn_v14_1.pdf`)

**Build:** Wave 42, Track A9 (2026-12-22)  
**Scope:** Standalone reproducible audit package synchronizing all four Wave 41 reconciliations into Paper v14.1.

---

## 1. File Manifest

| File | Role |
|---|---|
| `verify_and_generate_figs_v14_1.py` | Self-contained Python script verifying locked Wave 41 benchmarks, exact rational Farkas certificate (Theorem T8), and regenerating all 3 vector PDF figures. |
| `verification_report_v14_1.json` | Machine-readable JSON output emitted by `verify_and_generate_figs_v14_1.py`. |
| `fig1_cmb_phase_diagram.pdf` | Vector PDF: CMB $(n_s, r_{0.05})$ diagram with P-ACT-LB/ACT-DR6 95% CL band, $w_{\rm reh}=1$ stiff-reheating rescue arrow, and 4D EGB topological/UV-completion caveat. |
| `fig2_seesaw_ew_dm_coupled.pdf` | Vector PDF: Coupled seesaw–EW–flavor diagram with 1-loop RG boundaries ($T_\mu$, $T_\tau$, ~1-decade transition bands), 2-flavor thermal floor, corrected $y_\nu = 0.1y_t$ vs. $1.58y_t$, strict vs. metastability $M_R^{\max}$, and $3.70\text{ GeV}$ Higgs funnel note. |
| `fig3_2050_roadmap_stealth_floor.pdf` | Vector PDF: Tiered $\Delta N_{\rm eff}$ roadmap vs. CMB-S4 ($\sigma = 0.030$) with synchronized T7 Gondolo–Gelmini benchmark inset. |
| `quantum_gravity_icsf_htn_v14_1.tex` | Paper v14.1 LaTeX source. |
| `quantum_gravity_icsf_htn_v14_1.pdf` | Compiled 2-pass `pdflatex` manuscript (verified 0 errors, 0 warnings, 0 undefined references, 0 hyperref warnings, 0 overfull/underfull boxes). |
| `EXTERNAL_AUDIT_GUIDE.md` | This document. |

---

## 2. Exact Reproducibility Commands

```bash
# Step 1: Verify exact numbers, Farkas certificate (over Q), and regenerate figures
python3 verify_and_generate_figs_v14_1.py

# Step 2: Compile Paper v14.1 (2 passes)
pdflatex -interaction=nonstopmode quantum_gravity_icsf_htn_v14_1.tex
pdflatex -interaction=nonstopmode quantum_gravity_icsf_htn_v14_1.tex

# Step 3: Verify clean log
grep -E "Error|Warning|Undefined|Overfull|Underfull|Missing" quantum_gravity_icsf_htn_v14_1.log || echo "CLEAN BUILD"
```

---

## 3. Synchronized Wave 41 Reconciliations (v14 → v14.1)

### 3.1 T7 — Locked Relativistic Gondolo–Gelmini Benchmark
- Thermal relic cross section: $\langle\sigma v\rangle_0 = 2.2386 \times 10^{-26}\text{ cm}^3/\text{s}$ (true relativistic Gondolo–Gelmini integral).
- Direct-detection cross section at $m_S = 20\text{ TeV}$: $\sigma_{\rm SI}(20\text{ TeV}) = 8.9468 \times 10^{-46}\text{ cm}^2$ (replaces rejected W39-A4 value $1.042 \times 10^{-45}\text{ cm}^2$, a $-14.14\%$ shift).
- Hadronic scalar form-factor uncertainty band: $f_N \in [0.28, 0.32]$ ($\pm 13.8\%$ on $\sigma_{\rm SI} \propto f_N^2$).
- LZ-2024 critical mass: $m_S^{\rm crit} = 14.7\text{--}17.0\text{ TeV}$ (exact crossings $14.694\text{--}17.049\text{ TeV}$ across $C_{\rm LZ} \in [5.2, 6.0]\times 10^{-47}/\text{TeV}$).
- Unitarity ceilings (W41 relativistic): $40.04\text{ TeV}$ ($\lambda_{HS}=4\pi$), $79.12\text{ TeV}$ ($\lambda_{HS}=8\pi$), Griest–Kamionkowski $120.28\text{ TeV}$.

### 3.2 T9 — Exact 1-Loop RG Flavor Boundaries & Scale Separation
- Exact 1-loop RG boundaries (W41-A1, with ~1-decade transition bands):
  - $T_\tau = 3.530 \times 10^{11}\text{ GeV}$ (1-flavor $\leftrightarrow$ 2-flavor; vs. v14 pole-anchored $3.71\times 10^{11}\text{ GeV}$)
  - $T_\mu = 1.267 \times 10^{9}\text{ GeV}$ (2-flavor $\leftrightarrow$ 3-flavor; vs. v14 pole-anchored $1.31\times 10^{9}\text{ GeV}$)
  - $T_e = 2.907 \times 10^{4}\text{ GeV}$
- 2-flavor thermal floor: $M_{1,\min}^{2\rm fl} = 2.889 \times 10^{9}\text{ GeV}$ (cf. 1-fl $7.858\times 10^9$, 3-fl $3.918\times 10^9$, DI no-washout $6.479\times 10^8$, DI strong-washout $K_{\rm atm}=46.81$: $1.327\times 10^{11}\text{ GeV}$).
- Corrected $y_\nu = 0.1\,y_t$ activation scale: $1.16 \times 10^{12}\text{ GeV}$ (running $y_t = 0.4385$; $5.30\times 10^{12}\text{ GeV}$ at $m_Z$), contrasted with $2.90 \times 10^{14}\text{ GeV}$ which implies $y_\nu = 0.6916 = 1.58\,y_t$.
- Explicit separation of strict stability ($\lambda_H > 0$, excluded at high $y_\nu$ without extra scalar stabilization) vs. metastability ($\lambda_H \ge -0.065$, W40-A5 $M_R^{\max} = 3.136\times 10^{14}\text{ GeV}$ at $\lambda_{H\phi}=0$ and $1.230\times 10^{15}\text{ GeV}$ at $\lambda_{H\phi}=0.59$).

### 3.3 T8, Higgs Resonance Funnel & Stiff-Reheating Caveats
- Exact $\mathbb{Q}$-rational Farkas dual (reduced polytope): $y = (1/2, 1, 1/2)^\top$, $y^\top A = (0,0,0)$, $y^\top b = -1/2 < 0$. Cross-referenced with W41-A8 full-system dual $y = (1,1,0,0)^\top$, $y^\top b = -569/5000 = -0.1138 < 0$.
- Direct nonlinear DE audit (W41-A3): narrow **$3.70\text{ GeV}$ Higgs resonance funnel** ($m_S \in [58.9, 62.6]\text{ GeV}$) survives **ONLY under metastability** ($\lambda_H^{\min} = -0.0163$; excluded under strict $\lambda_H > 0$ with violation $+0.326$). All non-funnel regimes are infeasible ($V_{\max}^* \in [0.822, 0.855]$).
- Stiff-reheating caveat (W41-A5): $w_{\rm reh} = 1$ (kination) raises $n_s$ into the P-ACT-LB/ACT-DR6 ($0.9743 \pm 0.0034$) 95% CL window, separating CMB-only exclusions from particle-physics-driven bounds.

### 3.4 T10 — $\Delta N_{\rm eff}$ Tiering (W41-A7 Verified)
- Exact prefactor at $g_{*s} = 106.75$: $0.026772\,g_X$.
- Real scalar ($g_X=1$): $0.0268$ [$0.89\sigma$ S4, $1.91\sigma$ HD] (stealth floor).
- Weyl fermion ($7/4$): $0.0469$ [$1.56\sigma$ S4, $3.35\sigma$ HD].
- Complex scalar / vector ($2$): $0.0535$ [$1.78\sigma$ S4, $3.82\sigma$ HD].
- Dirac fermion ($7/2$): $0.0937$ [$3.12\sigma$ S4, $6.69\sigma$ HD].
- Three Weyl fermions ($21/4$): $0.1406$ [$4.69\sigma$ S4, $10.04\sigma$ HD].

### 3.5 Complete UV-Compatibility Scope (W41-A6)
- Zero "killed/refuted" overclaims and zero internal LLM scores.
- All 5 candidates (FQG, IDG, ASQG, String/Regge Virasoro–Shapiro $c_{\rm VS}=2\zeta(3)$, and 4D EGB topological/$\Lambda_7/H_*\sim 30\text{--}82$ completion) list verified pipeline obstructions alongside named literature loopholes.

---

## 4. Known Open Gaps for External Reviewers
1. Full non-local FRG/form-factor RG integration beyond $R^2+C^2$ truncations for ASQG and IDG is outside this standalone script.
2. Planck+BK18 contours in `fig1_cmb_phase_diagram.pdf` are illustrative reference ellipses; exact MCMC posterior chains should replace them for publication-final fits.
3. Independent 2-loop RGE re-integration quantifying the strict-stability ($\lambda_H > 0$) $M_R^{\max}$ curve alongside the W40-A5 metastability benchmarks ($3.136\times 10^{14}$ and $1.230\times 10^{15}\text{ GeV}$) remains external to this minimal standalone build.
