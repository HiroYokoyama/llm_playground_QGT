# External Audit Guide — Paper v14 (`quantum_gravity_icsf_htn_v14.pdf`)

**Build:** Wave 41, Track A9 (2026-12-22)  
**Scope:** Standalone reproducible audit package for W40-A10 defect fixes and external-review de-hyping.

---

## 1. File Manifest

| File | Role |
|---|---|
| `verify_and_generate_figs.py` | Self-contained Python script verifying W40-A10 numbers, exact rational Farkas certificate (Theorem T8), and generating all 3 vector PDF figures. |
| `verification_report_v14.json` | Machine-readable JSON output emitted by `verify_and_generate_figs.py`. |
| `fig1_cmb_phase_diagram.pdf` | Vector PDF: CMB $(n_s, r_{0.05})$ phase diagram with pipeline-compatibility framing and 4D EGB topological caveat. |
| `fig2_seesaw_ew_dm_coupled.pdf` | Vector PDF: Coupled seesaw–EW–flavor diagram with exact $T_\mu$, $T_\tau$, DI floor, $M_R^{\rm act}$, and $M_R^{\max}$. |
| `fig3_2050_roadmap_stealth_floor.pdf` | Vector PDF: Tiered $\Delta N_{\rm eff}$ roadmap vs. CMB-S4 ($\sigma = 0.030$). |
| `quantum_gravity_icsf_htn_v14.tex` | Paper v14 LaTeX source. |
| `quantum_gravity_icsf_htn_v14.pdf` | Compiled 2-pass `pdflatex` manuscript (verified zero errors, warnings, undefined references, hyperref warnings, or overfull/underfull boxes). |
| `EXTERNAL_AUDIT_GUIDE.md` | This document. |

---

## 2. Exact Reproducibility Commands

From inside the package directory:

```bash
# Step 1: Verify exact numbers, Farkas certificate (over Q), and regenerate figures
python3 verify_and_generate_figs.py

# Step 2: Compile Paper v14 (2 passes)
pdflatex -interaction=nonstopmode quantum_gravity_icsf_htn_v14.tex
pdflatex -interaction=nonstopmode quantum_gravity_icsf_htn_v14.tex

# Step 3: Check log for errors, warnings, undefined references, hyperref warnings, or boxes
grep -E "Error|Warning|Undefined|Overfull|Underfull|Missing" quantum_gravity_icsf_htn_v14.log || echo "CLEAN BUILD"
```

---

## 3. W40-A10 Defect Fixes Checklist

### 3.1 Fix 1 — Theorem T9 Flavor-Equilibration Boundaries
- Equation: $\Gamma_\alpha(T_\alpha) = \kappa_\alpha y_\alpha^2 T_\alpha = H(T_\alpha) = \sqrt{\pi^2 g_*/90}\,T_\alpha^2 / M_{\rm Pl}^*$.
- Parameters: $M_{\rm Pl}^* = 2.435\times 10^{18}\text{ GeV}$, $g_* = 106.75$, $\kappa_\alpha = 5.0\times 10^{-3}$, $v_{\rm EW} = 174.104\text{ GeV}$, $m_\tau = 1.77686\text{ GeV}$, $m_\mu = 0.1056583755\text{ GeV}$.
- Verified boundaries:
  - $T_\tau = 3.71\times 10^{11}\text{ GeV}$ (1-flavor $\leftrightarrow$ 2-flavor)
  - $T_\mu = 1.31\times 10^{9}\text{ GeV}$ (2-flavor $\leftrightarrow$ 3-flavor)
- Cross-check: $T_\tau / T_\mu = 283.21$ vs. $(m_\tau / m_\mu)^2 = 282.81$ ($0.14\%$ rounding difference).

### 3.2 Fix 2 — Theorem T9 Scale Disambiguation
Three distinct scales are separated throughout text, Table~\ref{tab:t9-scales}, and Figure~\ref{fig:fig2}:
1. **Davidson–Ibarra (DI) floor:** $M_{R,1} \gtrsim 5.0\times 10^{8}\text{ GeV}$ (lower bound, vanilla unflavored hierarchical limit).
2. **Seesaw activation threshold:** $M_R^{\rm act} = 2.9\times 10^{14}\text{ GeV}$ (implied $y_\nu = 0.6916$ at $m_\nu = 0.05\text{ eV}$).
3. **Full 2-loop collision ceiling:** $M_R^{\max} = 1.230\times 10^{15}\text{ GeV}$ (implied $y_\nu = 1.4244$ at $m_\nu = 0.05\text{ eV}$; ratio $M_R^{\max}/M_R^{\rm act} = 4.241$).

### 3.3 Fix 3 — Theorem T10 $\Delta N_{\rm eff}$ Statistical Tiering
- Equation: $\Delta N_{\rm eff} = \frac{4}{7}\, g_X \left(\frac{43/4}{g_{*s}}\right)^{4/3}$ at $g_{*s} = 106.75$, giving unit factor $0.026772$.
- CMB-S4 benchmark uncertainty: $\sigma(\Delta N_{\rm eff}) = 0.030$.
- Tiers:
  - Real scalar / Goldstone ($g_X = 1$): **$0.0268$ [$0.89\sigma$]** (stealth floor)
  - Weyl fermion ($g_X = 7/4$): **$0.0469$ [$1.56\sigma$]**
  - Complex scalar / massless vector ($g_X = 2$): **$0.0535$ [$1.78\sigma$]**
  - Dirac fermion ($g_X = 7/2$): **$0.0937$ [$3.12\sigma$]**
  - Three Weyl fermions ($g_X = 21/4$): **$0.1406$ [$4.69\sigma$]**

---

## 4. Theorem T8 (Farkas LP) — What Is Exact vs. What Is Assumed

- **Exact over $\mathbb{Q}$ (`fractions.Fraction`):**
  For $Ax \le b,\; x \ge 0$ with
  $$A = \begin{pmatrix}-2&-1&0\\1&0&-1\\0&1&2\end{pmatrix},\quad b = \begin{pmatrix}-1\\0\\0\end{pmatrix},$$
  the dual vector $y = (1/2, 1, 1/2)^\top$ satisfies $y \ge 0$, $y^\top A = (0,0,0) \ge 0$, and $y^\top b = -1/2 < 0$. This certifies infeasibility of the linearized polytope with zero floating-point error.
- **Model-dependent physics inputs (NOT proven by Farkas):**
  1. Nonnegativity of effective couplings ($x_i \ge 0$).
  2. Single-mediator EFT truncation linking $c_T \le c_R$ (Row 2).
  3. First-order linearization around threshold matching (Row 1).
  4. Standard adiabatic cosmological history with no late-time entropy injection (Row 3).

---

## 5. External-Review Tone & Scope Audit

- **Zero self-assigned referee scores:** Removed all numeric self-grades.
- **No QG-candidate ``death'' phrasing:** Replaced with *Pipeline-Compatibility Scope* (FQG, IDG, ASQG, Regge Calculus).
- **4D EGB topological caveat:** Explicitly notes that the Gauss–Bonnet term is a total derivative in strictly $D=4$ without singular rescaling $\alpha \to \alpha/(D-4)$.

---

## 6. Known Limitations / Open Gaps for External Reviewers

1. The full non-local form-factor RG flows for IDG and higher-order truncations in ASQG are **not** numerically re-solved inside this standalone verification script.
2. The `fig1_cmb_phase_diagram.pdf` Planck+BK18 contours are plotted as illustrative reference ellipses; exact posterior chains should be substituted for publication-final likelihood fits.
3. The 2-loop collision ceiling $M_R^{\max} = 1.230\times 10^{15}\text{ GeV}$ is taken as the W40-A10 reference benchmark and plotted explicitly in `fig2_seesaw_ew_dm_coupled.pdf`; the full 2-loop RGE integration script is outside this minimal standalone package.
