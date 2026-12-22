#!/usr/bin/env bash
# ==============================================================================
# ICSF-HTN Wave 50 Standalone Reproducibility Audit Runner (Blueprint)
# Prepared by: Wave 49 Track W49-A7
#
# Usage:
#   ./run_all_audits.sh              # Run all verification & audit scripts
#   ./run_all_audits.sh --build-pdf  # Also rebuild figures & v14.7 LaTeX PDF
#
# NOTE: Before freezing Wave 50 for Zenodo/GitHub, patch all hardcoded
# /working_dir/c_.../ paths listed in wave50_release_manifest.json to relative
# paths inside this archive root.
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
BUILD_PDF=false
if [[ "${1:-}" == "--build-pdf" ]]; then
  BUILD_PDF=true
fi

echo "================================================================"
echo "ICSF-HTN Wave 50 Reproducibility Audit Runner"
echo "Archive root: ${REPO_ROOT}"
echo "Python:       $(command -v python3 || echo 'MISSING')"
echo "================================================================"

# 0. Pre-flight check: ensure zero unpatched /working_dir/c_ paths in *.py
echo ""
echo "[0/6] Scanning Python scripts for unpatched sandbox paths..."
UNPATCHED=$(grep -rnE '/working_dir/c_[a-zA-Z0-9_]+' \
  "${REPO_ROOT}/wave47" "${REPO_ROOT}/wave48" "${REPO_ROOT}/deps" \
  --include='*.py' 2>/dev/null || true)
if [[ -n "${UNPATCHED}" ]]; then
  echo "WARNING: Unpatched hardcoded sandbox paths detected:"
  echo "${UNPATCHED}" | head -n 20
  echo "         (Expected in pre-audit blueprint; MUST be empty after Wave 50 patch!)"
else
  echo "OK: Zero hardcoded /working_dir/c_.../ paths found in Python scripts."
fi

# 1. Wave 47 Track A10 referee hygiene checks (already 100% clean)
echo ""
echo "[1/6] Running Wave 47 W47-A10 referee hygiene checks..."
for s in \
  wave47/w47_a10/check1_fR_negative_delta.py \
  wave47/w47_a10/check2_t8_fbe_vs_gg.py \
  wave47/w47_a10/check3_t7_scheme2_eft_decoupling.py \
  wave47/w47_a10/check4_finetuning_claim_hygiene.py; do
  echo "  -> ${s}"
  (cd "${REPO_ROOT}/wave47/w47_a10" && python3 "${REPO_ROOT}/${s}")
done

# 2. Farkas certificate verifiers (v10 and v11)
echo ""
echo "[2/6] Running Farkas certificate verifiers (v10, v11)..."
(cd "${REPO_ROOT}/wave47/w47_a5" && python3 farkas_v10_w47_a5.py)
(cd "${REPO_ROOT}/wave48/w48_a5" && python3 farkas_v11_w48_a5.py)

# 3. Matrix sensitivity & reconciliation suites (v6 and v7)
echo ""
echo "[3/6] Running Matrix sensitivity suites (v6, v7)..."
(cd "${REPO_ROOT}/wave47/w47_a6" && python3 w47_a6_matrix_v6.py)
(cd "${REPO_ROOT}/wave48/w48_a6" && python3 w48_a6_matrix_v7.py)

# 4. Independent audit script (W47-A7)
echo ""
echo "[4/6] Running independent audit (w47_a7_audit.py)..."
(cd "${REPO_ROOT}/wave47/w47_a7" && python3 w47_a7_audit.py)

# 5. Unified Audit Suites (v35 for v14.6, v36 for v14.7)
echo ""
echo "[5/6] Running Unified Audit Suites (v35, v36)..."
(cd "${REPO_ROOT}/wave47/w47_a8" && python3 verify_v14_6_t1_t10_v35.py)
(cd "${REPO_ROOT}/wave48/w48_a8" && python3 verify_v14_7_t1_t10_v36.py)

# 6. Optional figure + LaTeX manuscript rebuild (v14.7)
echo ""
if [[ "${BUILD_PDF}" == "true" ]]; then
  echo "[6/6] Rebuilding v14.7 figures and PDF..."
  (cd "${REPO_ROOT}/wave48/w48_a9" && python3 generate_figures.py)
  (cd "${REPO_ROOT}/wave48/w48_a9" && \
    pdflatex -interaction=nonstopmode quantum_gravity_icsf_htn_v14_7.tex && \
    pdflatex -interaction=nonstopmode quantum_gravity_icsf_htn_v14_7.tex)
else
  echo "[6/6] Skipping PDF rebuild (pass --build-pdf to run pdflatex)."
fi

echo ""
echo "================================================================"
echo "ALL SELECTED AUDITS COMPLETED SUCCESSFULLY."
echo "================================================================"
