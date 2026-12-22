#!/usr/bin/env python3
"""
Wave 50 Track W50-A7: Standalone Zero-Hardcoded-Path Reproducibility Archive Builder.
Assembles intermediate/wave50/repro_pack/ and packages output/icsf_htn_wave50_final_repro_pack.zip.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import zipfile
from pathlib import Path

ROOT = Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d")
STAGE = ROOT / "intermediate" / "wave50" / "repro_pack"
OUT_ZIP = ROOT / "output" / "icsf_htn_wave50_final_repro_pack.zip"

SANDBOX_RE = re.compile(r"/working_dir/c_[a-zA-Z0-9_]+(?:/[^\s\"',)]*)?")


def scrub_sandbox_paths(text: str) -> str:
    """Replace any leftover /working_dir/c_.../ strings inside JSON provenance metadata."""
    def _repl(m: re.Match[str]) -> str:
        val = m.group(0)
        # Keep just the relative basename or tail after /intermediate/
        if "/intermediate/" in val:
            return val.split("/intermediate/", 1)[1]
        parts = val.split("/")
        return "/".join(parts[3:]) if len(parts) > 3 else os.path.basename(val)
    return SANDBOX_RE.sub(_repl, text)


def copy_clean_text(src: Path, dst: Path, scrub: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = src.read_text(encoding="utf-8")
    if scrub:
        text = scrub_sandbox_paths(text)
    dst.write_text(text, encoding="utf-8")


def copy_binary(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def assert_contains_replace(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise ValueError(f"Expected snippet not found in {label}:\n{old}")
    return text.replace(old, new)


def build_archive() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True, exist_ok=True)

    # 1. Vendor dependencies under deps/
    w47_deps = {
        "w47_a1_results.json": Path("/working_dir/c_2bdcb6a54efc9109/w47_a1_results.json"),
        "summary_w47_a2.json": Path("/working_dir/c_e2167a1b726bf04f/w47_a2/summary_w47_a2.json"),
        "w47_a3_summary.json": ROOT / "intermediate/wave47/w47_a3/w47_a3_summary.json",
        "w47_a4_summary.json": Path("/working_dir/c_755fd84704011b71/w47_a4/w47_a4_summary.json"),
        "farkas_v10_summary.json": ROOT / "intermediate/wave47/w47_a5/farkas_v10_summary.json",
        "w47_a6_matrix_v6_results.json": ROOT / "intermediate/wave47/w47_a6/w47_a6_matrix_v6_results.json",
        "w47_a7_results.json": ROOT / "intermediate/wave47/w47_a7/w47_a7_results.json",
    }
    for name, src in w47_deps.items():
        if not src.exists():
            raise FileNotFoundError(f"Missing W47 dep: {src}")
        copy_clean_text(src, STAGE / "deps/w47" / name, scrub=True)

    for d in (100, 300, 1000, 10000):
        copy_binary(
            ROOT / f"intermediate/wave47/w47_a3/w47_a3_grid_D{d}.npz",
            STAGE / f"deps/w47_a3/w47_a3_grid_D{d}.npz",
        )
        copy_binary(
            ROOT / f"intermediate/wave48/w48_a2/w48_a2_grid_D{d}.npz",
            STAGE / f"deps/w48_a2/w48_a2_grid_D{d}.npz",
        )

    copy_clean_text(
        ROOT / "intermediate/wave48/w48_a2/w48_a2_summary.json",
        STAGE / "deps/w48_a2/w48_a2_summary.json",
        scrub=True,
    )
    copy_clean_text(
        ROOT / "intermediate/wave48/w48_a6/w48_a6_matrix_v7_results.json",
        STAGE / "deps/w48_a6/w48_a6_matrix_v7_results.json",
        scrub=True,
    )

    # 2. Patch & stage canonical scripts under scripts/
    scripts_dir = STAGE / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    # 2a. w47_a3_emd_solver.py (already zero hardcoded paths)
    copy_clean_text(
        ROOT / "intermediate/wave47/w47_a3/w47_a3_emd_solver.py",
        scripts_dir / "w47_a3_emd_solver.py",
    )

    # 2b. farkas_v12_w49_a5.py
    t = (ROOT / "intermediate/wave49/w49_a5/farkas_v12_w49_a5.py").read_text(encoding="utf-8")
    t = assert_contains_replace(
        t,
        '"v11_source_file": "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a5/farkas_v11_w48_a5.py",',
        '"v11_source_file": "wave48/w48_a5/farkas_v11_w48_a5.py (archived lineage)",',
        "farkas_v12_w49_a5.py",
    )
    assert "/working_dir/" not in t
    (scripts_dir / "farkas_v12_w49_a5.py").write_text(t, encoding="utf-8")

    # 2c. w49_a6_matrix_v8.py
    t = (ROOT / "intermediate/wave49/w49_a6/w49_a6_matrix_v8.py").read_text(encoding="utf-8")
    t = assert_contains_replace(
        t,
        """V7_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a6"
V7_JSON_PATH = os.path.join(V7_DIR, "w48_a6_matrix_v7_results.json")
V7_PY_PATH = os.path.join(V7_DIR, "w48_a6_matrix_v7.py")
W48_A2_SUMMARY_PATH = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a2/w48_a2_summary.json"

OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave49/w49_a6\"""",
        """from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
V7_DIR = str(REPO_ROOT / "deps" / "w48_a6")
V7_JSON_PATH = os.path.join(V7_DIR, "w48_a6_matrix_v7_results.json")
V7_PY_PATH = os.path.join(V7_DIR, "w48_a6_matrix_v7.py")
W48_A2_SUMMARY_PATH = str(REPO_ROOT / "deps" / "w48_a2" / "w48_a2_summary.json")

OUT_DIR = str(REPO_ROOT / "outputs" / "w49_a6")""",
        "w49_a6_matrix_v8.py",
    )
    t = scrub_sandbox_paths(t)
    assert "/working_dir/" not in t
    (scripts_dir / "w49_a6_matrix_v8.py").write_text(t, encoding="utf-8")

    # 2d. w49_a2_analysis.py
    t = (ROOT / "intermediate/wave49/w49_a2/w49_a2_analysis.py").read_text(encoding="utf-8")
    t = assert_contains_replace(
        t,
        """W47_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a3"
W48_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a2"
OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave49/w49_a2\"""",
        """from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
W47_DIR = str(Path(__file__).resolve().parent)
W48_DIR = str(REPO_ROOT / "deps" / "w48_a2")
OUT_DIR = str(REPO_ROOT / "outputs" / "w49_a2")""",
        "w49_a2_analysis.py",
    )
    t = scrub_sandbox_paths(t)
    assert "/working_dir/" not in t
    (scripts_dir / "w49_a2_analysis.py").write_text(t, encoding="utf-8")

    # 2e. w49_a3_t7_fN_xlzd_closure.py
    t = (ROOT / "intermediate/wave49/w49_a3/w49_a3_t7_fN_xlzd_closure.py").read_text(encoding="utf-8")
    t = assert_contains_replace(
        t,
        'OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave49/w49_a3"',
        'from pathlib import Path\nREPO_ROOT = Path(__file__).resolve().parents[1]\nOUT_DIR = str(REPO_ROOT / "outputs" / "w49_a3")',
        "w49_a3_t7_fN_xlzd_closure.py",
    )
    t = scrub_sandbox_paths(t)
    assert "/working_dir/" not in t
    (scripts_dir / "w49_a3_t7_fN_xlzd_closure.py").write_text(t, encoding="utf-8")

    # 2f. verify_v14_7_t1_t10_v36.py
    t = (ROOT / "intermediate/wave48/w48_a8/verify_v14_7_t1_t10_v36.py").read_text(encoding="utf-8")
    t = assert_contains_replace(
        t,
        """W47_PATHS = {
    "W47_A1_fBE": Path("/working_dir/c_2bdcb6a54efc9109/w47_a1_results.json"),
    "W47_A2_R3": Path("/working_dir/c_e2167a1b726bf04f/w47_a2/summary_w47_a2.json"),
    "W47_A3_EMD": Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a3/w47_a3_summary.json"),
    "W47_A4_T7": Path("/working_dir/c_755fd84704011b71/w47_a4/w47_a4_summary.json"),
    "W47_A5_Farkas": Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a5/farkas_v10_summary.json"),
    "W47_A6_Matrix": Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a6/w47_a6_matrix_v6_results.json"),
    "W47_A7_T9": Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a7/w47_a7_results.json"),
}""",
        """REPO_ROOT = Path(__file__).resolve().parents[1]
DEPS_W47 = REPO_ROOT / "deps" / "w47"
W47_PATHS = {
    "W47_A1_fBE": DEPS_W47 / "w47_a1_results.json",
    "W47_A2_R3": DEPS_W47 / "summary_w47_a2.json",
    "W47_A3_EMD": DEPS_W47 / "w47_a3_summary.json",
    "W47_A4_T7": DEPS_W47 / "w47_a4_summary.json",
    "W47_A5_Farkas": DEPS_W47 / "farkas_v10_summary.json",
    "W47_A6_Matrix": DEPS_W47 / "w47_a6_matrix_v6_results.json",
    "W47_A7_T9": DEPS_W47 / "w47_a7_results.json",
}""",
        "verify_v14_7_t1_t10_v36.py W47_PATHS",
    )
    t = assert_contains_replace(
        t,
        '"upgraded_from": "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a8/verify_v14_6_t1_t10_v35.py (v3.5)",',
        '"upgraded_from": "wave47/w47_a8/verify_v14_6_t1_t10_v35.py (v3.5)",',
        "verify_v14_7_t1_t10_v36.py upgraded_from",
    )
    t = assert_contains_replace(
        t,
        'out_path = Path(__file__).parent / "suite_v36_report.json"',
        'out_dir = REPO_ROOT / "outputs" / "w48_a8"\n    out_dir.mkdir(parents=True, exist_ok=True)\n    out_path = out_dir / "suite_v36_report.json"',
        "verify_v14_7_t1_t10_v36.py out_path",
    )
    assert "/working_dir/" not in t
    (scripts_dir / "verify_v14_7_t1_t10_v36.py").write_text(t, encoding="utf-8")

    # 3. Manuscript, figure generator, compiled PDF, and prebuilt figures
    ms_dir = STAGE / "manuscript"
    ms_dir.mkdir(parents=True, exist_ok=True)
    copy_clean_text(
        ROOT / "intermediate/wave49/w49_a9/quantum_gravity_icsf_htn_v14_8.tex",
        ms_dir / "quantum_gravity_icsf_htn_v14_8.tex",
        scrub=True,
    )
    copy_binary(
        ROOT / "intermediate/wave49/w49_a9/quantum_gravity_icsf_htn_v14_8.pdf",
        ms_dir / "quantum_gravity_icsf_htn_v14_8.pdf",
    )
    for fig in (
        "fig1_higgs_funnel.pdf",
        "fig2_pactlb_ns_r.pdf",
        "fig3_emd_closure_weinberg.pdf",
        "fig4_multimessenger_heatmap.pdf",
    ):
        copy_binary(ROOT / "intermediate/wave49/w49_a9" / fig, ms_dir / fig)

    gen = (ROOT / "intermediate/wave49/w49_a9/generate_figures.py").read_text(encoding="utf-8")
    gen = assert_contains_replace(
        gen,
        """OUT_DIR = '/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave49/w49_a9'
W48_A2_JSON = '/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a2/w48_a2_summary.json'""",
        """from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = str(Path(__file__).resolve().parent)
W48_A2_JSON = str(REPO_ROOT / 'deps' / 'w48_a2' / 'w48_a2_summary.json')""",
        "generate_figures.py",
    )
    gen = scrub_sandbox_paths(gen)
    assert "/working_dir/" not in gen
    (ms_dir / "generate_figures.py").write_text(gen, encoding="utf-8")

    # 4. Placeholder outputs directory
    (STAGE / "outputs").mkdir(parents=True, exist_ok=True)
    (STAGE / "outputs" / ".gitkeep").write_text("", encoding="utf-8")

    # 5. README_REPRO.md
    readme = """# ICSF-HTN Wave 50 Final Standalone Reproducibility Archive

Frozen, self-contained, **zero-hardcoded-path** reproducibility archive for the **ICSF-HTN v14.8** manuscript release (`quantum_gravity_icsf_htn_v14_8.pdf`).

Prepared by **Wave 50 Track W50-A7 (Final Freeze)**.

## Directory Layout

```text
icsf_htn_wave50_final_repro_pack/
├── README_REPRO.md                          # This guide
├── run_all_audits.sh                        # One-command full verification runner
├── SHA256SUMS.txt                           # SHA-256 checksums for all archived files
├── scripts/                                 # Zero-hardcoded-path canonical audit scripts
│   ├── farkas_v12_w49_a5.py                 # Exact rational Farkas certificate suite v12
│   ├── w49_a6_matrix_v8.py                  # Full tension/correlation Matrix v8
│   ├── w47_a3_emd_solver.py                 # EMD survival-boundary solver library
│   ├── w49_a2_analysis.py                   # EMD closure analysis (reads deps/w48_a2/)
│   ├── w49_a3_t7_fN_xlzd_closure.py         # T7 f_N / XLZD absolute closure analysis
│   └── verify_v14_7_t1_t10_v36.py           # Unified Audit Suite v3.6 (T1-T10 + W47 sync)
├── deps/                                    # Vendored JSON & NPZ dependencies
│   ├── w47/                                 # 7 locked Wave 47 summary JSON files
│   ├── w47_a3/                              # 4 Wave 47 EMD NPZ grids (D=100..10000)
│   ├── w48_a2/                              # 4 Wave 48 EMD closure NPZ grids + summary JSON
│   └── w48_a6/                              # Matrix v7 baseline results JSON
├── manuscript/                              # Latest v14.8 manuscript & figure generator
│   ├── quantum_gravity_icsf_htn_v14_8.tex
│   ├── quantum_gravity_icsf_htn_v14_8.pdf
│   ├── generate_figures.py
│   ├── fig1_higgs_funnel.pdf
│   ├── fig2_pactlb_ns_r.pdf
│   ├── fig3_emd_closure_weinberg.pdf
│   └── fig4_multimessenger_heatmap.pdf
└── outputs/                                 # Created/populated by run_all_audits.sh
```

## Requirements

- **OS:** Linux / macOS (POSIX shell)
- **Python:** `python3 >= 3.10` with `numpy`, `scipy`, `matplotlib`, `mpmath`, `sympy`
- **Optional (LaTeX rebuild):** `pdflatex` (TeX Live)

```bash
python3 -m pip install --upgrade numpy scipy matplotlib mpmath sympy
```

## Quick Start

1. Verify archive integrity:
   ```bash
   sha256sum -c SHA256SUMS.txt
   ```
2. Run all bundled audits end-to-end:
   ```bash
   chmod +x run_all_audits.sh
   ./run_all_audits.sh
   ```
3. Optional — regenerate figures and rebuild the v14.8 PDF:
   ```bash
   ./run_all_audits.sh --build-pdf
   ```

All scripts resolve paths strictly relative to `Path(__file__).resolve()`, with zero external or sandbox path dependencies.
"""
    (STAGE / "README_REPRO.md").write_text(readme, encoding="utf-8")

    # 6. run_all_audits.sh
    runner = """#!/usr/bin/env bash
# ==============================================================================
# ICSF-HTN Wave 50 Final Standalone Reproducibility Audit Runner
# Track: W50-A7 (Final Freeze)
#
# Usage:
#   ./run_all_audits.sh              # Run all verification & audit scripts
#   ./run_all_audits.sh --build-pdf  # Also rebuild figures & v14.8 LaTeX PDF
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${REPO_ROOT}/scripts:${PYTHONPATH:-}"
BUILD_PDF=false
if [[ "${1:-}" == "--build-pdf" ]]; then
  BUILD_PDF=true
fi

START_TS=$(date +%s)

echo "================================================================"
echo "ICSF-HTN Wave 50 Final Reproducibility Audit Runner"
echo "Archive root: ${REPO_ROOT}"
echo "Python:       $(command -v python3 || echo 'MISSING')"
echo "================================================================"

# 0. Pre-flight check: zero hardcoded sandbox paths
echo ""
echo "[0/6] Scanning .py, .sh, .tex files for hardcoded sandbox paths..."
NEEDLE="/working""_dir/"
BAD_PATHS=$(grep -rn "${NEEDLE}" "${REPO_ROOT}" \
  --include='*.py' --include='*.sh' --include='*.tex' || true)
if [[ -n "${BAD_PATHS}" ]]; then
  echo "FAIL: Hardcoded sandbox paths detected:"
  echo "${BAD_PATHS}"
  exit 1
fi
echo "PASS: Zero hardcoded sandbox paths found."

mkdir -p "${REPO_ROOT}/outputs/w49_a5" \
         "${REPO_ROOT}/outputs/w49_a6" \
         "${REPO_ROOT}/outputs/w49_a2" \
         "${REPO_ROOT}/outputs/w49_a3" \
         "${REPO_ROOT}/outputs/w48_a8"

# 1. Exact rational Farkas certificate suite v12
echo ""
echo "[1/6] Running Farkas v12 (farkas_v12_w49_a5.py)..."
(cd "${REPO_ROOT}/outputs/w49_a5" && python3 "${REPO_ROOT}/scripts/farkas_v12_w49_a5.py")

# 2. Matrix v8 sensitivity & reconciliation suite
echo ""
echo "[2/6] Running Matrix v8 (w49_a6_matrix_v8.py)..."
(cd "${REPO_ROOT}/outputs/w49_a6" && python3 "${REPO_ROOT}/scripts/w49_a6_matrix_v8.py")

# 3. EMD closure analysis (imports w47_a3_emd_solver.py)
echo ""
echo "[3/6] Running EMD closure analysis (w49_a2_analysis.py)..."
(cd "${REPO_ROOT}/outputs/w49_a2" && python3 "${REPO_ROOT}/scripts/w49_a2_analysis.py")

# 4. T7 f_N / XLZD absolute closure
echo ""
echo "[4/6] Running T7 f_N / XLZD closure (w49_a3_t7_fN_xlzd_closure.py)..."
(cd "${REPO_ROOT}/outputs/w49_a3" && python3 "${REPO_ROOT}/scripts/w49_a3_t7_fN_xlzd_closure.py")

# 5. Unified Audit Suite v3.6 (T1-T10 + W47 sync)
echo ""
echo "[5/6] Running Unified Audit Suite v3.6 (verify_v14_7_t1_t10_v36.py)..."
(cd "${REPO_ROOT}/outputs/w48_a8" && python3 "${REPO_ROOT}/scripts/verify_v14_7_t1_t10_v36.py")

# 6. Optional figure + LaTeX manuscript rebuild (v14.8)
echo ""
if [[ "${BUILD_PDF}" == "true" ]]; then
  echo "[6/6] Rebuilding v14.8 figures and PDF..."
  (cd "${REPO_ROOT}/manuscript" && python3 generate_figures.py)
  (cd "${REPO_ROOT}/manuscript" && \
    pdflatex -interaction=nonstopmode quantum_gravity_icsf_htn_v14_8.tex && \
    pdflatex -interaction=nonstopmode quantum_gravity_icsf_htn_v14_8.tex)
else
  echo "[6/6] Running figure generator check (skipping pdflatex; pass --build-pdf to compile PDF)..."
  (cd "${REPO_ROOT}/manuscript" && python3 generate_figures.py)
fi

END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))

echo ""
echo "================================================================"
echo "ALL 6/6 AUDIT STAGES COMPLETED SUCCESSFULLY in ${ELAPSED}s."
echo "================================================================"
"""
    sh_path = STAGE / "run_all_audits.sh"
    sh_path.write_text(runner, encoding="utf-8")
    sh_path.chmod(sh_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # 7. SHA256SUMS.txt
    lines = []
    all_files = sorted(p for p in STAGE.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    for p in all_files:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = p.relative_to(STAGE).as_posix()
        lines.append(f"{h}  {rel}")
    (STAGE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 8. Build ZIP archive
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
    zip_files = sorted(p for p in STAGE.rglob("*") if p.is_file())
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in zip_files:
            arcname = p.relative_to(STAGE).as_posix()
            zf.write(p, arcname=arcname)

    size_bytes = OUT_ZIP.stat().st_size
    print(f"Built {OUT_ZIP}")
    print(f"  File count: {len(zip_files)}")
    print(f"  ZIP size:   {size_bytes} bytes ({size_bytes / 1024 / 1024:.2f} MiB)")


if __name__ == "__main__":
    build_archive()
