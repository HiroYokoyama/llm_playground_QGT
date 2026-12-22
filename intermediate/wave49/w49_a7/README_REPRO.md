# ICSF-HTN Wave 50 Frozen Reproducibility Archive

Standalone reproducibility blueprint prepared by **Wave 49 Track W49-A7** for the **ICSF-HTN** manuscript release (`quantum_gravity_icsf_htn_v14_7.pdf`).

> **Pre-Audit Status: `PARTIAL`**  
> All **68** canonical Wave 47/48/output files (`4.63 MB`) and all **12** referenced cross-conversation dependency files (`0.44 MB`) exist on disk and are SHA-256 verified in `wave50_release_manifest.json`.  
> However, **24/68** canonical files (**16/21** Python scripts) and **2/12** external dependency files (**1/3** Python scripts) currently contain hardcoded `/working_dir/c_.../` sandbox paths that **must be patched to archive-relative paths** before freezing the public Zenodo/GitHub ZIP.

---

## Archive Directory Layout (Target Wave 50 Freeze)

```text
icsf_htn_wave50_repro/
├── README_REPRO.md                  # This guide
├── run_all_audits.sh                # One-command reproduction & verification runner
├── wave50_release_manifest.json     # Full file inventory, sizes, SHA-256 hashes & path audit
├── deps/                            # Vendored Wave 46/47 cross-conversation dependencies (12 files)
│   ├── w46/                         # 9 files from legacy Wave 46 track sandboxes
│   └── w47/                         # 3 files from Wave 47 track sandboxes
├── wave47/                          # 39 canonical Wave 47 artifacts (2.20 MB)
│   ├── w47_a3/                      # EMD survival-boundary solver, scans, NPZ grids, summary
│   ├── w47_a5/                      # Farkas v10 certificate generator & verified JSON certificates
│   ├── w47_a6/                      # Matrix v6 CSVs, script & JSON results
│   ├── w47_a7/                      # Independent W47-A7 audit script & results
│   ├── w47_a8/                      # Unified Audit Suite v35 (v14.6 T1–T10)
│   ├── w47_a9/                      # Figures, LaTeX source & compiled v14.6 PDF
│   └── w47_a10/                     # Referee hygiene checks 1–4 & report (ALL CLEAN)
├── wave48/                          # 27 canonical Wave 48 artifacts (1.62 MB)
│   ├── w48_a2/                      # Closure scan scripts, NPZ grids & summary
│   ├── w48_a5/                      # Farkas v11 certificate generator & verified JSON certificates
│   ├── w48_a6/                      # Matrix v7 CSVs, script & JSON results
│   ├── w48_a8/                      # Unified Audit Suite v36 (v14.7 T1–T10)
│   └── w48_a9/                      # Figures, LaTeX source & compiled v14.7 PDF
└── output/
    ├── quantum_gravity_icsf_htn_v14_7.pdf
    └── README.md
```

*Excluded from slim archive:* 28 build-cache/auxiliary files (`__pycache__/*.pyc`, `*.aux`, `*.log`, `*.out`, `ms_page-*.png`, `pdflatex_pass*.log`) and 53 historical/superseded `output/` files (`266.14 MB`).

---

## Requirements

- **OS:** Linux / macOS (POSIX shell)
- **Python:** `python3 >= 3.10` with `numpy`, `scipy`, `matplotlib`, `mpmath`
- **Optional (Manuscript rebuild):** `pdflatex` (standard TeX Live installation)

Install Python dependencies:

```bash
python3 -m pip install --upgrade numpy scipy matplotlib mpmath
```

---

## Quick Start (After Wave 50 Path Patching)

1. Verify archive integrity against SHA-256 hashes:
   ```bash
   python3 - << 'EOF'
   import hashlib, json
   from pathlib import Path
   m = json.loads(Path("wave50_release_manifest.json").read_text())
   for entry in m["files"] + m["external_cross_conversation_deps"]:
       p = Path(entry["archive_relpath"])
       h = hashlib.sha256(p.read_bytes()).hexdigest()
       assert h == entry["sha256"], f"MISMATCH: {p}"
   print(f"Verified {len(m['files']) + len(m['external_cross_conversation_deps'])} files OK.")
   EOF
   ```
   *(Note: once Wave 50 patches hardcoded paths, regenerate `wave50_release_manifest.json` so SHA-256 hashes reflect the patched frozen files.)*

2. Run all verification and audit suites:
   ```bash
   chmod +x run_all_audits.sh
   ./run_all_audits.sh
   ```

3. Optional — rebuild the v14.7 manuscript PDF:
   ```bash
   ./run_all_audits.sh --build-pdf
   ```

---

## Mandatory Wave 50 Path-Patching Checklist

Before packaging the final ZIP, Wave 50 **must** replace hardcoded `/working_dir/c_.../` paths using `Path(__file__).resolve().parent` (or `REPO_ROOT = Path(__file__).resolve().parents[2]`):

### Priority 1: Cross-Conversation Dependencies (8 canonical + 2 external files)
- `wave47/w47_a5/farkas_v10_w47_a5.py` (+ metadata in `farkas_v10_certificates.json`, `farkas_v10_summary.json`): replace `/working_dir/c_f39ad8f0279b872b/farkas_v9_w46_a5.py` → `deps/w46/farkas_v9_w46_a5.py`.
- `wave47/w47_a7/w47_a7_audit.py`: replace `/working_dir/c_a80a24965b342357/w46_a6_analysis.py` → `deps/w46/w46_a6_analysis.py`.
- `wave47/w47_a8/verify_v14_6_t1_t10_v35.py` (+ `suite_v35_report.json`): repoint 7 Wave 46 refs (`c_606b3a724a725323`, `c_7caace5c7a1a2c29`, `c_a80a24965b342357`, `c_aecb20fa2bccecc0`, `c_b47e65c78cc8be82`, `c_ecef3918b918a2c6`) → `deps/w46/...`.
- `wave48/w48_a8/verify_v14_7_t1_t10_v36.py` (+ `suite_v36_report.json`): repoint 3 Wave 47 cross-conversation refs (`c_2bdcb6a54efc9109`, `c_755fd84704011b71`, `c_e2167a1b726bf04f`) → `deps/w47/...`, **and** 5 self-sandbox refs → relative `wave47/...` paths.

### Priority 2: Self-Sandbox Hardcoded Paths (16 canonical files)
- `wave47/w47_a3/`: `w47_a3_build_summary.py`, `w47_a3_fast_scan.py`, `w47_a3_run_scan.py`
- `wave47/w47_a6/`: `w47_a6_matrix_v6.py`
- `wave47/w47_a9/`: `generate_figures.py`
- `wave48/w48_a2/`: `w48_a2_build_summary.py`, `w48_a2_closure_scan.py`, `w48_a2_finish_and_summarize.py`, `w48_a2_probe.py`, `w48_a2_summary.json`
- `wave48/w48_a5/`: `farkas_v11_w48_a5.py`, `farkas_v11_certificates.json`, `farkas_v11_summary.json`
- `wave48/w48_a6/`: `w48_a6_matrix_v7.py`, `w48_a6_matrix_v7_results.json`
- `wave48/w48_a9/`: `generate_figures.py`

### Already Clean Python Scripts (5 canonical + 2 external)
- `wave47/w47_a10/check1_fR_negative_delta.py`
- `wave47/w47_a10/check2_t8_fbe_vs_gg.py`
- `wave47/w47_a10/check3_t7_scheme2_eft_decoupling.py`
- `wave47/w47_a10/check4_finetuning_claim_hygiene.py`
- `wave47/w47_a3/w47_a3_emd_solver.py`

---

## Citation & License

- Manuscript: `quantum_gravity_icsf_htn_v14_7.pdf` (ICSF-HTN v14.7)
- Manifest & Checksums: `wave50_release_manifest.json`
