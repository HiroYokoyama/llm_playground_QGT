#!/usr/bin/env python3
"""
Wave 50 Track W50-A10 — Check 4 (Independent from scratch)
Textual & numerical audit of:
  /working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/output/quantum_gravity_icsf_htn_v14_8.pdf
  (and v15_0.pdf if present by audit time).

Checks:
  1. Zero +6667 / 6667
  2. Zero LLM scores / self-grading ratings
  3. Consistent PDG 2024 m_h = 125.20 +- 0.11 GeV (flags stale 125.25 / 125.10 / 125.09)
  4. Zero residual hype (distinguishing explicit negations/disclaimers from claims)
"""
import json
import os
import re
from pypdf import PdfReader

PDF_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/output"
TARGETS = [
    "quantum_gravity_icsf_htn_v14_8.pdf",
    "quantum_gravity_icsf_htn_v15_0.pdf",
]


def find_context(text: str, pattern: str, flags=re.IGNORECASE, ctx: int = 60):
    hits = []
    for m in re.finditer(pattern, text, flags):
        s = max(0, m.start() - ctx)
        e = min(len(text), m.end() + ctx)
        hits.append({
            "match": m.group(0),
            "context": " ".join(text[s:e].split()),
        })
    return hits


def audit_pdf(path: str):
    reader = PdfReader(path)
    pages_text = [p.extract_text() or "" for p in reader.pages]
    full_text = "\n".join(pages_text)

    # 1. +6667 / 6667 check
    hits_6667 = find_context(full_text, r"\+?6667")

    # 2. LLM scores check
    llm_patterns = [
        r"\bLLM\s*score\b",
        r"\bGPT[-\s]?\d",
        r"\bClaude\b",
        r"\bGemini\b",
        r"\b\d+(?:\.\d+)?\s*/\s*10(?:\.0)?\b",
        r"\b\d+(?:\.\d+)?\s*/\s*100\b",
        r"\bout of 10\b",
        r"\brubric\s+score\b",
        r"\breferee\s+score\b",
        r"\bself[-\s]?score\b",
        r"\bquality\s+score\b",
    ]
    llm_hits = []
    for pat in llm_patterns:
        llm_hits.extend(find_context(full_text, pat))

    # 3. PDG 2024 m_h = 125.20 +- 0.11 GeV check
    mh_correct = find_context(full_text, r"125\.20\s*(?:±|\\pm|\+-|\+/-)\s*0\.11")
    mh_any_125 = find_context(full_text, r"125\.\d{1,2}")
    mh_stale = [h for h in mh_any_125 if h["match"] not in ("125.20", "125.2")]

    # 4. Residual hype check
    hype_patterns = [
        r"\bbreakthrough\b",
        r"\brevolutionary\b",
        r"\bunprecedented\b",
        r"\bgame[-\s]?chang\w*\b",
        r"\bmiracul\w*\b",
        r"\bNobel\b",
        r"\btheory of everything\b",
        r"\bcomplete\s+theory\s+of\s+quantum\s+gravity\b",
        r"\bsolve[sd]?\s+quantum\s+gravity\b",
        r"\bproven\s+quantum\s+gravity\b",
        r"\bUV[-\s]?complete\b",
        r"\bexact\s+UV\s+completion\b",
        r"\bguaranteed\b",
        r"\bgroundbreaking\b",
        r"\bdefinitive\s+proof\s+of\s+quantum\s+gravity\b",
    ]
    hype_hits = []
    for pat in hype_patterns:
        hype_hits.extend(find_context(full_text, pat))

    # Status determination
    s_6667 = "PASS" if len(hits_6667) == 0 else "FAIL"
    s_llm = "PASS" if len(llm_hits) == 0 else "FAIL"
    s_mh = "PASS" if (len(mh_correct) >= 1 and len(mh_stale) == 0) else ("PARTIAL" if len(mh_stale) == 0 else "FAIL")
    s_hype = "PASS" if len(hype_hits) == 0 else "PARTIAL"  # Check contexts manually if any hits

    return {
        "file": path,
        "exists": True,
        "num_pages": len(reader.pages),
        "total_chars": len(full_text),
        "check_6667": {"count": len(hits_6667), "hits": hits_6667, "status": s_6667},
        "check_llm_scores": {"count": len(llm_hits), "hits": llm_hits, "status": s_llm},
        "check_pdg2024_mh": {
            "exact_125_20_pm_0_11_count": len(mh_correct),
            "exact_hits": mh_correct,
            "all_125_xx_mentions": mh_any_125,
            "stale_125_xx_count": len(mh_stale),
            "stale_hits": mh_stale,
            "status": s_mh,
        },
        "check_residual_hype": {"count": len(hype_hits), "hits": hype_hits, "status": s_hype},
    }


def main():
    results = {}
    for fname in TARGETS:
        p = os.path.join(PDF_DIR, fname)
        if os.path.exists(p):
            results[fname] = audit_pdf(p)
        else:
            results[fname] = {"file": p, "exists": False, "status": "ABSENT_AT_AUDIT_TIME"}

    out = {
        "check": "W50-A10 Check 4: Independent Textual & Numerical Audit of v14_8.pdf (and v15_0.pdf)",
        "targets": results,
    }
    out_path = "/working_dir/c_5c64d18b5ce4ada2/w50_a10/check4_pdf_audit_report.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
