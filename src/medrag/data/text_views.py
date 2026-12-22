"""Strict separation between pre-diagnosis query text and indexed reference text views."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from medrag.data.audit import clean_text, normalize_diagnosis
from medrag.data.schemas import ImageRecord, find_forbidden_query_headers

_EXTRA_LOCATION_EMPTY = {"left blank"}


def normalize_modality(raw_type: Any, raw_detail: Any = None) -> str:
    """Normalize modality label to canonical 'CT' or 'MR'."""
    t = (clean_text(raw_type) or "").upper()
    if t in {"CT", "TAC"}:
        return "CT"
    if t in {"MR", "MRI"}:
        return "MR"
    d = (clean_text(raw_detail) or "").upper()
    if "CT" in d:
        return "CT"
    if "MR" in d:
        return "MR"
    return t or "Unknown"


def normalize_location(raw_value: Any, default: str = "Unknown") -> str:
    """Normalize anatomical location, mapping placeholder strings like 'Left Blank' to default."""
    s = clean_text(raw_value)
    if not s or s.lower() in _EXTRA_LOCATION_EMPTY:
        return default
    return s


def build_query_text_clinical(
    age: str | None,
    sex: str | None,
    history: str | None,
    exam: str | None,
) -> str:
    """Build strictly pre-diagnosis query text from allow-listed fields ONLY.

    Allowed inputs: age, sex, history, exam.
    NEVER includes Case Diagnosis, Title, Topic, Findings, or image Caption.
    """
    parts: list[str] = []
    demo: list[str] = []
    age_clean = clean_text(age)
    sex_clean = clean_text(sex)
    hist_clean = clean_text(history)
    exam_clean = clean_text(exam)

    if age_clean:
        if re.match(r"^\d+(\.\d+)?$", age_clean):
            demo.append(f"{age_clean}-year-old")
        else:
            demo.append(age_clean)
    if sex_clean:
        demo.append(sex_clean.lower())
    if demo:
        parts.append(" ".join(demo) + ".")
    if hist_clean:
        parts.append(f"History: {hist_clean}")
    if exam_clean:
        parts.append(f"Exam: {exam_clean}")
    return " ".join(parts).strip()


def build_index_text_full(
    modality: str,
    modality_detail: str | None,
    plane: str | None,
    location_category: str,
    location: str,
    diagnosis: str | None,
    caption: str | None,
    findings: str | None,
    history: str | None,
) -> str:
    """Rich clinical reference text for BiomedCLIP (256-token budget) on the index split."""
    mod_parts = [modality]
    extra = [x for x in (clean_text(modality_detail), clean_text(plane)) if x]
    if extra:
        mod_parts.append(f"({', '.join(extra)})")

    segments = [
        f"Modality: {' '.join(mod_parts)}.",
        f"Organ: {location_category} - {location}.",
    ]
    diag_clean = clean_text(diagnosis)
    cap_clean = clean_text(caption)
    find_clean = clean_text(findings)
    hist_clean = clean_text(history)

    if diag_clean:
        segments.append(f"Diagnosis: {diag_clean}.")
    if cap_clean:
        segments.append(f"Caption: {cap_clean}")
    if find_clean:
        segments.append(f"Findings: {find_clean}")
    if hist_clean:
        segments.append(f"History: {hist_clean}")
    return " ".join(segments).strip()


def build_index_text_compact(
    modality: str,
    location: str,
    diagnosis: str | None,
    caption: str | None,
    findings: str | None,
    max_words: int = 48,
) -> str:
    """Priority-packed reference text for MedSigLIP-448 (64-token budget) on the index split.

    Places highest-signal cues (modality, location, confirmed diagnosis) first,
    followed by image caption and findings, truncated on a word boundary to <= max_words.
    """
    head_parts = [modality, location]
    head = " ".join(p for p in head_parts if p).strip()
    diag_clean = clean_text(diagnosis)
    if diag_clean:
        head = f"{head}. Diagnosis: {diag_clean}."
    else:
        head = f"{head}."

    tail = " ".join(x for x in (clean_text(caption), clean_text(findings)) if x)
    combined = f"{head} {tail}".strip() if tail else head

    words = combined.split()
    if len(words) <= max_words:
        return combined
    return " ".join(words[:max_words])


def _word_summary(texts: list[str]) -> dict[str, float]:
    if not texts:
        return {"count": 0, "min": 0.0, "median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0.0}
    counts = np.asarray([len(t.split()) for t in texts], dtype=np.float64)
    return {
        "count": int(counts.size),
        "min": round(float(np.min(counts)), 1),
        "median": round(float(np.median(counts)), 1),
        "mean": round(float(np.mean(counts)), 2),
        "p90": round(float(np.percentile(counts, 90)), 1),
        "max": round(float(np.max(counts)), 1),
    }


def audit_text_separation(images: list[ImageRecord]) -> dict[str, Any]:
    """Audit structural separation invariants, word budgets, and raw-history diagnosis mentions."""
    test_imgs = [im for im in images if im.split == "test"]
    idx_imgs = [im for im in images if im.split == "index"]

    test_with_index_text = sum(
        1 for im in test_imgs if im.index_text_full is not None or im.index_text_compact is not None
    )
    index_missing_index_text = sum(
        1 for im in idx_imgs if not (im.index_text_full and im.index_text_compact)
    )
    forbidden_query_violations = sum(
        1 for im in images if find_forbidden_query_headers(im.query_text_clinical)
    )
    empty_query_text = sum(1 for im in images if not im.query_text_clinical.strip())

    # Research transparency check: raw clinician-written History/Exam that naturally mentions the diagnosis verbatim
    seen_test_cases: set[str] = set()
    test_cases_mentioning_diag: list[dict[str, str]] = []
    for im in test_imgs:
        if im.case_id in seen_test_cases:
            continue
        seen_test_cases.add(im.case_id)
        diag_norm = im.diagnosis_norm or normalize_diagnosis(im.diagnosis)
        if not diag_norm or len(diag_norm) < 5:
            continue
        q_norm = normalize_diagnosis(im.query_text_clinical) or ""
        if diag_norm in q_norm:
            test_cases_mentioning_diag.append(
                {
                    "case_id": im.case_id,
                    "diagnosis": im.diagnosis or "",
                    "query_excerpt": im.query_text_clinical[:180],
                }
            )

    return {
        "total_images": len(images),
        "index_images": len(idx_imgs),
        "test_images": len(test_imgs),
        "test_records_with_index_text": test_with_index_text,
        "index_records_missing_index_text": index_missing_index_text,
        "forbidden_query_prefix_violations": forbidden_query_violations,
        "empty_query_text_images": empty_query_text,
        "word_counts": {
            "query_text_clinical_index": _word_summary([im.query_text_clinical for im in idx_imgs]),
            "query_text_clinical_test": _word_summary([im.query_text_clinical for im in test_imgs]),
            "index_text_full": _word_summary([im.index_text_full or "" for im in idx_imgs]),
            "index_text_compact": _word_summary([im.index_text_compact or "" for im in idx_imgs]),
        },
        "raw_history_diagnosis_mention_check": {
            "test_cases_checked": len(seen_test_cases),
            "test_cases_verbatim_diag_in_history_exam": len(test_cases_mentioning_diag),
            "examples": test_cases_mentioning_diag[:5],
        },
    }
