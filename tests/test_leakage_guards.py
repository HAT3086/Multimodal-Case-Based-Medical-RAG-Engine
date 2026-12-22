"""Unit & real-artifact tests verifying strict query/index text separation and zero label leakage."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from medrag.config import get_settings
from medrag.data.prepare import load_cases_jsonl, load_images_jsonl
from medrag.data.schemas import ImageRecord
from medrag.data.text_views import (
    audit_text_separation,
    build_index_text_compact,
    build_index_text_full,
    build_query_text_clinical,
)


def _base_image_kwargs(split: str) -> dict:
    return {
        "image_id": "MPX9000_synpic1",
        "image_filename": "MPX9000_synpic1.png",
        "case_id": "MPX9000",
        "split": split,
        "modality": "CT",
        "location_category": "Head",
        "location": "Brain and Neuro",
        "query_text_clinical": "55-year-old male. History: Persistent headache.",
    }


def test_build_query_text_clinical_formatting_and_allowlist():
    q = build_query_text_clinical(age="45", sex="Female", history="Headache", exam="Papilledema")
    assert q == "45-year-old female. History: Headache Exam: Papilledema"

    q_non_num = build_query_text_clinical(age="3 months", sex="N/A", history="Fever", exam="none")
    assert q_non_num == "3 months. History: Fever"

    q_empty = build_query_text_clinical(age="N/A", sex=None, history="", exam="-")
    assert q_empty == ""


def test_build_index_text_compact_prioritizes_signal_and_caps_words():
    long_findings = " ".join(f"finding{i}" for i in range(120))
    compact = build_index_text_compact(
        modality="MR",
        location="Brain and Neuro",
        diagnosis="Glioblastoma Multiforme",
        caption="Enhancing mass with central necrosis.",
        findings=long_findings,
        max_words=48,
    )
    assert compact.startswith("MR Brain and Neuro. Diagnosis: Glioblastoma Multiforme.")
    assert len(compact.split()) <= 48

    full = build_index_text_full(
        modality="CT",
        modality_detail="CT w/contrast (IV)",
        plane="Axial",
        location_category="Thorax",
        location="Chest, Pulmonary",
        diagnosis="Pulmonary Embolism",
        caption="Filling defect in main PA.",
        findings="Right heart strain.",
        history="Acute dyspnea.",
    )
    assert "Modality: CT (CT w/contrast (IV), Axial)." in full
    assert "Diagnosis: Pulmonary Embolism." in full
    assert "Caption: Filling defect in main PA." in full
    assert "Findings: Right heart strain." in full


def test_test_record_rejects_index_text():
    with pytest.raises(ValidationError, match="held-out test record MUST have"):
        ImageRecord(**_base_image_kwargs("test"), index_text_full="Modality: CT. Diagnosis: Leak.")

    with pytest.raises(ValidationError, match="held-out test record MUST have"):
        ImageRecord(**_base_image_kwargs("test"), index_text_compact="CT Brain. Diagnosis: Leak.")


def test_index_record_requires_non_empty_index_texts():
    with pytest.raises(ValidationError, match="must have non-empty index_text_full"):
        ImageRecord(**_base_image_kwargs("index"), index_text_full="", index_text_compact="ok")

    with pytest.raises(ValidationError, match="must have non-empty index_text_compact"):
        ImageRecord(**_base_image_kwargs("index"), index_text_full="ok", index_text_compact="   ")


@pytest.mark.parametrize("bad_header", ["Diagnosis: GBM", "Findings: edema", "Caption: slice", "Differential: cyst"])
def test_query_text_rejects_injected_post_diagnosis_headers(bad_header):
    kw = _base_image_kwargs("test")
    kw["query_text_clinical"] = f"50-year-old female. {bad_header}"
    with pytest.raises(ValidationError, match="forbidden post-diagnosis header"):
        ImageRecord(**kw)


def test_query_text_allows_legitimate_clinical_exam_subheadings():
    kw = _base_image_kwargs("test")
    kw["query_text_clinical"] = (
        "64-year-old female. Exam: Pertinent Physical Findings: distended abdomen. Lab Findings: elevated LFTs."
    )
    rec = ImageRecord(**kw)
    assert rec.split == "test"


def test_real_processed_dataset_text_separation_and_zero_leakage():
    settings = get_settings()
    if not (settings.cases_path.is_file() and settings.images_jsonl_path.is_file()):
        pytest.skip("Processed JSONL files not generated")

    cases = load_cases_jsonl(settings.cases_path)
    images = load_images_jsonl(settings.images_jsonl_path)

    assert len(cases) == 671
    assert len(images) == 2050

    sep = audit_text_separation(images)
    assert sep["test_records_with_index_text"] == 0
    assert sep["index_records_missing_index_text"] == 0
    assert sep["forbidden_query_prefix_violations"] == 0
    assert sep["empty_query_text_images"] == 0
    assert sep["word_counts"]["index_text_compact"]["max"] <= 48

    # Ensure no held-out test query text contains the image's Caption or Findings verbatim
    for im in images:
        if im.split == "test":
            q_low = im.query_text_clinical.lower()
            if im.caption and len(im.caption.strip()) >= 25:
                assert im.caption.strip().lower() not in q_low, f"Caption leaked into query for {im.image_id}"
            if im.findings and len(im.findings.strip()) >= 25:
                assert im.findings.strip().lower() not in q_low, f"Findings leaked into query for {im.image_id}"
