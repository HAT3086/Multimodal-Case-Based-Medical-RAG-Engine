"""Unit & artifact verification tests for deterministic patient-level stratified splitting."""

from __future__ import annotations

import pytest

from medrag.config import get_settings
from medrag.data.prepare import load_cases_jsonl, load_images_jsonl
from medrag.data.splits import load_splits, stratified_patient_split


def _synthetic_cases() -> list[dict]:
    cases = []
    # Two well-populated joint strata + one small stratum (< min_stratum_count) + one singleton stratum
    for i in range(10):
        cases.append(
            {
                "case_id": f"MPX_H{i:02d}",
                "image_ids": [f"H{i:02d}_a", f"H{i:02d}_b"],
                "image_count": 2,
                "primary_location_category": "Head",
                "modality_profile": "MR",
            }
        )
    for i in range(10):
        cases.append(
            {
                "case_id": f"MPX_T{i:02d}",
                "image_ids": [f"T{i:02d}_a"],
                "image_count": 1,
                "primary_location_category": "Thorax",
                "modality_profile": "CT",
            }
        )
    # Small joint stratum that triggers fallback to primary_location_category
    for i in range(3):
        cases.append(
            {
                "case_id": f"MPX_HT{i:02d}",
                "image_ids": [f"HT{i:02d}_a", f"HT{i:02d}_b"],
                "image_count": 2,
                "primary_location_category": "Head",
                "modality_profile": "CT+MR",
            }
        )
    # Singleton organ category that triggers __rare__ merge fallback
    cases.append(
        {
            "case_id": "MPX_R01",
            "image_ids": ["R01_a"],
            "image_count": 1,
            "primary_location_category": "RareOrgan",
            "modality_profile": "CT",
        }
    )
    return cases


def test_stratified_patient_split_invariants_and_determinism():
    cases = _synthetic_cases()
    m1 = stratified_patient_split(cases, test_size=0.25, seed=42, min_stratum_count=5)
    m2 = stratified_patient_split(cases, test_size=0.25, seed=42, min_stratum_count=5)

    assert m1 == m2
    assert m1["leaked_case_ids"] == 0
    assert m1["leaked_image_ids"] == 0

    idx_c = set(m1["index_case_ids"])
    tst_c = set(m1["test_case_ids"])
    assert idx_c.isdisjoint(tst_c)
    assert len(idx_c) + len(tst_c) == len(cases)

    expected_imgs = sum(c["image_count"] for c in cases)
    assert m1["counts"]["index_images"] + m1["counts"]["test_images"] == expected_imgs


def test_stratified_patient_split_rejects_duplicate_uid():
    cases = _synthetic_cases()
    cases.append(dict(cases[0]))
    with pytest.raises(AssertionError, match="Duplicate U_id"):
        stratified_patient_split(cases)


def test_prepared_splits_and_jsonl_zero_overlap():
    settings = get_settings()
    if not settings.splits_path.is_file():
        pytest.skip("data/processed/splits.json not generated")

    manifest = load_splits(settings.splits_path)
    idx_ids = set(manifest["index_case_ids"])
    tst_ids = set(manifest["test_case_ids"])

    assert manifest["leaked_case_ids"] == 0
    assert manifest["leaked_image_ids"] == 0
    assert idx_ids.isdisjoint(tst_ids)
    assert len(idx_ids) == 536
    assert len(tst_ids) == 135
    assert manifest["counts"]["total_cases"] == 671
    assert manifest["counts"]["total_images"] == 2050

    if not (settings.cases_path.is_file() and settings.images_jsonl_path.is_file()):
        pytest.skip("Processed JSONL files not generated")

    cases = load_cases_jsonl(settings.cases_path)
    images = load_images_jsonl(settings.images_jsonl_path)

    assert {c.case_id for c in cases if c.split == "index"} == idx_ids
    assert {c.case_id for c in cases if c.split == "test"} == tst_ids

    idx_img_ids = {im.image_id for im in images if im.split == "index"}
    tst_img_ids = {im.image_id for im in images if im.split == "test"}
    assert idx_img_ids.isdisjoint(tst_img_ids)
    assert len(idx_img_ids) + len(tst_img_ids) == 2050
    assert {im.case_id for im in images if im.split == "index"}.isdisjoint(
        {im.case_id for im in images if im.split == "test"}
    )
