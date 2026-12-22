"""Unit & artifact verification tests for multi-granularity test-vs-index coverage stats."""

from __future__ import annotations

import json

import pytest

from medrag.config import get_settings
from medrag.data.coverage import compute_dataset_stats
from medrag.data.schemas import CaseRecord, ImageRecord


def _make_pair(cid: str, split: str, mod: str, cat: str, loc: str, acr: str, tcat: str, ttitle: str, diag: str):
    q = "50-year-old male. History: cough."
    case = CaseRecord(
        case_id=cid,
        split=split,  # type: ignore[arg-type]
        diagnosis=diag,
        diagnosis_norm=diag.lower(),
        topic_title=ttitle,
        topic_title_norm=ttitle.lower(),
        topic_category=tcat,
        acr_prefix=acr,
        primary_location_category=cat,
        primary_location=loc,
        modalities=[mod],
        image_ids=[f"{cid}_1"],
        image_filenames=[f"{cid}_1.png"],
        query_text_clinical=q,
    )
    img = ImageRecord(
        image_id=f"{cid}_1",
        image_filename=f"{cid}_1.png",
        case_id=cid,
        split=split,  # type: ignore[arg-type]
        modality=mod,
        location_category=cat,
        location=loc,
        diagnosis=diag,
        diagnosis_norm=diag.lower(),
        topic_title=ttitle,
        topic_title_norm=ttitle.lower(),
        topic_category=tcat,
        acr_prefix=acr,
        query_text_clinical=q,
        index_text_full="Modality: CT. Diagnosis: x." if split == "index" else None,
        index_text_compact="CT x." if split == "index" else None,
    )
    return case, img


def test_compute_dataset_stats_synthetic_ceilings():
    pairs = [
        _make_pair("MPX1", "index", "CT", "Thorax", "Lung", "6", "Vascular", "PE", "pulmonary embolism"),
        _make_pair("MPX2", "test", "CT", "Thorax", "Lung", "6", "Vascular", "PE", "pulmonary embolism"),
        _make_pair("MPX3", "test", "MR", "Head", "Brain", "1", "UnseenCat", "Rare", "rare lesion"),
    ]
    stats = compute_dataset_stats([p[0] for p in pairs], [p[1] for p in pairs])

    assert stats["leaked_case_ids"] == 0
    assert stats["leaked_image_ids"] == 0

    cov = stats["test_coverage_in_index"]
    assert cov["case_level"]["diagnosis_norm"]["feasible_count"] == 1
    assert cov["case_level"]["diagnosis_norm"]["coverage_of_labeled_pct"] == 50.0
    assert cov["unseen_test_topic_categories_count"] == 1
    assert cov["unseen_test_topic_categories"][0]["topic_category"] == "UnseenCat"

    for fc in cov["filtered_image_ceilings"].values():
        assert fc["modality_and_organ_filtered"]["feasible_count"] <= fc["modality_filtered"]["feasible_count"]
        assert fc["modality_filtered"]["feasible_count"] <= fc["unfiltered"]["feasible_count"]


def test_real_dataset_stats_consistency():
    settings = get_settings()
    if not settings.stats_path.is_file():
        pytest.skip("data/processed/dataset_stats.json not generated")

    stats = json.loads(settings.stats_path.read_text(encoding="utf-8"))
    assert stats["leaked_case_ids"] == 0
    assert stats["leaked_image_ids"] == 0
    assert stats["total_cases"] == 671
    assert stats["total_images"] == 2050

    for fc in stats["test_coverage_in_index"]["filtered_image_ceilings"].values():
        assert fc["modality_and_organ_filtered"]["feasible_count"] <= fc["modality_filtered"]["feasible_count"]
        assert fc["modality_filtered"]["feasible_count"] <= fc["unfiltered"]["feasible_count"]
