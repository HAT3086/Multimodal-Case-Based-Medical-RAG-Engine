"""Unit tests for text/label normalization helpers and config Qdrant strategy resolution."""

from __future__ import annotations

import pytest

from medrag.config import Settings
from medrag.data.audit import clean_text, extract_acr_prefix, normalize_diagnosis
from medrag.data.text_views import normalize_location, normalize_modality


@pytest.mark.parametrize("raw", [None, "", "   ", "N/A", "na", "None", "NULL", "unknown", "Not Available", "-"])
def test_clean_text_maps_placeholders_to_none(raw):
    assert clean_text(raw) is None


def test_clean_text_collapses_whitespace():
    assert clean_text("  Bladder\n\t Diverticulum  ") == "Bladder Diverticulum"


def test_normalize_diagnosis_strips_parentheticals_and_punctuation():
    assert normalize_diagnosis("Arteriovenous Malformation (AVM)!") == "arteriovenous malformation"
    assert normalize_diagnosis("Chiari-I  malformation") == "chiari i malformation"
    assert normalize_diagnosis(None) is None


def test_extract_acr_prefix():
    assert extract_acr_prefix("8.-1") == "8"
    assert extract_acr_prefix("1.3411, 2.0") == "1"
    assert extract_acr_prefix("68.12") == "68"
    assert extract_acr_prefix("unparsed-alpha") is None
    assert extract_acr_prefix(None) is None


def test_normalize_modality():
    assert normalize_modality("CT") == "CT"
    assert normalize_modality("TAC") == "CT"
    assert normalize_modality("MR") == "MR"
    assert normalize_modality("MRI") == "MR"
    assert normalize_modality("unknown", "MRI T2-weighted") == "MR"
    assert normalize_modality(None, "CT w/contrast (IV)") == "CT"
    assert normalize_modality(None, None) == "Unknown"


def test_normalize_location():
    assert normalize_location("Brain and Neuro") == "Brain and Neuro"
    assert normalize_location("Left Blank") == "Unknown"
    assert normalize_location("N/A") == "Unknown"
    assert normalize_location("", default="Missing") == "Missing"


def test_settings_resolve_qdrant_strategy_memory_and_local():
    mem_cfg = Settings(qdrant_mode="memory")
    mode, loc = mem_cfg.resolve_qdrant_strategy()
    assert mode == "memory"
    assert loc == ":memory:"

    local_cfg = Settings(qdrant_mode="local")
    mode, loc = local_cfg.resolve_qdrant_strategy()
    assert mode == "local"
    assert loc == str(local_cfg.effective_qdrant_local_path())
