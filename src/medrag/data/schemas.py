"""Pydantic schemas for normalized MedPix 2.0 records with structural leakage-guard validators."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

FORBIDDEN_QUERY_HEADERS: tuple[str, ...] = (
    "Diagnosis:",
    "Findings:",
    "Caption:",
    "Differential:",
)
_FORBIDDEN_QUERY_HEADER_RE = re.compile(
    r"(?<!Physical )(?<!Lab )\b(?:Diagnosis|Findings|Caption|Differential):"
)


def find_forbidden_query_headers(text: str) -> list[str]:
    return _FORBIDDEN_QUERY_HEADER_RE.findall(text or "")


def _check_query_headers(text: str, record_label: str) -> None:
    hits = find_forbidden_query_headers(text)
    if hits:
        raise ValueError(
            f"Leakage guard violated on {record_label}: forbidden post-diagnosis header(s) {hits} "
            f"found in query_text_clinical."
        )


class CaseRecord(BaseModel):
    case_id: str
    split: Literal["index", "test"]
    title: str | None = None
    diagnosis: str | None = None
    diagnosis_norm: str | None = None
    differential_diagnosis: str | None = None
    diagnosis_by: str | None = None
    history: str | None = None
    exam: str | None = None
    findings: str | None = None
    topic_title: str | None = None
    topic_title_norm: str | None = None
    topic_category: str | None = None
    disease_discussion: str | None = None
    acr_code: str | None = None
    acr_prefix: str | None = None
    primary_location_category: str = "Unknown"
    primary_location: str = "Unknown"
    modalities: list[str] = Field(default_factory=list)
    image_ids: list[str] = Field(default_factory=list)
    image_filenames: list[str] = Field(default_factory=list)
    query_text_clinical: str = ""

    @model_validator(mode="after")
    def validate_query_hygiene(self) -> CaseRecord:
        _check_query_headers(self.query_text_clinical, f"CaseRecord({self.case_id})")
        return self


class ImageRecord(BaseModel):
    image_id: str
    image_filename: str
    case_id: str
    split: Literal["index", "test"]
    modality: str  # "CT" | "MR"
    modality_detail: str | None = None
    plane: str | None = None
    location_category: str = "Unknown"
    location: str = "Unknown"
    age: str | None = None
    sex: str | None = None
    caption: str | None = None
    acr_code: str | None = None
    acr_prefix: str | None = None
    diagnosis: str | None = None
    diagnosis_norm: str | None = None
    topic_title: str | None = None
    topic_title_norm: str | None = None
    topic_category: str | None = None
    history: str | None = None
    exam: str | None = None
    findings: str | None = None
    differential_diagnosis: str | None = None

    # Strictly separated text views
    query_text_clinical: str = ""
    index_text_full: str | None = None     # BiomedCLIP (256 tokens) — index split ONLY
    index_text_compact: str | None = None  # MedSigLIP-448 (64 tokens) — index split ONLY

    @model_validator(mode="after")
    def validate_text_separation(self) -> ImageRecord:
        _check_query_headers(self.query_text_clinical, f"ImageRecord({self.image_id})")
        if self.split == "test":
            if self.index_text_full is not None or self.index_text_compact is not None:
                raise ValueError(
                    f"Leakage guard violated on ImageRecord({self.image_id}): "
                    f"held-out test record MUST have index_text_full=None and index_text_compact=None."
                )
        else:  # split == "index"
            if not (self.index_text_full and self.index_text_full.strip()):
                raise ValueError(
                    f"ImageRecord({self.image_id}): index record must have non-empty index_text_full."
                )
            if not (self.index_text_compact and self.index_text_compact.strip()):
                raise ValueError(
                    f"ImageRecord({self.image_id}): index record must have non-empty index_text_compact."
                )
        return self
