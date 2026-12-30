"""Pydantic v2 response schemas for the MedRAG FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from medrag.retrieval.hybrid import RetrievalResult
from medrag.vlm.schemas import ClinicalSynthesis


class EncoderHealthItem(BaseModel):
    """Availability and indexing status for a registered multimodal encoder."""

    name: str
    label: str
    model_id: str
    embedding_dim: int
    image_size: int
    max_text_tokens: int
    gated: bool
    collection: str
    indexed: bool
    points: int
    loaded: bool


class BM25Health(BaseModel):
    """Status of the index-fit clinical Okapi BM25 sparse encoder."""

    loaded: bool
    vocab_size: int
    num_docs: int
    source_split: str | None = None


class HealthResponse(BaseModel):
    """System health snapshot without exposing any API secrets."""

    status: Literal["ok", "degraded"]
    qdrant_mode: str
    qdrant_location: str
    collections: dict[str, dict[str, Any]]
    encoders: list[EncoderHealthItem]
    default_encoder: str
    bm25: BM25Health
    vlm: dict[str, Any]
    corpus_loaded: dict[str, int]


class FilterOption(BaseModel):
    """Single facet option and its image count in the index split."""

    value: str
    count: int


class FiltersResponse(BaseModel):
    """Metadata filter facets computed strictly from the index split."""

    modalities: list[FilterOption]
    location_categories: list[FilterOption]
    locations: list[FilterOption]
    planes: list[FilterOption]
    topic_categories: list[FilterOption]
    fusion_modes: list[str]
    encoders: list[str]
    source_split: Literal["index"] = "index"


class SampleGroundTruth(BaseModel):
    """Held-out reference labels kept separate for opt-in UI reveal."""

    diagnosis: str | None = None
    diagnosis_norm: str | None = None
    topic_title: str | None = None
    topic_category: str | None = None
    acr_code: str | None = None
    findings: str | None = None
    caption: str | None = None
    differential_diagnosis: str | None = None
    feasible_exact_in_index: bool = False


class SampleCaseItem(BaseModel):
    """Curated held-out test case exposing pre-diagnosis fields plus isolated ground truth."""

    case_id: str
    image_id: str
    image_filename: str
    image_url: str
    split: Literal["test"] = "test"
    modality: str
    modality_detail: str | None = None
    plane: str | None = None
    location_category: str
    location: str
    age: str | None = None
    sex: str | None = None
    query_text_clinical: str
    total_slices_in_case: int
    ground_truth: SampleGroundTruth


class SamplesResponse(BaseModel):
    """Curated diverse sample cases from the held-out test split."""

    count: int
    total_test_cases: int
    samples: list[SampleCaseItem]


class CaseSliceItem(BaseModel):
    """Metadata for a single image slice belonging to a MedPix case."""

    image_id: str
    image_filename: str
    image_url: str
    modality: str
    modality_detail: str | None = None
    plane: str | None = None
    location_category: str
    location: str
    age: str | None = None
    sex: str | None = None
    caption: str | None = None
    acr_code: str | None = None


class CaseDetailResponse(BaseModel):
    """Full case detail with clinical fields and all associated image slices."""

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
    topic_category: str | None = None
    disease_discussion: str | None = None
    acr_code: str | None = None
    acr_prefix: str | None = None
    primary_location_category: str
    primary_location: str
    modalities: list[str]
    query_text_clinical: str
    slices: list[CaseSliceItem]


class AnalyzeQueryInfo(BaseModel):
    """Pre-diagnosis summary describing the query submitted to /api/analyze."""

    source: Literal["upload", "sample", "text_only"]
    sample_case_id: str | None = None
    sample_image_id: str | None = None
    has_image: bool
    clinical_notes: str | None = None
    modality: str | None = None
    location_category: str | None = None
    location: str | None = None
    plane: str | None = None
    age: str | None = None
    sex: str | None = None


class AnalyzeResponse(BaseModel):
    """Structured response for Zero-Shot, Case-Based RAG, or paired comparison analysis."""

    mode: Literal["rag", "zero_shot", "compare"]
    prompt_version: str
    query: AnalyzeQueryInfo
    retrieval: RetrievalResult | None = None
    rag_synthesis: ClinicalSynthesis | None = None
    zero_shot_synthesis: ClinicalSynthesis | None = None
    reference_images_included: int = 0
    total_latency_ms: float
    disclaimer: str = "Research prototype only — not for clinical diagnosis or patient care."


class BenchmarkFileSummary(BaseModel):
    """Single real (non-mock) benchmark JSON file exposed to the UI."""

    name: str
    filename: str
    kind: Literal["retrieval", "vlm", "other"]
    data: dict[str, Any] = Field(default_factory=dict)


class BenchmarksResponse(BaseModel):
    """Collection of real benchmark results and figures, excluding mock outputs."""

    available: bool
    results_dir: str
    retrieval_benchmarks: list[BenchmarkFileSummary]
    vlm_benchmarks: list[BenchmarkFileSummary]
    other_benchmarks: list[BenchmarkFileSummary]
    excluded_mock_files: list[str]
    figures: list[str]


class StatsResponse(BaseModel):
    """Corpus, indexing, and leakage audit telemetry for the Inspector tab."""

    dataset_stats: dict[str, Any] | None = None
    indexing_summary: dict[str, Any] | None = None
    text_separation_audit: dict[str, Any] | None = None
    raw_audit_summary: dict[str, Any] | None = None
    corpus_counts: dict[str, int]
    qdrant_mode: str
    collections: dict[str, dict[str, Any]]
