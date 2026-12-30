"""FastAPI service package for the Multimodal Case-Based Medical RAG Engine."""

from medrag.api.app import app, create_app
from medrag.api.schemas import (
    AnalyzeQueryInfo,
    AnalyzeResponse,
    BM25Health,
    BenchmarkFileSummary,
    BenchmarksResponse,
    CaseDetailResponse,
    CaseSliceItem,
    EncoderHealthItem,
    FilterOption,
    FiltersResponse,
    HealthResponse,
    SampleCaseItem,
    SampleGroundTruth,
    SamplesResponse,
    StatsResponse,
)
from medrag.api.state import AppState, CollectionNotIndexedError

__all__ = [
    "AnalyzeQueryInfo",
    "AnalyzeResponse",
    "AppState",
    "BM25Health",
    "BenchmarkFileSummary",
    "BenchmarksResponse",
    "CaseDetailResponse",
    "CaseSliceItem",
    "CollectionNotIndexedError",
    "EncoderHealthItem",
    "FilterOption",
    "FiltersResponse",
    "HealthResponse",
    "SampleCaseItem",
    "SampleGroundTruth",
    "SamplesResponse",
    "StatsResponse",
    "app",
    "create_app",
]
