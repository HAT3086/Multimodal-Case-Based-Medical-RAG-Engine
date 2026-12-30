"""Structured Pydantic schemas and defensive JSON parsing for VLM synthesis."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field, field_validator

_MPX_EXACT_RE = re.compile(r"^mpx\d+$", flags=re.IGNORECASE)
_CASE_PREFIX_RE = re.compile(r"^case[\s:\-#]*", flags=re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", flags=re.IGNORECASE)


@dataclass(frozen=True)
class LabeledImage:
    """PIL image bundled with a deterministic label for prompts and cache hashing."""

    image: Image.Image
    label: str = ""


def normalize_case_id_token(raw: str) -> str:
    """Normalize a case identifier token while preserving non-MPX/unknown tokens.

    Examples:
        ``"[Case MPX1001]"`` -> ``"MPX1001"``
        ``"case: mpx2042"``  -> ``"MPX2042"``
        ``"CASE_X"``         -> ``"CASE_X"``
    """
    cleaned = str(raw).strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    stripped = _CASE_PREFIX_RE.sub("", cleaned).strip()
    if _MPX_EXACT_RE.match(stripped):
        return stripped.upper()
    return cleaned


def dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    """Deduplicate strings while preserving first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


class VLMUsage(BaseModel):
    """Token usage telemetry returned by a VLM provider."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class DifferentialItem(BaseModel):
    """Single ranked differential diagnosis entry."""

    rank: int = Field(ge=1, le=10)
    diagnosis: str = Field(min_length=1)
    confidence: Literal["high", "moderate", "low"] = "moderate"
    rationale: str = ""
    supporting_case_ids: list[str] = Field(default_factory=list)

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalize_confidence(cls, value: Any) -> str:
        if value is None:
            return "moderate"
        token = str(value).strip().lower()
        mapping = {
            "high": "high",
            "hi": "high",
            "moderate": "moderate",
            "medium": "moderate",
            "med": "moderate",
            "low": "low",
            "lo": "low",
        }
        return mapping.get(token, "moderate")

    @field_validator("supporting_case_ids", mode="before")
    @classmethod
    def _normalize_supporting_case_ids(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw_items: Iterable[Any] = [value]
        elif isinstance(value, Iterable):
            raw_items = value
        else:
            raw_items = [value]
        normalized = [
            normalize_case_id_token(item)
            for item in raw_items
            if item is not None and str(item).strip()
        ]
        return dedupe_preserve_order(normalized)


class CitationVerification(BaseModel):
    """Automated citation faithfulness metrics (populated by Week 3 citation verifier)."""

    retrieved_case_ids: list[str] = Field(default_factory=list)
    cited_case_ids: list[str] = Field(default_factory=list)
    valid_citations: list[str] = Field(default_factory=list)
    hallucinated_citations: list[str] = Field(default_factory=list)
    citation_precision: float | None = None
    grounded_differential_ratio: float | None = None
    inline_citations_found: list[str] = Field(default_factory=list)
    structured_citations_found: list[str] = Field(default_factory=list)


class VLMResponse(BaseModel):
    """Raw provider response envelope persisted in the SHA-256 disk cache."""

    provider: str
    model: str
    is_mock: bool = False
    raw_text: str
    parsed_json: dict[str, Any] | None = None
    usage: VLMUsage = Field(default_factory=VLMUsage)
    latency_ms: float = 0.0
    cached: bool = False
    cache_key: str | None = None


class ClinicalSynthesis(BaseModel):
    """Validated structured clinical synthesis output for API and UI consumption."""

    mode: Literal["rag", "zero_shot"]
    provider: str
    model: str
    is_mock: bool = False
    summary: str
    key_visual_findings: list[str] = Field(default_factory=list)
    comparative_reasoning: str = ""
    differentials: list[DifferentialItem] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    cited_case_ids: list[str] = Field(default_factory=list)
    citation_verification: CitationVerification | None = None
    usage: VLMUsage = Field(default_factory=VLMUsage)
    latency_ms: float = 0.0
    cached: bool = False
    cache_key: str | None = None
    parse_warnings: list[str] = Field(default_factory=list)
    raw_text: str | None = None
    disclaimer: str = "Research prototype only — not for clinical diagnosis or patient care."


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Defensively extract the first valid JSON object (dict) from raw VLM text.

    Tries, in order:
      1. Direct ``json.loads`` on the full stripped text.
      2. Markdown fenced code blocks (`` ```json ... ``` `` or `` ``` ... ``` ``).
      3. ``JSONDecoder.raw_decode`` starting from each ``{`` character in the text.
    """
    if not raw_text:
        return None
    text = raw_text.strip()
    if not text:
        return None

    # 1. Direct JSON parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fences
    for match in _CODE_FENCE_RE.finditer(text):
        block = match.group(1).strip()
        if not block:
            continue
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # 3. Brace scanning with raw_decode (tolerates prose and benign {braces})
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            parsed, _end = decoder.raw_decode(text, pos)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        pos = text.find("{", pos + 1)

    return None


def _coerce_str_list(value: Any, *, field_name: str, warnings: list[str]) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        warnings.append(f"Coerced string field '{field_name}' to a single-item list.")
        return [stripped]
    if isinstance(value, list):
        return [str(item).strip() for item in value if item is not None and str(item).strip()]
    warnings.append(f"Ignored unexpected type '{type(value).__name__}' for field '{field_name}'.")
    return []


def _coerce_differentials(raw_items: Any, warnings: list[str]) -> list[DifferentialItem]:
    if raw_items is None:
        return []
    if not isinstance(raw_items, list):
        warnings.append(f"Ignored non-list 'differentials' field ({type(raw_items).__name__}).")
        return []

    parsed: list[DifferentialItem] = []
    for idx, entry in enumerate(raw_items, start=1):
        if len(parsed) >= 10:
            warnings.append("Truncated 'differentials' list to maximum of 10 items.")
            break
        if isinstance(entry, str):
            diag = entry.strip()
            if not diag:
                continue
            warnings.append(f"Coerced string differential at index {idx} into structured item.")
            parsed.append(DifferentialItem(rank=len(parsed) + 1, diagnosis=diag))
            continue
        if not isinstance(entry, dict):
            warnings.append(f"Skipped non-object differential at index {idx}.")
            continue

        diagnosis = str(
            entry.get("diagnosis") or entry.get("name") or entry.get("condition") or ""
        ).strip()
        if not diagnosis:
            warnings.append(f"Skipped differential at index {idx} with missing diagnosis text.")
            continue
        if "diagnosis" not in entry and ("name" in entry or "condition" in entry):
            warnings.append(f"Mapped alias diagnosis key for differential at index {idx}.")

        raw_rank = entry.get("rank")
        rank: int
        if raw_rank is None:
            rank = len(parsed) + 1
            warnings.append(f"Auto-assigned rank {rank} to differential '{diagnosis}'.")
        else:
            try:
                rank_int = int(raw_rank)
                rank = max(1, min(10, rank_int))
                if rank != rank_int:
                    warnings.append(f"Clamped differential rank {rank_int} to {rank}.")
            except (TypeError, ValueError):
                rank = len(parsed) + 1
                warnings.append(f"Replaced invalid rank '{raw_rank}' with {rank} for '{diagnosis}'.")

        item = DifferentialItem(
            rank=rank,
            diagnosis=diagnosis,
            confidence=entry.get("confidence", "moderate"),
            rationale=str(entry.get("rationale") or "").strip(),
            supporting_case_ids=entry.get("supporting_case_ids") or [],
        )
        parsed.append(item)

    return parsed


def parse_clinical_synthesis(
    response: VLMResponse,
    *,
    mode: Literal["rag", "zero_shot"],
) -> ClinicalSynthesis:
    """Convert a raw ``VLMResponse`` into a validated ``ClinicalSynthesis``."""
    data = (
        response.parsed_json
        if isinstance(response.parsed_json, dict)
        else extract_json_object(response.raw_text)
    )

    if data is None:
        fallback_summary = response.raw_text.strip() or "No synthesis text returned."
        return ClinicalSynthesis(
            mode=mode,
            provider=response.provider,
            model=response.model,
            is_mock=response.is_mock,
            summary=fallback_summary,
            usage=response.usage,
            latency_ms=response.latency_ms,
            cached=response.cached,
            cache_key=response.cache_key,
            parse_warnings=[
                "Failed to extract structured JSON object from VLM response; "
                "fell back to raw text summary."
            ],
            raw_text=response.raw_text,
        )

    warnings: list[str] = []
    comparative_reasoning = str(data.get("comparative_reasoning") or "").strip()
    summary = str(data.get("summary") or "").strip()
    if not summary:
        if comparative_reasoning:
            summary = comparative_reasoning
            warnings.append("Missing 'summary'; fell back to 'comparative_reasoning'.")
        else:
            summary = response.raw_text.strip() or "No synthesis text returned."
            warnings.append("Missing 'summary'; fell back to raw text.")

    key_visual_findings = _coerce_str_list(
        data.get("key_visual_findings"), field_name="key_visual_findings", warnings=warnings
    )
    caveats = _coerce_str_list(data.get("caveats"), field_name="caveats", warnings=warnings)
    differentials = _coerce_differentials(data.get("differentials"), warnings=warnings)

    raw_cited = data.get("cited_case_ids")
    top_level_cited: list[str] = []
    if isinstance(raw_cited, str):
        if raw_cited.strip():
            top_level_cited.append(normalize_case_id_token(raw_cited))
    elif isinstance(raw_cited, list):
        top_level_cited = [
            normalize_case_id_token(tok)
            for tok in raw_cited
            if tok is not None and str(tok).strip()
        ]

    all_cited = list(top_level_cited)
    for diff in differentials:
        all_cited.extend(diff.supporting_case_ids)
    cited_case_ids = dedupe_preserve_order(all_cited)

    return ClinicalSynthesis(
        mode=mode,
        provider=response.provider,
        model=response.model,
        is_mock=response.is_mock,
        summary=summary,
        key_visual_findings=key_visual_findings,
        comparative_reasoning=comparative_reasoning,
        differentials=differentials,
        caveats=caveats,
        cited_case_ids=cited_case_ids,
        usage=response.usage,
        latency_ms=response.latency_ms,
        cached=response.cached,
        cache_key=response.cache_key,
        parse_warnings=warnings,
        raw_text=response.raw_text,
    )
