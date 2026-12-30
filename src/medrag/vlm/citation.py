"""Automated citation faithfulness verifier for grounded VLM clinical synthesis."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from medrag.retrieval.hybrid import RetrievedCase
from medrag.vlm.schemas import (
    CitationVerification,
    ClinicalSynthesis,
    dedupe_preserve_order,
    normalize_case_id_token,
)

_MPX_INLINE_RE = re.compile(
    r"(?<![A-Za-z0-9])MPX\d+(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)
_MPX_EXACT_RE = re.compile(r"^MPX\d+$", flags=re.IGNORECASE)
_BRACKET_CASE_TAG_RE = re.compile(
    r"\[Case[\s:\-#]+([^\]]+)\]",
    flags=re.IGNORECASE,
)
_TOKEN_SPLIT_RE = re.compile(r"\s*(?:,|;|&|\band\b)\s*", flags=re.IGNORECASE)
_ID_WITH_DIGIT_RE = re.compile(r"^[A-Za-z0-9_-]*\d+[A-Za-z0-9_-]*$")


def extract_inline_case_ids(text: str | None) -> list[str]:
    """Extract normalized inline case identifiers in reading order (deduplicated).

    Captures:
      - MedPix IDs such as ``[Case MPX1001]``, ``Case mpx1001``, bare ``MPX1001``,
        and ``MPX1005_synpic10.png`` (rejecting alphanumeric affixes like ``AMPX1001``
        or ``MPX1001B``).
      - Bracketed non-MPX numeric/alphanumeric case tags such as ``[Case 9999]`` or
        ``[Case CASE_42]`` while ignoring prose tags like ``[Case-Based RAG]``.
    """
    if not text:
        return []

    hits: list[tuple[int, str]] = []

    for match in _MPX_INLINE_RE.finditer(text):
        hits.append((match.start(), match.group(0).upper()))

    for tag_match in _BRACKET_CASE_TAG_RE.finditer(text):
        inner = tag_match.group(1)
        inner_offset = tag_match.start(1)

        pos = 0
        for sep_match in _TOKEN_SPLIT_RE.finditer(inner):
            chunk = inner[pos : sep_match.start()]
            _record_bracket_token(chunk, inner_offset + pos, hits)
            pos = sep_match.end()
        _record_bracket_token(inner[pos:], inner_offset + pos, hits)

    hits.sort(key=lambda item: item[0])
    return dedupe_preserve_order([token for _offset, token in hits])


def _record_bracket_token(chunk: str, base_offset: int, hits: list[tuple[int, str]]) -> None:
    stripped = chunk.strip()
    if not stripped:
        return
    leading_ws = len(chunk) - len(chunk.lstrip())
    normalized = normalize_case_id_token(stripped)
    if _MPX_EXACT_RE.match(normalized) or _ID_WITH_DIGIT_RE.match(normalized):
        token = normalized.upper() if _MPX_EXACT_RE.match(normalized) else normalized
        hits.append((base_offset + leading_ws, token))


def extract_structured_case_ids(synthesis: ClinicalSynthesis) -> list[str]:
    """Extract normalized case IDs from structured synthesis fields."""
    raw_ids: list[str] = list(synthesis.cited_case_ids)
    for diff in synthesis.differentials:
        raw_ids.extend(diff.supporting_case_ids)
    normalized = [
        normalize_case_id_token(cid)
        for cid in raw_ids
        if cid is not None and str(cid).strip()
    ]
    return dedupe_preserve_order(normalized)


def _normalize_retrieved_ids(retrieved_cases: Sequence[RetrievedCase | str]) -> list[str]:
    normalized: list[str] = []
    for item in retrieved_cases:
        raw = item.case_id if isinstance(item, RetrievedCase) else item
        if raw is None or not str(raw).strip():
            continue
        normalized.append(normalize_case_id_token(str(raw)))
    return dedupe_preserve_order(normalized)


def verify_citations(
    synthesis: ClinicalSynthesis,
    retrieved_cases: Sequence[RetrievedCase | str],
) -> CitationVerification:
    """Verify structured and inline citations against the retrieved reference case set."""
    retrieved_ids = _normalize_retrieved_ids(retrieved_cases)
    retrieved_set = set(retrieved_ids)

    structured_ids = extract_structured_case_ids(synthesis)

    narrative_segments: list[str | None] = [
        synthesis.summary,
        synthesis.comparative_reasoning,
        *synthesis.key_visual_findings,
        *synthesis.caveats,
        *(diff.rationale for diff in synthesis.differentials),
    ]
    inline_raw: list[str] = []
    for segment in narrative_segments:
        inline_raw.extend(extract_inline_case_ids(segment))
    inline_ids = dedupe_preserve_order(inline_raw)

    all_cited = dedupe_preserve_order([*structured_ids, *inline_ids])
    valid_citations = [cid for cid in all_cited if cid in retrieved_set]
    hallucinated_citations = [cid for cid in all_cited if cid not in retrieved_set]

    citation_precision: float | None = (
        round(len(valid_citations) / len(all_cited), 4) if all_cited else None
    )

    grounded_differential_ratio: float | None
    if not synthesis.differentials or not retrieved_set:
        grounded_differential_ratio = None
    else:
        grounded_count = sum(
            1
            for diff in synthesis.differentials
            if any(
                normalize_case_id_token(cid) in retrieved_set
                for cid in diff.supporting_case_ids
            )
        )
        grounded_differential_ratio = round(
            grounded_count / len(synthesis.differentials), 4
        )

    return CitationVerification(
        retrieved_case_ids=retrieved_ids,
        cited_case_ids=all_cited,
        valid_citations=valid_citations,
        hallucinated_citations=hallucinated_citations,
        citation_precision=citation_precision,
        grounded_differential_ratio=grounded_differential_ratio,
        inline_citations_found=inline_ids,
        structured_citations_found=structured_ids,
    )


def attach_citation_verification(
    synthesis: ClinicalSynthesis,
    retrieved_cases: Sequence[RetrievedCase | str],
) -> ClinicalSynthesis:
    """Return a copy of ``synthesis`` with ``citation_verification`` and synced ``cited_case_ids``."""
    verification = verify_citations(synthesis, retrieved_cases)
    return synthesis.model_copy(
        update={
            "citation_verification": verification,
            "cited_case_ids": verification.cited_case_ids,
        }
    )


def aggregate_citation_metrics(
    verifications: Sequence[CitationVerification],
) -> dict[str, Any]:
    """Aggregate citation faithfulness metrics across a batch of evaluated cases."""
    total_cases = len(verifications)
    if total_cases == 0:
        return {
            "total_cases": 0,
            "cases_with_citations": 0,
            "cases_with_hallucinations": 0,
            "hallucination_rate": None,
            "macro_citation_precision": None,
            "micro_citation_precision": None,
            "mean_grounded_differential_ratio": None,
            "total_valid_citations": 0,
            "total_hallucinated_citations": 0,
        }

    cases_with_citations = sum(1 for v in verifications if v.cited_case_ids)
    cases_with_hallucinations = sum(1 for v in verifications if v.hallucinated_citations)

    precisions = [v.citation_precision for v in verifications if v.citation_precision is not None]
    grounded_ratios = [
        v.grounded_differential_ratio
        for v in verifications
        if v.grounded_differential_ratio is not None
    ]

    total_valid = sum(len(v.valid_citations) for v in verifications)
    total_hallucinated = sum(len(v.hallucinated_citations) for v in verifications)
    total_cited = total_valid + total_hallucinated

    return {
        "total_cases": total_cases,
        "cases_with_citations": cases_with_citations,
        "cases_with_hallucinations": cases_with_hallucinations,
        "hallucination_rate": round(cases_with_hallucinations / total_cases, 4),
        "macro_citation_precision": (
            round(sum(precisions) / len(precisions), 4) if precisions else None
        ),
        "micro_citation_precision": (
            round(total_valid / total_cited, 4) if total_cited > 0 else None
        ),
        "mean_grounded_differential_ratio": (
            round(sum(grounded_ratios) / len(grounded_ratios), 4)
            if grounded_ratios
            else None
        ),
        "total_valid_citations": total_valid,
        "total_hallucinated_citations": total_hallucinated,
    }
