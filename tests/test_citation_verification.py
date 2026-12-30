"""Offline unit tests for automated citation faithfulness verification."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from medrag.retrieval.hybrid import RetrievedCase
from medrag.vlm import (
    CitationVerification,
    ClinicalSynthesis,
    DifferentialItem,
    MockVLMClient,
    aggregate_citation_metrics,
    attach_citation_verification,
    build_rag_prompt,
    build_zero_shot_prompt,
    extract_inline_case_ids,
    verify_citations,
)


def _make_case(rank: int, case_id: str) -> RetrievedCase:
    return RetrievedCase(
        rank=rank,
        case_id=case_id,
        image_id=f"{case_id}_img1",
        image_filename=f"{case_id}_img1.png",
        image_url=f"/api/images/{case_id}_img1.png",
        fused_score=0.05 - (rank * 0.002),
        modality="MR",
        plane="Axial",
        location_category="Head",
        location="Brain",
        diagnosis="Meningioma",
    )


def _make_synthesis(
    *,
    mode: str = "rag",
    summary: str = "Summary.",
    comparative_reasoning: str = "",
    key_visual_findings: list[str] | None = None,
    caveats: list[str] | None = None,
    differentials: list[DifferentialItem] | None = None,
    cited_case_ids: list[str] | None = None,
) -> ClinicalSynthesis:
    return ClinicalSynthesis(
        mode=mode,  # type: ignore[arg-type]
        provider="stub",
        model="stub-v1",
        summary=summary,
        comparative_reasoning=comparative_reasoning,
        key_visual_findings=key_visual_findings or [],
        caveats=caveats or [],
        differentials=differentials or [],
        cited_case_ids=cited_case_ids or [],
    )


def test_extract_inline_case_ids_patterns_and_order() -> None:
    text = (
        "Comparing [Case-Based RAG] output: primary match [Case MPX1001] and "
        "neighbors [Case MPX1002, Case mpx1003]. Also ignore AMPX1001 and MPX1001B. "
        "Bare MPX1004, image MPX1005_synpic10.png, repeat MPX1001, "
        "plus fabricated [Case 9999] and [Case CASE_42]."
    )
    extracted = extract_inline_case_ids(text)
    assert extracted == [
        "MPX1001",
        "MPX1002",
        "MPX1003",
        "MPX1004",
        "MPX1005",
        "9999",
        "CASE_42",
    ]
    assert extract_inline_case_ids("") == []
    assert extract_inline_case_ids(None) == []


def test_verify_citations_perfect_rag() -> None:
    retrieved = [_make_case(1, "MPX1001"), _make_case(2, "MPX1002")]
    syn = _make_synthesis(
        summary="Strong concordance with [Case MPX1001] and partial overlap with [Case MPX1002].",
        comparative_reasoning="Dural tail matches [Case MPX1001].",
        differentials=[
            DifferentialItem(rank=1, diagnosis="Meningioma", confidence="high", supporting_case_ids=["MPX1001"]),
            DifferentialItem(rank=2, diagnosis="Schwannoma", confidence="low", supporting_case_ids=["MPX1002"]),
        ],
        cited_case_ids=["MPX1001", "MPX1002"],
    )
    result = verify_citations(syn, retrieved)
    assert result.retrieved_case_ids == ["MPX1001", "MPX1002"]
    assert result.valid_citations == ["MPX1001", "MPX1002"]
    assert result.hallucinated_citations == []
    assert result.citation_precision == 1.0
    assert result.grounded_differential_ratio == 1.0
    assert result.inline_citations_found == ["MPX1001", "MPX1002"]
    assert result.structured_citations_found == ["MPX1001", "MPX1002"]


def test_verify_citations_mixed_valid_hallucinated_and_refuted_rationale() -> None:
    retrieved = ["MPX1001", "MPX1002"]
    syn = _make_synthesis(
        summary="Findings resemble [Case MPX1001] and possibly [Case MPX9999].",
        differentials=[
            DifferentialItem(
                rank=1,
                diagnosis="Meningioma",
                confidence="high",
                rationale="Matches [Case MPX1001].",
                supporting_case_ids=["MPX1001"],
            ),
            DifferentialItem(
                rank=2,
                diagnosis="Glioma",
                confidence="moderate",
                rationale="Weakly compared to MPX8888.",
                supporting_case_ids=["MPX8888"],
            ),
            DifferentialItem(
                rank=3,
                diagnosis="Metastasis",
                confidence="low",
                rationale="Unlike [Case MPX1001], lacks a dural tail.",
                supporting_case_ids=[],
            ),
        ],
        cited_case_ids=["MPX1001"],
    )
    result = verify_citations(syn, retrieved)
    assert result.valid_citations == ["MPX1001"]
    assert result.hallucinated_citations == ["MPX8888", "MPX9999"]
    assert result.citation_precision == round(1 / 3, 4)
    # Only differential #1 has a valid supporting_case_id; differential #3 only mentions MPX1001 negatively.
    assert result.grounded_differential_ratio == round(1 / 3, 4)


def test_verify_citations_zero_shot_clean_and_hallucinating() -> None:
    clean_zs = _make_synthesis(
        mode="zero_shot",
        summary="Assessment based on imaging alone.",
        differentials=[DifferentialItem(rank=1, diagnosis="Meningioma")],
    )
    clean_res = verify_citations(clean_zs, [])
    assert clean_res.hallucinated_citations == []
    assert clean_res.citation_precision is None
    assert clean_res.grounded_differential_ratio is None

    bad_zs = _make_synthesis(
        mode="zero_shot",
        summary="Looks similar to [Case MPX1001].",
        differentials=[DifferentialItem(rank=1, diagnosis="Meningioma")],
    )
    bad_res = verify_citations(bad_zs, [])
    assert bad_res.hallucinated_citations == ["MPX1001"]
    assert bad_res.citation_precision == 0.0
    assert bad_res.grounded_differential_ratio is None


def test_attach_citation_verification_immutable_and_syncs_ids() -> None:
    original = _make_synthesis(
        summary="Matches [Case MPX1001] and also notes [Case MPX9999].",
        cited_case_ids=["MPX1001"],
    )
    updated = attach_citation_verification(original, [_make_case(1, "MPX1001")])

    assert original.citation_verification is None
    assert original.cited_case_ids == ["MPX1001"]
    assert updated.citation_verification is not None
    assert updated.cited_case_ids == ["MPX1001", "MPX9999"]
    assert updated.citation_verification.hallucinated_citations == ["MPX9999"]
    assert updated.citation_verification.citation_precision == 0.5


def test_aggregate_citation_metrics() -> None:
    empty = aggregate_citation_metrics([])
    assert empty["total_cases"] == 0
    assert empty["hallucination_rate"] is None
    assert empty["macro_citation_precision"] is None
    assert empty["micro_citation_precision"] is None
    assert empty["mean_grounded_differential_ratio"] is None

    batch = [
        CitationVerification(
            retrieved_case_ids=["MPX1001"],
            cited_case_ids=["MPX1001"],
            valid_citations=["MPX1001"],
            hallucinated_citations=[],
            citation_precision=1.0,
            grounded_differential_ratio=1.0,
        ),
        CitationVerification(
            retrieved_case_ids=["MPX1002"],
            cited_case_ids=["MPX1002", "MPX9999"],
            valid_citations=["MPX1002"],
            hallucinated_citations=["MPX9999"],
            citation_precision=0.5,
            grounded_differential_ratio=0.3333,
        ),
        CitationVerification(
            retrieved_case_ids=["MPX1003"],
            cited_case_ids=[],
            valid_citations=[],
            hallucinated_citations=[],
            citation_precision=None,
            grounded_differential_ratio=None,
        ),
    ]
    agg = aggregate_citation_metrics(batch)
    assert agg["total_cases"] == 3
    assert agg["cases_with_citations"] == 2
    assert agg["cases_with_hallucinations"] == 1
    assert agg["hallucination_rate"] == round(1 / 3, 4)
    assert agg["macro_citation_precision"] == 0.75
    assert agg["micro_citation_precision"] == round(2 / 3, 4)
    assert agg["mean_grounded_differential_ratio"] == round((1.0 + 0.3333) / 2, 4)
    assert agg["total_valid_citations"] == 2
    assert agg["total_hallucinated_citations"] == 1


def test_citation_verifier_end_to_end_with_mock_client(tmp_path: Path) -> None:
    client = MockVLMClient(cache_dir=tmp_path / "mock_cache")
    img = Image.new("RGB", (24, 24))
    refs = [_make_case(1, "MPX1010"), _make_case(2, "MPX1022")]

    rag_p = build_rag_prompt(retrieved_cases=refs, query_image=img, clinical_notes="Headache.")
    rag_syn = client.synthesize(
        mode="rag",
        system_prompt=rag_p.system_prompt,
        user_prompt=rag_p.user_prompt,
        images=rag_p.images,
    )
    rag_verified = attach_citation_verification(rag_syn, refs)
    assert rag_verified.citation_verification is not None
    assert rag_verified.citation_verification.citation_precision == 1.0
    assert rag_verified.citation_verification.hallucinated_citations == []

    zs_p = build_zero_shot_prompt(query_image=img, clinical_notes="Headache.")
    zs_syn = client.synthesize(
        mode="zero_shot",
        system_prompt=zs_p.system_prompt,
        user_prompt=zs_p.user_prompt,
        images=zs_p.images,
    )
    zs_verified = attach_citation_verification(zs_syn, [])
    assert zs_verified.citation_verification is not None
    assert zs_verified.citation_verification.hallucinated_citations == []
    assert zs_verified.citation_verification.citation_precision is None
