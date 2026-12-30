"""Offline unit tests for matched Zero-Shot vs. Case-Based RAG clinical prompts."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest
from PIL import Image

from medrag.retrieval.hybrid import RetrievedCase
from medrag.vlm import (
    PROMPT_VERSION,
    REQUIRED_JSON_KEYS,
    MockVLMClient,
    QueryContext,
    build_rag_prompt,
    build_synthesis_prompt,
    build_zero_shot_prompt,
    format_reference_case,
    load_reference_images,
)


def _make_case(
    rank: int,
    case_id: str,
    *,
    image_filename: str | None = None,
    diagnosis: str = "Meningioma",
    findings: str = "Extra-axial dural-based enhancing mass.",
    caption: str = "Axial T1+C MR demonstrating dural tail.",
) -> RetrievedCase:
    fname = image_filename if image_filename is not None else f"{case_id}_img1.png"
    return RetrievedCase(
        rank=rank,
        case_id=case_id,
        image_id=f"{case_id}_img1",
        image_filename=fname,
        image_url=f"/api/images/{fname}",
        fused_score=0.05 - (rank * 0.002),
        modality="MR",
        plane="Axial",
        location_category="Head",
        location="Brain",
        age="54",
        sex="F",
        diagnosis=diagnosis,
        diagnosis_norm=diagnosis.lower(),
        topic_title="Intracranial Meningioma",
        topic_category="Neoplasm",
        acr_code="1.3",
        findings=findings,
        caption=caption,
        history="Progressive headache for 3 months.",
        exam="Mild left visual field cut.",
        differential_diagnosis="Schwannoma, dural metastasis",
    )


def _save_tiny_png(path: Path, color: tuple[int, int, int] = (20, 40, 60)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (32, 24), color=(*color, 255))
    img.save(path, format="PNG")


def test_query_context_pre_diagnosis_only() -> None:
    field_names = {f.name for f in fields(QueryContext)}
    forbidden = {"diagnosis", "diagnosis_norm", "findings", "caption", "differential_diagnosis"}
    assert field_names.isdisjoint(forbidden)
    assert field_names == {
        "clinical_notes",
        "modality",
        "location_category",
        "location",
        "plane",
        "age",
        "sex",
    }


def test_zero_shot_prompt_contract_and_validation() -> None:
    with pytest.raises(ValueError):
        build_zero_shot_prompt()

    img = Image.new("RGB", (32, 32), color=(10, 20, 30))

    # Image-only
    img_only = build_zero_shot_prompt(query_image=img)
    assert img_only.mode == "zero_shot"
    assert img_only.prompt_version == PROMPT_VERSION
    assert img_only.allowed_case_ids == []
    assert img_only.reference_images_included == 0
    assert [i.label for i in img_only.images] == ["Query Scan"]
    assert "None provided" in img_only.user_prompt

    # Text-only
    txt_only = build_zero_shot_prompt(clinical_notes="Sudden severe headache.")
    assert txt_only.images == []
    assert "Sudden severe headache." in txt_only.user_prompt

    # Multimodal
    ctx = QueryContext(modality="CT", plane="Axial", location="Brain", age="62", sex="M")
    mm = build_zero_shot_prompt(
        query_image=img,
        query=ctx,
        clinical_notes="Acute hemiparesis.",
    )
    assert "CT" in mm.user_prompt
    assert "Acute hemiparesis." in mm.user_prompt
    assert "do not cite any mpx case ids" in mm.user_prompt.lower()
    assert "do not invent" in mm.system_prompt.lower()
    for key in REQUIRED_JSON_KEYS:
        assert f'"{key}"' in mm.system_prompt


def test_rag_prompt_formatting_truncation_and_allowlist() -> None:
    long_findings = "Enhancing lesion " * 60
    c1 = _make_case(1, "MPX1001", diagnosis="Meningioma", findings=long_findings)
    c1_dup = _make_case(2, "mpx1001", diagnosis="Duplicate Entry")
    c2 = _make_case(3, "MPX1002", diagnosis="Glioblastoma")
    c3 = _make_case(4, "MPX1003", diagnosis="Brain abscess")

    formatted = format_reference_case(c1, max_field_chars=120)
    assert "[Case MPX1001]" in formatted
    assert "Confirmed diagnosis: Meningioma" in formatted
    assert "Image caption:" in formatted
    assert "..." in formatted

    built = build_rag_prompt(
        retrieved_cases=[c1, c1_dup, c2, c3],
        query_image=Image.new("RGB", (32, 32)),
        clinical_notes="Headache and seizure.",
        max_cases=2,
        max_field_chars=140,
    )
    assert built.mode == "rag"
    assert built.allowed_case_ids == ["MPX1001", "MPX1002"]
    assert "MPX1003" not in built.user_prompt
    assert "Duplicate Entry" not in built.user_prompt
    assert "Allowed reference case IDs: MPX1001, MPX1002" in built.system_prompt
    assert "anti-anchoring" in built.system_prompt.lower()
    assert "never cite" in built.system_prompt.lower()
    assert "[Case MPXxxxx]" in built.system_prompt


def test_rag_prompt_reference_images_and_traversal_safety(tmp_path: Path) -> None:
    imgs_dir = tmp_path / "imgs"
    _save_tiny_png(imgs_dir / "MPX1001_img1.png", (10, 20, 30))
    _save_tiny_png(imgs_dir / "MPX1002_img1.png", (40, 50, 60))
    _save_tiny_png(imgs_dir / "MPX1003_img1.png", (70, 80, 90))
    _save_tiny_png(tmp_path / "secret.png", (200, 10, 10))

    cases = [
        _make_case(1, "MPX1001", image_filename="../secret.png"),  # traversal attempt -> must skip
        _make_case(2, "MPX1002", image_filename="missing.png"),  # missing -> skip gracefully
        _make_case(3, "MPX1003", image_filename="MPX1003_img1.png"),  # valid
        _make_case(4, "MPX1004", image_filename="MPX1001_img1.png"),  # valid (2nd loaded)
    ]

    loaded = load_reference_images(cases, images_dir=imgs_dir, max_reference_images=1)
    assert len(loaded) == 1
    assert loaded[0].image.mode == "RGB"
    assert "Reference Case MPX1003" in loaded[0].label

    prompt = build_rag_prompt(
        retrieved_cases=cases,
        query_image=Image.new("RGB", (16, 16)),
        images_dir=imgs_dir,
        max_reference_images=3,
    )
    assert prompt.reference_images_included == 2
    assert len(prompt.images) == 3  # 1 query + 2 valid refs
    assert prompt.images[0].label == "Query Scan"
    assert all("secret" not in img.label.lower() for img in prompt.images)
    assert "MPX1003" in prompt.images[1].label
    assert "MPX1004" in prompt.images[2].label


def test_rag_prompt_empty_retrieval_fallback() -> None:
    prompt = build_rag_prompt(
        retrieved_cases=[],
        query_image=Image.new("RGB", (16, 16)),
        clinical_notes="Unusual presentation.",
    )
    assert prompt.mode == "rag"
    assert prompt.allowed_case_ids == []
    assert prompt.reference_images_included == 0
    assert "no reference cases" in prompt.system_prompt.lower()
    assert "none retrieved" in prompt.user_prompt.lower()


def test_matched_schema_and_mock_client_integration(tmp_path: Path) -> None:
    cases = [_make_case(1, "MPX1010"), _make_case(2, "MPX1022")]
    q_img = Image.new("RGB", (24, 24))

    zs = build_synthesis_prompt(mode="zero_shot", query_image=q_img, clinical_notes="Headache.")
    rag = build_synthesis_prompt(
        mode="rag",
        query_image=q_img,
        clinical_notes="Headache.",
        retrieved_cases=cases,
    )

    for key in REQUIRED_JSON_KEYS:
        assert f'"{key}"' in zs.system_prompt
        assert f'"{key}"' in rag.system_prompt

    mock = MockVLMClient(cache_dir=tmp_path / "mock_cache")
    zs_out = mock.synthesize(
        mode="zero_shot",
        system_prompt=zs.system_prompt,
        user_prompt=zs.user_prompt,
        images=zs.images,
    )
    assert zs_out.cited_case_ids == []

    rag_out = mock.synthesize(
        mode="rag",
        system_prompt=rag.system_prompt,
        user_prompt=rag.user_prompt,
        images=rag.images,
    )
    assert rag_out.cited_case_ids
    assert set(rag_out.cited_case_ids).issubset(set(rag.allowed_case_ids))

    with pytest.raises(ValueError):
        build_synthesis_prompt(mode="invalid", query_image=q_img)  # type: ignore[arg-type]
