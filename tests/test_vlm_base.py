"""Unit tests for the provider-agnostic VLM base layer, schemas, disk cache, mock client, and factory."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from medrag.config import Settings
from medrag.vlm import (
    BaseVLMClient,
    DifferentialItem,
    LabeledImage,
    MockVLMClient,
    VLMConfigurationError,
    VLMDiskCache,
    VLMResponse,
    VLMUsage,
    compute_cache_key,
    create_vlm_client,
    extract_json_object,
    hash_pil_image,
    image_to_bytes,
    image_to_data_url,
    normalize_case_id_token,
    parse_clinical_synthesis,
    prepare_image,
    resolve_vlm_provider,
    vlm_status,
)


def _make_rgb_image(size: tuple[int, int] = (32, 24), color: tuple[int, int, int] = (40, 80, 120)) -> Image.Image:
    return Image.new("RGB", size, color=color)


class _CountingStubVLM(BaseVLMClient):
    """Test double that counts uncached invocations."""

    provider = "stub"
    is_mock = False

    def __init__(self, payload_text: str, *, cache_dir: Path | None = None, cache_enabled: bool = True, max_image_side: int | None = None) -> None:
        super().__init__(
            model="stub-v1",
            cache_dir=cache_dir,
            cache_enabled=cache_enabled,
            max_image_side=max_image_side,
        )
        self.payload_text = payload_text
        self.call_count = 0
        self.last_images: list[LabeledImage] = []

    def _generate_uncached(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        images: list[LabeledImage],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> tuple[str, VLMUsage]:
        self.call_count += 1
        self.last_images = images
        return self.payload_text, VLMUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30)


def test_differential_item_normalization() -> None:
    item = DifferentialItem(
        rank=1,
        diagnosis="Glioblastoma",
        confidence="Medium",  # type: ignore[arg-type]
        supporting_case_ids=["[Case MPX1001]", "case: mpx1001", "MPX9999", "CASE_X"],
    )
    assert item.confidence == "moderate"
    assert item.supporting_case_ids == ["MPX1001", "MPX9999", "CASE_X"]

    assert DifferentialItem(rank=2, diagnosis="Test", confidence="HI").confidence == "high"  # type: ignore[arg-type]
    assert DifferentialItem(rank=3, diagnosis="Test", confidence="lo").confidence == "low"  # type: ignore[arg-type]
    assert DifferentialItem(rank=4, diagnosis="Test", confidence="uncertain").confidence == "moderate"  # type: ignore[arg-type]

    single = DifferentialItem(rank=1, diagnosis="Stroke", supporting_case_ids="case-mpx2042")  # type: ignore[arg-type]
    assert single.supporting_case_ids == ["MPX2042"]

    assert normalize_case_id_token("  [Case #mpx0012] ") == "MPX0012"
    assert normalize_case_id_token("NOT_AN_ID") == "NOT_AN_ID"


def test_extract_json_object_variants() -> None:
    plain = '{"summary": "ok", "differentials": []}'
    assert extract_json_object(plain) == {"summary": "ok", "differentials": []}

    fenced = "Here is the analysis:\n```json\n{\"summary\": \"fenced\", \"score\": 1}\n```\nDone."
    assert extract_json_object(fenced) == {"summary": "fenced", "score": 1}

    prose_and_braces = "Note {not json} before payload: {\"summary\": \"after braces\"} trailing text."
    assert extract_json_object(prose_and_braces) == {"summary": "after braces"}

    assert extract_json_object("[1, 2, 3]") is None
    assert extract_json_object("No JSON present here.") is None
    assert extract_json_object("   ") is None


def test_parse_clinical_synthesis_valid_coercion_and_fallback() -> None:
    full_payload = {
        "summary": "Primary finding matches meningioma.",
        "key_visual_findings": "Extra-axial dural-based enhancing mass",
        "comparative_reasoning": "Similar contour to [Case MPX1010].",
        "differentials": [
            {"diagnosis": "Meningioma", "confidence": "high", "supporting_case_ids": ["[Case MPX1010]"]},
            {"name": "Schwannoma", "confidence": "low", "supporting_case_ids": ["mpx1022"]},
            "Dural metastasis",
        ],
        "caveats": "Limited to a single axial slice.",
        "cited_case_ids": ["MPX1010"],
    }
    resp = VLMResponse(
        provider="stub",
        model="stub-v1",
        raw_text=json.dumps(full_payload),
        parsed_json=full_payload,
        usage=VLMUsage(prompt_tokens=12, completion_tokens=34, total_tokens=46),
        latency_ms=12.5,
        cached=True,
        cache_key="abc123",
    )
    synthesis = parse_clinical_synthesis(resp, mode="rag")
    assert synthesis.mode == "rag"
    assert synthesis.summary == "Primary finding matches meningioma."
    assert synthesis.key_visual_findings == ["Extra-axial dural-based enhancing mass"]
    assert synthesis.caveats == ["Limited to a single axial slice."]
    assert [d.rank for d in synthesis.differentials] == [1, 2, 3]
    assert synthesis.differentials[1].diagnosis == "Schwannoma"
    assert synthesis.differentials[2].diagnosis == "Dural metastasis"
    assert synthesis.cited_case_ids == ["MPX1010", "MPX1022"]
    assert synthesis.cached is True
    assert synthesis.cache_key == "abc123"
    assert len(synthesis.parse_warnings) >= 3

    # Non-JSON raw text fallback
    bad_resp = VLMResponse(provider="stub", model="stub-v1", raw_text="Plain narrative output.")
    fallback = parse_clinical_synthesis(bad_resp, mode="zero_shot")
    assert fallback.summary == "Plain narrative output."
    assert fallback.differentials == []
    assert fallback.parse_warnings
    assert "Failed to extract structured JSON object" in fallback.parse_warnings[0]


def test_image_helpers() -> None:
    rgba = Image.new("RGBA", (128, 64), color=(10, 20, 30, 255))
    downscaled = prepare_image(rgba, max_side=64)
    assert downscaled.mode == "RGB"
    assert downscaled.size == (64, 32)

    small = _make_rgb_image((32, 24))
    unchanged = prepare_image(small, max_side=64)
    assert unchanged.size == (32, 24)

    with pytest.raises(ValueError):
        prepare_image(small, max_side=0)

    png_bytes = image_to_bytes(rgba, fmt="PNG")
    assert png_bytes.startswith(b"\x89PNG")

    data_url = image_to_data_url(rgba, fmt="JPEG", jpeg_quality=85)
    assert data_url.startswith("data:image/jpeg;base64,")
    decoded = base64.b64decode(data_url.split(",", 1)[1])
    assert Image.open(io.BytesIO(decoded)).mode == "RGB"


def test_vlm_disk_cache_and_key_determinism(tmp_path: Path) -> None:
    img_a = _make_rgb_image((16, 16), (10, 20, 30))
    # Round-trip through PNG bytes to ensure format/metadata independence
    buf = io.BytesIO()
    img_a.save(buf, format="PNG")
    buf.seek(0)
    img_png = Image.open(buf)

    bmp_buf = io.BytesIO()
    img_a.save(bmp_buf, format="BMP")
    bmp_buf.seek(0)
    img_bmp = Image.open(bmp_buf)

    assert hash_pil_image(img_png) == hash_pil_image(img_bmp)

    base_kwargs = dict(
        provider="stub",
        model="stub-v1",
        system_prompt="sys",
        user_prompt="user",
        images=[LabeledImage(img_png, "query")],
        temperature=0.0,
        max_tokens=512,
        json_mode=True,
    )
    key = compute_cache_key(**base_kwargs)
    assert key == compute_cache_key(**{**base_kwargs, "images": [LabeledImage(img_bmp, "query")]})
    assert key != compute_cache_key(**{**base_kwargs, "user_prompt": "different"})
    assert key != compute_cache_key(**{**base_kwargs, "model": "stub-v2"})
    assert key != compute_cache_key(**{**base_kwargs, "temperature": 0.2})
    assert key != compute_cache_key(**{**base_kwargs, "images": [LabeledImage(img_png, "ref_1")]})
    assert key != compute_cache_key(**{**base_kwargs, "images": [LabeledImage(_make_rgb_image((16, 16), (99, 20, 30)), "query")]})

    cache = VLMDiskCache(tmp_path / "vlm_cache")
    assert cache.get(key) is None
    assert cache.misses == 1

    resp = VLMResponse(provider="stub", model="stub-v1", raw_text='{"summary": "cached"}', latency_ms=42.5)
    written_path = cache.set(key, resp)
    assert written_path == tmp_path / "vlm_cache" / key[:2] / f"{key}.json"
    assert written_path.is_file()

    hit = cache.get(key)
    assert hit is not None
    assert hit.cached is True
    assert hit.cache_key == key
    assert hit.latency_ms == 42.5
    assert cache.hits == 1

    stats = cache.stats()
    assert stats["entries"] == 1
    assert stats["size_bytes"] > 0
    assert stats["hits"] == 1
    assert stats["misses"] == 1

    # Corrupt file should safely return None (cache miss) without raising
    written_path.write_text("{corrupted json", encoding="utf-8")
    assert cache.get(key) is None
    assert cache.misses == 2

    assert cache.delete(key) is True
    assert cache.delete(key) is False

    cache.set(key, resp)
    assert cache.clear() == 1
    assert cache.stats()["entries"] == 0


def test_base_vlm_client_caching_and_synthesize(tmp_path: Path) -> None:
    payload = json.dumps(
        {
            "summary": "Consistent with acoustic neuroma.",
            "key_visual_findings": ["CPA mass"],
            "comparative_reasoning": "Matches [Case MPX1005].",
            "differentials": [{"rank": 1, "diagnosis": "Vestibular schwannoma", "confidence": "high", "supporting_case_ids": ["MPX1005"]}],
            "caveats": ["Single image"],
            "cited_case_ids": ["MPX1005"],
        }
    )
    stub = _CountingStubVLM(payload, cache_dir=tmp_path / "cache", max_image_side=32)
    img = _make_rgb_image((64, 64))

    r1 = stub.generate(system_prompt="sys", user_prompt="q1", images=[img])
    assert stub.call_count == 1
    assert r1.cached is False
    assert r1.cache_key is not None
    assert stub.last_images[0].image.size == (32, 32)

    r2 = stub.generate(system_prompt="sys", user_prompt="q1", images=[img])
    assert stub.call_count == 1
    assert r2.cached is True
    assert r2.cache_key == r1.cache_key
    assert r2.raw_text == r1.raw_text
    assert r2.latency_ms == r1.latency_ms

    # Different prompt misses cache
    r3 = stub.generate(system_prompt="sys", user_prompt="q2", images=[img])
    assert stub.call_count == 2
    assert r3.cached is False

    # Explicit bypass skips cache
    r4 = stub.generate(system_prompt="sys", user_prompt="q1", images=[img], use_cache=False)
    assert stub.call_count == 3
    assert r4.cached is False

    # synthesize() uses cache hit for q1
    syn = stub.synthesize(mode="rag", system_prompt="sys", user_prompt="q1", images=[img])
    assert stub.call_count == 3
    assert syn.cached is True
    assert syn.cited_case_ids == ["MPX1005"]
    assert syn.differentials[0].diagnosis == "Vestibular schwannoma"


def test_mock_vlm_client_rag_and_zero_shot(tmp_path: Path) -> None:
    client = MockVLMClient(cache_dir=tmp_path / "mock_cache")
    assert client.is_mock is True

    rag_prompt = "Query case vs. Reference Case [MPX1010] and Case MPX1022."
    rag_syn = client.synthesize(
        mode="rag",
        system_prompt="sys",
        user_prompt=rag_prompt,
        images=[_make_rgb_image((32, 32))],
    )
    assert rag_syn.is_mock is True
    assert rag_syn.cached is False
    assert rag_syn.cited_case_ids == ["MPX1010", "MPX1022"]
    assert "[Case MPX1010]" in rag_syn.summary
    assert rag_syn.usage.total_tokens is not None and rag_syn.usage.total_tokens > 0

    # Repeat hits disk cache
    rag_syn_2 = client.synthesize(
        mode="rag",
        system_prompt="sys",
        user_prompt=rag_prompt,
        images=[_make_rgb_image((32, 32))],
    )
    assert rag_syn_2.cached is True

    zs_syn = client.synthesize(
        mode="zero_shot",
        system_prompt="sys",
        user_prompt="Evaluate this axial CT slice with headache.",
        images=[_make_rgb_image((32, 32))],
    )
    assert zs_syn.is_mock is True
    assert zs_syn.cited_case_ids == []
    assert all(d.supporting_case_ids == [] for d in zs_syn.differentials)


def test_factory_resolution_and_secret_redaction(tmp_path: Path) -> None:
    cfg_mock = Settings(_env_file=None, vlm_provider="auto", gemini_api_key=None, cache_dir=tmp_path / "c1")
    assert resolve_vlm_provider(cfg_mock, probe_local=False) == "mock"
    client = create_vlm_client(cfg_mock, probe_local=False)
    assert isinstance(client, MockVLMClient)

    explicit_mock = create_vlm_client(cfg_mock, provider="mock", probe_local=False)
    assert isinstance(explicit_mock, MockVLMClient)

    with pytest.raises(VLMConfigurationError):
        resolve_vlm_provider(cfg_mock, provider_override="gemini", probe_local=False)

    dummy_secret = "SECRET-DUMMY-KEY-NEVER-LEAK-12345"
    cfg_gemini = Settings(_env_file=None, vlm_provider="auto", gemini_api_key=dummy_secret, cache_dir=tmp_path / "c2")
    status = vlm_status(cfg_gemini, probe_local=False)
    assert status["gemini_configured"] is True
    assert status["resolved_provider"] == "gemini"
    assert dummy_secret not in json.dumps(status)
    assert "gemini_api_key" not in status

    with pytest.raises(VLMConfigurationError):
        resolve_vlm_provider(cfg_mock, provider_override="unknown_backend", probe_local=False)
