"""Offline integration tests for the MedRAG FastAPI service."""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from qdrant_client import QdrantClient

from medrag.api.app import create_app
from medrag.api.state import AppState
from medrag.config import Settings
from medrag.data.schemas import CaseRecord, ImageRecord
from medrag.encoders.base import BaseMultimodalEncoder, EncoderSpec, l2_normalize
from medrag.encoders.sparse import MedicalBM25Encoder
from medrag.vectordb.qdrant_store import MedPixQdrantStore, build_point_struct
from medrag.vlm.base import (
    BaseVLMClient,
    VLMConfigurationError,
    VLMError,
    VLMRateLimitError,
)
from medrag.vlm.mock_client import MockVLMClient
from medrag.vlm.schemas import LabeledImage, VLMUsage

_FAKE_GEMINI_SECRET = "AQ.fake-secret-do-not-leak"
_FAKE_HF_SECRET = "hf_secret_token_xyz"


class _FakeEncoder(BaseMultimodalEncoder):
    """Deterministic 4D RGB/keyword encoder for fast offline API tests."""

    def __init__(self, spec: EncoderSpec) -> None:
        self.spec = spec
        self.device = "cpu"

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        del batch_size
        vecs = []
        for im in images:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            r = float(arr[:, :, 0].mean())
            g = float(arr[:, :, 1].mean())
            b = float(arr[:, :, 2].mean())
            vecs.append([r + 1.0, g + 1.0, b + 1.0, 0.1])
        return l2_normalize(np.asarray(vecs))

    def encode_texts(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        del batch_size
        vecs = []
        for t in texts:
            tl = t.lower()
            vecs.append(
                [
                    1.0 if ("glioblastoma" in tl or "brain" in tl or "headache" in tl) else 0.05,
                    1.0 if ("embolism" in tl or "lung" in tl or "dyspnea" in tl) else 0.05,
                    1.0 if ("appendicitis" in tl or "abdomen" in tl or "rlq" in tl) else 0.05,
                    0.05,
                ]
            )
        return l2_normalize(np.asarray(vecs))


class _HallucinatingVLMClient(BaseVLMClient):
    """Returns a valid + hallucinated citation in RAG mode, and a fabricated ID in Zero-Shot."""

    provider = "fake_hallucinating"
    is_mock = False

    def __init__(self) -> None:
        super().__init__(model="fake-hallucinate-v1", cache_enabled=False)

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
        del system_prompt, images, temperature, max_tokens, json_mode
        is_zero_shot = "ZERO-SHOT BASELINE" in user_prompt.upper() or "Zero-Shot Baseline" in user_prompt
        if is_zero_shot:
            payload = {
                "summary": "Zero-shot incorrectly cited [Case MPX8888].",
                "key_visual_findings": ["Test finding."],
                "comparative_reasoning": "Fabricated reference [Case MPX8888].",
                "differentials": [
                    {
                        "rank": 1,
                        "diagnosis": "Glioblastoma Multiforme",
                        "confidence": "moderate",
                        "rationale": "No valid references should appear here.",
                        "supporting_case_ids": [],
                    }
                ],
                "caveats": ["Test caveat."],
                "cited_case_ids": [],
            }
        else:
            payload = {
                "summary": "Compared with [Case MPX1001] and fabricated [Case MPX9999].",
                "key_visual_findings": ["Ring-enhancing mass."],
                "comparative_reasoning": "Matches [Case MPX1001] but also claims [Case MPX9999].",
                "differentials": [
                    {
                        "rank": 1,
                        "diagnosis": "Glioblastoma Multiforme",
                        "confidence": "high",
                        "rationale": "Consistent with [Case MPX1001].",
                        "supporting_case_ids": ["MPX1001"],
                    },
                    {
                        "rank": 2,
                        "diagnosis": "Unseen Mimic",
                        "confidence": "low",
                        "rationale": "Weakly compared to [Case MPX9999].",
                        "supporting_case_ids": ["MPX9999"],
                    },
                ],
                "caveats": ["Test caveat."],
                "cited_case_ids": ["MPX1001", "MPX9999"],
            }
        return json.dumps(payload), VLMUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20)


class _FailingVLMClient(BaseVLMClient):
    """Raises a caller-supplied VLM exception to verify HTTP status mapping."""

    provider = "fake_failing"
    is_mock = False

    def __init__(self, exc: Exception) -> None:
        super().__init__(model="fake-fail-v1", cache_enabled=False)
        self._exc = exc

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
        del system_prompt, user_prompt, images, temperature, max_tokens, json_mode
        raise self._exc


def _save_png(path: Path, rgb: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 24), rgb).save(path, format="PNG")


def _png_bytes(rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), rgb).save(buf, format="PNG")
    return buf.getvalue()


def _build_fixture_world(tmp_path: Path) -> dict[str, Any]:
    raw_dir = tmp_path / "raw"
    images_dir = raw_dir / "images"
    processed_dir = tmp_path / "processed"
    cache_dir = tmp_path / "cache"
    eval_dir = tmp_path / "eval_results"
    figures_dir = eval_dir / "figures"

    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Create real RGB PNGs on disk
    _save_png(images_dir / "MPX1001_s1.png", (250, 10, 10))
    _save_png(images_dir / "MPX1001_s2.png", (240, 20, 20))
    _save_png(images_dir / "MPX1002_s1.png", (10, 250, 10))
    _save_png(images_dir / "MPX1003_s1.png", (10, 10, 250))
    _save_png(images_dir / "MPX2001_t1.png", (245, 15, 15))
    _save_png(images_dir / "MPX2002_t1.png", (15, 245, 15))

    cases = [
        CaseRecord(
            case_id="MPX1001",
            split="index",
            title="Brain Glioblastoma",
            diagnosis="Glioblastoma Multiforme",
            diagnosis_norm="glioblastoma multiforme",
            topic_title="Glioblastoma",
            topic_category="Neoplasm, glial",
            primary_location_category="Head",
            primary_location="Brain and Neuro",
            modalities=["MR"],
            image_ids=["MPX1001_s1", "MPX1001_s2"],
            image_filenames=["MPX1001_s1.png", "MPX1001_s2.png"],
            history="Progressive headache.",
            findings="Ring-enhancing frontal lobe mass.",
            query_text_clinical="55-year-old male. History: Progressive headache.",
        ),
        CaseRecord(
            case_id="MPX1002",
            split="index",
            title="Pulmonary Embolism",
            diagnosis="Pulmonary Embolism",
            diagnosis_norm="pulmonary embolism",
            topic_title="Pulmonary Embolism",
            topic_category="Vascular",
            primary_location_category="Thorax",
            primary_location="Chest, Pulmonary",
            modalities=["CT"],
            image_ids=["MPX1002_s1"],
            image_filenames=["MPX1002_s1.png"],
            history="Acute dyspnea.",
            findings="Filling defect in pulmonary artery.",
            query_text_clinical="42-year-old female. History: Acute dyspnea.",
        ),
        CaseRecord(
            case_id="MPX1003",
            split="index",
            title="Acute Appendicitis",
            diagnosis="Acute appendicitis",
            diagnosis_norm="acute appendicitis",
            topic_title="Appendicitis",
            topic_category="Inflammatory, NOS",
            primary_location_category="Abdomen",
            primary_location="Gastrointestinal",
            modalities=["CT"],
            image_ids=["MPX1003_s1"],
            image_filenames=["MPX1003_s1.png"],
            history="RLQ abdominal pain.",
            findings="Dilated inflamed appendix.",
            query_text_clinical="28-year-old male. History: RLQ abdominal pain.",
        ),
        CaseRecord(
            case_id="MPX2001",
            split="test",
            title="Held-out Glioblastoma",
            diagnosis="Glioblastoma Multiforme",
            diagnosis_norm="glioblastoma multiforme",
            topic_title="Glioblastoma",
            topic_category="Neoplasm, glial",
            primary_location_category="Head",
            primary_location="Brain and Neuro",
            modalities=["MR"],
            image_ids=["MPX2001_t1"],
            image_filenames=["MPX2001_t1.png"],
            history="Severe headache and weakness.",
            findings="Irregular enhancing frontal mass.",
            query_text_clinical="60-year-old male. History: Severe headache and weakness.",
        ),
        CaseRecord(
            case_id="MPX2002",
            split="test",
            title="Held-out Rare Case",
            diagnosis="Rare Unseen Syndrome",
            diagnosis_norm="rare unseen syndrome",
            topic_title="Rare Unseen Syndrome",
            topic_category="Congenital, genetic",
            primary_location_category="Thorax",
            primary_location="Chest, Pulmonary",
            modalities=["CT"],
            image_ids=["MPX2002_t1"],
            image_filenames=["MPX2002_t1.png"],
            history="Chronic cough.",
            findings="Unusual bilateral infiltrates.",
            query_text_clinical="34-year-old female. History: Chronic cough.",
        ),
    ]

    images = [
        ImageRecord(
            image_id="MPX1001_s1",
            image_filename="MPX1001_s1.png",
            case_id="MPX1001",
            split="index",
            modality="MR",
            plane="Axial",
            location_category="Head",
            location="Brain and Neuro",
            age="55",
            sex="M",
            caption="Axial T1+C showing frontal mass",
            diagnosis="Glioblastoma Multiforme",
            diagnosis_norm="glioblastoma multiforme",
            topic_category="Neoplasm, glial",
            query_text_clinical="55-year-old male. History: Progressive headache.",
            index_text_full="MR Axial Head Brain glioblastoma multiforme frontal mass headache",
            index_text_compact="MR Brain glioblastoma multiforme frontal mass",
        ),
        ImageRecord(
            image_id="MPX1001_s2",
            image_filename="MPX1001_s2.png",
            case_id="MPX1001",
            split="index",
            modality="MR",
            plane="Sagittal",
            location_category="Head",
            location="Brain and Neuro",
            age="55",
            sex="M",
            caption="Sagittal view of frontal mass",
            diagnosis="Glioblastoma Multiforme",
            diagnosis_norm="glioblastoma multiforme",
            topic_category="Neoplasm, glial",
            query_text_clinical="55-year-old male. History: Progressive headache.",
            index_text_full="MR Sagittal Head Brain glioblastoma multiforme edema mass",
            index_text_compact="MR Brain glioblastoma multiforme edema",
        ),
        ImageRecord(
            image_id="MPX1002_s1",
            image_filename="MPX1002_s1.png",
            case_id="MPX1002",
            split="index",
            modality="CT",
            plane="Axial",
            location_category="Thorax",
            location="Chest, Pulmonary",
            age="42",
            sex="F",
            caption="CTPA filling defect",
            diagnosis="Pulmonary Embolism",
            diagnosis_norm="pulmonary embolism",
            topic_category="Vascular",
            query_text_clinical="42-year-old female. History: Acute dyspnea.",
            index_text_full="CT Axial Thorax pulmonary embolism lung thrombus dyspnea",
            index_text_compact="CT Thorax pulmonary embolism thrombus",
        ),
        ImageRecord(
            image_id="MPX1003_s1",
            image_filename="MPX1003_s1.png",
            case_id="MPX1003",
            split="index",
            modality="CT",
            plane="Coronal",
            location_category="Abdomen",
            location="Gastrointestinal",
            age="28",
            sex="M",
            caption="Dilated appendix",
            diagnosis="Acute appendicitis",
            diagnosis_norm="acute appendicitis",
            topic_category="Inflammatory, NOS",
            query_text_clinical="28-year-old male. History: RLQ abdominal pain.",
            index_text_full="CT Coronal Abdomen acute appendicitis rlq pain inflamed appendix",
            index_text_compact="CT Abdomen acute appendicitis rlq pain",
        ),
        ImageRecord(
            image_id="MPX2001_t1",
            image_filename="MPX2001_t1.png",
            case_id="MPX2001",
            split="test",
            modality="MR",
            plane="Axial",
            location_category="Head",
            location="Brain and Neuro",
            age="60",
            sex="M",
            caption="Held-out axial frontal mass",
            diagnosis="Glioblastoma Multiforme",
            diagnosis_norm="glioblastoma multiforme",
            topic_category="Neoplasm, glial",
            query_text_clinical="60-year-old male. History: Severe headache and weakness.",
            index_text_full=None,
            index_text_compact=None,
        ),
        ImageRecord(
            image_id="MPX2002_t1",
            image_filename="MPX2002_t1.png",
            case_id="MPX2002",
            split="test",
            modality="CT",
            plane="Axial",
            location_category="Thorax",
            location="Chest, Pulmonary",
            age="34",
            sex="F",
            caption="Held-out rare thoracic CT",
            diagnosis="Rare Unseen Syndrome",
            diagnosis_norm="rare unseen syndrome",
            topic_category="Congenital, genetic",
            query_text_clinical="34-year-old female. History: Chronic cough.",
            index_text_full=None,
            index_text_compact=None,
        ),
    ]

    index_records = [r for r in images if r.split == "index"]
    bm25 = MedicalBM25Encoder().fit_from_records(index_records, min_df=1)

    biomed_spec = EncoderSpec(
        name="biomedclip",
        label="BiomedCLIP (Fake Test)",
        model_id="fake/biomedclip",
        embedding_dim=4,
        image_size=24,
        max_text_tokens=64,
        gated=False,
    )
    medsig_spec = EncoderSpec(
        name="medsiglip",
        label="MedSigLIP (Fake Unindexed)",
        model_id="fake/medsiglip",
        embedding_dim=4,
        image_size=24,
        max_text_tokens=64,
        gated=True,
    )
    encoder_specs = [biomed_spec, medsig_spec]
    encoders = {
        "biomedclip": _FakeEncoder(biomed_spec),
        "medsiglip": _FakeEncoder(medsig_spec),
    }

    store = MedPixQdrantStore(
        QdrantClient(location=":memory:"),
        mode="memory",
        location_desc=":memory:",
    )
    # Index only biomedclip; leave medsiglip unindexed to test HTTP 503 handling
    store.ensure_collection("medpix_biomedclip", dim=4, recreate=True)
    vec_map = {
        "MPX1001_s1": (l2_normalize([0.99, 0.05, 0.05, 0.0]), l2_normalize([0.99, 0.05, 0.05, 0.0])),
        "MPX1001_s2": (l2_normalize([0.90, 0.10, 0.05, 0.0]), l2_normalize([0.85, 0.10, 0.05, 0.0])),
        "MPX1002_s1": (l2_normalize([0.05, 0.99, 0.05, 0.0]), l2_normalize([0.05, 0.99, 0.05, 0.0])),
        "MPX1003_s1": (l2_normalize([0.05, 0.05, 0.99, 0.0]), l2_normalize([0.05, 0.05, 0.99, 0.0])),
    }
    points = [
        build_point_struct(
            rec,
            vec_map[rec.image_id][0].tolist(),
            vec_map[rec.image_id][1].tolist(),
            bm25.encode_document(rec.index_text_full or ""),
        )
        for rec in index_records
    ]
    store.upsert_points("medpix_biomedclip", points)

    # Stub processed audit JSONs
    (processed_dir / "dataset_stats.json").write_text(
        json.dumps({"total_cases": 5, "total_images": 6}), encoding="utf-8"
    )
    (processed_dir / "indexing_summary.json").write_text(
        json.dumps({"qdrant_mode": "memory", "bm25_vocab_terms": len(bm25.vocab)}), encoding="utf-8"
    )
    (processed_dir / "text_separation_audit.json").write_text(
        json.dumps({"test_records_with_index_text": 0}), encoding="utf-8"
    )
    (processed_dir / "raw_audit.json").write_text(
        json.dumps(
            {
                "dataset": "MedPix 2.0 (test fixture)",
                "integrity": {"total_cases": 5},
                "modality": {"type_counts": {"CT": 3, "MR": 3}, "detail_unique_count": 2},
                "organ_taxonomy": {
                    "location_category_cases": {"Head": 2, "Thorax": 2, "Abdomen": 1},
                    "location_category_images": {"Head": 3, "Thorax": 2, "Abdomen": 1},
                    "unique_locations": 3,
                },
                "long_tail": {"unique_raw_diagnoses": 4, "unique_raw_topic_titles": 4},
            }
        ),
        encoding="utf-8",
    )

    # Real + mock benchmark files + figure
    (eval_dir / "retrieval_ablations.json").write_text(
        json.dumps({"recall_at_5": 0.72}), encoding="utf-8"
    )
    (eval_dir / "vlm_eval_gemini.json").write_text(
        json.dumps({"provider": "gemini", "is_mock": False, "citation_precision": 0.98}),
        encoding="utf-8",
    )
    (eval_dir / "vlm_eval_mock.json").write_text(
        json.dumps({"provider": "gemini", "is_mock": False}), encoding="utf-8"
    )
    (eval_dir / "vlm_eval_nested_mock.json").write_text(
        json.dumps({"runs": [{"is_mock": True}]}), encoding="utf-8"
    )
    (eval_dir / "vlm_eval_provider_mock.json").write_text(
        json.dumps({"config": {"vlm_provider": "mock"}}), encoding="utf-8"
    )
    _save_png(figures_dir / "ablation_plot.png", (100, 120, 140))

    settings = Settings(
        qdrant_mode="memory",
        raw_data_dir=raw_dir,
        processed_data_dir=processed_dir,
        cache_dir=cache_dir,
        eval_results_dir=eval_dir,
        gemini_api_key=_FAKE_GEMINI_SECRET,
        HF_TOKEN=_FAKE_HF_SECRET,
    )

    return {
        "settings": settings,
        "store": store,
        "cases": cases,
        "images": images,
        "bm25": bm25,
        "encoder_specs": encoder_specs,
        "encoder_factory": lambda name, _cfg: encoders[name],
        "cache_dir": cache_dir,
    }


@pytest.fixture
def world(tmp_path: Path):
    data = _build_fixture_world(tmp_path)
    yield data
    data["store"].close()


@pytest.fixture
def api_client(world: dict[str, Any]):
    app = create_app(
        settings=world["settings"],
        store=world["store"],
        cases=world["cases"],
        images=world["images"],
        bm25=world["bm25"],
        encoder_factory=world["encoder_factory"],
        encoder_specs=world["encoder_specs"],
        vlm_client=MockVLMClient(cache_dir=world["cache_dir"], cache_enabled=True),
    )
    with TestClient(app) as client:
        yield client


def test_health_endpoint_and_no_secret_leak(api_client: TestClient) -> None:
    resp = api_client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["qdrant_mode"] == "memory"
    assert body["bm25"]["loaded"] is True
    assert body["bm25"]["source_split"] == "index"
    assert body["corpus_loaded"] == {
        "total_cases": 5,
        "index_cases": 3,
        "test_cases": 2,
        "total_images": 6,
        "index_images": 4,
        "test_images": 2,
    }
    enc_map = {e["name"]: e for e in body["encoders"]}
    assert enc_map["biomedclip"]["indexed"] is True
    assert enc_map["biomedclip"]["points"] == 4
    assert enc_map["medsiglip"]["indexed"] is False
    assert enc_map["medsiglip"]["points"] == 0
    assert body["vlm"]["active_model"] == "mock-medrag-v1"
    assert _FAKE_GEMINI_SECRET not in resp.text
    assert _FAKE_HF_SECRET not in resp.text


def test_filters_endpoint_index_split_only(api_client: TestClient) -> None:
    resp = api_client.get("/api/filters")
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_split"] == "index"
    assert sum(item["count"] for item in body["modalities"]) == 4
    assert sum(item["count"] for item in body["location_categories"]) == 4
    assert set(body["fusion_modes"]) == {
        "image_only",
        "cross_modal",
        "text_only",
        "weighted_fusion",
        "rrf_hybrid",
    }
    assert body["encoders"] == ["biomedclip", "medsiglip"]


def test_samples_endpoint_held_out_test_only_and_ground_truth(api_client: TestClient) -> None:
    resp = api_client.get("/api/samples")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_test_cases"] == 2
    assert body["count"] == 2
    by_id = {s["case_id"]: s for s in body["samples"]}
    assert set(by_id.keys()) == {"MPX2001", "MPX2002"}
    assert all(s["split"] == "test" for s in body["samples"])
    assert by_id["MPX2001"]["ground_truth"]["feasible_exact_in_index"] is True
    assert by_id["MPX2002"]["ground_truth"]["feasible_exact_in_index"] is False
    assert by_id["MPX2001"]["ground_truth"]["diagnosis"] == "Glioblastoma Multiforme"

    r_mod = api_client.get("/api/samples", params={"modality": "CT"})
    assert [s["case_id"] for s in r_mod.json()["samples"]] == ["MPX2002"]

    r_loc = api_client.get("/api/samples", params={"location_category": "Head"})
    assert [s["case_id"] for s in r_loc.json()["samples"]] == ["MPX2001"]

    r_feas = api_client.get("/api/samples", params={"feasible_only": "true"})
    assert [s["case_id"] for s in r_feas.json()["samples"]] == ["MPX2001"]

    r_lim = api_client.get("/api/samples", params={"limit": 1})
    assert r_lim.json()["count"] == 1


def test_case_detail_endpoint_found_case_insensitive_and_404(api_client: TestClient) -> None:
    r_upper = api_client.get("/api/cases/MPX1001")
    r_lower = api_client.get("/api/cases/mpx1001")
    assert r_upper.status_code == 200
    assert r_lower.status_code == 200
    body = r_upper.json()
    assert body["case_id"] == "MPX1001"
    assert body["diagnosis"] == "Glioblastoma Multiforme"
    assert len(body["slices"]) == 2
    assert [s["image_url"] for s in body["slices"]] == [
        "/api/images/MPX1001_s1.png",
        "/api/images/MPX1001_s2.png",
    ]
    assert r_lower.json() == body

    r_missing = api_client.get("/api/cases/MPX9999")
    assert r_missing.status_code == 404


def test_images_endpoint_valid_missing_and_path_traversal(api_client: TestClient) -> None:
    r_ok = api_client.get("/api/images/MPX1001_s1.png")
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"] == "image/png"

    r_missing = api_client.get("/api/images/does_not_exist.png")
    assert r_missing.status_code == 404

    for bad in ("..%2F.env", "subdir/evil.png", "secret.txt", "C:evil.png"):
        r_bad = api_client.get(f"/api/images/{bad}")
        assert r_bad.status_code == 400, f"Expected 400 for {bad}, got {r_bad.status_code}"


def test_retrieve_upload_sample_text_and_filters(api_client: TestClient) -> None:
    # Multipart upload + clinical notes (multi-slice dedup on MPX1001)
    r_up = api_client.post(
        "/api/retrieve",
        files={"file": ("query.png", _png_bytes((250, 10, 10)), "image/png")},
        data={
            "clinical_notes": "brain glioblastoma headache",
            "encoder": "biomedclip",
            "fusion_mode": "rrf_hybrid",
            "top_k": "3",
        },
    )
    assert r_up.status_code == 200
    j_up = r_up.json()
    assert j_up["cases"][0]["case_id"] == "MPX1001"
    assert j_up["cases"][0]["matched_slices_in_pool"] == 2
    assert len({c["case_id"] for c in j_up["cases"]}) == len(j_up["cases"])

    # sample_image_id (including uppercase .PNG suffix): auto-sets exclude_case_id, no silent filters
    r_samp = api_client.post(
        "/api/retrieve",
        data={
            "sample_image_id": "MPX2001_t1.PNG",
            "encoder": "biomedclip",
            "fusion_mode": "rrf_hybrid",
            "top_k": "5",
        },
    )
    assert r_samp.status_code == 200
    j_samp = r_samp.json()
    assert j_samp["filters"]["exclude_case_id"] == "MPX2001"
    assert j_samp["filters"]["modality"] is None
    assert j_samp["filters"]["location_category"] is None
    assert len(j_samp["cases"]) == 3  # All 3 index cases across MR/CT and Head/Thorax/Abdomen

    # Text-only retrieval with empty upload field ignored
    r_txt = api_client.post(
        "/api/retrieve",
        files={"file": ("", b"", "application/octet-stream")},
        data={
            "clinical_notes": "acute appendicitis rlq pain",
            "fusion_mode": "text_only",
            "top_k": "3",
        },
    )
    assert r_txt.status_code == 200
    assert r_txt.json()["cases"][0]["case_id"] == "MPX1003"

    # Explicit metadata pre-filter
    r_filt = api_client.post(
        "/api/retrieve",
        data={
            "clinical_notes": "brain headache",
            "fusion_mode": "text_only",
            "modality": "CT",
            "location_category": "Thorax",
            "top_k": "5",
        },
    )
    assert r_filt.status_code == 200
    assert [c["case_id"] for c in r_filt.json()["cases"]] == ["MPX1002"]


def test_retrieve_validation_and_error_codes(api_client: TestClient) -> None:
    assert api_client.post("/api/retrieve", data={}).status_code == 400

    assert (
        api_client.post(
            "/api/retrieve",
            files={"file": ("q.png", _png_bytes((200, 10, 10)), "image/png")},
            data={"sample_image_id": "MPX2001_t1"},
        ).status_code
        == 400
    )

    assert (
        api_client.post(
            "/api/retrieve",
            files={"file": ("bad.png", b"not-a-valid-png", "image/png")},
        ).status_code
        == 400
    )

    assert (
        api_client.post("/api/retrieve", data={"sample_image_id": "NOPE_999"}).status_code == 404
    )

    assert (
        api_client.post(
            "/api/retrieve",
            data={"clinical_notes": "cough", "fusion_mode": "image_only"},
        ).status_code
        == 400
    )

    assert (
        api_client.post(
            "/api/retrieve",
            data={"clinical_notes": "cough", "encoder": "unknown_enc"},
        ).status_code
        == 400
    )

    # medsiglip is registered but unindexed in fixture store -> 503
    assert (
        api_client.post(
            "/api/retrieve",
            data={"clinical_notes": "cough", "encoder": "medsiglip", "fusion_mode": "text_only"},
        ).status_code
        == 503
    )


def test_analyze_rag_zero_shot_compare_and_cache(api_client: TestClient) -> None:
    # RAG mode
    r_rag = api_client.post(
        "/api/analyze",
        data={
            "mode": "rag",
            "sample_image_id": "MPX2001_t1",
            "encoder": "biomedclip",
            "top_k": "3",
            "max_reference_images": "2",
        },
    )
    assert r_rag.status_code == 200
    j_rag = r_rag.json()
    assert j_rag["retrieval"] is not None
    assert j_rag["zero_shot_synthesis"] is None
    assert j_rag["reference_images_included"] == 2
    ver_rag = j_rag["rag_synthesis"]["citation_verification"]
    assert ver_rag["citation_precision"] == 1.0
    assert ver_rag["hallucinated_citations"] == []

    # Zero-shot mode
    r_zs = api_client.post(
        "/api/analyze",
        data={"mode": "zero_shot", "sample_image_id": "MPX2001_t1"},
    )
    assert r_zs.status_code == 200
    j_zs = r_zs.json()
    assert j_zs["retrieval"] is None
    assert j_zs["rag_synthesis"] is None
    assert j_zs["zero_shot_synthesis"]["cited_case_ids"] == []
    assert j_zs["zero_shot_synthesis"]["citation_verification"]["hallucinated_citations"] == []

    # Compare mode (second identical call hits disk cache for both syntheses)
    payload = {
        "mode": "compare",
        "sample_image_id": "MPX2001_t1",
        "encoder": "biomedclip",
        "top_k": "3",
        "max_reference_images": "1",
    }
    r_cmp1 = api_client.post("/api/analyze", data=payload)
    r_cmp2 = api_client.post("/api/analyze", data=payload)
    assert r_cmp1.status_code == 200
    assert r_cmp2.status_code == 200
    j_cmp2 = r_cmp2.json()
    assert j_cmp2["retrieval"] is not None
    assert j_cmp2["rag_synthesis"]["cached"] is True
    assert j_cmp2["zero_shot_synthesis"]["cached"] is True


def test_analyze_citation_verifier_flags_hallucinations(world: dict[str, Any]) -> None:
    app = create_app(
        settings=world["settings"],
        store=world["store"],
        cases=world["cases"],
        images=world["images"],
        bm25=world["bm25"],
        encoder_factory=world["encoder_factory"],
        encoder_specs=world["encoder_specs"],
        vlm_client=_HallucinatingVLMClient(),
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/analyze",
            data={
                "mode": "compare",
                "sample_image_id": "MPX2001_t1",
                "encoder": "biomedclip",
                "top_k": "3",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    rag_ver = body["rag_synthesis"]["citation_verification"]
    zs_ver = body["zero_shot_synthesis"]["citation_verification"]
    assert rag_ver["valid_citations"] == ["MPX1001"]
    assert rag_ver["hallucinated_citations"] == ["MPX9999"]
    assert rag_ver["citation_precision"] == 0.5
    assert zs_ver["hallucinated_citations"] == ["MPX8888"]


@pytest.mark.parametrize(
    ("exc", "expected_status"),
    [
        (VLMRateLimitError("quota exceeded"), 429),
        (VLMConfigurationError("bad config"), 503),
        (VLMError("upstream failure"), 502),
    ],
)
def test_analyze_maps_vlm_exceptions_to_http_status(
    world: dict[str, Any], exc: Exception, expected_status: int
) -> None:
    app = create_app(
        settings=world["settings"],
        store=world["store"],
        cases=world["cases"],
        images=world["images"],
        bm25=world["bm25"],
        encoder_factory=world["encoder_factory"],
        encoder_specs=world["encoder_specs"],
        vlm_client=_FailingVLMClient(exc),
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/analyze",
            data={"mode": "zero_shot", "clinical_notes": "headache"},
        )
    assert resp.status_code == expected_status


def test_benchmarks_endpoint_excludes_mock_files(api_client: TestClient) -> None:
    resp = api_client.get("/api/benchmarks")
    assert resp.status_code == 200
    body = resp.json()
    assert body["available"] is True
    assert [b["filename"] for b in body["retrieval_benchmarks"]] == ["retrieval_ablations.json"]
    assert [b["filename"] for b in body["vlm_benchmarks"]] == ["vlm_eval_gemini.json"]
    assert body["other_benchmarks"] == []
    assert sorted(body["excluded_mock_files"]) == [
        "vlm_eval_mock.json",
        "vlm_eval_nested_mock.json",
        "vlm_eval_provider_mock.json",
    ]
    assert body["figures"] == ["ablation_plot.png"]


def test_stats_endpoint_and_no_secret_leak(api_client: TestClient) -> None:
    resp = api_client.get("/api/stats")
    assert resp.status_code == 200
    body = resp.json()
    for key in (
        "dataset_stats",
        "indexing_summary",
        "text_separation_audit",
        "raw_audit_summary",
        "corpus_counts",
        "qdrant_mode",
        "collections",
    ):
        assert key in body
        assert body[key] is not None
    assert body["qdrant_mode"] == "memory"
    assert _FAKE_GEMINI_SECRET not in resp.text
    assert _FAKE_HF_SECRET not in resp.text


def test_lifespan_closes_owned_store_but_not_injected_store(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    class _SpyStore:
        mode = "memory"
        location_desc = ":memory:"

        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    owned_store = _SpyStore()
    monkeypatch.setattr(MedPixQdrantStore, "from_settings", classmethod(lambda cls, _s: owned_store))

    owned_state = AppState(
        world["settings"],
        store=None,
        cases=world["cases"],
        images=world["images"],
        bm25=world["bm25"],
    )
    owned_state.startup()
    assert owned_store.closed is False
    owned_state.shutdown()
    assert owned_store.closed is True

    injected_store = _SpyStore()
    injected_state = AppState(
        world["settings"],
        store=injected_store,  # type: ignore[arg-type]
        cases=world["cases"],
        images=world["images"],
        bm25=world["bm25"],
    )
    injected_state.startup()
    injected_state.shutdown()
    assert injected_store.closed is False
