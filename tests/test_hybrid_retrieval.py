"""Unit tests for HybridRetriever across all 5 fusion modes, pre-filtering, and case_id dedup."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from PIL import Image
from qdrant_client import QdrantClient

from medrag.data.schemas import ImageRecord
from medrag.encoders import BaseMultimodalEncoder, EncoderSpec, MedicalBM25Encoder, l2_normalize
from medrag.retrieval import FusionMode, HybridRetriever, RetrievalFilters
from medrag.vectordb import MedPixQdrantStore, build_point_struct


class _FakeEncoder(BaseMultimodalEncoder):
    """Deterministic 4D RGB/keyword encoder for controlled retrieval ablation tests."""

    def __init__(self) -> None:
        self.spec = EncoderSpec(
            name="fake",
            label="Fake",
            model_id="fake/v1",
            embedding_dim=4,
            image_size=16,
            max_text_tokens=32,
        )
        self.device = "cpu"

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        vecs = []
        for im in images:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            r, g, b = float(arr[:, :, 0].mean()), float(arr[:, :, 1].mean()), float(arr[:, :, 2].mean())
            vecs.append([r + 1.0, g + 1.0, b + 1.0, 0.1])
        return l2_normalize(np.asarray(vecs))

    def encode_texts(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        vecs = []
        for t in texts:
            tl = t.lower()
            vecs.append([
                1.0 if "glioma" in tl or "brain" in tl else 0.05,
                1.0 if "embolism" in tl or "lung" in tl else 0.05,
                1.0 if "renal" in tl or "kidney" in tl else 0.05,
                0.05,
            ])
        return l2_normalize(np.asarray(vecs))


def _make_rec(
    iid: str, cid: str, mod: str, cat: str, loc: str, plane: str, tcat: str, text: str
) -> ImageRecord:
    return ImageRecord(
        image_id=iid,
        image_filename=f"{iid}.png",
        case_id=cid,
        split="index",
        modality=mod,
        plane=plane,
        location_category=cat,
        location=loc,
        topic_category=tcat,
        diagnosis=text,
        query_text_clinical="50-year-old male.",
        index_text_full=text,
        index_text_compact=text[:40],
    )


@pytest.fixture
def populated_retriever():
    store = MedPixQdrantStore(QdrantClient(location=":memory:"), mode="memory", location_desc=":memory:")
    enc = _FakeEncoder()
    cname = "medpix_fake"
    store.ensure_collection(cname, dim=4, recreate=True)

    # MPX001 has 4 slices (multi-slice dedup test); MPX002 matches text strongly; MPX003 matches visual+text+lexical
    specs = [
        (_make_rec("S1", "MPX001", "MR", "Head", "Brain and Neuro", "Axial", "Neoplasm, glial", "brain glioma frontal mass"),
         l2_normalize([0.99, 0.05, 0.05, 0.0]), l2_normalize([0.99, 0.05, 0.05, 0.0])),
        (_make_rec("S2", "MPX001", "MR", "Head", "Brain and Neuro", "Sagittal", "Neoplasm, glial", "brain glioma edema"),
         l2_normalize([0.85, 0.2, 0.1, 0.0]), l2_normalize([0.8, 0.2, 0.05, 0.0])),
        (_make_rec("S3", "MPX001", "MR", "Head", "Brain and Neuro", "Coronal", "Neoplasm, glial", "brain lesion midline"),
         l2_normalize([0.75, 0.3, 0.1, 0.0]), l2_normalize([0.7, 0.2, 0.05, 0.0])),
        (_make_rec("S4", "MPX001", "MR", "Head", "Brain and Neuro", "Axial", "Neoplasm, glial", "brain tumor ring"),
         l2_normalize([0.65, 0.35, 0.1, 0.0]), l2_normalize([0.6, 0.2, 0.05, 0.0])),
        # MPX002: Thorax CT, strong text match for pulmonary embolism
        (_make_rec("T1", "MPX002", "CT", "Thorax", "Chest, Pulmonary", "Axial", "Vascular", "pulmonary embolism thrombus lung"),
         l2_normalize([0.05, 0.99, 0.05, 0.0]), l2_normalize([0.05, 0.99, 0.05, 0.0])),
        # MPX003: Abdomen CT, renal cyst
        (_make_rec("A1", "MPX003", "CT", "Abdomen", "Gastrointestinal", "Coronal", "Cyst, benign", "renal kidney cyst simple"),
         l2_normalize([0.05, 0.05, 0.99, 0.0]), l2_normalize([0.05, 0.05, 0.99, 0.0])),
        # MPX004: visual match to red (channel 0) but text matches kidney (channel 2)
        (_make_rec("V1", "MPX004", "MR", "Abdomen", "Genitourinary", "Axial", "Cyst, benign", "renal kidney lesion"),
         l2_normalize([0.97, 0.05, 0.05, 0.0]), l2_normalize([0.05, 0.05, 0.98, 0.0])),
    ]
    bm25 = MedicalBM25Encoder().fit([r.index_text_full or "" for r, _, _ in specs], min_df=1)
    pts = [
        build_point_struct(r, iv.tolist(), tv.tolist(), bm25.encode_document(r.index_text_full or ""))
        for r, iv, tv in specs
    ]
    store.upsert_points(cname, pts)
    retriever = HybridRetriever(store=store, encoder=enc, collection_name=cname, bm25=bm25)
    yield retriever, enc
    store.close()


def test_all_five_modes_deduplicate_and_report_channels(populated_retriever):
    retriever, _enc = populated_retriever
    red_img = Image.new("RGB", (16, 16), (250, 10, 10))
    notes = "brain glioma mass"

    expected_channels = {
        FusionMode.IMAGE_ONLY: {"visual"},
        FusionMode.CROSS_MODAL: {"cross_modal"},
        FusionMode.TEXT_ONLY: {"text", "lexical"},
        FusionMode.WEIGHTED_FUSION: {"visual", "text"},
        FusionMode.RRF_HYBRID: {"visual", "cross_modal", "text", "lexical"},
    }

    for mode, exp_ch in expected_channels.items():
        res = retriever.retrieve(image=red_img, clinical_notes=notes, fusion_mode=mode, top_k=4)
        assert set(res.channels_used) == exp_ch
        cids = [c.case_id for c in res.cases]
        assert len(cids) == len(set(cids)), f"Duplicate case_id in {mode}: {cids}"
        assert res.cases[0].case_id == "MPX001"
        assert res.cases[0].image_id == "S1"
        assert res.cases[0].matched_slices_in_pool == 4
        assert res.latency.encode_ms >= 0.0
        assert res.latency.search_ms >= 0.0
        assert res.latency.fusion_ms >= 0.0
        assert res.latency.total_ms >= 0.0


def test_weighted_fusion_alpha_sensitivity(populated_retriever):
    retriever, _enc = populated_retriever
    # Red image favors MPX004 (visual channel 0), while pulmonary embolism notes favor MPX002 (text channel 1)
    red_img = Image.new("RGB", (16, 16), (250, 10, 10))
    notes = "pulmonary embolism lung"

    vis_heavy = retriever.retrieve(
        image=red_img, clinical_notes=notes, fusion_mode=FusionMode.WEIGHTED_FUSION, alpha=0.9, top_k=4,
        filters=RetrievalFilters(exclude_case_id="MPX001"),
    )
    txt_heavy = retriever.retrieve(
        image=red_img, clinical_notes=notes, fusion_mode=FusionMode.WEIGHTED_FUSION, alpha=0.1, top_k=4,
        filters=RetrievalFilters(exclude_case_id="MPX001"),
    )
    assert vis_heavy.cases[0].case_id == "MPX004"
    assert txt_heavy.cases[0].case_id == "MPX002"


def test_rrf_hybrid_consensus_boost(populated_retriever):
    retriever, _enc = populated_retriever
    # Blue image favors channel 2 (kidney); "renal kidney cyst" matches MPX003 across all 4 channels
    blue_img = Image.new("RGB", (16, 16), (10, 10, 250))
    res = retriever.retrieve(
        image=blue_img, clinical_notes="renal kidney cyst simple", fusion_mode=FusionMode.RRF_HYBRID, top_k=4
    )
    assert res.cases[0].case_id == "MPX003"
    assert res.cases[0].visual_score is not None
    assert res.cases[0].cross_modal_score is not None
    assert res.cases[0].text_score is not None
    assert res.cases[0].lexical_score is not None


def test_metadata_pre_filters(populated_retriever):
    retriever, _enc = populated_retriever
    red_img = Image.new("RGB", (16, 16), (250, 10, 10))

    r_thorax = retriever.retrieve(
        image=red_img, clinical_notes="cough", fusion_mode=FusionMode.RRF_HYBRID, top_k=5,
        filters=RetrievalFilters(modality="CT", location_category="Thorax"),
    )
    assert [c.case_id for c in r_thorax.cases] == ["MPX002"]

    r_coronal = retriever.retrieve(
        image=red_img, clinical_notes="pain", fusion_mode=FusionMode.RRF_HYBRID, top_k=5,
        filters=RetrievalFilters(plane="Coronal", topic_category="Cyst, benign"),
    )
    assert [c.case_id for c in r_coronal.cases] == ["MPX003"]


def test_precomputed_vectors_fallback_and_validation(populated_retriever):
    retriever, enc = populated_retriever
    red_img = Image.new("RGB", (16, 16), (250, 10, 10))
    notes = "brain glioma"

    live = retriever.retrieve(image=red_img, clinical_notes=notes, fusion_mode=FusionMode.WEIGHTED_FUSION, top_k=3)
    pre = retriever.retrieve(
        precomputed_image_vec=enc.encode_image(red_img).tolist(),
        precomputed_text_vec=enc.encode_text(notes).tolist(),
        fusion_mode=FusionMode.WEIGHTED_FUSION,
        top_k=3,
    )
    assert [c.case_id for c in live.cases] == [c.case_id for c in pre.cases]
    assert [c.fused_score for c in live.cases] == [c.fused_score for c in pre.cases]

    # Single-modality graceful fallback
    img_only_rrf = retriever.retrieve(image=red_img, fusion_mode=FusionMode.RRF_HYBRID, top_k=2)
    assert set(img_only_rrf.channels_used) == {"visual", "cross_modal"}
    txt_only_w = retriever.retrieve(clinical_notes=notes, fusion_mode=FusionMode.WEIGHTED_FUSION, top_k=2)
    assert set(txt_only_w.channels_used) == {"text"}

    # Validation guards
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve(image=red_img, top_k=0)
    with pytest.raises(ValueError, match="alpha"):
        retriever.retrieve(image=red_img, alpha=1.5)
    with pytest.raises(ValueError, match="Provide an image"):
        retriever.retrieve()
    with pytest.raises(ValueError, match="requires a query image"):
        retriever.retrieve(clinical_notes="cough", fusion_mode=FusionMode.IMAGE_ONLY)
    with pytest.raises(ValueError, match="requires clinical notes"):
        retriever.retrieve(image=red_img, fusion_mode=FusionMode.TEXT_ONLY)
