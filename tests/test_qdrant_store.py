"""Unit & local-disk persistence tests for MedPixQdrantStore."""

from __future__ import annotations

import math

import pytest
from qdrant_client import QdrantClient

from medrag.config import Settings
from medrag.data.schemas import ImageRecord
from medrag.encoders import MedicalBM25Encoder
from medrag.vectordb import (
    INDEXED_PAYLOAD_FIELDS,
    MedPixQdrantStore,
    build_point_struct,
    image_id_to_point_id,
)


def _make_record(
    image_id: str,
    case_id: str,
    split: str,
    modality: str,
    location_category: str,
    location: str,
    plane: str,
    topic_category: str,
    text: str,
) -> ImageRecord:
    return ImageRecord(
        image_id=image_id,
        image_filename=f"{image_id}.png",
        case_id=case_id,
        split=split,  # type: ignore[arg-type]
        modality=modality,
        plane=plane,
        location_category=location_category,
        location=location,
        diagnosis=text,
        topic_category=topic_category,
        query_text_clinical="50-year-old male.",
        index_text_full=text if split == "index" else None,
        index_text_compact=text[:40] if split == "index" else None,
    )


def _sample_records() -> tuple[list[ImageRecord], MedicalBM25Encoder]:
    recs = [
        _make_record("IMG1", "MPX1", "index", "MR", "Head", "Brain and Neuro", "Axial", "Neoplasm, glial", "brain glioma mass edema"),
        _make_record("IMG2", "MPX2", "index", "CT", "Thorax", "Chest, Pulmonary", "Axial", "Vascular", "pulmonary embolism thrombus artery"),
        _make_record("IMG3", "MPX3", "index", "CT", "Abdomen", "Gastrointestinal", "Coronal", "Inflammatory, NOS", "acute appendicitis colon wall"),
    ]
    bm25 = MedicalBM25Encoder().fit([r.index_text_full or "" for r in recs], min_df=1)
    return recs, bm25


def test_point_id_determinism_and_test_split_guard():
    assert image_id_to_point_id("MPX1_1") == image_id_to_point_id("MPX1_1")
    assert image_id_to_point_id("MPX1_1") != image_id_to_point_id("MPX1_2")

    tst = _make_record("TST1", "MPX9", "test", "CT", "Head", "Brain and Neuro", "Axial", "Trauma", "hemorrhage")
    with pytest.raises(ValueError, match="Leakage guard"):
        build_point_struct(tst, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])


def test_memory_named_vectors_sparse_bm25_parity_and_filters():
    recs, bm25 = _sample_records()
    img_vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    # Intentionally swap text vectors relative to image vectors to prove named vector separation
    txt_vecs = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    with MedPixQdrantStore(QdrantClient(location=":memory:"), mode="memory", location_desc=":memory:") as store:
        cname = "medpix_test"
        store.ensure_collection(cname, dim=3, recreate=True)

        pts = [
            build_point_struct(r, iv, tv, bm25.encode_document(r.index_text_full or ""))
            for r, iv, tv in zip(recs, img_vecs, txt_vecs)
        ]
        assert store.upsert_points(cname, pts) == 3
        assert store.count_points(cname) == 3

        # Image channel hits IMG1; Text channel with same query hits IMG2
        im_hits = store.query_dense(cname, "image", [1.0, 0.0, 0.0], limit=3)
        tx_hits = store.query_dense(cname, "text", [1.0, 0.0, 0.0], limit=3)
        assert im_hits[0].payload["image_id"] == "IMG1"
        assert tx_hits[0].payload["image_id"] == "IMG2"

        # Invalid dense vector name rejected
        with pytest.raises(ValueError, match="Invalid dense vector name"):
            store.query_dense(cname, "unknown", [1.0, 0.0, 0.0])

        # Sparse BM25 score parity with MedicalBM25Encoder.score_pair()
        q = "pulmonary embolism"
        qi, qv = bm25.encode_query(q)
        sp_hits = store.query_sparse(cname, qi, qv, limit=3)
        assert sp_hits[0].payload["image_id"] == "IMG2"
        expected_score = bm25.score_pair(q, recs[1].index_text_full or "")
        assert math.isclose(sp_hits[0].score, expected_score, rel_tol=1e-3, abs_tol=1e-3)

        # Empty sparse query returns []
        assert store.query_sparse(cname, [], []) == []

        # Metadata pre-filters
        flt = store.build_filter(modality="CT", location_category="Abdomen", plane="Coronal", topic_category="Inflammatory, NOS")
        f_hits = store.query_dense(cname, "image", [1.0, 0.0, 0.0], limit=3, query_filter=flt)
        assert [h.payload["image_id"] for h in f_hits] == ["IMG3"]

        excl = store.build_filter(exclude_case_id="MPX1")
        e_hits = store.query_dense(cname, "image", [1.0, 0.0, 0.0], limit=3, query_filter=excl)
        assert "MPX1" not in {h.payload["case_id"] for h in e_hits}

        # Dimension mismatch guard + recreate
        with pytest.raises(ValueError, match="dim=3, expected dim=8"):
            store.ensure_collection(cname, dim=8, recreate=False)
        store.ensure_collection(cname, dim=8, recreate=True)
        assert store.count_points(cname) == 0

        summary = store.get_collection_summary(["test", "missing"])
        assert summary["test"]["indexed"] is True and summary["test"]["points"] == 0
        assert summary["missing"]["indexed"] is False and summary["missing"]["points"] == 0


def test_local_disk_persistence_round_trip(tmp_path):
    recs, bm25 = _sample_records()
    local_dir = tmp_path / "qdrant_local"
    cfg = Settings(qdrant_mode="local", qdrant_local_path=local_dir)
    cname = "medpix_biomedclip"

    with MedPixQdrantStore.from_settings(cfg) as store:
        assert store.mode == "local"
        store.ensure_collection(cname, dim=3, recreate=True)
        pts = [
            build_point_struct(recs[0], [1.0, 0.0, 0.0], [0.8, 0.2, 0.0], bm25.encode_document(recs[0].index_text_full or "")),
            build_point_struct(recs[1], [0.0, 1.0, 0.0], [0.1, 0.9, 0.0], bm25.encode_document(recs[1].index_text_full or "")),
        ]
        store.upsert_points(cname, pts)
        assert store.count_points(cname) == 2

    # Reopen from disk in a fresh store instance
    with MedPixQdrantStore.from_settings(cfg) as reopened:
        assert reopened.count_points(cname) == 2
        hits = reopened.query_dense(cname, "image", [0.0, 1.0, 0.0], limit=1)
        assert hits[0].payload["image_id"] == "IMG2"
        qi, qv = bm25.encode_query("glioma edema")
        sp_hits = reopened.query_sparse(cname, qi, qv, limit=1)
        assert sp_hits[0].payload["image_id"] == "IMG1"


def test_server_mode_creates_all_payload_indexes():
    indexed_fields: list[str] = []

    class _FakeClient:
        def collection_exists(self, _name):
            return False

        def create_collection(self, **_kwargs):
            return None

        def create_payload_index(self, collection_name, field_name, field_schema):
            indexed_fields.append(field_name)

        def close(self):
            return None

    store = MedPixQdrantStore(_FakeClient(), mode="server", location_desc="http://fake:6333")
    store.ensure_collection("medpix_biomedclip", dim=512)
    assert tuple(indexed_fields) == INDEXED_PAYLOAD_FIELDS
