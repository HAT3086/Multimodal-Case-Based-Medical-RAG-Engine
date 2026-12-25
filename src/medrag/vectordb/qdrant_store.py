"""Qdrant vector store with named dense vectors (image, text), sparse lexical vector, and payload indexes."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient, models

from medrag.config import Settings
from medrag.data.schemas import ImageRecord

logger = logging.getLogger(__name__)

_POINT_NAMESPACE = uuid.UUID("7f3f0c4a-9b8d-4a2b-8f1c-3f5a9d0b2c11")
DENSE_VECTOR_NAMES = frozenset({"image", "text"})
SPARSE_VECTOR_NAME = "lexical"
INDEXED_PAYLOAD_FIELDS: tuple[str, ...] = (
    "modality",
    "location_category",
    "location",
    "plane",
    "case_id",
    "topic_category",
)


def image_id_to_point_id(image_id: str) -> str:
    """Deterministic UUIDv5 point ID derived from a MedPix image_id."""
    return str(uuid.uuid5(_POINT_NAMESPACE, image_id))


def build_point_struct(
    record: ImageRecord,
    image_vector: Sequence[float],
    text_vector: Sequence[float],
    lexical_sparse: tuple[list[int], list[float]] | None = None,
) -> models.PointStruct:
    """Build a Qdrant PointStruct from an index-split ImageRecord.

    Hard leakage guard: refuses to construct an indexed point for any non-index record.
    """
    if record.split != "index":
        raise ValueError(
            f"Leakage guard: refusing to index non-index record '{record.image_id}' (split='{record.split}')."
        )

    vectors: dict[str, Any] = {
        "image": list(image_vector),
        "text": list(text_vector),
    }
    if lexical_sparse and lexical_sparse[0]:
        vectors[SPARSE_VECTOR_NAME] = models.SparseVector(
            indices=list(lexical_sparse[0]),
            values=list(lexical_sparse[1]),
        )

    payload: dict[str, Any] = {
        "image_id": record.image_id,
        "image_filename": record.image_filename,
        "case_id": record.case_id,
        "split": record.split,
        "modality": record.modality,
        "modality_detail": record.modality_detail,
        "plane": record.plane,
        "location_category": record.location_category,
        "location": record.location,
        "age": record.age,
        "sex": record.sex,
        "diagnosis": record.diagnosis,
        "diagnosis_norm": record.diagnosis_norm,
        "topic_title": record.topic_title,
        "topic_title_norm": record.topic_title_norm,
        "topic_category": record.topic_category,
        "acr_code": record.acr_code,
        "acr_prefix": record.acr_prefix,
        "history": record.history,
        "exam": record.exam,
        "findings": record.findings,
        "caption": record.caption,
        "differential_diagnosis": record.differential_diagnosis,
    }

    return models.PointStruct(
        id=image_id_to_point_id(record.image_id),
        vector=vectors,
        payload=payload,
    )


class MedPixQdrantStore:
    """Unified Qdrant store across server, persistent local disk, and in-memory test modes."""

    def __init__(self, client: QdrantClient, mode: str, location_desc: str) -> None:
        self.client = client
        self.mode = mode  # "server" | "local" | "memory"
        self.location_desc = location_desc

    def __enter__(self) -> MedPixQdrantStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @classmethod
    def from_settings(cls, settings: Settings) -> MedPixQdrantStore:
        mode, loc = settings.resolve_qdrant_strategy()
        if mode == "memory":
            return cls(QdrantClient(location=":memory:"), mode="memory", location_desc=":memory:")
        if mode == "server":
            client = QdrantClient(url=loc, api_key=settings.qdrant_api_key)
            return cls(client, mode="server", location_desc=loc)

        local_path = settings.effective_qdrant_local_path()
        local_path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(local_path))
        return cls(client, mode="local", location_desc=str(local_path))

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass

    def collection_exists(self, collection_name: str) -> bool:
        return bool(self.client.collection_exists(collection_name))

    def delete_collection(self, collection_name: str) -> None:
        if self.collection_exists(collection_name):
            self.client.delete_collection(collection_name)

    def count_points(self, collection_name: str) -> int:
        if not self.collection_exists(collection_name):
            return 0
        return int(self.client.count(collection_name=collection_name, exact=True).count)

    def _validate_existing_dims(self, collection_name: str, expected_dim: int) -> None:
        info = self.client.get_collection(collection_name)
        vectors_cfg = info.config.params.vectors
        if not isinstance(vectors_cfg, dict):
            raise ValueError(f"Collection '{collection_name}' is not configured with named dense vectors.")
        for vname in DENSE_VECTOR_NAMES:
            params = vectors_cfg.get(vname)
            if params is None:
                raise ValueError(f"Collection '{collection_name}' is missing required vector '{vname}'.")
            if int(params.size) != expected_dim:
                raise ValueError(
                    f"Collection '{collection_name}' vector '{vname}' has dim={params.size}, "
                    f"expected dim={expected_dim}. Pass recreate=True to rebuild."
                )

    def ensure_collection(self, collection_name: str, dim: int, recreate: bool = False) -> None:
        exists = self.collection_exists(collection_name)
        if exists and recreate:
            self.client.delete_collection(collection_name)
            exists = False

        if exists:
            self._validate_existing_dims(collection_name, dim)
            return

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "image": models.VectorParams(size=dim, distance=models.Distance.COSINE),
                "text": models.VectorParams(size=dim, distance=models.Distance.COSINE),
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(),
            },
        )
        if self.mode == "server":
            for field in INDEXED_PAYLOAD_FIELDS:
                try:
                    self.client.create_payload_index(
                        collection_name=collection_name,
                        field_name=field,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )
                except Exception as exc:
                    logger.warning("Could not create payload index for '%s': %s", field, exc)

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[models.PointStruct],
        batch_size: int = 128,
    ) -> int:
        if not points:
            return 0
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=collection_name,
                points=list(points[i : i + batch_size]),
                wait=True,
            )
        return len(points)

    @staticmethod
    def build_filter(
        modality: str | None = None,
        location_category: str | None = None,
        location: str | None = None,
        plane: str | None = None,
        topic_category: str | None = None,
        exclude_case_id: str | None = None,
    ) -> models.Filter | None:
        must: list[models.Condition] = []
        must_not: list[models.Condition] = []

        if modality and modality.lower() not in {"all", "any", ""}:
            must.append(models.FieldCondition(key="modality", match=models.MatchValue(value=modality.upper())))
        if location_category and location_category.lower() not in {"all", "any", ""}:
            must.append(models.FieldCondition(key="location_category", match=models.MatchValue(value=location_category)))
        if location and location.lower() not in {"all", "any", ""}:
            must.append(models.FieldCondition(key="location", match=models.MatchValue(value=location)))
        if plane and plane.lower() not in {"all", "any", ""}:
            must.append(models.FieldCondition(key="plane", match=models.MatchValue(value=plane)))
        if topic_category and topic_category.lower() not in {"all", "any", ""}:
            must.append(models.FieldCondition(key="topic_category", match=models.MatchValue(value=topic_category)))
        if exclude_case_id:
            must_not.append(models.FieldCondition(key="case_id", match=models.MatchValue(value=exclude_case_id)))

        if not must and not must_not:
            return None
        return models.Filter(must=must or None, must_not=must_not or None)

    def query_dense(
        self,
        collection_name: str,
        vector_name: str,
        vector: Sequence[float],
        limit: int = 10,
        query_filter: models.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        if vector_name not in DENSE_VECTOR_NAMES:
            raise ValueError(f"Invalid dense vector name '{vector_name}'. Expected one of: {sorted(DENSE_VECTOR_NAMES)}.")
        resp = self.client.query_points(
            collection_name=collection_name,
            query=list(vector),
            using=vector_name,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return list(resp.points)

    def query_sparse(
        self,
        collection_name: str,
        indices: Sequence[int],
        values: Sequence[float],
        vector_name: str = SPARSE_VECTOR_NAME,
        limit: int = 10,
        query_filter: models.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        if not indices:
            return []
        resp = self.client.query_points(
            collection_name=collection_name,
            query=models.SparseVector(indices=list(indices), values=list(values)),
            using=vector_name,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return list(resp.points)

    def get_collection_summary(self, known_encoders: Sequence[str]) -> dict[str, dict[str, Any]]:
        summary: dict[str, dict[str, Any]] = {}
        for enc in known_encoders:
            cname = f"medpix_{enc.lower().strip()}"
            exists = self.collection_exists(cname)
            summary[enc] = {
                "collection": cname,
                "indexed": exists,
                "points": self.count_points(cname) if exists else 0,
            }
        return summary
