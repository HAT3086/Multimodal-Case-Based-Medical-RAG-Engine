"""Hybrid multimodal retrieval engine with 5 ablation modes, pre-filtering, and case_id deduplication."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from enum import Enum
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from medrag.encoders.base import BaseMultimodalEncoder
from medrag.encoders.sparse import MedicalBM25Encoder
from medrag.vectordb.qdrant_store import MedPixQdrantStore

DEFAULT_RRF_WEIGHTS: dict[str, float] = {
    "visual": 1.0,
    "cross_modal": 0.65,
    "text": 0.9,
    "lexical": 0.55,
}


class FusionMode(str, Enum):
    IMAGE_ONLY = "image_only"
    CROSS_MODAL = "cross_modal"
    TEXT_ONLY = "text_only"
    WEIGHTED_FUSION = "weighted_fusion"
    RRF_HYBRID = "rrf_hybrid"


class RetrievalFilters(BaseModel):
    modality: str | None = None
    location_category: str | None = None
    location: str | None = None
    plane: str | None = None
    topic_category: str | None = None
    exclude_case_id: str | None = None


class RetrievedCase(BaseModel):
    rank: int
    case_id: str
    image_id: str
    image_filename: str
    image_url: str
    fused_score: float
    visual_score: float | None = None
    cross_modal_score: float | None = None
    text_score: float | None = None
    lexical_score: float | None = None
    matched_slices_in_pool: int = 1
    modality: str
    modality_detail: str | None = None
    plane: str | None = None
    location_category: str
    location: str
    age: str | None = None
    sex: str | None = None
    diagnosis: str | None = None
    diagnosis_norm: str | None = None
    topic_title: str | None = None
    topic_title_norm: str | None = None
    topic_category: str | None = None
    acr_code: str | None = None
    acr_prefix: str | None = None
    history: str | None = None
    exam: str | None = None
    findings: str | None = None
    caption: str | None = None
    differential_diagnosis: str | None = None


class RetrievalLatency(BaseModel):
    encode_ms: float
    search_ms: float
    fusion_ms: float
    total_ms: float


class RetrievalResult(BaseModel):
    encoder: str
    collection: str
    fusion_mode: FusionMode
    alpha: float
    top_k: int
    filters: RetrievalFilters
    cases: list[RetrievedCase] = Field(default_factory=list)
    latency: RetrievalLatency
    channels_used: list[str] = Field(default_factory=list)


class HybridRetriever:
    """Executes multimodal retrieval over a single encoder's Qdrant collection."""

    def __init__(
        self,
        store: MedPixQdrantStore,
        encoder: BaseMultimodalEncoder,
        collection_name: str,
        bm25: MedicalBM25Encoder | None = None,
        rrf_k: int = 60,
        rrf_weights: dict[str, float] | None = None,
    ) -> None:
        self.store = store
        self.encoder = encoder
        self.collection_name = collection_name
        self.bm25 = bm25
        self.rrf_k = rrf_k
        self.rrf_weights = dict(rrf_weights) if rrf_weights is not None else dict(DEFAULT_RRF_WEIGHTS)

    def retrieve(
        self,
        image: Image.Image | None = None,
        clinical_notes: str | None = None,
        fusion_mode: FusionMode = FusionMode.RRF_HYBRID,
        alpha: float = 0.6,
        top_k: int = 5,
        filters: RetrievalFilters | None = None,
        precomputed_image_vec: Sequence[float] | None = None,
        precomputed_text_vec: Sequence[float] | None = None,
    ) -> RetrievalResult:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")

        t_start = time.perf_counter()
        active_filters = filters or RetrievalFilters()
        notes = (clinical_notes or "").strip()
        has_img = image is not None or precomputed_image_vec is not None
        has_txt = bool(notes) or precomputed_text_vec is not None

        if not has_img and not has_txt:
            raise ValueError("Provide an image, clinical notes, or both for retrieval.")
        if fusion_mode in {FusionMode.IMAGE_ONLY, FusionMode.CROSS_MODAL} and not has_img:
            raise ValueError(f"FusionMode '{fusion_mode.value}' requires a query image.")
        if fusion_mode == FusionMode.TEXT_ONLY and not has_txt:
            raise ValueError("FusionMode 'text_only' requires clinical notes or a precomputed text vector.")

        # --- Stage 1: Encoding ---
        t_enc = time.perf_counter()
        img_vec: list[float] | None = list(precomputed_image_vec) if precomputed_image_vec is not None else None
        txt_vec: list[float] | None = list(precomputed_text_vec) if precomputed_text_vec is not None else None
        sparse_q: tuple[list[int], list[float]] = ([], [])

        needs_img = fusion_mode in {
            FusionMode.IMAGE_ONLY,
            FusionMode.CROSS_MODAL,
            FusionMode.WEIGHTED_FUSION,
            FusionMode.RRF_HYBRID,
        }
        needs_txt = fusion_mode in {
            FusionMode.TEXT_ONLY,
            FusionMode.WEIGHTED_FUSION,
            FusionMode.RRF_HYBRID,
        }

        if needs_img and has_img and img_vec is None and image is not None:
            img_vec = self.encoder.encode_image(image).tolist()
        if needs_txt and has_txt and txt_vec is None and notes:
            txt_vec = self.encoder.encode_text(notes).tolist()
        if needs_txt and notes and self.bm25 is not None and self.bm25.is_fitted:
            sparse_q = self.bm25.encode_query(notes)
        encode_ms = (time.perf_counter() - t_enc) * 1000.0

        # --- Stage 2: Qdrant Multi-Channel Search ---
        t_search = time.perf_counter()
        q_filter = self.store.build_filter(
            modality=active_filters.modality,
            location_category=active_filters.location_category,
            location=active_filters.location,
            plane=active_filters.plane,
            topic_category=active_filters.topic_category,
            exclude_case_id=active_filters.exclude_case_id,
        )
        # Generous over-fetch so multi-slice patients never starve top_k unique cases
        overfetch = max(top_k * 12, 60)

        channels: dict[str, list[Any]] = {}
        if fusion_mode == FusionMode.IMAGE_ONLY:
            if img_vec is not None:
                channels["visual"] = self.store.query_dense(
                    self.collection_name, "image", img_vec, limit=overfetch, query_filter=q_filter
                )
        elif fusion_mode == FusionMode.CROSS_MODAL:
            if img_vec is not None:
                channels["cross_modal"] = self.store.query_dense(
                    self.collection_name, "text", img_vec, limit=overfetch, query_filter=q_filter
                )
        elif fusion_mode == FusionMode.TEXT_ONLY:
            if txt_vec is not None:
                channels["text"] = self.store.query_dense(
                    self.collection_name, "text", txt_vec, limit=overfetch, query_filter=q_filter
                )
            if sparse_q[0]:
                channels["lexical"] = self.store.query_sparse(
                    self.collection_name, sparse_q[0], sparse_q[1], limit=overfetch, query_filter=q_filter
                )
        elif fusion_mode == FusionMode.WEIGHTED_FUSION:
            if img_vec is not None:
                channels["visual"] = self.store.query_dense(
                    self.collection_name, "image", img_vec, limit=overfetch, query_filter=q_filter
                )
            if txt_vec is not None:
                channels["text"] = self.store.query_dense(
                    self.collection_name, "text", txt_vec, limit=overfetch, query_filter=q_filter
                )
        else:  # RRF_HYBRID
            if img_vec is not None:
                channels["visual"] = self.store.query_dense(
                    self.collection_name, "image", img_vec, limit=overfetch, query_filter=q_filter
                )
                channels["cross_modal"] = self.store.query_dense(
                    self.collection_name, "text", img_vec, limit=overfetch, query_filter=q_filter
                )
            if txt_vec is not None:
                channels["text"] = self.store.query_dense(
                    self.collection_name, "text", txt_vec, limit=overfetch, query_filter=q_filter
                )
            if sparse_q[0]:
                channels["lexical"] = self.store.query_sparse(
                    self.collection_name, sparse_q[0], sparse_q[1], limit=overfetch, query_filter=q_filter
                )
        search_ms = (time.perf_counter() - t_search) * 1000.0

        # --- Stage 3: Score Fusion + Strict case_id Deduplication ---
        t_fuse = time.perf_counter()
        payload_by_point: dict[str, dict[str, Any]] = {}
        scores_by_point: dict[str, dict[str, float]] = defaultdict(dict)
        ranks_by_point: dict[str, dict[str, int]] = defaultdict(dict)

        for ch_name, pts in channels.items():
            for rank_idx, pt in enumerate(pts, start=1):
                pid = str(pt.id)
                if pt.payload:
                    payload_by_point[pid] = dict(pt.payload)
                scores_by_point[pid][ch_name] = float(pt.score)
                ranks_by_point[pid][ch_name] = rank_idx

        fused_points: list[tuple[str, float]] = []
        if fusion_mode == FusionMode.IMAGE_ONLY:
            for pid, sc in scores_by_point.items():
                fused_points.append((pid, sc.get("visual", 0.0)))
        elif fusion_mode == FusionMode.CROSS_MODAL:
            for pid, sc in scores_by_point.items():
                fused_points.append((pid, sc.get("cross_modal", 0.0)))
        elif fusion_mode == FusionMode.TEXT_ONLY:
            if "text" in channels and "lexical" in channels:
                for pid, rk in ranks_by_point.items():
                    s = sum(1.0 / (self.rrf_k + r) for r in rk.values())
                    fused_points.append((pid, s))
            elif channels:
                only_ch = next(iter(channels.keys()))
                for pid, sc in scores_by_point.items():
                    fused_points.append((pid, sc.get(only_ch, 0.0)))
        elif fusion_mode == FusionMode.WEIGHTED_FUSION:
            has_v = "visual" in channels
            has_t = "text" in channels
            for pid, sc in scores_by_point.items():
                if has_v and has_t:
                    s = alpha * sc.get("visual", 0.0) + (1.0 - alpha) * sc.get("text", 0.0)
                elif has_v:
                    s = sc.get("visual", 0.0)
                else:
                    s = sc.get("text", 0.0)
                fused_points.append((pid, s))
        else:  # RRF_HYBRID
            for pid, rk in ranks_by_point.items():
                s = sum(self.rrf_weights.get(ch, 1.0) / (self.rrf_k + r) for ch, r in rk.items())
                fused_points.append((pid, s))

        # Deterministic tie-break on image_id
        fused_points.sort(
            key=lambda x: (-x[1], str(payload_by_point.get(x[0], {}).get("image_id", x[0])))
        )

        # Count distinct candidate slices per case_id inside the fused pool
        slice_counts = Counter(
            str(payload_by_point[pid].get("case_id", ""))
            for pid, _ in fused_points
            if pid in payload_by_point and payload_by_point[pid].get("case_id")
        )

        seen_cases: set[str] = set()
        cases: list[RetrievedCase] = []
        for pid, fused_score in fused_points:
            payload = payload_by_point.get(pid)
            if not payload:
                continue
            cid = str(payload.get("case_id", ""))
            if not cid or cid in seen_cases:
                continue
            seen_cases.add(cid)
            sc = scores_by_point[pid]
            fname = str(payload.get("image_filename") or f"{payload.get('image_id')}.png")
            cases.append(
                RetrievedCase(
                    rank=len(cases) + 1,
                    case_id=cid,
                    image_id=str(payload.get("image_id", "")),
                    image_filename=fname,
                    image_url=f"/api/images/{fname}",
                    fused_score=round(fused_score, 6),
                    visual_score=round(sc["visual"], 4) if "visual" in sc else None,
                    cross_modal_score=round(sc["cross_modal"], 4) if "cross_modal" in sc else None,
                    text_score=round(sc["text"], 4) if "text" in sc else None,
                    lexical_score=round(sc["lexical"], 4) if "lexical" in sc else None,
                    matched_slices_in_pool=int(slice_counts.get(cid, 1)),
                    modality=str(payload.get("modality", "Unknown")),
                    modality_detail=payload.get("modality_detail"),
                    plane=payload.get("plane"),
                    location_category=str(payload.get("location_category", "Unknown")),
                    location=str(payload.get("location", "Unknown")),
                    age=payload.get("age"),
                    sex=payload.get("sex"),
                    diagnosis=payload.get("diagnosis"),
                    diagnosis_norm=payload.get("diagnosis_norm"),
                    topic_title=payload.get("topic_title"),
                    topic_title_norm=payload.get("topic_title_norm"),
                    topic_category=payload.get("topic_category"),
                    acr_code=payload.get("acr_code"),
                    acr_prefix=payload.get("acr_prefix"),
                    history=payload.get("history"),
                    exam=payload.get("exam"),
                    findings=payload.get("findings"),
                    caption=payload.get("caption"),
                    differential_diagnosis=payload.get("differential_diagnosis"),
                )
            )
            if len(cases) >= top_k:
                break

        assert len(cases) <= top_k
        assert len({c.case_id for c in cases}) == len(cases)

        fusion_ms = (time.perf_counter() - t_fuse) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return RetrievalResult(
            encoder=self.encoder.name,
            collection=self.collection_name,
            fusion_mode=fusion_mode,
            alpha=alpha,
            top_k=top_k,
            filters=active_filters,
            cases=cases,
            latency=RetrievalLatency(
                encode_ms=round(encode_ms, 2),
                search_ms=round(search_ms, 2),
                fusion_ms=round(fusion_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            channels_used=list(channels.keys()),
        )
