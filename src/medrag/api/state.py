"""Application lifecycle state, dependency injection, and corpus/benchmark helpers."""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from medrag.api.schemas import (
    BM25Health,
    BenchmarkFileSummary,
    BenchmarksResponse,
    EncoderHealthItem,
    FilterOption,
    FiltersResponse,
    HealthResponse,
    SampleCaseItem,
    SampleGroundTruth,
    StatsResponse,
)
from medrag.config import Settings
from medrag.data.prepare import load_cases_jsonl, load_images_jsonl
from medrag.data.schemas import CaseRecord, ImageRecord
from medrag.encoders.base import BaseMultimodalEncoder, EncoderSpec
from medrag.encoders.registry import DEFAULT_REGISTRY
from medrag.encoders.sparse import MedicalBM25Encoder
from medrag.retrieval.hybrid import FusionMode, HybridRetriever
from medrag.vectordb.qdrant_store import MedPixQdrantStore
from medrag.vlm.base import BaseVLMClient
from medrag.vlm.factory import create_vlm_client, resolve_vlm_provider, vlm_status

logger = logging.getLogger(__name__)

EncoderFactory = Callable[[str, Settings], BaseMultimodalEncoder]


class CollectionNotIndexedError(RuntimeError):
    """Raised when a requested encoder's Qdrant collection is missing or empty."""


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"value": data}
    except Exception as exc:
        logger.warning("Failed to read JSON file '%s': %s", path, exc)
        return None


def _is_mock_benchmark(filename: str, payload: Any) -> bool:
    """Return True if a benchmark artifact looks like a mock/synthetic VLM run."""
    stem = Path(filename).stem.lower()
    if "mock" in stem:
        return True
    return _payload_has_mock_flag(payload)


def _payload_has_mock_flag(node: Any) -> bool:
    if isinstance(node, dict):
        if node.get("is_mock") is True:
            return True
        for key in ("provider", "vlm_provider"):
            val = node.get(key)
            if isinstance(val, str) and val.strip().lower() == "mock":
                return True
        return any(_payload_has_mock_flag(v) for v in node.values())
    if isinstance(node, list):
        return any(_payload_has_mock_flag(item) for item in node)
    return False


def _classify_benchmark(filename: str, payload: dict[str, Any]) -> Literal["retrieval", "vlm", "other"]:
    name_lower = filename.lower()
    if any(tok in name_lower for tok in ("retrieval", "ablation", "fusion")):
        return "retrieval"
    if any(tok in name_lower for tok in ("vlm", "synthesis", "mcnemar", "citation")):
        return "vlm"
    keys_lower = {str(k).lower() for k in payload.keys()}
    if keys_lower & {"recall_at_5", "mrr_at_5", "ndcg_at_5", "ablations"}:
        return "retrieval"
    if keys_lower & {"mcnemar", "citation_precision", "zero_shot", "rag_vs_zero_shot"}:
        return "vlm"
    return "other"


def _counter_to_options(counter: Counter[str]) -> list[FilterOption]:
    items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    return [FilterOption(value=val, count=cnt) for val, cnt in items]


class AppState:
    """Holds Qdrant store, corpus metadata, lazy retrievers, and cached VLM clients."""

    def __init__(
        self,
        settings: Settings,
        *,
        store: MedPixQdrantStore | None = None,
        cases: Sequence[CaseRecord] | None = None,
        images: Sequence[ImageRecord] | None = None,
        bm25: MedicalBM25Encoder | None = None,
        encoder_factory: EncoderFactory | None = None,
        encoder_specs: Sequence[EncoderSpec] | None = None,
        encoder_loaded_checker: Callable[[str], bool] | None = None,
        vlm_client: BaseVLMClient | None = None,
    ) -> None:
        self.settings = settings
        self._store: MedPixQdrantStore | None = store
        self._owns_store: bool = store is None

        self._injected_cases = list(cases) if cases is not None else None
        self._injected_images = list(images) if images is not None else None
        self._injected_bm25 = bm25

        self._custom_encoder_factory = encoder_factory is not None
        self._encoder_factory: EncoderFactory = (
            encoder_factory
            if encoder_factory is not None
            else (lambda name, cfg: DEFAULT_REGISTRY.get(name, settings=cfg))
        )
        raw_specs = list(encoder_specs) if encoder_specs is not None else DEFAULT_REGISTRY.list_specs()
        self._encoder_specs: dict[str, EncoderSpec] = {
            spec.name.lower().strip(): spec for spec in raw_specs
        }
        self._encoder_loaded_checker = encoder_loaded_checker
        self._locally_loaded_encoders: set[str] = set()

        self._injected_vlm_client = vlm_client
        self._vlm_clients: dict[str, BaseVLMClient] = {}
        self._retrievers: dict[str, HybridRetriever] = {}

        self._retriever_lock = Lock()
        self._vlm_lock = Lock()

        self.cases: list[CaseRecord] = []
        self.images: list[ImageRecord] = []
        self.cases_by_id: dict[str, CaseRecord] = {}
        self.images_by_id: dict[str, ImageRecord] = {}
        self.images_by_case: dict[str, list[ImageRecord]] = {}
        self.index_images: list[ImageRecord] = []
        self.test_images: list[ImageRecord] = []
        self.index_diagnosis_norms: set[str] = set()
        self.bm25: MedicalBM25Encoder | None = None
        self._started: bool = False

    @property
    def store(self) -> MedPixQdrantStore:
        if self._store is None:
            raise RuntimeError("AppState store is not initialized; call startup() first.")
        return self._store

    def startup(self) -> None:
        if self._started:
            return

        if self._store is None:
            self._store = MedPixQdrantStore.from_settings(self.settings)

        # Load processed corpus metadata
        if self._injected_cases is not None:
            self.cases = list(self._injected_cases)
        elif self.settings.cases_path.is_file():
            self.cases = load_cases_jsonl(self.settings.cases_path)
        else:
            logger.warning("Cases file not found at '%s'; starting with empty case list.", self.settings.cases_path)
            self.cases = []

        if self._injected_images is not None:
            self.images = list(self._injected_images)
        elif self.settings.images_jsonl_path.is_file():
            self.images = load_images_jsonl(self.settings.images_jsonl_path)
        else:
            logger.warning(
                "Images JSONL not found at '%s'; starting with empty image list.",
                self.settings.images_jsonl_path,
            )
            self.images = []

        self._index_corpus()

        # Load BM25 sparse encoder fit strictly on index split
        if self._injected_bm25 is not None:
            self.bm25 = self._injected_bm25
        elif self.settings.bm25_vocab_path.is_file():
            try:
                self.bm25 = MedicalBM25Encoder.load(self.settings.bm25_vocab_path)
            except Exception as exc:
                logger.warning("Failed to load BM25 vocab from '%s': %s", self.settings.bm25_vocab_path, exc)
                self.bm25 = None
        else:
            logger.warning("BM25 vocab not found at '%s'; lexical channel disabled.", self.settings.bm25_vocab_path)
            self.bm25 = None

        self._started = True

    def _index_corpus(self) -> None:
        self.cases_by_id = {c.case_id: c for c in self.cases}
        self.images_by_id = {img.image_id: img for img in self.images}

        by_case: dict[str, list[ImageRecord]] = defaultdict(list)
        for img in self.images:
            by_case[img.case_id].append(img)
        for cid in by_case:
            by_case[cid].sort(key=lambda r: r.image_id)
        self.images_by_case = dict(by_case)

        self.index_images = [img for img in self.images if img.split == "index"]
        self.test_images = [img for img in self.images if img.split == "test"]
        self.index_diagnosis_norms = {
            img.diagnosis_norm.strip().lower()
            for img in self.index_images
            if img.diagnosis_norm and img.diagnosis_norm.strip()
        }

    def shutdown(self) -> None:
        if self._owns_store and self._store is not None:
            try:
                self._store.close()
            except Exception:
                pass
            self._store = None
        self._started = False

    def is_encoder_loaded(self, name: str) -> bool:
        key = name.lower().strip()
        if self._encoder_loaded_checker is not None:
            return bool(self._encoder_loaded_checker(key))
        if self._custom_encoder_factory:
            return key in self._locally_loaded_encoders
        return DEFAULT_REGISTRY.is_loaded(key)

    def known_encoder_names(self) -> list[str]:
        return sorted(self._encoder_specs.keys())

    def get_retriever(self, encoder_name: str | None = None) -> HybridRetriever:
        enc_key = (encoder_name or self.settings.default_encoder).strip().lower()
        if enc_key not in self._encoder_specs:
            available = ", ".join(self.known_encoder_names()) or "none"
            raise ValueError(f"Unsupported encoder '{encoder_name}'. Available: {available}.")

        collection_name = self.settings.collection_name(enc_key)
        if not self.store.collection_exists(collection_name) or self.store.count_points(collection_name) == 0:
            raise CollectionNotIndexedError(
                f"Collection '{collection_name}' for encoder '{enc_key}' is not indexed or is empty."
            )

        cached = self._retrievers.get(enc_key)
        if cached is not None:
            return cached

        with self._retriever_lock:
            cached = self._retrievers.get(enc_key)
            if cached is not None:
                return cached
            encoder = self._encoder_factory(enc_key, self.settings)
            self._locally_loaded_encoders.add(enc_key)
            retriever = HybridRetriever(
                store=self.store,
                encoder=encoder,
                collection_name=collection_name,
                bm25=self.bm25,
            )
            self._retrievers[enc_key] = retriever
            return retriever

    def get_vlm_client(self, provider_override: str | None = None) -> BaseVLMClient:
        requested = (provider_override or "").strip().lower() or None

        if self._injected_vlm_client is not None:
            if (
                requested is None
                or requested == "auto"
                or requested == self._injected_vlm_client.provider.lower()
            ):
                return self._injected_vlm_client

        resolved = resolve_vlm_provider(self.settings, provider_override=requested)
        cached = self._vlm_clients.get(resolved)
        if cached is not None:
            return cached

        with self._vlm_lock:
            cached = self._vlm_clients.get(resolved)
            if cached is not None:
                return cached
            client = create_vlm_client(self.settings, provider=resolved, probe_local=False)
            self._vlm_clients[resolved] = client
            return client

    def get_vlm_status(self, *, probe_local: bool = False) -> dict[str, Any]:
        status = vlm_status(self.settings, probe_local=probe_local)
        resolved = status.get("resolved_provider")
        if resolved == "gemini":
            status["active_model"] = self.settings.gemini_model
        elif resolved == "local":
            status["active_model"] = self.settings.local_vlm_model
        else:
            status["active_model"] = "mock-medrag-v1"
        if self._injected_vlm_client is not None:
            info = self._injected_vlm_client.info()
            status["resolved_provider"] = info.get("provider", self._injected_vlm_client.provider)
            status["active_model"] = info.get("model", self._injected_vlm_client.model)
            status["is_mock"] = bool(info.get("is_mock", self._injected_vlm_client.is_mock))
        return status

    def get_health(self, *, probe_local: bool = False) -> HealthResponse:
        enc_names = self.known_encoder_names()
        collections = self.store.get_collection_summary(enc_names)

        encoders: list[EncoderHealthItem] = []
        any_indexed = False
        for key in enc_names:
            spec = self._encoder_specs[key]
            col_info = collections.get(key, {})
            indexed = bool(col_info.get("indexed", False))
            points = int(col_info.get("points", 0))
            if indexed and points > 0:
                any_indexed = True
            encoders.append(
                EncoderHealthItem(
                    name=spec.name,
                    label=spec.label,
                    model_id=spec.model_id,
                    embedding_dim=spec.embedding_dim,
                    image_size=spec.image_size,
                    max_text_tokens=spec.max_text_tokens,
                    gated=spec.gated,
                    collection=str(col_info.get("collection", self.settings.collection_name(key))),
                    indexed=indexed,
                    points=points,
                    loaded=self.is_encoder_loaded(key),
                )
            )

        bm25_loaded = bool(self.bm25 is not None and self.bm25.is_fitted)
        bm25_health = BM25Health(
            loaded=bm25_loaded,
            vocab_size=len(self.bm25.vocab) if bm25_loaded and self.bm25 is not None else 0,
            num_docs=self.bm25.num_docs if bm25_loaded and self.bm25 is not None else 0,
            source_split=self.bm25.source_split if bm25_loaded and self.bm25 is not None else None,
        )

        corpus_counts = {
            "total_cases": len(self.cases),
            "index_cases": sum(1 for c in self.cases if c.split == "index"),
            "test_cases": sum(1 for c in self.cases if c.split == "test"),
            "total_images": len(self.images),
            "index_images": len(self.index_images),
            "test_images": len(self.test_images),
        }

        status: Literal["ok", "degraded"] = "ok" if (any_indexed and len(self.cases) > 0) else "degraded"
        return HealthResponse(
            status=status,
            qdrant_mode=self.store.mode,
            qdrant_location=self.store.location_desc,
            collections=collections,
            encoders=encoders,
            default_encoder=self.settings.default_encoder,
            bm25=bm25_health,
            vlm=self.get_vlm_status(probe_local=probe_local),
            corpus_loaded=corpus_counts,
        )

    def compute_filters(self) -> FiltersResponse:
        modalities: Counter[str] = Counter()
        loc_cats: Counter[str] = Counter()
        locations: Counter[str] = Counter()
        planes: Counter[str] = Counter()
        topic_cats: Counter[str] = Counter()

        for img in self.index_images:
            if img.modality and img.modality.strip():
                modalities[img.modality.strip()] += 1
            if img.location_category and img.location_category.strip():
                loc_cats[img.location_category.strip()] += 1
            if img.location and img.location.strip():
                locations[img.location.strip()] += 1
            if img.plane and img.plane.strip():
                planes[img.plane.strip()] += 1
            if img.topic_category and img.topic_category.strip():
                topic_cats[img.topic_category.strip()] += 1

        return FiltersResponse(
            modalities=_counter_to_options(modalities),
            location_categories=_counter_to_options(loc_cats),
            locations=_counter_to_options(locations),
            planes=_counter_to_options(planes),
            topic_categories=_counter_to_options(topic_cats),
            fusion_modes=[m.value for m in FusionMode],
            encoders=self.known_encoder_names(),
            source_split="index",
        )

    def resolve_sample_image(self, sample_image_id: str) -> ImageRecord:
        cleaned = sample_image_id.strip()
        if not cleaned:
            raise KeyError("Empty sample_image_id.")
        stem = cleaned[:-4] if cleaned.lower().endswith(".png") else cleaned
        if stem in self.images_by_id:
            return self.images_by_id[stem]
        lowered = stem.lower()
        for img_id, rec in self.images_by_id.items():
            if img_id.lower() == lowered:
                return rec
        raise KeyError(f"Unknown sample image ID '{sample_image_id}'.")

    def _pick_representative_slice(self, slices: Sequence[ImageRecord]) -> ImageRecord:
        images_dir = self.settings.images_dir

        def _sort_key(rec: ImageRecord) -> tuple[int, int, str]:
            exists_rank = 0 if (images_dir / rec.image_filename).is_file() else 1
            plane_rank = 0 if (rec.plane or "").strip().lower() == "axial" else 1
            return (exists_rank, plane_rank, rec.image_id)

        return min(slices, key=_sort_key)

    def curate_samples(
        self,
        *,
        limit: int = 12,
        modality: str | None = None,
        location_category: str | None = None,
        feasible_only: bool = False,
    ) -> tuple[list[SampleCaseItem], int]:
        test_cases = [c for c in self.cases if c.split == "test"]
        total_test_cases = len(test_cases)

        mod_filter = modality.strip().upper() if modality else None
        loc_filter = location_category.strip().lower() if location_category else None

        buckets: dict[tuple[str, str], list[SampleCaseItem]] = defaultdict(list)

        for case in test_cases:
            slices = self.images_by_case.get(case.case_id, [])
            if not slices:
                continue

            eligible_slices = slices
            if mod_filter:
                eligible_slices = [s for s in eligible_slices if s.modality.upper() == mod_filter]
            if loc_filter:
                eligible_slices = [
                    s for s in eligible_slices if s.location_category.lower() == loc_filter
                ]
            if not eligible_slices:
                continue

            rep = self._pick_representative_slice(eligible_slices)
            diag_norm = (rep.diagnosis_norm or case.diagnosis_norm or "").strip().lower()
            feasible = bool(diag_norm and diag_norm in self.index_diagnosis_norms)
            if feasible_only and not feasible:
                continue

            item = SampleCaseItem(
                case_id=case.case_id,
                image_id=rep.image_id,
                image_filename=rep.image_filename,
                image_url=f"/api/images/{rep.image_filename}",
                split="test",
                modality=rep.modality,
                modality_detail=rep.modality_detail,
                plane=rep.plane,
                location_category=rep.location_category,
                location=rep.location,
                age=rep.age,
                sex=rep.sex,
                query_text_clinical=rep.query_text_clinical or case.query_text_clinical,
                total_slices_in_case=len(slices),
                ground_truth=SampleGroundTruth(
                    diagnosis=case.diagnosis or rep.diagnosis,
                    diagnosis_norm=case.diagnosis_norm or rep.diagnosis_norm,
                    topic_title=case.topic_title or rep.topic_title,
                    topic_category=case.topic_category or rep.topic_category,
                    acr_code=rep.acr_code or case.acr_code,
                    findings=case.findings or rep.findings,
                    caption=rep.caption,
                    differential_diagnosis=case.differential_diagnosis or rep.differential_diagnosis,
                    feasible_exact_in_index=feasible,
                ),
            )
            buckets[(rep.location_category, rep.modality.upper())].append(item)

        # Within each (location_category, modality) bucket, prioritize feasible exact matches
        # and richer clinical query notes deterministically.
        for key in buckets:
            buckets[key].sort(
                key=lambda s: (
                    0 if s.ground_truth.feasible_exact_in_index else 1,
                    -len(s.query_text_clinical or ""),
                    s.case_id,
                )
            )

        # Deterministic round-robin across buckets so the default sample set spans organs & modalities.
        ordered_keys = sorted(buckets.keys())
        selected: list[SampleCaseItem] = []
        round_idx = 0
        while len(selected) < limit:
            added_this_round = False
            for key in ordered_keys:
                bucket = buckets[key]
                if round_idx < len(bucket):
                    selected.append(bucket[round_idx])
                    added_this_round = True
                    if len(selected) >= limit:
                        break
            if not added_this_round:
                break
            round_idx += 1

        return selected, total_test_cases

    def load_benchmarks(self) -> BenchmarksResponse:
        results_dir = self.settings.eval_results_dir
        retrieval_items: list[BenchmarkFileSummary] = []
        vlm_items: list[BenchmarkFileSummary] = []
        other_items: list[BenchmarkFileSummary] = []
        excluded_mock: list[str] = []
        figures: list[str] = []

        if results_dir.is_dir():
            for path in sorted(results_dir.glob("*.json")):
                payload = _read_json_if_exists(path)
                if payload is None:
                    continue
                if _is_mock_benchmark(path.name, payload):
                    excluded_mock.append(path.name)
                    continue
                kind = _classify_benchmark(path.name, payload)
                entry = BenchmarkFileSummary(
                    name=path.stem,
                    filename=path.name,
                    kind=kind,
                    data=payload,
                )
                if kind == "retrieval":
                    retrieval_items.append(entry)
                elif kind == "vlm":
                    vlm_items.append(entry)
                else:
                    other_items.append(entry)

            figures_dir = results_dir / "figures"
            if figures_dir.is_dir():
                figures = sorted(
                    p.name
                    for p in figures_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {".png", ".svg"}
                )

        available = bool(retrieval_items or vlm_items or other_items or figures)
        return BenchmarksResponse(
            available=available,
            results_dir=str(results_dir),
            retrieval_benchmarks=retrieval_items,
            vlm_benchmarks=vlm_items,
            other_benchmarks=other_items,
            excluded_mock_files=excluded_mock,
            figures=figures,
        )

    def load_stats(self) -> StatsResponse:
        pdir = self.settings.processed_data_dir
        dataset_stats = _read_json_if_exists(self.settings.stats_path)
        indexing_summary = _read_json_if_exists(pdir / "indexing_summary.json")
        text_separation_audit = _read_json_if_exists(pdir / "text_separation_audit.json")
        raw_audit = _read_json_if_exists(pdir / "raw_audit.json")

        raw_audit_summary: dict[str, Any] | None = None
        if raw_audit is not None:
            raw_audit_summary = {
                "dataset": raw_audit.get("dataset"),
                "integrity": raw_audit.get("integrity"),
                "modality": {
                    "type_counts": (raw_audit.get("modality") or {}).get("type_counts"),
                    "detail_unique_count": (raw_audit.get("modality") or {}).get("detail_unique_count"),
                },
                "organ_taxonomy": {
                    "location_category_cases": (raw_audit.get("organ_taxonomy") or {}).get(
                        "location_category_cases"
                    ),
                    "location_category_images": (raw_audit.get("organ_taxonomy") or {}).get(
                        "location_category_images"
                    ),
                    "unique_locations": (raw_audit.get("organ_taxonomy") or {}).get("unique_locations"),
                },
                "long_tail": {
                    "unique_raw_diagnoses": (raw_audit.get("long_tail") or {}).get("unique_raw_diagnoses"),
                    "unique_raw_topic_titles": (raw_audit.get("long_tail") or {}).get(
                        "unique_raw_topic_titles"
                    ),
                    "diagnosis_normalized": (raw_audit.get("long_tail") or {}).get(
                        "diagnosis_normalized"
                    ),
                },
            }

        corpus_counts = {
            "total_cases": len(self.cases),
            "index_cases": sum(1 for c in self.cases if c.split == "index"),
            "test_cases": sum(1 for c in self.cases if c.split == "test"),
            "total_images": len(self.images),
            "index_images": len(self.index_images),
            "test_images": len(self.test_images),
        }

        return StatsResponse(
            dataset_stats=dataset_stats,
            indexing_summary=indexing_summary,
            text_separation_audit=text_separation_audit,
            raw_audit_summary=raw_audit_summary,
            corpus_counts=corpus_counts,
            qdrant_mode=self.store.mode,
            collections=self.store.get_collection_summary(self.known_encoder_names()),
        )
