"""FastAPI application for hybrid multimodal retrieval and grounded VLM clinical synthesis."""

from __future__ import annotations

import io
import time
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from medrag.api.schemas import (
    AnalyzeQueryInfo,
    AnalyzeResponse,
    BenchmarksResponse,
    CaseDetailResponse,
    CaseSliceItem,
    FiltersResponse,
    HealthResponse,
    SamplesResponse,
    StatsResponse,
)
from medrag.api.state import AppState, CollectionNotIndexedError, EncoderFactory
from medrag.config import Settings
from medrag.data.schemas import CaseRecord, ImageRecord
from medrag.encoders.base import EncoderSpec
from medrag.encoders.sparse import MedicalBM25Encoder
from medrag.retrieval.hybrid import FusionMode, RetrievalFilters, RetrievalResult
from medrag.vectordb.qdrant_store import MedPixQdrantStore
from medrag.vlm.base import (
    BaseVLMClient,
    VLMConfigurationError,
    VLMError,
    VLMRateLimitError,
)
from medrag.vlm.citation import attach_citation_verification
from medrag.vlm.prompts import (
    PROMPT_VERSION,
    QueryContext,
    build_rag_prompt,
    build_zero_shot_prompt,
)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB


def _clean_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _clean_filter(value: str | None) -> str | None:
    cleaned = _clean_str(value)
    if cleaned is None or cleaned.lower() in {"all", "any"}:
        return None
    return cleaned


def _has_real_upload(file: UploadFile | None) -> bool:
    return file is not None and bool((file.filename or "").strip())


def _load_image_from_upload(file: UploadFile) -> Image.Image:
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded image exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode uploaded file as an image: {exc}",
        ) from exc


def _resolve_safe_image_path(images_dir: Path, filename: str) -> Path:
    if not filename or "\x00" in filename:
        raise HTTPException(status_code=400, detail="Invalid image filename.")
    if "/" in filename or "\\" in filename or ".." in filename or ":" in filename:
        raise HTTPException(status_code=400, detail="Invalid image filename.")
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid image filename.")
    if not filename.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Only .png medical images are served.")

    base_dir = images_dir.resolve()
    target = (base_dir / filename).resolve()
    if target.parent != base_dir:
        raise HTTPException(status_code=400, detail="Invalid image filename.")
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Image '{filename}' not found.")
    return target


def _resolve_query_inputs(
    *,
    state: AppState,
    file: UploadFile | None,
    sample_image_id: str | None,
    clinical_notes: str | None,
    modality: str | None = None,
    location_category: str | None = None,
    location: str | None = None,
    plane: str | None = None,
    age: str | None = None,
    sex: str | None = None,
    exclude_case_id: str | None = None,
) -> tuple[Image.Image | None, str | None, str | None, AnalyzeQueryInfo, QueryContext]:
    """Resolve query image, clinical notes, exclude_case_id, and pre-diagnosis prompt context.

    Important: sample metadata may enrich ``QueryContext`` (pre-diagnosis prompt text only)
    and auto-set ``exclude_case_id`` to prevent self-retrieval, but it never silently injects
    Qdrant ``RetrievalFilters``.
    """
    has_upload = _has_real_upload(file)
    sample_id_clean = _clean_str(sample_image_id)
    notes_clean = _clean_str(clinical_notes)
    exclude_clean = _clean_str(exclude_case_id)

    if has_upload and sample_id_clean:
        raise HTTPException(
            status_code=400,
            detail="Provide either an uploaded 'file' or 'sample_image_id', not both.",
        )

    query_image: Image.Image | None = None
    sample_rec: ImageRecord | None = None
    source: Literal["upload", "sample", "text_only"] = "text_only"

    if has_upload and file is not None:
        query_image = _load_image_from_upload(file)
        source = "upload"
    elif sample_id_clean:
        try:
            sample_rec = state.resolve_sample_image(sample_id_clean)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        img_path = _resolve_safe_image_path(state.settings.images_dir, sample_rec.image_filename)
        try:
            with Image.open(img_path) as im:
                query_image = im.convert("RGB")
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to load sample image '{sample_rec.image_filename}': {exc}",
            ) from exc
        source = "sample"
        if notes_clean is None and sample_rec.query_text_clinical:
            notes_clean = sample_rec.query_text_clinical.strip() or None
        if exclude_clean is None:
            exclude_clean = sample_rec.case_id

    if query_image is None and not notes_clean:
        raise HTTPException(
            status_code=400,
            detail="Provide an uploaded image ('file'), a 'sample_image_id', or 'clinical_notes'.",
        )

    ctx_modality = _clean_filter(modality) or (sample_rec.modality if sample_rec else None)
    ctx_loc_cat = _clean_filter(location_category) or (
        sample_rec.location_category if sample_rec else None
    )
    ctx_loc = _clean_filter(location) or (sample_rec.location if sample_rec else None)
    ctx_plane = _clean_filter(plane) or (sample_rec.plane if sample_rec else None)
    ctx_age = _clean_str(age) or (sample_rec.age if sample_rec else None)
    ctx_sex = _clean_str(sex) or (sample_rec.sex if sample_rec else None)

    query_ctx = QueryContext(
        clinical_notes=notes_clean,
        modality=ctx_modality,
        location_category=ctx_loc_cat,
        location=ctx_loc,
        plane=ctx_plane,
        age=ctx_age,
        sex=ctx_sex,
    )
    query_info = AnalyzeQueryInfo(
        source=source,
        sample_case_id=sample_rec.case_id if sample_rec else None,
        sample_image_id=sample_rec.image_id if sample_rec else None,
        has_image=query_image is not None,
        clinical_notes=notes_clean,
        modality=ctx_modality,
        location_category=ctx_loc_cat,
        location=ctx_loc,
        plane=ctx_plane,
        age=ctx_age,
        sex=ctx_sex,
    )
    return query_image, notes_clean, exclude_clean, query_info, query_ctx


def get_app_state(request: Request) -> AppState:
    return request.app.state.medrag


def create_app(
    *,
    settings: Settings | None = None,
    store: MedPixQdrantStore | None = None,
    cases: Sequence[CaseRecord] | None = None,
    images: Sequence[ImageRecord] | None = None,
    bm25: MedicalBM25Encoder | None = None,
    encoder_factory: EncoderFactory | None = None,
    encoder_specs: Sequence[EncoderSpec] | None = None,
    encoder_loaded_checker: Callable[[str], bool] | None = None,
    vlm_client: BaseVLMClient | None = None,
) -> FastAPI:
    """Create the FastAPI app without opening Qdrant or loading models at import time."""
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = AppState(
            cfg,
            store=store,
            cases=cases,
            images=images,
            bm25=bm25,
            encoder_factory=encoder_factory,
            encoder_specs=encoder_specs,
            encoder_loaded_checker=encoder_loaded_checker,
            vlm_client=vlm_client,
        )
        state.startup()
        app.state.medrag = state
        try:
            yield
        finally:
            state.shutdown()

    application = FastAPI(
        title="Multimodal Case-Based Medical RAG Engine",
        description=(
            "Hybrid multimodal retrieval (BiomedCLIP / MedSigLIP-448 + Qdrant + BM25) "
            "with grounded VLM clinical synthesis and automated citation verification."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health", response_model=HealthResponse, tags=["system"])
    def api_health(
        probe_local: bool = Query(default=False, description="Probe local Ollama /models endpoint."),
        state: AppState = Depends(get_app_state),
    ) -> HealthResponse:
        return state.get_health(probe_local=probe_local)

    @application.get("/api/filters", response_model=FiltersResponse, tags=["corpus"])
    def api_filters(state: AppState = Depends(get_app_state)) -> FiltersResponse:
        return state.compute_filters()

    @application.get("/api/samples", response_model=SamplesResponse, tags=["corpus"])
    def api_samples(
        limit: int = Query(default=12, ge=1, le=50),
        modality: str | None = Query(default=None),
        location_category: str | None = Query(default=None),
        feasible_only: bool = Query(default=False),
        state: AppState = Depends(get_app_state),
    ) -> SamplesResponse:
        samples, total_test = state.curate_samples(
            limit=limit,
            modality=_clean_filter(modality),
            location_category=_clean_filter(location_category),
            feasible_only=feasible_only,
        )
        return SamplesResponse(count=len(samples), total_test_cases=total_test, samples=samples)

    @application.get("/api/cases/{case_id}", response_model=CaseDetailResponse, tags=["corpus"])
    def api_case_detail(
        case_id: str,
        state: AppState = Depends(get_app_state),
    ) -> CaseDetailResponse:
        cleaned_id = case_id.strip()
        record = state.cases_by_id.get(cleaned_id)
        if record is None:
            upper_id = cleaned_id.upper()
            record = state.cases_by_id.get(upper_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")

        slices = [
            CaseSliceItem(
                image_id=s.image_id,
                image_filename=s.image_filename,
                image_url=f"/api/images/{s.image_filename}",
                modality=s.modality,
                modality_detail=s.modality_detail,
                plane=s.plane,
                location_category=s.location_category,
                location=s.location,
                age=s.age,
                sex=s.sex,
                caption=s.caption,
                acr_code=s.acr_code,
            )
            for s in state.images_by_case.get(record.case_id, [])
        ]

        return CaseDetailResponse(
            case_id=record.case_id,
            split=record.split,
            title=record.title,
            diagnosis=record.diagnosis,
            diagnosis_norm=record.diagnosis_norm,
            differential_diagnosis=record.differential_diagnosis,
            diagnosis_by=record.diagnosis_by,
            history=record.history,
            exam=record.exam,
            findings=record.findings,
            topic_title=record.topic_title,
            topic_category=record.topic_category,
            disease_discussion=record.disease_discussion,
            acr_code=record.acr_code,
            acr_prefix=record.acr_prefix,
            primary_location_category=record.primary_location_category,
            primary_location=record.primary_location,
            modalities=record.modalities,
            query_text_clinical=record.query_text_clinical,
            slices=slices,
        )

    @application.get("/api/images/{filename:path}", tags=["corpus"])
    def api_image(
        filename: str,
        state: AppState = Depends(get_app_state),
    ) -> FileResponse:
        target = _resolve_safe_image_path(state.settings.images_dir, filename)
        return FileResponse(
            path=target,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @application.post("/api/retrieve", response_model=RetrievalResult, tags=["retrieval"])
    def api_retrieve(
        file: UploadFile | None = File(default=None),
        sample_image_id: str | None = Form(default=None),
        clinical_notes: str | None = Form(default=None),
        encoder: str | None = Form(default=None),
        fusion_mode: FusionMode = Form(default=FusionMode.RRF_HYBRID),
        alpha: float = Form(default=0.6, ge=0.0, le=1.0),
        top_k: int = Form(default=5, ge=1, le=20),
        modality: str | None = Form(default=None),
        location_category: str | None = Form(default=None),
        location: str | None = Form(default=None),
        plane: str | None = Form(default=None),
        topic_category: str | None = Form(default=None),
        exclude_case_id: str | None = Form(default=None),
        state: AppState = Depends(get_app_state),
    ) -> RetrievalResult:
        query_image, notes_clean, exclude_clean, _qinfo, _qctx = _resolve_query_inputs(
            state=state,
            file=file,
            sample_image_id=sample_image_id,
            clinical_notes=clinical_notes,
            modality=modality,
            location_category=location_category,
            location=location,
            plane=plane,
            exclude_case_id=exclude_case_id,
        )

        # Only apply explicitly requested Qdrant filters (never silently from sample metadata)
        filters = RetrievalFilters(
            modality=_clean_filter(modality),
            location_category=_clean_filter(location_category),
            location=_clean_filter(location),
            plane=_clean_filter(plane),
            topic_category=_clean_filter(topic_category),
            exclude_case_id=exclude_clean,
        )

        try:
            retriever = state.get_retriever(encoder)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except CollectionNotIndexedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        try:
            return retriever.retrieve(
                image=query_image,
                clinical_notes=notes_clean,
                fusion_mode=fusion_mode,
                alpha=alpha,
                top_k=top_k,
                filters=filters,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/analyze", response_model=AnalyzeResponse, tags=["synthesis"])
    def api_analyze(
        mode: Literal["rag", "zero_shot", "compare"] = Form(default="rag"),
        file: UploadFile | None = File(default=None),
        sample_image_id: str | None = Form(default=None),
        clinical_notes: str | None = Form(default=None),
        encoder: str | None = Form(default=None),
        fusion_mode: FusionMode = Form(default=FusionMode.RRF_HYBRID),
        alpha: float = Form(default=0.6, ge=0.0, le=1.0),
        top_k: int = Form(default=5, ge=1, le=20),
        max_reference_images: int = Form(default=3, ge=0, le=5),
        modality: str | None = Form(default=None),
        location_category: str | None = Form(default=None),
        location: str | None = Form(default=None),
        plane: str | None = Form(default=None),
        topic_category: str | None = Form(default=None),
        age: str | None = Form(default=None),
        sex: str | None = Form(default=None),
        exclude_case_id: str | None = Form(default=None),
        vlm_provider: str | None = Form(default=None),
        use_cache: bool = Form(default=True),
        state: AppState = Depends(get_app_state),
    ) -> AnalyzeResponse:
        t_total = time.perf_counter()
        query_image, notes_clean, exclude_clean, query_info, query_ctx = _resolve_query_inputs(
            state=state,
            file=file,
            sample_image_id=sample_image_id,
            clinical_notes=clinical_notes,
            modality=modality,
            location_category=location_category,
            location=location,
            plane=plane,
            age=age,
            sex=sex,
            exclude_case_id=exclude_case_id,
        )

        # Resolve VLM client early so configuration errors fail fast before retrieval
        try:
            client = state.get_vlm_client(_clean_str(vlm_provider))
        except VLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        retrieval: RetrievalResult | None = None
        if mode in {"rag", "compare"}:
            filters = RetrievalFilters(
                modality=_clean_filter(modality),
                location_category=_clean_filter(location_category),
                location=_clean_filter(location),
                plane=_clean_filter(plane),
                topic_category=_clean_filter(topic_category),
                exclude_case_id=exclude_clean,
            )
            try:
                retriever = state.get_retriever(encoder)
                retrieval = retriever.retrieve(
                    image=query_image,
                    clinical_notes=notes_clean,
                    fusion_mode=fusion_mode,
                    alpha=alpha,
                    top_k=top_k,
                    filters=filters,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except CollectionNotIndexedError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc

        rag_synthesis = None
        zero_shot_synthesis = None
        ref_images_included = 0

        try:
            if mode in {"rag", "compare"}:
                retrieved_cases = retrieval.cases if retrieval is not None else []
                rag_prompt = build_rag_prompt(
                    retrieved_cases=retrieved_cases,
                    query_image=query_image,
                    query=query_ctx,
                    images_dir=state.settings.images_dir,
                    max_reference_images=max_reference_images,
                    max_cases=top_k,
                )
                ref_images_included = rag_prompt.reference_images_included
                raw_rag = client.synthesize(
                    mode="rag",
                    system_prompt=rag_prompt.system_prompt,
                    user_prompt=rag_prompt.user_prompt,
                    images=rag_prompt.images,
                    use_cache=use_cache,
                )
                rag_synthesis = attach_citation_verification(raw_rag, retrieved_cases)

            if mode in {"zero_shot", "compare"}:
                zs_prompt = build_zero_shot_prompt(
                    query_image=query_image,
                    query=query_ctx,
                )
                raw_zs = client.synthesize(
                    mode="zero_shot",
                    system_prompt=zs_prompt.system_prompt,
                    user_prompt=zs_prompt.user_prompt,
                    images=zs_prompt.images,
                    use_cache=use_cache,
                )
                zero_shot_synthesis = attach_citation_verification(raw_zs, [])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except VLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except VLMRateLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except VLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        total_latency_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        return AnalyzeResponse(
            mode=mode,
            prompt_version=PROMPT_VERSION,
            query=query_info,
            retrieval=retrieval,
            rag_synthesis=rag_synthesis,
            zero_shot_synthesis=zero_shot_synthesis,
            reference_images_included=ref_images_included,
            total_latency_ms=total_latency_ms,
        )

    @application.get("/api/benchmarks", response_model=BenchmarksResponse, tags=["evaluation"])
    def api_benchmarks(state: AppState = Depends(get_app_state)) -> BenchmarksResponse:
        return state.load_benchmarks()

    @application.get("/api/stats", response_model=StatsResponse, tags=["system"])
    def api_stats(state: AppState = Depends(get_app_state)) -> StatsResponse:
        return state.load_stats()

    return application


app = create_app()
