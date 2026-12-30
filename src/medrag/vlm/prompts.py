"""Matched Zero-Shot Baseline vs. Case-Based RAG clinical prompt templates."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from PIL import Image, UnidentifiedImageError

from medrag.retrieval.hybrid import RetrievedCase
from medrag.vlm.schemas import LabeledImage

PROMPT_VERSION = "v1"

REQUIRED_JSON_KEYS: tuple[str, ...] = (
    "summary",
    "key_visual_findings",
    "comparative_reasoning",
    "differentials",
    "caveats",
    "cited_case_ids",
)

_WHITESPACE_RE = re.compile(r"\s+")

_SHARED_JSON_SCHEMA_SPEC = """Return ONLY a single valid JSON object (no markdown fences, no prose outside JSON) with these exact keys:
{
  "summary": "Concise 2-4 sentence clinical synthesis.",
  "key_visual_findings": [
    "2-5 concrete radiological observations visible in the query scan."
  ],
  "comparative_reasoning": "Structured diagnostic reasoning string.",
  "differentials": [
    {
      "rank": 1,
      "diagnosis": "Concise canonical diagnosis name",
      "confidence": "high | moderate | low",
      "rationale": "Concise supporting/refuting rationale.",
      "supporting_case_ids": ["MPXxxxx"]
    }
  ],
  "caveats": [
    "1-4 limitations, missing clinical context, or retrieval mismatch notes."
  ],
  "cited_case_ids": ["MPXxxxx"]
}

Additional schema rules:
- Provide exactly 3 ranked items in "differentials" with rank values 1, 2, and 3.
- Keep "diagnosis" concise and canonical (avoid long narrative sentences inside the diagnosis field).
- Allowed "confidence" values are strictly "high", "moderate", or "low".
- Every entry in "supporting_case_ids" and "cited_case_ids" must be a bare case ID string (e.g., "MPX1001", without brackets or the word "Case").
- This is a research prototype only, not for clinical diagnosis or patient care."""


@dataclass(frozen=True)
class QueryContext:
    """Strictly pre-diagnosis patient context passed to VLM prompts."""

    clinical_notes: str | None = None
    modality: str | None = None
    location_category: str | None = None
    location: str | None = None
    plane: str | None = None
    age: str | None = None
    sex: str | None = None

    def has_any_text(self) -> bool:
        return any(
            bool((value or "").strip())
            for value in (
                self.clinical_notes,
                self.modality,
                self.location_category,
                self.location,
                self.plane,
                self.age,
                self.sex,
            )
        )


@dataclass(frozen=True)
class BuiltPrompt:
    """Fully assembled multimodal prompt ready for ``BaseVLMClient.synthesize``."""

    mode: Literal["rag", "zero_shot"]
    prompt_version: str
    system_prompt: str
    user_prompt: str
    images: list[LabeledImage]
    allowed_case_ids: list[str]
    reference_images_included: int


def _truncate(text: str | None, max_chars: int) -> str | None:
    if text is None:
        return None
    collapsed = _WHITESPACE_RE.sub(" ", str(text)).strip()
    if not collapsed:
        return None
    if max_chars <= 0 or len(collapsed) <= max_chars:
        return collapsed
    if max_chars <= 3:
        return collapsed[:max_chars]
    return collapsed[: max_chars - 3].rstrip() + "..."


def _merge_query_context(
    query: QueryContext | None,
    clinical_notes: str | None,
) -> QueryContext:
    note_clean = (clinical_notes or "").strip() or None
    if query is None:
        return QueryContext(clinical_notes=note_clean)
    if note_clean and not (query.clinical_notes or "").strip():
        return replace(query, clinical_notes=note_clean)
    return query


def _validate_query_input(
    *,
    query_image: Image.Image | None,
    query: QueryContext,
) -> None:
    if query_image is None and not query.has_any_text():
        raise ValueError(
            "Provide a query image, clinical notes, or pre-diagnosis metadata to build a prompt."
        )


def _dedupe_cases(
    retrieved_cases: Sequence[RetrievedCase],
    *,
    max_cases: int,
) -> list[RetrievedCase]:
    if max_cases <= 0:
        return []
    seen: set[str] = set()
    selected: list[RetrievedCase] = []
    for case in retrieved_cases:
        cid = (case.case_id or "").strip().upper()
        if not cid or cid in seen:
            continue
        seen.add(cid)
        selected.append(case)
        if len(selected) >= max_cases:
            break
    return selected


def format_query_section(
    query: QueryContext | None,
    *,
    has_query_image: bool,
) -> str:
    """Render strictly pre-diagnosis query metadata and clinical notes."""
    ctx = query or QueryContext()
    meta_parts: list[str] = []
    if ctx.modality and ctx.modality.strip():
        meta_parts.append(f"Modality: {ctx.modality.strip()}")
    if ctx.plane and ctx.plane.strip():
        meta_parts.append(f"Plane: {ctx.plane.strip()}")
    loc_bits = [
        bit.strip()
        for bit in (ctx.location_category, ctx.location)
        if bit and bit.strip()
    ]
    if loc_bits:
        meta_parts.append(f"Anatomy: {' / '.join(dict.fromkeys(loc_bits))}")
    demo_bits = [bit.strip() for bit in (ctx.age, ctx.sex) if bit and bit.strip()]
    if demo_bits:
        meta_parts.append(f"Demographics: {', '.join(demo_bits)}")

    lines = ["## Query Case (Pre-Diagnosis Context)"]
    lines.append(
        "- Query image attached: Yes (labeled \"Query Scan\")"
        if has_query_image
        else "- Query image attached: No (text/metadata-only query)"
    )
    if meta_parts:
        lines.append(f"- Known metadata: {' | '.join(meta_parts)}")
    else:
        lines.append("- Known metadata: Not specified")

    notes = _truncate(ctx.clinical_notes, max_chars=1200)
    if notes:
        lines.append(f"- Clinical notes: {notes}")
    else:
        lines.append(
            "- Clinical notes: None provided — base assessment on the attached scan and metadata."
        )
    return "\n".join(lines)


def format_reference_case(
    case: RetrievedCase,
    *,
    max_field_chars: int = 400,
) -> str:
    """Format a single retrieved confirmed reference case for grounded VLM synthesis."""
    cid = case.case_id.strip().upper()
    header = (
        f"### [Case {cid}] (Rank {case.rank}, Similarity Score: {case.fused_score:.4f})"
    )
    meta_bits = [f"Modality: {case.modality}"]
    if case.plane:
        meta_bits.append(f"Plane: {case.plane}")
    loc_bits = [
        bit.strip()
        for bit in (case.location_category, case.location)
        if bit and bit.strip()
    ]
    if loc_bits:
        meta_bits.append(f"Location: {' / '.join(dict.fromkeys(loc_bits))}")
    demo_bits = [bit.strip() for bit in (case.age, case.sex) if bit and bit.strip()]
    if demo_bits:
        meta_bits.append(f"Patient: {', '.join(demo_bits)}")

    lines = [header, f"- {' | '.join(meta_bits)}"]

    fields: list[tuple[str, str | None]] = [
        ("Confirmed diagnosis", case.diagnosis),
        ("Topic title", case.topic_title),
        ("Topic category", case.topic_category),
        ("ACR code", case.acr_code),
        ("Image caption", case.caption),
        ("Imaging findings", case.findings),
        ("History", case.history),
        ("Exam", case.exam),
        ("Listed differential", case.differential_diagnosis),
    ]
    for label, value in fields:
        truncated = _truncate(value, max_chars=max_field_chars)
        if truncated:
            lines.append(f"- {label}: {truncated}")

    return "\n".join(lines)


def load_reference_images(
    retrieved_cases: Sequence[RetrievedCase],
    *,
    images_dir: Path | None,
    max_reference_images: int = 3,
) -> list[LabeledImage]:
    """Safely load up to ``max_reference_images`` reference PNGs from ``images_dir``."""
    if images_dir is None or max_reference_images <= 0:
        return []

    base_dir = Path(images_dir).resolve()
    if not base_dir.is_dir():
        return []

    loaded: list[LabeledImage] = []
    for case in retrieved_cases:
        if len(loaded) >= max_reference_images:
            break
        raw_name = (case.image_filename or "").strip()
        if not raw_name:
            continue
        # Reject path traversal by restricting strictly to the basename inside images_dir.
        if raw_name != Path(raw_name).name or "/" in raw_name or "\\" in raw_name:
            continue
        safe_name = Path(raw_name).name
        candidate = (base_dir / safe_name).resolve()
        if candidate.parent != base_dir or not candidate.is_file():
            continue
        try:
            with Image.open(candidate) as im:
                rgb = im.convert("RGB")
        except (OSError, UnidentifiedImageError, ValueError):
            continue

        cid = case.case_id.strip().upper()
        label = f"Reference Case {cid} ({case.modality}, {case.location})"
        loaded.append(LabeledImage(image=rgb, label=label))

    return loaded


def build_zero_shot_prompt(
    *,
    query_image: Image.Image | None = None,
    query: QueryContext | None = None,
    clinical_notes: str | None = None,
) -> BuiltPrompt:
    """Build the Zero-Shot Baseline prompt (no retrieved cases, no case ID citations)."""
    ctx = _merge_query_context(query, clinical_notes)
    _validate_query_input(query_image=query_image, query=ctx)

    images: list[LabeledImage] = []
    if query_image is not None:
        images.append(LabeledImage(image=query_image, label="Query Scan"))

    system_prompt = "\n\n".join(
        [
            (
                "You are a cautious radiology research assistant evaluating a medical imaging case "
                "in ZERO-SHOT BASELINE mode (no reference database cases are provided)."
            ),
            (
                "Mode rules:\n"
                "- Assess the query scan and pre-diagnosis context independently from medical knowledge.\n"
                "- Do NOT invent, guess, or cite any [Case MPXxxxx] identifier.\n"
                "- Keep every item's \"supporting_case_ids\" as an empty list [] and keep \"cited_case_ids\" as [].\n"
                "- In \"comparative_reasoning\", contrast your top 3 candidate diagnoses using the query scan and clinical context alone.\n"
                "- Explicitly state diagnostic uncertainty and limitations in \"caveats\"."
            ),
            _SHARED_JSON_SCHEMA_SPEC,
        ]
    )

    user_prompt = "\n\n".join(
        [
            format_query_section(ctx, has_query_image=query_image is not None),
            (
                "## Task (Zero-Shot Baseline)\n"
                "Analyze the query case above and return your structured JSON assessment "
                "with 3 ranked differential diagnoses. Do not cite any MPX case IDs."
            ),
        ]
    )

    return BuiltPrompt(
        mode="zero_shot",
        prompt_version=PROMPT_VERSION,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        images=images,
        allowed_case_ids=[],
        reference_images_included=0,
    )


def build_rag_prompt(
    *,
    retrieved_cases: Sequence[RetrievedCase],
    query_image: Image.Image | None = None,
    query: QueryContext | None = None,
    clinical_notes: str | None = None,
    images_dir: Path | None = None,
    max_reference_images: int = 3,
    max_cases: int = 5,
    max_field_chars: int = 400,
) -> BuiltPrompt:
    """Build the Case-Based RAG prompt with explicit citation allow-list and anti-anchoring rules."""
    ctx = _merge_query_context(query, clinical_notes)
    _validate_query_input(query_image=query_image, query=ctx)

    selected_cases = _dedupe_cases(retrieved_cases, max_cases=max_cases)
    allowed_case_ids = [case.case_id.strip().upper() for case in selected_cases]

    images: list[LabeledImage] = []
    if query_image is not None:
        images.append(LabeledImage(image=query_image, label="Query Scan"))

    ref_images = load_reference_images(
        selected_cases,
        images_dir=images_dir,
        max_reference_images=max_reference_images,
    )
    images.extend(ref_images)

    if allowed_case_ids:
        allowlist_str = ", ".join(allowed_case_ids)
        citation_rules = (
            f"Mode rules (Case-Based RAG):\n"
            f"- Allowed reference case IDs: {allowlist_str}.\n"
            f"- Use exact inline citation syntax [Case MPXxxxx] inside \"summary\", \"comparative_reasoning\", and differential \"rationale\" wherever referencing a retrieved case.\n"
            f"- Put only bare cited IDs (e.g., \"MPX1001\") inside \"supporting_case_ids\" and \"cited_case_ids\".\n"
            f"- NEVER cite or invent any case ID outside the allowed list above.\n"
            f"- Anti-anchoring rule: explicitly compare BOTH similarities and discrepancies between the query case and the retrieved cases. "
            f"Do NOT force-fit a retrieved diagnosis if the query scan or clinical context disagrees (rare or unseen pathologies are common).\n"
            f"- If a differential is grounded purely in general medical knowledge rather than a retrieved case, leave its \"supporting_case_ids\" as []."
        )
        refs_block = "\n\n".join(
            [
                f"## Retrieved Confirmed Reference Cases (Allowed IDs: {allowlist_str})",
                *[
                    format_reference_case(case, max_field_chars=max_field_chars)
                    for case in selected_cases
                ],
            ]
        )
        task_block = (
            "## Task (Case-Based RAG)\n"
            "Compare the query case against the retrieved confirmed reference cases above. "
            "Highlight visual and clinical similarities as well as mismatches, cite supported statements "
            "using [Case MPXxxxx] strictly from the allowed list, and return the structured JSON object "
            "with 3 ranked differential diagnoses."
        )
    else:
        citation_rules = (
            "Mode rules (Case-Based RAG — Empty Retrieval Fallback):\n"
            "- No reference cases were retrieved for this query.\n"
            "- Do NOT invent or cite any [Case MPXxxxx] identifier.\n"
            "- Keep every item's \"supporting_case_ids\" as [] and keep \"cited_case_ids\" as [].\n"
            "- Note the absence of retrieved reference cases inside \"caveats\"."
        )
        refs_block = (
            "## Retrieved Confirmed Reference Cases\n"
            "None retrieved. Proceed cautiously using the query case alone and do not cite any MPX case IDs."
        )
        task_block = (
            "## Task (Case-Based RAG — No Reference Cases Available)\n"
            "Analyze the query case above cautiously without fabricating citations, note that retrieval "
            "returned zero cases in \"caveats\", and return the structured JSON object with 3 ranked "
            "differential diagnoses."
        )

    system_prompt = "\n\n".join(
        [
            (
                "You are a cautious radiology research assistant evaluating a medical imaging case "
                "using retrieved confirmed reference cases (CASE-BASED RAG mode)."
            ),
            citation_rules,
            _SHARED_JSON_SCHEMA_SPEC,
        ]
    )

    user_prompt = "\n\n".join(
        [
            format_query_section(ctx, has_query_image=query_image is not None),
            refs_block,
            task_block,
        ]
    )

    return BuiltPrompt(
        mode="rag",
        prompt_version=PROMPT_VERSION,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        images=images,
        allowed_case_ids=allowed_case_ids,
        reference_images_included=len(ref_images),
    )


def build_synthesis_prompt(
    *,
    mode: Literal["rag", "zero_shot"],
    query_image: Image.Image | None = None,
    query: QueryContext | None = None,
    clinical_notes: str | None = None,
    retrieved_cases: Sequence[RetrievedCase] | None = None,
    images_dir: Path | None = None,
    max_reference_images: int = 3,
    max_cases: int = 5,
    max_field_chars: int = 400,
) -> BuiltPrompt:
    """Dispatch helper building either a ``rag`` or ``zero_shot`` prompt."""
    if mode == "rag":
        return build_rag_prompt(
            retrieved_cases=retrieved_cases or [],
            query_image=query_image,
            query=query,
            clinical_notes=clinical_notes,
            images_dir=images_dir,
            max_reference_images=max_reference_images,
            max_cases=max_cases,
            max_field_chars=max_field_chars,
        )
    if mode == "zero_shot":
        return build_zero_shot_prompt(
            query_image=query_image,
            query=query,
            clinical_notes=clinical_notes,
        )
    raise ValueError(f"Unsupported synthesis mode '{mode}'. Expected 'rag' or 'zero_shot'.")
