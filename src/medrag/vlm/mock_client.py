"""Deterministic offline mock VLM client for tests and unconfigured UI previews."""

from __future__ import annotations

import json
import re
from pathlib import Path

from medrag.vlm.base import BaseVLMClient
from medrag.vlm.cache import VLMDiskCache
from medrag.vlm.schemas import LabeledImage, VLMUsage, dedupe_preserve_order

_MPX_RE = re.compile(r"\bMPX\d+\b", flags=re.IGNORECASE)
_MOCK_CAVEAT = (
    "Preview mock response — configure GEMINI_API_KEY or local Ollama for real VLM synthesis."
)


class MockVLMClient(BaseVLMClient):
    """Deterministic preview/test client that never calls external APIs or GPUs."""

    provider: str = "mock"
    is_mock: bool = True

    def __init__(
        self,
        *,
        model: str = "mock-medrag-v1",
        cache: VLMDiskCache | None = None,
        cache_dir: Path | str | None = None,
        cache_enabled: bool = True,
        max_image_side: int | None = None,
    ) -> None:
        super().__init__(
            model=model,
            cache=cache,
            cache_dir=cache_dir,
            cache_enabled=cache_enabled,
            max_image_side=max_image_side,
        )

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
        del temperature, max_tokens
        extracted_ids = dedupe_preserve_order(
            [tok.upper() for tok in _MPX_RE.findall(user_prompt)]
        )
        cited_subset = extracted_ids[:3]

        if cited_subset:
            tags = ", ".join(f"[Case {cid}]" for cid in cited_subset)
            primary_tag = f"[Case {cited_subset[0]}]"
            payload = {
                "summary": (
                    f"Mock case-based synthesis referencing retrieved cases {tags} "
                    f"({len(images)} image input(s))."
                ),
                "key_visual_findings": [
                    f"Mock preview observation aligned with anatomical pattern in {primary_tag}.",
                    "Placeholder finding generated offline without a live VLM backend.",
                ],
                "comparative_reasoning": (
                    f"Mock comparative reasoning contrasts the query presentation against {tags}. "
                    "Enable a live Gemini or Ollama VLM to perform genuine visual comparison."
                ),
                "differentials": [
                    {
                        "rank": 1,
                        "diagnosis": "Mock Primary Consideration (Requires Live VLM)",
                        "confidence": "moderate",
                        "rationale": f"Placeholder hypothesis anchored to {primary_tag}.",
                        "supporting_case_ids": [cited_subset[0]],
                    },
                    {
                        "rank": 2,
                        "diagnosis": "Mock Alternative Consideration (Requires Live VLM)",
                        "confidence": "low",
                        "rationale": (
                            f"Secondary placeholder referencing [Case {cited_subset[1]}]."
                            if len(cited_subset) > 1
                            else "Secondary placeholder awaiting live VLM evaluation."
                        ),
                        "supporting_case_ids": [cited_subset[1]] if len(cited_subset) > 1 else [],
                    },
                    {
                        "rank": 3,
                        "diagnosis": "Mock Broad Differential (Requires Live VLM)",
                        "confidence": "low",
                        "rationale": (
                            f"Broad placeholder referencing [Case {cited_subset[2]}]."
                            if len(cited_subset) > 2
                            else "Broad placeholder awaiting live VLM evaluation."
                        ),
                        "supporting_case_ids": [cited_subset[2]] if len(cited_subset) > 2 else [],
                    },
                ],
                "caveats": [
                    _MOCK_CAVEAT,
                    "Do not include mock outputs in research benchmark metrics.",
                ],
                "cited_case_ids": cited_subset,
            }
        else:
            payload = {
                "summary": (
                    f"Mock zero-shot baseline synthesis without retrieved reference cases "
                    f"({len(images)} image input(s))."
                ),
                "key_visual_findings": [
                    "Mock preview observation generated without retrieved reference context.",
                    "Placeholder finding generated offline without a live VLM backend.",
                ],
                "comparative_reasoning": (
                    "No retrieved reference cases were provided in this prompt (zero-shot mode)."
                ),
                "differentials": [
                    {
                        "rank": 1,
                        "diagnosis": "Mock Primary Consideration (Zero-Shot Placeholder)",
                        "confidence": "low",
                        "rationale": "Zero-shot placeholder awaiting live VLM inference.",
                        "supporting_case_ids": [],
                    },
                    {
                        "rank": 2,
                        "diagnosis": "Mock Alternative Consideration (Zero-Shot Placeholder)",
                        "confidence": "low",
                        "rationale": "Zero-shot placeholder awaiting live VLM inference.",
                        "supporting_case_ids": [],
                    },
                    {
                        "rank": 3,
                        "diagnosis": "Mock Broad Differential (Zero-Shot Placeholder)",
                        "confidence": "low",
                        "rationale": "Zero-shot placeholder awaiting live VLM inference.",
                        "supporting_case_ids": [],
                    },
                ],
                "caveats": [
                    _MOCK_CAVEAT,
                    "Do not include mock outputs in research benchmark metrics.",
                ],
                "cited_case_ids": [],
            }

        raw_text = (
            json.dumps(payload, indent=2)
            if json_mode
            else f"{payload['summary']} {_MOCK_CAVEAT}"
        )

        prompt_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4) + (len(images) * 64)
        completion_tokens = max(1, len(raw_text) // 4)
        usage = VLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        return raw_text, usage
