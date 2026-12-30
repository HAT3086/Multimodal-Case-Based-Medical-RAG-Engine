"""Provider-agnostic VLM client abstraction and image preprocessing helpers."""

from __future__ import annotations

import base64
import io
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from medrag.vlm.cache import VLMDiskCache, compute_cache_key
from medrag.vlm.schemas import (
    ClinicalSynthesis,
    LabeledImage,
    VLMResponse,
    VLMUsage,
    extract_json_object,
    parse_clinical_synthesis,
)


class VLMError(RuntimeError):
    """Base exception for VLM backend errors."""


class VLMConfigurationError(VLMError):
    """Raised when a VLM provider is misconfigured or unavailable."""


class VLMRateLimitError(VLMError):
    """Raised when a VLM provider rejects a request due to rate limits."""


def prepare_image(image: Image.Image, max_side: int | None = None) -> Image.Image:
    """Convert to RGB and optionally downscale preserving aspect ratio (never upscales)."""
    if max_side is not None and max_side <= 0:
        raise ValueError(f"max_side must be a positive integer, got {max_side}.")

    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if max_side is None:
        return rgb

    width, height = rgb.size
    longest = max(width, height)
    if longest <= max_side:
        return rgb

    scale = max_side / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return rgb.resize(new_size, Image.Resampling.LANCZOS)


def normalize_labeled_images(
    images: Sequence[Image.Image | LabeledImage] | None,
    max_side: int | None = None,
) -> list[LabeledImage]:
    """Normalize raw PIL or LabeledImage inputs into RGB-prepared LabeledImage objects."""
    if not images:
        return []
    prepared: list[LabeledImage] = []
    for idx, item in enumerate(images):
        if isinstance(item, LabeledImage):
            prepared.append(
                LabeledImage(
                    image=prepare_image(item.image, max_side=max_side),
                    label=item.label or f"image_{idx}",
                )
            )
        else:
            prepared.append(
                LabeledImage(
                    image=prepare_image(item, max_side=max_side),
                    label=f"image_{idx}",
                )
            )
    return prepared


def image_to_bytes(
    image: Image.Image,
    fmt: Literal["PNG", "JPEG"] = "PNG",
    jpeg_quality: int = 90,
) -> bytes:
    """Encode a PIL image to PNG or JPEG bytes (converts to RGB first)."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    buffer = io.BytesIO()
    if fmt == "JPEG":
        rgb.save(buffer, format="JPEG", quality=jpeg_quality)
    else:
        rgb.save(buffer, format="PNG")
    return buffer.getvalue()


def image_to_data_url(
    image: Image.Image,
    fmt: Literal["PNG", "JPEG"] = "JPEG",
    jpeg_quality: int = 90,
) -> str:
    """Encode a PIL image as a base64 data URL suitable for OpenAI-compatible VLM APIs."""
    raw = image_to_bytes(image, fmt=fmt, jpeg_quality=jpeg_quality)
    encoded = base64.b64encode(raw).decode("ascii")
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64,{encoded}"


class BaseVLMClient(ABC):
    """Abstract base class for vision-language synthesis clients with SHA-256 disk caching."""

    provider: str = "base"
    is_mock: bool = False

    def __init__(
        self,
        *,
        model: str,
        cache: VLMDiskCache | None = None,
        cache_dir: Path | str | None = None,
        cache_enabled: bool = True,
        max_image_side: int | None = None,
    ) -> None:
        self.model = model
        self.cache_enabled = cache_enabled
        self.max_image_side = max_image_side
        if cache is not None:
            self.cache: VLMDiskCache | None = cache
        elif cache_dir is not None:
            self.cache = VLMDiskCache(cache_dir)
        else:
            self.cache = None

    @abstractmethod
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
        """Execute one live provider call and return ``(raw_text, usage)``."""

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        images: Sequence[Image.Image | LabeledImage] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = True,
        use_cache: bool | None = None,
    ) -> VLMResponse:
        prepared_images = normalize_labeled_images(images, max_side=self.max_image_side)
        cache_key = compute_cache_key(
            provider=self.provider,
            model=self.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images=prepared_images,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

        should_use_cache = self.cache_enabled if use_cache is None else use_cache
        active_cache = self.cache if (self.cache is not None and should_use_cache) else None

        if active_cache is not None:
            cached_resp = active_cache.get(cache_key)
            if cached_resp is not None:
                return cached_resp

        t_start = time.perf_counter()
        raw_text, usage = self._generate_uncached(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images=prepared_images,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        parsed_json = extract_json_object(raw_text) if json_mode else None

        response = VLMResponse(
            provider=self.provider,
            model=self.model,
            is_mock=self.is_mock,
            raw_text=raw_text,
            parsed_json=parsed_json,
            usage=usage,
            latency_ms=round(elapsed_ms, 2),
            cached=False,
            cache_key=cache_key,
        )

        if active_cache is not None:
            active_cache.set(cache_key, response)

        return response

    def synthesize(
        self,
        *,
        mode: Literal["rag", "zero_shot"],
        system_prompt: str,
        user_prompt: str,
        images: Sequence[Image.Image | LabeledImage] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        use_cache: bool | None = None,
    ) -> ClinicalSynthesis:
        response = self.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images=images,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            use_cache=use_cache,
        )
        return parse_clinical_synthesis(response, mode=mode)

    def is_available(self) -> bool:
        return True

    def info(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "is_mock": self.is_mock,
            "max_image_side": self.max_image_side,
            "cache_enabled": self.cache_enabled,
            "cache_dir": str(self.cache.cache_dir) if self.cache is not None else None,
        }
