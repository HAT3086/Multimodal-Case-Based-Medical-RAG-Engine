"""Local OpenAI-compatible VLM client (Ollama) tuned for 8 GB VRAM GPUs."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx

from medrag.vlm.base import (
    BaseVLMClient,
    VLMConfigurationError,
    VLMError,
    VLMRateLimitError,
    image_to_data_url,
)
from medrag.vlm.cache import VLMDiskCache
from medrag.vlm.schemas import LabeledImage, VLMUsage

_RETRYABLE_HTTP_STATUS = {429, 502, 503, 504}


def _parse_chat_completion_text(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("text")
        ]
        return "".join(chunks)
    return ""


def _parse_chat_completion_usage(data: dict[str, Any]) -> VLMUsage:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return VLMUsage()
    return VLMUsage(
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        total_tokens=usage.get("total_tokens"),
    )


class LocalOllamaVLMClient(BaseVLMClient):
    """Calls a local OpenAI-compatible VLM server (e.g., Ollama ``qwen2.5vl:3b``)."""

    provider: str = "local"
    is_mock: bool = False

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5vl:3b",
        max_image_side: int | None = 448,
        image_format: Literal["JPEG", "PNG"] = "JPEG",
        jpeg_quality: int = 88,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        base_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 10.0,
        cache: VLMDiskCache | None = None,
        cache_dir: Path | str | None = None,
        cache_enabled: bool = True,
        http_client: httpx.Client | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            model=model,
            cache=cache,
            cache_dir=cache_dir,
            cache_enabled=cache_enabled,
            max_image_side=max_image_side,
        )
        self.base_url = base_url.rstrip("/")
        self.image_format = image_format
        self.jpeg_quality = int(jpeg_quality)
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.base_backoff_seconds = float(base_backoff_seconds)
        self.max_backoff_seconds = float(max_backoff_seconds)
        self._http_client = http_client
        self._sleeper = sleeper

    def _build_messages(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        images: list[LabeledImage],
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        parts: list[dict[str, Any]] = []
        for idx, item in enumerate(images, start=1):
            parts.append({"type": "text", "text": f"[Image {idx}: {item.label}]"})
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_to_data_url(
                            item.image,
                            fmt=self.image_format,
                            jpeg_quality=self.jpeg_quality,
                        )
                    },
                }
            )
        parts.append({"type": "text", "text": user_prompt})
        messages.append({"role": "user", "content": parts})
        return messages

    def _post_chat_completions(self, payload: dict[str, Any]) -> httpx.Response:
        url = f"{self.base_url}/chat/completions"
        if self._http_client is not None:
            return self._http_client.post(url, json=payload, timeout=self.timeout_seconds)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.post(url, json=payload)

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
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                images=images,
            ),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        tried_without_response_format = False
        attempt = 0

        while True:
            try:
                resp = self._post_chat_completions(payload)
            except httpx.ConnectError as exc:
                raise VLMConfigurationError(
                    f"Could not connect to local VLM server at {self.base_url}. "
                    f"Ensure Ollama is running and run `ollama pull {self.model}`."
                ) from exc
            except httpx.TimeoutException as exc:
                if attempt < self.max_retries:
                    delay = min(
                        self.max_backoff_seconds,
                        self.base_backoff_seconds * (2**attempt),
                    )
                    self._sleeper(delay)
                    attempt += 1
                    continue
                raise VLMError(
                    f"Local VLM request timed out after {attempt + 1} attempt(s): {exc}"
                ) from exc

            if (
                resp.status_code == 400
                and "response_format" in payload
                and not tried_without_response_format
            ):
                tried_without_response_format = True
                payload.pop("response_format", None)
                continue

            if resp.status_code in _RETRYABLE_HTTP_STATUS:
                if attempt < self.max_retries:
                    delay = min(
                        self.max_backoff_seconds,
                        self.base_backoff_seconds * (2**attempt),
                    )
                    self._sleeper(delay)
                    attempt += 1
                    continue
                if resp.status_code == 429:
                    raise VLMRateLimitError(
                        f"Local VLM rate limit (HTTP 429) after {attempt + 1} attempt(s)."
                    )
                raise VLMError(
                    f"Local VLM server returned HTTP {resp.status_code} after "
                    f"{attempt + 1} attempt(s): {resp.text[:300]}"
                )

            if resp.status_code >= 400:
                raise VLMError(
                    f"Local VLM server returned HTTP {resp.status_code}: {resp.text[:300]}"
                )

            try:
                data = resp.json()
            except ValueError as exc:
                raise VLMError(f"Local VLM server returned invalid JSON: {exc}") from exc

            return _parse_chat_completion_text(data), _parse_chat_completion_usage(data)

    def is_available(self, timeout: float = 1.0) -> bool:
        url = f"{self.base_url}/models"
        try:
            if self._http_client is not None:
                resp = self._http_client.get(url, timeout=timeout)
            else:
                resp = httpx.get(url, timeout=timeout)
            return resp.status_code == 200
        except Exception:
            return False

    def info(self) -> dict[str, Any]:
        return {
            **super().info(),
            "base_url": self.base_url,
            "timeout_seconds": self.timeout_seconds,
            "image_format": self.image_format,
        }
