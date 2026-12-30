"""Google AI Studio Gemini VLM client with sliding-window RPM limiting and backoff."""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from medrag.vlm.base import (
    BaseVLMClient,
    VLMConfigurationError,
    VLMError,
    VLMRateLimitError,
    image_to_bytes,
)
from medrag.vlm.cache import VLMDiskCache
from medrag.vlm.schemas import LabeledImage, VLMUsage

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_AUTH_STATUS_CODES = {401, 403}


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter (e.g., requests per minute)."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_requests = int(max_requests)
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._sleeper = sleeper
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Block until a request slot is available; return total seconds waited."""
        if self.max_requests <= 0:
            return 0.0

        total_waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                cutoff = now - self.window_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()

                if len(self._timestamps) < self.max_requests:
                    self._timestamps.append(now)
                    return total_waited

                wait_seconds = max((self._timestamps[0] + self.window_seconds) - now, 0.001)

            self._sleeper(wait_seconds)
            total_waited += wait_seconds


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _is_rate_limit_error(exc: Exception) -> bool:
    code = _extract_status_code(exc)
    if code == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "resource_exhausted" in msg or "rate limit" in msg


def _is_auth_error(exc: Exception) -> bool:
    code = _extract_status_code(exc)
    if code in _AUTH_STATUS_CODES:
        return True
    msg = str(exc).lower()
    return "unauthenticated" in msg or "api key not valid" in msg or "permission_denied" in msg


def _is_retryable_error(exc: Exception) -> bool:
    code = _extract_status_code(exc)
    if code in _RETRYABLE_STATUS_CODES:
        return True
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    return "resource_exhausted" in msg or "unavailable" in msg or "overloaded" in msg


def _extract_response_text(response: Any) -> str:
    try:
        text = getattr(response, "text", None)
        if isinstance(text, str) and text:
            return text
    except Exception:
        pass

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        chunks = [
            str(getattr(part, "text", ""))
            for part in parts
            if getattr(part, "text", None)
        ]
        if chunks:
            return "".join(chunks)
    return ""


def _extract_usage(response: Any) -> VLMUsage:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return VLMUsage()
    return VLMUsage(
        prompt_tokens=getattr(meta, "prompt_token_count", None),
        completion_tokens=getattr(meta, "candidates_token_count", None),
        total_tokens=getattr(meta, "total_token_count", None),
    )


class GeminiVLMClient(BaseVLMClient):
    """Gemini VLM backend using the official ``google-genai`` SDK (AI Studio Free Tier)."""

    provider: str = "gemini"
    is_mock: bool = False

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        rpm: int = 10,
        max_retries: int = 4,
        base_backoff_seconds: float = 1.5,
        max_backoff_seconds: float = 30.0,
        max_image_side: int | None = 1024,
        thinking_budget: int | None = None,
        cache: VLMDiskCache | None = None,
        cache_dir: Path | str | None = None,
        cache_enabled: bool = True,
        client: Any | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[], float] | None = None,
    ) -> None:
        super().__init__(
            model=model,
            cache=cache,
            cache_dir=cache_dir,
            cache_enabled=cache_enabled,
            max_image_side=max_image_side,
        )
        cleaned_key = (api_key or "").strip()
        if not cleaned_key and client is None:
            raise VLMConfigurationError(
                "GEMINI_API_KEY is empty. Get a free key at https://aistudio.google.com/apikey."
            )
        self._api_key = cleaned_key
        self._client = client
        self._client_lock = threading.Lock()
        self.rpm = int(rpm)
        self.max_retries = int(max_retries)
        self.base_backoff_seconds = float(base_backoff_seconds)
        self.max_backoff_seconds = float(max_backoff_seconds)
        self.thinking_budget = thinking_budget
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter(max_requests=self.rpm)
        self._sleeper = sleeper
        self._jitter_fn = jitter_fn or (lambda: random.uniform(0.0, 0.25))

    def __repr__(self) -> str:
        return f"GeminiVLMClient(model={self.model!r}, rpm={self.rpm!r}, max_retries={self.max_retries!r})"

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is None:
                from google import genai

                self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _build_contents(self, user_prompt: str, images: list[LabeledImage]) -> list[Any]:
        from google.genai import types

        contents: list[Any] = []
        for idx, item in enumerate(images, start=1):
            contents.append(f"[Image {idx}: {item.label}]")
            contents.append(
                types.Part.from_bytes(
                    data=image_to_bytes(item.image, fmt="PNG"),
                    mime_type="image/png",
                )
            )
        contents.append(user_prompt)
        return contents

    def _build_config(
        self,
        *,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> Any:
        from google.genai import types

        kwargs: dict[str, Any] = {
            "system_instruction": system_prompt or None,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_mime_type"] = "application/json"
        if self.thinking_budget is not None:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self.thinking_budget
            )
        return types.GenerateContentConfig(**kwargs)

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
        client = self._get_client()
        contents = self._build_contents(user_prompt, images)
        config = self._build_config(
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self.rate_limiter.acquire()
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                raw_text = _extract_response_text(response)
                usage = _extract_usage(response)
                return raw_text, usage
            except Exception as exc:
                last_exc = exc
                if _is_auth_error(exc):
                    raise VLMConfigurationError(
                        f"Gemini authentication failed ({type(exc).__name__}): check GEMINI_API_KEY."
                    ) from exc

                if _is_retryable_error(exc) and attempt < self.max_retries:
                    delay = min(
                        self.max_backoff_seconds,
                        self.base_backoff_seconds * (2**attempt),
                    ) + float(self._jitter_fn())
                    self._sleeper(delay)
                    continue

                if _is_rate_limit_error(exc):
                    raise VLMRateLimitError(
                        f"Gemini rate limit exceeded after {attempt + 1} attempt(s): {exc}"
                    ) from exc

                raise VLMError(
                    f"Gemini generation failed ({type(exc).__name__}): {exc}"
                ) from exc

        raise VLMError(f"Gemini generation failed: {last_exc}")

    def is_available(self) -> bool:
        return bool(self._api_key or self._client is not None)

    def info(self) -> dict[str, Any]:
        return {
            **super().info(),
            "rpm": self.rpm,
            "max_retries": self.max_retries,
            "thinking_budget": self.thinking_budget,
        }
