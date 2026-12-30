"""Factory and non-secret status helpers for selecting the active VLM provider."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import httpx

from medrag.config import Settings, get_settings
from medrag.vlm.base import BaseVLMClient, VLMConfigurationError
from medrag.vlm.mock_client import MockVLMClient


def is_gemini_configured(settings: Settings) -> bool:
    """Return True if a non-empty Gemini API key is configured."""
    return bool((settings.gemini_api_key or "").strip())


def is_local_vlm_reachable(settings: Settings, timeout: float = 1.0) -> bool:
    """Probe the OpenAI-compatible local VLM server (e.g., Ollama) ``/models`` endpoint."""
    base_url = settings.local_vlm_base_url.rstrip("/")
    try:
        resp = httpx.get(f"{base_url}/models", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def resolve_vlm_provider(
    settings: Settings | None = None,
    *,
    provider_override: str | None = None,
    probe_local: bool = True,
) -> Literal["gemini", "local", "mock"]:
    """Resolve the active VLM provider name from settings and optional override."""
    cfg = settings or get_settings()
    requested = (provider_override or cfg.vlm_provider or "auto").strip().lower()

    if requested == "mock":
        return "mock"
    if requested == "gemini":
        if not is_gemini_configured(cfg):
            raise VLMConfigurationError(
                "VLM provider 'gemini' requires GEMINI_API_KEY in `.env` "
                "(free key from https://aistudio.google.com/apikey)."
            )
        return "gemini"
    if requested == "local":
        return "local"
    if requested == "auto":
        if is_gemini_configured(cfg):
            return "gemini"
        if probe_local and is_local_vlm_reachable(cfg):
            return "local"
        return "mock"

    raise VLMConfigurationError(
        f"Unknown VLM provider '{requested}'. Expected one of: auto, gemini, local, mock."
    )


def create_vlm_client(
    settings: Settings | None = None,
    *,
    provider: str | None = None,
    cache_dir: Path | str | None = None,
    cache_enabled: bool = True,
    probe_local: bool = True,
) -> BaseVLMClient:
    """Instantiate the resolved VLM client with disk caching."""
    cfg = settings or get_settings()
    resolved = resolve_vlm_provider(cfg, provider_override=provider, probe_local=probe_local)
    effective_cache_dir = Path(cache_dir) if cache_dir is not None else cfg.cache_dir

    if resolved == "mock":
        return MockVLMClient(
            cache_dir=effective_cache_dir,
            cache_enabled=cache_enabled,
        )

    if resolved == "gemini":
        from medrag.vlm.gemini_client import GeminiVLMClient

        return GeminiVLMClient(
            api_key=cfg.gemini_api_key or "",
            model=cfg.gemini_model,
            rpm=cfg.gemini_rpm,
            cache_dir=effective_cache_dir,
            cache_enabled=cache_enabled,
        )

    if resolved == "local":
        from medrag.vlm.local_client import LocalOllamaVLMClient

        return LocalOllamaVLMClient(
            base_url=cfg.local_vlm_base_url,
            model=cfg.local_vlm_model,
            cache_dir=effective_cache_dir,
            cache_enabled=cache_enabled,
        )

    raise VLMConfigurationError(f"Unsupported resolved VLM provider '{resolved}'.")


def vlm_status(
    settings: Settings | None = None,
    *,
    probe_local: bool = False,
) -> dict[str, Any]:
    """Return non-secret VLM configuration status (never exposes API keys)."""
    cfg = settings or get_settings()
    gemini_ready = is_gemini_configured(cfg)
    local_reachable: bool | None = is_local_vlm_reachable(cfg) if probe_local else None
    try:
        resolved = resolve_vlm_provider(cfg, probe_local=probe_local)
    except VLMConfigurationError:
        resolved = "mock"

    return {
        "configured_provider": cfg.vlm_provider,
        "resolved_provider": resolved,
        "gemini_configured": gemini_ready,
        "gemini_model": cfg.gemini_model,
        "local_vlm_base_url": cfg.local_vlm_base_url,
        "local_vlm_model": cfg.local_vlm_model,
        "local_vlm_reachable": local_reachable,
        "is_mock": resolved == "mock",
        "cache_dir": str(cfg.cache_dir),
    }
