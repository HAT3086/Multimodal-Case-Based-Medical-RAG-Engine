"""Centralized application configuration with Qdrant server + local fallback resolution."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import httpx
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Canonical project paths
    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw" / "medpix2"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    cache_dir: Path = PROJECT_ROOT / "data" / "cache" / "vlm"
    eval_results_dir: Path = PROJECT_ROOT / "eval" / "results"

    # Qdrant (server + automatic local disk fallback)
    qdrant_mode: Literal["auto", "server", "local", "memory"] = "auto"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_local_path: Path = PROJECT_ROOT / "data" / "qdrant_local"

    # Multimodal encoders
    default_encoder: Literal["biomedclip", "medsiglip"] = "biomedclip"
    hf_token: str | None = Field(default=None, alias="HF_TOKEN")
    biomedclip_model_id: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    medsiglip_model_id: str = "google/medsiglip-448"

    # VLM backend
    vlm_provider: Literal["auto", "gemini", "local", "mock"] = "auto"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_rpm: int = 10
    local_vlm_base_url: str = "http://localhost:11434/v1"
    local_vlm_model: str = "qwen2.5vl:3b"

    # FastAPI server
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def images_dir(self) -> Path:
        return self.raw_data_dir / "images"

    @property
    def cases_path(self) -> Path:
        return self.processed_data_dir / "cases.jsonl"

    @property
    def images_jsonl_path(self) -> Path:
        return self.processed_data_dir / "images.jsonl"

    @property
    def splits_path(self) -> Path:
        return self.processed_data_dir / "splits.json"

    @property
    def stats_path(self) -> Path:
        return self.processed_data_dir / "dataset_stats.json"

    @property
    def bm25_vocab_path(self) -> Path:
        return self.processed_data_dir / "bm25_vocab.json"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def collection_name(self, encoder: str) -> str:
        return f"medpix_{encoder.lower().strip()}"

    def resolve_path(self, p: Path) -> Path:
        return p if p.is_absolute() else (self.project_root / p)

    def effective_qdrant_local_path(self) -> Path:
        return self.resolve_path(self.qdrant_local_path)

    def ensure_dirs(self) -> None:
        for directory in (
            self.processed_data_dir,
            self.cache_dir,
            self.eval_results_dir,
            self.eval_results_dir / "figures",
            self.effective_qdrant_local_path(),
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def resolve_qdrant_strategy(self, timeout: float = 1.5) -> tuple[Literal["server", "local", "memory"], str]:
        """Resolve active Qdrant connection mode without opening a client lock.

        - ``memory`` -> ephemeral in-memory store (tests)
        - ``server`` -> requires reachable QDRANT_URL
        - ``local``  -> persistent disk store at QDRANT_LOCAL_PATH
        - ``auto``   -> tries QDRANT_URL health endpoint, falls back to local disk store
        """
        if self.qdrant_mode == "memory":
            return "memory", ":memory:"

        if self.qdrant_mode in {"auto", "server"}:
            headers = {"api-key": self.qdrant_api_key} if self.qdrant_api_key else {}
            try:
                resp = httpx.get(
                    f"{self.qdrant_url.rstrip('/')}/collections",
                    headers=headers,
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    return "server", self.qdrant_url
            except Exception:
                pass
            if self.qdrant_mode == "server":
                raise ConnectionError(
                    f"QDRANT_MODE=server but Qdrant is not reachable at {self.qdrant_url}. "
                    "Start Docker Desktop and run `docker compose up -d`, or switch QDRANT_MODE=auto."
                )

        return "local", str(self.effective_qdrant_local_path())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
