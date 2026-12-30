"""Deterministic SHA-256 disk cache for VLM responses."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import ValidationError

from medrag.vlm.schemas import LabeledImage, VLMResponse

CACHE_SCHEMA_VERSION = "v1"


def hash_pil_image(image: Image.Image) -> str:
    """Compute a format- and metadata-independent SHA-256 hash of RGB pixel data."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    header = f"{rgb.width}x{rgb.height}:RGB:".encode("ascii")
    hasher = hashlib.sha256()
    hasher.update(header)
    hasher.update(rgb.tobytes())
    return hasher.hexdigest()


def compute_cache_key(
    *,
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    images: Sequence[LabeledImage],
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    cache_version: str = CACHE_SCHEMA_VERSION,
) -> str:
    """Compute a canonical SHA-256 cache key over all VLM call inputs."""
    payload = {
        "cache_version": cache_version,
        "provider": provider,
        "model": model,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "temperature": round(float(temperature), 6),
        "max_tokens": int(max_tokens),
        "json_mode": bool(json_mode),
        "images": [
            {"label": item.label, "sha256": hash_pil_image(item.image)}
            for item in images
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class VLMDiskCache:
    """Thread-safe, sharded JSON disk cache with atomic writes."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> VLMResponse | None:
        path = self._entry_path(key)
        if not path.is_file():
            with self._lock:
                self.misses += 1
            return None
        try:
            raw = path.read_text(encoding="utf-8")
            response = VLMResponse.model_validate_json(raw)
        except (OSError, ValueError, ValidationError):
            with self._lock:
                self.misses += 1
            return None
        with self._lock:
            self.hits += 1
        return response.model_copy(update={"cached": True, "cache_key": key})

    def set(self, key: str, response: VLMResponse) -> Path:
        target = self._entry_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        persisted = response.model_copy(update={"cached": False, "cache_key": key})
        tmp_path = target.parent / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp_path.write_text(persisted.model_dump_json(indent=2), encoding="utf-8")
            os.replace(tmp_path, target)
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise
        return target

    def delete(self, key: str) -> bool:
        target = self._entry_path(key)
        if target.is_file():
            target.unlink()
            return True
        return False

    def clear(self) -> int:
        removed = 0
        if not self.cache_dir.exists():
            return 0
        for json_file in self.cache_dir.rglob("*.json"):
            try:
                json_file.unlink()
                removed += 1
            except OSError:
                continue
        return removed

    def stats(self) -> dict[str, Any]:
        entries = 0
        size_bytes = 0
        if self.cache_dir.exists():
            for json_file in self.cache_dir.rglob("*.json"):
                try:
                    size_bytes += json_file.stat().st_size
                    entries += 1
                except OSError:
                    continue
        with self._lock:
            hits = self.hits
            misses = self.misses
        return {
            "cache_dir": str(self.cache_dir),
            "entries": entries,
            "size_bytes": size_bytes,
            "hits": hits,
            "misses": misses,
        }
