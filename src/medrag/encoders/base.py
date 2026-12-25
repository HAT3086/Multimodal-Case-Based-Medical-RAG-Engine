"""Abstract interface and shared utilities for multimodal vision-language encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict

from medrag.data.schemas import ImageRecord


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise float32 L2 normalization (safe against zero vectors; never emits NaNs)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, 1e-12)
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)
    raise ValueError(f"l2_normalize expects a 1D or 2D array, got shape {arr.shape}.")


class EncoderSpec(BaseModel):
    """Immutable metadata descriptor for a registered multimodal encoder."""

    model_config = ConfigDict(frozen=True)

    name: str
    label: str
    model_id: str
    embedding_dim: int
    image_size: int
    max_text_tokens: int
    gated: bool = False
    recommended_text_field: Literal["index_text_full", "index_text_compact"] = "index_text_full"


class BaseMultimodalEncoder(ABC):
    """Shared vision-language embedding space encoder returning L2-normalized float32 vectors."""

    spec: EncoderSpec
    device: str

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def model_id(self) -> str:
        return self.spec.model_id

    @property
    def embedding_dim(self) -> int:
        return self.spec.embedding_dim

    @property
    def image_size(self) -> int:
        return self.spec.image_size

    @property
    def max_text_tokens(self) -> int:
        return self.spec.max_text_tokens

    @property
    def recommended_text_field(self) -> Literal["index_text_full", "index_text_compact"]:
        return self.spec.recommended_text_field

    @abstractmethod
    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Return (N, embedding_dim) float32 L2-normalized image embeddings."""

    @abstractmethod
    def encode_texts(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Return (N, embedding_dim) float32 L2-normalized text embeddings."""

    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Encode a single PIL image into a 1D (embedding_dim,) L2-normalized vector."""
        return self.encode_images([image], batch_size=1)[0]

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a single text string into a 1D (embedding_dim,) L2-normalized vector."""
        return self.encode_texts([text], batch_size=1)[0]

    def select_index_text(self, record: ImageRecord) -> str:
        """Return the encoder-appropriate reference text view for an index-split record.

        Defense-in-depth guard: refuses held-out test records and empty reference text
        so evaluation data can never be accidentally embedded into a vector index.
        """
        if record.split != "index":
            raise ValueError(
                f"Leakage guard: cannot select index text for non-index record "
                f"'{record.image_id}' (split='{record.split}')."
            )
        text = getattr(record, self.recommended_text_field, None)
        if not (text and text.strip()):
            raise ValueError(
                f"Record '{record.image_id}' is missing required text field "
                f"'{self.recommended_text_field}' for encoder '{self.name}'."
            )
        return text

    def info(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing this loaded encoder instance."""
        return {**self.spec.model_dump(), "device": self.device}
