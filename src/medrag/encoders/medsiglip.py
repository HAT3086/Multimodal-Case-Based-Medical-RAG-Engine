"""MedSigLIP-448 multimodal encoder (google/medsiglip-448, 1152-dim, gated on Hugging Face)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from PIL import Image

from medrag.encoders.base import BaseMultimodalEncoder, l2_normalize
from medrag.encoders.registry import get_encoder_spec

DEFAULT_MEDSIGLIP_MODEL_ID = "google/medsiglip-448"


class MedSigLIPAccessError(RuntimeError):
    """Raised when google/medsiglip-448 cannot be accessed due to missing or unauthorized HF_TOKEN."""


def _missing_token_message(model_id: str) -> str:
    return (
        f"MedSigLIP ('{model_id}') is gated on Hugging Face.\n"
        "To enable it:\n"
        f"  1. Accept the Health AI Developer Foundations license at https://huggingface.co/{model_id}\n"
        "  2. Create a free read-only token at https://huggingface.co/settings/tokens\n"
        "  3. Set HF_TOKEN=<your_token> in .env (gitignored) and retry."
    )


def _extract_tensor(out: Any) -> torch.Tensor:
    """Safely extract feature tensor across transformers versions."""
    if isinstance(out, torch.Tensor):
        return out
    pooler = getattr(out, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler
    raise TypeError(f"Unexpected feature output type from MedSigLIP model: {type(out)!r}")


class MedSigLIPEncoder(BaseMultimodalEncoder):
    """Encodes medical images (448px) and compact clinical text (64 tokens) into a 1152-dim space."""

    def __init__(
        self,
        model_id: str = DEFAULT_MEDSIGLIP_MODEL_ID,
        hf_token: str | None = None,
        device: str | None = None,
    ) -> None:
        base_spec = get_encoder_spec("medsiglip")
        self.spec = base_spec if model_id == base_spec.model_id else base_spec.model_copy(update={"model_id": model_id})
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        token = (hf_token or "").strip()
        if not token:
            raise MedSigLIPAccessError(_missing_token_message(model_id))

        from transformers import AutoModel, AutoProcessor

        dtype = (
            torch.bfloat16
            if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device.startswith("cuda") else torch.float32)
        )

        try:
            self._processor = AutoProcessor.from_pretrained(model_id, token=token)
            try:
                model = AutoModel.from_pretrained(model_id, token=token, dtype=dtype)
            except TypeError:
                model = AutoModel.from_pretrained(model_id, token=token, torch_dtype=dtype)
            self._model = model.to(self.device)
            self._model.eval()
            self._model.requires_grad_(False)
        except Exception as exc:
            msg = str(exc)
            if any(k in msg.lower() for k in ("401", "403", "gated", "unauthorized", "access", "credentials")):
                raise MedSigLIPAccessError(
                    f"Access denied for '{model_id}'. Ensure your HF_TOKEN is valid and you accepted "
                    f"the license at https://huggingface.co/{model_id}.\nOriginal error: {msg}"
                ) from exc
            raise

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 16) -> np.ndarray:
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        feats: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(images), batch_size):
                rgb = [img.convert("RGB") for img in images[i : i + batch_size]]
                inputs = self._processor(images=rgb, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(self.device, dtype=self._model.dtype)
                raw = self._model.get_image_features(pixel_values=pixel_values)
                feats.append(_extract_tensor(raw).float().cpu().numpy())

        return l2_normalize(np.vstack(feats))

    def encode_texts(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        feats: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch_txt = [t.strip() if (t and t.strip()) else "medical scan" for t in texts[i : i + batch_size]]
                inputs = self._processor(
                    text=batch_txt,
                    padding="max_length",
                    max_length=self.max_text_tokens,
                    truncation=True,
                    return_tensors="pt",
                )
                kwargs: dict[str, torch.Tensor] = {"input_ids": inputs["input_ids"].to(self.device)}
                attn_mask = inputs.get("attention_mask")
                if attn_mask is not None:
                    kwargs["attention_mask"] = attn_mask.to(self.device)
                raw = self._model.get_text_features(**kwargs)
                feats.append(_extract_tensor(raw).float().cpu().numpy())

        return l2_normalize(np.vstack(feats))
