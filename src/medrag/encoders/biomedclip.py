"""BiomedCLIP multimodal encoder (OpenCLIP ViT-B/16 + PubMedBERT-256, 512-dim, ungated)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image

from medrag.encoders.base import BaseMultimodalEncoder, l2_normalize
from medrag.encoders.registry import get_encoder_spec

DEFAULT_BIOMEDCLIP_MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


class BiomedCLIPEncoder(BaseMultimodalEncoder):
    """Encodes medical images (224px) and clinical text (256 tokens) into a shared 512-dim space."""

    def __init__(
        self,
        model_id: str = DEFAULT_BIOMEDCLIP_MODEL_ID,
        device: str | None = None,
    ) -> None:
        import open_clip

        base_spec = get_encoder_spec("biomedclip")
        self.spec = base_spec if model_id == base_spec.model_id else base_spec.model_copy(update={"model_id": model_id})
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._model, self._preprocess = open_clip.create_model_from_pretrained(model_id)
        self._model = self._model.to(self.device)
        self._model.eval()
        self._model.requires_grad_(False)
        self._tokenizer = open_clip.get_tokenizer(model_id)

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        feats: list[np.ndarray] = []
        use_amp = self.device.startswith("cuda")
        with torch.inference_mode():
            for i in range(0, len(images), batch_size):
                # Always convert to RGB to handle the 288 RGBA PNGs in MedPix 2.0 and grayscale scans
                batch = [self._preprocess(img.convert("RGB")) for img in images[i : i + batch_size]]
                tensor = torch.stack(batch, dim=0).to(self.device, non_blocking=True)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out = self._model.encode_image(tensor)
                else:
                    out = self._model.encode_image(tensor)
                feats.append(out.float().cpu().numpy())

        return l2_normalize(np.vstack(feats))

    def encode_texts(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        feats: list[np.ndarray] = []
        use_amp = self.device.startswith("cuda")
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch_txt = [t.strip() if (t and t.strip()) else "medical scan" for t in texts[i : i + batch_size]]
                tokens = self._tokenizer(batch_txt, context_length=self.max_text_tokens).to(self.device)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out = self._model.encode_text(tokens)
                else:
                    out = self._model.encode_text(tokens)
                feats.append(out.float().cpu().numpy())

        return l2_normalize(np.vstack(feats))
