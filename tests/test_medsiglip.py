"""Fast offline unit tests for MedSigLIPEncoder (gated access, batching, 64-tok compact view)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from medrag.config import Settings
from medrag.data.schemas import ImageRecord
from medrag.encoders import MedSigLIPAccessError, MedSigLIPEncoder, clear_encoder_cache, get_encoder


class _FakeSigLIPModel(torch.nn.Module):
    def __init__(self, dim: int = 1152) -> None:
        super().__init__()
        self.dim = dim
        self.dtype = torch.float32
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))

    def to(self, device):
        return super().to(device)

    def get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b = pixel_values.shape[0]
        base = pixel_values.mean(dim=(2, 3))
        out = torch.zeros((b, self.dim), dtype=torch.float32, device=pixel_values.device)
        out[:, :3] = base + 0.1
        return out

    def get_text_features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        b = input_ids.shape[0]
        out = torch.zeros((b, self.dim), dtype=torch.float32, device=input_ids.device)
        out[:, 0] = input_ids.float().sum(dim=1) + 1.0
        out[:, 1] = 0.25
        return out


@pytest.fixture
def fake_transformers(monkeypatch):
    recorded: dict = {"seen_modes": [], "text_kwargs": [], "texts": []}

    class _FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str, token: str | None = None):
            recorded["processor_model_id"] = model_id
            recorded["token_received"] = bool(token)
            return cls()

        def __call__(self, images=None, text=None, **kwargs):
            if images is not None:
                for img in images:
                    recorded["seen_modes"].append(img.mode)
                arr = np.stack(
                    [np.asarray(im.resize((448, 448)), dtype=np.float32) / 255.0 for im in images],
                    axis=0,
                )
                return {"pixel_values": torch.from_numpy(arr).permute(0, 3, 1, 2)}
            if text is not None:
                recorded["text_kwargs"].append(dict(kwargs))
                recorded["texts"].extend(text)
                ids = torch.tensor([[len(t)] for t in text], dtype=torch.long)
                mask = torch.ones_like(ids)
                return {"input_ids": ids, "attention_mask": mask}
            return {}

    class _FakeModel:
        @classmethod
        def from_pretrained(cls, model_id: str, token: str | None = None, **kwargs):
            recorded["model_id"] = model_id
            return _FakeSigLIPModel(dim=1152)

    import transformers

    monkeypatch.setattr(transformers, "AutoProcessor", _FakeProcessor)
    monkeypatch.setattr(transformers, "AutoModel", _FakeModel)
    return recorded


def test_missing_or_blank_token_raises_access_error():
    with pytest.raises(MedSigLIPAccessError, match="https://huggingface.co/google/medsiglip-448"):
        MedSigLIPEncoder(hf_token=None, device="cpu")

    with pytest.raises(MedSigLIPAccessError, match="https://huggingface.co/google/medsiglip-448"):
        MedSigLIPEncoder(hf_token="   ", device="cpu")


def test_gated_403_error_wrapped_with_guidance(monkeypatch):
    class _DeniedProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str, token: str | None = None):
            raise RuntimeError("403 Client Error: Cannot access gated repo")

    import transformers

    monkeypatch.setattr(transformers, "AutoProcessor", _DeniedProcessor)
    with pytest.raises(MedSigLIPAccessError, match="Access denied"):
        MedSigLIPEncoder(hf_token="hf_dummy_test", device="cpu")


def test_medsiglip_images_texts_compact_selection_and_registry(fake_transformers):
    enc = MedSigLIPEncoder(hf_token="hf_dummy_test", device="cpu")
    assert enc.name == "medsiglip"
    assert enc.embedding_dim == 1152
    assert enc.image_size == 448
    assert enc.max_text_tokens == 64
    assert enc.recommended_text_field == "index_text_compact"
    assert not any(p.requires_grad for p in enc._model.parameters())

    assert enc.encode_images([]).shape == (0, 1152)
    assert enc.encode_texts([]).shape == (0, 1152)

    imgs = [
        Image.new("RGB", (64, 64), (200, 10, 10)),
        Image.new("RGBA", (64, 64), (10, 200, 10, 255)),
        Image.new("L", (64, 64), 128),
        Image.new("RGB", (32, 32), (10, 10, 200)),
        Image.new("RGBA", (48, 48), (120, 120, 120, 128)),
    ]
    ivecs = enc.encode_images(imgs, batch_size=2)
    assert ivecs.shape == (5, 1152) and ivecs.dtype == np.float32
    assert np.all(np.isfinite(ivecs))
    assert np.allclose(np.linalg.norm(ivecs, axis=1), 1.0, atol=1e-5)
    assert fake_transformers["seen_modes"] == ["RGB"] * 5

    tvecs = enc.encode_texts(["brain MRI", "", "   ", "chest CT", "renal mass"], batch_size=2)
    assert tvecs.shape == (5, 1152) and tvecs.dtype == np.float32
    assert np.all(np.isfinite(tvecs))
    assert np.allclose(np.linalg.norm(tvecs, axis=1), 1.0, atol=1e-5)
    assert fake_transformers["texts"] == ["brain MRI", "medical scan", "medical scan", "chest CT", "renal mass"]
    for kw in fake_transformers["text_kwargs"]:
        assert kw["padding"] == "max_length"
        assert kw["max_length"] == 64
        assert kw["truncation"] is True

    # Compact view selection + test-split refusal
    idx_rec = ImageRecord(
        image_id="MPX1_1", image_filename="MPX1_1.png", case_id="MPX1", split="index",
        modality="MR", location_category="Head", location="Brain and Neuro",
        query_text_clinical="45-year-old female.",
        index_text_full="Full long clinical description.",
        index_text_compact="MR Brain. Diagnosis: Meningioma.",
    )
    tst_rec = ImageRecord(
        image_id="MPX2_1", image_filename="MPX2_1.png", case_id="MPX2", split="test",
        modality="CT", location_category="Thorax", location="Chest, Pulmonary",
        query_text_clinical="60-year-old male.",
    )
    assert enc.select_index_text(idx_rec) == "MR Brain. Diagnosis: Meningioma."
    with pytest.raises(ValueError, match="Leakage guard"):
        enc.select_index_text(tst_rec)

    # Registry singleton resolution
    clear_encoder_cache()
    try:
        cfg = Settings(qdrant_mode="memory", HF_TOKEN="hf_dummy_test")
        e1 = get_encoder("medsiglip", settings=cfg)
        e2 = get_encoder("medsiglip", settings=cfg)
        assert isinstance(e1, MedSigLIPEncoder)
        assert e1 is e2
    finally:
        clear_encoder_cache()
