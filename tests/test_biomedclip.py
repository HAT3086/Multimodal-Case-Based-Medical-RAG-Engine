"""Fast offline unit tests for BiomedCLIPEncoder using lightweight open_clip fakes."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch
from PIL import Image

from medrag.config import Settings
from medrag.encoders import BiomedCLIPEncoder, clear_encoder_cache, get_encoder


class _FakeModel(torch.nn.Module):
    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.dim = dim
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        # Mean pixel values projected deterministically into dim
        b = x.shape[0]
        base = x.mean(dim=(2, 3))  # (B, 3)
        out = torch.zeros((b, self.dim), dtype=torch.float32, device=x.device)
        out[:, :3] = base + 0.1
        return out

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        out = torch.zeros((b, self.dim), dtype=torch.float32, device=tokens.device)
        out[:, 0] = tokens.float().sum(dim=1) + 1.0
        out[:, 1] = 0.5
        return out


@pytest.fixture
def fake_open_clip(monkeypatch):
    recorded: dict = {"seen_modes": [], "context_lengths": [], "texts": []}

    def fake_preprocess(img: Image.Image) -> torch.Tensor:
        recorded["seen_modes"].append(img.mode)
        arr = np.asarray(img.resize((224, 224)), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def fake_create(model_id: str):
        recorded["model_id"] = model_id
        return _FakeModel(dim=512), fake_preprocess

    def fake_get_tokenizer(model_id: str):
        def _tokenize(texts: list[str], context_length: int = 77) -> torch.Tensor:
            recorded["context_lengths"].append(context_length)
            recorded["texts"].extend(texts)
            rows = [[float(len(t))] for t in texts]
            return torch.tensor(rows, dtype=torch.long)

        return _tokenize

    fake_mod = types.SimpleNamespace(
        create_model_from_pretrained=fake_create,
        get_tokenizer=fake_get_tokenizer,
    )
    monkeypatch.setitem(__import__("sys").modules, "open_clip", fake_mod)
    return recorded


def test_biomedclip_image_modes_empty_and_batching(fake_open_clip):
    enc = BiomedCLIPEncoder(device="cpu")
    assert enc.name == "biomedclip"
    assert enc.embedding_dim == 512
    assert enc.image_size == 224
    assert enc.max_text_tokens == 256
    assert not any(p.requires_grad for p in enc._model.parameters())

    # Empty input
    assert enc.encode_images([]).shape == (0, 512)
    assert enc.encode_images([]).dtype == np.float32

    # RGB, RGBA, and grayscale (L) must all convert cleanly to RGB
    imgs = [
        Image.new("RGB", (64, 64), (200, 10, 10)),
        Image.new("RGBA", (64, 64), (10, 200, 10, 255)),
        Image.new("L", (64, 64), 128),
        Image.new("RGB", (32, 32), (10, 10, 200)),
        Image.new("RGBA", (48, 48), (120, 120, 120, 128)),
    ]
    vecs = enc.encode_images(imgs, batch_size=2)
    assert vecs.shape == (5, 512)
    assert vecs.dtype == np.float32
    assert np.all(np.isfinite(vecs))
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert fake_open_clip["seen_modes"] == ["RGB"] * 5


def test_biomedclip_text_context_length_blank_fallback_and_batching(fake_open_clip):
    enc = BiomedCLIPEncoder(device="cpu")
    assert enc.encode_texts([]).shape == (0, 512)

    texts = ["brain MRI", "", "   ", "thorax CT", "liver cyst"]
    vecs = enc.encode_texts(texts, batch_size=2)
    assert vecs.shape == (5, 512)
    assert vecs.dtype == np.float32
    assert np.all(np.isfinite(vecs))
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert all(cl == 256 for cl in fake_open_clip["context_lengths"])
    assert fake_open_clip["texts"] == ["brain MRI", "medical scan", "medical scan", "thorax CT", "liver cyst"]


def test_registry_resolves_biomedclip(fake_open_clip):
    clear_encoder_cache()
    try:
        enc1 = get_encoder("biomedclip", settings=Settings(qdrant_mode="memory"))
        enc2 = get_encoder("biomedclip", settings=Settings(qdrant_mode="memory"))
        assert isinstance(enc1, BiomedCLIPEncoder)
        assert enc1 is enc2
    finally:
        clear_encoder_cache()
