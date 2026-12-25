"""Unit tests for BaseMultimodalEncoder contract, l2_normalize, and thread-safe lazy EncoderRegistry."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from medrag.config import Settings
from medrag.data.schemas import ImageRecord
from medrag.encoders import (
    DEFAULT_REGISTRY,
    BaseMultimodalEncoder,
    EncoderRegistry,
    EncoderSpec,
    get_encoder_spec,
    l2_normalize,
    list_encoder_specs,
)


class _DummyEncoder(BaseMultimodalEncoder):
    def __init__(self, spec: EncoderSpec, device: str = "cpu") -> None:
        self.spec = spec
        self.device = device

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        arr = np.tile(np.arange(1, self.embedding_dim + 1, dtype=np.float32), (len(images), 1))
        return l2_normalize(arr)

    def encode_texts(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        arr = np.ones((len(texts), self.embedding_dim), dtype=np.float32)
        return l2_normalize(arr)


def _make_record(split: str = "index") -> ImageRecord:
    return ImageRecord(
        image_id="MPX1_img1",
        image_filename="MPX1_img1.png",
        case_id="MPX1",
        split=split,  # type: ignore[arg-type]
        modality="CT",
        location_category="Head",
        location="Brain and Neuro",
        query_text_clinical="40-year-old female. History: headache.",
        index_text_full="Modality: CT. Diagnosis: Glioma. Findings: frontal mass." if split == "index" else None,
        index_text_compact="CT Brain. Diagnosis: Glioma." if split == "index" else None,
    )


def test_l2_normalize_1d_2d_empty_and_zero():
    v1 = l2_normalize(np.array([3.0, 4.0]))
    assert v1.dtype == np.float32
    assert np.allclose(v1, [0.6, 0.8])
    assert np.isclose(np.linalg.norm(v1), 1.0)

    v2 = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert v2.dtype == np.float32
    assert np.isclose(np.linalg.norm(v2[0]), 1.0)
    assert np.all(np.isfinite(v2[1]))
    assert np.allclose(v2[1], [0.0, 0.0])

    empty = l2_normalize(np.empty((0, 4), dtype=np.float32))
    assert empty.shape == (0, 4)

    with pytest.raises(ValueError, match="1D or 2D"):
        l2_normalize(np.zeros((2, 2, 2)))


def test_base_encoder_single_helpers_and_info():
    spec = EncoderSpec(
        name="dummy",
        label="Dummy Encoder",
        model_id="dummy/v1",
        embedding_dim=4,
        image_size=64,
        max_text_tokens=32,
        recommended_text_field="index_text_full",
    )
    enc = _DummyEncoder(spec=spec, device="cpu")
    img = Image.new("RGB", (16, 16), (120, 120, 120))

    iv = enc.encode_image(img)
    tv = enc.encode_text("frontal headache")
    assert iv.shape == (4,) and iv.dtype == np.float32
    assert tv.shape == (4,) and tv.dtype == np.float32
    assert np.isclose(np.linalg.norm(iv), 1.0)
    assert np.isclose(np.linalg.norm(tv), 1.0)

    info = enc.info()
    assert info["name"] == "dummy"
    assert info["device"] == "cpu"
    assert info["embedding_dim"] == 4


def test_select_index_text_respects_spec_and_blocks_test_split():
    full_spec = EncoderSpec(
        name="full_enc", label="Full", model_id="m1", embedding_dim=4, image_size=224,
        max_text_tokens=256, recommended_text_field="index_text_full",
    )
    compact_spec = EncoderSpec(
        name="cmp_enc", label="Compact", model_id="m2", embedding_dim=4, image_size=448,
        max_text_tokens=64, recommended_text_field="index_text_compact",
    )
    idx_rec = _make_record("index")
    test_rec = _make_record("test")

    assert _DummyEncoder(full_spec).select_index_text(idx_rec) == idx_rec.index_text_full
    assert _DummyEncoder(compact_spec).select_index_text(idx_rec) == idx_rec.index_text_compact

    with pytest.raises(ValueError, match="Leakage guard"):
        _DummyEncoder(full_spec).select_index_text(test_rec)


def test_registry_lazy_singleton_override_and_clear():
    reg = EncoderRegistry()
    spec = EncoderSpec(
        name="toy", label="Toy", model_id="toy/v1", embedding_dim=8, image_size=32, max_text_tokens=16
    )
    calls = 0

    def factory(_cfg: Settings) -> BaseMultimodalEncoder:
        nonlocal calls
        calls += 1
        return _DummyEncoder(spec=spec, device="cpu")

    reg.register(spec, factory)
    assert calls == 0
    assert not reg.is_loaded("toy")

    cfg = Settings(qdrant_mode="memory")
    first = reg.get("TOY ", settings=cfg)
    second = reg.get("toy", settings=cfg)
    assert first is second
    assert calls == 1
    assert reg.is_loaded("toy")

    reg.clear_cache()
    assert not reg.is_loaded("toy")
    third = reg.get("toy", settings=cfg)
    assert third is not first
    assert calls == 2

    with pytest.raises(ValueError, match="already registered"):
        reg.register(spec, factory)

    reg.register(spec, factory, override=True)
    assert not reg.is_loaded("toy")

    with pytest.raises(ValueError, match="Unsupported encoder"):
        reg.get("missing_model", settings=cfg)


def test_registry_thread_safe_single_instantiation():
    reg = EncoderRegistry()
    spec = EncoderSpec(
        name="concurrent", label="Conc", model_id="conc/v1", embedding_dim=4, image_size=32, max_text_tokens=16
    )
    lock = threading.Lock()
    calls = 0

    def slow_factory(_cfg: Settings) -> BaseMultimodalEncoder:
        nonlocal calls
        time.sleep(0.05)
        with lock:
            calls += 1
        return _DummyEncoder(spec=spec)

    reg.register(spec, slow_factory)
    cfg = Settings(qdrant_mode="memory")

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: reg.get("concurrent", settings=cfg), range(8)))

    assert calls == 1
    assert all(r is results[0] for r in results)


def test_default_registry_specs():
    names = DEFAULT_REGISTRY.registered_names()
    assert names == ["biomedclip", "medsiglip"]

    specs = {s.name: s for s in list_encoder_specs()}
    bc = get_encoder_spec("biomedclip")
    ms = get_encoder_spec("medsiglip")

    assert bc == specs["biomedclip"]
    assert bc.embedding_dim == 512 and bc.image_size == 224 and bc.max_text_tokens == 256
    assert bc.gated is False and bc.recommended_text_field == "index_text_full"

    assert ms == specs["medsiglip"]
    assert ms.embedding_dim == 1152 and ms.image_size == 448 and ms.max_text_tokens == 64
    assert ms.gated is True and ms.recommended_text_field == "index_text_compact"
