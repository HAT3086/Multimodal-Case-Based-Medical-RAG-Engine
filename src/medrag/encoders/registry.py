"""Pluggable, thread-safe lazy singleton registry for multimodal encoders."""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock

from medrag.config import Settings, get_settings
from medrag.encoders.base import BaseMultimodalEncoder, EncoderSpec

EncoderFactory = Callable[[Settings], BaseMultimodalEncoder]


class EncoderRegistry:
    """Stores encoder metadata and lazy factories, instantiating each encoder once on demand."""

    def __init__(self) -> None:
        self._specs: dict[str, EncoderSpec] = {}
        self._factories: dict[str, EncoderFactory] = {}
        self._instances: dict[str, BaseMultimodalEncoder] = {}
        self._lock = Lock()

    def register(self, spec: EncoderSpec, factory: EncoderFactory, override: bool = False) -> None:
        key = spec.name.lower().strip()
        with self._lock:
            if key in self._specs and not override:
                raise ValueError(f"Encoder '{key}' is already registered. Pass override=True to replace.")
            self._specs[key] = spec
            self._factories[key] = factory
            self._instances.pop(key, None)

    def get_spec(self, name: str) -> EncoderSpec:
        key = name.lower().strip()
        spec = self._specs.get(key)
        if spec is None:
            available = ", ".join(self.registered_names()) or "none"
            raise ValueError(f"Unsupported encoder '{name}'. Available: {available}.")
        return spec

    def list_specs(self) -> list[EncoderSpec]:
        return [self._specs[k] for k in sorted(self._specs.keys())]

    def registered_names(self) -> list[str]:
        return sorted(self._specs.keys())

    def is_loaded(self, name: str) -> bool:
        return name.lower().strip() in self._instances

    def get(self, name: str, settings: Settings | None = None) -> BaseMultimodalEncoder:
        key = name.lower().strip()
        instance = self._instances.get(key)
        if instance is not None:
            return instance

        cfg = settings or get_settings()
        with self._lock:
            instance = self._instances.get(key)
            if instance is not None:
                return instance
            factory = self._factories.get(key)
            if factory is None:
                available = ", ".join(sorted(self._specs.keys())) or "none"
                raise ValueError(f"Unsupported encoder '{name}'. Available: {available}.")
            instance = factory(cfg)
            self._instances[key] = instance
            return instance

    def clear_cache(self) -> None:
        with self._lock:
            self._instances.clear()


def _build_biomedclip(settings: Settings) -> BaseMultimodalEncoder:
    from medrag.encoders.biomedclip import BiomedCLIPEncoder

    return BiomedCLIPEncoder(model_id=settings.biomedclip_model_id)


def _build_medsiglip(settings: Settings) -> BaseMultimodalEncoder:
    from medrag.encoders.medsiglip import MedSigLIPEncoder

    return MedSigLIPEncoder(model_id=settings.medsiglip_model_id, hf_token=settings.hf_token)


DEFAULT_REGISTRY = EncoderRegistry()
DEFAULT_REGISTRY.register(
    EncoderSpec(
        name="biomedclip",
        label="BiomedCLIP (PubMedBERT-256)",
        model_id="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        embedding_dim=512,
        image_size=224,
        max_text_tokens=256,
        gated=False,
        recommended_text_field="index_text_full",
    ),
    _build_biomedclip,
)
DEFAULT_REGISTRY.register(
    EncoderSpec(
        name="medsiglip",
        label="MedSigLIP-448 (Google Health AI)",
        model_id="google/medsiglip-448",
        embedding_dim=1152,
        image_size=448,
        max_text_tokens=64,
        gated=True,
        recommended_text_field="index_text_compact",
    ),
    _build_medsiglip,
)


def get_encoder(name: str, settings: Settings | None = None) -> BaseMultimodalEncoder:
    return DEFAULT_REGISTRY.get(name, settings=settings)


def get_encoder_spec(name: str) -> EncoderSpec:
    return DEFAULT_REGISTRY.get_spec(name)


def list_encoder_specs() -> list[EncoderSpec]:
    return DEFAULT_REGISTRY.list_specs()


def clear_encoder_cache() -> None:
    DEFAULT_REGISTRY.clear_cache()
