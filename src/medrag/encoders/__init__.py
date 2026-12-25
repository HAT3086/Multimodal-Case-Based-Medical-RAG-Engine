"""Multimodal vision-language encoder interfaces and lazy singleton registry."""

from medrag.encoders.base import BaseMultimodalEncoder, EncoderSpec, l2_normalize
from medrag.encoders.biomedclip import BiomedCLIPEncoder
from medrag.encoders.medsiglip import MedSigLIPAccessError, MedSigLIPEncoder
from medrag.encoders.registry import (
    DEFAULT_REGISTRY,
    EncoderRegistry,
    clear_encoder_cache,
    get_encoder,
    get_encoder_spec,
    list_encoder_specs,
)
from medrag.encoders.sparse import MedicalBM25Encoder, tokenize_medical

__all__ = [
    "BaseMultimodalEncoder",
    "BiomedCLIPEncoder",
    "DEFAULT_REGISTRY",
    "EncoderRegistry",
    "EncoderSpec",
    "MedicalBM25Encoder",
    "MedSigLIPAccessError",
    "MedSigLIPEncoder",
    "clear_encoder_cache",
    "get_encoder",
    "get_encoder_spec",
    "l2_normalize",
    "list_encoder_specs",
    "tokenize_medical",
]
