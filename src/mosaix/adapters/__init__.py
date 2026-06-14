"""Model adapters + a small registry / auto-detection helper.

Plug in any vision model three ways, in increasing order of control:

1. ``auto_adapter(weights, ...)`` — pass a path/handle and let mosaix pick a backend
   from the file extension (``.pt`` -> ultralytics, ``.onnx`` -> onnx).
2. Instantiate a specific adapter (:class:`UltralyticsAdapter`, :class:`OnnxAdapter`).
3. :class:`CallableAdapter` — wrap any ``fn(mosaics) -> list[(N,6)]`` for full control.

Register your own adapter class with :func:`register_adapter` to make it available by
name through the registry and CLI.
"""
from __future__ import annotations

from pathlib import Path

from ..config import InferenceConfig, TileConfig
from .base import ModelAdapter, resolve_device
from .callable_adapter import CallableAdapter
from .depth_adapter import DepthAdapter
from .face_adapter import FaceAdapter
from .onnx_adapter import OnnxAdapter
from .tagger_adapter import TaggerAdapter
from .torchscript_adapter import TorchScriptAdapter
from .ultralytics_adapter import UltralyticsAdapter

_REGISTRY: dict[str, type[ModelAdapter]] = {
    "ultralytics": UltralyticsAdapter,
    "onnx": OnnxAdapter,
    "callable": CallableAdapter,
    "tagger": TaggerAdapter,
    "depth": DepthAdapter,
    "torchscript": TorchScriptAdapter,
    "insightface": FaceAdapter,
}

# Filename substrings that pick a non-default adapter for a given extension.
_ONNX_TAGGERS = ("wd-", "wd_", "eva02", "pixai", "tagger", "swinv2", "convnext")
_ONNX_POSE = ("dw-", "dwpose", "_ucoco", "rtmpose", "vitpose")


def register_adapter(name: str, cls: type[ModelAdapter]) -> None:
    """Register a custom adapter class under ``name`` for use by the registry/CLI."""
    if not issubclass(cls, ModelAdapter):
        raise TypeError("adapter must subclass ModelAdapter")
    _REGISTRY[name] = cls


def available_adapters() -> list:
    return sorted(_REGISTRY)


def get_adapter(name: str) -> type[ModelAdapter]:
    if name not in _REGISTRY:
        raise KeyError(f"unknown adapter '{name}'. Available: {available_adapters()}")
    return _REGISTRY[name]


def auto_adapter(
    weights,
    tile: TileConfig,
    inference: InferenceConfig,
    backend: str = "auto",
    **kwargs,
) -> ModelAdapter:
    """Build an adapter for ``weights``, inferring the backend from the extension.

    Parameters
    ----------
    weights : path to weights (``.pt``, ``.onnx``, ``.engine``) or a callable.
    backend : ``"auto"`` (default), or an explicit registered adapter name.
    """
    if callable(weights) and not isinstance(weights, (str, Path)):
        return CallableAdapter(weights, tile, inference, **kwargs)

    if backend != "auto":
        return get_adapter(backend)(weights, tile, inference, **kwargs)

    p = Path(str(weights))
    name = p.name.lower()
    # Some packs name the file generically (``<pack>/model.onnx``); match on the
    # parent directory too so e.g. ``wd-eva02/model.onnx`` is recognised as a tagger.
    hint = f"{p.parent.name}/{name}".lower()

    # Directories: a HF model folder (depth) or an InsightFace model pack.
    if p.is_dir():
        if "insightface" in name or (p / "models").is_dir():
            return FaceAdapter(weights, tile, inference, **kwargs)
        return DepthAdapter(weights, tile, inference, **kwargs)

    ext = p.suffix.lower()
    if ext == ".onnx":
        if any(s in hint for s in _ONNX_TAGGERS):
            return TaggerAdapter(weights, tile, inference, **kwargs)
        if any(s in hint for s in _ONNX_POSE):
            return TorchScriptAdapter(weights, tile, inference, **kwargs)
        return OnnxAdapter(weights, tile, inference, **kwargs)
    if ext == ".pt2":
        return TorchScriptAdapter(weights, tile, inference, **kwargs)
    if ext == ".torchscript":
        # Detectron2/NLF-style scripts use torchvision ops & custom I/O -> raw forward.
        return TorchScriptAdapter(weights, tile, inference, **kwargs)
    if ext in (".pt", ".pth", ".engine"):
        return UltralyticsAdapter(weights, tile, inference, **kwargs)
    # Default: try ultralytics, which itself dispatches on many formats.
    return UltralyticsAdapter(weights, tile, inference, **kwargs)


__all__ = [
    "ModelAdapter",
    "UltralyticsAdapter",
    "OnnxAdapter",
    "CallableAdapter",
    "TaggerAdapter",
    "DepthAdapter",
    "TorchScriptAdapter",
    "FaceAdapter",
    "auto_adapter",
    "register_adapter",
    "available_adapters",
    "get_adapter",
    "resolve_device",
]
