"""The model adapter contract — how *any* vision model plugs into mosaix.

mosaix never talks to a model directly. It hands the model a list of mosaic images
and expects, for each one, an array of boxes in **mosaic pixel coordinates**. The
engine does everything else (tiling, batching, remapping, scaling). To support a new
framework you implement one method: :meth:`ModelAdapter.predict_batch`.

Returned boxes must be ``(N, 6)`` float arrays: ``x1, y1, x2, y2, conf, cls`` where
the coordinates are in the pixel space of the mosaic image that was passed in (i.e.
the model's letterbox/scaling has already been undone — exactly what every standard
detector API returns by default).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..config import InferenceConfig, TileConfig


def resolve_device(device: str) -> str:
    """Turn ``"auto"`` into a concrete device string."""
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


class ModelAdapter(ABC):
    """Base class for all model backends.

    Subclasses receive the :class:`TileConfig` (so they know the mosaic ``imgsz``)
    and the :class:`InferenceConfig` (device, half, conf, iou, classes).
    """

    #: Human-readable backend name, used in logs and stats.
    name: str = "adapter"

    #: What :meth:`predict_batch` returns, and how the engine treats it:
    #:   * ``"boxes"``   — list of ``(N,6)`` arrays; engine mosaics + remaps (default).
    #:   * ``"whole"``   — list of per-image payload dicts; engine runs one model
    #:                     input per frame (no mosaic packing, no box remap) and
    #:                     attaches the payload to each ``FrameResult``.
    #: Whole-image adapters (classifiers, taggers, depth, dense/pose nets) set this
    #: to ``"whole"`` so throughput comes from plain large-batch inference rather
    #: than spatial mosaicking, which would be semantically wrong for them.
    output_kind: str = "boxes"

    def __init__(self, tile: TileConfig, inference: InferenceConfig):
        self.tile = tile
        self.inference = inference
        self.device = resolve_device(inference.device)
        self.half = bool(inference.half) and self.device.startswith("cuda")

    @abstractmethod
    def predict_batch(self, mosaics: list[np.ndarray]) -> list[np.ndarray]:
        """Run the model on a batch of mosaic images.

        Parameters
        ----------
        mosaics : list of ``H x W x 3`` BGR ``uint8`` arrays, all the same size.

        Returns
        -------
        list (same length/order as ``mosaics``); element ``i`` is an ``(N, 6)`` array
        of ``x1, y1, x2, y2, conf, cls`` in the pixel coordinates of ``mosaics[i]``.
        """

    def warmup(self, n: int | None = None) -> None:
        """Run a few blank forward passes to pay one-off CUDA/autotune costs."""
        n = self.inference.warmup if n is None else n
        if n <= 0:
            return
        blank = np.zeros((self.tile.mosaic_height, self.tile.mosaic_width, 3), np.uint8)
        batch = [blank] * self.tile.batch
        for _ in range(n):
            self.predict_batch(batch)

    def close(self) -> None:  # noqa: B027 — optional override hook, intentionally empty
        """Release any held resources. Override if needed."""
