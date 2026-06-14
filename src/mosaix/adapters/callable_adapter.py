"""Adapter that wraps an arbitrary user callable.

The escape hatch for "plug in *any* vision model". If your model isn't Ultralytics
or a standard ONNX detector, write a function that maps a batch of mosaic images to
per-image boxes and hand it to mosaix — no subclassing required.

Example
-------
>>> def my_model(mosaics):                  # list[np.ndarray BGR] -> list[(N,6)]
...     out = []
...     for img in mosaics:
...         boxes = run_my_detector(img)     # however your model works
...         out.append(boxes)                # (N,6): x1,y1,x2,y2,conf,cls (mosaic px)
...     return out
>>> adapter = CallableAdapter(my_model, tile_cfg, infer_cfg)
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..config import InferenceConfig, TileConfig
from .base import ModelAdapter


class CallableAdapter(ModelAdapter):
    """Wrap ``fn(mosaics) -> list[(N,6)]`` as a mosaix adapter."""

    name = "callable"

    def __init__(
        self,
        fn: Callable[[list[np.ndarray]], list[np.ndarray]],
        tile: TileConfig,
        inference: InferenceConfig,
        name: str | None = None,
        warmup_fn: Callable | None = None,
    ):
        super().__init__(tile, inference)
        if not callable(fn):
            raise TypeError("CallableAdapter requires a callable")
        self.fn = fn
        self._warmup_fn = warmup_fn
        if name:
            self.name = name

    def predict_batch(self, mosaics: list[np.ndarray]) -> list[np.ndarray]:
        out = self.fn(mosaics)
        # Normalise to a list of (N,6) float32 arrays.
        norm: list[np.ndarray] = []
        for arr in out:
            a = np.asarray(arr, dtype=np.float32)
            if a.size == 0:
                norm.append(np.zeros((0, 6), np.float32))
            elif a.ndim == 2 and a.shape[1] >= 6:
                norm.append(a[:, :6])
            elif a.ndim == 2 and a.shape[1] == 5:  # no class column -> assume class 0
                norm.append(np.hstack([a, np.zeros((len(a), 1), np.float32)]))
            else:
                raise ValueError(
                    f"CallableAdapter expected (N,6) or (N,5) per image, got shape {a.shape}"
                )
        return norm

    def warmup(self, n: int | None = None) -> None:
        if self._warmup_fn is not None:
            self._warmup_fn()
        else:
            super().warmup(n)
