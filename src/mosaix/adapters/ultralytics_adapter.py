"""Adapter for Ultralytics models: YOLO (v8/v9/v10/11/12), RT-DETR, YOLO-World, etc.

Works with any weights ``ultralytics.YOLO`` / ``ultralytics.RTDETR`` can load:
``.pt`` checkpoints, exported ``.onnx``, and TensorRT ``.engine`` files. The same
mosaic batching applies regardless of the underlying format.
"""
from __future__ import annotations

import numpy as np

from ..config import InferenceConfig, TileConfig
from .base import ModelAdapter


def _pick_model_cls(weights: str) -> str:
    """Pick the Ultralytics model class from the weights filename."""
    name = weights.lower().replace("\\", "/").rsplit("/", 1)[-1]
    if name.startswith("rtdetr") or "rtdetr" in name:
        return "RTDETR"
    if name.startswith("fastsam") or "fastsam" in name:
        return "FastSAM"
    if name.startswith("sam") or "sam2" in name or "mobile_sam" in name:
        return "SAM"
    return "YOLO"


class UltralyticsAdapter(ModelAdapter):
    """Wrap an Ultralytics model so mosaix can batch mosaics through it."""

    name = "ultralytics"

    def __init__(
        self,
        weights,
        tile: TileConfig,
        inference: InferenceConfig,
        task: str | None = None,
        model_cls: str | None = None,
    ):
        super().__init__(tile, inference)
        try:
            import ultralytics
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The ultralytics adapter requires ultralytics. "
                "Install it with: pip install 'mosaix[ultralytics]'"
            ) from e
        if model_cls is None:
            model_cls = _pick_model_cls(str(weights))
        cls = getattr(ultralytics, model_cls)
        self.model = cls(str(weights), task=task) if task else cls(str(weights))
        self.weights = str(weights)
        #: Ultralytics task: detect / segment / pose / obb / classify.
        self.task = getattr(self.model, "task", None) or task or "detect"
        # Classifiers have no boxes — run them as a whole-image batch task.
        self.output_kind = "whole" if self.task == "classify" else "boxes"
        # Cache predict kwargs that never change between calls.
        self._kw = dict(
            imgsz=self.tile.imgsz,
            half=self.half,
            conf=self.inference.conf,
            iou=self.inference.iou,
            device=self.device,
            verbose=False,
        )
        if self.inference.classes is not None:
            self._kw["classes"] = list(self.inference.classes)

    def predict_batch(self, mosaics: list[np.ndarray]):
        results = self.model.predict(mosaics, **self._kw)
        if self.output_kind == "whole":
            return [self._classify_one(r) for r in results]
        out: list[np.ndarray] = []
        for r in results:
            b = r.boxes
            if b is not None and len(b) > 0:
                xyxy = b.xyxy.cpu().numpy()
                conf = b.conf.cpu().numpy().reshape(-1, 1)
                cls = b.cls.cpu().numpy().reshape(-1, 1)
                out.append(np.hstack([xyxy, conf, cls]).astype(np.float32))
                continue
            # OBB models expose rotated boxes via r.obb, not r.boxes — convert the
            # oriented box to its axis-aligned bounding rectangle so it remaps cleanly.
            obb = getattr(r, "obb", None)
            if obb is not None and len(obb) > 0:
                xyxy = obb.xyxy.cpu().numpy()
                conf = obb.conf.cpu().numpy().reshape(-1, 1)
                cls = obb.cls.cpu().numpy().reshape(-1, 1)
                out.append(np.hstack([xyxy, conf, cls]).astype(np.float32))
                continue
            out.append(np.zeros((0, 6), np.float32))
        return out

    def _classify_one(self, r) -> dict:
        probs = getattr(r, "probs", None)
        if probs is None:
            return {"label": None}
        cid = int(probs.top1)
        names = getattr(r, "names", {}) or {}
        return {"label": (cid, names.get(cid, str(cid)), float(probs.top1conf))}
