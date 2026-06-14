"""Monocular depth adapter (HuggingFace Transformers) — e.g. Depth-Anything-V2.

Depth is a dense per-pixel regression over the whole image, so this is a ``"whole"``
adapter: each frame (cell) is a model input and a small depth summary (min / max /
mean of the predicted depth map) is attached to the ``FrameResult``. The dense map is
intentionally not stored per frame to keep results lightweight; consumers who need it
can call the model directly via :attr:`model`.
"""
from __future__ import annotations

import numpy as np

from ..config import InferenceConfig, TileConfig
from .base import ModelAdapter


class DepthAdapter(ModelAdapter):
    """Transformers depth-estimation model -> per-frame depth stats."""

    name = "depth"
    output_kind = "whole"

    def __init__(self, weights, tile: TileConfig, inference: InferenceConfig):
        super().__init__(tile, inference)
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(str(weights))
        self.model = AutoModelForDepthEstimation.from_pretrained(str(weights))
        self.model.to(self.device).eval()
        if self.half:
            self.model.half()

    def predict_batch(self, mosaics: list[np.ndarray]) -> list[dict]:
        torch = self.torch
        # Transformers image processors expect RGB; copy to drop the negative stride
        # that ``[..., ::-1]`` produces (torch can't take negative-stride arrays).
        rgb = [np.ascontiguousarray(m[:, :, ::-1]) for m in mosaics]
        inputs = self.processor(images=rgb, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        if self.half:
            pixel_values = pixel_values.half()
        with torch.no_grad():
            depth = self.model(pixel_values=pixel_values).predicted_depth
        d = depth.float().cpu().numpy()
        return [{"extra": {"depth_min": float(x.min()),
                           "depth_max": float(x.max()),
                           "depth_mean": float(x.mean())}}
                for x in d]
