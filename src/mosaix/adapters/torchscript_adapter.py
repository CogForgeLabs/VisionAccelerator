"""Generic TorchScript / ONNX raw-forward adapter for dense & pose nets.

Some models are not bounding-box detectors and don't fit a standard task API:
Sapiens (body-part segmentation, ``.pt2``), NLF (3D pose, ``.torchscript``),
DensePose (UV maps), DWPose (top-down 2D pose, ``.onnx``). They each consume a
fixed-size image tensor and emit task-specific tensors.

This adapter loads such a model and runs a **raw forward pass** at the model's native
input size, recording the output tensor shape. It exists so these families can be
benchmarked for throughput / VRAM through the same harness; it does not attempt to
post-process every exotic output into boxes or keypoints (those decoders are
model-specific and live downstream). It is a ``"whole"`` adapter.
"""
from __future__ import annotations

import numpy as np

from ..config import InferenceConfig, TileConfig
from .base import ModelAdapter


class TorchScriptAdapter(ModelAdapter):
    """Raw forward pass over a TorchScript (``.pt2``/``.torchscript``) or ONNX net."""

    name = "torchscript"
    output_kind = "whole"

    def __init__(self, weights, tile: TileConfig, inference: InferenceConfig,
                 input_size: tuple | None = None):
        super().__init__(tile, inference)
        import torch
        import torchvision  # noqa: F401 — registers torchvision::nms used by some scripts

        self.torch = torch
        self.is_onnx = str(weights).lower().endswith(".onnx")
        if self.is_onnx:
            import onnxruntime as ort

            providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                         if self.device.startswith("cuda") else ["CPUExecutionProvider"])
            self.sess = ort.InferenceSession(str(weights), providers=providers)
            inp = self.sess.get_inputs()[0]
            self.input_name = inp.name
            shp = inp.shape
            h = shp[2] if isinstance(shp[2], int) else 256
            w = shp[3] if isinstance(shp[3], int) else 192
            self.input_size = input_size or (h, w)
        else:
            self.model = torch.jit.load(str(weights), map_location=self.device).eval()
            if self.half:
                try:
                    self.model.half()
                except Exception:
                    self.half = False
            self.input_size = input_size or (1024, 768)

    def _blob(self, mosaics: list[np.ndarray]):
        import cv2

        h, w = self.input_size
        arr = np.stack([
            cv2.cvtColor(cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR),
                         cv2.COLOR_BGR2RGB)
            for m in mosaics
        ]).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        return arr

    def predict_batch(self, mosaics: list[np.ndarray]) -> list[dict]:
        blob = self._blob(mosaics)
        if self.is_onnx:
            outs = self.sess.run(None, {self.input_name: blob})
            shape = list(np.asarray(outs[0]).shape)
        else:
            torch = self.torch
            x = torch.from_numpy(blob).to(self.device)
            if self.half:
                x = x.half()
            with torch.no_grad():
                out = self.model(x)
            if isinstance(out, (list, tuple)):
                out = out[0]
            shape = list(out.shape) if hasattr(out, "shape") else []
        return [{"extra": {"out_shape": shape}} for _ in mosaics]
