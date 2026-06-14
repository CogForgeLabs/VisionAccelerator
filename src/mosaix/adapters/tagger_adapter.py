"""Multi-label image tagger adapter (ONNX) — e.g. WD-EVA02, PixAI.

Taggers emit a probability per tag over a large vocabulary (10k+ tags) for the whole
image, so this is a :attr:`output_kind` ``"whole"`` adapter: each video frame (cell)
is fed to the model as its own input and the top tags are attached to the
``FrameResult``. Throughput comes from large-batch inference, not spatial mosaicking.

Input layout is auto-detected: ``NCHW`` (PixAI, ``1x3x448x448``) or ``NHWC``
(WD-EVA02, ``1x448x448x3``). A sibling ``selected_tags.csv`` (column ``name``) is
used for human-readable tag names when present.
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from ..config import InferenceConfig, TileConfig
from .base import ModelAdapter


class TaggerAdapter(ModelAdapter):
    """ONNX multi-label tagger -> per-frame top tags."""

    name = "tagger"
    output_kind = "whole"

    def __init__(self, weights, tile: TileConfig, inference: InferenceConfig,
                 topk: int = 10, tag_thr: float = 0.35):
        super().__init__(tile, inference)
        import onnxruntime as ort

        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if self.device.startswith("cuda") else ["CPUExecutionProvider"])
        self.sess = ort.InferenceSession(str(weights), providers=providers)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        shp = inp.shape
        # NCHW if axis 1 == 3, else NHWC.
        self.nchw = (len(shp) == 4 and shp[1] == 3)
        self.size = int(shp[2] if self.nchw else shp[1]) if isinstance(
            shp[2] if self.nchw else shp[1], int) else 448
        # Pick the tag-probability output (largest vocab axis).
        self.out_name = max(self.sess.get_outputs(),
                            key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 0).name
        self.np_dtype = np.float16 if "float16" in (inp.type or "") else np.float32
        self.topk = topk
        self.tag_thr = tag_thr
        self.names = self._load_tags(Path(weights).parent / "selected_tags.csv")

    @staticmethod
    def _load_tags(csv_path: Path) -> list[str]:
        if not csv_path.exists():
            return []
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        key = "name" if rows and "name" in rows[0] else None
        return [r[key] for r in rows] if key else []

    def _preprocess(self, imgs: list[np.ndarray]) -> np.ndarray:
        blobs = []
        for img in imgs:
            x = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
            x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32)
            blobs.append(x.transpose(2, 0, 1) / 255.0 if self.nchw else x)
        return np.ascontiguousarray(np.stack(blobs), dtype=self.np_dtype)

    def predict_batch(self, mosaics: list[np.ndarray]) -> list[dict]:
        batch = self._preprocess(mosaics)
        logits = np.asarray(self.sess.run([self.out_name], {self.input_name: batch})[0])
        # Heuristic: outputs already in [0,1] are probabilities; else apply sigmoid.
        probs = logits if (logits.min() >= 0.0 and logits.max() <= 1.0) else _sigmoid(logits)
        out = []
        for row in probs:
            idx = np.argsort(row)[::-1][: self.topk]
            tags = [(self.names[i] if i < len(self.names) else str(i), float(row[i]))
                    for i in idx if row[i] >= self.tag_thr]
            out.append({"tags": tags})
        return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))
