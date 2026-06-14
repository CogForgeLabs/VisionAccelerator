"""InsightFace adapter (SCRFD detector from a buffalo_* model pack).

InsightFace face detection returns axis-aligned face boxes, so this is a standard
``"boxes"`` adapter: it detects on each mosaic and the engine remaps boxes back to
frames exactly like any detector. Only the detection module is loaded (landmarks /
recognition / gender-age are skipped) to benchmark detection throughput.

``weights`` is the path to the model pack directory (e.g. ``.../insightface``); the
pack name (``buffalo_l`` / ``buffalo_s``) is taken from ``pack`` or defaults to
``buffalo_l``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import InferenceConfig, TileConfig
from .base import ModelAdapter


class FaceAdapter(ModelAdapter):
    """InsightFace SCRFD detection -> (N,6) boxes per mosaic."""

    name = "insightface"
    output_kind = "boxes"

    def __init__(self, weights, tile: TileConfig, inference: InferenceConfig,
                 pack: str = "buffalo_l"):
        super().__init__(tile, inference)
        from insightface.app import FaceAnalysis

        root = Path(weights)
        # FaceAnalysis expects <root>/models/<pack>; accept either the parent or the
        # 'models' dir or the pack dir itself.
        if root.name == pack:
            pack = root.name
            root = root.parent.parent
        elif root.name == "models":
            root = root.parent
        ctx = 0 if self.device.startswith("cuda") else -1
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if self.device.startswith("cuda") else ["CPUExecutionProvider"])
        self.app = FaceAnalysis(name=pack, root=str(root),
                                allowed_modules=["detection"], providers=providers)
        self.app.prepare(ctx_id=ctx, det_size=(self.tile.imgsz, self.tile.imgsz))

    def predict_batch(self, mosaics: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for img in mosaics:
            faces = self.app.get(img)
            if not faces:
                out.append(np.zeros((0, 6), np.float32))
                continue
            rows = [[*f.bbox.tolist(), float(getattr(f, "det_score", 1.0)), 0.0]
                    for f in faces]
            out.append(np.asarray(rows, np.float32))
        return out
