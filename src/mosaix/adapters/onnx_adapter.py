"""Generic ONNX Runtime adapter for standard YOLO-style detectors.

Handles the two common export layouts:
  * YOLOv8/v9/v10/11/12  -> output ``(B, 4+nc, A)``  (transposed, no objectness)
  * YOLOv5/v7            -> output ``(B, A, 5+nc)``  (objectness * class score)

It does letterbox preprocessing, runs the session, decodes boxes, applies per-class
NMS, and returns boxes in mosaic pixel coordinates — so it satisfies the adapter
contract without any framework beyond ``onnxruntime`` and ``opencv``/``numpy``.

For exotic models, prefer :class:`~mosaix.adapters.callable_adapter.CallableAdapter`.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import InferenceConfig, TileConfig
from .base import ModelAdapter


def _letterbox(img: np.ndarray, new_shape: int, color=(114, 114, 114)):
    """Resize keeping aspect ratio, pad to a square ``new_shape``. Returns img, r, (dw, dh)."""
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (new_shape - nw) / 2, (new_shape - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(resized, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return out, r, (left, top)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Plain NumPy NMS. ``boxes`` are xyxy. Returns kept indices."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


class OnnxAdapter(ModelAdapter):
    """Standard YOLO ONNX detector via onnxruntime."""

    name = "onnx"

    def __init__(
        self,
        weights,
        tile: TileConfig,
        inference: InferenceConfig,
        providers: list | None = None,
        input_layout: str = "auto",  # "auto" | "v8" (4+nc,A) | "v5" (A,5+nc)
    ):
        super().__init__(tile, inference)
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The onnx adapter requires onnxruntime. "
                "Install with: pip install 'mosaix[onnx]' (GPU) or 'mosaix[onnx-cpu]'"
            ) from e
        if providers is None:
            avail = ort.get_available_providers()
            if self.device.startswith("cuda") and "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(weights), sess_options=so, providers=providers)
        self.inp = self.sess.get_inputs()[0]
        self.input_name = self.inp.name
        # Feed the dtype the model actually declares — a float32 model rejects a
        # float16 blob even when half=True is requested for the rest of the pipeline.
        self.np_dtype = np.float16 if "float16" in (self.inp.type or "") else np.float32
        # Fixed imgsz from the engine if the model declares it, else from tile config.
        shp = self.inp.shape
        self.imgsz = int(shp[-1]) if isinstance(shp[-1], int) else self.tile.imgsz
        # Fixed batch axis? A model exported with `dynamic=False` accepts only its
        # baked-in batch size (usually 1). We chunk our mosaics to match it so the
        # adapter still works — just without ONNX-level batching. Export with
        # `dynamic=True` for full throughput.
        b0 = shp[0]
        self.fixed_batch = int(b0) if isinstance(b0, int) and b0 > 0 else None
        if self.fixed_batch is not None and self.fixed_batch < self.tile.batch:
            import warnings

            warnings.warn(
                f"ONNX model '{weights}' has a fixed batch size of {self.fixed_batch}; "
                f"mosaix will run mosaics in chunks of {self.fixed_batch} instead of "
                f"{self.tile.batch}. Re-export with dynamic batch "
                f"(YOLO(...).export(format='onnx', dynamic=True)) for full throughput.",
                stacklevel=2,
            )
        self.input_layout = input_layout
        self.classes = set(inference.classes) if inference.classes is not None else None

    def _preprocess(self, mosaics: list[np.ndarray]):
        blobs, meta = [], []
        for img in mosaics:
            lb, r, (dw, dh) = _letterbox(img, self.imgsz)
            rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
            blob = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
            blobs.append(blob)
            meta.append((r, dw, dh))
        batch = np.ascontiguousarray(np.stack(blobs), dtype=self.np_dtype)
        return batch, meta

    def _decode_one(self, pred: np.ndarray, meta) -> np.ndarray:
        """One image's raw model output -> (N,6) xyxy,conf,cls in mosaic px."""
        r, dw, dh = meta
        layout = self.input_layout
        if layout == "auto":
            # v8: (4+nc, A) where A (anchors) >> rows; v5: (A, 5+nc)
            layout = "v8" if pred.shape[0] < pred.shape[1] else "v5"
        if layout == "v8":
            pred = pred.T  # (A, 4+nc)
            boxes_cxcywh = pred[:, :4]
            scores_all = pred[:, 4:]
            cls = scores_all.argmax(1)
            conf = scores_all.max(1)
        else:  # v5
            obj = pred[:, 4]
            cls_scores = pred[:, 5:]
            cls = cls_scores.argmax(1)
            conf = obj * cls_scores.max(1)
            boxes_cxcywh = pred[:, :4]
        keep = conf >= self.inference.conf
        if self.classes is not None:
            keep &= np.isin(cls, list(self.classes))
        boxes_cxcywh, conf, cls = boxes_cxcywh[keep], conf[keep], cls[keep]
        if len(boxes_cxcywh) == 0:
            return np.zeros((0, 6), np.float32)
        # cxcywh -> xyxy, undo letterbox
        cx, cy, w, h = boxes_cxcywh.T
        x1 = (cx - w / 2 - dw) / r
        y1 = (cy - h / 2 - dh) / r
        x2 = (cx + w / 2 - dw) / r
        y2 = (cy + h / 2 - dh) / r
        boxes = np.stack([x1, y1, x2, y2], 1)
        # per-class NMS
        out = []
        for c in np.unique(cls):
            m = cls == c
            idx = _nms(boxes[m], conf[m], self.inference.iou)
            bc, cf = boxes[m][idx], conf[m][idx]
            for b, s in zip(bc, cf):
                out.append([b[0], b[1], b[2], b[3], float(s), float(c)])
        return np.array(out, np.float32) if out else np.zeros((0, 6), np.float32)

    def _run(self, mosaics: list[np.ndarray]) -> list[np.ndarray]:
        batch, meta = self._preprocess(mosaics)
        outputs = np.asarray(self.sess.run(None, {self.input_name: batch})[0])
        return [self._decode_one(outputs[i].astype(np.float32), meta[i])
                for i in range(len(mosaics))]

    def predict_batch(self, mosaics: list[np.ndarray]) -> list[np.ndarray]:
        # Honour a fixed batch axis by chunking; otherwise run the whole batch at once.
        if self.fixed_batch is None or self.fixed_batch >= len(mosaics):
            return self._run(mosaics)
        out: list[np.ndarray] = []
        for s in range(0, len(mosaics), self.fixed_batch):
            chunk = mosaics[s:s + self.fixed_batch]
            real = len(chunk)
            # The model needs exactly `fixed_batch` rows; pad the last chunk, then trim.
            if real < self.fixed_batch:
                chunk = chunk + [chunk[-1]] * (self.fixed_batch - real)
            out.extend(self._run(chunk)[:real])
        return out
