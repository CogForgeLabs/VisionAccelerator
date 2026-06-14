# Plugging in models — the adapter system

mosaix is model-agnostic. It only ever asks a model one thing: *given these mosaic
images, what boxes are in each?* That contract is the **adapter**. Anything that can
answer it — YOLO, RT-DETR, an ONNX export, Detectron2, a Transformers detector, your
own network — works without changing the engine.

## The contract

```python
class ModelAdapter:
    def predict_batch(self, mosaics: list[np.ndarray]) -> list[np.ndarray]:
        """mosaics: list of HxWx3 BGR uint8 images (all the same size).
        returns: list aligned with `mosaics`; element i is an (N,6) float array
                 of [x1, y1, x2, y2, conf, cls] in the pixel coords of mosaics[i].
        """
```

That's it. The coordinates are in **mosaic pixel space** — i.e. the model's own
letterbox/scaling already undone, which is exactly what every standard detector
returns. mosaix does the tiling, batching, remapping, and rescaling around you.

## Built-in adapters

### Ultralytics — `UltralyticsAdapter`
For YOLO (v8/v9/v10/11/12), RT-DETR, YOLO-World — any weights `ultralytics` loads,
including `.pt`, `.onnx`, and TensorRT `.engine`.

```python
import mosaix
mosaix.VideoPipeline.from_model("yolo11n.pt")           # auto-detected
mosaix.VideoPipeline.from_model("rtdetr-l.pt", backend="ultralytics",
                                model_cls="RTDETR")
```

### ONNX Runtime — `OnnxAdapter`
A framework-free path for standard YOLO ONNX exports (v5/v7 and v8/v11 output layouts),
with built-in letterbox, decode, and NumPy NMS.

```python
mosaix.VideoPipeline.from_model("yolov8n.onnx")          # auto-detected
# force a layout if auto-detection guesses wrong:
mosaix.VideoPipeline.from_model("model.onnx", backend="onnx", input_layout="v8")
```

### Whole-image tasks — taggers, depth, classification, dense/pose nets

Not every vision model emits boxes. Classifiers, multi-label taggers, depth and dense
nets produce **one result per image**, so spatial mosaicking is meaningless for them —
their throughput comes from plain large-batch inference instead. These adapters set
`output_kind = "whole"`: the engine feeds one frame (cell) per model input and attaches
the result to each `FrameResult` via `label` / `tags` / `extra` (no box remap).

```python
mosaix.VideoPipeline.from_model("yolo11n-cls.pt")               # classification -> .label
mosaix.VideoPipeline.from_model("wd-eva02/model.onnx")          # tagger        -> .tags
mosaix.VideoPipeline.from_model("depth_anything_v2_small_hf")   # depth         -> .extra
mosaix.VideoPipeline.from_model("models/insightface")           # SCRFD faces   -> boxes
```

Built-ins: `TaggerAdapter` (ONNX multi-label, auto NCHW/NHWC), `DepthAdapter`
(Transformers depth), `TorchScriptAdapter` (raw forward for TorchScript/`.pt2` and
fixed-size ONNX pose nets), `FaceAdapter` (InsightFace SCRFD → boxes). `auto_adapter`
routes to them from the file extension, parent directory, or an HF `config.json`.

A few TorchScript models (NLF 3D-pose, DensePose) load but expose no generic `forward`
and need their original project's inference code — they're recognised but not run
through the generic path.

### Any callable — `CallableAdapter`
The universal escape hatch. Wrap a function; no subclassing.

```python
import numpy as np
from mosaix import VideoPipeline, TileConfig, InferenceConfig
from mosaix.adapters import CallableAdapter

def detect(mosaics):                       # list[BGR uint8] -> list[(N,6)]
    out = []
    for img in mosaics:
        boxes = my_model(img)              # x1,y1,x2,y2,conf,cls in mosaic pixels
        out.append(np.asarray(boxes, np.float32))
    return out

adapter = CallableAdapter(detect, TileConfig(), InferenceConfig(), name="my-model")
pipe = VideoPipeline(adapter)
result = pipe.run("video.mp4")
```

A function returning `(N,5)` (no class column) is accepted too — class defaults to 0.

## Writing your own adapter class

Subclass `ModelAdapter` when you want warmup control, resource management, or to
register the backend by name.

```python
import numpy as np
from mosaix.adapters import ModelAdapter, register_adapter

class MyDetectorAdapter(ModelAdapter):
    name = "mydetector"

    def __init__(self, weights, tile, inference, **kw):
        super().__init__(tile, inference)        # sets self.device, self.half
        self.model = load_my_model(weights, device=self.device, half=self.half)

    def predict_batch(self, mosaics):
        tensor = self.preprocess(mosaics)         # your batching to the device
        raw = self.model(tensor)
        return [self.decode(r) for r in raw]      # each -> (N,6) in mosaic px

    def warmup(self, n=None):
        blank = np.zeros((self.tile.mosaic_height, self.tile.mosaic_width, 3), np.uint8)
        for _ in range(n or self.inference.warmup):
            self.predict_batch([blank] * self.tile.batch)

register_adapter("mydetector", MyDetectorAdapter)   # now usable by name/CLI
```

What the base class gives you:

- `self.tile` — the `TileConfig` (so `self.tile.imgsz`, `mosaic_width/height` are known).
- `self.inference` — the `InferenceConfig` (`conf`, `iou`, `classes`, `warmup`).
- `self.device` — resolved concrete device (`"auto"` → `cuda:0`/`cpu`).
- `self.half` — whether FP16 is in effect.
- A default `warmup()` that runs blank mosaics; override for custom logic.

## Tips for correctness

- Return boxes in **mosaic** coordinates, not letterbox or normalized coordinates.
- Respect `self.inference.classes` if you want class filtering (built-ins do).
- Keep the output list the **same length and order** as the input `mosaics`.
- Empty image → return `np.zeros((0, 6), np.float32)`, not `None`.
- Segmentation/pose models: return the bounding box of each instance for v1. (Polygon
  remap is on the roadmap; the geometry already supports per-point clipping.)
