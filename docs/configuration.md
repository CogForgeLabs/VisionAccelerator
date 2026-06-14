# Configuration reference

Every option lives in a dataclass in `mosaix.config`. They are plain dataclasses, so
you can construct, copy, pickle, and serialise them freely. `PipelineConfig` bundles
the three groups plus output behaviour.

```python
from mosaix import PipelineConfig, TileConfig, ReaderConfig, InferenceConfig

cfg = PipelineConfig(
    tile=TileConfig(...),
    reader=ReaderConfig(...),
    inference=InferenceConfig(...),
    scale_to_source=True,
    min_box_side=2.0,
)
pipe = mosaix.VideoPipeline.from_model("yolo11n.pt", config=cfg)
```

## `TileConfig` — mosaic & batching

| field | default | meaning |
|-------|---------|---------|
| `grid` | `9` | Frames packed per mosaic. 9 → 3×3, 16 → 4×4. Higher amortises more but shrinks per-cell pixels. |
| `batch` | `32` | Mosaics per GPU forward pass. One pass covers `grid × batch` frames. |
| `cell_width` | `426` | Downscaled frame width (px). |
| `cell_height` | `240` | Downscaled frame height (px). |
| `gutter` | `12` | Blank pixels between/around cells. Prevents cross-cell detection bleed. |
| `imgsz_per_cell` | `256` | Target effective resolution per cell; drives the derived mosaic `imgsz`. |
| `imgsz_override` | `None` | Force the mosaic `imgsz` (e.g. to match a fixed TensorRT engine). |

Derived (read-only) properties: `cols`, `rows`, `mosaic_width`, `mosaic_height`,
`imgsz`, `frames_per_pass`. Inspect them with `TileConfig().to_dict()`.

## `ReaderConfig` — video source

| field | default | meaning |
|-------|---------|---------|
| `stride` | `1` | Process every Nth frame. `5` = 1-in-5. |
| `max_frames` | `None` | Stop after N output frames (after stride). |
| `backend` | `"auto"` | Decode backend: `auto` → decord if installed else opencv. |
| `threaded` | `True` | Decode on a background thread so it overlaps inference. |
| `queue_size` | `256` | Frames buffered between decoder and GPU. |
| `interpolation` | `"area"` | Downscale filter: `area` (best for shrink), `linear`, `cubic`, `nearest`. |

## `InferenceConfig` — model-agnostic inference

| field | default | meaning |
|-------|---------|---------|
| `device` | `"auto"` | `cuda`, `cuda:0`, `cpu`, or `auto`. |
| `half` | `True` | FP16 on CUDA (~2× throughput). Ignored on CPU. |
| `conf` | `0.25` | Confidence threshold. |
| `iou` | `0.45` | NMS IoU threshold (where the backend supports it). |
| `classes` | `None` | Keep only these class ids, e.g. `[0]` for person. `None` = all. |
| `warmup` | `3` | Warmup forward passes before timing. |

## `PipelineConfig` — top level

| field | default | meaning |
|-------|---------|---------|
| `tile` | `TileConfig()` | tiling/batching group |
| `reader` | `ReaderConfig()` | source group |
| `inference` | `InferenceConfig()` | inference group |
| `scale_to_source` | `True` | Rescale boxes from cell space back to source resolution. |
| `min_box_side` | `2.0` | Drop boxes whose clipped width/height (cell px) is below this. |

## Presets

```python
# Balanced default — good recall, 408 MB GPU
TileConfig(grid=9, batch=32)

# Max speed on an 8 GB GPU — ~1185 FPS e2e on RTX 4060
TileConfig(grid=16, batch=24)

# Small-object friendly — bigger cells, fewer per mosaic
TileConfig(grid=4, batch=32, cell_width=640, cell_height=360)

# Lowest latency / smallest memory
TileConfig(grid=9, batch=8)
```

## Serialising a config

```python
import json
cfg = PipelineConfig()
json.dump(cfg.to_dict(), open("cfg.json", "w"), indent=2)
```

(`to_dict()` includes derived tile geometry for inspection; reconstruct by passing the
scalar fields back into the dataclasses.)
