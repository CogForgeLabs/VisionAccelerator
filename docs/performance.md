# Performance & tuning

mosaix is built for one thing: frames per second. This guide explains what each knob
does to throughput and how to find your machine's peak.

## Measured throughput

Hardware: **NVIDIA RTX 4060 Laptop (8 GB)**, model **YOLO11n**, FP16, COCO `person`
class, on multi-minute 426×240 videos — **decode included** (true end-to-end).

Peak, on a fresh GPU (≈64 °C), **53,758-frame (≈28 min)** video:

| grid | batch | imgsz | frames/pass | e2e FPS | infer-only FPS | peak GPU |
|-----:|------:|------:|------------:|--------:|---------------:|---------:|
| **16** | **24** | **1088** | **384** | **1735** | **2178**       | 542 MB   |

Sweep on a warm GPU, **21,220-frame (≈12 min)** video (illustrates relative ordering):

| grid | batch | imgsz | frames/pass | e2e FPS | infer-only FPS | peak GPU |
|-----:|------:|------:|------------:|--------:|---------------:|---------:|
| 9    | 32    | 800   | 288         | 1074    | 1240           | 408 MB   |
| 9    | 48    | 800   | 432         | 932     | 1146           | 598 MB   |
| 9    | 64    | 800   | 576         | 868     | 1110           | 788 MB   |
| 4    | 64    | 544   | 256         | 802     | 872            | 389 MB   |
| 16   | 24    | 1088  | 384         | 1185    | 1425           | 554 MB   |

Takeaways:

- **`grid=16, batch=24` is the speed preset** on this GPU: up to **1735 FPS
  end-to-end / 2178 FPS inference-only** on a cool GPU — comfortably past the
  1200 FPS target.
- **`grid=9, batch=32` is the balanced default**: smaller GPU footprint (408 MB),
  larger per-cell resolution (better small-object recall), ~1174 FPS e2e.
- Bigger isn't always better: `batch=48/64` *reduced* throughput — past the point
  where the GPU is saturated, larger batches just add latency and memory.
- **Thermal note:** on a laptop GPU, sustained back-to-back runs heat the card and
  it throttles (e.g. ~1185 e2e at 85 °C vs ~1735 at 64 °C for the *same* config).
  Quote numbers from a thermally steady state, and prefer a desktop/server GPU for
  sustained maximum throughput.

Reproduce:

```bash
mosaix bench yolo11n.pt your_video.mp4 --grid 16 --batch 24 --classes 0
python benchmarks/benchmark.py --model yolo11n.pt --video your_video.mp4 --sweep
```

## The two numbers: infer-only vs end-to-end

- **`infer_fps`** — GPU forward passes only. The model's ceiling on your hardware.
- **`e2e_fps`** — decode + downscale + mosaic + inference + remap. What you actually
  get in production.

If `e2e_fps` ≪ `infer_fps`, you are **decode-bound**, not compute-bound — see below.

## What each knob does

### `TileConfig.grid` (frames per mosaic)
More cells per mosaic = more amortisation, but each cell gets fewer pixels at a fixed
`imgsz`. 9 (3×3) and 16 (4×4) are the sweet spots. Use 4 (2×2) when objects are small
relative to the frame and recall matters more than raw speed.

### `TileConfig.batch` (mosaics per pass)
Feeds the GPU. Raise until throughput stops improving or you approach the VRAM limit,
then back off one step. The optimum is usually where the GPU is just saturated —
beyond that, throughput falls.

### `TileConfig.cell_width` / `cell_height`
The per-frame working resolution. Smaller = faster but coarser. 426×240 ("240p") is
the default and is plenty for person/vehicle detection. Drop to 320×180 for another
speed bump on easy content; raise to 640×360 if you're missing small objects.

### `TileConfig.imgsz_per_cell`
Controls the derived mosaic `imgsz` so each cell keeps a target effective resolution
regardless of grid. 256 is the default. Lowering it is the single biggest speed lever
(compute scales with `imgsz²`) — at the cost of recall on small/distant objects.

### `InferenceConfig.half`
FP16. Roughly doubles throughput on modern NVIDIA GPUs with no meaningful accuracy
loss for detection. Keep it on for CUDA.

### `ReaderConfig.threaded`
Overlaps decoding with inference. Essential for high-resolution sources. For sources
that already decode far faster than inference (e.g. native 240p), it mainly smooths
jitter.

### `ReaderConfig.stride`
Process every Nth frame. `stride=2` ≈ doubles throughput for free if your task
tolerates half the temporal resolution (tracking, analytics, indexing).

## If you're decode-bound (e2e ≪ infer)

High-resolution video decoding is CPU-heavy. On the same machine, 1920×1080 decodes at
only ~110–200 FPS — so a 1080p source caps end-to-end there no matter how fast the GPU
is. Options, best first:

1. **Install `decord`** (`pip install decord`) and set `backend="decord"` — faster
   CPU decode and seeking than OpenCV.
2. **Use `stride`** to skip frames you don't need.
3. **Pre-transcode** very large sources to a smaller resolution once; mosaix downscales
   to the cell anyway, so detail above ~480p is discarded.
4. **GPU decode** — feed frames from an NVDEC-backed decoder through a
   `CallableAdapter` source if your pipeline already has one.

The inference engine itself is not the bottleneck in this case — `infer_fps` shows the
headroom you'd unlock with faster frames.

## Export to ONNX / TensorRT

The Ultralytics adapter loads `.onnx` and TensorRT `.engine` files directly. A TensorRT
engine exported at the mosaic `imgsz` can push inference-only FPS higher still:

```python
from ultralytics import YOLO
YOLO("yolo11n.pt").export(format="engine", imgsz=1088, half=True)  # -> yolo11n.engine
```

```python
mosaix.VideoPipeline.from_model(
    "yolo11n.engine",
    tile=TileConfig(grid=16, batch=24, imgsz_override=1088),
)
```

Pin `imgsz_override` to the exported size so the mosaic matches the engine's fixed
input shape.
