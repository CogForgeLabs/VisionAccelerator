# Architecture

mosaix is four layers, each usable on its own:

```
  VideoPipeline          high-level: video file -> per-frame results + stats
        │
        ├── VideoReader (io)        streaming, threaded decode + downscale
        │
        └── MosaicEngine            assemble mosaics -> batch -> remap
                  │
                  ├── MosaicLayout (geometry)   the coordinate math (no model)
                  │
                  └── ModelAdapter              the only model-aware piece
                          ├── UltralyticsAdapter
                          ├── OnnxAdapter
                          └── CallableAdapter / your own
```

## Data flow for one forward pass

```
 source frames ─┐
                │  VideoReader: decode + resize to cell (426x240)   [worker thread]
 cell frames  ──┤
                │  MosaicLayout.assemble: pack 9 cells -> 1 mosaic (gutter padded)
 mosaics      ──┤
                │  ModelAdapter.predict_batch: 32 mosaics -> boxes  [GPU]
 mosaic boxes ──┤
                │  MosaicLayout.remap: centroid-assign + clip to cell
 cell boxes   ──┤
                │  VideoPipeline._scaler: cell coords -> source resolution
 FrameResult  ──┘
```

## Why it's fast

A detector's cost per call is roughly `fixed_overhead + pixels * per_pixel_cost`.
The fixed overhead — kernel launches, Python/predict dispatch, letterbox, NMS setup,
host↔device sync — is paid **once per forward pass**, not once per frame. By putting
`grid × batch` frames into one pass, mosaix divides that fixed cost by up to 288.

The pixel cost is kept low by downscaling each frame to a 240p cell. At the derived
mosaic `imgsz`, every cell still receives ~256 px on its long side — enough for
person/vehicle-scale detection — so the model does roughly the same useful work it
would on a standalone 256-px image, but amortised across the whole mosaic.

## The seam-correctness problem (and fix)

Tiling frames into one image creates two failure modes that mosaix explicitly fixes:

1. **Cross-cell bleed.** Without separation, the detector's receptive field spans the
   boundary and an object near a cell edge can be detected partly in the neighbour
   cell, creating phantom boxes. **Fix:** a `gutter` of blank pixels around every
   cell isolates them.

2. **Seam-straddling duplicates.** A box whose extent crosses a seam could be assigned
   to two frames. **Fix:** assign each detection to the single cell containing its
   **centroid**, then **clip** the box to that cell. Because adjacent cells are
   different *frames*, no cross-cell NMS is required — boxes in different cells are
   genuinely different detections, not duplicates of one object.

See `geometry.py` (`MosaicLayout.assemble` / `.remap`) — it is pure coordinate math
with no model dependency, and is the part to read first.

## Memory model

`VideoPipeline.stream()` and `MosaicEngine.infer_iter()` buffer at most one forward
pass of frames (`grid × batch`) plus the decode queue. Memory is therefore **constant
in video length** — a 10-second clip and a 10-hour stream use the same RAM. Only
`run(collect=True)` accumulates results, and even those are lightweight dataclasses.

## Threading

Video decoding (FFmpeg via OpenCV, or decord) runs on a background thread and fills a
bounded queue while the GPU works on the previous batch, so decode latency overlaps
inference. For sources whose decode rate already exceeds the inference rate (e.g.
already-240p video), threading mainly smooths jitter; for high-resolution sources it
is the difference between decode-bound and inference-bound throughput.
