# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- **Multi-family model support beyond box detectors.** New adapters and a generalised
  `FrameResult` (carrying `label` / `tags` / `extra` alongside `detections`) let mosaix
  run whole-image tasks through the same batched pipeline:
  - `TaggerAdapter` — ONNX multi-label taggers (WD-EVA02, PixAI); auto NCHW/NHWC.
  - `DepthAdapter` — HuggingFace depth estimation (Depth-Anything-V2).
  - `TorchScriptAdapter` — raw forward for TorchScript/`.pt2` & fixed-size ONNX nets
    (Sapiens, DWPose) for throughput benchmarking.
  - `FaceAdapter` — InsightFace SCRFD detection (buffalo_l/s) → boxes.
  - `UltralyticsAdapter` now auto-selects RT-DETR / FastSAM / SAM, handles **OBB**
    (rotated → axis-aligned) and **classification** (`-cls`) models.
- **Whole-image engine path** (`MosaicEngine.infer_iter_whole`) for `output_kind="whole"`
  adapters: one model input per frame, throughput from large-batch inference.
- **Benchmark harness** (`benchmarks/bench_all.py` + `bench_one.py`) — one process per
  model for uncontested FPS / VRAM / GPU-util / RAM, CUDA + CPU, configs 1×1 / 4×32 /
  9×32. `benchmarks/accuracy.py` — coco128 mAP@0.5, native vs mosaic-tiled.
- **README** — measured benchmark tables (RTX 4060 Laptop) and a tested/supported
  model-families matrix.

## [0.1.0] - 2026-06-14

Initial release.

### Added
- **Mosaic throughput engine** — gutter-padded tiling (`grid`) + batched forward
  passes (`batch`) covering `grid × batch` frames per pass, with centroid-assign +
  clip remapping that eliminates seam duplicates without cross-cell NMS.
- **Pluggable model adapters** — `UltralyticsAdapter` (YOLO/RT-DETR, `.pt`/`.onnx`/
  `.engine`), `OnnxAdapter` (generic YOLO ONNX with built-in letterbox/decode/NMS),
  and `CallableAdapter` (wrap any function). Custom adapters via `register_adapter`.
- **Streaming pipeline** — `VideoPipeline.stream()` / `MosaicEngine.infer_iter()`
  process arbitrarily long videos in constant memory; threaded decode overlaps the GPU.
- **Throughput metrics** — GPU-synced, reporting both inference-only and true
  end-to-end FPS, per-stage timing, and peak GPU memory.
- **CLI** — `mosaix run` / `bench` / `info`, exposing every config knob.
- **Configuration** — fully documented `TileConfig`, `ReaderConfig`, `InferenceConfig`,
  `PipelineConfig` dataclasses.
- **Docs** — architecture, configuration, adapters, and performance/tuning guides.
- **Examples & benchmark harness**, plus a model-free test suite.

### Performance
- YOLO11n on RTX 4060 Laptop (8 GB), multi-minute 240p video, decode included:
  up to **2178 FPS inference-only / 1735 FPS end-to-end** at the `grid=16, batch=24`
  speed preset (cool GPU); ~**1349 / 1174 FPS** at the default `grid=9, batch=32`.
  Comfortably past the 1200 FPS target.
