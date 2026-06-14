"""High-level, batteries-included video inference pipeline.

This is the layer most users touch. It wires a video source (streaming, threaded
decode) to the :class:`~mosaix.engine.MosaicEngine` and an adapter, rescales boxes to
source resolution, optionally writes annotated output, and reports true end-to-end
throughput.

Quick start
-----------
>>> from mosaix import VideoPipeline
>>> pipe = VideoPipeline.from_model("yolo11n.pt")     # any YOLO/ONNX/callable
>>> result = pipe.run("long_video.mp4")
>>> print(result.fps, "FPS,", result.total_detections, "detections")

Streaming (constant memory, process results as they arrive)
-----------------------------------------------------------
>>> pipe = VideoPipeline.from_model("yolo11n.pt")
>>> for frame_result in pipe.stream("long_video.mp4"):
...     handle(frame_result)            # bounded memory regardless of length
>>> print(pipe.meter.summary())
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Callable

from .adapters import ModelAdapter, auto_adapter
from .config import InferenceConfig, PipelineConfig, ReaderConfig, TileConfig
from .engine import MosaicEngine
from .io.reader import VideoReader
from .metrics import Meter
from .results import FrameResult, RunResult


class VideoPipeline:
    """End-to-end: video -> downscaled cells -> mosaics -> model -> per-frame boxes."""

    def __init__(self, adapter: ModelAdapter, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.adapter = adapter
        self.meter = Meter()
        self.engine = MosaicEngine(adapter, self.config, self.meter)

    # ---- constructors ---------------------------------------------------
    @classmethod
    def from_model(
        cls,
        weights,
        *,
        config: PipelineConfig | None = None,
        tile: TileConfig | None = None,
        reader: ReaderConfig | None = None,
        inference: InferenceConfig | None = None,
        backend: str = "auto",
        **adapter_kwargs,
    ) -> VideoPipeline:
        """Build a pipeline from weights (``.pt``/``.onnx``/``.engine``) or a callable.

        Any of the sub-configs can be passed to override defaults; ``config`` takes
        precedence over the individual pieces if both are given.
        """
        cfg = config or PipelineConfig(
            tile=tile or TileConfig(),
            reader=reader or ReaderConfig(),
            inference=inference or InferenceConfig(),
        )
        adapter = auto_adapter(weights, cfg.tile, cfg.inference, backend=backend,
                               **adapter_kwargs)
        return cls(adapter, cfg)

    # ---- model class names (for nice labels) ----------------------------
    @property
    def names(self) -> dict:
        model = getattr(self.adapter, "model", None)
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            return names
        if isinstance(names, (list, tuple)):
            return {i: n for i, n in enumerate(names)}
        return {}

    # ---- scaling --------------------------------------------------------
    def _scaler(self, source_size: tuple):
        """Return a function that rescales cell-space boxes to source resolution."""
        sw, sh = source_size
        sx = sw / self.config.tile.cell_width
        sy = sh / self.config.tile.cell_height

        def scale(fr: FrameResult) -> FrameResult:
            fr.source_size = source_size
            if not self.config.scale_to_source:
                return fr
            for d in fr.detections:
                d.x1 *= sx
                d.x2 *= sx
                d.y1 *= sy
                d.y2 *= sy
            return fr

        return scale

    # ---- streaming run --------------------------------------------------
    def stream(
        self,
        video: str | Path,
        on_result: Callable[[FrameResult], None] | None = None,
    ) -> Iterator[FrameResult]:
        """Yield a :class:`FrameResult` per frame as the video is processed.

        Memory stays bounded (one forward pass + the decode queue), so this handles
        arbitrarily long videos. The first time you iterate, the model is warmed up.
        """
        reader = VideoReader(video, self.config.tile, self.config.reader)
        scale = self._scaler(reader.source_size)
        self.meter.reset_gpu_peak()
        self.adapter.warmup()
        self.meter.start()
        whole = getattr(self.adapter, "output_kind", "boxes") == "whole"
        infer = self.engine.infer_iter_whole if whole else self.engine.infer_iter
        for fr in infer(iter(reader)):
            fr = scale(fr)
            if on_result is not None:
                on_result(fr)
            yield fr

    # ---- collected run --------------------------------------------------
    def run(
        self,
        video: str | Path,
        on_result: Callable[[FrameResult], None] | None = None,
        collect: bool = True,
    ) -> RunResult:
        """Process a whole video and return a :class:`RunResult` with stats.

        Set ``collect=False`` to avoid storing every FrameResult (use ``on_result``
        for side effects instead) when you only care about throughput / streaming out.
        """
        frames = []
        for fr in self.stream(video, on_result=on_result):
            if collect:
                frames.append(fr)
        stats = self.meter.summary()
        stats["adapter"] = self.adapter.name
        stats["config"] = self.config.to_dict()
        return RunResult(frames=frames, stats=stats)

    def close(self) -> None:
        self.adapter.close()
