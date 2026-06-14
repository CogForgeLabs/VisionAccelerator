"""The mosaic inference engine.

Glues the geometry to an adapter: takes already-downscaled cell frames, assembles
them into gutter-padded mosaics, runs them through the model in batches, and remaps
detections back to per-frame cell coordinates.

The engine is model-agnostic and IO-agnostic. It does not decode video and does not
know about source resolutions — that's the :mod:`mosaix.pipeline` layer's job. Use
the engine directly when you already hold frames in memory (e.g. from a custom
source) and want the fastest possible batched detection.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .adapters.base import ModelAdapter
from .config import PipelineConfig
from .geometry import MosaicLayout
from .metrics import Meter
from .results import Detection, FrameResult


class MosaicEngine:
    """Batched, tiled inference over a sequence of cell-sized frames."""

    def __init__(self, adapter: ModelAdapter, config: PipelineConfig | None = None,
                 meter: Meter | None = None):
        self.adapter = adapter
        self.config = config or PipelineConfig()
        self.layout = MosaicLayout(self.config.tile)
        self.meter = meter or Meter()
        # Reusable mosaic buffers (one per slot in a batch) to avoid per-pass allocs.
        self._buffers = [
            np.zeros((self.layout.mh, self.layout.mw, 3), np.uint8)
            for _ in range(self.config.tile.batch)
        ]

    def warmup(self, n: int | None = None) -> None:
        self.adapter.warmup(n)

    def _to_detections(self, boxes: np.ndarray) -> list[Detection]:
        return [Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                          float(b[4]), int(b[5])) for b in boxes]

    def infer_cells(self, cells: list[np.ndarray]) -> list[FrameResult]:
        """Run detection over a list of cell-sized BGR frames.

        Returns one :class:`FrameResult` per input frame, with boxes in **cell
        coordinates** (the pipeline rescales to source resolution if requested).
        """
        n = len(cells)
        results: list[FrameResult] = [FrameResult(index=i) for i in range(n)]
        g = self.config.tile.grid
        batch = self.config.tile.batch
        step = g * batch
        min_side = self.config.min_box_side

        for b0 in range(0, n, step):
            bases: list[int] = []
            mosaics: list[np.ndarray] = []
            for slot, i in enumerate(range(b0, min(b0 + step, n), g)):
                buf = self._buffers[slot] if slot < len(self._buffers) else None
                mosaics.append(self.layout.assemble(cells[i:i + g], out=buf))
                bases.append(i)

            with self.meter.stage("inference"):
                preds = self.adapter.predict_batch(mosaics)
            self.meter.count("frames", min(step, n - b0))

            with self.meter.stage("remap"):
                for j, boxes in enumerate(preds):
                    base = bases[j]
                    n_tiles = min(g, n - base)
                    for t, tb in enumerate(self.layout.remap(boxes, n_tiles, min_side)):
                        results[base + t].detections = self._to_detections(tb)
        return results

    def infer_iter(self, cell_iter: Iterable[np.ndarray]):
        """Streaming variant: consume cells from an iterator, yield FrameResults.

        Buffers exactly one forward-pass worth of frames (``grid * batch``), runs it,
        yields the results, and moves on — so memory stays bounded no matter how long
        the video is. Frame indices are assigned in arrival order.
        """
        g = self.config.tile.grid
        batch = self.config.tile.batch
        step = g * batch
        min_side = self.config.min_box_side

        chunk: list[np.ndarray] = []
        base_index = 0
        for frame in cell_iter:
            chunk.append(frame)
            if len(chunk) == step:
                yield from self._run_chunk(chunk, base_index, g, min_side)
                base_index += len(chunk)
                chunk = []
        if chunk:
            yield from self._run_chunk(chunk, base_index, g, min_side)

    # ---- whole-image (non-box) tasks -----------------------------------
    def infer_iter_whole(self, cell_iter: Iterable[np.ndarray]):
        """Streaming path for whole-image adapters (classify / tags / depth / pose).

        Each cell is fed to the model as its own input (no spatial mosaicking, no box
        remap); throughput comes from batching ``grid * batch`` cells per forward
        pass. The adapter returns one payload dict per cell, which is attached to the
        ``FrameResult`` (keys ``label`` / ``tags`` / ``extra``).
        """
        step = self.config.tile.grid * self.config.tile.batch
        chunk: list[np.ndarray] = []
        base_index = 0
        for frame in cell_iter:
            chunk.append(frame)
            if len(chunk) == step:
                yield from self._run_chunk_whole(chunk, base_index)
                base_index += len(chunk)
                chunk = []
        if chunk:
            yield from self._run_chunk_whole(chunk, base_index)

    def _run_chunk_whole(self, chunk: list[np.ndarray], base_index: int):
        with self.meter.stage("inference"):
            payloads = self.adapter.predict_batch(chunk)
        self.meter.count("frames", len(chunk))
        for k, payload in enumerate(payloads):
            fr = FrameResult(index=base_index + k)
            if isinstance(payload, dict):
                fr.label = payload.get("label")
                fr.tags = payload.get("tags")
                extra = {x: payload[x] for x in payload if x not in ("label", "tags")}
                fr.extra = extra or None
            yield fr

    def _run_chunk(self, chunk: list[np.ndarray], base_index: int, g: int, min_side: float):
        n = len(chunk)
        mosaics: list[np.ndarray] = []
        bases: list[int] = []
        for slot, i in enumerate(range(0, n, g)):
            buf = self._buffers[slot] if slot < len(self._buffers) else None
            mosaics.append(self.layout.assemble(chunk[i:i + g], out=buf))
            bases.append(i)

        with self.meter.stage("inference"):
            preds = self.adapter.predict_batch(mosaics)
        self.meter.count("frames", n)

        out: list[FrameResult | None] = [None] * n
        with self.meter.stage("remap"):
            for j, boxes in enumerate(preds):
                base = bases[j]
                n_tiles = min(g, n - base)
                for t, tb in enumerate(self.layout.remap(boxes, n_tiles, min_side)):
                    fr = FrameResult(index=base_index + base + t)
                    fr.detections = self._to_detections(tb)
                    out[base + t] = fr
        for fr in out:
            if fr is not None:
                yield fr
