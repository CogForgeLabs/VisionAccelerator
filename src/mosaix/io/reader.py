"""Video frame sourcing with optional background decoding.

For true end-to-end throughput on long videos the GPU must never wait on the CPU's
video decoder. :class:`VideoReader` decodes + downscales on a worker thread and hands
ready-to-mosaic cell frames to the consumer through a bounded queue, so decode time
overlaps inference time. Without threading it falls back to a simple generator.

OpenCV is the default backend (always available). If ``decord`` is installed and the
backend is ``"auto"`` or ``"decord"``, it is used for faster seeking/decoding.
"""
from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import ReaderConfig, TileConfig
from ..geometry import resize_cell


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int  # as reported by the container (may be approximate)

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def probe(video: Path) -> VideoInfo:
    """Read basic metadata without decoding the whole file."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {video}")
    info = VideoInfo(
        path=str(video),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(cap.get(cv2.CAP_PROP_FPS)) or 0.0,
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    return info


class VideoReader:
    """Yield cell-sized BGR frames from a video, optionally on a background thread."""

    _SENTINEL = object()

    def __init__(self, video, tile: TileConfig, reader: ReaderConfig):
        self.video = Path(video)
        self.tile = tile
        self.cfg = reader
        self.info = probe(self.video)
        self._backend = self._choose_backend(reader.backend)

    def _choose_backend(self, backend: str) -> str:
        if backend in ("opencv", "cv2"):
            return "opencv"
        if backend == "decord":
            return "decord"
        # auto
        try:
            import decord  # noqa: F401
            return "decord"
        except Exception:
            return "opencv"

    # ---- raw frame iteration (full resolution) --------------------------
    def _iter_raw_opencv(self) -> Iterator[np.ndarray]:
        cap = cv2.VideoCapture(str(self.video))
        stride = max(1, self.cfg.stride)
        max_frames = self.cfg.max_frames
        i = out = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % stride == 0:
                    yield frame
                    out += 1
                    if max_frames and out >= max_frames:
                        break
                i += 1
        finally:
            cap.release()

    def _iter_raw_decord(self) -> Iterator[np.ndarray]:
        import decord

        decord.bridge.set_bridge("native")
        vr = decord.VideoReader(str(self.video))
        stride = max(1, self.cfg.stride)
        total = len(vr)
        idxs = list(range(0, total, stride))
        if self.cfg.max_frames:
            idxs = idxs[: self.cfg.max_frames]
        # decode in modest chunks to keep memory bounded
        chunk = 64
        for s in range(0, len(idxs), chunk):
            batch = vr.get_batch(idxs[s:s + chunk]).asnumpy()  # RGB
            for f in batch:
                yield cv2.cvtColor(f, cv2.COLOR_RGB2BGR)

    def _iter_raw(self) -> Iterator[np.ndarray]:
        if self._backend == "decord":
            try:
                yield from self._iter_raw_decord()
                return
            except Exception:
                pass  # fall back mid-failure
        yield from self._iter_raw_opencv()

    # ---- cell frames (downscaled) ---------------------------------------
    def _iter_cells_sync(self) -> Iterator[np.ndarray]:
        for frame in self._iter_raw():
            yield resize_cell(frame, self.tile, self.cfg.interpolation)

    def _iter_cells_threaded(self) -> Iterator[np.ndarray]:
        q: queue.Queue = queue.Queue(maxsize=self.cfg.queue_size)
        err = {}

        def worker():
            try:
                for frame in self._iter_raw():
                    q.put(resize_cell(frame, self.tile, self.cfg.interpolation))
            except Exception as e:  # surface decode errors to the consumer
                err["e"] = e
            finally:
                q.put(self._SENTINEL)

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        while True:
            item = q.get()
            if item is self._SENTINEL:
                break
            yield item
        t.join()
        if "e" in err:
            raise err["e"]

    def __iter__(self) -> Iterator[np.ndarray]:
        if self.cfg.threaded:
            return self._iter_cells_threaded()
        return self._iter_cells_sync()

    @property
    def source_size(self) -> tuple:
        return (self.info.width, self.info.height)
