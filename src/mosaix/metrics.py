"""Throughput / latency measurement.

Wall-clock timing with optional CUDA synchronisation so reported FPS reflects work
that has actually finished on the GPU, not just kernels queued. ``torch`` is used
only if present; on a torch-less install everything still works (no GPU sync).
"""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager

try:  # torch is optional — only needed for accurate CUDA timing and mem stats
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None
    _HAS_TORCH = False


def cuda_sync() -> None:
    """Block until all queued CUDA work completes (no-op without torch/CUDA)."""
    if _HAS_TORCH and torch.cuda.is_available():
        torch.cuda.synchronize()


class Meter:
    """Accumulates timed stages and counters, then derives throughput stats."""

    def __init__(self, sync: bool = True):
        self.sync = sync
        self.times = defaultdict(float)   # stage -> seconds
        self.calls = defaultdict(int)     # stage -> count
        self.counters = defaultdict(int)  # name -> total
        self._wall0 = None

    def start(self) -> None:
        """Mark the start of the wall-clock region (for true end-to-end FPS)."""
        if self.sync:
            cuda_sync()
        self._wall0 = time.perf_counter()

    def wall(self) -> float:
        if self._wall0 is None:
            return 0.0
        if self.sync:
            cuda_sync()
        return time.perf_counter() - self._wall0

    @contextmanager
    def stage(self, name: str):
        if self.sync:
            cuda_sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.sync:
                cuda_sync()
            self.times[name] += time.perf_counter() - t0
            self.calls[name] += 1

    def count(self, name: str, n: int = 1) -> None:
        self.counters[name] += n

    def reset_gpu_peak(self) -> None:
        if _HAS_TORCH and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def peak_gpu_mb(self) -> float:
        if _HAS_TORCH and torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e6
        return 0.0

    def summary(self) -> dict:
        frames = self.counters.get("frames", 0)
        infer_s = self.times.get("inference", 0.0)
        wall_s = self.wall()
        out = {
            "frames": frames,
            "stage_times_s": {k: round(v, 4) for k, v in self.times.items()},
            "stage_calls": dict(self.calls),
            "counters": dict(self.counters),
            "peak_gpu_mb": round(self.peak_gpu_mb(), 1),
            "wall_s": round(wall_s, 4),
        }
        if frames and infer_s > 0:
            out["infer_fps"] = round(frames / infer_s, 1)
            out["infer_ms_per_frame"] = round(1000 * infer_s / frames, 4)
        if frames and wall_s > 0:
            out["e2e_fps"] = round(frames / wall_s, 1)
        return out
