"""Result containers returned by the pipeline.

Kept deliberately lightweight (NumPy + dataclasses, no torch) so results are cheap
to move between threads, serialise to JSON, and consume from any environment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    """One detected object, in the coordinate space of its source frame.

    Coordinates are absolute pixels: cell space if ``scale_to_source`` is off,
    otherwise the original video resolution.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int

    @property
    def xyxy(self) -> tuple:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def xywh(self) -> tuple:
        return (self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def to_dict(self) -> dict:
        return {
            "bbox": [self.x1, self.y1, self.x2, self.y2],
            "conf": self.conf,
            "cls": self.cls,
        }


@dataclass
class FrameResult:
    """Detections for a single video frame."""

    #: Index of this frame in the (post-stride) output sequence.
    index: int
    #: Detections in this frame.
    detections: list[Detection] = field(default_factory=list)
    #: Original (width, height) of the source frame, if known.
    source_size: tuple | None = None
    #: Top-1 classification result ``(cls_id, name, conf)`` for classifier models.
    label: tuple | None = None
    #: Multi-label tags ``[(name, score), ...]`` for tagger models.
    tags: list | None = None
    #: Free-form per-frame payload for non-box tasks (depth stats, pose, raw output).
    extra: dict | None = None

    def __len__(self) -> int:
        return len(self.detections)

    @property
    def boxes(self) -> np.ndarray:
        """All detections as an ``(N, 6)`` array: x1, y1, x2, y2, conf, cls."""
        if not self.detections:
            return np.zeros((0, 6), dtype=np.float32)
        return np.array(
            [[d.x1, d.y1, d.x2, d.y2, d.conf, d.cls] for d in self.detections],
            dtype=np.float32,
        )

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "source_size": list(self.source_size) if self.source_size else None,
            "detections": [d.to_dict() for d in self.detections],
            "label": list(self.label) if self.label else None,
            "tags": self.tags,
            "extra": self.extra,
        }


@dataclass
class RunResult:
    """Aggregate of a whole-video run: per-frame results plus throughput stats."""

    frames: list[FrameResult] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self):
        return iter(self.frames)

    @property
    def fps(self) -> float:
        """End-to-end frames per second (decode + mosaic + inference + remap)."""
        return float(self.stats.get("e2e_fps", 0.0))

    @property
    def infer_fps(self) -> float:
        """Inference-only frames per second (GPU forward passes), decode excluded."""
        return float(self.stats.get("infer_fps", 0.0))

    @property
    def total_detections(self) -> int:
        return sum(len(f) for f in self.frames)

    def to_dict(self) -> dict:
        return {
            "stats": self.stats,
            "frames": [f.to_dict() for f in self.frames],
        }
