"""Optional sinks for results: annotated video and JSONL detections.

These are conveniences for inspecting output; they are never on the throughput
critical path unless you ask for them. Drawing/encoding is far slower than detection,
so enabling the annotated writer will dominate wall-clock — use it for spot checks,
not benchmarking.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..results import FrameResult

# Distinct-ish BGR palette indexed by class id.
_PALETTE = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),
    (49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
    (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),
    (147, 69, 52), (255, 115, 100), (236, 24, 0), (255, 56, 132),
    (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255),
]


def color_for(cls: int) -> tuple:
    return _PALETTE[int(cls) % len(_PALETTE)]


class AnnotatedVideoWriter:
    """Draw detections onto frames and encode an output video."""

    def __init__(self, path, size: tuple, fps: float = 30.0, fourcc: str = "mp4v",
                 names: dict | None = None, thickness: int = 2):
        self.path = str(path)
        self.size = size  # (w, h)
        self.names = names or {}
        self.thickness = thickness
        cc = cv2.VideoWriter_fourcc(*fourcc)
        self.writer = cv2.VideoWriter(self.path, cc, fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"could not open VideoWriter for {self.path}")

    def write(self, frame: np.ndarray, result: FrameResult) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        else:
            frame = frame.copy()
        for d in result.detections:
            c = color_for(d.cls)
            p1 = (int(d.x1), int(d.y1))
            p2 = (int(d.x2), int(d.y2))
            cv2.rectangle(frame, p1, p2, c, self.thickness)
            label = self.names.get(d.cls, str(d.cls))
            txt = f"{label} {d.conf:.2f}"
            cv2.putText(frame, txt, (p1[0], max(0, p1[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class JsonlWriter:
    """Append one JSON object per frame to a ``.jsonl`` file."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8")

    def write(self, result: FrameResult) -> None:
        self._f.write(json.dumps(result.to_dict()) + "\n")

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
