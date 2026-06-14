"""The mosaic geometry: pack frames into a gutter-padded grid, then remap detections.

This module is the heart of mosaix. It contains no model code at all — just the
coordinate math that lets a single forward pass cover many frames while keeping each
frame's detections cleanly separated.

Two correctness fixes vs. a naive "just tile it" approach:

1. **Gutter padding** between cells. A blank margin around every cell means the
   detector cannot bleed an object from one frame into the neighbouring frame's
   cell, which would otherwise spawn phantom duplicate boxes along the seams.

2. **Centroid assignment + clip**. Every detection is assigned to the single cell
   that contains its centre, then clipped to that cell's rectangle. A box that
   straddles a seam is therefore bound to exactly one frame, never duplicated. No
   cross-cell NMS is needed because adjacent cells are *different frames* — boxes in
   different cells are genuinely different detections.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import TileConfig

_INTERP = {
    "area": cv2.INTER_AREA,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "nearest": cv2.INTER_NEAREST,
}


class MosaicLayout:
    """Stateless geometry helper derived from a :class:`TileConfig`.

    One instance is reused across the whole run; it allocates nothing per call
    except the output mosaic buffer.
    """

    def __init__(self, cfg: TileConfig):
        self.cfg = cfg
        self.grid = cfg.grid
        self.cols = cfg.cols
        self.rows = cfg.rows
        self.cw = cfg.cell_width
        self.ch = cfg.cell_height
        self.p = cfg.gutter
        self.mw = cfg.mosaic_width
        self.mh = cfg.mosaic_height

    # ---- geometry -------------------------------------------------------
    def origin(self, r: int, c: int) -> tuple:
        """Top-left pixel of cell ``(r, c)`` inside the mosaic."""
        return self.p + c * (self.cw + self.p), self.p + r * (self.ch + self.p)

    def cell_of(self, cx: float, cy: float) -> tuple:
        """Grid ``(row, col)`` whose rectangle contains point ``(cx, cy)``."""
        c = min(max(int((cx - self.p) // (self.cw + self.p)), 0), self.cols - 1)
        r = min(max(int((cy - self.p) // (self.ch + self.p)), 0), self.rows - 1)
        return r, c

    # ---- assembly -------------------------------------------------------
    def assemble(self, cells: list[np.ndarray], out: np.ndarray = None) -> np.ndarray:
        """Pack up to ``grid`` cell images (BGR, ``ch x cw``) into one mosaic.

        ``cells`` shorter than ``grid`` leaves the remaining tiles blank (zeros),
        which is exactly what we want for the final ragged batch of a video.
        Pass a reusable ``out`` buffer to avoid per-call allocation.
        """
        if out is None:
            out = np.zeros((self.mh, self.mw, 3), np.uint8)
        else:
            out.fill(0)
        for t, frame in enumerate(cells):
            if t >= self.grid:
                break
            r, c = divmod(t, self.cols)
            x0, y0 = self.origin(r, c)
            out[y0:y0 + self.ch, x0:x0 + self.cw] = frame
        return out

    # ---- remap ----------------------------------------------------------
    def remap(self, boxes: np.ndarray, n_tiles: int, min_side: float = 2.0) -> list[np.ndarray]:
        """Mosaic-space boxes -> per-cell, cell-local boxes.

        Parameters
        ----------
        boxes : ``(M, 6)`` array of ``x1, y1, x2, y2, conf, cls`` in mosaic pixels.
        n_tiles : how many of the ``grid`` cells actually hold a real frame (the last
            mosaic of a video may be partially filled).
        min_side : drop boxes whose clipped width or height is below this.

        Returns a list of length ``n_tiles``; element ``t`` is an ``(N, 6)`` array of
        cell-local boxes for the frame in cell ``t``.
        """
        out: list[list] = [[] for _ in range(n_tiles)]
        if boxes is None or len(boxes) == 0:
            return [np.zeros((0, 6), np.float32) for _ in range(n_tiles)]
        for row in boxes:
            x1, y1, x2, y2, conf, cls = row[0], row[1], row[2], row[3], row[4], row[5]
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            r, c = self.cell_of(cx, cy)
            t = r * self.cols + c
            if t >= n_tiles:
                continue
            x0, y0 = self.origin(r, c)
            lx1 = min(max(x1 - x0, 0.0), self.cw)
            ly1 = min(max(y1 - y0, 0.0), self.ch)
            lx2 = min(max(x2 - x0, 0.0), self.cw)
            ly2 = min(max(y2 - y0, 0.0), self.ch)
            if lx2 - lx1 < min_side or ly2 - ly1 < min_side:
                continue
            out[t].append((lx1, ly1, lx2, ly2, float(conf), float(cls)))
        return [
            np.array(b, np.float32) if b else np.zeros((0, 6), np.float32)
            for b in out
        ]


def resize_cell(frame: np.ndarray, cfg: TileConfig, interpolation: str = "area") -> np.ndarray:
    """Downscale an arbitrary BGR frame to the configured cell size."""
    h, w = frame.shape[:2]
    if (w, h) == (cfg.cell_width, cfg.cell_height):
        return frame
    interp = _INTERP.get(interpolation, cv2.INTER_AREA)
    return cv2.resize(frame, (cfg.cell_width, cfg.cell_height), interpolation=interp)
