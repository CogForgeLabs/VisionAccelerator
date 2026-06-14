"""Plug in a non-YOLO / custom model via CallableAdapter.

This example uses a trivial "detector" (a brightness blob finder) to show the
contract without any heavy dependency. Swap `fake_detector` for your real model —
Detectron2, a Transformers detector, a homemade net, anything — as long as it returns
boxes in mosaic pixel coordinates.

    python examples/custom_model.py path/to/video.mp4
"""
import sys

import cv2
import numpy as np

from mosaix import InferenceConfig, TileConfig, VideoPipeline
from mosaix.adapters import CallableAdapter


def fake_detector(mosaics):
    """list[BGR uint8] -> list[(N,6)] boxes in mosaic pixel coords.

    Finds bright blobs and boxes them. Replace this whole function with your model.
    """
    out = []
    for img in mosaics:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < 80:
                continue
            boxes.append([x, y, x + w, y + h, 0.99, 0])  # x1,y1,x2,y2,conf,cls
        out.append(np.array(boxes, np.float32) if boxes else np.zeros((0, 6), np.float32))
    return out


def main():
    video = sys.argv[1] if len(sys.argv) > 1 else "video.mp4"

    tile = TileConfig(grid=9, batch=32)
    infer = InferenceConfig(device="cpu")  # the fake detector runs on CPU
    adapter = CallableAdapter(fake_detector, tile, infer, name="brightness-blobs")

    pipe = VideoPipeline(adapter)
    result = pipe.run(video, collect=False)
    print(f"{result.fps:.0f} FPS end-to-end with a fully custom detector")
    print(pipe.meter.summary())


if __name__ == "__main__":
    main()
