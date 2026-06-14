"""Quickstart: run YOLO on a video at maximum throughput and print the FPS.

    python examples/quickstart.py path/to/model.pt path/to/video.mp4
"""
import sys

import mosaix
from mosaix import InferenceConfig, ReaderConfig, TileConfig


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "yolo11n.pt"
    video = sys.argv[2] if len(sys.argv) > 2 else "video.mp4"

    pipe = mosaix.VideoPipeline.from_model(
        model,
        tile=TileConfig(grid=9, batch=32),          # 3x3 mosaic, 32 per pass
        reader=ReaderConfig(threaded=True),         # overlap decode with GPU
        inference=InferenceConfig(half=True, conf=0.25, classes=[0]),  # person only
    )

    result = pipe.run(video, collect=True)

    print(f"\nProcessed {len(result)} frames")
    print(f"  end-to-end : {result.fps:.0f} FPS")
    print(f"  inference  : {result.infer_fps:.0f} FPS")
    print(f"  detections : {result.total_detections}")
    print(f"  peak GPU   : {result.stats.get('peak_gpu_mb', 0):.0f} MB")

    # Inspect a few frames
    for fr in list(result)[:3]:
        print(f"  frame {fr.index}: {len(fr)} detections")
        for d in fr.detections[:2]:
            print(f"      cls={d.cls} conf={d.conf:.2f} box={tuple(round(v) for v in d.xyxy)}")


if __name__ == "__main__":
    main()
