"""Whole-image models: classification, tagging, and depth through mosaix.

These models emit one result per frame (not boxes), so mosaix batches frames through
them and attaches the result to each FrameResult as `.label`, `.tags`, or `.extra`.

    python examples/whole_image.py yolo11n-cls.pt video.mp4         # classification
    python examples/whole_image.py wd-eva02/model.onnx video.mp4    # multi-label tags
    python examples/whole_image.py depth_anything_v2_small_hf vid.mp4  # depth stats
"""
import sys

import mosaix
from mosaix import InferenceConfig, ReaderConfig, TileConfig


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "yolo11n-cls.pt"
    video = sys.argv[2] if len(sys.argv) > 2 else "video.mp4"

    # Whole-image adapters run one frame per model input, so grid stays 1; batch is
    # the throughput lever.
    pipe = mosaix.VideoPipeline.from_model(
        model,
        tile=TileConfig(grid=1, batch=32),
        reader=ReaderConfig(threaded=True, max_frames=300),
        inference=InferenceConfig(half=True),
    )

    result = pipe.run(video, collect=True)
    print(f"\nProcessed {len(result)} frames @ {result.fps:.0f} FPS e2e "
          f"({result.infer_fps:.0f} infer)")

    for fr in list(result)[:5]:
        if fr.label is not None:
            cid, name, conf = fr.label
            print(f"  frame {fr.index}: class={name} ({conf:.2f})")
        elif fr.tags:
            top = ", ".join(f"{n}:{s:.2f}" for n, s in fr.tags[:5])
            print(f"  frame {fr.index}: tags={top}")
        elif fr.extra:
            print(f"  frame {fr.index}: {fr.extra}")


if __name__ == "__main__":
    main()
