"""Throughput benchmark harness.

Runs a model over a video at one or more configs and reports end-to-end and
inference-only FPS. Use ``--sweep`` to scan a grid of (grid, batch) settings and find
your hardware's peak.

    python benchmarks/benchmark.py --model yolo11n.pt --video long.mp4
    python benchmarks/benchmark.py --model yolo11n.pt --video long.mp4 --sweep
    python benchmarks/benchmark.py --model yolo11n.pt --video long.mp4 \
        --grid 16 --batch 24 --classes 0 --out results.json
"""
import argparse
import json
import sys
from pathlib import Path

from mosaix import (
    InferenceConfig,
    PipelineConfig,
    ReaderConfig,
    TileConfig,
    VideoPipeline,
)
from mosaix.io.reader import probe

SWEEP = [(9, 32), (9, 48), (9, 64), (4, 64), (16, 24), (16, 32), (4, 32)]


def run_one(model, video, grid, batch, classes, stride, max_frames, half):
    cfg = PipelineConfig(
        tile=TileConfig(grid=grid, batch=batch),
        reader=ReaderConfig(stride=stride, max_frames=max_frames, threaded=True),
        inference=InferenceConfig(device="auto", half=half, conf=0.25, classes=classes),
    )
    pipe = VideoPipeline.from_model(model, config=cfg)
    res = pipe.run(video, collect=False)
    s = res.stats
    return {
        "grid": grid, "batch": batch, "imgsz": cfg.tile.imgsz,
        "frames_per_pass": cfg.tile.frames_per_pass,
        "frames": s.get("frames"), "e2e_fps": s.get("e2e_fps"),
        "infer_fps": s.get("infer_fps"), "peak_gpu_mb": s.get("peak_gpu_mb"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--grid", type=int, default=9)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--classes", default=None, help="comma class ids, e.g. 0")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-half", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="scan many (grid,batch)")
    ap.add_argument("--out", default=None, help="write results JSON")
    args = ap.parse_args()

    classes = [int(c) for c in args.classes.split(",")] if args.classes else None
    half = not args.no_half

    info = probe(Path(args.video))
    print(f"video: {info.width}x{info.height}  {info.frame_count} frames  {info.fps:.1f} fps")
    print(f"model: {args.model}\n")

    configs = SWEEP if args.sweep else [(args.grid, args.batch)]
    rows = []
    print(f"{'grid':>4} {'batch':>5} {'imgsz':>5} {'f/pass':>6} "
          f"{'frames':>7} {'e2e':>7} {'infer':>7} {'gpuMB':>6}")
    print("-" * 56)
    for grid, batch in configs:
        try:
            r = run_one(args.model, args.video, grid, batch, classes,
                        args.stride, args.max_frames, half)
        except Exception as e:  # OOM etc. — record and continue
            print(f"{grid:>4} {batch:>5}   skipped: {type(e).__name__}: {e}",
                  file=sys.stderr)
            continue
        rows.append(r)
        print(f"{r['grid']:>4} {r['batch']:>5} {r['imgsz']:>5} "
              f"{r['frames_per_pass']:>6} {r['frames']:>7} "
              f"{r['e2e_fps']:>7.0f} {r['infer_fps']:>7.0f} {r['peak_gpu_mb']:>6.0f}")

    if rows:
        best = max(rows, key=lambda r: r["e2e_fps"] or 0)
        print(f"\nbest e2e: grid={best['grid']} batch={best['batch']} "
              f"-> {best['e2e_fps']:.0f} FPS (infer {best['infer_fps']:.0f})")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"video": info.__dict__, "model": args.model, "results": rows}, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
