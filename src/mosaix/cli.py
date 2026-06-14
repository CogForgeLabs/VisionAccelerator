"""Command-line interface: ``mosaix``.

Subcommands
-----------
* ``mosaix run``       — run detection over a video, optionally write annotated/JSONL output.
* ``mosaix bench``     — measure throughput (FPS) on a video for a given config.
* ``mosaix info``      — probe a video's resolution / fps / frame count.

Run ``mosaix <subcommand> -h`` for the full flag list. Every TileConfig /
InferenceConfig / ReaderConfig knob is exposed as a flag.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import InferenceConfig, PipelineConfig, ReaderConfig, TileConfig


def _build_config(args) -> PipelineConfig:
    classes = [int(c) for c in args.classes.split(",")] if args.classes else None
    return PipelineConfig(
        tile=TileConfig(
            grid=args.grid,
            batch=args.batch,
            cell_width=args.cell_width,
            cell_height=args.cell_height,
            gutter=args.gutter,
            imgsz_per_cell=args.imgsz_per_cell,
            imgsz_override=args.imgsz,
        ),
        reader=ReaderConfig(
            stride=args.stride,
            max_frames=args.max_frames,
            backend=args.backend,
            threaded=not args.no_threaded,
            queue_size=args.queue_size,
        ),
        inference=InferenceConfig(
            device=args.device,
            half=not args.no_half,
            conf=args.conf,
            iou=args.iou,
            classes=classes,
            warmup=args.warmup,
        ),
        scale_to_source=not args.cell_coords,
    )


def _add_config_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("tiling / batching")
    g.add_argument("--grid", type=int, default=9, help="frames per mosaic (default 9 = 3x3)")
    g.add_argument("--batch", type=int, default=32, help="mosaics per forward pass (default 32)")
    g.add_argument("--cell-width", type=int, default=426, help="cell width px (default 426)")
    g.add_argument("--cell-height", type=int, default=240, help="cell height px (default 240)")
    g.add_argument("--gutter", type=int, default=12, help="gutter px between cells (default 12)")
    g.add_argument("--imgsz-per-cell", type=int, default=256, help="reference imgsz per cell")
    g.add_argument("--imgsz", type=int, default=None, help="force mosaic imgsz (else auto)")

    g = p.add_argument_group("inference")
    g.add_argument("--device", default="auto", help="cuda / cuda:0 / cpu / auto")
    g.add_argument("--no-half", action="store_true", help="disable FP16")
    g.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    g.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    g.add_argument("--classes", default=None, help="comma class ids to keep, e.g. 0,2")
    g.add_argument("--warmup", type=int, default=3, help="warmup forward passes")
    g.add_argument("--backend", default="auto", help="auto|opencv|decord (decode) "
                                                      "/ adapter chosen by extension")

    g = p.add_argument_group("source")
    g.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    g.add_argument("--max-frames", type=int, default=None, help="limit processed frames")
    g.add_argument("--no-threaded", action="store_true", help="disable background decode")
    g.add_argument("--queue-size", type=int, default=256, help="decode queue size")
    g.add_argument("--cell-coords", action="store_true",
                   help="keep boxes in cell space (don't rescale to source)")


def _cmd_info(args) -> int:
    from .io.reader import probe

    info = probe(Path(args.video))
    print(json.dumps(info.__dict__, indent=2))
    return 0


def _cmd_bench(args) -> int:
    from .pipeline import VideoPipeline

    cfg = _build_config(args)
    pipe = VideoPipeline.from_model(args.model, config=cfg)
    print(f"[mosaix] benchmarking {args.model} on {args.video}", file=sys.stderr)
    print(f"[mosaix] tile: {cfg.tile.to_dict()}", file=sys.stderr)
    result = pipe.run(args.video, collect=False)
    stats = result.stats
    print(json.dumps(stats, indent=2))
    print(
        f"\n  e2e: {stats.get('e2e_fps', 0):.1f} FPS   "
        f"infer-only: {stats.get('infer_fps', 0):.1f} FPS   "
        f"frames: {stats.get('frames', 0)}   "
        f"peak GPU: {stats.get('peak_gpu_mb', 0):.0f} MB",
        file=sys.stderr,
    )
    return 0


def _cmd_run(args) -> int:
    from .io.reader import VideoReader
    from .io.writer import AnnotatedVideoWriter, JsonlWriter
    from .pipeline import VideoPipeline

    cfg = _build_config(args)
    pipe = VideoPipeline.from_model(args.model, config=cfg)

    jsonl = JsonlWriter(args.jsonl) if args.jsonl else None
    vwriter = None
    raw_reader = None
    if args.out:
        # We need the source frames to draw on; iterate a parallel raw reader.
        info = VideoReader(args.video, cfg.tile, cfg.reader).info
        size = (info.width, info.height) if not args.cell_coords else (cfg.tile.cell_width, cfg.tile.cell_height)
        vwriter = AnnotatedVideoWriter(args.out, size, fps=info.fps or 30.0, names=pipe.names)
        # Re-decode raw frames in lockstep for annotation.
        raw_cfg = ReaderConfig(stride=cfg.reader.stride, max_frames=cfg.reader.max_frames,
                               backend=cfg.reader.backend, threaded=False)
        raw_reader = iter(_raw_frames(args.video, raw_cfg))

    n = 0
    try:
        for fr in pipe.stream(args.video):
            n += 1
            if jsonl:
                jsonl.write(fr)
            if vwriter is not None:
                frame = next(raw_reader, None)
                if frame is not None:
                    vwriter.write(frame, fr)
    finally:
        if jsonl:
            jsonl.close()
        if vwriter is not None:
            vwriter.close()

    stats = pipe.meter.summary()
    print(json.dumps(stats, indent=2))
    print(f"[mosaix] processed {n} frames @ {stats.get('e2e_fps', 0):.1f} FPS e2e",
          file=sys.stderr)
    return 0


def _raw_frames(video, reader_cfg: ReaderConfig):
    """Full-resolution frames (for annotation), matching the reader's stride."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    stride = max(1, reader_cfg.stride)
    i = out = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                yield frame
                out += 1
                if reader_cfg.max_frames and out >= reader_cfg.max_frames:
                    break
            i += 1
    finally:
        cap.release()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mosaix",
        description="Maximum-throughput video inference for YOLO and any vision model.",
    )
    p.add_argument("--version", action="version", version=f"mosaix {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("run", help="run detection and (optionally) save output")
    pr.add_argument("model", help="weights path (.pt/.onnx/.engine) or model name")
    pr.add_argument("video", help="input video path")
    pr.add_argument("--out", default=None, help="annotated output video path")
    pr.add_argument("--jsonl", default=None, help="write per-frame detections to JSONL")
    _add_config_flags(pr)
    pr.set_defaults(func=_cmd_run)

    pb = sub.add_parser("bench", help="measure throughput (FPS)")
    pb.add_argument("model", help="weights path (.pt/.onnx/.engine) or model name")
    pb.add_argument("video", help="input video path")
    _add_config_flags(pb)
    pb.set_defaults(func=_cmd_bench)

    pi = sub.add_parser("info", help="probe a video's metadata")
    pi.add_argument("video", help="input video path")
    pi.set_defaults(func=_cmd_info)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
