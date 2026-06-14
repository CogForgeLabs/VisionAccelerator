"""Benchmark a SINGLE model on one device, then print a JSON result to stdout.

Run as its own process (see ``bench_all.py``) so every model gets clean, uncontested
GPU/RAM measurements with no state left over from a previous model.

Configs (mosaix grid / batch):
  * box detectors      : (1,1) baseline, (4,32) 2x2 mosaic, (9,32) 3x3 mosaic
  * whole-image models : (1,1) baseline, (1,32) batched  (mosaicking is N/A)

    python benchmarks/bench_one.py --model <path> --video <mp4> --device cuda
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading

import psutil

from mosaix import (
    InferenceConfig,
    PipelineConfig,
    ReaderConfig,
    TileConfig,
    VideoPipeline,
)
from mosaix.adapters import auto_adapter

BOX_CONFIGS = [(1, 1), (4, 32), (9, 32)]
WHOLE_CONFIGS = [(1, 1), (1, 32)]
# Frame budgets keep slow nets/CPU runs bounded; FPS stabilises well before these.
FRAMES = {("cuda", "box"): 600, ("cuda", "whole"): 128,
          ("cpu", "box"): 48, ("cpu", "whole"): 24}
SLOW_FPS = 6.0  # below this, stop sweeping further configs for this model+device


class Sampler:
    """Background poller: GPU utilisation (nvidia-smi) + host RSS (psutil)."""

    def __init__(self, gpu=True, period=0.12):
        self.gpu_on = gpu
        self.period = period
        self._stop = threading.Event()
        self.gpu, self.ram = [], []
        self._p = psutil.Process()
        self._t = None

    def _poll(self):
        while not self._stop.is_set():
            if self.gpu_on:
                try:
                    o = subprocess.run(
                        ["nvidia-smi", "--query-gpu=utilization.gpu",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=2)
                    self.gpu.append(float(o.stdout.strip().splitlines()[0]))
                except Exception:
                    pass
            try:
                self.ram.append(self._p.memory_info().rss / 1e6)
            except Exception:
                pass
            self._stop.wait(self.period)

    def __enter__(self):
        self._t = threading.Thread(target=self._poll, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t and self._t.join(timeout=2)

    def stats(self):
        return {
            "gpu_util_mean": round(sum(self.gpu) / len(self.gpu), 1) if self.gpu else None,
            "gpu_util_peak": round(max(self.gpu), 1) if self.gpu else None,
            "ram_peak_mb": round(max(self.ram), 1) if self.ram else None,
        }


def run_one(model, video, grid, batch, device, max_frames):
    half = device.startswith("cuda")
    cfg = PipelineConfig(
        tile=TileConfig(grid=grid, batch=batch),
        reader=ReaderConfig(max_frames=max_frames, threaded=True),
        inference=InferenceConfig(device=device, half=half, conf=0.25),
    )
    pipe = VideoPipeline.from_model(model, config=cfg)
    with Sampler(gpu=device.startswith("cuda")) as s:
        res = pipe.run(video, collect=False)
    st = res.stats
    row = {"grid": grid, "batch": batch, "imgsz": cfg.tile.imgsz,
           "frames_per_pass": cfg.tile.frames_per_pass, "frames": st.get("frames"),
           "e2e_fps": st.get("e2e_fps"), "infer_fps": st.get("infer_fps"),
           "peak_gpu_mb": st.get("peak_gpu_mb")}
    row.update(s.stats())
    name, kind = pipe.adapter.name, pipe.adapter.output_kind
    pipe.close()
    return row, name, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    # Cheap probe for backend / output_kind.
    cfg0 = PipelineConfig()
    a = auto_adapter(args.model, cfg0.tile, cfg0.inference)
    kind = getattr(a, "output_kind", "boxes")
    backend = a.name
    a.close()

    whole = kind == "whole"
    configs = WHOLE_CONFIGS if whole else BOX_CONFIGS
    max_frames = FRAMES[(args.device, "whole" if whole else "box")]

    rows, error = [], None
    for grid, batch in configs:
        try:
            row, backend, kind = run_one(args.model, args.video, grid, batch,
                                         args.device, max_frames)
            rows.append(row)
            print(f"    [{args.device}] grid={grid} batch={batch} -> "
                  f"e2e {row['e2e_fps']} infer {row['infer_fps']} "
                  f"vram {row['peak_gpu_mb']}MB gpu {row['gpu_util_mean']}% "
                  f"ram {row['ram_peak_mb']}MB", file=sys.stderr, flush=True)
            if (row["e2e_fps"] or 0) < SLOW_FPS:
                print("    (slow — stopping sweep)", file=sys.stderr, flush=True)
                break
        except Exception as e:
            error = f"{type(e).__name__}: {str(e)[:200]}"
            print(f"    [{args.device}] grid={grid} batch={batch} FAIL {error}",
                  file=sys.stderr, flush=True)
            break

    best = max(rows, key=lambda r: r["e2e_fps"] or 0) if rows else None
    result = {"backend": backend, "output_kind": kind, "device": args.device,
              "configs": rows, "best": best}
    if error and not rows:
        result["error"] = error
    print("__RESULT__" + json.dumps(result))


if __name__ == "__main__":
    main()
