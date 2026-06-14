"""Orchestrate per-model benchmarks across every model in a directory.

Each (model, device) pair runs in its OWN subprocess via ``bench_one.py`` so metrics
are uncontested and never polluted by a previously loaded model. Results are merged
into one JSON, written incrementally so a crash never loses earlier work.

    python benchmarks/bench_all.py --models <dir> --video <mp4> --out results.json
    python benchmarks/bench_all.py --models <dir> --video <mp4> --devices cuda,cpu
    python benchmarks/bench_all.py ... --only yolo11,rtdetr   # filter by substring
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Seconds to idle between model subprocesses. Each model runs in its own process
# (strictly one at a time — never run GPU jobs concurrently on a small card, it can
# trip a driver reset), and this pause lets a laptop GPU shed heat between models.
COOLDOWN = 4


def discover(mdir: Path):
    exts = {".pt", ".onnx", ".torchscript", ".pt2", ".engine"}
    out = []
    for p in sorted(mdir.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            out.append(p)
        elif p.is_dir() and (p.name == "insightface" or (p / "config.json").exists()):
            out.append(p)  # InsightFace pack or HF model folder (e.g. depth)
        elif p.is_dir():
            # Pack dir without config.json (e.g. wd-eva02/, pixai/): take its weights.
            # Prefer a full-precision model.onnx over fp16 variants for a fair compare.
            onnx = sorted(p.glob("*.onnx"), key=lambda f: ("fp16" in f.name, f.name))
            if onnx:
                out.append(onnx[0])
    return out


# Per-process wall-clock cap. CPU runs of heavy nets can be pathologically slow;
# a timeout records that ("not viable on CPU") instead of hanging the whole sweep.
TIMEOUT = {"cuda": 1200, "cpu": 360}


def run_model(model: Path, video: str, device: str):
    cmd = [sys.executable, str(HERE / "bench_one.py"),
           "--model", str(model), "--video", video, "--device", device]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=TIMEOUT.get(device, 600))
    except subprocess.TimeoutExpired:
        return {"error": f"timeout (>{TIMEOUT.get(device, 600)}s) — too slow on {device}"}
    sys.stderr.write(proc.stderr)
    for line in proc.stdout.splitlines():
        if line.startswith("__RESULT__"):
            return json.loads(line[len("__RESULT__"):])
    return {"error": f"no result (exit {proc.returncode}): "
                     f"{proc.stdout[-200:]}{proc.stderr[-200:]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=str(HERE / "results.json"))
    ap.add_argument("--devices", default="cuda,cpu")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    entries = discover(Path(args.models))
    if args.only:
        subs = args.only.split(",")
        entries = [p for p in entries if any(s in p.name for s in subs)]
    devices = args.devices.split(",")

    out_path = Path(args.out)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for p in entries:
        # Generic filenames (model.onnx) collide across packs -> qualify with parent.
        label = f"{p.parent.name}/{p.name}" if p.name.startswith("model.") else p.name
        results.setdefault(label, {})
        for device in devices:
            print(f"\n=== {label} [{device}] ===", flush=True)
            results[label][device] = run_model(p, args.video, device)
            out_path.write_text(json.dumps(results, indent=2))
            time.sleep(COOLDOWN)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
