"""Measure detection accuracy (mAP@0.5) and the cost of mosaic tiling.

Uses the tiny **coco128** subset (128 labelled COCO images, ~7 MB, auto-downloaded by
Ultralytics) so it runs on-device in seconds and costs almost no disk. For each COCO
box detector it computes mAP@0.5 two ways through the *same* mosaix engine and the
*same* mAP routine, so the only thing that changes is the tiling:

  * ``native``  — one image per model input at full model resolution (640 cell).
  * ``tiled``   — mosaix default 3x3 mosaic (grid=9), 240p cells.

The ratio (``retention``) tells end users how much accuracy the throughput trick
costs on their own hardware. Non-COCO models (faces, taggers, depth, icons) are out
of scope here and use published metrics in the README.

    python benchmarks/accuracy.py --models <dir> --out accuracy.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from mosaix.adapters import auto_adapter
from mosaix.config import InferenceConfig, PipelineConfig, TileConfig
from mosaix.engine import MosaicEngine

# COCO-trained box detectors only (coco128 labels are the 80 COCO classes).
COCO_MODELS = ["yolo11n.pt", "yolo11m.pt", "yolo11x.pt", "yolo11n.onnx", "320n.onnx",
               "rtdetr-l.pt", "yolox_l.onnx", "yolo11m-seg.pt", "yolo11n-seg.pt"]

NATIVE = TileConfig(grid=1, batch=8, cell_width=640, cell_height=640, imgsz_per_cell=640)
TILED = TileConfig(grid=9, batch=32)


def load_coco128():
    """Return [(image_bgr, gt_boxes Nx5 [x1,y1,x2,y2,cls]), ...] for coco128."""
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset("coco128.yaml")
    img_dir = Path(data["path"]) / "images" / "train2017"
    lbl_dir = Path(data["path"]) / "labels" / "train2017"
    samples = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = []
        lbl = lbl_dir / (img_path.stem + ".txt")
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                c, cx, cy, bw, bh = (float(x) for x in p[:5])
                gt.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                           (cx + bw / 2) * w, (cy + bh / 2) * h, int(c)])
        samples.append((img, np.array(gt, np.float32).reshape(-1, 5)))
    return samples


def run_config(adapter_factory, tile, samples):
    """Run all images through the engine at `tile`; return per-image detections
    in original-image pixel coords as a list of (M,6) arrays."""
    cfg = PipelineConfig(tile=tile, inference=InferenceConfig(device="auto", half=True))
    adapter = adapter_factory(tile, cfg.inference)
    engine = MosaicEngine(adapter, cfg)
    engine.warmup()
    cells, sizes = [], []
    for img, _ in samples:
        cells.append(cv2.resize(img, (tile.cell_width, tile.cell_height),
                                interpolation=cv2.INTER_AREA))
        sizes.append(img.shape[1::-1])  # (w, h)
    results = engine.infer_cells(cells)
    dets = []
    for (w, h), fr in zip(sizes, results):
        sx, sy = w / tile.cell_width, h / tile.cell_height
        b = fr.boxes
        if len(b):
            b = b.copy()
            b[:, [0, 2]] *= sx
            b[:, [1, 3]] *= sy
        dets.append(b)
    adapter.close()
    return dets


def map50(all_dets, samples, iou_thr=0.5):
    """Compute mAP@0.5 (mean over classes present in GT) the standard greedy way."""
    # Collect per-class predictions and gt counts.
    preds = {}   # cls -> list of (conf, tp)
    n_gt = {}    # cls -> count
    for dets, (_, gt) in zip(all_dets, samples):
        for g in gt:
            n_gt[int(g[4])] = n_gt.get(int(g[4]), 0) + 1
        used = np.zeros(len(gt), bool)
        order = dets[dets[:, 4].argsort()[::-1]] if len(dets) else dets
        for d in order:
            c = int(d[5])
            gmask = (gt[:, 4] == c) if len(gt) else np.zeros(0, bool)
            best_iou, best_j = 0.0, -1
            for j in np.where(gmask & ~used)[0]:
                i = _iou(d[:4], gt[j, :4])
                if i > best_iou:
                    best_iou, best_j = i, j
            tp = best_iou >= iou_thr
            if tp:
                used[best_j] = True
            preds.setdefault(c, []).append((float(d[4]), bool(tp)))
    # AP per class (all-point interpolation), averaged over classes with GT.
    aps = []
    for c, cnt in n_gt.items():
        pl = sorted(preds.get(c, []), key=lambda x: -x[0])
        if not pl:
            aps.append(0.0)
            continue
        tps = np.array([p[1] for p in pl], float)
        tpc, fpc = np.cumsum(tps), np.cumsum(1 - tps)
        rec = tpc / (cnt + 1e-9)
        prec = tpc / (tpc + fpc + 1e-9)
        aps.append(_ap(rec, prec))
    return float(np.mean(aps)) if aps else 0.0


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + \
        max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
    return inter / (ua + 1e-9)


def _ap(rec, prec):
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "accuracy.json"))
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    samples = load_coco128()
    print(f"coco128: {len(samples)} images", flush=True)
    mdir = Path(args.models)
    names = COCO_MODELS
    if args.only:
        subs = args.only.split(",")
        names = [n for n in names if any(s in n for s in subs)]

    out_path = Path(args.out)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name in names:
        path = mdir / name
        if not path.exists():
            continue
        print(f"\n=== {name} ===", flush=True)
        try:
            def factory(tile, inf, p=path):
                return auto_adapter(str(p), tile, inf)
            nat = map50(run_config(factory, NATIVE, samples), samples)
            til = map50(run_config(factory, TILED, samples), samples)
            row = {"native_map50": round(nat, 4), "tiled_map50": round(til, 4),
                   "retention": round(til / nat, 3) if nat > 0 else None}
            print(f"  native {nat:.3f}  tiled {til:.3f}  retention "
                  f"{row['retention']}", flush=True)
        except Exception as e:
            row = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
            print(f"  ERROR {row['error']}", flush=True)
        results[name] = row
        out_path.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
