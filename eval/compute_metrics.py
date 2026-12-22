"""Compute image-quality metrics for restored outputs against ATSyn-style ground truth.

Layout assumed (matches the runners' output structure):
  pred_root/<group>/<variant>/<frame>.png   e.g. results/images/PromptIR/ATSyn_static/<group>/turb/0.png
  gt_root/<group>/gt.jpg                    e.g. datasets/ATSyn_static/test_static/<group>/gt.jpg

Score the degraded input itself (the "do nothing" baseline) by pointing --pred_root at the dataset:
  --pred_root datasets/ATSyn_static/test_static --name input --dataset ATSyn_static

Writes one CSV row per image (so results can later be grouped by turbulence strength, variant, etc.)
and prints the mean and std of each metric.
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import pyiqa
import torch
from PIL import Image
from tqdm import tqdm

FR = ["psnr", "ssim", "cw_ssim", "lpips"]   # full-reference: need GT
NR = ["niqe", "brisque", "musiq"]           # no-reference: output only


def load(path):
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)   # [1,3,H,W] in [0,1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred_root", required=True, help="folder of outputs (or dataset folder for the input baseline)")
    p.add_argument("--gt_root", required=True, help="dataset folder containing <group>/gt.jpg")
    p.add_argument("--pattern", default="*/turb/0.png", help="glob relative to pred_root (quote it!)")
    p.add_argument("--gt_name", default="gt.jpg", help="GT filename inside each group folder")
    p.add_argument("--name", default=None, help="model label (default: parent folder of pred_root)")
    p.add_argument("--dataset", default=None, help="dataset label (default: pred_root folder name)")
    p.add_argument("--metrics", nargs="+", default=FR + NR)
    p.add_argument("--y_channel", action="store_true", help="PSNR/SSIM on luminance (Y) instead of RGB")
    p.add_argument("--out", default=None, help="CSV path (default: results/metrics/<name>_<dataset>.csv)")
    opt = p.parse_args()

    pred_root, gt_root = Path(opt.pred_root), Path(opt.gt_root)
    name = opt.name or pred_root.parent.name
    dataset = opt.dataset or pred_root.name
    out = Path(opt.out or f"results/metrics/{name}_{dataset}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(os.environ.get("DEVICE", "cpu"))
    print(f"model={name}  dataset={dataset}  device={device}  y_channel={opt.y_channel}")

    files = sorted(pred_root.glob(opt.pattern))
    if not files:
        raise FileNotFoundError(f"No files matched {pred_root / opt.pattern}")
    print(f"{len(files)} images")

    # explicit PSNR/SSIM colour setting so it's recorded, not left to library defaults
    kw = {"psnr": {"test_y_channel": opt.y_channel}, "ssim": {"test_y_channel": opt.y_channel}}
    metrics = {m: pyiqa.create_metric(m, device=device, **kw.get(m, {})) for m in opt.metrics}
    need_gt = any(m in FR for m in metrics)

    rows, skipped = [], 0
    with torch.no_grad():
        for f in tqdm(files):
            rel = f.relative_to(pred_root)
            group = rel.parts[0]
            variant = rel.parts[1] if len(rel.parts) > 2 else ""
            row = {"model": name, "dataset": dataset, "group": group, "variant": variant, "file": str(rel)}

            x = load(f).to(device)
            gt = None
            if need_gt:
                gt_path = gt_root / group / opt.gt_name
                if not gt_path.exists():
                    print(f"  missing GT, skipping: {gt_path}")
                    skipped += 1
                    continue
                gt = load(gt_path).to(device)
                if gt.shape != x.shape:
                    raise ValueError(f"size mismatch for {rel}: output {tuple(x.shape)} vs GT {tuple(gt.shape)}")

            for m, fn in metrics.items():
                v = fn(x, gt) if m in FR else fn(x)
                row[m] = float(v.item())
            rows.append(row)

    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nwrote {len(rows)} rows to {out}" + (f"  ({skipped} skipped: no GT)" if skipped else ""))
    print(f"{'metric':<10}{'mean':>10}{'std':>10}   better")
    for m, fn in metrics.items():
        vals = np.array([r[m] for r in rows])
        arrow = "lower" if getattr(fn, "lower_better", False) else "higher"
        print(f"{m:<10}{vals.mean():>10.4f}{vals.std():>10.4f}   {arrow}")


if __name__ == "__main__":
    main()