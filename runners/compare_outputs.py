"""Compare two output folders image by image (e.g. CPU vs MPS, or a model vs. model+DCTTA).

Files are matched by their path relative to each folder, so group-structured outputs
(<group>/turb/0.png) line up automatically. Images present in only one folder are counted, not compared.

Usage (from the project root):
  python runners/compare_outputs.py results/images/PromptIR/ATSyn_static results/images/PromptIR-DCTTA/ATSyn_static
"""
import argparse
import os

import numpy as np
from PIL import Image

p = argparse.ArgumentParser(description="Compare two output folders image by image")
p.add_argument("a", help="first folder")
p.add_argument("b", help="second folder")
p.add_argument("--per_image", action="store_true", help="print one line per image")
opt = p.parse_args()


def images(root):
    out = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                full = os.path.join(dirpath, f)
                out[os.path.relpath(full, root)] = full
    return out


A, B = images(opt.a), images(opt.b)
common = sorted(set(A) & set(B))
only_a, only_b = len(set(A) - set(B)), len(set(B) - set(A))
if only_a or only_b:
    print(f"(skipping {only_a} images only in the first folder, {only_b} only in the second)")
if not common:
    raise SystemExit("no images in common")

maxes, means, psnrs = [], [], []
for rel in common:
    a = np.asarray(Image.open(A[rel]).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(B[rel]).convert("RGB"), dtype=np.float64)
    if a.shape != b.shape:
        print(f"{rel}: SHAPE MISMATCH {a.shape} vs {b.shape}")
        continue
    d = np.abs(a - b)
    mse = np.mean((a - b) ** 2)
    psnr = float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    maxes.append(d.max()); means.append(d.mean()); psnrs.append(psnr)
    if opt.per_image:
        print(f"{rel}: max {d.max():.0f}  mean {d.mean():.4f}  PSNR(a vs b) {psnr:.1f} dB")

finite = [x for x in psnrs if np.isfinite(x)]
print(f"\n{len(maxes)} images compared")
print(f"max diff: {max(maxes):.0f}   mean diff: {np.mean(means):.4f}   (out of 255)")
print(f"PSNR between the two folders: {np.mean(finite):.1f} dB" if finite else "PSNR: identical images")