"""Combine per-image metric CSVs (from compute_metrics.py) into results tables.

Table 1: mean ± std of each metric per model.
Table 2: paired change vs. a baseline (default: the degraded input), and % of images improved.
Table 3: paired change from <Model> to <Model>-DCTTA (printed only when DCTTA results exist).

Usage (from the project root):
  python eval/summarize_metrics.py --dataset ATSyn_static
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np

META = {"model", "dataset", "group", "variant", "file"}
LOWER_BETTER = {"lpips", "niqe", "brisque"}
BASE_MODELS = ["PromptIR", "AdaIR", "MoCE-IR", "DOD", "R2R"]
TTA_SUFFIX = "-DCTTA"
DEFAULT_ORDER = ["input"] + [m for b in BASE_MODELS for m in (b, b + TTA_SUFFIX)] + ["DATUM"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics_dir", default="results/metrics")
    p.add_argument("--dataset", required=True)
    p.add_argument("--variant", default="turb", help="turb / blur / tilt")
    p.add_argument("--baseline", default="input", help="model label for Table 2")
    opt = p.parse_args()

    # load every per-image CSV for this dataset
    rows = []
    for path in sorted(glob.glob(os.path.join(opt.metrics_dir, f"*_{opt.dataset}.csv"))):
        with open(path) as fh:
            rows += [r for r in csv.DictReader(fh) if r["variant"] == opt.variant]
    if not rows:
        raise SystemExit(f"no rows for dataset={opt.dataset} variant={opt.variant} in {opt.metrics_dir}")

    metrics = [k for k in rows[0] if k not in META]
    by_model = defaultdict(dict)                     # model -> {group: {metric: value}}
    for r in rows:
        by_model[r["model"]][r["group"]] = {m: float(r[m]) for m in metrics}

    models = [m for m in DEFAULT_ORDER if m in by_model] + sorted(set(by_model) - set(DEFAULT_ORDER))

    # fairness check: every model should be scored on the same images
    counts = {m: len(by_model[m]) for m in models}
    common = set.intersection(*(set(by_model[m]) for m in models))
    if len(set(counts.values())) > 1:
        print(f"WARNING: models scored on different numbers of images {counts}; tables use the {len(common)} common ones\n")
    groups = sorted(common)

    def col(m, met):
        return np.array([by_model[m][g][met] for g in groups])

    def gain_table(pairs, title):
        """pairs: list of (label, before_model, after_model). Positive = after is better."""
        print(f"\n## {title}\n")
        print("| model | " + " | ".join(metrics) + " |")
        print("|---|" + "---|" * len(metrics))
        for label, before, after in pairs:
            cells = []
            for met in metrics:
                d = col(after, met) - col(before, met)
                if met in LOWER_BETTER:
                    d = -d                      # flip so positive always means "better"
                cells.append(f"{d.mean():+.4f} ({100 * (d > 0).mean():.0f}%)")
            print(f"| {label} | " + " | ".join(cells) + " |")

    arrows = {met: ("↓" if met in LOWER_BETTER else "↑") for met in metrics}

    # Table 1: absolute scores
    print(f"## {opt.dataset} / {opt.variant}  (n = {len(groups)} images)\n")
    print("| model | " + " | ".join(f"{met} {arrows[met]}" for met in metrics) + " |")
    print("|---|" + "---|" * len(metrics))
    summary = []
    for m in models:
        cells, rec = [], {"model": m, "n": len(groups)}
        for met in metrics:
            v = col(m, met)
            cells.append(f"{v.mean():.4f} ± {v.std():.4f}")
            rec[f"{met}_mean"], rec[f"{met}_std"] = v.mean(), v.std()
        print(f"| {m} | " + " | ".join(cells) + " |")
        summary.append(rec)

    # Table 2: change vs baseline (default: degraded input)
    if opt.baseline in by_model:
        pairs = [(m, opt.baseline, m) for m in models if m != opt.baseline]
        gain_table(pairs, f"Change vs. {opt.baseline} (positive = better), and % of images improved")

    # Table 3: what DCTTA adds to each model
    tta_pairs = [(b, b, b + TTA_SUFFIX) for b in models if b + TTA_SUFFIX in by_model]
    if tta_pairs:
        gain_table(tta_pairs, f"Gain from DCTTA: <Model>{TTA_SUFFIX} vs. <Model> (positive = better), and % of images improved")

    out = os.path.join(opt.metrics_dir, f"summary_{opt.dataset}_{opt.variant}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"\nsummary written to {out}")


if __name__ == "__main__":
    main()