from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap

from src.ingest import stac_search as ss
from src.ingest.reference import modis_burn_mask,tree_mask


def scores(pred, ref, valid):
    p, r = pred[valid], ref[valid]
    tp = int(np.sum(p & r))
    fp = int(np.sum(p & ~r))
    fn = int(np.sum(~p & r))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "iou": iou}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("region")
    ap.add_argument("--config", default="configs/regions.yaml")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--threshold", type=float, default=0.27, help="dNBR baseline threshold")
    ap.add_argument("--forest-only", action="store_true", help="evaluate on tree-cover pixels only")
    args = ap.parse_args()

    cfg = ss.load_regions(args.config)[args.region]
    out = Path(args.out) / args.region

    with rasterio.open(out / "dnbr.tif") as src:
        d = src.read(1).astype("float32")
        transform, crs = src.transform, src.crs
    pix_km2 = abs(transform.a * transform.e) / 1e6
    valid_d = np.isfinite(d) & (np.abs(d) <= 2)

    ref, covered, n_items = modis_burn_mask(
        cfg["bbox"], cfg["modis"], cfg["pre"][1], cfg["post"][1], d.shape, transform, crs
    )
    valid = valid_d & covered
    tag = "_forest" if args.forest_only else ""
    if args.forest_only:
        valid &= tree_mask(cfg["bbox"], d.shape, transform, crs)
        print(f"Forest pixels kept: {valid.sum()}")
    print(f"{args.region}: {n_items} MODIS items, {valid.sum()} comparable pixels")
    if ref[valid].sum() == 0:
        print("WARNING: MODIS shows no burned pixels in the fire window. Check the dates/bbox.")

    base = scores(d >= args.threshold, ref, valid)
    sweep = {round(float(t), 2): scores(d >= t, ref, valid) for t in np.arange(0.05, 0.85, 0.05)}
    best_t = max(sweep, key=lambda t: sweep[t]["f1"])

    print(f"\nBaseline dNBR >= {args.threshold}: " + ", ".join(f"{k} {v:.3f}" for k, v in base.items()))
    print(f"Best threshold on this region: {best_t}: " + ", ".join(f"{k} {v:.3f}" for k, v in sweep[best_t].items()))
    print(f"Burned area (km2): dNBR {np.sum((d >= args.threshold) & valid) * pix_km2:.1f}, "
          f"MODIS {np.sum(ref & valid) * pix_km2:.1f}")

    (out / "modis_comparison.json").write_text(
        json.dumps({"baseline": base, "threshold": args.threshold, "best_threshold": best_t,
                    "best": sweep[best_t], "sweep": {str(k): v for k, v in sweep.items()}}, indent=2)
    )

    pred = d >= args.threshold
    agree = np.zeros(d.shape, dtype="uint8")
    agree[pred & ref & valid] = 1   # both burned
    agree[pred & ~ref & valid] = 2  # dNBR only
    agree[~pred & ref & valid] = 3  # MODIS only
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(d, vmin=-0.2, vmax=0.8, cmap="inferno"); ax[0].set_title("dNBR")
    ax[1].imshow(np.where(valid, ref, np.nan), cmap="Reds", vmin=0, vmax=1); ax[1].set_title("MODIS burned")
    cmap = ListedColormap(["#eeeeee", "#2ca02c", "#d62728", "#1f77b4"])
    ax[2].imshow(agree, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax[2].set_title("green both | red dNBR only | blue MODIS only")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"{args.region}  (F1 {base['f1']:.2f}, IoU {base['iou']:.2f} at dNBR>={args.threshold})")
    fig.tight_layout()
    fig.savefig(out / f"modis_comparison{tag}.png", dpi=120)
    print(f"Saved {out / f'modis_comparison{tag}.png'}")


if __name__ == "__main__":
    main()