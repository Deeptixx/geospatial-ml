"""Build pre/post Sentinel-2 NBR composites and dNBR for one region.

Usage (from the repo root):
    python scripts/run_dnbr.py bandipur_2019
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from odc.geo.cog import write_cog

from src.ingest import stac_search as ss
from src.ingest.composites import dnbr, nbr_composite


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("region", help="key in configs/regions.yaml")
    ap.add_argument("--config", default="configs/regions.yaml")
    ap.add_argument("--resolution", type=int, default=20, help="metres")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()

    cfg = ss.load_regions(args.config)[args.region]
    bbox = cfg["bbox"]
    out = Path(args.out) / args.region
    out.mkdir(parents=True, exist_ok=True)

    cat = ss.open_catalog()
    pre_items = ss.search_s2(cat, bbox, cfg["pre"])
    post_items = ss.search_s2(cat, bbox, cfg["post"])
    print(f"{args.region}: {len(pre_items)} pre scenes, {len(post_items)} post scenes")
    if not pre_items or not post_items:
        raise SystemExit("No scenes in one window: widen it in configs/regions.yaml")

    print("Building composites (this downloads data, so it can take a few minutes)...")
    nbr_pre, n_pre = nbr_composite(pre_items, bbox, args.resolution)
    nbr_post, n_post = nbr_composite(post_items, bbox, args.resolution)
    d = dnbr(nbr_pre, nbr_post).compute()
    n_pre, n_post = n_pre.compute(), n_post.compute()

    write_cog(d, out / "dnbr.tif", overwrite=True)
    print(f"Saved {out / 'dnbr.tif'}")
    print(
        f"dNBR min/median/max: {float(d.min()):.2f} / {float(d.median()):.2f} / {float(d.max()):.2f}"
    )
    print(
        f"Clear observations per pixel, median: pre {float(n_pre.median()):.0f}, post {float(n_post.median()):.0f}"
    )

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    nbr_pre.compute().plot(ax=ax[0], vmin=-0.2, vmax=0.8, cmap="RdYlGn")
    ax[0].set_title("NBR before")
    nbr_post.compute().plot(ax=ax[1], vmin=-0.2, vmax=0.8, cmap="RdYlGn")
    ax[1].set_title("NBR after")
    d.plot(ax=ax[2], vmin=-0.2, vmax=0.8, cmap="inferno")
    ax[2].set_title("dNBR (before minus after)")
    fig.suptitle(args.region)
    fig.tight_layout()
    fig.savefig(out / "dnbr_preview.png", dpi=120)
    print(f"Saved {out / 'dnbr_preview.png'}")


if __name__ == "__main__":
    main()
