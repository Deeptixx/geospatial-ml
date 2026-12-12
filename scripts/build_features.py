from __future__ import annotations
import os
# make GDAL retry dropped reads instead of failing immediately
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "10")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("GDAL_HTTP_TIMEOUT", "60")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.tiff")
os.environ.setdefault("VSI_CACHE", "TRUE")


import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from src.ingest import stac_search as ss
from src.ingest.composites import (
    choose_orbit, s1_db, s1_features, s2_features, s2_reflectance, utm_epsg,
)
from src.ingest.reference import modis_burn_mask, tree_mask
import dask

dask.config.set(num_workers=4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("region")
    ap.add_argument("--config", default="configs/regions.yaml")
    ap.add_argument("--resolution", type=int, default=20, help="metres (use 40 if memory is tight)")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--no-s1", action="store_true")
    ap.add_argument("--max-scenes", type=int, default=8)
    ap.add_argument("--no-prev", action="store_true", help="skip the previous-year seasonal baseline")
    args = ap.parse_args()

    cfg = ss.load_regions(args.config)[args.region]
    bbox = cfg["bbox"]
    out = Path(args.out) / args.region
    out.mkdir(parents=True, exist_ok=True)

    cat = ss.open_catalog()
    pre_items = ss.search_s2(cat, bbox, cfg["pre"], max_items=args.max_scenes)
    post_items = ss.search_s2(cat, bbox, cfg["post"], max_items=args.max_scenes)
    print(f"Sentinel-2: {len(pre_items)} pre, {len(post_items)} post scenes")
    if not pre_items or not post_items:
        raise SystemExit("No Sentinel-2 scenes in one window: widen it in configs/regions.yaml")

    pre, n_pre = s2_reflectance(pre_items, bbox, args.resolution)
    post, n_post = s2_reflectance(post_items, bbox, args.resolution)
    feats = s2_features(pre, post)
    # seasonal baseline: the same windows one year earlier
    if not args.no_prev:
        prev_pre_items = ss.search_s2(cat, bbox, shift_year(cfg["pre"]), max_items=args.max_scenes)
        prev_post_items = ss.search_s2(cat, bbox, shift_year(cfg["post"]), max_items=args.max_scenes)
        print(f"Previous year: {len(prev_pre_items)} pre, {len(prev_post_items)} post scenes")
        if not prev_pre_items or not prev_post_items:
            raise SystemExit("No Sentinel-2 scenes in a previous-year window: widen the windows in configs/regions.yaml")
        prev_pre, _ = s2_reflectance(prev_pre_items, bbox, args.resolution)
        prev_post, _ = s2_reflectance(prev_post_items, bbox, args.resolution)
        prev = s2_features(prev_pre, prev_post)
        feats["dnbr_prev"] = prev["dnbr"]
        feats["dnbr_anom"] = feats["dnbr"] - prev["dnbr"]

    if not args.no_s1:
        s1_pre_all = ss.search_s1(cat, bbox, cfg["pre"])
        s1_post_all = ss.search_s1(cat, bbox, cfg["post"])
        orbit = choose_orbit(s1_pre_all, s1_post_all)
        if orbit is None:
            print("Sentinel-1: no orbit direction with scenes in both windows, skipping radar features")
        else:
            s1_pre = [i for i in s1_pre_all if i.properties.get("sat:orbit_state") == orbit]
            s1_post = [i for i in s1_post_all if i.properties.get("sat:orbit_state") == orbit]
            print(f"Sentinel-1 ({orbit}): {len(s1_pre)} pre, {len(s1_post)} post scenes")
            feats.update(s1_features(s1_db(s1_pre, like=pre), s1_db(s1_post, like=pre)))

    print("Computing features (downloads data, can take several minutes)...")
    ds = xr.Dataset(feats).compute()
    names = list(feats)
    X = np.stack([ds[n].values.astype("float32") for n in names], axis=-1)
    gb = pre.odc.geobox
    shape, transform = gb.shape, gb.transform
    crs = f"EPSG:{utm_epsg(bbox)}"
    assert X.shape[:2] == tuple(shape), (X.shape, shape)

    print("Reading MODIS burned-area labels and WorldCover forest mask...")
    label, covered, n_modis = modis_burn_mask(
        bbox, cfg["modis"], cfg["pre"][1], cfg["post"][1], shape, transform, crs
    )
    forest = tree_mask(bbox, shape, transform, crs)
    print(f"MODIS items: {n_modis}; burned pixels: {int(label.sum())}; forest pixels: {int(forest.sum())}")

    np.savez_compressed(
        out / "features.npz",
        X=X, names=np.array(names), label=label.astype("uint8"),
        covered=covered, forest=forest,
        n_pre=n_pre.compute().values.astype("uint8"),
        n_post=n_post.compute().values.astype("uint8"),
        transform=np.array(tuple(transform)[:6], dtype="float64"),
        crs=np.array(crs),
    )
    print(f"Saved {out / 'features.npz'}  ({X.shape[2]} features: {', '.join(names)})")

from datetime import date
def shift_year(window, years=-1):
    out = []
    for d in window:
        dt = date.fromisoformat(d)
        out.append(dt.replace(year=dt.year + years).isoformat())
    return out


if __name__ == "__main__":
    main()