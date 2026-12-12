from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
from affine import Affine
from pyproj import Transformer
from shapely.geometry import Point

STRATA = {1: "both_burned", 2: "dnbr_only", 3: "modis_only", 0: "neither"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/processed")
    ap.add_argument("--out", default="results/labels")
    ap.add_argument("--per-stratum", type=int, default=25)
    ap.add_argument("--threshold", type=float, default=0.27)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(Path(args.root).glob("*/features.npz")):
        region = f.parent.name
        z = np.load(f)
        names = [str(n) for n in z["names"]]
        transform, crs = Affine(*z["transform"]), str(z["crs"])
        dn = z["X"][..., names.index("dnbr")]
        valid = z["covered"] & z["forest"] & np.isfinite(dn)
        pred, ref = (dn >= args.threshold) & valid, z["label"].astype(bool) & valid
        stratum = np.zeros(dn.shape, dtype="uint8")
        stratum[pred & ref] = 1; stratum[pred & ~ref] = 2; stratum[~pred & ref] = 3
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        for code, name in STRATA.items():
            rr, cc = np.nonzero((stratum == code) & valid)
            if len(rr) == 0:
                continue
            pick = rng.choice(len(rr), min(args.per_stratum, len(rr)), replace=False)
            for k in pick:
                x, y = transform * (cc[k] + 0.5, rr[k] + 0.5)
                lon, lat = to_ll.transform(x, y)
                rows.append({"region": region, "stratum": name, "n_stratum": int(len(rr)),
                             "threshold": args.threshold, "label": "", "geometry": Point(lon, lat)})
    gdf = gpd.GeoDataFrame(rows, crs=4326)
    gdf.insert(0, "id", range(1, len(gdf) + 1))
    gdf.to_file(Path(args.out) / "label_points.gpkg", driver="GPKG")
    gdf.drop(columns="geometry").assign(lon=gdf.geometry.x, lat=gdf.geometry.y).to_csv(
        Path(args.out) / "label_points.csv", index=False)
    print(f"{len(gdf)} points -> {Path(args.out) / 'label_points.gpkg'}")
    print(gdf.groupby(["region", "stratum"]).size())


if __name__ == "__main__":
    main()