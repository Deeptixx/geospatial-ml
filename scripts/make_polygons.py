from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from rasterio import features
from shapely.geometry import shape


def mask_to_polygons(mask, transform, crs, min_km2, simplify_m):
    geoms = [
        shape(g)
        for g, v in features.shapes(mask.astype("uint8"), mask=mask, transform=transform)
        if v == 1
    ]
    gdf = gpd.GeoDataFrame(geometry=geoms, crs=crs)
    if gdf.empty:
        gdf["area_km2"] = []
        return gdf
    gdf["area_km2"] = gdf.area / 1e6  # CRS is UTM, so units are metres
    gdf = gdf[gdf.area_km2 >= min_km2].copy()
    gdf["geometry"] = gdf.geometry.simplify(simplify_m)
    return gdf.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/processed")
    ap.add_argument("--maps", default="results/maps")
    ap.add_argument("--metrics", default="results/metrics")
    ap.add_argument("--threshold", type=float, default=0.27)
    ap.add_argument("--min-km2", type=float, default=0.05, help="drop smaller polygons")
    ap.add_argument("--simplify", type=float, default=30.0, help="metres")
    args = ap.parse_args()

    Path(args.maps).mkdir(parents=True, exist_ok=True)
    Path(args.metrics).mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(Path(args.root).glob("*/features.npz")):
        region = f.parent.name
        z = np.load(f)
        names = [str(n) for n in z["names"]]
        transform, crs = Affine(*z["transform"]), str(z["crs"])
        dn = z["X"][..., names.index("dnbr")]
        valid = z["covered"] & z["forest"] & np.isfinite(dn)
        modis = mask_to_polygons(z["label"].astype(bool) & valid, transform, crs, args.min_km2, args.simplify)
        pred = mask_to_polygons((dn >= args.threshold) & valid, transform, crs, args.min_km2, args.simplify)

        overlap = np.nan
        if len(modis) and len(pred):
            inter = gpd.overlay(modis[["geometry"]], pred[["geometry"]], how="intersection")
            overlap = float(inter.area.sum() / 1e6)
        m_area, p_area = float(modis.area_km2.sum()), float(pred.area_km2.sum())
        rows.append({
            "region": region,
            "modis_polygons": len(modis), "modis_area_km2": round(m_area, 1),
            "dnbr_polygons": len(pred), "dnbr_area_km2": round(p_area, 1),
            "overlap_km2": round(overlap, 1),
            "share_of_modis_covered": round(overlap / m_area, 3) if m_area else np.nan,
            "share_of_dnbr_on_modis": round(overlap / p_area, 3) if p_area else np.nan,
        })
        modis.to_crs(4326).to_file(Path(args.maps) / f"{region}_modis.geojson", driver="GeoJSON")
        pred.to_crs(4326).to_file(Path(args.maps) / f"{region}_dnbr.geojson", driver="GeoJSON")
        print(f"{region}: {len(modis)} MODIS polygons, {len(pred)} dNBR polygons")

    out = pd.DataFrame(rows)
    out.to_csv(Path(args.metrics) / "polygon_summary.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()