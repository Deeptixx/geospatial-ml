from __future__ import annotations

from pathlib import Path

from src.ingest.mapping import build_map

for f in sorted(Path("results/maps").glob("*_modis.geojson")):
    region = f.name.removesuffix("_modis.geojson")
    build_map(region).save(f"results/maps/{region}.html")
    print("saved", f"results/maps/{region}.html")