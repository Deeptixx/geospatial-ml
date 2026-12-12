from __future__ import annotations

from pathlib import Path

import folium
import geopandas as gpd

ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def build_map(region: str, maps_dir: str = "results/maps") -> folium.Map:
    layers = {
        "MODIS burned area (reference)": (Path(maps_dir) / f"{region}_modis.geojson", "#d62728"),
        "dNBR burned area (baseline)": (Path(maps_dir) / f"{region}_dnbr.geojson", "#1f77b4"),
    }
    gdfs = {k: gpd.read_file(p) for k, (p, _) in layers.items() if p.exists()}
    if not gdfs:
        raise FileNotFoundError(f"No polygons for {region}: run python -m scripts.make_polygons")
    nonempty = [g for g in gdfs.values() if len(g)]
    b = nonempty[0].total_bounds if nonempty else [0, 0, 1, 1]
    for g in nonempty[1:]:
        gb = g.total_bounds
        b = [min(b[0], gb[0]), min(b[1], gb[1]), max(b[2], gb[2]), max(b[3], gb[3])]

    m = folium.Map(location=[(b[1] + b[3]) / 2, (b[0] + b[2]) / 2], zoom_start=10, tiles=None)
    folium.TileLayer(ESRI, attr="Esri World Imagery", name="Satellite").add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap", show=False).add_to(m)
    for name, g in gdfs.items():
        colour = layers[name][1]
        if len(g) == 0:
            continue
        folium.GeoJson(
            g.to_json(),
            name=name,
            style_function=lambda _f, c=colour: {"color": c, "weight": 1, "fillColor": c, "fillOpacity": 0.35},
            tooltip=folium.GeoJsonTooltip(fields=["area_km2"], aliases=["Area (km2)"]),
        ).add_to(m)
    m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    folium.LayerControl().add_to(m)
    return m