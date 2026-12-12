"""Cloud-masked Sentinel-2 composites, NBR and dNBR."""
from __future__ import annotations

import numpy as np
import odc.stac
import xarray as xr

S2_BANDS = ["B08", "B12", "SCL"]
# Scene Classification Layer classes kept: 4 vegetation, 5 bare soil, 6 water, 7 unclassified.
# Dropped: 0 no data, 1 saturated, 2 dark area, 3 cloud shadow, 8-10 cloud, 11 snow.
GOOD_SCL = [4, 5, 6, 7]
# From processing baseline 04.00 (25 Jan 2022) Sentinel-2 values carry a +1000 offset.
BASELINE_CHANGE = np.datetime64("2022-01-25")
OFFSET = 1000


def utm_epsg(bbox) -> int:
    """EPSG code of the UTM zone containing the centre of bbox [w, s, e, n]."""
    lon = (bbox[0] + bbox[2]) / 2
    lat = (bbox[1] + bbox[3]) / 2
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def nbr_composite(items, bbox, resolution: int = 20):
    #Median NBR over all clear observations in items.NBR = (B08 - B12) / (B08 + B12). Returns (nbr, n_clear) where n_clear is the number of clear observations per pixel; low values mean a less reliable composite.

    ds = odc.stac.load(
        items,
        bands=S2_BANDS,
        bbox=bbox,
        crs=f"EPSG:{utm_epsg(bbox)}",
        resolution=resolution,
        resampling={"SCL": "nearest", "*": "bilinear"},
        groupby="solar_day",
        chunks={"x": 1024, "y": 1024},
    )
    clear = ds.SCL.isin(GOOD_SCL) & (ds.B08 > 0) & (ds.B12 > 0)
    offset = xr.where(ds.time >= BASELINE_CHANGE, OFFSET, 0)

    def refl(band):
        return ((ds[band].astype("float32") - offset) / 10000.0).where(clear)

    b08 = refl("B08").chunk({"time": -1}).median("time", skipna=True)
    b12 = refl("B12").chunk({"time": -1}).median("time", skipna=True)
    nbr = (b08 - b12) / (b08 + b12)
    n_clear = clear.sum("time")
    return nbr.rename("nbr"), n_clear.rename("n_clear")


def dnbr(nbr_pre, nbr_post):
    #Differenced NBR: pre minus post. Higher values mean more vegetation loss.
    return (nbr_pre - nbr_post).rename("dnbr")

# Multi-band features for the machine-learning experiments
S2_FEATURE_BANDS = ["B04", "B08", "B11", "B12", "SCL"]
REFL_BANDS = ["B04", "B08", "B11", "B12"]


def s2_reflectance(items, bbox, resolution: int = 20):
    #Median surface reflectance (0-1) of B04, B08, B11, B12 over clear observations.
    ds = odc.stac.load(
        items,
        bands=S2_FEATURE_BANDS,
        bbox=bbox,
        crs=f"EPSG:{utm_epsg(bbox)}",
        resolution=resolution,
        resampling={"SCL": "nearest", "*": "bilinear"},
        groupby="solar_day",
        chunks={"x": 1024, "y": 1024},
    )
    clear = ds.SCL.isin(GOOD_SCL)
    for b in REFL_BANDS:
        clear = clear & (ds[b] > 0)
    offset = xr.where(ds.time >= BASELINE_CHANGE, OFFSET, 0)
    out = {}
    for b in REFL_BANDS:
        r = ((ds[b].astype("float32") - offset) / 10000.0).where(clear)
        out[b] = r.chunk({"time": -1}).median("time", skipna=True)
    return xr.Dataset(out), clear.sum("time").rename("n_clear")


def s2_features(pre, post) -> dict:
    def nbr(r):
        return (r.B08 - r.B12) / (r.B08 + r.B12)

    def ndvi(r):
        return (r.B08 - r.B04) / (r.B08 + r.B04)

    nbr_pre, nbr_post = nbr(pre), nbr(post)
    ndvi_pre, ndvi_post = ndvi(pre), ndvi(post)
    return {
        "nbr_pre": nbr_pre,
        "nbr_post": nbr_post,
        "dnbr": nbr_pre - nbr_post,
        "ndvi_pre": ndvi_pre,
        "ndvi_post": ndvi_post,
        "dndvi": ndvi_pre - ndvi_post,
        "b08_post": post.B08,
        "b11_post": post.B11,
        "b12_post": post.B12,
    }


def choose_orbit(pre_items, post_items):
    #Orbit direction with scenes in both windows and the most scenes overall.
    from collections import Counter

    pre = Counter(i.properties.get("sat:orbit_state") for i in pre_items)
    post = Counter(i.properties.get("sat:orbit_state") for i in post_items)
    both = [o for o in pre if o in post and o is not None]
    if not both:
        return None
    return max(both, key=lambda o: pre[o] + post[o])


def s1_db(items, like):
    #Median Sentinel-1 backscatter in dB (VV, VH) on the same grid as `like`.
    ds = odc.stac.load(
        items,
        bands=["vv", "vh"],
        like=like,
        resampling="average",
        groupby="solar_day",
        chunks={"x": 1024, "y": 1024},
        fail_on_error=False,
    )
    out = {}
    for b in ("vv", "vh"):
        v = ds[b].astype("float32")
        v = v.where(v > 0)
        med = v.chunk({"time": -1}).median("time", skipna=True)
        out[b] = 10.0 * np.log10(med)
    return xr.Dataset(out)


def s1_features(pre_db, post_db) -> dict:
    return {
        "vv_pre": pre_db.vv,
        "vv_post": post_db.vv,
        "dvv": post_db.vv - pre_db.vv,
        "vh_pre": pre_db.vh,
        "vh_post": post_db.vh,
        "dvh": post_db.vh - pre_db.vh,
    }
