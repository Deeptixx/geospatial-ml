from __future__ import annotations

from datetime import date

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

from src.ingest import stac_search as ss

NODATA = -9999


def doy(iso_date: str) -> int:
    return date.fromisoformat(iso_date).timetuple().tm_yday


def modis_burn_mask(bbox, window, fire_start, fire_end, shape, transform, crs):
    #MODIS MCD64A1 burned mask on the dNBR grid. A pixel counts as burned if its MODIS burn day (day of year) falls between
    #fire_start and fire_end (ISO dates, same year). Returns (burned, covered, n_items).
    #MODIS is 500 m, so each MODIS pixel becomes a block of dNBR pixels.
    items = ss.search_modis_burn(bbox, window)
    lo, hi = doy(fire_start), doy(fire_end)
    burned = np.zeros(shape, dtype=bool)
    covered = np.zeros(shape, dtype=bool)
    for it in items:
        href = ss.modis_asset_href(it, "Burn_Date")
        dst = np.full(shape, NODATA, dtype="int16")
        with rasterio.open(href) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=NODATA,
                resampling=Resampling.nearest,
            )
        covered |= dst != NODATA
        burned |= (dst >= lo) & (dst <= hi)
    return burned, covered, len(items)
def tree_mask(bbox, shape, transform, crs):
    #True where ESA WorldCover (2021) says tree cover (class 10), on the dNBR grid.
    cat = ss.open_catalog()
    items = cat.search(collections=["esa-worldcover"], bbox=bbox, datetime="2021").item_collection()
    lc = np.zeros(shape, dtype="uint8")
    for it in items:
        tmp = np.zeros(shape, dtype="uint8")
        with rasterio.open(it.assets["map"].href) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )
        lc = np.where(tmp != 0, tmp, lc)
    return lc == 10