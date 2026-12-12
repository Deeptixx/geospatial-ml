"""Find Sentinel-2, Sentinel-1 and MODIS burned-area items for a region.

Regions and date windows come from configs/regions.yaml. Data is read from the
Microsoft Planetary Computer STAC API, which needs no account.
"""
from __future__ import annotations

from pathlib import Path

import planetary_computer as pc
import yaml
from pystac_client import Client

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def load_regions(path: str | Path = "configs/regions.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["regions"]


def open_catalog(sign: bool = True) -> Client:
    """Open the STAC catalog. sign=True signs item assets so they can be read."""
    return Client.open(STAC_URL, modifier=pc.sign_inplace if sign else None)


def _range(window) -> str:
    return f"{window[0]}/{window[1]}"


def search_s2(cat, bbox, window, max_cloud=20, max_items=None):
    items = cat.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=_range(window),
        query={"eo:cloud_cover": {"lt": max_cloud}},
    ).item_collection()
    items = sorted(items, key=lambda i: i.properties.get("eo:cloud_cover", 100))
    return items[:max_items] if max_items else items


def search_s1(cat: Client, bbox, window):
    """Sentinel-1 radiometrically terrain-corrected scenes."""
    return cat.search(
        collections=["sentinel-1-rtc"], bbox=bbox, datetime=_range(window)
    ).item_collection()


def search_modis_burn(bbox, window):
    """MODIS MCD64A1 monthly burned-area items.

    Searched on an unsigned catalog: signing the collection itself failed with a 404
    earlier. Use modis_asset_href() to sign a single asset when you need to read it.
    """
    cat = open_catalog(sign=False)
    return cat.search(
        collections=["modis-64A1-061"], bbox=bbox, datetime=_range(window)
    ).item_collection()


def modis_asset_href(item, key: str = "Burn_Date") -> str:
    """URL of one MODIS asset (a cloud-optimised GeoTIFF), signed if signing works."""
    href = item.assets[key].href
    try:
        return pc.sign(href)
    except Exception as exc:  # signing was flaky for this collection
        print(f"warning: could not sign {key} ({exc}); using the unsigned URL")
        return href
