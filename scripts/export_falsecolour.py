from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from affine import Affine

Path("results/labels").mkdir(parents=True, exist_ok=True)
for f in sorted(Path("data/processed").glob("*/features.npz")):
    region = f.parent.name
    z = np.load(f)
    names = [str(n) for n in z["names"]]
    col = lambda n: z["X"][..., names.index(n)]
    b12, b08, ndvi = col("b12_post"), col("b08_post"), col("ndvi_post")
    b04 = b08 * (1 - ndvi) / (1 + ndvi)  # recovered from NDVI = (B08 - B04) / (B08 + B04)
    rgb = np.stack([b12, b08, b04])
    ok = np.isfinite(rgb).all(0)
    img = np.clip(rgb / 0.5, 0, 1)
    img8 = np.where(ok, 1 + img * 254, 0).astype("uint8")  # 0 is reserved for no data
    with rasterio.open(
        f"results/labels/{region}_falsecolour_post.tif", "w", driver="GTiff", height=img8.shape[1],
        width=img8.shape[2], count=3, dtype="uint8", crs=str(z["crs"]), transform=Affine(*z["transform"]),
        nodata=0, compress="deflate",
    ) as dst:
        dst.write(img8)
    print("saved", f"results/labels/{region}_falsecolour_post.tif")