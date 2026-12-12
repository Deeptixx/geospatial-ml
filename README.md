# Burned-area mapping and cross-region transfer in Indian forests

Can a simple spectral index, or a learned model, map burned forest from Sentinel-2, and does it transfer to a region it has never seen? This project builds a reproducible pipeline for three forest-fire events in India, compares a dNBR threshold against Random Forest and XGBoost using leave-one-region-out testing, checks the results against hand-labelled points, and presents everything in an interactive dashboard.

## Regions

| Region | Forest type | Fire period used |
|---|---|---|
| Bandipur, Karnataka (2019) | Dry deciduous | Pre 1-18 Feb, post 5-25 Mar |
| Kumaon, Uttarakhand (2024) | Pine | Pre 15 Mar-20 Apr, post 15 May-10 Jun |
| Similipal, Odisha (2021) | Sal | Pre 15 Jan-10 Feb, post 15 Mar-10 Apr |

Region boxes and date windows were set by hand and are approximate (the Similipal dates were not independently verified). They live in `configs/regions.yaml`.

## Data

- **Sentinel-2 L2A** surface reflectance (Microsoft Planetary Computer): cloud-masked median composites, with the processing-baseline offset applied.
- **MODIS MCD64A1** monthly burned area (500 m): used as reference labels.
- **ESA WorldCover 2021**: forest mask, so all evaluation is on tree-cover pixels.
- Sentinel-1 radar code exists in the repository, but radar fusion has not been evaluated.

## Method

1. Pre-fire and post-fire Sentinel-2 composites at 60 m, using the 4 clearest scenes per window.
2. Eleven features per pixel: NBR (pre, post), dNBR, NDVI (pre, post), dNDVI, post-fire NIR and SWIR bands, and a **seasonal baseline** (dNBR for the same dates one year earlier, and the difference from it), meant to separate fire from normal seasonal change.
3. **Baseline:** a dNBR threshold. **Models:** Random Forest and XGBoost.
4. **Leave-one-region-out evaluation:** train on two regions, test on the third. The decision threshold is tuned only on held-back spatial blocks of the training regions, so the test region is never used for fitting or tuning.
5. Metrics: average precision (AP), F1 and IoU.

## Results

Agreement with MODIS labels, held-out region, forest pixels only:

| Held-out region | Method | AP | F1 | IoU |
|---|---|---|---|---|
| Bandipur | dNBR threshold | 0.71 | 0.62 | 0.45 |
| | Random Forest | 0.67 | 0.65 | 0.48 |
| | XGBoost | 0.62 | 0.41 | 0.26 |
| Uttarakhand | dNBR threshold | 0.22 | 0.19 | 0.10 |
| | Random Forest | 0.15 | 0.19 | 0.10 |
| | XGBoost | 0.17 | 0.22 | 0.12 |
| Similipal | dNBR threshold | 0.21 | 0.23 | 0.13 |
| | Random Forest | 0.18 | 0.26 | 0.15 |
| | XGBoost | 0.17 | 0.27 | 0.16 |
| **Mean** | dNBR threshold | **0.38** | 0.35 | 0.23 |
| | Random Forest | 0.34 | **0.37** | 0.24 |
| | XGBoost | 0.32 | 0.30 | 0.18 |

**Findings**
- A single dNBR threshold remained a strong baseline: highest mean AP. Random Forest was slightly ahead on mean F1 and IoU. The result is mixed, so the learned models do not clearly beat the baseline.
- Adding the seasonal baseline improved both learned models modestly (mean AP up by about 0.04, mean F1 up by about 0.03), mainly on Bandipur and in recall on Similipal, with no effect on Uttarakhand.
- The region mattered more than the model. On Bandipur AP ranged from 0.62 to 0.71; on Uttarakhand and Similipal every method scored between 0.15 and 0.22.
- A threshold or model tuned on two regions transferred unevenly to the third.

## Validation against hand-labelled points

MODIS is itself an imperfect, coarse reference, so scores above measure agreement with MODIS. To check this, 120 points were drawn at random from four groups (dNBR and MODIS both burned, dNBR only, MODIS only, neither) and labelled by eye in QGIS on a post-fire SWIR false-colour image. 99 points were labelled burned or unburned (the rest were marked unsure). Estimates are weighted by group size.

| Region | Labelled points | Method | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Bandipur | 39 | dNBR | 0.97 | 0.13 | 0.22 |
| | | MODIS | 0.50 | 0.16 | 0.24 |
| Uttarakhand | 34 | dNBR | 0.83 | 0.79 | 0.81 |
| | | MODIS | 0.32 | 0.43 | 0.37 |
| Similipal | 26 | dNBR | 0.24 | 0.25 | 0.24 |
| | | MODIS | 0.22 | 0.06 | 0.10 |

In Uttarakhand dNBR agreed far better with the hand labels than MODIS did, so part of the low score against MODIS reflects MODIS's limits as a reference. In Similipal both methods performed poorly. These are small samples (26 to 39 points per region) and recall estimates in particular are very uncertain.

## Dashboard

An interactive Streamlit app: explore a region with a live dNBR threshold slider, view burn-scar polygons on a Folium map, and compare models.

```
streamlit run dashboard/app.py
```

## Reproduce

```
pip install pystac-client planetary-computer odc-stac odc-geo rasterio xarray dask numpy pandas pyyaml matplotlib scikit-learn xgboost geopandas folium pyproj affine streamlit

python -m scripts.build_features bandipur_2019 --resolution 60 --max-scenes 4 --no-s1
python -m scripts.build_features uttarakhand_2024 --resolution 60 --max-scenes 4 --no-s1
python -m scripts.build_features similipal_2021 --resolution 60 --max-scenes 4 --no-s1
python -m scripts.train_loro
python -m scripts.make_polygons
python -m scripts.make_map
streamlit run dashboard/app.py
```

## Repository layout

```
configs/regions.yaml      study regions and date windows
scripts/                  feature building, experiments, maps, labelling helpers
src/ingest/               STAC search, composites, reference labels, mapping
dashboard/app.py          Streamlit app
results/metrics/          result tables
results/maps/             polygons and interactive maps
data/                     downloaded and processed data (not in git)
```

## Limitations

- Reference labels are MODIS (500 m), which is coarse and imperfect, so scores are agreement with MODIS and not accuracy against ground truth.
- The hand-labelled check uses 26 to 39 points per region, labelled by one person from the post-fire image only; estimates are rough.
- Three regions with one fire season each, so results may not generalise further.
- Features are at 60 m using 4 scenes per window, chosen to keep processing time manageable.
- dNBR responds to seasonal leaf-shedding as well as fire, particularly in deciduous forest.
- Region boxes and fire windows are approximate.

## Not done yet

- Sentinel-1 radar fusion (code written, not evaluated).
- Deep-learning segmentation (a small U-Net script is written but was not run or evaluated).
- Google Earth Engine (not used; data are read through open STAC services).
- Confidence intervals and repeated runs for the model comparison.

## Tools

Python, NumPy, pandas, xarray, Rasterio, scikit-learn, XGBoost, GeoPandas, Folium, Streamlit, Matplotlib, QGIS (hand labelling). Data via the Microsoft Planetary Computer STAC API.