from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `src` can be imported

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.colors import ListedColormap

from src.ingest.mapping import build_map

ROOT = Path("data/processed")
RESULTS = Path("results/metrics")
MAPS = Path("results/maps")
S1_PREFIX = ("vv", "vh", "dvv", "dvh")

st.set_page_config(page_title=" burned-area explorer", layout="wide")
st.title("Burned-area mapping and cross-region transfer")
st.caption("Sentinel-2 optical features compared with MODIS MCD64A1 burned-area labels. "
           "Scores measure agreement with MODIS (500 m), not independent ground truth.")

regions = sorted(p.parent.name for p in ROOT.glob("*/features.npz"))
if not regions:
    st.error("No features found. Run scripts/build_features.py for at least one region first.")
    st.stop()


@st.cache_data(show_spinner="Loading region...")
def load(region: str):
    z = np.load(ROOT / region / "features.npz")
    return {
        "X": z["X"],
        "names": [str(n) for n in z["names"]],
        "y": z["label"].astype(bool),
        "covered": z["covered"],
        "forest": z["forest"],
    }


def scores(pred, ref):
    tp = int((pred & ref).sum())
    fp = int((pred & ~ref).sum())
    fn = int((~pred & ref).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return prec, rec, f1, iou


tab_map, tab_vec, tab_models, tab_about = st.tabs(
    ["Explore a region", "Interactive map", "Model comparison", "About and limitations"])

with tab_map:
    c1, c2, c3 = st.columns([1, 1, 2])
    region = c1.selectbox("Region", regions)
    forest_only = c2.checkbox("Forest pixels only", value=True)
    d = load(region)
    names = d["names"]
    layer = c3.selectbox("Feature layer", names, index=names.index("dnbr") if "dnbr" in names else 0)
    thr = st.slider("dNBR burned threshold", 0.05, 0.80, 0.27, 0.01)

    dn = d["X"][..., names.index("dnbr")]
    valid = d["covered"] & np.isfinite(dn)
    if forest_only:
        valid &= d["forest"]
    pred = (dn >= thr) & valid
    ref = d["y"] & valid
    prec, rec, f1, iou = scores(pred[valid], ref[valid])

    m = st.columns(4)
    m[0].metric("Precision", f"{prec:.2f}")
    m[1].metric("Recall", f"{rec:.2f}")
    m[2].metric("F1", f"{f1:.2f}")
    m[3].metric("IoU", f"{iou:.2f}")

    agree = np.zeros(dn.shape, dtype="uint8")
    agree[pred & ref] = 1
    agree[pred & ~ref] = 2
    agree[~pred & ref] = 3

    st.caption(f"dNBR >= {thr:.2f} flags {int(pred.sum()):,} pixels as burned "
               f"({pred.sum() / max(valid.sum(), 1):.1%} of the area); MODIS marks {int(ref.sum()):,} "
               f"({ref.sum() / max(valid.sum(), 1):.1%}).")
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    val = np.where(valid, d["X"][..., names.index(layer)], np.nan)
    im = ax[0].imshow(val, cmap="inferno")
    ax[0].set_title(layer)
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    ax[1].imshow(np.where(valid, ref, np.nan), cmap="Reds", vmin=0, vmax=1)
    ax[1].set_title("MODIS burned area (reference)")
    ax[2].imshow(np.where(valid, pred, np.nan), cmap="Blues", vmin=0, vmax=1)
    ax[2].set_title(f"dNBR >= {thr:.2f} (changes with the slider)")
    ax[3].imshow(agree, cmap=ListedColormap(["#eeeeee", "#2ca02c", "#d62728", "#1f77b4"]),
                 vmin=0, vmax=3, interpolation="nearest")
    ax[3].set_title("green: both | red: dNBR only | blue: MODIS only")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab_vec:
    maps_ready = sorted(p.name.removesuffix("_modis.geojson") for p in MAPS.glob("*_modis.geojson"))
    if not maps_ready:
        st.info("Run python -m scripts.make_polygons to create the burn-scar polygons.")
    else:
        rv = st.selectbox("Region", maps_ready, key="vec_region")
        st.caption("Burn-scar polygons from the 60 m masks. Toggle layers at top right.")
        components.html(build_map(rv)._repr_html_(), height=620)
        summ = RESULTS / "polygon_summary.csv"
        if summ.exists():
            st.dataframe(pd.read_csv(summ))

with tab_models:
    f = RESULTS / "loro.csv"
    if not f.exists():
        st.info("Run scripts/train_loro.py to produce results/metrics/loro.csv.")
    else:
        res = pd.read_csv(f)
        # radar rows are only meaningful if radar features were actually built
        has_s1 = any(n.startswith(S1_PREFIX) for n in load(regions[0])["names"])
        if not has_s1:
            res = res[res["features"] == "s2"]
            st.caption("Radar (Sentinel-1) features were not built, so only optical results are shown.")
        st.markdown("Each model is trained on two regions and tested on the third, which it never saw. "
                    "The decision threshold is tuned on held-back spatial blocks of the training regions only.")
        fs = st.selectbox("Feature set", sorted(res["features"].unique()))
        sub = res[res["features"] == fs]
        metric = st.radio("Metric", ["ap", "f1", "iou", "precision", "recall"], horizontal=True)
        st.bar_chart(sub.pivot(index="held_out", columns="model", values=metric))
        st.dataframe(sub.round(3))
        st.write("Mean over held-out regions")
        st.dataframe(res.groupby(["features", "model"])[["ap", "f1", "iou"]].mean().round(3))

with tab_about:
    st.markdown("""
**Question.** How well do simple and learned models map burned forest from Sentinel-2, and do they transfer to unseen regions?

**Approach.** Sentinel-2 and MODIS data from the Microsoft Planetary Computer, an ESA WorldCover forest mask, and three fire regions in India. A dNBR threshold is the baseline, compared with Random Forest and XGBoost using leave-one-region-out testing.

**Key findings.**
- In leave-one-region-out testing, a single dNBR threshold remained a strong baseline: mean average precision 0.38, against 0.34 for Random Forest and 0.32 for XGBoost. Random Forest was slightly ahead on mean F1 (0.37 against 0.35).
- Adding a seasonal baseline (dNBR for the same dates one year earlier) improved both learned models modestly, mainly on Bandipur and in recall on Similipal, and made no difference on Uttarakhand.
- The region mattered more than the model. On Bandipur, average precision was 0.62 to 0.71; on Uttarakhand and Similipal every method scored between 0.15 and 0.22.
- A threshold or model tuned on two regions transferred unevenly to the third, which is the central difficulty this project documents.

**Scope and limitations.**
- Reference labels come from MODIS (500 m), so scores are agreement with MODIS and not ground-truth accuracy.
- Fire dates and region boxes were set by hand and are approximate.
- Three regions and one fire season each, so results may not generalise further.
- dNBR responds to seasonal leaf-shedding as well as fire.
- Radar (Sentinel-1) fusion has not been evaluated yet.
""")