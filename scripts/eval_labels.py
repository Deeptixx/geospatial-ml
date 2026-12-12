from __future__ import annotations

import sys

import geopandas as gpd
import pandas as pd

POS = {
    "both_burned": {"dnbr": 1, "modis": 1},
    "dnbr_only": {"dnbr": 1, "modis": 0},
    "modis_only": {"dnbr": 0, "modis": 1},
    "neither": {"dnbr": 0, "modis": 0},
}


def main(path: str) -> None:
    g = gpd.read_file(path)
    g["label"] = g["label"].astype(str).str.strip().str.lower()
    g = g[g["label"].isin(["burned", "unburned"])]
    print(f"{len(g)} labelled points used")
    rows = []
    for region, gr in g.groupby("region"):
        st = gr.groupby("stratum").agg(n=("n_stratum", "first"), p=("label", lambda s: (s == "burned").mean()),
                                       k=("label", "size"))
        for method in ("dnbr", "modis"):
            pos_n = sum(r.n for s, r in st.iterrows() if POS[s][method])
            tp = sum(r.n * r.p for s, r in st.iterrows() if POS[s][method])
            all_burned = (st["n"] * st["p"]).sum()
            prec = tp / pos_n if pos_n else float("nan")
            rec = tp / all_burned if all_burned else float("nan")
            f1 = 2 * prec * rec / (prec + rec) if prec and rec and (prec + rec) else float("nan")
            rows.append({"region": region, "method": method, "precision": prec, "recall": rec, "f1": f1,
                         "labelled_points": int(st["k"].sum())})
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    out.to_csv("results/metrics/hand_label_accuracy.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/labels/label_points_labelled.gpkg")