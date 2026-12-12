from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from xgboost import XGBClassifier

REGIONS = ["bandipur_2019", "uttarakhand_2024", "similipal_2021"]
BLOCK = 256
S1_PREFIX = ("vv", "vh", "dvv", "dvh")


def load(region, root, forest_only):
    z = np.load(Path(root) / region / "features.npz")
    ok = z["covered"] & (z["forest"] if forest_only else True)
    return {"X": z["X"], "names": [str(n) for n in z["names"]], "y": z["label"].astype(bool), "ok": ok}


def columns(names, fs):
    s1 = [i for i, n in enumerate(names) if n.startswith(S1_PREFIX)]
    s2 = [i for i in range(len(names)) if i not in s1]
    return {"s2": s2, "s1": s1, "s2+s1": s2 + s1}[fs]


def valid_pixels(d, cols):
    ok = d["ok"] & np.isfinite(d["X"][..., cols]).all(-1)
    return np.nonzero(ok)


def is_val(rows, cc):
    return ((rows // BLOCK) * 31 + (cc // BLOCK) * 17) % 5 == 0


def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[np.argmax(f1)])


def metrics(y, s, t):
    pred = s >= t
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "ap": average_precision_score(y, s) if y.any() else np.nan,
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
    }


def make_models(pos_weight):
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=0),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, tree_method="hist",
            n_jobs=-1, random_state=0, eval_metric="logloss"),
    }


def gather(d, rows, cc, idx, cols):
    return d["X"][rows[idx], cc[idx]][:, cols], d["y"][rows[idx], cc[idx]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/processed")
    ap.add_argument("--regions", nargs="+", default=REGIONS)
    ap.add_argument("--n-train", type=int, default=200_000, help="pixels per training region")
    ap.add_argument("--n-val", type=int, default=100_000, help="pixels per training region")
    ap.add_argument("--n-test", type=int, default=2_000_000)
    ap.add_argument("--all-land", action="store_true", help="do not restrict to forest pixels")
    ap.add_argument("--out", default="results/metrics")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    data = {r: load(r, args.root, not args.all_land) for r in args.regions}
    rows_out = []

    for fs in ("s2", "s1", "s2+s1"):
        if any(len(columns(d["names"], fs)) == 0 for d in data.values()):
            print(f"skipping {fs}: no such features")
            continue
        for held in args.regions:
            Xtr, ytr, Xva, yva, dva = [], [], [], [], []
            for r in (x for x in args.regions if x != held):
                d = data[r]
                cols = columns(d["names"], fs)
                rows, cc = valid_pixels(d, cols)
                v = is_val(rows, cc)
                tr = rng.choice(np.flatnonzero(~v), min(args.n_train, int((~v).sum())), replace=False)
                va = rng.choice(np.flatnonzero(v), min(args.n_val, int(v.sum())), replace=False)
                x, y = gather(d, rows, cc, tr, cols); Xtr.append(x); ytr.append(y)
                x, y = gather(d, rows, cc, va, cols); Xva.append(x); yva.append(y)
                dva.append(d["X"][rows[va], cc[va], d["names"].index("dnbr")])
            Xtr, ytr, Xva, yva, dva = map(np.concatenate, (Xtr, ytr, Xva, yva, dva))

            d = data[held]
            cols = columns(d["names"], fs)
            rows, cc = valid_pixels(d, cols)
            te = rng.choice(len(rows), min(args.n_test, len(rows)), replace=False)
            Xte, yte = gather(d, rows, cc, te, cols)
            dte = d["X"][rows[te], cc[te], d["names"].index("dnbr")]
            print(f"[{fs}] held out {held}: train {len(ytr)} px ({ytr.mean():.3%} burned), "
                  f"test {len(yte)} px ({yte.mean():.3%} burned)")

            scores = {"dnbr_threshold": (dva, dte)}
            pos_w = (~ytr).sum() / max(1, ytr.sum())
            for name, model in make_models(pos_w).items():
                model.fit(Xtr, ytr)
                scores[name] = (model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1])

            for name, (sva, ste) in scores.items():
                if name == "dnbr_threshold" and fs != "s2":
                    continue  # the baseline is optical dNBR, so it only belongs in the s2 runs
                t = best_threshold(yva, sva)
                rows_out.append({"features": fs, "held_out": held, "model": name,
                                 "threshold": t, "test_burned_frac": float(yte.mean()),
                                 **metrics(yte, ste, t)})

    res = pd.DataFrame(rows_out)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    suffix = "_allland" if args.all_land else ""
    res.to_csv(Path(args.out) / f"loro{suffix}.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n", res.round(3).to_string(index=False))
    print("\nMean over held-out regions:")
    print(res.groupby(["features", "model"])[["ap", "f1", "iou"]].mean().round(3))


if __name__ == "__main__":
    main()