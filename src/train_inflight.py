"""In-flight model: for a plane that has ALREADY DEPARTED, will it land 15+ minutes late, and by how much?

Once a flight has left the gate its departure delay is known, which makes arrival delay far more
predictable. Features = schedule + actual departure delay + weather at origin (departure hour)
and destination (arrival hour). Nothing after departure (taxi-out, wheels-off, airborne time) is used,
so it works from the first minute the plane leaves.

Same split as the other experiments: 1M Jan-Sep training flights, early stopping on a September
slice, test = all Oct-Dec 2017 flights.  The deployed models are then refit on 1.15M flights from all months.

Needs:  clone of github.com/bharathirajatut/flights-dataset (raw 2017 zips), data/weather_2017.csv.gz
Run:    python src/train_inflight.py --src path/to/flights-dataset
Writes: models/model_inflight.joblib, reports/metrics_inflight.json
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

from dayof_experiment import load_raw
from features import CATEGORICAL, FEATURES, TARGET, build_features
from learning_curve import BASE
from train import best_threshold
from weather import WEATHER_FEATURES, add_weather, prepare_weather

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    a = ap.parse_args()
    t0 = time.time()
    allf = load_raw(a.src)
    raw = allf[(allf.Cancelled == 0) & (allf.Diverted == 0) & allf.ArrDel15.notna() & allf.DepDelay.notna()].reset_index(drop=True)
    y = raw[TARGET].values.astype(np.int8)
    minutes = raw["ArrDelay"].clip(-60, 300).values.astype("float32")
    X = add_weather(build_features(raw), raw, prepare_weather(pd.read_csv(ROOT / "data" / "weather_2017.csv.gz")))
    wx = [f for f in WEATHER_FEATURES if X.loc[X.Month <= 9, f].nunique(dropna=True) > 1]
    X["DepDelay"] = raw["DepDelay"].clip(-60, 600).values
    cols = FEATURES + ["DepDelay"] + wx
    X = X[cols]
    num = [c for c in cols if c not in CATEGORICAL]
    X[num] = X[num].astype("float32")
    cats = {c: pd.CategoricalDtype(sorted(X[c].unique())) for c in CATEGORICAL}
    for c, t in cats.items():
        X[c] = X[c].astype(t)
    print(f"{len(X):,} flights, features built in {(time.time()-t0)/60:.1f} min", flush=True)

    month = X["Month"].values
    rng = np.random.RandomState(SEED)
    val = rng.choice(np.where(month == 9)[0], 150_000, replace=False)
    pool = np.setdiff1d(np.where(month <= 9)[0], val)
    rng.shuffle(pool)
    idx, te = np.sort(pool[:1_000_000]), np.where(month >= 10)[0]
    every = np.arange(len(X))
    rng.shuffle(every)
    final_idx = np.sort(every[:1_150_000])

    # Baseline anyone could compute: "late at departure => late at arrival"
    naive = (X.iloc[te]["DepDelay"].values >= 15).astype(int)
    report = {"test_rows": int(len(te)),
              "naive_rule_dep15_precision": round(float(y[te][naive == 1].mean()), 4),
              "naive_rule_dep15_recall": round(float(naive[y[te] == 1].mean()), 4),
              "naive_minutes_mae": round(float(mean_absolute_error(minutes[te], X.iloc[te]["DepDelay"].clip(-60, 300))), 2)}

    # 1) classifier: late (15+) or not
    clf = lgb.LGBMClassifier(**BASE).fit(X.iloc[idx], y[idx], eval_set=[(X.iloc[val], y[val])], eval_metric="auc",
                                         callbacks=[lgb.early_stopping(50, verbose=False)])
    n_clf = int(clf.best_iteration_)
    thr = best_threshold(y[val], clf.predict_proba(X.iloc[val])[:, 1])
    p = clf.predict_proba(X.iloc[te])[:, 1]
    pred = p >= thr
    report["classifier"] = {"roc_auc": round(float(roc_auc_score(y[te], p)), 4),
                            "pr_auc": round(float(average_precision_score(y[te], p)), 4),
                            "precision": round(float(y[te][pred].mean()), 4), "recall": round(float(pred[y[te] == 1].mean()), 4),
                            "threshold": round(thr, 4), "trees": n_clf}
    print("classifier", report["classifier"], flush=True)

    # 2) regressor: expected arrival delay in minutes (median, robust to outliers)
    reg_params = {**BASE, "objective": "l1"}
    reg = lgb.LGBMRegressor(**reg_params).fit(X.iloc[idx], minutes[idx], eval_set=[(X.iloc[val], minutes[val])],
                                             eval_metric="l1", callbacks=[lgb.early_stopping(50, verbose=False)])
    n_reg = int(reg.best_iteration_)
    m = reg.predict(X.iloc[te])
    report["regressor"] = {"mae_minutes": round(float(mean_absolute_error(minutes[te], m)), 2), "trees": n_reg}
    print("regressor", report["regressor"], "| naive MAE", report["naive_minutes_mae"], flush=True)

    # Deployed models: refit on all months
    clf_f = lgb.LGBMClassifier(**{**BASE, "n_estimators": int(n_clf * 1.15)}).fit(X.iloc[final_idx], y[final_idx])
    reg_f = lgb.LGBMRegressor(**{**reg_params, "n_estimators": int(n_reg * 1.15)}).fit(X.iloc[final_idx], minutes[final_idx])
    joblib.dump({"model": clf_f, "regressor": reg_f, "cat_types": cats, "threshold": thr, "features": cols},
                ROOT / "models" / "model_inflight.joblib", compress=3)
    (ROOT / "reports" / "metrics_inflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1), f"\ndone in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
