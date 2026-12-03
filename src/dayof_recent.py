"""Re-check the day-of result (predicting 1 hour before departure) on recent data (2025-2026).

Same features as src/dayof_experiment.py (the 2017 version): the inbound plane's actual delays
(only if they had already happened at prediction time) and the departure airport's last 2 hours.
Here with an out-of-time split: train before VAL_START, early stopping on VAL_START..TEST_START,
test on TEST_START onwards.

Run:    python src/dayof_recent.py [--lead 60] [--start 2025-01]
Writes: reports/dayof_recent.json (or dayof_recent_lead<N>.json)
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import data
import dayof_experiment as dx
from features import CATEGORICAL, FEATURES, TARGET, build_features
from train_models import PARAMS
from weather import WEATHER_FEATURES, add_weather, prepare_weather

ROOT = Path(__file__).resolve().parents[1]
COLS = ["FlightDate", "Carrier", "TailNum", "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime",
        "Distance", "DepDelay", "ArrDelay", "ArrDel15", "Cancelled", "Diverted"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", type=int, default=60)
    ap.add_argument("--start", default="2025-01")
    ap.add_argument("--val-start", default="2025-10-01")
    ap.add_argument("--test-start", default="2026-01-01")
    ap.add_argument("--n-fit", type=int, default=1_000_000)
    ap.add_argument("--n-test", type=int, default=1_000_000)
    ap.add_argument("--weather", default=str(ROOT / "data" / "weather" / "weather_hist_forecast.parquet"))
    a = ap.parse_args()
    dx.LEAD = a.lead
    t0 = time.time()

    allf = data.load_flights(start=a.start, columns=COLS)
    allf = allf.dropna(subset=["CRSDepTime", "CRSArrTime", "CRSElapsedTime"]).reset_index(drop=True)
    for c in ("Carrier", "Origin", "Dest", "TailNum"):
        allf[c] = allf[c].astype(str).where(allf[c].notna())   # plain strings: groupby on categories would explode
    for c in ("CRSDepTime", "CRSArrTime"):
        allf[c] = allf[c].astype(int)
    print(f"{len(allf):,} scheduled flights incl. cancelled ({(time.time()-t0)/60:.1f} min)", flush=True)
    extra = pd.concat([dx.inbound_features(allf), dx.airport_state(allf), dx.rotation_sched(allf)], axis=1)
    print(f"day-of features built ({(time.time()-t0)/60:.1f} min)", flush=True)

    flown = ((allf.Cancelled == 0) & (allf.Diverted == 0) & allf.ArrDel15.notna()).values
    d = allf.FlightDate
    rng = np.random.RandomState(42)
    pick = lambda m, n: np.sort(rng.choice(np.where(m)[0], min(n, int(m.sum())), replace=False))  # noqa: E731
    idx = {"fit": pick(flown & (d < a.val_start).values, a.n_fit),
           "val": pick(flown & ((d >= a.val_start) & (d < a.test_start)).values, 200_000),
           "test": pick(flown & (d >= a.test_start).values, a.n_test)}
    wx = None
    if Path(a.weather).exists():
        w = pd.read_parquet(a.weather)
        w["airport"] = w["airport"].astype(str)
        wx = prepare_weather(w)
    cats = {c: pd.CategoricalDtype(sorted(allf.loc[flown, c].unique())) for c in CATEGORICAL}

    def X(part):
        rows = allf.iloc[idx[part]]
        out = build_features(rows)
        if wx is not None:
            out = add_weather(out, rows, wx)
        out = pd.concat([out, extra.iloc[idx[part]]], axis=1)
        for c, t in cats.items():
            out[c] = out[c].astype(t)
        num = [c for c in out.columns if c not in CATEGORICAL]
        out[num] = out[num].astype("float32")
        return out

    Xs = {p: X(p) for p in idx}
    y = {p: allf[TARGET].values[idx[p]].astype(int) for p in idx}
    wxc = [c for c in WEATHER_FEATURES if c in Xs["fit"] and Xs["fit"][c].nunique(dropna=True) > 1]
    base = FEATURES + wxc
    rot = ["leg_of_day", "turn_min"]
    inb = ["prev_dep_delay", "prev_arr_delay", "inbound_slack", "inbound_state"]
    apt = ["apt_recent_deps", "apt_late_share", "apt_mean_delay"]
    sets = [("A. App's pre-departure model (schedule + weather)", base), ("B. + aircraft rotation", base + rot),
            ("C. + inbound aircraft status", base + rot + inb), ("D. + origin airport status", base + rot + apt),
            ("E. All day-of features", base + rot + inb + apt)]
    results = []
    for name, cols in sets:
        t = time.time()
        m = lgb.LGBMClassifier(**PARAMS).fit(Xs["fit"][cols], y["fit"], eval_X=Xs["val"][cols], eval_y=y["val"],
                                             eval_metric="auc", callbacks=[lgb.early_stopping(50, verbose=False)])
        p = m.predict_proba(Xs["test"][cols])[:, 1]
        r = {"name": name, "roc_auc": round(float(roc_auc_score(y["test"], p)), 4),
             "pr_auc": round(float(average_precision_score(y["test"], p)), 4), "trees": int(m.best_iteration_)}
        results.append(r)
        print(r, f"({(time.time()-t)/60:.1f} min)", flush=True)
    out = {"lead_minutes": a.lead, "train": f"{a.start}..{a.val_start}", "test_from": a.test_start,
           "rows": {k: int(len(v)) for k, v in idx.items()}, "test_delay_rate": round(float(y["test"].mean()), 4),
           "coverage": {k: round(float(Xs["test"][k].notna().mean()), 3) for k in ("prev_dep_delay", "prev_arr_delay", "apt_late_share")},
           "results": results}
    name = "dayof_recent.json" if a.lead == 60 else f"dayof_recent_lead{a.lead}.json"
    (ROOT / "reports" / name).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
