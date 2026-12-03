"""Train the app's three models on recent BTS data (2024 onwards) and report honest results.

  schedule   before departure, schedule only (works for any date)
  weather    before departure, + forecast weather at the origin (departure hour) and destination (arrival hour)
  inflight   plane has left the gate, + its actual departure delay; also predicts minutes late

HOW IT IS TESTED (the numbers in the README):
    fit   2024-01 .. 2025-06   training rows for tuning
    val   2025-07 .. 2025-12   early stopping (number of trees) and the "likely delayed" threshold
    test  2026-01 .. latest    a later YEAR the model never saw; touched only at the end
  The tuned settings are refit on all of 2024-2025 and scored on the test months.
  Calibration is checked out-of-time too: fitted on the first half of the test months, judged on the second half.

WHAT IS DEPLOYED: refit on everything except the last CALIB_MONTHS months; a calibration curve is fitted
on those most recent months, so displayed probabilities match current delay rates.

Needs:  data/bts/flights_*.parquet  (+ data/weather/weather_hist_forecast.parquet for the weather models)
        both from: python scripts/download_data.py
Run:    python src/train_models.py            (about 1-2 hours on a laptop; --quick for a fast trial run)
Writes: models/{model,model_weather,model_inflight}.joblib, models/meta.json, models/airports.json (flags),
        reports/metrics_recent.json, reports/recent_results.png
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

import calibration as cal
import data
from features import CATEGORICAL, FEATURES, TARGET, build_features
from weather import WEATHER_FEATURES, add_weather, prepare_weather

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
PARAMS = dict(objective="binary", learning_rate=0.08, num_leaves=63, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, cat_smooth=50,
              min_data_per_group=200, n_estimators=2500, random_state=SEED, n_jobs=-1, verbose=-1)
LOAD = ["FlightDate", "Carrier", "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance",
        "DepDelay", "ArrDelay", "ArrDel15", "Cancelled", "Diverted"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Trainer:
    def __init__(self, a):
        self.a = a
        self.rng = np.random.RandomState(SEED)
        self.models_dir, self.reports_dir = Path(a.models_dir), Path(a.reports_dir)
        self.params = {**PARAMS, **({"n_estimators": 60, "learning_rate": 0.2} if a.quick else {})}

    # ---------------------------------------------------------------- data
    def load(self):
        f = data.load_flights(columns=LOAD, flown_only=True)
        f = f.dropna(subset=["CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance"]).reset_index(drop=True)
        for c in ("Carrier", "Origin", "Dest"):
            f[c] = f[c].astype(str)
        self.f = f
        self.y = f[TARGET].values.astype(np.int8)
        d = f.FlightDate
        first, last = d.min(), d.max()
        test_start = pd.Timestamp(self.a.test_start)
        if (last - test_start).days < 45:            # not enough of the test year yet: use the last 6 months
            test_start = (last - pd.DateOffset(months=6)).normalize().replace(day=1)
        val_start = min(pd.Timestamp(self.a.val_start), test_start - pd.DateOffset(months=3))
        calib_start = (last - pd.DateOffset(months=self.a.calib_months - 1)).replace(day=1).normalize()
        self.split = {"first": first, "last": last, "val_start": val_start, "test_start": test_start, "calib_start": calib_start}
        log(f"{len(f):,} flown flights {first:%Y-%m-%d}..{last:%Y-%m-%d}; val from {val_start:%Y-%m}, "
            f"test from {test_start:%Y-%m}, calibration window from {calib_start:%Y-%m}")

        def pick(mask, n):
            idx = np.where(mask)[0]
            return np.sort(self.rng.choice(idx, min(n, len(idx)), replace=False))
        s = self.a
        self.idx = {
            "fit": pick((d < val_start).values, s.n_fit),
            "val": pick(((d >= val_start) & (d < test_start)).values, s.n_val),
            "test": pick((d >= test_start).values, s.n_test),
            "final": pick((d < calib_start).values, s.n_final),
            "calib": pick((d >= calib_start).values, s.n_calib),
        }
        self.idx["train"] = np.sort(np.concatenate([self.idx["fit"], self.idx["val"]]))
        self.cat_types = {c: pd.CategoricalDtype(sorted(f[c].unique())) for c in CATEGORICAL}

        self.wx, self.wx_airports = None, []
        wpath = Path(s.weather)
        if wpath.exists():
            w = pd.read_parquet(wpath)
            w["airport"] = w["airport"].astype(str)
            self.wx_airports = sorted(w.airport.unique())
            self.wx = prepare_weather(w)
            log(f"weather: {len(self.wx_airports)} airports, {w.time.min():%Y-%m-%d}..{w.time.max():%Y-%m-%d}")
        else:
            log(f"no weather file at {wpath}: training schedule and in-flight models without weather")

    def X(self, part: str, kind: str):
        rows = self.f.iloc[self.idx[part]]
        X = build_features(rows)
        if kind != "schedule" and self.wx is not None:
            X = add_weather(X, rows, self.wx)
        if kind == "inflight":
            X["DepDelay"] = rows["DepDelay"].clip(-60, 600).values
        for c, t in self.cat_types.items():
            X[c] = X[c].astype(t)
        num = [c for c in X.columns if c not in CATEGORICAL]
        X[num] = X[num].astype("float32")
        return X

    def columns(self, kind: str, X_fit: pd.DataFrame) -> list[str]:
        cols = list(FEATURES)
        if kind != "schedule" and self.wx is not None:
            cols += [c for c in WEATHER_FEATURES if X_fit[c].nunique(dropna=True) > 1]   # drop constant flags
        if kind == "inflight":
            cols.append("DepDelay")
        return cols

    # ---------------------------------------------------------------- one model
    def classifier(self, kind: str) -> dict:
        t0 = time.time()
        Xs = {p: self.X(p, kind) for p in ("fit", "val", "test")}
        keep = {p: np.ones(len(Xs[p]), bool) for p in Xs}
        if kind == "inflight":   # departed flights only (BTS has a departure delay)
            keep = {p: Xs[p]["DepDelay"].notna().values for p in Xs}
        cols = self.columns(kind, Xs["fit"])
        y = {p: self.y[self.idx[p]][keep[p]] for p in Xs}
        Xs = {p: Xs[p].loc[keep[p], cols] for p in Xs}

        tune = lgb.LGBMClassifier(**self.params).fit(
            Xs["fit"], y["fit"], eval_X=Xs["val"], eval_y=y["val"], eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)])
        n = int(tune.best_iteration_ or self.params["n_estimators"])
        thr = cal.best_threshold(y["val"], tune.predict_proba(Xs["val"])[:, 1])
        test_model = lgb.LGBMClassifier(**{**self.params, "n_estimators": int(n * 1.1)}).fit(
            pd.concat([Xs["fit"], Xs["val"]]), np.concatenate([y["fit"], y["val"]]))
        p = test_model.predict_proba(Xs["test"])[:, 1]
        res = {"trees": n, "features": cols, "test_raw": cal.metrics(y["test"], p, thr)}
        log(f"{kind}: test AUC {res['test_raw']['roc_auc']}  PR-AUC {res['test_raw']['pr_auc']}  "
            f"({(time.time() - t0) / 60:.1f} min so far)")

        # month by month on the test period (does accuracy hold up over time?)
        months = self.f.FlightDate.iloc[self.idx["test"]].values[keep["test"]].astype("datetime64[M]")
        res["test_by_month"] = {str(m)[:7]: round(float(cal.metrics(y["test"][months == m], p[months == m])["roc_auc"]), 4)
                                for m in np.unique(months) if (months == m).sum() > 2000 and len(set(y["test"][months == m])) == 2}

        # calibration judged out-of-time: fit on the first half of the test months, check on the second half
        um = np.sort(np.unique(months))
        half = months < um[len(um) // 2] if len(um) >= 2 else np.arange(len(months)) < len(months) // 2
        cands = {m: cal.fit(p[half], y["test"][half], m) for m in ("none", "platt", "isotonic")}
        res["calibration_check"] = {m: cal.metrics(y["test"][~half], cal.apply(p[~half], c)) for m, c in cands.items()}
        method = min(cands, key=lambda m: res["calibration_check"][m]["brier"] - (1e-4 if m == "none" else 0))
        res["calibration_method"] = method
        res["reliability"] = {"raw": cal.reliability(y["test"][~half], p[~half]),
                              "calibrated": cal.reliability(y["test"][~half], cal.apply(p[~half], cands[method]))}

        if kind == "inflight":
            dep = Xs["test"]["DepDelay"].values
            rule = dep >= 15
            res["naive_rule_late_at_departure"] = {
                "precision": round(float(y["test"][rule].mean()), 4), "recall": round(float(rule[y["test"] == 1].mean()), 4)}

        # deployed model: everything before the calibration window, calibrated on the most recent months
        Xf, Xc = self.X("final", kind), self.X("calib", kind)
        kf = Xf["DepDelay"].notna().values if kind == "inflight" else np.ones(len(Xf), bool)
        kc = Xc["DepDelay"].notna().values if kind == "inflight" else np.ones(len(Xc), bool)
        yf, yc = self.y[self.idx["final"]][kf], self.y[self.idx["calib"]][kc]
        final = lgb.LGBMClassifier(**{**self.params, "n_estimators": int(n * 1.15)}).fit(Xf.loc[kf, cols], yf)
        pc_raw = final.predict_proba(Xc.loc[kc, cols])[:, 1]
        calibration = cal.fit(pc_raw, yc, method)
        pc = cal.apply(pc_raw, calibration)
        bundle = {"model": final, "cat_types": self.cat_types, "features": cols, "calibration": calibration,
                  "threshold": cal.best_threshold(yc, pc), "low_cutoff": float(np.quantile(pc, 0.25)),
                  "trained_on": f"{self.split['first']:%b %Y}-{self.split['last']:%b %Y} US domestic flights (BTS)",
                  "weather_airports": self.wx_airports if kind != "schedule" else [],
                  "test_summary": {k: res["test_raw"][k] for k in ("roc_auc", "pr_auc", "n")}}
        res["deployed_calibration_window"] = cal.metrics(yc, pc, bundle["threshold"])
        self._regressor_X = (Xs, y, Xf.loc[kf, cols], self.f.ArrDelay.iloc[self.idx["final"]].values[kf], cols, keep) \
            if kind == "inflight" else None
        res["minutes"] = round((time.time() - t0) / 60, 1)
        return bundle, res

    def regressor(self, bundle: dict, res: dict):
        """Expected arrival delay (median minutes) for planes that have departed."""
        Xs, y, Xf, arr_final, cols, keep = self._regressor_X
        target = {p: self.f.ArrDelay.iloc[self.idx[p]].values[keep[p]].clip(-60, 300) for p in ("fit", "val", "test")}
        params = {**self.params, "objective": "l1"}
        tune = lgb.LGBMRegressor(**params).fit(Xs["fit"], target["fit"], eval_X=Xs["val"], eval_y=target["val"],
                                               eval_metric="l1", callbacks=[lgb.early_stopping(50, verbose=False)])
        n = int(tune.best_iteration_ or params["n_estimators"])
        test_model = lgb.LGBMRegressor(**{**params, "n_estimators": int(n * 1.1)}).fit(
            pd.concat([Xs["fit"], Xs["val"]]), np.concatenate([target["fit"], target["val"]]))
        m = test_model.predict(Xs["test"])
        dep = Xs["test"]["DepDelay"].values
        res["minutes_late"] = {"mae_model": round(float(mean_absolute_error(target["test"], m)), 2),
                               "mae_rule_arrives_as_late_as_it_left": round(float(mean_absolute_error(target["test"], dep.clip(-60, 300))), 2),
                               "trees": n}
        bundle["regressor"] = lgb.LGBMRegressor(**{**params, "n_estimators": int(n * 1.15)}).fit(Xf, arr_final.clip(-60, 300))
        log(f"inflight minutes: MAE {res['minutes_late']['mae_model']} vs rule {res['minutes_late']['mae_rule_arrives_as_late_as_it_left']}")

    # ---------------------------------------------------------------- everything
    def run(self):
        self.load()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        report = {"data": {k: str(v.date()) for k, v in self.split.items()},
                  "rows": {k: int(len(v)) for k, v in self.idx.items()},
                  "test_delay_rate": round(float(self.y[self.idx["test"]].mean()), 4),
                  "train_delay_rate": round(float(self.y[self.idx["train"]].mean()), 4), "models": {}}
        kinds = ["schedule"] + (["weather"] if self.wx is not None else []) + ["inflight"]
        files = {"schedule": "model.joblib", "weather": "model_weather.joblib", "inflight": "model_inflight.joblib"}
        for kind in kinds:
            bundle, res = self.classifier(kind)
            if kind == "inflight":
                self.regressor(bundle, res)
            joblib.dump(bundle, self.models_dir / files[kind], compress=3)
            report["models"][kind] = res
            (self.reports_dir / "metrics_recent.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
        if self.wx is None and (self.models_dir / "model_weather.joblib").exists():
            (self.models_dir / "model_weather.joblib").unlink()   # never ship a 2017 weather model next to 2024+ models
        self.meta(report)
        plot(report, self.reports_dir / "recent_results.png")
        log("done")

    def meta(self, report):
        f = self.f
        recent = f[f.FlightDate > f.FlightDate.max() - pd.DateOffset(months=12)]
        pairs = recent.groupby(["Origin", "Dest", "Carrier"]).size().reset_index(name="n")
        pairs = pairs[pairs.n >= self.a.min_route_flights]
        stats = recent.groupby(["Origin", "Dest"]).agg(Distance=("Distance", "median"), CRSElapsedTime=("CRSElapsedTime", "median"))
        routes = {f"{o}-{d}": {"distance": float(stats.loc[(o, d), "Distance"]), "elapsed": float(stats.loc[(o, d), "CRSElapsedTime"])}
                  for o, d in pairs[["Origin", "Dest"]].drop_duplicates().itertuples(index=False)}
        sched = joblib.load(self.models_dir / "model.joblib")
        meta = {"routes": routes,
                "route_carriers": {k: sorted(v.Carrier) for k, v in pairs.assign(k=pairs.Origin + "-" + pairs.Dest).groupby("k")},
                "threshold": sched["threshold"], "low_cutoff": sched["low_cutoff"],
                "base_rate": float(self.y[f.FlightDate >= self.split["calib_start"]].mean()),
                "trained_on": sched["trained_on"], "data_last_date": str(self.split["last"].date())}
        (self.models_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        ap_path = self.models_dir / "airports.json"
        if ap_path.exists():
            airports = json.loads(ap_path.read_text(encoding="utf-8"))
            counts = pd.concat([recent.Origin, recent.Dest]).value_counts()
            for k, v in airports.items():
                v["flights"] = int(counts.get(k, 0))
                v["weather"] = k in set(self.wx_airports)
            ap_path.write_text(json.dumps(airports, indent=0, ensure_ascii=True), encoding="utf-8")
        report["routes"], report["route_airline_pairs"] = len(routes), int(len(pairs))
        (self.reports_dir / "metrics_recent.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")


def plot(report: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = report["models"]
    names = {"schedule": "Schedule only", "weather": "+ forecast weather", "inflight": "In the air"}
    colours = {"schedule": "#868e96", "weather": "#1971c2", "inflight": "#2f9e44"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ks = list(ms)
    bars = ax[0].bar([names[k] for k in ks], [ms[k]["test_raw"]["roc_auc"] for k in ks], color=[colours[k] for k in ks])
    for b, k in zip(bars, ks):
        ax[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{ms[k]['test_raw']['roc_auc']:.3f}", ha="center")
    ax[0].set(ylim=(0.5, 1.0), ylabel="ROC-AUC", title=f"Test: {report['data']['test_start'][:7]} to {report['data']['last'][:7]} (unseen year)")
    for k in ks:
        bm = ms[k]["test_by_month"]
        ax[1].plot(list(bm), list(bm.values()), "o-", color=colours[k], label=names[k])
    ax[1].set(title="Accuracy month by month on the test period", ylabel="ROC-AUC")
    ax[1].tick_params(axis="x", rotation=45, labelsize=8)
    ax[1].legend(fontsize=8)
    k = "weather" if "weather" in ms else "schedule"
    for which, style in (("raw", "s--"), ("calibrated", "o-")):
        pts = ms[k]["reliability"][which]
        ax[2].plot([q[0] for q in pts], [q[1] for q in pts], style, label=f"{which}")
    lim = max(q[0] for q in ms[k]["reliability"]["raw"]) * 1.1
    ax[2].plot([0, lim], [0, lim], "k:", lw=1)
    ax[2].set(xlabel="Predicted chance of 15+ min delay", ylabel="Actual share delayed",
              title=f"Do the percentages mean what they say? ({names[k]})")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-start", default="2026-01-01")
    ap.add_argument("--val-start", default="2025-07-01")
    ap.add_argument("--calib-months", type=int, default=2)
    ap.add_argument("--n-fit", type=int, default=1_200_000)
    ap.add_argument("--n-val", type=int, default=300_000)
    ap.add_argument("--n-test", type=int, default=1_500_000)
    ap.add_argument("--n-final", type=int, default=1_500_000)
    ap.add_argument("--n-calib", type=int, default=400_000)
    ap.add_argument("--min-route-flights", type=int, default=20)
    ap.add_argument("--weather", default=str(ROOT / "data" / "weather" / "weather_hist_forecast.parquet"))
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    ap.add_argument("--quick", action="store_true", help="tiny trial run (few trees)")
    a = ap.parse_args()
    if a.quick:
        a.n_fit, a.n_val, a.n_test, a.n_final, a.n_calib = 60_000, 20_000, 40_000, 60_000, 20_000
    Trainer(a).run()


if __name__ == "__main__":
    main()
