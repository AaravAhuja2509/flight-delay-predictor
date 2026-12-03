"""End-to-end run of src/train_models.py on small synthetic data with a known delay pattern.

Checks the pipeline wiring (splits, weather join, calibration, saved bundles, meta) without the real
downloads, and that the models actually learn the planted signals.
"""
import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import calibration as cal  # noqa: E402
import data  # noqa: E402
import train_models as tm  # noqa: E402
from weather import API_VARS  # noqa: E402

AIRPORTS = ["ATL", "ORD", "DEN", "LAX", "JFK", "SEA"]
CARRIERS = ["DL", "UA", "AA", "WN"]


def make_weather(start, end):
    t = pd.date_range(start, end, freq="h")
    rng = np.random.RandomState(1)
    frames = []
    for a in AIRPORTS[:5]:                          # SEA has no weather (like a small airport)
        rain = (rng.rand(len(t)) < 0.08) * rng.gamma(2, 2, len(t))
        frames.append(pd.DataFrame({"airport": a, "time": t, "temperature_2m": 15 + 10 * np.sin(np.arange(len(t)) / 900),
                                    "dew_point_2m": 8.0, "precipitation": rain, "snowfall": 0.0, "snow_depth": 0.0,
                                    "weather_code": np.where(rain > 0, 63, 1), "cloud_cover_low": np.where(rain > 0, 90, 10),
                                    "wind_speed_10m": 12.0, "wind_gusts_10m": 25.0, "pressure_msl": 1015.0}))
    w = pd.concat(frames, ignore_index=True)
    for c in API_VARS:
        w[c] = w[c].astype("float32")
    return w, {(a, ts): r for a, ts, r in zip(w.airport, w.time, w.precipitation)}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pipeline")
    bts = tmp / "bts"
    bts.mkdir()
    rng = np.random.RandomState(0)
    w, rain = make_weather("2024-01-01", "2026-05-01")
    for month in pd.period_range("2024-01", "2026-04", freq="M"):
        n = 2500
        days = rng.randint(1, month.days_in_month + 1, n)
        dates = pd.to_datetime([f"{month}-{d:02d}" for d in days])
        dep_h = rng.randint(5, 23, n)
        o = rng.choice(AIRPORTS, n)
        d_ = np.array([rng.choice([x for x in AIRPORTS if x != a]) for a in o])
        carrier = rng.choice(CARRIERS, n)
        r = np.array([rain.get((a, dt + pd.Timedelta(hours=int(h))), 0.0) for a, dt, h in zip(o, dates, dep_h)])
        # planted signals: evening flights, carrier UA, rain at the origin; base rate drifts up in 2026
        logit = -2.2 + 0.09 * (dep_h - 12) + 0.6 * (carrier == "UA") + 0.5 * np.minimum(r, 6) + 0.3 * (month.year == 2026)
        late = rng.rand(n) < 1 / (1 + np.exp(-logit))
        dep_delay = np.where(late, rng.gamma(2, 20, n), rng.normal(-2, 6, n))
        raw = pd.DataFrame({
            "FlightDate": dates.strftime("%Y-%m-%d"), "Carrier": carrier, "TailNum": "N1", "FlightNum": rng.randint(1, 3000, n),
            "Origin": o, "Dest": d_, "CRSDepTime": dep_h * 100 + 5, "CRSArrTime": ((dep_h + 3) % 24) * 100 + 10,
            "CRSElapsedTime": 180.0, "Distance": 1200.0, "DepDelay": dep_delay,
            "ArrDelay": dep_delay + rng.normal(-5, 8, n), "ArrDel15": late.astype(float),
            "Cancelled": (rng.rand(n) < 0.01).astype(int), "Diverted": 0})
        data.normalise(raw).to_parquet(bts / f"flights_{month.year}_{month.month:02d}.parquet", index=False)
    (tmp / "weather.parquet").parent.mkdir(exist_ok=True)
    w.to_parquet(tmp / "weather.parquet", index=False)
    models = tmp / "models"
    models.mkdir()
    shutil.copy(ROOT / "models" / "airports.json", models / "airports.json")

    old = data.BTS_DIR
    data.BTS_DIR = bts
    try:
        a = Namespace(test_start="2026-01-01", val_start="2025-07-01", calib_months=2, n_fit=30_000, n_val=8_000,
                      n_test=9_000, n_final=30_000, n_calib=5_000, min_route_flights=5, weather=str(tmp / "weather.parquet"),
                      models_dir=str(models), reports_dir=str(tmp / "reports"), quick=True)
        tm.Trainer(a).run()
    finally:
        data.BTS_DIR = old
    return tmp


def test_out_of_time_split_and_reports(run):
    r = json.loads((run / "reports" / "metrics_recent.json").read_text(encoding="utf-8"))
    assert r["data"]["test_start"] == "2026-01-01" and r["data"]["calib_start"] == "2026-03-01"
    assert set(r["models"]) == {"schedule", "weather", "inflight"}
    assert r["test_delay_rate"] > r["train_delay_rate"]                 # the planted 2026 drift is visible
    assert (run / "reports" / "recent_results.png").exists()


def test_models_learn_the_planted_signals(run):
    m = json.loads((run / "reports" / "metrics_recent.json").read_text(encoding="utf-8"))["models"]
    assert m["schedule"]["test_raw"]["roc_auc"] > 0.6
    assert m["weather"]["test_raw"]["roc_auc"] > m["schedule"]["test_raw"]["roc_auc"]   # rain at origin helps
    assert m["inflight"]["test_raw"]["roc_auc"] > 0.9
    assert m["inflight"]["minutes_late"]["mae_model"] <= m["inflight"]["minutes_late"]["mae_rule_arrives_as_late_as_it_left"] + 1


def test_calibration_is_checked_out_of_time_and_fixes_drift(run):
    m = json.loads((run / "reports" / "metrics_recent.json").read_text(encoding="utf-8"))["models"]["schedule"]
    chk = m["calibration_check"]
    assert set(chk) == {"none", "platt", "isotonic"}
    assert chk[m["calibration_method"]]["brier"] <= chk["none"]["brier"]


def test_bundles_are_complete_and_usable(run):
    for name in ("model.joblib", "model_weather.joblib", "model_inflight.joblib"):
        b = joblib.load(run / "models" / name)
        assert {"model", "cat_types", "features", "calibration", "threshold", "low_cutoff", "trained_on"} <= set(b)
        assert 0 < b["low_cutoff"] < b["threshold"] < 1
    wx = joblib.load(run / "models" / "model_weather.joblib")
    assert wx["weather_airports"] == sorted(AIRPORTS[:5]) and any(f.startswith("d_") for f in wx["features"])
    assert "o_storm" not in wx["features"]                                  # constant in the data -> dropped
    inf = joblib.load(run / "models" / "model_inflight.joblib")
    assert "DepDelay" in inf["features"] and "regressor" in inf
    p = cal.apply([0.1, 0.5], wx["calibration"])
    assert len(p) == 2 and np.all((p >= 0) & (p <= 1))


def test_meta_and_airport_flags(run):
    meta = json.loads((run / "models" / "meta.json").read_text(encoding="utf-8"))
    assert "ATL-ORD" in meta["routes"] and set(meta["route_carriers"]["ATL-ORD"]) <= set(CARRIERS)
    assert meta["trained_on"].startswith("Jan 2024") and meta["data_last_date"].startswith("2026-04")
    ap = json.loads((run / "models" / "airports.json").read_text(encoding="utf-8"))
    assert ap["ATL"]["weather"] is True and ap["SEA"]["weather"] is False and ap["SEA"]["flights"] > 0
