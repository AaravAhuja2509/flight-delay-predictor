"""Tests for the app fixes: real flight duration from time zones, per-airport weather, calibration."""
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app", ROOT / "src", ROOT / "tests"):
    sys.path.insert(0, str(p))

import weather_live  # noqa: E402
from app import main  # noqa: E402
from test_app import fake_forecast  # noqa: E402

client = TestClient(main.app)
SOON = date.today() + timedelta(days=3)


@pytest.fixture(autouse=True)
def fake_weather(monkeypatch):
    weather_live.clear_cache()
    calls = []
    monkeypatch.setattr(weather_live, "_request", lambda lat, lon: calls.append((lat, lon)) or fake_forecast())
    yield calls
    weather_live.clear_cache()


def test_duration_uses_both_airports_time_zones():
    d = date(2026, 7, 10)
    assert main._duration("JFK", "LAX", d, "17:30", "20:45", 380) == 375          # 3h15 on the clock, 6h15 real
    assert main._duration("LAX", "JFK", d, "22:00", "06:30", 330) == 330          # red-eye lands next day
    assert main._duration("ORD", "DEN", d, "09:00", "10:30", 150) == 150          # Central -> Mountain


def test_duration_falls_back_when_times_look_wrong():
    assert main._duration("JFK", "LAX", date(2026, 7, 10), "17:30", "17:45", 380) == 380   # typo: route's usual length
    assert main._duration("XXX", "LAX", date(2026, 7, 10), "17:30", "20:45", 380) == 380   # unknown airport


def test_daylight_saving_is_handled():
    # Phoenix doesn't use daylight saving: in July PHX is 3 hours behind New York, in January 2
    assert main._duration("JFK", "PHX", date(2026, 7, 10), "08:00", "10:30", 320) == 330
    assert main._duration("JFK", "PHX", date(2026, 1, 10), "08:00", "10:30", 290) == 270


def test_weather_only_for_airports_the_model_has_weather_for(monkeypatch, fake_weather):
    monkeypatch.setattr(main, "WX_AIRPORTS", {"JFK"})
    d = client.post("/api/predict", json=dict(carrier="DL", origin="JFK", dest="LAX", date=SOON.isoformat(),
                                              dep_time="17:30", arr_time="20:45")).json()
    assert d["model"] == "weather" and d["weather"]["origin"]["airport"] == "JFK" and d["weather"]["dest"] is None
    assert "one airport" in d["note"] and len(fake_weather) == 1


def test_no_weather_history_falls_back_to_schedule_model(monkeypatch):
    monkeypatch.setattr(main, "WX_AIRPORTS", set())
    d = client.post("/api/predict", json=dict(carrier="DL", origin="JFK", dest="LAX", date=SOON.isoformat(),
                                              dep_time="17:30", arr_time="20:45")).json()
    assert d["model"] == "schedule" and "no weather history" in d["note"]


def test_calibration_is_applied_to_shown_probability():
    X = main.build_features(main._flight_row(type("F", (), dict(carrier="DL", origin="JFK", dest="LAX", date=SOON,
                                                                   dep_time="17:30", arr_time="20:45")), 375, 2475))
    raw, _, _ = main._predict({**main.SCHED, "calibration": {"method": "none"}}, X)
    up, _, _ = main._predict({**main.SCHED, "calibration": {"method": "platt", "a": 1.0, "b": 1.0}}, X)
    assert up > raw and 0 < up < 1


def test_health_reports_training_period():
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["trained_on"]
