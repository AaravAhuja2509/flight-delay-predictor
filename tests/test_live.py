"""Live map tests: simulated adsb.lol positions and AeroDataBox flight status (no network, no key)."""
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app", ROOT / "src", ROOT / "tests"):
    sys.path.insert(0, str(p))

import flight_lookup  # noqa: E402
import live_aircraft  # noqa: E402
import logbook  # noqa: E402
import quota  # noqa: E402
import weather_live  # noqa: E402
from app.main import INFLIGHT, app  # noqa: E402
from test_app import fake_forecast  # noqa: E402

client = TestClient(app)
NOW = datetime.now(timezone.utc).replace(second=0, microsecond=0)

ADSB = {"ac": [
    {"hex": "a1b2c3", "flight": "DAL423  ", "lat": 39.9, "lon": -98.1, "alt_baro": 36000, "gs": 470, "track": 265, "t": "A321", "r": "N123DL", "seen_pos": 1},
    {"hex": "c0ffee", "flight": "N172SP  ", "lat": 40.1, "lon": -97.0, "alt_baro": 4500, "gs": 110, "track": 90},     # private plane: dropped
    {"hex": "abc999", "flight": "UAL1   ", "lat": None, "lon": None},                                               # no position: dropped
    {"hex": "dead01", "flight": "SWA2211 ", "lat": 33.6, "lon": -84.4, "alt_baro": "ground", "gs": 0, "track": 10},
]}


def t(dt):  # AeroDataBox time object
    return {"utc": dt.strftime("%Y-%m-%d %H:%MZ")}


def adb_flight(status, dep_late=0, arr_late=None, number="DL 423", o="JFK", d="LAX", sched_dep=None):
    sd = sched_dep or (NOW - timedelta(hours=1))
    sa = sd + timedelta(minutes=375)
    dep = {"airport": {"iata": o, "timeZone": "America/New_York"}, "scheduledTime": t(sd)}
    arr = {"airport": {"iata": d, "timeZone": "America/Los_Angeles"}, "scheduledTime": t(sa)}
    if status in ("EnRoute", "Departed", "Arrived"):
        dep["revisedTime"] = t(sd + timedelta(minutes=dep_late))
        dep["runwayTime"] = t(sd + timedelta(minutes=dep_late + 18))
    if status == "Arrived":
        arr["revisedTime"] = t(sa + timedelta(minutes=arr_late or 0))
    return {"number": number, "status": status, "airline": {"iata": number[:2], "name": "Delta Air Lines"},
            "codeshareStatus": "IsOperator", "departure": dep, "arrival": arr,
            "aircraft": {"reg": "N123DL", "model": "Airbus A321"}}


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    live_aircraft.clear()
    flight_lookup.clear_cache()
    weather_live.clear_cache()
    monkeypatch.setenv("AERODATABOX_KEY", "test-key")
    monkeypatch.setattr(weather_live, "_request", lambda lat, lon: fake_forecast())
    monkeypatch.setattr(live_aircraft, "start", lambda: None)   # never start the real poller in tests
    live_aircraft.ingest(live_aircraft.parse(ADSB, time.time()))
    yield
    live_aircraft.clear()


def fake_adb(monkeypatch, flights):
    calls = []
    def _req(path):
        calls.append(path)
        return flights(path) if callable(flights) else flights
    monkeypatch.setattr(flight_lookup, "_request_path", _req)
    return calls


def test_feed_keeps_only_airline_flights_with_positions():
    d = client.get("/api/live/aircraft").json()
    assert sorted(a[1] for a in d["aircraft"]) == ["DAL423", "SWA2211"]
    dal = next(a for a in d["aircraft"] if a[1] == "DAL423")
    assert dal[:3] == ["a1b2c3", "DAL423", 39.9] and dal[5] == 36000 and dal[7] == "A321"
    assert next(a for a in d["aircraft"] if a[1] == "SWA2211")[5] == "ground"


def test_bbox_filter():
    d = client.get("/api/live/aircraft", params={"south": 35, "west": -100, "north": 45, "east": -90}).json()
    assert [a[1] for a in d["aircraft"]] == ["DAL423"]


def test_stale_planes_are_dropped():
    live_aircraft.prune(time.time() + live_aircraft.STALE_SECONDS + 5)
    assert client.get("/api/live/aircraft").json()["count"] == 0


@pytest.mark.skipif(INFLIGHT is None, reason="in-flight model not trained")
def test_airborne_plane_gets_inflight_prediction(monkeypatch):
    calls = fake_adb(monkeypatch, [adb_flight("EnRoute", dep_late=45)])
    d = client.get("/api/live/flight/a1b2c3").json()
    assert calls[0].startswith("/flights/icao24/a1b2c3")
    f, p = d["flight"], d["prediction"]
    assert (f["origin"], f["dest"], f["departed"], f["landed"], f["dep_delay_min"]) == ("JFK", "LAX", True, False, 45)
    assert p["model"] == "inflight" and p["probability"] > 0.5 and p["expected_arrival_delay_min"] > 15
    assert any("Left the gate 45 min late" in x["text"] for x in p["factors"])
    assert d["airports"]["JFK"] and d["airports"]["LAX"]


@pytest.mark.skipif(INFLIGHT is None, reason="in-flight model not trained")
def test_on_time_departure_predicts_much_lower_risk(monkeypatch):
    fake_adb(monkeypatch, [adb_flight("EnRoute", dep_late=45)])
    late = client.get("/api/live/flight/a1b2c3").json()["prediction"]
    flight_lookup.clear_cache()
    fake_adb(monkeypatch, [adb_flight("EnRoute", dep_late=-3)])
    early = client.get("/api/live/flight/a1b2c3").json()["prediction"]
    assert early["probability"] < late["probability"] and early["expected_arrival_delay_min"] < late["expected_arrival_delay_min"]


def test_plane_at_gate_gets_pre_departure_prediction(monkeypatch):
    fake_adb(monkeypatch, [adb_flight("Expected", sched_dep=NOW + timedelta(hours=1))])
    d = client.get("/api/live/flight/dead01").json()
    assert d["flight"]["departed"] is False and d["prediction"]["model"] in ("weather", "schedule")


def test_landed_flight_shows_outcome_not_prediction(monkeypatch):
    fake_adb(monkeypatch, [adb_flight("Arrived", dep_late=30, arr_late=22)])
    d = client.get("/api/live/flight/a1b2c3").json()
    assert d["prediction"] is None and d["outcome"] == {"arr_delay_min": 22, "late": True}


def test_international_flight_gets_no_prediction(monkeypatch):
    fake_adb(monkeypatch, [adb_flight("EnRoute", dep_late=10, number="BA 178", o="JFK", d="LHR")])
    d = client.get("/api/live/flight/a1b2c3").json()
    assert d["prediction"] is None and "outside the US" in d["reason"]


def test_falls_back_to_callsign_when_icao24_unknown(monkeypatch):
    calls = fake_adb(monkeypatch, lambda path: [] if "icao24" in path else [adb_flight("EnRoute", dep_late=5)])
    d = client.get("/api/live/flight/a1b2c3").json()
    assert len(calls) == 2 and "/flights/callsign/DAL423" in calls[1] and d["flight"]["number"] == "DL423"


def test_live_lookups_are_cached(monkeypatch):
    calls = fake_adb(monkeypatch, [adb_flight("EnRoute", dep_late=5)])
    for _ in range(3):
        client.get("/api/live/flight/a1b2c3")
    assert len(calls) == 1


def test_quota_guard_stops_calls_and_explains(monkeypatch):
    monkeypatch.setenv("AERODATABOX_MONTHLY_UNITS", "4")      # two calls at 2 units each
    calls = fake_adb(monkeypatch, [adb_flight("EnRoute", dep_late=5)])
    for hex_code in ("a1b2c3", "dead01"):
        assert client.get(f"/api/live/flight/{hex_code}").status_code == 200
    flight_lookup.clear_cache()
    r = client.get("/api/live/flight/a1b2c3")
    assert r.status_code == 503 and "allowance is used up" in r.json()["detail"]
    assert len(calls) == 2 and quota.used()["remaining_calls"] == 0


def test_predictions_are_logged_for_the_feedback_loop(monkeypatch):
    fake_adb(monkeypatch, [adb_flight("EnRoute", dep_late=20)])
    client.get("/api/live/flight/a1b2c3")
    (rec,) = logbook.read()
    assert rec["kind"] == "live" and rec["flight"]["number"] == "DL423" and rec["flight"]["callsign"] == "DAL423"
    assert rec["prediction"]["probability"] is not None and rec["outcome"] is None


def test_no_key_gives_clear_message(monkeypatch):
    monkeypatch.delenv("AERODATABOX_KEY")
    r = client.get("/api/live/flight/a1b2c3")
    assert r.status_code == 503 and "set up" in r.json()["detail"]


# --- AeroDataBox quirks (statuses as numbers, 'Unknown' in the air, estimated times, cancellations) ---
def test_status_names_and_numbers():
    assert [flight_lookup.status_name(s) for s in ("EnRoute", "enroute", 2, "9", 99, None, "Weird")] == \
        ["EnRoute", "EnRoute", "EnRoute", "Arrived", "Unknown", "Unknown", "Unknown"]


def test_numeric_status_is_understood(monkeypatch):
    f = adb_flight("EnRoute", dep_late=30)
    f["status"] = 2                                       # = EnRoute
    p = flight_lookup.parse_status(f, NOW)
    assert p["status"] == "EnRoute" and p["departed"] and p["dep_delay_min"] == 30


def test_unknown_status_uses_past_runway_times():
    f = adb_flight("EnRoute", dep_late=20)
    f["status"] = "Unknown"
    f["departure"].pop("revisedTime")                     # only a (past) take-off time
    p = flight_lookup.parse_status(f, NOW)
    assert p["departed"] and p["dep_delay_min"] == 20 + 18 - 15   # take-off minus typical taxi


def test_estimated_future_times_are_not_treated_as_actual():
    f = adb_flight("Expected", sched_dep=NOW + timedelta(hours=2))
    f["departure"]["revisedTime"] = t(NOW + timedelta(hours=2, minutes=40))   # an estimate
    f["departure"]["runwayTime"] = t(NOW + timedelta(hours=2, minutes=55))    # also an estimate
    f["status"] = "Unknown"
    p = flight_lookup.parse_status(f, NOW)
    assert not p["departed"] and p["dep_delay_min"] is None


def test_cancelled_flight_shows_outcome_not_prediction(monkeypatch):
    f = adb_flight("Expected", sched_dep=NOW + timedelta(hours=1))
    f["status"] = "Canceled"
    fake_adb(monkeypatch, [f])
    d = client.get("/api/live/flight/a1b2c3").json()
    assert d["prediction"] is None and d["outcome"] == {"cancelled": True, "diverted": False}
