"""Live-accuracy matching: logged predictions joined to (fake) BTS outcomes."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import data  # noqa: E402
import match_outcomes as mo  # noqa: E402


def rec(kind, flight, prob, model, likely=None, minutes=None, t="2026-05-01T10:00:00+00:00"):
    return json.dumps({"logged_at": t, "kind": kind, "flight": flight,
                       "prediction": {"probability": prob, "likely_delayed": prob >= 0.3 if likely is None else likely,
                                      "expected_arrival_delay_min": minutes, "model": model}, "outcome": None})


def test_matching_by_number_and_by_route_time(tmp_path):
    log = tmp_path / "p.jsonl"
    log.write_text("\n".join([
        rec("live", {"number": "DL423", "origin": "JFK", "dest": "LAX", "date": "2026-05-03", "dep_time": "17:30"}, 0.7, "inflight", minutes=25),
        rec("live", {"number": "DL423", "origin": "JFK", "dest": "LAX", "date": "2026-05-03", "dep_time": "17:30"}, 0.9, "inflight",
            t="2026-05-03T23:00:00+00:00"),                                         # repeat: only the first counts
        rec("form", {"carrier": "UA", "origin": "ORD", "dest": "SFO", "date": "2026-05-04", "dep_time": "08:05"}, 0.2, "weather"),
        rec("form", {"carrier": "AA", "origin": "DFW", "dest": "MIA", "date": "2026-05-04", "dep_time": "09:00"}, 0.4, "weather"),
        rec("form", {"carrier": "WN", "origin": "DAL", "dest": "HOU", "date": "2026-09-30", "dep_time": "07:00"}, 0.1, "schedule"),
        "",
    ]), encoding="utf-8")
    flights = data.normalise(pd.DataFrame({
        "FlightDate": ["2026-05-03", "2026-05-04", "2026-05-04"], "Carrier": ["DL", "UA", "AA"], "TailNum": ["N1", "N2", "N3"],
        "FlightNum": [423, 1000, 55], "Origin": ["JFK", "ORD", "DFW"], "Dest": ["LAX", "SFO", "MIA"],
        "CRSDepTime": [1730, 805, 900], "CRSArrTime": [2045, 1040, 1300], "CRSElapsedTime": [375, 275, 180],
        "Distance": [2475, 1846, 1121], "DepDelay": [40, 0, 0], "ArrDelay": [31, -5, None], "ArrDel15": [1, 0, None],
        "Cancelled": [0, 0, 1], "Diverted": [0, 0, 0]}))
    m = mo.match(mo.load_log(log), flights)
    s = mo.summarise(m, "2026-05-31")
    assert s["predictions_logged"] == 5 and s["unique_flights_x_model"] == 4
    assert s["waiting_for_bts"] == 1 and s["cancelled_or_diverted"] == 1 and s["not_found_in_bts"] == 0
    assert s["by_model"]["inflight"]["flights"] == 1 and s["by_model"]["inflight"]["brier"] == round((0.7 - 1) ** 2, 4)
    assert s["by_model"]["inflight"]["minutes_mae"] == 6.0
    assert s["by_model"]["weather"]["flights"] == 1 and s["by_model"]["weather"]["label_right"] == 1.0
