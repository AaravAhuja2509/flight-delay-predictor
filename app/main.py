"""FastAPI service: POST /api/predict  ->  delay probability for a scheduled flight.

Two models:
  * weather model   - used when the flight is inside the 16-day forecast window and live
                      forecasts load (Open-Meteo, origin at departure + destination at arrival)
  * schedule model  - fallback for later dates, unknown airports, or if the forecast API fails

Run locally:  uvicorn app.main:app --reload
"""
import json
import sys
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

import math
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
from features import build_features  # noqa: E402
from weather import WMO_TEXT, add_weather, flight_times, prepare_weather  # noqa: E402
import flight_lookup  # noqa: E402
import live_aircraft  # noqa: E402
import logbook  # noqa: E402
import quota  # noqa: E402
import weather_live  # noqa: E402

SCHED = joblib.load(ROOT / "models" / "model.joblib")
WX_PATH = ROOT / "models" / "model_weather.joblib"
WX = joblib.load(WX_PATH) if WX_PATH.exists() else None
INFLIGHT_PATH = ROOT / "models" / "model_inflight.joblib"
INFLIGHT = joblib.load(INFLIGHT_PATH) if INFLIGHT_PATH.exists() else None
META = json.loads((ROOT / "models" / "meta.json").read_text())
ROUTES, ROUTE_CARRIERS, BASE_RATE = META["routes"], META["route_carriers"], META["base_rate"]
AIRPORTS = json.loads((ROOT / "models" / "airports.json").read_text())
LOW_CUTOFF = 0.12  # roughly the lowest-risk quarter of flights

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

app = FastAPI(title="Flight Delay Predictor")


class FlightIn(BaseModel):
    carrier: str = Field(min_length=2, max_length=3)
    origin: str = Field(min_length=3, max_length=3)
    dest: str = Field(min_length=3, max_length=3)
    date: Date
    dep_time: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$", description="scheduled departure, local HH:MM")
    arr_time: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$", description="scheduled arrival, local HH:MM")


def _hhmm(s: str) -> int:
    return int(s.replace(":", ""))


def _pretty_time(hhmm: int) -> str:
    h, m = divmod(hhmm, 100)
    return f"{(h % 12) or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"


def _in_forecast_window(d: Date) -> bool:
    today = Date.today()
    return today - timedelta(days=1) <= d <= today + timedelta(days=weather_live.FORECAST_DAYS - 1)


def _labels(row: pd.Series, f: FlightIn) -> dict:
    """Readable text for each model feature, used to explain the top factors."""
    dep, arr = _pretty_time(_hhmm(f.dep_time)), _pretty_time(_hhmm(f.arr_time))
    out = {
        "Carrier": f"Airline {f.carrier}",
        "Origin": f"Departing {f.origin}",
        "Dest": f"Arriving {f.dest}",
        "Month": f"Travelling in {MONTHS[int(row['Month']) - 1]}",
        "DayOfWeek": f"Flying on a {DAYS[int(row['DayOfWeek']) - 1]}",
        "IsWeekend": "Weekend travel" if row["IsWeekend"] else "Weekday travel",
        "DepHour": f"Departure around {dep}",
        "DepMinuteOfDay": f"Departure around {dep}",
        "ArrHour": f"Arrival around {arr}",
        "DaysToHoliday": "Close to a US holiday" if row["DaysToHoliday"] <= 3 else "Not near a US holiday",
        "IsHoliday": "On a US holiday" if row["IsHoliday"] else "Not on a US holiday",
        "CRSElapsedTime": "Scheduled flight length",
        "Distance": "Route distance",
    }
    for p, ap, when in (("o_", f.origin, "at departure"), ("d_", f.dest, "at arrival")):
        v = lambda k: row.get(p + k)  # noqa: E731
        if pd.isna(v("temp")):
            continue
        out.update({
            p + "precip": f"Rain/snow at {ap} {when} ({v('precip'):.1f} mm/h)",
            p + "precip_3h": f"Rain/snow at {ap} {when} ({v('precip_3h'):.1f} mm in 3h)",
            p + "snowfall_3h": f"Snowfall at {ap} {when} ({v('snowfall_3h'):.1f} cm in 3h)",
            p + "snow_depth": f"Snow on the ground at {ap}",
            p + "snow": f"Snow at {ap} {when}" if v("snow") else f"No snow at {ap}",
            p + "temp": f"Temperature at {ap} {when} ({v('temp'):.0f}°C)",
            p + "dewspread": f"Humidity / fog risk at {ap} {when}",
            p + "cloud_low": f"Low cloud at {ap} {when} ({v('cloud_low'):.0f}%)",
            p + "wind": f"Wind at {ap} {when} ({v('wind'):.0f} km/h)",
            p + "gust": f"Wind gusts at {ap} {when} ({v('gust'):.0f} km/h)",
            p + "pressure": f"Air pressure at {ap} {when}",
        })
    return out


def _conditions(raw: pd.DataFrame, prepared: pd.DataFrame, airport: str, when: pd.Timestamp) -> dict | None:
    """Short weather summary for one airport-hour, shown on the page."""
    r = raw[(raw["airport"] == airport) & (pd.to_datetime(raw["time"]) == when)]
    p = prepared[(prepared["airport"] == airport) & (prepared["time"] == when)]
    if r.empty or p.empty:
        return None
    code, p = r["weather_code"].iloc[0], p.iloc[0]
    return {
        "airport": airport,
        "time": when.strftime("%a %d %b, %H:00 local"),
        "conditions": WMO_TEXT.get(int(code), "Unknown") if pd.notna(code) else "Unknown",
        "temp_c": round(float(p["temp"]), 1),
        "precip_mm_3h": round(float(p["precip_3h"]), 1),
        "wind_kmh": round(float(p["wind"])),
        "gust_kmh": round(float(p["gust"])),
    }


def _predict(bundle: dict, X: pd.DataFrame):
    X = X[bundle["features"]].copy()
    for c, t in bundle["cat_types"].items():
        X[c] = X[c].astype(t)
    p = float(bundle["model"].predict_proba(X)[0, 1])
    contrib = bundle["model"].booster_.predict(X, pred_contrib=True)[0][:-1]  # last column = bias
    return p, list(zip(X.columns, contrib)), X.iloc[0]


@app.get("/api/options")
def options():
    """Valid routes and the airlines that fly each one (the form only offers these)."""
    return {"routes": {k: sorted(v) for k, v in ROUTE_CARRIERS.items() if k in ROUTES},
            "forecast_days": weather_live.FORECAST_DAYS, "weather_model": WX is not None,
            "flight_lookup": flight_lookup.api_key() is not None}


@app.get("/api/flight-lookup")
def flight_lookup_endpoint(number: str, date: Date):
    """Flight number + departure date -> legs with route and scheduled local times."""
    try:
        legs = flight_lookup.lookup(number, date.isoformat())
    except flight_lookup.LookupError_ as e:
        raise HTTPException(e.status, str(e))
    if not legs:
        raise HTTPException(404, f"No flight {flight_lookup.normalise(number)} found departing on {date.isoformat()}. "
                                 "Check the number and date (use the departure date in local time).")
    for leg in legs:
        route = f"{leg['origin']}-{leg['dest']}"
        if route not in ROUTES:
            leg["supported"], leg["reason"] = False, f"{route} isn't in the US domestic training data, so the model can't predict it."
        elif leg["carrier"] not in ROUTE_CARRIERS.get(route, []):
            leg["supported"], leg["reason"] = False, (f"{leg['carrier']} didn't fly {route} in the 2017 training data, "
                                                      "so the model can't predict this airline on this route.")
        else:
            leg["supported"], leg["reason"] = True, None
    return {"legs": legs}


@app.post("/api/predict")
def predict(f: FlightIn):
    carrier, origin, dest = f.carrier.upper(), f.origin.upper(), f.dest.upper()
    route = f"{origin}-{dest}"
    if route not in ROUTES:
        raise HTTPException(422, f"No data for route {route}. Pick one of the routes in the list (US domestic only).")
    if carrier not in ROUTE_CARRIERS.get(route, []):
        raise HTTPException(422, f"{carrier} has no flights on {route} in the training data.")
    f = f.model_copy(update={"carrier": carrier, "origin": origin, "dest": dest})

    stats = ROUTES[route]
    out = _schedule_prediction(f, elapsed=stats["elapsed"], distance=stats["distance"])
    logbook.write("form", f.model_dump(mode="json"), out)
    return out


def _flight_row(f, elapsed: float, distance: float) -> pd.DataFrame:
    return pd.DataFrame([{
        "FlightDate": f.date, "Carrier": f.carrier, "Origin": f.origin, "Dest": f.dest,
        "CRSDepTime": _hhmm(f.dep_time), "CRSArrTime": _hhmm(f.arr_time),
        "CRSElapsedTime": elapsed, "Distance": distance,
    }])


def _live_weather(row: pd.DataFrame, X: pd.DataFrame, origin: str, dest: str, d: Date):
    """Returns (features with weather or None, weather cards, reason if not available)."""
    if not _in_forecast_window(d):
        return None, None, f"Live forecasts only cover the next {weather_live.FORECAST_DAYS} days, so this uses the schedule-only model."
    if origin not in AIRPORTS or dest not in AIRPORTS:
        return None, None, "No coordinates for one of these airports, so this uses the schedule-only model."
    raw = weather_live.fetch_many({a: AIRPORTS[a] for a in {origin, dest}})
    if raw is None:
        return None, None, "The weather forecast service didn't respond, so this uses the schedule-only model."
    prepared = prepare_weather(raw)
    Xw = add_weather(X, row, prepared)
    if pd.isna(Xw.loc[0, "o_temp"]):
        return None, None, "No forecast for the departure hour yet, so this uses the schedule-only model."
    dep_dt, arr_dt = flight_times(row)
    return Xw, {"origin": _conditions(raw, prepared, origin, dep_dt[0]),
                "dest": _conditions(raw, prepared, dest, arr_dt[0])}, None


def _factors(contrib, labels: dict, n: int = 5) -> list[dict]:
    factors, seen = [], set()
    for name, val in sorted(contrib, key=lambda kv: -abs(kv[1])):
        text = labels.get(name)
        if text is None or text in seen or abs(val) < 0.02:
            continue
        seen.add(text)
        factors.append({"text": text, "effect": "raises risk" if val > 0 else "lowers risk", "weight": round(float(val), 3)})
        if len(factors) == n:
            break
    return factors


def _schedule_prediction(f, elapsed: float, distance: float) -> dict:
    """Pre-departure prediction (weather model inside the forecast window, schedule-only otherwise)."""
    row = _flight_row(f, elapsed, distance)
    X = build_features(row)
    mode, weather_info, reason = "schedule", None, "Weather model not available."
    if WX is not None:
        Xw, weather_info, reason = _live_weather(row, X, f.origin, f.dest, f.date)
        if Xw is not None:
            X, mode = Xw, "weather"

    bundle = WX if mode == "weather" else SCHED
    p, contrib, xrow = _predict(bundle, X)
    thr = bundle["threshold"]
    risk = "Low" if p < LOW_CUTOFF else ("Moderate" if p < thr else "High")
    note = ("Uses the live weather forecast for both airports. Model trained on 2017 US domestic flights."
            if mode == "weather" else f"{reason} Model trained on 2017 US domestic flights.")
    return {
        "probability": round(p, 4),
        "risk": risk,
        "likely_delayed": p >= thr,
        "average_flight_probability": round(BASE_RATE, 3),
        "model": mode,
        "weather": weather_info,
        "factors": _factors(contrib, _labels(xrow, f)),
        "route": f"{f.origin}-{f.dest}",
        "note": note,
    }


def _inflight_prediction(f, dep_delay: int, elapsed: float, distance: float) -> dict:
    """Plane has left the gate: chance it lands 15+ min late and expected arrival delay in minutes."""
    row = _flight_row(f, elapsed, distance)
    X = build_features(row)
    Xw, weather_info, _ = _live_weather(row, X, f.origin, f.dest, f.date)
    X = Xw if Xw is not None else X
    X["DepDelay"] = float(max(-60, min(600, dep_delay)))
    for c in INFLIGHT["features"]:
        if c not in X:
            X[c] = np.nan   # weather unavailable -> missing, which the model was trained to handle
    p, contrib, xrow = _predict(INFLIGHT, X)
    Xr = X[INFLIGHT["features"]].copy()
    for c, t in INFLIGHT["cat_types"].items():
        Xr[c] = Xr[c].astype(t)
    minutes = float(INFLIGHT["regressor"].predict(Xr)[0])
    thr = INFLIGHT["threshold"]
    labels = _labels(xrow, f)
    labels["DepDelay"] = (f"Left the gate {dep_delay} min late" if dep_delay > 0 else
                          f"Left the gate {abs(dep_delay)} min early" if dep_delay < 0 else "Left the gate on time")
    return {
        "probability": round(p, 4),
        "risk": "Low" if p < LOW_CUTOFF else ("Moderate" if p < thr else "High"),
        "likely_delayed": p >= thr,
        "expected_arrival_delay_min": round(minutes),
        "model": "inflight",
        "weather": weather_info,
        "factors": _factors(contrib, labels),
        "route": f"{f.origin}-{f.dest}",
        "note": "Already in the air: uses its actual departure time" +
                (" and the live weather forecast." if Xw is not None else ".") + " Model trained on 2017 US domestic flights.",
    }


# ------------------------------------------------------------------------------------------------
# Live map: planes in the sky right now, click one to see its delay prediction
# ------------------------------------------------------------------------------------------------
def _miles(a: str, b: str) -> float | None:
    if a not in AIRPORTS or b not in AIRPORTS:
        return None
    la1, lo1, la2, lo2 = map(math.radians, (AIRPORTS[a]["lat"], AIRPORTS[a]["lon"], AIRPORTS[b]["lat"], AIRPORTS[b]["lon"]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(h))


@app.get("/api/live/aircraft")
def live_aircraft_endpoint(south: float | None = None, west: float | None = None,
                           north: float | None = None, east: float | None = None):
    """Airline flights currently over the US: [hex, callsign, lat, lon, track, altitude_ft|'ground', speed_kt, type]."""
    live_aircraft.start()
    bbox = (south, west, north, east) if None not in (south, west, north, east) else None
    planes = live_aircraft.snapshot(bbox)
    return {"count": len(planes), "status": live_aircraft.status(),
            "aircraft": [[p["hex"], p["cs"], p["lat"], p["lon"], p["trk"], p["alt"], p["gs"], p["type"]] for p in planes]}


@app.get("/api/live/flight/{hex_code}")
def live_flight_endpoint(hex_code: str):
    """The flight this aircraft is operating, what has happened so far, and the delay prediction."""
    plane = live_aircraft.get(hex_code)
    try:
        info = flight_lookup.live_flight(hex_code, plane["cs"] if plane else None)
    except flight_lookup.LookupError_ as e:
        raise HTTPException(e.status, str(e))
    if not info:
        raise HTTPException(404, "Couldn't find a scheduled airline flight for this aircraft right now.")
    out = {"flight": info, "plane": plane, "quota": quota.used(), "prediction": None, "outcome": None, "reason": None}
    o, d = info["origin"], info["dest"]
    out["airports"] = {k: [AIRPORTS[k]["lat"], AIRPORTS[k]["lon"]] for k in (o, d) if k in AIRPORTS}
    if o not in AIRPORTS or d not in AIRPORTS:
        out["reason"] = f"{o} → {d} is outside the US airports the model was trained on, so there's no prediction."
        return out
    if info["landed"]:
        late = info["arr_delay_min"]
        out["outcome"] = {"arr_delay_min": late, "late": late is not None and late >= 15}
        return out
    route = f"{o}-{d}"
    elapsed = info["scheduled_minutes"] or ROUTES.get(route, {}).get("elapsed") or 120
    distance = ROUTES.get(route, {}).get("distance") or _miles(o, d) or 800
    f = SimpleNamespace(carrier=info["carrier"] or "??", origin=o, dest=d, date=Date.fromisoformat(info["date"]),
                        dep_time=info["dep_time"], arr_time=info["arr_time"])
    if info["departed"] and info["dep_delay_min"] is not None and INFLIGHT is not None:
        pred = _inflight_prediction(f, info["dep_delay_min"], elapsed, distance)
    else:
        pred = _schedule_prediction(f, elapsed, distance)
    if f.carrier not in SCHED["cat_types"]["Carrier"].categories:
        pred["note"] += f" {f.carrier} isn't in the 2017 data, so the airline itself isn't factored in."
    out["prediction"] = pred
    logbook.write("live", {**info, "callsign": plane["cs"] if plane else None}, pred)
    return out


@app.get("/api/live/quota")
def live_quota():
    return quota.used()


@app.get("/health")
def health():
    return {"status": "ok", "weather_model": WX is not None, "inflight_model": INFLIGHT is not None,
            "live_feed": live_aircraft.status()}


app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/live")
def live_page():
    return FileResponse(ROOT / "app" / "static" / "live.html")
