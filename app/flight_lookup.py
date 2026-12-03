"""Look up a flight's route and scheduled times from its flight number (AeroDataBox API).

Setup (free "Basic" plan, about 400 API units a month):
  1. Sign up at https://rapidapi.com/aedbx-aedbx/api/aerodatabox and subscribe to Basic.
  2. Put your key in a file called .env in the project folder:
         AERODATABOX_KEY=your-rapidapi-key
     (.env is git-ignored, so the key never ends up on GitHub.)

Results are cached for CACHE_HOURS per flight number + date to save quota.
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import quota

ROOT = Path(__file__).resolve().parents[1]
HOST = "aerodatabox.p.rapidapi.com"
CACHE_HOURS = 6
TIMEOUT_S = 10

_cache: dict[tuple[str, str], tuple[float, list]] = {}
_lock = threading.Lock()


class LookupError_(Exception):
    """Lookup failed in a way the user should hear about (message is shown on the page)."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def _load_dotenv():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def api_key() -> str | None:
    return os.environ.get("AERODATABOX_KEY") or None


def normalise(number: str) -> str:
    """'dl 423', 'DL-0423', 'DL423' -> 'DL423'. Raises on anything that isn't a flight number."""
    s = re.sub(r"[\s\-]", "", number or "").upper()
    m = re.fullmatch(r"([A-Z0-9]{2})(\d{1,4})", s)
    if not m or m.group(1).isdigit():
        raise LookupError_("That doesn't look like a flight number. Use the airline code plus number, e.g. DL 423.", 422)
    return f"{m.group(1)}{int(m.group(2))}"


def _request(number: str, date: str) -> list:
    url = f"https://{HOST}/flights/number/{urllib.parse.quote(number)}/{date}?dateLocalRole=Departure"
    req = urllib.request.Request(url, headers={"X-RapidAPI-Key": api_key(), "X-RapidAPI-Host": HOST})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        body = r.read()
    return json.loads(body) if body.strip() else []


def _local(point: dict) -> datetime | None:
    """Scheduled time at that airport, as a naive local datetime."""
    st = point.get("scheduledTime") or {}
    if st.get("local"):                       # e.g. "2026-10-10 17:30-04:00"
        return datetime.strptime(st["local"][:16], "%Y-%m-%d %H:%M")
    if st.get("utc"):                         # e.g. "2026-10-10 21:30Z" -> convert with the airport's zone
        tz = (point.get("airport") or {}).get("timeZone")
        if tz:
            utc = datetime.strptime(st["utc"][:16], "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("UTC"))
            return utc.astimezone(ZoneInfo(tz)).replace(tzinfo=None)
    return None


def _parse(raw: list) -> list[dict]:
    legs = []
    # Prefer the operating flight over codeshare listings of the same leg
    ops = [f for f in raw if f.get("codeshareStatus") != "IsCodeshared"] or raw
    for f in ops:
        dep, arr = f.get("departure") or {}, f.get("arrival") or {}
        o, d = (dep.get("airport") or {}).get("iata"), (arr.get("airport") or {}).get("iata")
        td, ta = _local(dep), _local(arr)
        if not (o and d and td and ta):
            continue
        legs.append({
            "number": (f.get("number") or "").replace(" ", ""),
            "carrier": (f.get("airline") or {}).get("iata"),
            "airline_name": (f.get("airline") or {}).get("name"),
            "origin": o, "dest": d,
            "origin_name": (dep.get("airport") or {}).get("shortName") or (dep.get("airport") or {}).get("name"),
            "dest_name": (arr.get("airport") or {}).get("shortName") or (arr.get("airport") or {}).get("name"),
            "date": td.strftime("%Y-%m-%d"),
            "dep_time": td.strftime("%H:%M"),
            "arr_time": ta.strftime("%H:%M"),
            "status": f.get("status"),
        })
    # de-duplicate identical legs, keep departure order
    seen, out = set(), []
    for leg in sorted(legs, key=lambda x: (x["date"], x["dep_time"])):
        k = (leg["origin"], leg["dest"], leg["date"], leg["dep_time"])
        if k not in seen:
            seen.add(k)
            out.append(leg)
    return out


def lookup(number: str, date: str) -> list[dict]:
    """All legs of flight `number` departing on local `date` (YYYY-MM-DD)."""
    n = normalise(number)
    if not api_key():
        raise LookupError_("Flight number lookup isn't set up yet (no AERODATABOX_KEY). Enter the route and times instead.", 503)
    key, now = (n, date), time.time()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_HOURS * 3600:
            return hit[1]
    if not quota.take():
        raise LookupError_(QUOTA_MSG, 503)
    try:
        raw = _request(n, date)
    except urllib.error.HTTPError as e:
        if e.code == 404 or e.code == 204:
            raw = []
        elif e.code in (401, 403):
            raise LookupError_("The flight lookup API key was rejected. Check AERODATABOX_KEY.", 503)
        elif e.code == 429:
            raise LookupError_("Flight lookup limit reached for now. Enter the route and times instead.", 503)
        else:
            raise LookupError_("The flight lookup service had a problem. Try again or enter the route and times.")
    except Exception:
        raise LookupError_("Couldn't reach the flight lookup service. Try again or enter the route and times.")
    legs = _parse(raw if isinstance(raw, list) else [])
    with _lock:
        _cache[key] = (now, legs)
    return legs


def clear_cache():
    with _lock:
        _cache.clear()
        _live_cache.clear()


# --------------------------------------------------------------------------------------------
# Live status of whatever flight an aircraft is flying now (for the map)
# --------------------------------------------------------------------------------------------
QUOTA_MSG = "Live lookups are paused: this month's free API allowance is used up. They restart on the 1st."
LIVE_CACHE_MINUTES = 20
# AeroDataBox FlightStatus, in its enum order (some responses send the number instead of the name)
STATUSES = ["Unknown", "Expected", "EnRoute", "CheckIn", "Boarding", "GateClosed", "Departed", "Delayed",
            "Approaching", "Arrived", "Canceled", "Diverted", "CanceledUncertain"]
IN_AIR = {"departed", "enroute", "approaching"}
CANCELLED = {"canceled", "canceleduncertain"}
_live_cache: dict[str, tuple[float, dict | None]] = {}


def status_name(raw) -> str:
    """'EnRoute', 2, '2' -> 'EnRoute'; anything unrecognised -> 'Unknown'."""
    if isinstance(raw, (int, float)) or (isinstance(raw, str) and raw.strip().isdigit()):
        i = int(raw)
        return STATUSES[i] if 0 <= i < len(STATUSES) else "Unknown"
    if isinstance(raw, str):
        hit = next((s for s in STATUSES if s.lower() == raw.strip().lower()), None)
        return hit or "Unknown"
    return "Unknown"


def _request_path(path: str) -> list:
    url = f"https://{HOST}{path}"
    req = urllib.request.Request(url, headers={"X-RapidAPI-Key": api_key(), "X-RapidAPI-Host": HOST})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        body = r.read()
    if not body.strip():
        return []
    data = json.loads(body)
    return data if isinstance(data, list) else [data]


def _utc(point: dict, field: str) -> datetime | None:
    t = (point.get(field) or {}).get("utc")
    if not t:
        return None
    return datetime.strptime(t[:16], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)


def parse_status(f: dict, now: datetime | None = None) -> dict | None:
    """One AeroDataBox flight -> route, scheduled local times, and what has actually happened so far.

    AeroDataBox's revised and runway times can be ESTIMATES, and its status is sometimes 'Unknown'
    even for planes in the air. So a time only counts as having happened if it is in the past, and
    'Unknown' falls back to those past runway times."""
    now = now or datetime.now(timezone.utc)
    dep, arr = f.get("departure") or {}, f.get("arrival") or {}
    o, d = (dep.get("airport") or {}).get("iata"), (arr.get("airport") or {}).get("iata")
    td, ta = _local(dep), _local(arr)
    s_dep, s_arr = _utc(dep, "scheduledTime"), _utc(arr, "scheduledTime")
    if not (o and d and td and ta):
        return None
    name = status_name(f.get("status"))
    status = name.lower()
    past = lambda t: t if (t is not None and t <= now + timedelta(minutes=2)) else None  # noqa: E731
    r_dep, rw_dep = _utc(dep, "revisedTime"), _utc(dep, "runwayTime")
    r_arr, rw_arr = _utc(arr, "revisedTime"), _utc(arr, "runwayTime")
    cancelled, diverted = status in CANCELLED, status == "diverted"
    # A status that confirms the event makes its times actual. With 'Unknown', only times already in the past count.
    if status in IN_AIR or status in ("arrived", "diverted"):
        departed = True
    else:
        departed = status == "unknown" and past(rw_dep) is not None
        r_dep, rw_dep = past(r_dep), past(rw_dep)
    if status == "arrived":
        landed = True
    else:
        landed = status == "unknown" and past(rw_arr) is not None
        r_arr, rw_arr = past(r_arr), past(rw_arr)
    # Gate departure: revised time once departed; otherwise take-off minus a typical 15-minute taxi
    actual_dep = r_dep if (departed and r_dep) else (rw_dep - timedelta(minutes=15) if (departed and rw_dep) else None)
    actual_arr = r_arr if (landed and r_arr) else (rw_arr + timedelta(minutes=8) if (landed and rw_arr) else None)
    mins = lambda a, b: round((a - b).total_seconds() / 60) if (a and b) else None  # noqa: E731
    return {
        "number": (f.get("number") or "").replace(" ", ""),
        "callsign": f.get("callSign"),
        "carrier": (f.get("airline") or {}).get("iata"),
        "airline_name": (f.get("airline") or {}).get("name"),
        "origin": o, "dest": d,
        "origin_name": (dep.get("airport") or {}).get("shortName") or (dep.get("airport") or {}).get("name"),
        "dest_name": (arr.get("airport") or {}).get("shortName") or (arr.get("airport") or {}).get("name"),
        "date": td.strftime("%Y-%m-%d"), "dep_time": td.strftime("%H:%M"), "arr_time": ta.strftime("%H:%M"),
        "scheduled_minutes": mins(s_arr, s_dep),
        "status": name,
        "cancelled": cancelled, "diverted": diverted,
        "departed": bool(departed and actual_dep), "landed": bool(landed and actual_arr),
        "dep_delay_min": mins(actual_dep, s_dep) if departed else None,
        "arr_delay_min": mins(actual_arr, s_arr) if landed else None,
        "aircraft": {"reg": (f.get("aircraft") or {}).get("reg"), "model": (f.get("aircraft") or {}).get("model")},
        "codeshare": f.get("codeshareStatus") in ("IsCodeshared", 2, "2"),
        "_sched_dep_utc": s_dep.isoformat() if s_dep else None,
    }


def _pick(flights: list[dict], now: datetime) -> dict | None:
    """The flight the aircraft is on now: in the air first, else the one scheduled closest to now."""
    parsed = [p for p in (parse_status(f, now) for f in flights) if p]
    if not parsed:
        return None
    ops = [p for p in parsed if not p["codeshare"]] or parsed
    live = [p for p in ops if p["departed"] and not p["landed"]]
    if live:
        return live[0]
    def dist(p):
        if p["_sched_dep_utc"]:
            t = datetime.fromisoformat(p["_sched_dep_utc"])
        else:   # no UTC time: local time is close enough to choose the nearest leg
            t = datetime.strptime(f"{p['date']} {p['dep_time']}", "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        return abs((t - now).total_seconds())
    return min(ops, key=dist)


def live_flight(hex_code: str, callsign: str | None = None) -> dict | None:
    """Current flight of an aircraft by its ICAO24 transponder code (falls back to the call sign)."""
    if not api_key():
        raise LookupError_("Live flight details aren't set up yet (no AERODATABOX_KEY).", 503)
    key, now = hex_code.lower(), time.time()
    with _lock:
        hit = _live_cache.get(key)
        if hit and now - hit[0] < LIVE_CACHE_MINUTES * 60:
            return hit[1]
    attempts = [f"/flights/icao24/{urllib.parse.quote(key)}?withAircraftImage=false&withLocation=false"]
    if callsign:
        attempts.append(f"/flights/callsign/{urllib.parse.quote(callsign)}?withAircraftImage=false&withLocation=false")
    result = None
    for path in attempts:
        if not quota.take():
            raise LookupError_(QUOTA_MSG, 503)
        try:
            raw = _request_path(path)
        except urllib.error.HTTPError as e:
            if e.code in (404, 204):
                continue
            if e.code in (401, 403):
                raise LookupError_("The flight lookup API key was rejected. Check AERODATABOX_KEY.", 503)
            if e.code == 429:
                raise LookupError_("Flight lookup limit reached for now. Try again later.", 503)
            raise LookupError_("The flight lookup service had a problem. Try again in a minute.")
        except Exception:
            raise LookupError_("Couldn't reach the flight lookup service. Try again in a minute.")
        result = _pick(raw, datetime.now(timezone.utc))
        if result:
            break
    with _lock:
        _live_cache[key] = (now, result)
    return result
