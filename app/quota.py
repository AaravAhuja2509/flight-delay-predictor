"""Monthly budget for paid-per-call APIs (AeroDataBox free plan: ~400 units a month).

Every call is counted in data/api_quota.json before it is made; once the month's budget is
used, calls are refused until the 1st of next month instead of running into the provider's limit.

Settings (environment or .env):
    AERODATABOX_MONTHLY_UNITS   budget to stay under (default 380, leaving a small margin)
    AERODATABOX_UNITS_PER_CALL  units one flight-status call costs (default 2, conservative)
"""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_lock = threading.Lock()


def _path() -> Path:
    return Path(os.environ.get("FDP_QUOTA_FILE", ROOT / "data" / "api_quota.json"))


def budget() -> int:
    return int(os.environ.get("AERODATABOX_MONTHLY_UNITS", 380))


def per_call() -> int:
    return int(os.environ.get("AERODATABOX_UNITS_PER_CALL", 2))


def _month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _read() -> dict:
    p = _path()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("month") == _month():
            return d
    except (OSError, ValueError):
        pass
    return {"month": _month(), "units": 0, "calls": 0}


def used() -> dict:
    with _lock:
        d = _read()
    return {**d, "budget": budget(), "remaining_calls": max(0, (budget() - d["units"]) // per_call())}


def take(units: int | None = None) -> bool:
    """Reserve units for one call. Returns False (and reserves nothing) if over budget."""
    units = per_call() if units is None else units
    with _lock:
        d = _read()
        if d["units"] + units > budget():
            return False
        d["units"] += units
        d["calls"] += 1
        p = _path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(d), encoding="utf-8")
        return True
