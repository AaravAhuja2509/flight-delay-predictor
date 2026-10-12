"""Append-only log of every prediction (data/predictions.jsonl).

This is the start of the feedback loop: each line records what was predicted, for which flight,
with which model, so it can later be matched to what really happened (OpenSky / BTS) to measure
live accuracy and to add real outcomes to the next retraining.
"""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_lock = threading.Lock()


def _path() -> Path:
    return Path(os.environ.get("FDP_LOG_FILE", ROOT / "data" / "predictions.jsonl"))


def write(kind: str, flight: dict, result: dict | None):
    rec = {
        "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": kind,
        "flight": {k: flight.get(k) for k in ("number", "callsign", "carrier", "origin", "dest", "date",
                                              "dep_time", "arr_time", "status", "dep_delay_min") if k in flight},
        "prediction": None if result is None else {k: result.get(k) for k in
                                                   ("probability", "likely_delayed", "expected_arrival_delay_min", "model")},
        "outcome": None,   # filled in later by the outcome-matching job
    }
    try:
        with _lock:
            p = _path()
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
    except OSError:
        pass  # logging must never break a prediction


def read() -> list[dict]:
    try:
        return [json.loads(line) for line in _path().read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        return []
