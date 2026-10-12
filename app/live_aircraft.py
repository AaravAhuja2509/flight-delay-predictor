"""Live positions of airline flights over the US, from adsb.lol (free, community-run, no key).

A background thread sweeps the continental US in 250-nautical-mile circles, one request every
POLL_SECONDS (polite to a volunteer service), so the whole country refreshes about every
1.5 minutes. Only airline-style call signs (e.g. DAL423, UAL1234) are kept: those are the
flights we can look up and predict. Planes not heard from for STALE_SECONDS are dropped.

adsb.lol has no CORS, so the browser always goes through our /api/live/aircraft endpoint.
"""
import json
import re
import threading
import time
import urllib.request

URL = "https://api.adsb.lol/v2/lat/{lat}/lon/{lon}/dist/{dist}"
DIST_NM = 250
POLL_SECONDS = 3.0
STALE_SECONDS = 240
USER_AGENT = "flight-delay-predictor (student project; github.com/AaravAhuja2509/flight-delay-predictor)"
AIRLINE_CALLSIGN = re.compile(r"^[A-Z]{3}\d{1,4}[A-Z]?$")

# Circles covering the continental US (radius 250 nm ~ 4.2 deg latitude)
TILES = [(lat, lon) for lat in (27.0, 33.0, 39.0, 45.0) for lon in (-121.0, -113.5, -106.0, -98.5, -91.0, -83.5, -76.0, -69.5)
         if not (lat == 27.0 and lon in (-121.0, -113.5)) and not (lat == 45.0 and lon == -69.5)]

_store: dict[str, dict] = {}
_lock = threading.Lock()
_thread: threading.Thread | None = None
_stats = {"tiles_ok": 0, "tiles_failed": 0, "last_ok": None}


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())


def parse(payload: dict, now: float) -> list[dict]:
    """adsb.lol response -> compact plane records (airline call signs with a position only)."""
    out = []
    for a in payload.get("ac") or []:
        cs = (a.get("flight") or "").strip().upper()
        if not AIRLINE_CALLSIGN.match(cs) or a.get("lat") is None or a.get("lon") is None:
            continue
        alt = a.get("alt_baro")
        out.append({
            "hex": (a.get("hex") or "").lower().lstrip("~"),
            "cs": cs,
            "lat": round(float(a["lat"]), 4), "lon": round(float(a["lon"]), 4),
            "trk": round(float(a.get("track") or a.get("true_heading") or 0)),
            "alt": "ground" if alt == "ground" else (int(alt) if isinstance(alt, (int, float)) else None),
            "gs": round(float(a["gs"])) if a.get("gs") is not None else None,
            "type": a.get("t"), "reg": a.get("r"),
            "t": now - float(a.get("seen_pos") or a.get("seen") or 0),
        })
    return [p for p in out if p["hex"]]


def ingest(planes: list[dict]):
    with _lock:
        for p in planes:
            old = _store.get(p["hex"])
            if old is None or p["t"] >= old["t"]:
                _store[p["hex"]] = p


def prune(now: float):
    with _lock:
        for k in [k for k, v in _store.items() if now - v["t"] > STALE_SECONDS]:
            del _store[k]


def _loop():
    i = 0
    while True:
        lat, lon = TILES[i % len(TILES)]
        i += 1
        try:
            now = time.time()
            ingest(parse(_get(URL.format(lat=lat, lon=lon, dist=DIST_NM)), now))
            prune(now)
            _stats["tiles_ok"] += 1
            _stats["last_ok"] = now
        except Exception:
            _stats["tiles_failed"] += 1
        time.sleep(POLL_SECONDS)


def start():
    """Start the poller once (called lazily on the first map request)."""
    global _thread
    if _thread is None or not _thread.is_alive():
        _thread = threading.Thread(target=_loop, name="adsb-poller", daemon=True)
        _thread.start()


def snapshot(bbox: tuple[float, float, float, float] | None = None) -> list[dict]:
    """Current planes, optionally inside (south, west, north, east)."""
    with _lock:
        planes = list(_store.values())
    if bbox:
        s, w, n, e = bbox
        planes = [p for p in planes if s <= p["lat"] <= n and w <= p["lon"] <= e]
    return planes


def get(hex_code: str) -> dict | None:
    with _lock:
        return _store.get(hex_code.lower())


def status() -> dict:
    with _lock:
        n = len(_store)
    return {"planes": n, "tiles": len(TILES), "seconds_per_full_sweep": round(len(TILES) * POLL_SECONDS),
            **_stats, "running": _thread is not None and _thread.is_alive()}


def clear():
    with _lock:
        _store.clear()
