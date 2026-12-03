"""Download recent US flight data (BTS) and archived weather forecasts (Open-Meteo) for training.

Run from the project folder on a normal internet connection (free, no keys):

    pip install -r requirements-train.txt
    python scripts/download_data.py              # flights, then weather   (resumable: re-run any time)
    python scripts/download_data.py flights      # only flights
    python scripts/download_data.py weather      # only weather (needs the flights first)
    python scripts/download_data.py status       # what has been downloaded so far

FLIGHTS  BTS "Reporting Carrier On-Time Performance": one ZIP per month (~25-30 MB) from
         https://transtats.bts.gov/PREZIP/. Each month is slimmed to the columns this project uses
         and saved as data/bts/flights_YYYY_MM.parquet (~8 MB). Months BTS hasn't published yet are skipped.
         If downloads are blocked, save the ZIPs from your browser into data/raw/bts/ and re-run.

WEATHER  Open-Meteo Historical Forecast API: the hourly forecasts that were actually issued at the
         time, from the same weather models the app's live forecasts use (so the model trains on the
         same kind of data it sees when you use it). Busiest airports first.
         The free tier allows 10,000 weighted calls a day and ~200 airports x 3 years needs ~14,000,
         so the script pauses by itself when a limit is hit and carries on. Leave it running, or
         stop it (Ctrl+C) and re-run later: finished pieces are kept in data/weather/cache/.
"""
import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

try:  # use the operating system's certificate store (fixes "certificate verify failed" with BTS on Windows)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import BTS_DIR, load_flights, normalise, resolve  # noqa: E402
from weather import API_VARS  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "bts"
WX_DIR = ROOT / "data" / "weather"
WX_CACHE = WX_DIR / "cache"
WX_OUT = WX_DIR / "weather_hist_forecast.parquet"
BTS_URL = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip"
WX_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
UA = "Mozilla/5.0 (compatible; flight-delay-predictor/2.0; +https://github.com/AaravAhuja2509/flight-delay-predictor)"


# ----------------------------------------------------------------------------------------------- flights
def _months(start: str):
    y, m = map(int, start.split("-"))
    today = date.today()
    while (y, m) < (today.year, today.month):  # the current month is never published yet
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def _download(url: str, dest: Path) -> bool:
    """Stream url to dest. False if BTS hasn't published it (404). Raises on other problems."""
    part = dest.with_suffix(".part")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as fh:
                total, done, last = int(r.headers.get("Content-Length") or 0), 0, 0
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
                    done += len(chunk)
                    if total and done - last > 5 << 20:
                        print(f"\r   {done / total:5.0%} of {total / 1e6:.0f} MB", end="", flush=True)
                        last = done
            print("\r" + " " * 30 + "\r", end="")
            part.replace(dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):   # BTS answers a not-yet-published month with one of these
                return False
            if attempt == 3:
                raise
            print(f"   HTTP {e.code}, retrying in 30s", flush=True)
        except (OSError, http.client.HTTPException) as e:
            if attempt == 3:
                raise RuntimeError(f"download failed ({e}). If this keeps happening, download the ZIP in your "
                                   f"browser from {url} into {RAW_DIR} and re-run.") from e
            print(f"   network problem ({type(e).__name__}), retrying in 30s", flush=True)
        time.sleep(30)
    return False


def _slim(zip_path: Path, out: Path) -> int:
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        header = pd.read_csv(zf.open(name), nrows=0, encoding="latin-1").columns.tolist()
        rename = resolve(header)
        raw = pd.read_csv(zf.open(name), usecols=list(rename), dtype=str, encoding="latin-1").rename(columns=rename)
    df = normalise(raw)
    df.to_parquet(out, index=False, compression="zstd")
    return len(df)


def _valid_parquet(path: Path) -> bool:
    """True only for a readable, non-empty parquet file (copies can end up 0 bytes)."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).metadata.num_rows > 0
    except Exception:
        return False


def flights(start: str, keep_zips: bool):
    BTS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for y, m in _months(start):
        out = BTS_DIR / f"flights_{y}_{m:02d}.parquet"
        if _valid_parquet(out):
            continue
        if out.exists():
            print(f"{y}-{m:02d}: existing file is empty or damaged, downloading again", flush=True)
            out.unlink()
        url = BTS_URL.format(y=y, m=m)
        manual = [p for p in RAW_DIR.glob(f"*_{y}_{m}.zip")]
        zip_path = manual[0] if manual else RAW_DIR / url.rsplit("/", 1)[1]
        age = (date.today().year - y) * 12 + date.today().month - m
        if not manual:
            print(f"{y}-{m:02d}: downloading", flush=True)
            try:
                ok = _download(url, zip_path) and zipfile.is_zipfile(zip_path)   # an error page isn't a ZIP
            except Exception as e:
                if age > 6:
                    raise
                print(f"{y}-{m:02d}: not available from BTS yet ({type(e).__name__})", flush=True)
                break
            if not ok:
                zip_path.unlink(missing_ok=True)
                if age > 6:
                    print(f"{y}-{m:02d}: NOT FOUND at {url}")
                    continue
                print(f"{y}-{m:02d}: not published by BTS yet", flush=True)
                break   # later months won't be published either
        elif not zipfile.is_zipfile(zip_path):
            sys.exit(f"{zip_path} is not a valid ZIP file. Delete it and re-run.")
        n = _slim(zip_path, out)
        print(f"{y}-{m:02d}: {n:,} flights -> {out.relative_to(ROOT)}", flush=True)
        if not manual and not keep_zips:
            zip_path.unlink()
    files = sorted(BTS_DIR.glob("flights_*.parquet"))
    print(f"\nflights ready: {len(files)} months ({files[0].stem[8:]} to {files[-1].stem[8:]})" if files else "no flight data")


# ----------------------------------------------------------------------------------------------- weather
def _wait_seconds(reason: str) -> int:
    now = datetime.now(timezone.utc)
    r = reason.lower()
    if "daily" in r:
        nxt = (now + timedelta(days=1)).replace(hour=0, minute=1, second=0, microsecond=0)
    elif "hourly" in r:
        nxt = (now + timedelta(hours=1)).replace(minute=1, second=0, microsecond=0)
    else:
        return 65
    return int((nxt - now).total_seconds()) + 5


def _wx_get(params: dict) -> dict:
    url = f"{WX_URL}?{urllib.parse.urlencode(params)}"
    for attempt in range(200):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read())
            if data.get("error"):
                raise RuntimeError(data.get("reason"))
            return data
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if e.code == 429:
                try:
                    reason = json.loads(body).get("reason", body)
                except ValueError:
                    reason = body
                wait = _wait_seconds(reason)
                resume = (datetime.now() + timedelta(seconds=wait)).strftime("%H:%M")
                print(f"   Open-Meteo limit: {reason.strip()[:90]}. Pausing until about {resume} (leave this running)",
                      flush=True)
                time.sleep(wait)
                continue
            if e.code >= 500:
                time.sleep(60)
                continue
            raise RuntimeError(f"Open-Meteo refused the request: HTTP {e.code} {body[:200]}")
        except (OSError, json.JSONDecodeError, http.client.HTTPException) as e:
            print(f"   network problem ({type(e).__name__}), retrying in 20s", flush=True)
            time.sleep(20)
    raise RuntimeError("gave up after repeated errors")


def _quarters(start: date, end: date):
    q = date(start.year, 3 * ((start.month - 1) // 3) + 1, 1)
    while q <= end:
        nq = date(q.year + (q.month == 10), 1 if q.month == 10 else q.month + 3, 1)
        yield max(q, start), min(nq - timedelta(days=1), end)
        q = nq


def weather(n_airports: int):
    try:
        f = load_flights(columns=["FlightDate", "Origin", "Dest"])
    except FileNotFoundError as e:
        sys.exit(str(e))
    airports = json.loads((ROOT / "models" / "airports.json").read_text(encoding="utf-8"))
    counts = pd.concat([f.Origin.astype(str), f.Dest.astype(str)]).value_counts()
    ranked = [a for a in counts.index if a in airports][:n_airports]
    skipped = [a for a in counts.index[:n_airports] if a not in airports]
    covered = f.Origin.astype(str).isin(ranked) & f.Dest.astype(str).isin(ranked)
    start = f.FlightDate.min().date()
    end = min(f.FlightDate.max().date() + timedelta(days=1), date.today() - timedelta(days=3))
    del f
    WX_CACHE.mkdir(parents=True, exist_ok=True)
    (WX_DIR / "airports_fetched.json").write_text(json.dumps(
        {"airports": ranked, "start": str(start), "end": str(end),
         "flights_with_both_airports_covered": round(float(covered.mean()), 4), "no_coordinates": skipped}, indent=1), encoding="utf-8")
    chunks = [(a, s, e) for a in ranked for s, e in _quarters(start, end)]
    todo = [c for c in chunks if not (WX_CACHE / f"{c[0]}_{c[1]}_{c[2]}.json").exists()]
    print(f"weather: {len(ranked)} airports (both airports covered for {covered.mean():.1%} of flights), "
          f"{start} to {end}; {len(chunks) - len(todo)}/{len(chunks)} pieces already done", flush=True)
    t0 = time.time()
    for i, (a, s, e) in enumerate(todo, 1):
        data = _wx_get({"latitude": airports[a]["lat"], "longitude": airports[a]["lon"], "start_date": str(s),
                        "end_date": str(e), "hourly": ",".join(API_VARS), "timezone": "auto"})
        (WX_CACHE / f"{a}_{s}_{e}.json").write_text(json.dumps({"timezone": data.get("timezone"), "hourly": data["hourly"]}), encoding="utf-8")
        if i % 25 == 0 or i == len(todo):
            rate = i / max(time.time() - t0, 1)
            print(f"   {i}/{len(todo)} pieces ({a} {s}), about {(len(todo) - i) / rate / 60:.0f} min left if no pauses",
                  flush=True)
        time.sleep(0.15)
    assemble()


def assemble():
    files = sorted(WX_CACHE.glob("*.json"))
    if not files:
        sys.exit("no weather pieces downloaded yet")
    frames = []
    for p in files:
        h = json.loads(p.read_text(encoding="utf-8"))["hourly"]
        df = pd.DataFrame(h)
        df.insert(0, "airport", p.name.split("_", 1)[0])
        frames.append(df)
    w = pd.concat(frames, ignore_index=True)
    w["time"] = pd.to_datetime(w["time"])
    for c in API_VARS:
        w[c] = pd.to_numeric(w[c], errors="coerce").astype("float32")
    w = w.drop_duplicates(["airport", "time"], keep="last").sort_values(["airport", "time"])
    w["airport"] = w["airport"].astype("category")
    w.to_parquet(WX_OUT, index=False, compression="zstd")
    print(f"saved {WX_OUT.relative_to(ROOT)}: {len(w):,} airport-hours, {w.airport.nunique()} airports, "
          f"{w.time.min():%Y-%m-%d} to {w.time.max():%Y-%m-%d}")


# ----------------------------------------------------------------------------------------------- status
def status():
    files = sorted(BTS_DIR.glob("flights_*.parquet"))
    summary = {"flight_months": [p.stem[8:] for p in files]}
    if files:
        summary["flight_rows"] = int(sum(pd.read_parquet(p, columns=["Origin"]).shape[0] for p in files))
    meta = WX_DIR / "airports_fetched.json"
    if meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        pieces = len(list(WX_CACHE.glob("*.json")))
        expected = len(m["airports"]) * len(list(_quarters(date.fromisoformat(m["start"]), date.fromisoformat(m["end"]))))
        summary["weather_pieces"] = f"{pieces}/{expected}"
    summary["weather_file"] = WX_OUT.exists()
    (ROOT / "data" / "download_status.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: (v if k != "flight_months" else f"{len(v)} months: {v[0]} .. {v[-1]}" if v else "none")
                      for k, v in summary.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="all", choices=["all", "flights", "weather", "assemble", "status"])
    ap.add_argument("--start", default="2024-01", help="first month to download (YYYY-MM), default 2024-01")
    ap.add_argument("--airports", type=int, default=200, help="weather for this many of the busiest airports")
    ap.add_argument("--keep-zips", action="store_true", help="keep the downloaded BTS ZIP files")
    a = ap.parse_args()
    if a.what in ("all", "flights"):
        flights(a.start, a.keep_zips)
    if a.what in ("all", "weather"):
        weather(a.airports)
    if a.what == "assemble":
        assemble()
    status()


if __name__ == "__main__":
    main()
