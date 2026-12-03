"""Downloader tests with fake BTS ZIPs (current column names) and fake Open-Meteo answers. No network."""
import io
import json
import sys
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import data  # noqa: E402
import download_data as dd  # noqa: E402

HEADER = ["Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "FlightDate", "Reporting_Airline",
          "DOT_ID_Reporting_Airline", "IATA_CODE_Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
          "OriginAirportID", "Origin", "OriginCityName", "Dest", "DestCityName", "CRSDepTime", "DepTime", "DepDelay",
          "TaxiOut", "CRSArrTime", "ArrTime", "ArrDelay", "ArrDel15", "Cancelled", "CancellationCode", "Diverted",
          "CRSElapsedTime", "Distance", "CarrierDelay", ""]


def bts_zip(path: Path, rows: list[dict]):
    lines = [",".join(f'"{h}"' for h in HEADER)]
    for r in rows:
        base = {h: "" for h in HEADER}
        base.update({"Year": "2024", "Quarter": "1", "Month": "1", "DayofMonth": "5", "DayOfWeek": "5",
                     "FlightDate": "2024-01-05", "DOT_ID_Reporting_Airline": "19790", "IATA_CODE_Reporting_Airline": "DL",
                     "OriginAirportID": "10397", "OriginCityName": "Atlanta, GA", "DestCityName": "Los Angeles, CA",
                     "DepTime": "0600", "TaxiOut": "15.00", "ArrTime": "0800", "CancellationCode": ""})
        base.update(r)
        lines.append(",".join(f'"{base[h]}"' if h else "" for h in HEADER))
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2024_1.csv", "\n".join(lines) + "\n")
        zf.writestr("readme.html", "<html></html>")


ROWS = [
    {"Reporting_Airline": "DL", "Tail_Number": "N123DL", "Flight_Number_Reporting_Airline": "423", "Origin": "ATL",
     "Dest": "LAX", "CRSDepTime": "0545", "DepDelay": "12.00", "CRSArrTime": "0735", "ArrDelay": "20.00",
     "ArrDel15": "1.00", "Cancelled": "0.00", "Diverted": "0.00", "CRSElapsedTime": "290.00", "Distance": "1946.00"},
    {"Reporting_Airline": "WN", "Tail_Number": "N8710M", "Flight_Number_Reporting_Airline": "1", "Origin": "DAL",
     "Dest": "HOU", "CRSDepTime": "2359", "DepDelay": "", "CRSArrTime": "0105", "ArrDelay": "", "ArrDel15": "",
     "Cancelled": "1.00", "Diverted": "0.00", "CRSElapsedTime": "66.00", "Distance": "239.00"},
]


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    for mod, name, sub in ((dd, "BTS_DIR", "bts"), (data, "BTS_DIR", "bts"), (dd, "RAW_DIR", "raw/bts"),
                           (dd, "WX_DIR", "weather"), (dd, "WX_CACHE", "weather/cache")):
        monkeypatch.setattr(mod, name, tmp_path / sub)
    monkeypatch.setattr(dd, "WX_OUT", tmp_path / "weather" / "w.parquet")
    monkeypatch.setattr(dd, "ROOT", tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "airports.json").write_text((ROOT / "models" / "airports.json").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(dd.time, "sleep", lambda s: None)
    return tmp_path


def test_slim_maps_current_bts_columns(tmp_path):
    z = tmp_path / "x.zip"
    bts_zip(z, ROWS)
    out = tmp_path / "flights_2024_01.parquet"
    assert dd._slim(z, out) == 2
    df = pd.read_parquet(out)
    assert list(df.columns) == list(data.COLUMNS)
    r = df.iloc[0]
    assert (r.Carrier, r.TailNum, r.FlightNum, r.Origin, r.Dest) == ("DL", "N123DL", 423, "ATL", "LAX")
    assert (r.CRSDepTime, r.CRSArrTime, r.ArrDel15, r.DepDelay) == (545, 735, 1.0, 12.0)
    assert str(df.FlightDate.dtype).startswith("datetime64") and df.FlightDate[0] == pd.Timestamp("2024-01-05")
    assert df.Cancelled.tolist() == [0, 1] and pd.isna(df.ArrDel15[1])


def test_old_2017_column_names_also_work():
    assert data.resolve(["FlightDate", "Carrier", "TailNum", "FlightNum", "Origin", "Dest", "CRSDepTime", "CRSArrTime",
                         "CRSElapsedTime", "Distance", "DepDelay", "ArrDelay", "ArrDel15", "Cancelled", "Diverted"])["Carrier"] == "Carrier"


def test_missing_column_names_the_header():
    with pytest.raises(KeyError, match="Tail"):
        data.resolve(["FlightDate", "Reporting_Airline"])


def test_flights_uses_manual_zip_and_skips_unpublished(dirs, monkeypatch):
    raw = dirs / "raw" / "bts"
    raw.mkdir(parents=True)
    bts_zip(raw / "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_1.zip", ROWS)
    calls = []
    monkeypatch.setattr(dd, "_download", lambda url, dest: calls.append(url) or False)   # nothing else published
    monkeypatch.setattr(dd, "_months", lambda start: iter([(2024, 1), (2024, 2)]))
    dd.flights("2024-01", keep_zips=False)
    assert (dirs / "bts" / "flights_2024_01.parquet").exists()
    assert len(calls) == 1 and calls[0].endswith("_2024_2.zip")          # January came from the manual ZIP
    assert (raw / "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_1.zip").exists()  # user's file kept
    df = data.load_flights(flown_only=True)
    assert len(df) == 1 and df.Carrier.tolist() == ["DL"]


def test_months_stop_before_current_month():
    ms = list(dd._months("2024-11"))
    today = date.today()
    assert ms[0] == (2024, 11) and ms[-1] == ((today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12))


def test_quarters_cover_range_exactly():
    q = list(dd._quarters(date(2024, 2, 10), date(2024, 11, 3)))
    assert q[0] == (date(2024, 2, 10), date(2024, 3, 31)) and q[-1] == (date(2024, 10, 1), date(2024, 11, 3))
    assert len(q) == 4 and all(b >= a for a, b in q)


def test_wait_seconds_reads_open_meteo_reason():
    assert dd._wait_seconds("Daily API request limit exceeded. Please try again tomorrow.") > 60
    assert 0 < dd._wait_seconds("Hourly API request limit exceeded.") <= 3700
    assert dd._wait_seconds("Minutely API request limit exceeded.") == 65


def test_weather_fetches_busiest_airports_and_assembles(dirs, monkeypatch):
    raw = dirs / "raw" / "bts"
    raw.mkdir(parents=True)
    bts_zip(raw / "x_2024_1.zip", ROWS)
    monkeypatch.setattr(dd, "_months", lambda start: iter([(2024, 1)]))
    dd.flights("2024-01", keep_zips=False)
    seen = []

    def fake(params):
        seen.append(params)
        t = pd.date_range(params["start_date"], pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23), freq="h")
        hourly = {"time": t.strftime("%Y-%m-%dT%H:%M").tolist(), **{v: [1.0] * len(t) for v in dd.API_VARS}}
        return {"timezone": "America/New_York", "hourly": hourly}

    monkeypatch.setattr(dd, "_wx_get", fake)
    dd.weather(n_airports=2)
    meta = json.loads((dirs / "weather" / "airports_fetched.json").read_text(encoding="utf-8"))
    assert len(meta["airports"]) == 2 and set(meta["airports"]) <= {"ATL", "LAX", "DAL", "HOU"}
    assert all(p["hourly"] == ",".join(dd.API_VARS) and p["timezone"] == "auto" for p in seen)
    w = pd.read_parquet(dirs / "weather" / "w.parquet")
    assert set(w.airport.astype(str)) == set(meta["airports"]) and w.temperature_2m.dtype == "float32"
    n_before = len(seen)
    dd.weather(n_airports=2)                      # resumable: nothing fetched twice
    assert len(seen) == n_before


def _recent_months(n):
    """The n most recent months before the current one, oldest first (always 'recent' whatever today is)."""
    t = date.today()
    out, y, m = [], t.year, t.month
    for _ in range(n):
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
        out.append((y, m))
    return out[::-1]


def test_unpublished_recent_month_with_error_stops_cleanly(dirs, monkeypatch):
    import urllib.error
    months = _recent_months(2)
    calls = []

    def fake(url, dest):
        calls.append(url)
        raise urllib.error.HTTPError(url, 500, "Server Error", {}, None)   # an odd answer, after retries
    monkeypatch.setattr(dd, "_download", fake)
    monkeypatch.setattr(dd, "_months", lambda start: iter(months))
    dd.flights("2024-01", keep_zips=False)          # no exception: moves on to the weather step
    assert len(calls) == 1                          # stops at the first unavailable month


def test_error_page_instead_of_zip_is_not_published(dirs, monkeypatch):
    months = _recent_months(1)
    (dirs / "raw" / "bts").mkdir(parents=True)

    def fake(url, dest):
        dest.write_text("<html>Not available</html>", encoding="utf-8")
        return True
    monkeypatch.setattr(dd, "_download", fake)
    monkeypatch.setattr(dd, "_months", lambda start: iter(months))
    dd.flights("2024-01", keep_zips=False)
    assert not list((dirs / "raw" / "bts").glob("*.zip")) and not list((dirs / "bts").glob("*.parquet"))


def test_403_counts_as_not_published(monkeypatch, tmp_path):
    import urllib.error

    def boom(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)
    monkeypatch.setattr(dd.urllib.request, "urlopen", boom)
    assert dd._download("https://example.invalid/x.zip", tmp_path / "x.zip") is False


def test_empty_or_damaged_month_is_downloaded_again(dirs, monkeypatch):
    raw = dirs / "raw" / "bts"
    raw.mkdir(parents=True)
    (dirs / "bts").mkdir(parents=True)
    (dirs / "bts" / "flights_2024_01.parquet").write_bytes(b"")           # 0-byte copy
    (dirs / "bts" / "flights_2024_02.parquet").write_bytes(b"not parquet")  # damaged copy
    def fake_download(url, dest):
        bts_zip(dest, ROWS)
        return True
    monkeypatch.setattr(dd, "_download", fake_download)
    monkeypatch.setattr(dd, "_months", lambda start: iter([(2024, 1), (2024, 2)]))
    dd.flights("2024-01", keep_zips=False)
    for m in ("01", "02"):
        assert dd._valid_parquet(dirs / "bts" / f"flights_2024_{m}.parquet")


def test_valid_month_is_not_downloaded_again(dirs, monkeypatch):
    raw = dirs / "raw" / "bts"
    raw.mkdir(parents=True)
    bts_zip(raw / "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_1.zip", ROWS)
    monkeypatch.setattr(dd, "_months", lambda start: iter([(2024, 1)]))
    dd.flights("2024-01", keep_zips=False)
    monkeypatch.setattr(dd, "_download", lambda url, dest: pytest.fail("should not download"))
    monkeypatch.setattr(dd, "_months", lambda start: iter([(2024, 1)]))
    dd.flights("2024-01", keep_zips=False)
