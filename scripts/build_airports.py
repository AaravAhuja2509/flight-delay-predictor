"""Build models/airports.json: every US airport with an IATA code, with coordinates and time zone.

Source: OurAirports (public domain), https://github.com/davidmegginson/ourairports-data
Time zones come from the coordinates (timezonefinder), so the app can turn local scheduled
times into a real flight duration.

    python scripts/build_airports.py [path/to/airports.csv]     (downloads the CSV if no path given)

Keeps the fields other code relies on: lat, lon, name, city, tz, flights, weather.
`flights` and `weather` are filled in later by src/train_models.py from the flight data.
"""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd
from timezonefinder import TimezoneFinder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "airports.json"
URL = "https://raw.githubusercontent.com/davidmegginson/ourairports-data/main/airports.csv"
COUNTRIES = {"US", "PR", "VI", "GU", "MP", "AS"}   # BTS covers the US and its territories
TYPE_RANK = {"large_airport": 0, "medium_airport": 1, "small_airport": 2, "seaplane_base": 3}


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else None
    if src is None:
        src = ROOT / "data" / "ourairports.csv"
        src.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, src)
    a = pd.read_csv(src, keep_default_na=False, na_values=[""], low_memory=False)
    a = a[a.iso_country.isin(COUNTRIES) & a.iata_code.notna() & a.type.isin(TYPE_RANK)]
    a = a[a.iata_code.str.fullmatch(r"[A-Z0-9]{3}")]
    # one row per IATA code: prefer scheduled service, then bigger airports
    a = a.assign(_sched=(a.scheduled_service != "yes").astype(int), _rank=a.type.map(TYPE_RANK))
    a = a.sort_values(["iata_code", "_sched", "_rank"]).drop_duplicates("iata_code")

    # Sources don't always agree on an airport's code (renamed or re-coded airports), so also
    # index each airport by its 3-letter FAA code when that code isn't another airport's IATA code.
    # The record's own identifier ("KPBI") keeps an older code even when every other code changed.
    taken = set(a.iata_code)
    a["_ident3"] = a.ident.where(a.ident.str.fullmatch(r"K[A-Z0-9]{3}")).str[1:]
    aliases = []
    for col in ("local_code", "_ident3"):
        al = a[a[col].notna() & a[col].str.fullmatch(r"[A-Z0-9]{3}") & (a[col] != a.iata_code)]
        al = al[~al[col].isin(taken)].drop_duplicates(col)
        taken |= set(al[col])
        aliases.append(al.assign(iata_code=al[col]))
    a = pd.concat([a, *aliases], ignore_index=True)

    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    tf = TimezoneFinder()
    out = {}
    for r in a.itertuples():
        prev = old.get(r.iata_code, {})
        out[r.iata_code] = {
            "lat": round(float(r.latitude_deg), 4), "lon": round(float(r.longitude_deg), 4),
            "name": r.name, "city": r.municipality if isinstance(r.municipality, str) else "",
            "tz": tf.timezone_at(lng=float(r.longitude_deg), lat=float(r.latitude_deg)),
            "flights": prev.get("flights", prev.get("flights_in_sample", 0)),
            "weather": prev.get("weather", False),
        }
    missing_tz = [k for k, v in out.items() if not v["tz"]]
    OUT.write_text(json.dumps(out, indent=0, ensure_ascii=True), encoding="utf-8")
    print(f"saved {OUT}: {len(out)} airports, {len(missing_tz)} without a time zone {missing_tz[:10]}")


if __name__ == "__main__":
    main()
