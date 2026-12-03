"""How accurate is the app on REAL predictions? Match logged predictions to what actually happened.

Every prediction the app makes is logged in data/predictions.jsonl. BTS publishes the real
outcome of every US flight about 2-3 months later. This script joins the two:

    python scripts/download_data.py flights     # fetch the newest BTS months first
    python scripts/match_outcomes.py

Matching: flights looked up by number (live map / flight-number box) match on airline + flight
number + date + origin; flights typed into the form match on airline + route + date + departure time.
Each flight counts once per model (the first prediction made for it).

Writes reports/live_accuracy.json and data/predictions_matched.csv.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import calibration as cal  # noqa: E402
import data  # noqa: E402


def load_log(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        f, p = r.get("flight") or {}, r.get("prediction")
        if not p or p.get("probability") is None or not f.get("date"):
            continue
        num = re.fullmatch(r"([A-Z0-9]{2})(\d{1,4})", (f.get("number") or "").replace(" ", "").upper())
        rows.append({"logged_at": r["logged_at"], "kind": r["kind"], "model": p.get("model"),
                     "probability": p["probability"], "likely_delayed": p.get("likely_delayed"),
                     "expected_min": p.get("expected_arrival_delay_min"),
                     "carrier": (num.group(1) if num else f.get("carrier") or "").upper(),
                     "flight_num": int(num.group(2)) if num else None,
                     "origin": f.get("origin"), "dest": f.get("dest"), "date": f["date"][:10],
                     "dep_hhmm": int(f["dep_time"].replace(":", "")) if f.get("dep_time") else None})
    return pd.DataFrame(rows)


def match(log: pd.DataFrame, flights: pd.DataFrame) -> pd.DataFrame:
    fl = flights.assign(date=flights.FlightDate.dt.strftime("%Y-%m-%d"), carrier=flights.Carrier.astype(str),
                        origin=flights.Origin.astype(str), dest=flights.Dest.astype(str))
    cols = ["ArrDel15", "ArrDelay", "Cancelled", "Diverted"]
    by_num = fl.dropna(subset=["FlightNum"]).assign(flight_num=lambda d: d.FlightNum.astype(int))
    by_num = by_num.drop_duplicates(["carrier", "flight_num", "date", "origin"])[["carrier", "flight_num", "date", "origin"] + cols]
    by_time = fl.assign(dep_hhmm=fl.CRSDepTime.astype(int)).drop_duplicates(["carrier", "origin", "dest", "date", "dep_hhmm"])
    by_time = by_time[["carrier", "origin", "dest", "date", "dep_hhmm"] + cols]
    a = log[log.flight_num.notna()].astype({"flight_num": int}).merge(by_num, how="left", on=["carrier", "flight_num", "date", "origin"])
    b = log[log.flight_num.isna()].astype({"dep_hhmm": "Int64"}).merge(by_time.astype({"dep_hhmm": "Int64"}), how="left",
                                                                         on=["carrier", "origin", "dest", "date", "dep_hhmm"])
    return pd.concat([a, b], ignore_index=True)


def summarise(m: pd.DataFrame, last_date: str) -> dict:
    out = {"predictions_logged": int(len(m)), "bts_data_until": last_date}
    m = m.sort_values("logged_at").drop_duplicates(["model", "carrier", "flight_num", "origin", "dest", "date", "dep_hhmm"])
    out["unique_flights_x_model"] = int(len(m))
    out["waiting_for_bts"] = int((m.date > last_date).sum())
    done = m[m.date <= last_date]
    out["not_found_in_bts"] = int(done.ArrDel15.isna().sum() - (done.Cancelled == 1).sum() - (done.Diverted == 1).sum())
    out["cancelled_or_diverted"] = int(((done.Cancelled == 1) | (done.Diverted == 1)).sum())
    scored = done[done.ArrDel15.notna()]
    out["by_model"] = {}
    for model, g in scored.groupby("model"):
        y, p = g.ArrDel15.values.astype(int), g.probability.values
        r = {"flights": int(len(g)), "actually_delayed": round(float(y.mean()), 4), "mean_predicted": round(float(p.mean()), 4),
             "brier": round(float(np.mean((p - y) ** 2)), 4),
             "label_right": round(float((g.likely_delayed.astype(bool).values == (y == 1)).mean()), 4)}
        if len(set(y)) == 2 and len(g) >= 30:
            r.update({k: v for k, v in cal.metrics(y, p).items() if k in ("roc_auc", "pr_auc", "ece")})
        else:
            r["note"] = "need 30+ flights with both outcomes for AUC"
        if model == "inflight" and g.expected_min.notna().any():
            e = g.dropna(subset=["expected_min", "ArrDelay"])
            r["minutes_mae"] = round(float(np.abs(e.expected_min - e.ArrDelay.clip(-60, 300)).mean()), 1)
        out["by_model"][model] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(ROOT / "data" / "predictions.jsonl"))
    a = ap.parse_args()
    path = Path(a.log)
    if not path.exists():
        sys.exit(f"No predictions logged yet ({path}). Use the app first.")
    log = load_log(path)
    if log.empty:
        sys.exit("The log has no usable predictions yet.")
    files = data.month_files()
    if not files:
        sys.exit("No BTS flight data yet. Run: python scripts/download_data.py flights")
    newest = files[-1].stem[8:].replace("_", "-")
    last = str(data.load_flights(start=newest, columns=["FlightDate"]).FlightDate.max().date())
    months = sorted({d[:7] for d in log.date})
    cols = ["FlightDate", "Carrier", "FlightNum", "Origin", "Dest", "CRSDepTime", "ArrDel15", "ArrDelay", "Cancelled", "Diverted"]
    if months[0] > newest:   # nothing published yet for these dates
        flights = data.load_flights(start=newest, columns=cols).iloc[:0]
    else:
        flights = data.load_flights(start=months[0], end=months[-1], columns=cols)
    m = match(log, flights)
    m.to_csv(ROOT / "data" / "predictions_matched.csv", index=False)
    report = summarise(m, last)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "live_accuracy.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
