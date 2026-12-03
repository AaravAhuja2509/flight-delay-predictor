"""Loading recent BTS flight data (2024 onwards) in one consistent shape.

BTS renamed several columns over the years (the 2017 files used Carrier / TailNum / FlightNum).
Everything in this project uses the short names below; `normalise` maps any BTS header to them.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BTS_DIR = Path(os.environ.get("FDP_BTS_DIR", ROOT / "data" / "bts"))   # override to keep data elsewhere

# project name -> names BTS has used for it (first match wins)
COLUMNS = {
    "FlightDate": ["FlightDate"],
    "Carrier": ["Reporting_Airline", "Carrier", "IATA_CODE_Reporting_Airline"],
    "TailNum": ["Tail_Number", "TailNum"],
    "FlightNum": ["Flight_Number_Reporting_Airline", "FlightNum"],
    "Origin": ["Origin"],
    "Dest": ["Dest"],
    "CRSDepTime": ["CRSDepTime"],
    "CRSArrTime": ["CRSArrTime"],
    "CRSElapsedTime": ["CRSElapsedTime"],
    "Distance": ["Distance"],
    "DepDelay": ["DepDelay"],
    "ArrDelay": ["ArrDelay"],
    "ArrDel15": ["ArrDel15"],
    "Cancelled": ["Cancelled"],
    "Diverted": ["Diverted"],
}
CATS = ["Carrier", "Origin", "Dest", "TailNum"]


def resolve(header: list[str]) -> dict[str, str]:
    """BTS header -> {bts_name: project_name}. Raises with the header if something is missing."""
    have, out = set(header), {}
    for name, options in COLUMNS.items():
        hit = next((o for o in options if o in have), None)
        if hit is None:
            raise KeyError(f"BTS file has no column for {name} (tried {options}). Header: {header}")
        out[hit] = name
    return out


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Raw BTS rows (already renamed) -> compact, typed frame."""
    out = pd.DataFrame({
        "FlightDate": pd.to_datetime(df["FlightDate"].astype(str).str[:10], format="%Y-%m-%d"),
        "Carrier": df["Carrier"].astype(str).str.strip(),
        "TailNum": df["TailNum"].astype("string").str.strip(),
        "FlightNum": pd.to_numeric(df["FlightNum"], errors="coerce").astype("Int32"),
        "Origin": df["Origin"].astype(str).str.strip(),
        "Dest": df["Dest"].astype(str).str.strip(),
        "CRSDepTime": pd.to_numeric(df["CRSDepTime"], errors="coerce").astype("Int16"),
        "CRSArrTime": pd.to_numeric(df["CRSArrTime"], errors="coerce").astype("Int16"),
    })
    for c in ("CRSElapsedTime", "Distance", "DepDelay", "ArrDelay", "ArrDel15"):
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in ("Cancelled", "Diverted"):
        out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype("int8")
    for c in CATS:
        out[c] = out[c].astype("category")
    return out


def month_files(start: str | None = None, end: str | None = None) -> list[Path]:
    """Monthly parquet files (data/bts/flights_YYYY_MM.parquet), optionally limited to YYYY-MM .. YYYY-MM."""
    files = sorted(BTS_DIR.glob("flights_*_*.parquet"))
    key = lambda p: p.stem.split("_", 1)[1].replace("_", "-")  # noqa: E731  'YYYY-MM'
    return [p for p in files if (start is None or key(p) >= start) and (end is None or key(p) <= end)]


def load_flights(start: str | None = None, end: str | None = None, columns: list[str] | None = None,
                 flown_only: bool = False) -> pd.DataFrame:
    """All months in range as one frame. flown_only drops cancelled/diverted flights and rows without a label."""
    files = month_files(start, end)
    if not files:
        raise FileNotFoundError(f"No flight files in {BTS_DIR}. Run: python scripts/download_data.py flights")
    cols = columns if columns is None else sorted(set(columns) | ({"Cancelled", "Diverted", "ArrDel15"} if flown_only else set()))
    parts = [pd.read_parquet(f, columns=cols) for f in files]
    df = pd.concat(parts, ignore_index=True)
    for c in CATS:
        if c in df:
            df[c] = df[c].astype(str).astype("category") if c != "TailNum" else df[c].astype("category")
    if flown_only:
        df = df[(df.Cancelled == 0) & (df.Diverted == 0) & df.ArrDel15.notna()].reset_index(drop=True)
    return df


def time_split(dates: pd.Series, train_end: str, val_start: str, test_start: str) -> dict[str, np.ndarray]:
    """Boolean masks for an out-of-time split on FlightDate."""
    d = pd.to_datetime(dates)
    return {
        "fit": (d < val_start).values,
        "val": ((d >= val_start) & (d <= train_end)).values,
        "train": (d <= train_end).values,
        "test": (d >= test_start).values,
    }
