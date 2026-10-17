"""Shared paths, constants and helpers for the tail-network project.

All analysis scripts import from here so that paths, sample dates and
frozen protocol constants are defined once.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
TAB = OUT / "tables"
FIG = OUT / "figures"
LOG = OUT / "logs"
MOD = OUT / "models"
# Saved refit outputs used for evaluation/tables. Override with REFITS_DIR to use the compact
# results shipped in the replication package (outputs/compact_refits).
import os as _os

REFITS = Path(_os.environ.get("REFITS_DIR", str(OUT / "refits")))
for _p in (RAW, PROC, TAB, FIG, LOG, MOD):
    _p.mkdir(parents=True, exist_ok=True)

BINANCE_BASE = "https://data.binance.vision"
S3_LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"

# Binance kline CSV columns (binance-public-data README)
KLINE_COLS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "n_trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]

SAMPLE_START = "2020-01-01"
SAMPLE_END = "2025-12-31"
DEV_END = "2021-06-30"
VAL_START, VAL_END = "2021-07-01", "2021-12-31"
TEST_START, TEST_END = "2022-01-01", "2025-12-31"

DEV_PANEL = [
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "LTCUSDT",
    "ADAUSDT",
    "TRXUSDT",
    "LINKUSDT",
    "XLMUSDT",
    "ETCUSDT",
]


def http_get(url: str, retries: int = 4, timeout: int = 60) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "research-download/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            if hasattr(e, "code") and getattr(e, "code") == 404:
                raise
            time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"failed {url}: {last}")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_kline_zip(path: Path) -> "pd.DataFrame":
    """Parse a Binance kline zip. Normalises open_time to UTC milliseconds.

    Files from January 2025 use microsecond timestamps; detect by magnitude
    (ms epoch for 2017-2030 is ~1.5e12-1.9e12; us epoch is ~1e15+).
    """
    import pandas as pd

    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        raw = z.read(name)
    df = pd.read_csv(io.BytesIO(raw), header=None)
    # some files may carry a header row
    if isinstance(df.iloc[0, 0], str) and not str(df.iloc[0, 0]).isdigit():
        df = df.iloc[1:].reset_index(drop=True)
    df.columns = KLINE_COLS[: df.shape[1]]
    for c in ("open_time", "close_time"):
        v = pd.to_numeric(df[c]).astype("int64")
        unit_us = v > 10**14
        df[c] = v.where(~unit_us, v // 1000)
        df[c + "_unit"] = unit_us.map({True: "us", False: "ms"})
    for c in (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_base",
        "taker_buy_quote",
    ):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["n_trades"] = pd.to_numeric(df["n_trades"], errors="coerce")
    return df


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=str))
