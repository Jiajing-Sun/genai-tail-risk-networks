"""Step 2: download Binance spot hourly kline monthly archives with checksum
verification and write the raw-file manifest.

Raw zip files are stored unchanged under data/raw/binance_1h/<SYMBOL>/.
Usage: python 02_download_binance.py SYMBOL [SYMBOL ...]
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import (
    BINANCE_BASE,
    RAW,
    TAB,
    http_get,
    read_kline_zip,
    sha256,
)  # noqa: E402

MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2020-01", "2025-12", freq="M")]


def fetch(sym: str, m: str) -> dict:
    d = RAW / "binance_1h" / sym
    d.mkdir(parents=True, exist_ok=True)
    fn = f"{sym}-1h-{m}.zip"
    url = f"{BINANCE_BASE}/data/spot/monthly/klines/{sym}/1h/{fn}"
    f = d / fn
    row = {
        "source": "Binance Public Data (spot, monthly klines)",
        "symbol": sym,
        "frequency": "1h",
        "month": m,
        "url": url,
    }
    try:
        if not f.exists():
            f.write_bytes(http_get(url))
        b = f.read_bytes()
        row["sha256"] = sha256(b)
        try:
            ck = http_get(url + ".CHECKSUM").decode().split()[0]
            row["official_sha256"] = ck
            row["checksum_match"] = ck == row["sha256"]
        except Exception as e:  # noqa: BLE001
            row["official_sha256"], row["checksum_match"] = (
                None,
                f"checksum unavailable: {e}",
            )
        df = read_kline_zip(f)
        row["rows"] = len(df)
        ot = pd.to_datetime(df.open_time, unit="ms", utc=True)
        row["first_open_time_utc"], row["last_open_time_utc"] = ot.min(), ot.max()
        row["timestamp_unit_in_file"] = ",".join(sorted(df.open_time_unit.unique()))
        start = pd.Timestamp(m + "-01", tz="UTC")
        expected = int(
            ((start + pd.offsets.MonthBegin(1)) - start) / pd.Timedelta("1h")
        )
        row["expected_hours"] = expected
        row["duplicate_timestamps"] = int(ot.duplicated().sum())
        row["missing_hours"] = (
            expected
            - ot.drop_duplicates()
            .between(start, start + pd.offsets.MonthBegin(1) - pd.Timedelta("1h"))
            .sum()
        )
        row["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        row["status"] = f"unavailable: {str(e)[:120]}"
    row["retrieved_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return row


# Download monthly Binance hourly archives, verify checksums, and save a file manifest.


def main(symbols):
    jobs = [(s, m) for s in symbols for m in MONTHS]
    with ThreadPoolExecutor(12) as ex:
        rows = list(ex.map(lambda a: fetch(*a), jobs))
    man = pd.DataFrame(rows)
    mf = TAB / "data_manifest_binance_1h.csv"
    if mf.exists():
        old = pd.read_csv(mf)
        old = old[~old.symbol.isin(symbols)]
        man = pd.concat([old, man], ignore_index=True)
    man.sort_values(["symbol", "month"]).to_csv(mf, index=False)
    s = man[man.symbol.isin(symbols)]
    print(
        s.groupby("symbol").agg(
            files_ok=("status", lambda x: (x == "ok").sum()),
            rows=("rows", "sum"),
            missing=("missing_hours", "sum"),
            ck_ok=("checksum_match", lambda x: (x == True).sum()),
        )
    )  # noqa: E712


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main(sys.argv[1:])
