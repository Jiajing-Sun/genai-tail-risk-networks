"""Build the Kraken USD hourly panel for the exchange/quotation robustness check.

Kraken OHLCVT CSV columns: unix time (s), open, high, low, close, volume, trades.
The timestamp is interpreted as the interval start (as for Binance open_time);
Kraken omits intervals without trades. Such hours are treated as missing (no
return computed across them), exactly like Binance gaps; their share is reported.
MATICUSD is spliced with POLUSD and EOSUSD with AUSD only if both exist (1:1).
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import PROC, RAW, TAB  # noqa: E402

MAP = {
    "BTCUSDT": "XBTUSD",
    "ETHUSDT": "ETHUSD",
    "BNBUSDT": "BNBUSD",
    "DOGEUSDT": "XDGUSD",
    "XRPUSDT": "XRPUSD",
    "ADAUSDT": "ADAUSD",
    "MATICUSDT": "MATICUSD",
    "LTCUSDT": "LTCUSD",
    "LINKUSDT": "LINKUSD",
    "EOSUSDT": "EOSUSD",
    "TRXUSDT": "TRXUSD",
    "XLMUSDT": "XLMUSD",
    "ETCUSDT": "ETCUSD",
}
SUCC = {"MATICUSD": "POLUSD", "EOSUSD": "AUSD"}
GRID = pd.date_range("2020-01-01 00:00", "2025-12-31 23:00", freq="h", tz="UTC")


def load(pair):
    f = RAW / "kraken_60" / f"{pair}_60.csv"
    if not f.exists():
        return None
    d = pd.read_csv(
        f, header=None, names=["t", "open", "high", "low", "close", "volume", "trades"]
    )
    d["t"] = pd.to_datetime(d.t, unit="s", utc=True)
    d = d.drop_duplicates("t").set_index("t").sort_index()
    return d


# Build the matched Kraken USD panel and report asset coverage.


def main():
    rows, closes = [], {}
    for b, k in MAP.items():
        d = load(k)
        if d is None:
            rows.append(
                {"binance_symbol": b, "kraken_pair": k, "status": "not extracted"}
            )
            continue
        c = d.close.reindex(GRID)
        if k in SUCC:
            e = load(SUCC[k])
            if e is not None:
                last = c.last_valid_index()
                ce = e.close.reindex(GRID)
                c = c.where(c.index <= last, ce)
        first = d.index.min()
        in_grid = c.notna().sum()
        rows.append(
            {
                "binance_symbol": b,
                "kraken_pair": k,
                "first_bar_ever": first,
                "hours_with_trade_2020_2025": int(in_grid),
                "share_hours_without_trade_2020_2025": 1 - in_grid / len(GRID),
                "first_bar_in_grid": c.first_valid_index(),
                "last_bar_in_grid": c.last_valid_index(),
            }
        )
        closes[b] = c
    rep = pd.DataFrame(rows)
    rep.to_csv(TAB / "kraken_coverage.csv", index=False)
    close = pd.DataFrame(closes)
    close.to_pickle(PROC / "close_1h_kraken.pkl")
    ret = np.log(close) - np.log(close.shift(1))
    ret.to_pickle(PROC / "ret_1h_kraken.pkl")
    print(rep.to_string())


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
