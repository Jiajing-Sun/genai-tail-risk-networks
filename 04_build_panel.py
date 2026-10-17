"""Step 4: build cleaned hourly panels from the unchanged raw archives.

Outputs (data/processed):
  close_1h_<panel>.pkl    UTC hourly close grid (NaN where no kline)
  ret_1h_<panel>.pkl      hourly log returns; NaN unless both t-1 and t closes exist
  hold_1h_<panel>.pkl     holding-period log returns for portfolio accounting:
                          equal to ret_1h except across documented token
                          migrations (MATIC->POL, EOS->A), where the return from
                          the last predecessor close to the first successor close
                          is booked at the successor's first hour (1:1 swap)
  ret_4h_<panel>.pkl      4-hour log returns from closes at 00,04,...,20 UTC
                          (NaN if either endpoint close is missing)
and outputs/tables/cleaning_report_<panel>.csv
Panels: 'conf' (pre-test liquidity rule), 'dev' (proposal development panel).
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import DEV_PANEL, PROC, RAW, TAB, read_kline_zip  # noqa: E402

CONF_PANEL = [
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "DOGEUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "MATICUSDT",
    "LTCUSDT",
    "LINKUSDT",
    "EOSUSDT",
]
# token migrations (successor symbol, conversion ratio successor per predecessor)
MIGRATIONS = {"MATICUSDT": ("POLUSDT", 1.0), "EOSUSDT": ("AUSDT", 1.0)}
GRID = pd.date_range("2020-01-01 00:00", "2025-12-31 23:00", freq="h", tz="UTC")


def load(sym: str) -> pd.DataFrame:
    fs = sorted((RAW / "binance_1h" / sym).glob("*.zip"))
    d = pd.concat([read_kline_zip(f) for f in fs], ignore_index=True)
    d["t"] = pd.to_datetime(d.open_time, unit="ms", utc=True)
    return d


def clean(sym: str, rep: list) -> pd.DataFrame:
    d = load(sym)
    n0 = len(d)
    dup = int(d.t.duplicated().sum())
    d = d.drop_duplicates("t", keep="first").set_index("t").sort_index()
    bad = (
        (d[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (d.high < d.low)
        | (d.close > d.high * (1 + 1e-9))
        | (d.close < d.low * (1 - 1e-9))
    )
    zero_vol = int((d.volume == 0).sum())
    d.loc[bad, "close"] = np.nan
    d = d.loc[(d.index >= GRID[0]) & (d.index <= GRID[-1])]
    rep.append(
        {
            "symbol": sym,
            "raw_rows": n0,
            "duplicate_timestamps_dropped": dup,
            "invalid_ohlc_rows_set_missing": int(bad.sum()),
            "zero_volume_hours_kept": zero_vol,
            "first_hour": d.index.min(),
            "last_hour": d.index.max(),
            "hours_in_grid_with_close": int(d.close.notna().sum()),
        }
    )
    return d


def logret(close: pd.DataFrame, step: int = 1) -> pd.DataFrame:
    lc = np.log(close)
    return lc - lc.shift(step)


def build(panel_name: str, syms: list[str]):
    rep: list = []
    closes, hold_adj = {}, {}
    for s in syms:
        d = clean(s, rep)
        c = d.close.reindex(GRID)
        if s in MIGRATIONS:
            succ, ratio = MIGRATIONS[s]
            e = clean(succ, rep)
            last_pred = c.last_valid_index()
            cs = (e.close / ratio).reindex(GRID)
            first_succ = cs.loc[cs.index > last_pred].first_valid_index()
            c = c.where(c.index <= last_pred, cs)
            # holding return across the migration gap, booked at first successor hour
            hold_adj[s] = (
                first_succ,
                float(np.log(cs.loc[first_succ] / d.close.loc[last_pred])),
                last_pred,
            )
            rep[-1]["migration_from"] = s
            rep[-1]["migration_gap"] = f"{last_pred} -> {first_succ}"
            rep[-1]["gap_log_return"] = hold_adj[s][1]
        closes[s] = c
    close = pd.DataFrame(closes)
    ret = logret(close)
    hold = ret.copy()
    for s, (t1, r, t0) in hold_adj.items():
        hold.loc[t1, s] = r
    # 4h returns on 00/04/.../20 UTC closes of the 4h bar ending at those hours
    c4 = close.loc[
        close.index.hour % 4 == 3
    ]  # close of hour starting 03:00 = 04:00 bar end
    r4 = logret(c4)
    close.to_pickle(PROC / f"close_1h_{panel_name}.pkl")
    ret.to_pickle(PROC / f"ret_1h_{panel_name}.pkl")
    hold.to_pickle(PROC / f"hold_1h_{panel_name}.pkl")
    r4.to_pickle(PROC / f"ret_4h_{panel_name}.pkl")
    rp = pd.DataFrame(rep)
    miss = ret.isna().sum()
    rp["missing_returns_in_grid"] = rp.symbol.map(miss)
    rp.to_csv(TAB / f"cleaning_report_{panel_name}.csv", index=False)
    complete = ret.notna().all(axis=1)
    print(panel_name, "hours:", len(ret), "complete-panel hours:", int(complete.sum()))
    print(rp.to_string())
    ext = ret.abs().stack().sort_values(ascending=False).head(10)
    print("largest |hourly log returns| (kept):\n", ext)


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    build("conf", CONF_PANEL)
    build("dev", DEV_PANEL)
