"""Step 1: archive-based inventory of Binance spot USDT pairs and the
pre-test eligibility rule.

Eligibility uses only information dated on or before 2021-12-31:
  (E1) quote asset USDT; base asset is not a fiat/stable/commodity-pegged
       token and not a leveraged token (UP/DOWN/BULL/BEAR);
  (E2) a monthly hourly archive exists for every month 2020-01 .. 2021-12
       under one unchanged symbol (needed for the first 24-month window);
  (E3) rank eligible pairs by total USDT quote volume over 2020-01..2021-12
       (from the 1d monthly archives) and keep the top 10.
Symbols that later stop trading are NOT excluded; the inventory records the
last archive month for every symbol so that delistings and symbol changes
in the test period are documented.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import re
from urllib.parse import quote
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import (
    BINANCE_BASE,
    LOG,
    PROC,
    RAW,
    S3_LIST,
    TAB,
    http_get,
    read_kline_zip,
    sha256,
)  # noqa: E402

NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
STABLE_OR_PEGGED = {
    "USDC",
    "BUSD",
    "TUSD",
    "PAX",
    "USDP",
    "USDS",
    "USDSB",
    "DAI",
    "EUR",
    "GBP",
    "AUD",
    "FDUSD",
    "SUSD",
    "UST",
    "USTC",
    "BKRW",
    "IDRT",
    "BIDR",
    "TRY",
    "BRL",
    "RUB",
    "NGN",
    "UAH",
    "ZAR",
    "PAXG",
    "XUSD",
    "USD1",
    "AEUR",
    "EURI",
    "BFUSD",
    "RLUSD",
    "USDE",
}
LEVERAGED = re.compile(r"(UP|DOWN|BULL|BEAR)USDT$")


def s3_list(prefix: str, delimiter: str = "/") -> tuple[list[str], list[str]]:
    prefixes, keys, marker = [], [], ""
    while True:
        url = f"{S3_LIST}?delimiter={delimiter}&prefix={quote(prefix)}&marker={quote(marker)}"
        root = ET.fromstring(http_get(url))
        prefixes += [
            p.find(NS + "Prefix").text for p in root.findall(NS + "CommonPrefixes")
        ]
        keys += [c.find(NS + "Key").text for c in root.findall(NS + "Contents")]
        trunc = root.find(NS + "IsTruncated").text == "true"
        if not trunc:
            break
        nm = root.find(NS + "NextMarker")
        marker = nm.text if nm is not None else (keys[-1] if keys else prefixes[-1])
    return prefixes, keys


def months(a: str, b: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(a, b, freq="M")]


# Identify eligible Binance USDT pairs and rank them using pre-2022 quote volume.


def main():
    prefixes, _ = s3_list("data/spot/monthly/klines/")
    syms = sorted(p.rstrip("/").split("/")[-1] for p in prefixes)
    usdt = [s for s in syms if s.endswith("USDT")]
    rows = []
    for s in usdt:
        base = s[:-4]
        excl = None
        if not s.isascii():
            excl = "non-ASCII symbol (post-2021 listing; cannot meet E2)"
        elif base in STABLE_OR_PEGGED:
            excl = "stable/fiat/commodity-pegged base"
        elif LEVERAGED.search(s):
            excl = "leveraged token"
        rows.append({"symbol": s, "base": base, "excluded_reason_E1": excl})
    inv = pd.DataFrame(rows)

    def hourly_months(sym):
        _, keys = s3_list(f"data/spot/monthly/klines/{sym}/1h/")
        ms = sorted(
            {
                re.search(r"-(\d{4}-\d{2})\.zip$", k).group(1)
                for k in keys
                if k.endswith(".zip")
            }
        )
        return sym, ms

    cand = inv.loc[inv.excluded_reason_E1.isna(), "symbol"].tolist()
    with ThreadPoolExecutor(16) as ex:
        res = dict(ex.map(hourly_months, cand))
    need = set(months("2020-01", "2021-12"))
    inv["first_1h_month"] = inv.symbol.map(
        lambda s: res.get(s, [None])[0] if res.get(s) else None
    )
    inv["last_1h_month"] = inv.symbol.map(
        lambda s: res.get(s, [None])[-1] if res.get(s) else None
    )
    inv["n_1h_months"] = inv.symbol.map(lambda s: len(res.get(s, [])))
    inv["full_2020_2021"] = inv.symbol.map(lambda s: need.issubset(set(res.get(s, []))))

    # E3: liquidity from 1d monthly archives, 2020-01..2021-12 only
    elig = inv.loc[
        inv.excluded_reason_E1.isna() & inv.full_2020_2021, "symbol"
    ].tolist()
    d1 = RAW / "binance_1d_inventory"
    d1.mkdir(parents=True, exist_ok=True)

    def qv(sym):
        tot = 0.0
        for m in sorted(need):
            f = d1 / f"{sym}-1d-{m}.zip"
            if not f.exists():
                f.write_bytes(
                    http_get(
                        f"{BINANCE_BASE}/data/spot/monthly/klines/{sym}/1d/{sym}-1d-{m}.zip"
                    )
                )
            tot += read_kline_zip(f)["quote_volume"].sum()
        return sym, tot

    with ThreadPoolExecutor(12) as ex:
        vols = dict(ex.map(qv, elig))
    inv["quote_volume_2020_2021_usdt"] = inv.symbol.map(vols)
    inv = inv.sort_values(
        "quote_volume_2020_2021_usdt", ascending=False, na_position="last"
    )
    inv["liquidity_rank_pretest"] = range(1, len(inv) + 1)
    inv.loc[inv.quote_volume_2020_2021_usdt.isna(), "liquidity_rank_pretest"] = pd.NA
    inv["selected_confirmatory"] = inv["liquidity_rank_pretest"].le(10).fillna(False)
    inv["in_dev_panel"] = inv.symbol.isin(__import__("common").DEV_PANEL)
    inv["inventory_retrieved"] = str(date.today())
    inv.to_csv(TAB / "asset_inventory_binance_usdt.csv", index=False)
    print(
        f"USDT symbols in archive: {len(usdt)}; E1-eligible: {len(cand)}; full 2020-21: {len(elig)}"
    )
    print(
        inv.head(25)[
            [
                "symbol",
                "first_1h_month",
                "last_1h_month",
                "quote_volume_2020_2021_usdt",
                "liquidity_rank_pretest",
                "in_dev_panel",
            ]
        ].to_string()
    )


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
