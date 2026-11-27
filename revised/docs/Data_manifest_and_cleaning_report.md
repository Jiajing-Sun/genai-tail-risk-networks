# Data manifest and cleaning report

Prepared from executed scripts. Retrieval date: 14 October 2026.

## 1. Files
- `outputs/tables/data_manifest_all.csv` — one row per raw file (953 rows). Columns: source, symbol, frequency, month, dates, URL, retrieval date, checksum, row count, missing observations, timestamp unit and cleaning decisions.
- `outputs/tables/data_manifest_binance_1h.csv` — the full Binance file log, including the requests for months before listing or after migration that returned HTTP 404 (142 requests, not data errors).
- `outputs/tables/data_manifest_kraken_60.csv`, `outputs/tables/kraken_coverage.csv` — Kraken extraction log and coverage.
- `outputs/tables/asset_inventory_binance_usdt.csv` — inventory of all 757 USDT symbols in the Binance archive, used for the pre-test eligibility rule.
- `outputs/tables/cleaning_report_conf.csv`, `cleaning_report_dev.csv` — per-symbol cleaning counts.

## 2. Binance (primary source)
- **Source:** https://data.binance.vision/ (spot, monthly 1-hour klines), documented at https://github.com/binance/binance-public-data.
- **Integrity:** 938 monthly archives were downloaded for 15 symbols (the 10 confirmatory pairs, the development-panel pairs TRX, XLM and ETC, and the successors POL and A). Every archive's SHA-256 matched the official `.CHECKSUM` file. Raw ZIPs are stored unchanged under `data/raw/binance_1h/`.
- **Timestamps:** archives from January 2025 onward record open times in microseconds, earlier archives in milliseconds. Units are detected by magnitude and normalised to milliseconds before files are joined. The manifest records the unit found in each file.
- **Grid:** 52,608 UTC hours, from 2020-01-01 00:00 to 2025-12-31 23:00.
- **Problems checked for:**
  - Duplicate timestamps: none found.
  - Invalid OHLC records (non-positive prices, high < low, close outside [low, high]): none found.
  - Zero-volume hours: three per symbol. They are kept, because the close is valid.
- **Missing hours:** 31 hours are missing for every pair, reflecting exchange-wide outages in 2020–2021 and on 2023-03-24. Missing hours are not filled.
- **Returns:**
  - A return is computed only from two consecutive valid hourly closes. The hour after a gap therefore has a missing return: 47 missing returns per continuously traded asset, 127 for MATIC and 101 for EOS, including the migration gaps.
  - 52,427 of the 52,608 hours are complete for all ten assets.
- **Extreme returns:** kept. The largest absolute hourly log return is 0.53 (DOGE, 2021-01-29 03:00 UTC).
- **4-hour returns:** formed from the hourly closes, and missing if either endpoint close is missing.

## 3. Eligibility and survivorship (information up to 2021-12-31 only)
Starting from the 757 USDT symbols in the archive:

- E1 excludes stable, fiat- or commodity-pegged, leveraged and non-ASCII symbols, leaving 679.
- E2 requires an hourly archive for every month of 2020–2021 under one symbol, leaving 80.
- E3 ranks the remaining symbols by total 2020–2021 quote volume and keeps the top 10.

**Selected:** BTC, ETH, BNB, DOGE, XRP, ADA, MATIC, LTC, LINK, EOS.

Survival to 2025 is not required. Two selected tokens migrated during the test period. Both are verified against Binance announcements (`docs/notes/token_migrations_verification.md`) as one-for-one automatic conversions:

| Migration | Last predecessor bar (UTC) | First successor bar (UTC) | Log price change across gap |
|---|---|---|---|
| MATIC → POL | 2024-09-10 02:00 | 2024-09-13 10:00 | +0.077 |
| EOS → A | 2025-05-26 02:00 | 2025-05-28 08:00 | −0.027 |

- **Main treatment:** the series is continued with the successor. The price change across the gap is booked as a holding return for portfolio accounting, and no return is computed across the gap for estimation.
- **Sensitivity:** the position is liquidated at the last predecessor close.

## 4. USDT quotation
Returns are in USDT. They therefore combine the asset's US-dollar return with changes in USDT's dollar value. The Kraken US-dollar subset gives an independent check (Section 6.4 of the manuscript).

## 5. Kraken (robustness source)
- **Source:** Kraken's official complete OHLCVT history, published as five ZIP parts (about 9.5 GB in total; release of October 2026, covering data to 30 June 2026).
- **Extraction:** the parts were not downloaded in full. Fifteen hourly members (about 30 MB) were extracted with HTTP byte-range requests and checked against their ZIP CRC-32 values. The published part-level SHA-256 values cannot be checked without downloading whole parts. This limitation is recorded in the manifest.
- **Timestamps:** Unix seconds, interpreted as the start of the interval. This is an assumption, consistent with Kraken's REST OHLC convention.
- **No-trade hours:** Kraken omits hours without trades. These hours are treated as missing.
- **Share of hours without trades, 2020–2025:**
  - BTC 0.05%, ETH 0.06%, XRP 0.06%, ADA 0.15%, LINK 0.38%.
  - EOS 3.6%, DOGE 4.6%.
  - MATIC 23% (listed May 2021). BNB 88% (listed April 2025).
- **Matched subset used:** the eight assets with full coverage — BTC, ETH, DOGE, XRP, ADA, LTC, LINK, EOS.

## 6. Redistribution
Raw files are not redistributed. The scripts re-download them, and integrity can be verified against the manifest.
