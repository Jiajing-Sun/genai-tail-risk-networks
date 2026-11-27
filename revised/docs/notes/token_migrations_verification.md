# Spot token migrations on Binance: verification notes

Access date for all sources: 2026-10-14.

Method: WebSearch/WebFetch returned a model error, so Bing (in the built-in browser) was used only to locate URLs. Announcement texts were then read from Binance's own public CMS endpoint (`https://www.binance.com/bapi/composite/v1/public/cms/article/detail/query?articleCode=<code>`). That endpoint returns the same article (same title and body) as the human-readable `.../support/announcement/detail/<code>` page. Publish timestamps come from the `publishDate` field (UTC). Nothing required signing in. Quotes are verbatim and under 15 words each.

Kline cross-check: a Binance hourly bar is labelled by its open time. So the "last bar at 02:00 UTC" covers 02:00 to 03:00, which ends exactly at the announced 03:00 UTC delisting time. The first new-ticker bar matches the announced opening time.

---

## 1. Polygon: MATIC → POL (September 2024)

### Pre-event announcement
- **Title:** "Binance Will Support the Polygon (MATIC) Token Swap to Polygon (POL)"
- **Published:** 2024-08-28 09:00 UTC (body signed "Binance Team 2024-08-28"; it carries edit notes dated 2024-09-05 and 2024-09-06, which changed only the Convert and Buy & Sell Crypto dates)
- **URL:** https://www.binance.com/en/support/announcement/detail/6a6de383727f4659a3050f7982e1620f
- **MATIC spot delisting:** 2024-09-10 03:00 UTC, covering all 10 MATIC pairs including MATIC/USDT. Quote: "At 2024-09-10 03:00 (UTC), Binance will delist all existing MATIC spot trading pairs"
- **MATIC deposits/withdrawals suspended:** 2024-09-10 03:30 UTC
- **POL spot opening:** 2024-09-13 10:00 UTC, covering 10 pairs including POL/USDT
- **Ratio:** "All MATIC tokens will be swapped to POL at a ratio of 1 MATIC = 1 POL."
- **Automatic conversion:** yes. Quotes: "Binance will handle all technical requirements for users" and "MATIC tokens will assume the ticker of POL tokens on Binance." Users did not need to act.
- **Related derivatives (not spot):** USDⓈ-M MATICUSDT perpetual settled and delisted 2024-09-04 09:00 UTC. Margin delisting took effect 2024-09-05 11:00 UTC.

### Completion announcement
- **Title:** "Binance Has Completed the Polygon (MATIC) Token Upgrade to Polygon (POL)". The search-engine snippet called it "Token Swap"; the CMS title says "Token Upgrade".
- **Published:** 2024-09-13 11:05 UTC
- **URL:** https://www.binance.com/en/support/announcement/detail/619c4929fc3f4a0d9df7f9ae1d4519a5
- Quotes: "Spot trading has opened for the POL/BNB ... POL/USDT ... at 2024-09-13 10:00 (UTC)" and "The distribution was conducted at a ratio of 1 MATIC = 1 POL."
- POL initial supply was 10 billion, with 2% annual inflation for the first ten years (this changes the token's supply profile after migration).

### Project source (secondary confirmation of the ratio)
- Polygon blog, "MATIC to POL Migration Is 99% Complete: Everything You Need to Know": https://polygon.technology/blog/matic-to-pol-migration-is-99-complete-everything-you-need-to-know
- Quote: "The POL to MATIC upgrade ratio is 1:1"

### Consistency with kline archive
Last MATICUSDT bar 2024-09-10 02:00 UTC → delisting at 03:00 UTC: **consistent**. First POLUSDT bar 2024-09-13 10:00 UTC → opening at 10:00 UTC: **consistent**.

---

## 2. EOS → A (Vaulta) (May 2025)

### Pre-event announcement
- **Title:** "Binance Will Support the EOS (EOS) Token Swap and Rebranding to Vaulta (A)"
- **Published:** 2025-05-14 09:00 UTC
- **URL:** https://www.binance.com/en/support/announcement/detail/1e89a9ca957c4b0ca7502e60b993e201 (en-GB slug variant: https://www.binance.com/en-GB/support/announcement/binance-will-support-the-eos-eos-token-swap-and-rebranding-to-vaulta-a-1e89a9ca957c4b0ca7502e60b993e201)
- **EOS spot removal:** 2025-05-26 03:00 UTC, covering 6 pairs including EOS/USDT. Quote: "At 2025-05-26 03:00 (UTC), Binance will remove all existing EOS spot trading pairs". Binance's wording is "remove" here, not "delist".
- **EOS deposits/withdrawals suspended:** 2025-05-26 03:30 UTC. A-token deposits opened 2025-05-28 07:00 UTC.
- **A spot opening:** 2025-05-28 08:00 UTC, covering A/BTC, A/ETH, A/FDUSD, A/TRY, A/USDC and A/USDT
- **Ratio:** "All EOS tokens will be swapped to A at a ratio of 1 EOS = 1 A."
- **Automatic conversion:** yes. Quotes: "Binance will handle all technical requirements for users" and "EOS tokens will assume the ticker of A tokens on Binance."
- **Related derivatives (not spot):** EOSUSDT USDⓈ-M perpetual settled 2025-05-21 09:00 UTC. Margin removal took effect 2025-05-21 10:00 UTC.

### Completion announcement
- **Title:** "Binance Has Completed the EOS (EOS) Token Swap and Rebranding to Vaulta (A)"
- **Published:** 2025-05-28 09:00 UTC
- **URL:** https://www.binance.com/en/support/announcement/detail/f5a19fab8c5d4078a1235a17f542dfc5
- Quotes: "Spot trading has opened for the A/BTC ... A/USDT ... at 2025-05-28 08:00 (UTC)" and "The distribution was conducted at a ratio of 1 EOS = 1 A."

### Project source (secondary confirmation of the ratio)
- Vaulta, "$A Is Live — Vaulta's Token Swap from $EOS Now Open": https://www.vaulta.com/resources/vaulta-token-swap-live
- Quote: "swap your tokens for $A at a 1:1 ratio". The page also links Binance's support announcement.

### Consistency with kline archive
Last EOSUSDT bar 2025-05-26 02:00 UTC → removal at 03:00 UTC: **consistent**. First AUSDT bar 2025-05-28 08:00 UTC → opening at 08:00 UTC: **consistent**.

---

## Not verified / caveats
- **Rendered pages not read.** Text was read from Binance's official CMS API for the same article codes, not from the rendered HTML pages (the support-site page did not finish loading in the browser). The article codes come from Bing results that point to binance.com.
- **Official primary-source PDFs not archived.** No Wayback Machine snapshot was taken. Binance can edit announcements; the MATIC one carries edit notes. Consider saving snapshots for the appendix.
- **Polygon blog date.** The Polygon blog post was checked only for the 1:1 ratio. Its publication date was not recorded.
- **Project-side swap dates not checked.** Polygon's own 2024-09-04 on-chain upgrade date and Vaulta's 2025-05-14 swap-portal launch were not independently confirmed beyond the Binance text. (The Binance MATIC text states POL deposits kept the MATIC ticker from 2024-09-04 12:00 UTC.)
