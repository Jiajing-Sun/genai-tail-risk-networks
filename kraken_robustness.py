"""Exchange / quotation robustness with Kraken USD data (common 8-asset subset).

K1: at every refit date, estimate the observed lower-tail network on the common subset
    from Binance (USDT) and from Kraken (USD) with the identical estimator, and compare
    node rankings (Spearman, top-3 overlap) and coefficients (relative Frobenius error).
K2: realised outcomes of the main strategies' decisions evaluated on Kraken USD prices:
    weights restricted to the subset and renormalised to sum to one.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import backtest as BT  # noqa: E402
import diagnostics as DG  # noqa: E402
import netlib as NL  # noqa: E402
from common import OUT, PROC, TAB  # noqa: E402
from evaluate_networks import TEST_DATES, VAL_DATES  # noqa: E402

SUB = [
    "BTCUSDT",
    "ETHUSDT",
    "DOGEUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "LTCUSDT",
    "LINKUSDT",
    "EOSUSDT",
]


def window_net(ret, d):
    d0 = pd.Timestamp(d, tz="UTC")
    r = ret.loc[
        (ret.index >= max(ret.index[0], d0 - pd.DateOffset(months=24)))
        & (ret.index < d0),
        SUB,
    ]
    comp = r.notna().all(axis=1).values
    x = r.values / r[comp].std().values
    x[~comp] = np.nan
    return NL.estimate_network(x, NL.segments_from_index(comp)), int(comp.sum())


def job(args):
    src, d = args
    ret = pd.read_pickle(
        PROC / ("ret_1h_conf.pkl" if src == "binance" else "ret_1h_kraken.pkl")
    )
    net, nc = window_net(ret, d)
    return src, d, net["W"], nc


# Compare Binance and Kraken networks and reevaluate allocation outcomes on matched Kraken prices.


def main():
    from multiprocessing import get_context

    dates = VAL_DATES + TEST_DATES
    with get_context("spawn").Pool(6) as pool:
        out = pool.map(job, [(s, d) for d in dates for s in ("binance", "kraken")])
    W = {(s, d): (w, nc) for s, d, w, nc in out}
    rows = []
    for d in dates:
        wb, nb = W[("binance", d)]
        wk, nk = W[("kraken", d)]
        dd = DG.net_discrepancy(wk, wb)
        rows.append(
            {
                "date": d,
                "complete_hours_binance": nb,
                "complete_hours_kraken": nk,
                "top3_binance": [SUB[j][:-4] for j in NL.rank_nodes(wb)[:3]],
                "top3_kraken": [SUB[j][:-4] for j in NL.rank_nodes(wk)[:3]],
                **dd,
            }
        )
    pd.DataFrame(rows).to_csv(TAB / "kraken_network_comparison.csv", index=False)
    print(
        pd.DataFrame(rows)[
            ["date", "top3_binance", "top3_kraken", "N_spearman", "N_top3", "N_fro"]
        ].to_string()
    )
    # K2: decisions from the main analysis evaluated on Kraken prices
    alloc = OUT / "allocation_conf.pkl"
    if not alloc.exists():
        print("allocation_conf.pkl not found; run evaluate_allocation.py first for K2")
        return
    import evaluate_allocation as EA

    Wts, _, N = EA.build_weights("conf")
    cols = list(pd.read_pickle(PROC / "close_1h_conf.pkl").columns)
    idx = [cols.index(c) for c in SUB]
    ck = pd.read_pickle(PROC / "close_1h_kraken.pkl")[SUB]
    hk = np.log(ck.ffill()).diff().fillna(0.0)
    cb = pd.read_pickle(PROC / "close_1h_conf.pkl")[SUB]
    hb = np.log(cb.ffill()).diff().fillna(0.0)
    res = []
    for name, ws in Wts.items():
        if "panel" in name:
            continue
        ws8 = {d: w[idx] / w[idx].sum() for d, w in ws.items()}
        for src, h in (("Kraken USD", hk), ("Binance USDT", hb)):
            V, turn = BT.run(ws8, h)
            s = BT.summary(V, turn)
            res.append({"strategy": name, "prices": src, **s})
    pd.DataFrame(res).to_csv(TAB / "kraken_allocation.csv", index=False)


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
