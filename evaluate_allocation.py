"""RQ3: realized out-of-sample consequences of network-based allocations.

Uses only information available at each refit date for every implementable
strategy. The future-quarter network (FN) is an ex post diagnostic only.
Usage: python evaluate_allocation.py [--panel conf]
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import backtest as BT  # noqa: E402
import netlib as NL  # noqa: E402
from common import REFITS, OUT, PROC, TAB  # noqa: E402
from evaluate_networks import TEST_DATES, load_refit  # noqa: E402

EVENTS = {
    "Terra/LUNA": ("2022-05-07", "2022-05-20"),
    "FTX": ("2022-11-06", "2022-11-14"),
    "USDC de-peg": ("2023-03-09", "2023-03-14"),
    "Yen-carry unwind": ("2024-08-02", "2024-08-07"),
    "Oct-2025 liquidation": ("2025-10-10", "2025-10-12"),
}
MIGR = {
    "MATICUSDT": pd.Timestamp("2024-09-10 02:00", tz="UTC"),
    "EOSUSDT": pd.Timestamp("2025-05-26 02:00", tz="UTC"),
}


RANKS: dict = {}


def top3(W, score="pos"):
    return NL.rank_nodes(W, None, score)[:3]


def put_rank(put, name, d, W, N, score="pos"):
    rk = NL.rank_nodes(W, None, score)
    put(name, d, BT.target_weights(rk[:3], N), rk)
    return rk[:3]


# Estimate the following-quarter network for an ex post diagnostic, never an implementable signal.


def future_network(panel, d):
    f = REFITS / panel / d / "future_network.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    r = pd.read_pickle(PROC / f"ret_1h_{panel}.pkl")
    d0 = pd.Timestamp(d, tz="UTC")
    win = r.loc[(r.index >= d0) & (r.index < d0 + pd.DateOffset(months=3))]
    # scale with the fitting-window s so units match the in-sample reference
    ref = pickle.load(open(REFITS / panel / d / "reference.pkl", "rb"))
    comp = win.notna().all(axis=1).values
    x = win.values / ref["scale"]
    x[~comp] = np.nan
    seg = NL.segments_from_index(comp)
    net = NL.estimate_network(x, seg)
    pickle.dump(net, open(f, "wb"))
    return net


# Estimate the covariance matrix from information before the allocation date.


def trailing_cov(panel, d, hours=2160):
    r = pd.read_pickle(PROC / f"ret_1h_{panel}.pkl")
    d0 = pd.Timestamp(d, tz="UTC")
    w = r.loc[(r.index >= d0 - pd.Timedelta(hours=hours)) & (r.index < d0)].dropna()
    return np.cov(w.values.T)


# Estimate asset volatility from the trailing fitting window.


def trailing_vol(panel, d, months=24):
    r = pd.read_pickle(PROC / f"ret_1h_{panel}.pkl")
    d0 = pd.Timestamp(d, tz="UTC")
    w = r.loc[(r.index >= d0 - pd.DateOffset(months=months)) & (r.index < d0)].dropna()
    return w.std().values


# Translate historical and synthetic node rankings into dated portfolio weights.


def build_weights(panel):
    """Returns {strategy: {date: w}} and a decision log."""
    W, logrows = {}, []
    N = None
    RANKS.clear()

    def put(name, d, w, rank=None):
        W.setdefault(name, {})[pd.Timestamp(d, tz="UTC")] = w
        if rank is not None:
            RANKS.setdefault(name, {})[pd.Timestamp(d, tz="UTC")] = list(rank)

    for d in TEST_DATES:
        ref, res = load_refit(panel, d)
        N = len(ref["cols"])
        put("EW", d, np.full(N, 1 / N))
        t_hn = put_rank(put, "HN", d, ref["obs"]["W"], N)
        put_rank(put, "HN-abs", d, ref["obs"]["W"], N, "abs")
        put_rank(put, "HN-unpen", d, ref["obs_unpen"]["W"], N)
        vol = trailing_vol(panel, d)
        rk_hv = list(np.argsort(-vol, kind="stable"))
        t_hv = rk_hv[:3]
        put("HV", d, BT.target_weights(t_hv, N), rk_hv)
        fn = future_network(panel, d)
        put_rank(put, "FN (ex post)", d, fn["W"], N)
        logrows.append(
            {"date": d, "strategy": "HN", "top3": [ref["cols"][j][:-4] for j in t_hn]}
        )
        logrows.append(
            {"date": d, "strategy": "HV", "top3": [ref["cols"][j][:-4] for j in t_hv]}
        )
        logrows.append(
            {
                "date": d,
                "strategy": "FN (ex post)",
                "top3": [ref["cols"][j][:-4] for j in top3(fn["W"])],
            }
        )
        for (g, seed), r in res.items():
            if seed != 1:
                continue  # seeds 2-3 exist only for four refits; analysed in seed_sensitivity.py
            Wbar = np.mean([n["W"] for n in r["nets"]], axis=0)
            nm = f"SN-{g}" + ("" if seed == 1 else f"-s{seed}")
            t = put_rank(put, nm, d, Wbar, N)
            logrows.append(
                {"date": d, "strategy": nm, "top3": [ref["cols"][j][:-4] for j in t]}
            )
            if seed == 1:
                put_rank(put, f"SN-{g}-abs", d, Wbar, N, "abs")
                for k, n in enumerate(r["nets"]):
                    put_rank(put, f"SN-{g}-panel{k}", d, n["W"], N)
    return W, pd.DataFrame(logrows), N


# Scale portfolio exposures to the historical-network volatility target using trailing covariance.


def risk_matched(W, panel, base="HN"):
    out = {}
    for name, ws in W.items():
        out[name] = {}
        for d, w in ws.items():
            S = trailing_cov(panel, str(d.date()))
            k = np.sqrt(W[base][d] @ S @ W[base][d]) / np.sqrt(w @ S @ w)
            out[name][d] = w * k
    return out


# Remove migrated assets under the liquidation sensitivity convention.


def exit_rule_weights(W, cols):
    """Allocation-level exit sensitivity: after a migration the asset gets zero weight
    in later quarters; equal start over the remaining assets; halve the top-3 among
    remaining assets using the original ranking order."""
    out = {}
    for name, ws in W.items():
        out[name] = {}
        for d, w in ws.items():
            dead = [j for j, c in enumerate(cols) if c in MIGR and d > MIGR[c]]
            if not dead:
                out[name][d] = w
                continue
            alive = [j for j in range(len(cols)) if j not in dead]
            n = len(alive)
            ww = np.zeros(len(cols))
            ww[alive] = 1 / n
            rk = RANKS.get(name, {}).get(d)
            top = [j for j in rk if j in alive][:3] if rk is not None else []
            for j in top:
                ww[j] *= 0.5
            rest = [j for j in alive if j not in top]
            if top:
                ww[rest] += (1 - ww.sum()) / len(rest)
            out[name][d] = ww
    return out


# Evaluate historical and synthetic network allocations, risk matching, execution variants, and paired uncertainty intervals.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="conf")
    a = ap.parse_args()
    W, dlog, N = build_weights(a.panel)
    dlog.to_csv(TAB / f"rq3_decision_log_{a.panel}.csv", index=False)
    h = BT.holding_returns(a.panel)
    cols = list(pd.read_pickle(PROC / f"close_1h_{a.panel}.pkl").columns)
    rows, Ls, curves = [], {}, {}
    variants = [
        ("main", W, h, 1, 0.0),
        ("cost10", W, h, 1, 10.0),
        ("cost25", W, h, 1, 25.0),
        ("lag24", W, h, 24, 0.0),
        ("riskmatched", risk_matched(W, a.panel), h, 1, 0.0),
    ]
    if a.panel == "conf":
        variants.append(
            (
                "exitrule",
                exit_rule_weights(W, cols),
                BT.holding_returns(a.panel, exit_rule=True),
                1,
                0.0,
            )
        )
    for vname, WW, hh, lag, cost in variants:
        Ls[vname] = {}
        for name, ws in WW.items():
            if vname != "main" and "panel" in name:
                continue
            V, turn = BT.run(ws, hh, lag_h=lag, cost_bp=cost)
            s = BT.summary(V, turn)
            s.update({"variant": vname, "strategy": name})
            rows.append(s)
            Ls[vname][name] = BT.daily_losses(V)
            if vname == "main":
                curves[name] = V
    summ = pd.DataFrame(rows)
    summ.to_csv(TAB / f"rq3_allocation_summary_{a.panel}.csv", index=False)
    # paired bootstrap ES differences vs HN (main variant, non-panel strategies) and vs EW
    keep = {k: v for k, v in Ls["main"].items() if "panel" not in k}
    pb = []
    for base in ("HN", "EW"):
        out = BT.paired_es_diff(keep, base=base)
        for k, v in out.items():
            pb.append(dict(base=base, strategy=k, **v))
    for vname in ("cost25", "lag24", "riskmatched", "exitrule"):
        if vname in Ls:
            out = BT.paired_es_diff(Ls[vname], base="HN", B=1000)
            for k, v in out.items():
                pb.append(dict(base=f"HN [{vname}]", strategy=k, **v))
    pd.DataFrame(pb).to_csv(TAB / f"rq3_es_diff_bootstrap_{a.panel}.csv", index=False)
    # states and events
    Vd = {k: v[v.index.hour == 0] for k, v in curves.items() if "panel" not in k}
    ew_daily = Ls["main"]["EW"]
    ev = []
    for en, (s0, s1) in EVENTS.items():
        t0, t1 = pd.Timestamp(s0, tz="UTC"), pd.Timestamp(s1, tz="UTC") + pd.Timedelta(
            days=1
        )
        for k, v in Vd.items():
            seg = v[(v.index >= t0 - pd.Timedelta(days=1)) & (v.index <= t1)]
            ev.append(
                {
                    "event": en,
                    "strategy": k,
                    "cum_return_pct": 100 * (seg.iloc[-1] / seg.iloc[0] - 1),
                    "max_drawdown_pct": 100 * BT.max_drawdown(seg.values),
                }
            )
    pd.DataFrame(ev).to_csv(TAB / f"rq3_event_windows_{a.panel}.csv", index=False)
    # quarter-level results and volatility states (threshold from 2020-2021 only)
    r = pd.read_pickle(PROC / f"ret_1h_{a.panel}.pkl")
    ewh = r.mean(axis=1, skipna=True)
    qv = ewh.groupby(ewh.index.to_period("Q")).std() * np.sqrt(24 * 365)
    thr = qv.loc[:"2021Q4"].quantile(0.75)
    qrows = []
    for k, L in Ls["main"].items():
        if "panel" in k:
            continue
        for q, Lq in L.groupby(L.index.tz_convert(None).to_period("Q")):
            qrows.append(
                {
                    "quarter": str(q),
                    "strategy": k,
                    "cum_loss_pct": 100 * Lq.sum(),
                    "worst_day_pct": 100 * Lq.max(),
                    "high_vol_state": bool(qv.get(q, np.nan) > thr),
                }
            )
    qd = pd.DataFrame(qrows)
    qd.to_csv(TAB / f"rq3_quarterly_{a.panel}.csv", index=False)
    # ES within high-vol vs normal quarters (daily losses pooled by state)
    st_rows = []
    hv_q = set(qd.loc[qd.high_vol_state, "quarter"])
    for k, L in keep.items():
        qq = L.index.tz_convert(None).to_period("Q").astype(str)
        for state, mask in (
            ("high-vol quarters", qq.isin(hv_q)),
            ("other quarters", ~qq.isin(hv_q)),
        ):
            Lm = L[mask]
            if len(Lm) > 40:
                st_rows.append(
                    {
                        "strategy": k,
                        "state": state,
                        "n_days": len(Lm),
                        "ES95_pct": 100 * BT.es(Lm.values),
                        "mean_ret_pct": -100 * Lm.mean(),
                    }
                )
    pd.DataFrame(st_rows).to_csv(TAB / f"rq3_states_{a.panel}.csv", index=False)
    pickle.dump(
        {
            "curves": {k: v for k, v in curves.items() if "panel" not in k},
            "losses": Ls,
            "vol_threshold": float(thr),
            "high_vol_quarters": sorted(hv_q),
        },
        open(OUT / f"allocation_{a.panel}.pkl", "wb"),
    )
    print(summ[summ.variant == "main"].drop(columns=["variant"]).round(3).to_string())


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
