"""Quarterly allocation backtest with realistic execution and weight drift.

Holding returns come from forward-filled hourly closes, so P&L across exchange
outages and across the documented token migrations (MATIC->POL, EOS->A; 1:1) is
booked when trading resumes. Kline at open_time t closes at t+1h.
A decision at refit date d uses data up to d (bars with open_time < d); trades
execute at the close of the bar with open_time d + lag - 1h (i.e. at d + lag).
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import PROC  # noqa: E402

TEST_START = pd.Timestamp("2022-01-01", tz="UTC")
TEST_END = pd.Timestamp("2026-01-01", tz="UTC")


# Construct holding-period returns with the selected migration or exit convention.


def holding_returns(panel="conf", exit_rule=False):
    close = pd.read_pickle(PROC / f"close_1h_{panel}.pkl")
    if exit_rule:
        # sensitivity: migrated assets are liquidated at the last predecessor close;
        # forward-filling then freezes their value (equivalent to holding USDT cash)
        for sym, last in (
            ("MATICUSDT", "2024-09-10 02:00"),
            ("EOSUSDT", "2025-05-26 02:00"),
        ):
            if sym in close:
                close.loc[close.index > pd.Timestamp(last, tz="UTC"), sym] = np.nan
    lc = np.log(close.ffill())
    return lc.diff().fillna(0.0)


# Halve the selected nodes and redistribute weight across the other tradable assets.


def target_weights(rank_top3, N, alive=None):
    """Equal start, halve top-3, redistribute released weight equally to the rest."""
    w = np.full(N, 1.0 / N)
    for j in rank_top3:
        w[j] *= 0.5
    rel = 1.0 - w.sum()
    rest = [j for j in range(N) if j not in rank_top3]
    w[rest] += rel / len(rest)
    return w


# Execute dated target weights and update portfolio wealth, drift, and turnover.


def run(weights: dict, h: pd.DataFrame, lag_h=1, cost_bp=0.0, cash_ok=False):
    """weights: {refit_date (Timestamp): target weight vector (may sum != 1 if cash_ok)}.
    Returns DataFrame with hourly portfolio value V, plus turnover per rebalance."""
    hh = h.loc[(h.index >= TEST_START) & (h.index < TEST_END)]
    R = np.exp(hh.values) - 1.0
    idx = hh.index
    exec_at = {d + pd.Timedelta(hours=lag_h - 1): w for d, w in weights.items()}
    N = hh.shape[1]
    hold = np.zeros(N)
    cash = 1.0
    V = np.empty(len(idx))
    turn = []
    c = cost_bp / 1e4
    for t in range(len(idx)):
        hold = hold * (1.0 + R[t])
        tot = hold.sum() + cash
        w = exec_at.get(idx[t])
        if w is not None:
            cur = np.append(hold, cash) / tot
            tgt = np.append(w, 1.0 - w.sum())
            to = np.abs(tgt[:-1] - cur[:-1]).sum()
            tot *= 1.0 - c * to
            hold = tgt[:-1] * tot
            cash = tgt[-1] * tot
            turn.append((idx[t], to))
        V[t] = hold.sum() + cash
    out = pd.Series(
        V, index=idx + pd.Timedelta(hours=1), name="V"
    )  # value at bar close
    return out, pd.DataFrame(turn, columns=["time", "turnover"])


# Convert portfolio values into daily log losses on the UTC grid.


def daily_losses(V: pd.Series):
    Vd = V[V.index.hour == 0]
    Vd = pd.concat([pd.Series([1.0], index=[TEST_START]), Vd])
    Vd = Vd[~Vd.index.duplicated(keep="last")]
    return -np.log(Vd / Vd.shift(1)).dropna()


# Average losses at or above the empirical quantile threshold.


def es(losses, level=0.95):
    q = np.quantile(losses, level)
    return float(losses[losses >= q].mean())


# Measure the largest peak-to-trough decline in portfolio value.


def max_drawdown(V):
    peak = np.maximum.accumulate(V)
    return float((1 - V / peak).max())


# Summarise return, volatility, tail loss, drawdown, and turnover.


def summary(V, turn):
    L = daily_losses(V)
    return {
        "ES95_daily_pct": 100 * es(L.values),
        "VaR95_daily_pct": 100 * float(np.quantile(L, 0.95)),
        "mean_daily_ret_pct": -100 * float(L.mean()),
        "ann_vol_pct": 100 * float(L.std() * np.sqrt(365)),
        "max_drawdown_pct": 100 * max_drawdown(V.values),
        "final_value": float(V.iloc[-1]),
        "avg_turnover": (
            float(turn.turnover.iloc[1:].mean()) if len(turn) > 1 else np.nan
        ),
        "n_days": int(len(L)),
    }


# Draw consecutive bootstrap indices with geometrically distributed block lengths.


def stationary_indices(n, mean_block, rng):
    idx = np.empty(n, dtype=int)
    p = 1.0 / mean_block
    i = 0
    while i < n:
        s = rng.integers(n)
        L = rng.geometric(p)
        for k in range(L):
            if i >= n:
                break
            idx[i] = (s + k) % n
            i += 1
    return idx


# Resample the same days for all strategies to estimate paired ES differences.


def paired_es_diff(Ls: dict, base: str, B=2000, mean_block=20, seed=7, level=0.95):
    """Paired stationary-bootstrap distribution of ES(strategy) - ES(base) (daily)."""
    rng = np.random.default_rng(seed)
    names = list(Ls)
    M = np.column_stack([Ls[k].values for k in names])
    n = M.shape[0]
    point = {
        k: es(M[:, j], level) - es(M[:, names.index(base)], level)
        for j, k in enumerate(names)
    }
    draws = {k: [] for k in names}
    for _ in range(B):
        ii = stationary_indices(n, mean_block, rng)
        Mb = M[ii]
        eb = [es(Mb[:, j], level) for j in range(len(names))]
        for j, k in enumerate(names):
            draws[k].append(eb[j] - eb[names.index(base)])
    out = {}
    for k in names:
        d = np.array(draws[k])
        out[k] = {
            "diff": point[k],
            "lo": float(np.quantile(d, 0.025)),
            "hi": float(np.quantile(d, 0.975)),
            "share_pos": float((d > 0).mean()),
        }
    return out
