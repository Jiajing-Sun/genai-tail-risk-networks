"""General distributional diagnostics and network-comparison metrics.

All statistics are computed on a "path panel": rows x (n, N) with a path/segment id
per row; temporal statistics only use pairs inside the same path. Observed data are
cut into consecutive non-overlapping 168-hour blocks of complete hours so that
observed, bootstrap and generated panels share one structure.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import numpy as np
from scipy import stats

QLEVELS = np.array([0.01, 0.05, 0.95, 0.99])
LAGS = 24
H = 168


# Partition observations into complete paths with the same horizon as generated data.


def observed_paths(x, seg, H=H):
    """Cut complete-hour segments into consecutive non-overlapping H-hour blocks."""
    blocks = []
    for s in np.unique(seg[seg >= 0]):
        idx = np.where(seg == s)[0]
        for b in range(len(idx) // H):
            blocks.append(x[idx[b * H : (b + 1) * H]])
    return np.stack(blocks)


# Construct the fixed equal-weight, two-asset, and random benchmark portfolios.


def benchmark_portfolios(N, n_random=20, seed=2024):
    rng = np.random.default_rng(seed)
    w = [np.full(N, 1 / N)]
    w2 = np.zeros(N)
    w2[:2] = 0.5  # first two assets in liquidity order (BTC, ETH)
    w.append(w2)
    w += list(rng.dirichlet(np.ones(N), size=n_random))
    return np.array(w)


# Estimate autocorrelations using pairs within each path, never across path joins.


def acf_within(P, lags=LAGS, square=False):
    """P: (K, H, N) paths. ACF pooled within paths; returns (lags, N)."""
    Z = P**2 if square else P
    Z = Z - Z.reshape(-1, Z.shape[2]).mean(0)
    den = (Z**2).sum(axis=(0, 1))
    out = np.empty((lags, Z.shape[2]))
    for k in range(1, lags + 1):
        out[k - 1] = (
            (Z[:, k:] * Z[:, :-k]).sum(axis=(0, 1))
            / den
            * (Z.shape[1] / (Z.shape[1] - k))
        )
    return out


# Compute empirical value-at-risk and mean loss beyond its threshold.


def var_es(losses, level):
    q = np.quantile(losses, level, axis=0)
    es = np.array(
        [losses[losses[:, j] >= q[j], j].mean() for j in range(losses.shape[1])]
    )
    return q, es


# Summarise marginal tails, serial dependence, cross-asset dependence, and portfolio losses.


def panel_stats(P, scale, W_port):
    """P: (K, H, N) scaled-return paths; scale: per-asset s to get raw log returns."""
    K, Hh, N = P.shape
    X = P.reshape(-1, N)
    st = {
        "q": np.quantile(X, QLEVELS, axis=0),
        "acf": acf_within(P),
        "acf2": acf_within(P, square=True),
        "corr": np.corrcoef(X.T),
    }
    R = P * scale  # raw log returns
    port = {}
    for h, lev in ((1, (0.95, 0.99)), (24, (0.95, 0.99)), (168, (0.95,))):
        Rh = (
            R.reshape(K, Hh // h, h, N).sum(axis=2).reshape(-1, N)
        )  # non-overlapping within path
        L = -(Rh @ W_port.T)  # losses (n, n_port)
        for lv in lev:
            v, e = var_es(L, lv)
            port[(h, lv)] = (v, e)
    st["port"] = port
    # 24-hour joint blocks for the energy-distance (omnibus-type) diagnostic
    st["blocks24"] = P.reshape(K * (Hh // 24), 24 * N)
    return st


# Estimate the energy-distance discrepancy on reproducible subsamples of daily blocks.


def energy_distance(A, B, max_n=600, seed=0):
    rng = np.random.default_rng(seed)
    if len(A) > max_n:
        A = A[rng.choice(len(A), max_n, replace=False)]
    if len(B) > max_n:
        B = B[rng.choice(len(B), max_n, replace=False)]

    def md(U, V):
        d = (U**2).sum(1)[:, None] + (V**2).sum(1)[None] - 2 * U @ V.T
        return np.sqrt(np.clip(d, 0, None)).mean()

    return 2 * md(A, B) - md(A, A) - md(B, B)


# Compare generated and observed summaries under the common diagnostic definitions.


def stat_discrepancy(s, o):
    """Scalar discrepancies between panel statistics s (synthetic) and o (reference)."""
    N = s["corr"].shape[0]
    iu = np.triu_indices(N, 1)
    rel = lambda a, b: np.mean(np.abs(a - b) / np.abs(b))  # noqa: E731
    d = {
        "D_quantile": float(np.mean(np.abs(s["q"] - o["q"]))),
        "D_q01": float(np.mean(np.abs(s["q"][0] - o["q"][0]))),
        "D_acf": float(np.mean(np.abs(s["acf"] - o["acf"]))),
        "D_acf2": float(np.mean(np.abs(s["acf2"] - o["acf2"]))),
        "D_corr": float(np.mean(np.abs(s["corr"][iu] - o["corr"][iu]))),
        "D_VaR": float(
            np.mean([rel(s["port"][k][0], o["port"][k][0]) for k in o["port"]])
        ),
        "D_ES": float(
            np.mean([rel(s["port"][k][1], o["port"][k][1]) for k in o["port"]])
        ),
        "D_ES_1h99": float(rel(s["port"][(1, 0.99)][1], o["port"][(1, 0.99)][1])),
        "D_energy24": float(energy_distance(s["blocks24"], o["blocks24"])),
    }
    return d


# ------------------------------------------------------------ network metrics
# Return the highest-ranked conditioning assets under the fixed ranking convention.


def top_k(W, k=3, liq=None):
    from netlib import rank_nodes

    return set(rank_nodes(W, liq)[:k])


# Compare coefficient matrices, edge signs, node ranks, and top-three sets.


def net_discrepancy(Ws, Wo, lam_s=None, lam_o=None, liq=None):
    from netlib import node_scores

    off = ~np.eye(Wo.shape[0], dtype=bool)
    fro = np.linalg.norm((Ws - Wo)[off]) / np.linalg.norm(Wo[off])
    sg = np.mean(np.sign(Ws[off]) == np.sign(Wo[off]))
    ps, _ = node_scores(Ws)
    po, _ = node_scores(Wo)
    rho = stats.spearmanr(ps, po)[0]
    ov = len(top_k(Ws, 3, liq) & top_k(Wo, 3, liq))
    d = {
        "N_fro": float(fro),
        "N_sign_agree": float(sg),
        "N_spearman": float(rho),
        "N_top3": int(ov),
        "N_density_diff": float(np.mean(Ws[off] != 0) - np.mean(Wo[off] != 0)),
        "N_neg_edges_s": int((Ws[off] < 0).sum()),
        "N_neg_edges_o": int((Wo[off] < 0).sum()),
    }
    if lam_s is not None and lam_o is not None:
        d["N_FRM_diff"] = float(np.mean(lam_s) - np.mean(lam_o))
        d["N_FRM_rel"] = float(np.mean(lam_s) / np.mean(lam_o) - 1)
    return d
