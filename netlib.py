"""Conditional lower-tail network estimation (Quantile-LASSO / FRM).

Specification (frozen, see PROTOCOL.md):
  For each asset i and quantile level tau (main: 0.05),
     Q_tau(x_{i,t} | F) = a_i + sum_{j != i} b_ij x_{j,t} + g_i' z_{i,t-1},
  where x are training-window-scaled hourly log returns and the predetermined
  state vector z_{i,t-1} = (x_{i,t-1}, m_{t-1}, v_{t-1}) contains the asset's
  own lagged return, the lagged equal-weight market return m and the trailing
  24-hour root-mean-square market return v (all computed within one
  contiguous segment / generated path; no lag crosses a gap or a path join).
  Covariates enter in the scaled units described in build_design().
  Objective: (1/n) sum rho_tau(y - a - X b) + lam * ||b||_1 (intercept unpenalised).
  lam_i is selected by GACV over a fixed log-grid (Yuan 2006; as in FRM).
Network matrix W[i, j] = b_ij (row = response i, column = conditioning asset j);
edge orientation j -> i. Positive and negative entries are kept separately.
Primary node score: positive out-strength s_j = sum_{i != j} max(b_ij, 0).
Sensitivity score: absolute out-strength sum_i |b_ij|.
Ties: primary score, then absolute out-strength, then pre-test liquidity order.
FRM index: mean over assets of the selected lam_i (reported separately from
coefficient-based connectivity).
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

TAU = 0.05
BURN = 24  # hours of within-segment history needed for the state variables
LAM_GRID_REL = np.geomspace(1.0, 1e-3, 20)  # relative to lam_max


def segments_from_index(idx_complete: np.ndarray) -> np.ndarray:
    """Segment id for a boolean 'complete hour' vector: a new segment starts
    after any incomplete hour. Incomplete hours get id -1."""
    seg = np.cumsum(~idx_complete)
    seg = np.where(idx_complete, seg, -1)
    return seg


def build_design(x: np.ndarray, seg: np.ndarray, burn: int | None = None):
    """x: (T, N) scaled returns (complete rows only where seg >= 0).
    seg: (T,) segment/path id; rows with seg == -1 are unusable.
    Returns (Y, Xc, Z, keep) where for kept rows t:
      Y[t] = x[t]; Xc = x[t] (contemporaneous block, used column-wise),
      Z[:, i] = (x_{i,t-1}, m_{t-1}, v_{t-1}) per asset.
    Rows are kept only when the previous BURN hours are in the same segment.
    """
    BURN_ = BURN if burn is None else burn
    T, N = x.shape
    with np.errstate(all="ignore"):
        m = np.nanmean(x, axis=1) if np.isnan(x).any() else x.mean(axis=1)
    # position within segment
    new = np.ones(T, dtype=bool)
    new[1:] = (seg[1:] != seg[:-1]) | (seg[1:] < 0)
    start_idx = np.maximum.accumulate(np.where(new, np.arange(T), 0))
    pos = np.arange(T) - start_idx
    keep = (pos >= BURN_) & (seg >= 0)
    m2 = np.where(np.isnan(m), 0.0, m) ** 2
    cs = np.concatenate([[0.0], np.cumsum(m2)])
    v = np.full(T, np.nan)
    t_idx = np.arange(T)
    ok = t_idx >= BURN_
    v[ok] = np.sqrt((cs[t_idx[ok]] - cs[t_idx[ok] - BURN_]) / BURN_)  # hours t-24..t-1
    lag_x = np.vstack([np.full((1, N), np.nan), x[:-1]])
    lag_m = np.concatenate([[np.nan], m[:-1]])
    k = np.where(keep)[0]
    return x[k], lag_x[k], lag_m[k], v[k], k


# Solve penalised quantile regression as a linear program with split coefficients.


def _qlasso_lp(y, X, lam, tau):
    n, p = X.shape
    # variables: a(1, free) | b+ (p) | b- (p) | u (n) | v (n)
    c = np.concatenate(
        [
            [0.0],
            np.full(p, n * lam),
            np.full(p, n * lam),
            np.full(n, tau),
            np.full(n, 1 - tau),
        ]
    )
    I = sp.identity(n, format="csc")
    A = sp.hstack(
        [sp.csc_matrix(np.ones((n, 1))), sp.csc_matrix(X), sp.csc_matrix(-X), I, -I],
        format="csc",
    )
    bounds = [(None, None)] + [(0, None)] * (2 * p + 2 * n)
    res = linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs-ds")
    if res.status != 0:
        res = linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs-ipm")
    z = res.x
    return z[0], z[1 : 1 + p] - z[1 + p : 1 + 2 * p]


# Evaluate the asymmetric check loss at quantile tau.


def rho(u, tau):
    return u * (tau - (u < 0))


# Fit candidate penalties and select the minimum generalised approximate cross-validation score.


def qlasso_gacv(y, X, tau=TAU, lam=None, grid_rel=LAM_GRID_REL, tol=1e-6, solver="fnb"):
    """Returns dict(a, b, lam, gacv, df). If lam is given, no selection.
    solver='fnb' (Frisch-Newton, default) or 'highs' (LP; slow, used for validation)."""
    n, p = X.shape
    fitfun = (
        (lambda y_, X_, l_, t_: qlasso_fnb(y_, X_, l_, t_))
        if solver == "fnb"
        else _qlasso_lp
    )
    if lam is not None:
        a, b = fitfun(y, X, lam, tau)
        b[np.abs(b) < tol] = 0.0
        return {"a": a, "b": b, "lam": lam, "gacv": np.nan, "df": int((b != 0).sum())}
    q = np.quantile(y, tau)
    lam_max = np.max(np.abs(X.T @ (tau - (y < q))) / n)
    best = None
    for r in grid_rel:
        lam_ = lam_max * r
        a, b = fitfun(y, X, lam_, tau)
        b[np.abs(b) < tol] = 0.0
        df = int((b != 0).sum()) + 1
        g = rho(y - a - X @ b, tau).sum() / (n - df)
        if best is None or g < best["gacv"]:
            best = {"a": a, "b": b, "lam": lam_, "gacv": g, "df": df - 1}
    return best


# Fit one conditional quantile equation per asset and assemble the directed coefficient matrix.


def estimate_network(x, seg, tau=TAU, lams=None, penalised=True, n_max=None, burn=None):
    """x: (T,N) scaled returns; seg: (T,) segment ids.
    lams: optional fixed per-asset penalties (common-penalty comparison).
    penalised=False gives unpenalised quantile regression (lam = 0).
    Returns dict(W (N,N), G (N,3) state coefs, lam (N,), n_obs)."""
    Y, LX, LM, V, k = build_design(x, seg, burn=burn)
    if n_max is not None:
        Y, LX, LM, V = Y[:n_max], LX[:n_max], LM[:n_max], V[:n_max]
    T, N = Y.shape
    W = np.zeros((N, N))
    G = np.zeros((N, 3))
    lam_sel = np.zeros(N)
    for i in range(N):
        others = [j for j in range(N) if j != i]
        Xi = np.column_stack([Y[:, others], LX[:, i], LM, V])
        if not penalised:
            fit = qlasso_gacv(Y[:, i], Xi, tau, lam=0.0)
        elif lams is not None:
            fit = qlasso_gacv(Y[:, i], Xi, tau, lam=float(lams[i]))
        else:
            fit = qlasso_gacv(Y[:, i], Xi, tau)
        W[i, others] = fit["b"][: N - 1]
        G[i] = fit["b"][N - 1 :]
        lam_sel[i] = fit["lam"]
    return {"W": W, "G": G, "lam": lam_sel, "n_obs": T}


# Sum outgoing positive and absolute coefficients for each conditioning asset.


def node_scores(W):
    pos_out = np.clip(W, 0, None).sum(axis=0)
    abs_out = np.abs(W).sum(axis=0)
    return pos_out, abs_out


# Rank node scores with absolute strength and liquidity order as deterministic tie breakers.


def rank_nodes(W, liquidity_order=None, score="pos"):
    """Returns node indices ordered from most to least important."""
    pos_out, abs_out = node_scores(W)
    N = W.shape[0]
    lo = np.arange(N) if liquidity_order is None else np.asarray(liquidity_order)
    s1 = pos_out if score == "pos" else abs_out
    s2 = abs_out if score == "pos" else pos_out
    keys = [(-round(s1[j], 10), -round(s2[j], 10), lo[j]) for j in range(N)]
    return sorted(range(N), key=lambda j: keys[j])


# ---------------------------------------------------------------------------
# Fast exact solver: Frisch-Newton interior point (Portnoy & Koenker 1997),
# a numpy transcription of the algorithm in R quantreg's lp.fnb / rq.fit.fnb.
# The L1 penalty c*|b_j| is represented exactly by two pseudo-observations
# (x = +c e_j, y = 0) and (x = -c e_j, y = 0) because
# rho_tau(u) + rho_tau(-u) = |u|.
# ---------------------------------------------------------------------------
# Limit the Newton step to keep interior-point variables positive.


def _bound(v, dv):
    m = dv < 0
    return np.min(-v[m] / dv[m]) if m.any() else 1e20


# Solve quantile regression using primal-dual Frisch-Newton updates.


def rq_fnb(X, y, tau, beta=0.99995, small=1e-8, max_it=100):
    n, p = X.shape
    A = X.T
    c = -y
    u = np.ones(n)
    x = np.full(n, 1.0 - tau)
    s = u - x
    b = A @ x
    yd = np.linalg.solve(A @ A.T, A @ c)
    r = c - A.T @ yd
    z = np.where(r > 0, r, 0.0)
    w = z - r
    gap = z @ x + w @ s
    it = 0
    while gap > small and it < max_it:
        it += 1
        q = 1.0 / (z / x + w / s)
        r = z - w
        AQ = A * q
        M = AQ @ A.T
        rhs = AQ @ r
        dy = np.linalg.solve(M, rhs)
        dx = q * (A.T @ dy - r)
        ds = -dx
        dz = -z * (dx / x + 1.0)
        dw = -w * (ds / s + 1.0)
        fp = min(beta * min(_bound(x, dx), _bound(s, ds)), 1.0)
        fd = min(beta * min(_bound(w, dw), _bound(z, dz)), 1.0)
        if min(fp, fd) < 1.0:
            mu = z @ x + w @ s
            g = (z + fd * dz) @ (x + fp * dx) + (w + fd * dw) @ (s + fp * ds)
            mu = mu * (g / mu) ** 3 / (2.0 * n)
            dxdz = dx * dz
            dsdw = ds * dw
            xinv = 1.0 / x
            sinv = 1.0 / s
            xi = mu * (xinv - sinv)
            rhs2 = rhs + A @ (q * (dxdz - dsdw - xi))
            dy = np.linalg.solve(M, rhs2)
            dx = q * (A.T @ dy + xi - r - dxdz + dsdw)
            ds = -dx
            dz = mu * xinv - z - xinv * z * dx - dxdz
            dw = mu * sinv - w - sinv * w * ds - dsdw
            fp = min(beta * min(_bound(x, dx), _bound(s, ds)), 1.0)
            fd = min(beta * min(_bound(w, dw), _bound(z, dz)), 1.0)
        x = x + fp * dx
        s = s + fp * ds
        yd = yd + fd * dy
        w = w + fd * dw
        z = z + fd * dz
        gap = z @ x + w @ s
    return -yd, it, gap


# Represent the L1 penalty by pseudo-observations before calling the quantile solver.


def qlasso_fnb(y, X, lam, tau=TAU):
    """Penalised QR: (1/n) sum rho_tau(y - a - Xb) + lam ||b||_1, intercept free."""
    n, p = X.shape
    Xa = np.column_stack([np.ones(n), X])
    if lam > 0:
        cpen = n * lam
        P = np.zeros((2 * p, p + 1))
        P[np.arange(p), np.arange(1, p + 1)] = cpen
        P[p + np.arange(p), np.arange(1, p + 1)] = -cpen
        Xa = np.vstack([Xa, P])
        y = np.concatenate([y, np.zeros(2 * p)])
    coef, it, gap = rq_fnb(Xa, y, tau)
    return coef[0], coef[1:]


# ---------------------------------------------------------------------------
# FRM index on short sub-windows (Protocol v2): pairs of consecutive 168-hour
# paths form one 336-hour sub-window (2 x 144 usable rows). Penalty selected by
# GACV over 20 log-spaced values in [1e-4 lam_max, lam_max].
# ---------------------------------------------------------------------------
FRM_GRID_REL = np.geomspace(1.0, 1e-4, 20)
FRM_N_SUB = (
    20  # evenly spaced sub-windows per panel (Protocol change 2, computing budget)
)
FRM_VERSION = 2


def frm_index(P, tau=TAU, max_sub=FRM_N_SUB):
    """P: (K, 168, N) paths. Uses max_sub evenly spaced pairs of consecutive paths.
    Returns dict(lam (n_sub, N), df (n_sub, N), frm, boundary_share)."""
    K, Hh, N = P.shape
    n_all = K // 2
    sel = np.unique(np.linspace(0, n_all - 1, min(n_all, max_sub)).round().astype(int))
    n_sub = len(sel)
    lam = np.zeros((n_sub, N))
    dfs = np.zeros((n_sub, N))
    bnd = 0
    for s_, k in enumerate(sel):
        Q = P[2 * k : 2 * k + 2].astype(np.float64)
        x = Q.reshape(-1, N)
        seg = np.repeat([0, 1], Hh)
        Y, LX, LM, V, _ = build_design(x, seg)
        for i in range(N):
            others = [j for j in range(N) if j != i]
            Xi = np.column_stack([Y[:, others], LX[:, i], LM, V])
            fit = qlasso_gacv(Y[:, i], Xi, tau, grid_rel=FRM_GRID_REL)
            lam[s_, i] = fit["lam"]
            dfs[s_, i] = fit["df"]
            q = np.quantile(Y[:, i], tau)
            lmax = np.max(np.abs(Xi.T @ (tau - (Y[:, i] < q))) / len(Y))
            bnd += int(np.isclose(fit["lam"], lmax * FRM_GRID_REL[-1]))
    return {
        "lam": lam,
        "df": dfs,
        "frm": float(lam.mean()),
        "boundary_share": bnd / lam.size,
        "version": FRM_VERSION,
    }
