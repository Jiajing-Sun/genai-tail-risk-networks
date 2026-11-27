"""Conventional scenario generators: joint stationary bootstrap (SB) and
GJR-GARCH(1,1)-t marginals with a Student-t copula (GARCH-t).

All generators take the scaled window data x (T, N) with segment ids seg
(complete hours only; -1 = unusable) and return paths of shape (K, H, N).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import stats
from scipy.special import gammaln

H = 168


def valid_runs(seg):
    """For each row, number of consecutive rows (including itself) in the same
    segment going forward."""
    T = len(seg)
    run = np.zeros(T, dtype=int)
    for t in range(T - 1, -1, -1):
        if seg[t] < 0:
            run[t] = 0
        elif t + 1 < T and seg[t + 1] == seg[t]:
            run[t] = run[t + 1] + 1
        else:
            run[t] = 1
    return run


# --------------------------------------------------------------------------- SB
def sb_block_length(x):
    from arch.bootstrap import optimal_block_length
    m = np.nanmean(x, axis=1)
    m = m[~np.isnan(m)]
    L = float(optimal_block_length(m ** 2)["stationary"].iloc[0])
    return max(1.0, min(L, float(H)))


class StationaryBootstrap:
    name = "SB"

    def fit(self, x, seg, seed=0):
        self.x, self.seg = x, seg
        self.run = valid_runs(seg)
        self.ok = np.where(self.run >= 1)[0]
        self.L = sb_block_length(x)
        self.info = {"mean_block_length_h": self.L}
        return self

    def _sample_with_rng(self, K, rng):
        """Draw unchanged return paths and record every geometric restart."""
        out = np.empty((K, H, self.x.shape[1]), dtype=np.float32)
        segments = np.empty((K, H), dtype=np.int32)
        p = 1.0 / self.L
        for k in range(K):
            h = 0
            block = 0
            while h < H:
                t = rng.choice(self.ok)
                blen = rng.geometric(p)
                blen = min(blen, self.run[t], H - h)
                out[k, h:h + blen] = self.x[t:t + blen]
                segments[k, h:h + blen] = block
                block += 1
                h += blen
        return out, segments

    def sample(self, K, seed, return_segments=False):
        rng = np.random.default_rng(seed)
        paths, segments = self._sample_with_rng(K, rng)
        return (paths, segments) if return_segments else paths

    def sample_matched(self, R, K, n_eff, seed, burn=24, four_hour_target=None):
        """Preserve all R*K original paths, then replenish from the same stream.

        No state-variable history crosses an internal restart. Whole additional
        paths are drawn panel by panel after all original paths; the estimator
        trims excess *eligible* rows, not raw hours. This reproduces the Nov2
        primary correction exactly at burn=24.
        """
        from segmented_paths import usable_rows, aggregate_paths
        rng = np.random.default_rng(seed)
        paths, segments = self._sample_with_rng(R * K, rng)
        groups = []
        for r in range(R):
            P = paths[r*K:(r+1)*K].copy()
            S = segments[r*K:(r+1)*K].copy()
            initial_rows = usable_rows(P, S, burn=burn)
            valid = initial_rows
            while valid < n_eff:
                pp, ss = self._sample_with_rng(1, rng)
                P = np.concatenate([P, pp])
                S = np.concatenate([S, ss])
                valid += usable_rows(pp, ss, burn=burn)
            groups.append(dict(P=P, segments=S, original_paths=K,
                               initial_usable_rows=initial_rows,
                               usable_rows=valid, target_rows=n_eff))
        # Four-hour sensitivity is replenished only AFTER all hourly panels.
        # Thus its additional paths cannot change any primary hourly sample.
        if four_hour_target is not None:
            for group in groups:
                while True:
                    Q, labels = aggregate_paths(group["P"], group["segments"], 4)
                    if usable_rows(Q, labels, burn=6) >= four_hour_target:
                        break
                    pp, ss = self._sample_with_rng(1, rng)
                    group["P"] = np.concatenate([group["P"], pp])
                    group["segments"] = np.concatenate([group["segments"], ss])
                group["four_hour_target"] = four_hour_target
        return groups


# ---------------------------------------------------------------------- GARCH-t
def _t_copula_loglik(z, R_inv, logdet, nu):
    """z: (n, d) = t_nu^{-1}(u). Log density of the t copula."""
    n, d = z.shape
    q = np.einsum("ij,jk,ik->i", z, R_inv, z)
    ll_joint = (gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu * np.pi)
                - 0.5 * logdet - (nu + d) / 2 * np.log1p(q / nu))
    ll_marg = stats.t.logpdf(z, df=nu).sum(axis=1)
    return float((ll_joint - ll_marg).sum())


def nearest_corr(R):
    w, V = np.linalg.eigh((R + R.T) / 2)
    w = np.clip(w, 1e-6, None)
    R2 = V @ np.diag(w) @ V.T
    d = np.sqrt(np.diag(R2))
    return R2 / np.outer(d, d)


class GarchTCopula:
    name = "GARCH-t"

    def fit(self, x, seg, seed=0):
        from arch import arch_model
        ok = seg >= 0
        xs = x[ok]
        n, N = xs.shape
        self.params, self.sig2_path, self.eps_path = [], [], []
        U = np.empty((n, N))
        for i in range(N):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                am = arch_model(xs[:, i], mean="Constant", vol="GARCH", p=1, o=1, q=1,
                                dist="t", rescale=False)
                res = am.fit(disp="off", options={"maxiter": 500})
            pr = res.params
            mu, om, al, ga, be, nu = (pr["mu"], pr["omega"], pr["alpha[1]"], pr["gamma[1]"],
                                      pr["beta[1]"], pr["nu"])
            self.params.append(dict(mu=mu, omega=om, alpha=al, gamma=ga, beta=be, nu=nu))
            sig = res.conditional_volatility
            e = xs[:, i] - mu
            z = e / sig
            # standardized t: scale so that variance = 1
            sc = np.sqrt((nu - 2) / nu)
            U[:, i] = stats.t.cdf(z / sc, df=nu)
            self.sig2_path.append(sig ** 2)
            self.eps_path.append(e)
        self.sig2_path = np.column_stack(self.sig2_path)
        self.eps_path = np.column_stack(self.eps_path)
        U = np.clip(U, 1e-10, 1 - 1e-10)
        # Kendall tau inversion
        tau = np.eye(N)
        for i in range(N):
            for j in range(i + 1, N):
                tau[i, j] = tau[j, i] = stats.kendalltau(U[:, i], U[:, j])[0]
        R = nearest_corr(np.sin(np.pi * tau / 2))
        R_inv = np.linalg.inv(R)
        logdet = np.linalg.slogdet(R)[1]
        grid = np.array([2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 50])
        lls = [_t_copula_loglik(stats.t.ppf(U, df=v), R_inv, logdet, v) for v in grid]
        self.nu_c = float(grid[int(np.argmax(lls))])
        self.R = R
        self.chol = np.linalg.cholesky(R)
        self.info = {"copula_nu": self.nu_c,
                     "marg_nu_median": float(np.median([p["nu"] for p in self.params])),
                     "persistence_median": float(np.median(
                         [p["alpha"] + p["gamma"] / 2 + p["beta"] for p in self.params]))}
        return self

    def sample(self, K, seed):
        rng = np.random.default_rng(seed)
        N = len(self.params)
        P = {k: np.array([p[k] for p in self.params]) for k in self.params[0]}
        sc = np.sqrt((P["nu"] - 2) / P["nu"])
        n = self.sig2_path.shape[0]
        starts = rng.integers(0, n, size=K)
        e0 = self.eps_path[starts]
        s0 = self.sig2_path[starts]
        sig2 = P["omega"] + (P["alpha"] + P["gamma"] * (e0 < 0)) * e0 ** 2 + P["beta"] * s0
        out = np.empty((K, H, N), dtype=np.float32)
        for h in range(H):
            g = rng.standard_normal((K, N)) @ self.chol.T
            w = rng.chisquare(self.nu_c, size=(K, 1)) / self.nu_c
            tc = g / np.sqrt(w)
            u = stats.t.cdf(tc, df=self.nu_c)
            z = stats.t.ppf(u, df=P["nu"]) * sc  # unit-variance t innovations
            e = np.sqrt(sig2) * z
            out[:, h] = P["mu"] + e
            sig2 = P["omega"] + (P["alpha"] + P["gamma"] * (e < 0)) * e ** 2 + P["beta"] * sig2
        return out
