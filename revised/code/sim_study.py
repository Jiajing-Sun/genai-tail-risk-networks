"""Controlled simulations with a high-precision reference for the network functional.

DGP (N = 10): x_{i,t} = sigma_{i,t} * eps_{i,t},
  eps_{i,t} = a f_t + c_i g_t + sqrt(1 - a^2 - c_i^2) eta_{i,t},
  f, eta ~ unit-variance Student-t(4); g = standardized downside-only common shock
  (g = -J |xi| with J ~ Bernoulli(0.05), xi ~ t(3), then centred and scaled to unit variance);
  sigma^2_{i,t} = (1 - alpha - beta) + alpha x_{i,t-1}^2 + beta sigma^2_{i,t-1},
  alpha = 0.08, beta = 0.90 (volatility clustering).
Regimes (loadings c): R0 hubs {0,1,2} c=0.55, others 0.25 (training regime for all);
  R1m: hubs 0.62, others 0.38 (moderate strengthening of common downside shocks);
  R1s: hubs 0.70, others 0.50 (strong);
  R2: hubs {7,8,9} c=0.55, others 0.25 (change in hub identity).
Reference functional: unpenalised tau-quantile regression coefficients with the paper's
covariates on an independent 500,000-hour sample of each regime (lambda -> 0 limit of
the estimator). Population decision loss: daily (24-hour) portfolio ES95 of a weight
vector computed from the same large sample.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import netlib as NL  # noqa: E402
from common import OUT  # noqa: E402
from segmented_paths import flatten_paths, BOUNDARY_VERSION  # noqa: E402

N = 10
A_LOAD = 0.5
REGIMES = {
    "R0": dict(hubs=(0, 1, 2), c_hub=0.55, c_oth=0.25),
    "R1m": dict(hubs=(0, 1, 2), c_hub=0.62, c_oth=0.38),
    "R1s": dict(hubs=(0, 1, 2), c_hub=0.70, c_oth=0.50),
    "R2": dict(hubs=(7, 8, 9), c_hub=0.55, c_oth=0.25),
    # Design B ("tail-only hubs"): hub factor loading lowered to 0.35 so that each hub's
    # correlation with a non-hub (0.5*0.35 + 0.55*0.25 = 0.3125) equals the non-hub/non-hub
    # correlation (0.5^2 + 0.25^2 = 0.3125); hubs differ mainly in downside co-movement.
    "T0": dict(hubs=(0, 1, 2), c_hub=0.55, c_oth=0.25, a_hub=0.35),
    "T1s": dict(hubs=(0, 1, 2), c_hub=0.70, c_oth=0.50, a_hub=0.35),
    "T2": dict(hubs=(7, 8, 9), c_hub=0.55, c_oth=0.25, a_hub=0.35),
}
TRAIN_REGIME = {"A": "R0", "B": "T0"}
SIMDIR = OUT / "simulation"
SIMDIR.mkdir(parents=True, exist_ok=True)


def _t_unit(rng, df, size):
    return rng.standard_t(df, size) / np.sqrt(df / (df - 2))


def _g_moments(n=4_000_000, seed=99):
    rng = np.random.default_rng(seed)
    J = rng.random(n) < 0.05
    g = -(J * np.abs(rng.standard_t(3, n)))
    return g.mean(), g.std()


G_MU, G_SD = _g_moments()


def simulate(regime, n, rng, burn=500):
    p = REGIMES[regime]
    c = np.full(N, p["c_oth"])
    c[list(p["hubs"])] = p["c_hub"]
    a = np.full(N, A_LOAD)
    a[list(p["hubs"])] = p.get("a_hub", A_LOAD)
    T = n + burn
    f = _t_unit(rng, 4, T)
    J = rng.random(T) < 0.05
    g = (-(J * np.abs(rng.standard_t(3, T))) - G_MU) / G_SD
    eta = _t_unit(rng, 4, (T, N))
    eps = a[None] * f[:, None] + c[None] * g[:, None] + np.sqrt(1 - a ** 2 - c ** 2)[None] * eta
    al, be = 0.08, 0.90
    x = np.empty((T, N))
    s2 = np.ones(N)
    for t in range(T):
        x[t] = np.sqrt(s2) * eps[t]
        s2 = (1 - al - be) + al * x[t] ** 2 + be * s2
    return x[burn:]


def reference(regime, n=500_000, seed=0):
    f = SIMDIR / f"reference_{regime}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    rng = np.random.default_rng(10_000 + seed)
    x = simulate(regime, n, rng)
    seg = np.zeros(n, dtype=int)
    net = NL.estimate_network(x, seg, penalised=False)
    daily = x[: (n // 24) * 24].reshape(-1, 24, N).sum(axis=1)  # daily sums of hourly returns
    ref = {"W": net["W"], "daily": daily.astype(np.float32)}
    pickle.dump(ref, open(f, "wb"))
    return ref


def pop_es(w, daily, level=0.95):
    L = -(daily @ w)
    q = np.quantile(L, level)
    return float(L[L >= q].mean())


def run_rep(args):
    """One replication: simulate a training sample from R0, fit generators, networks."""
    rep, n, gens, R, cfg, design = args
    import gens_classic as GC
    rng = np.random.default_rng(50_000 + rep * 7 + n + (0 if design == "A" else 1_000_003))
    x = simulate(TRAIN_REGIME[design], n, rng)
    seg = np.zeros(n, dtype=int)
    s = x.std(axis=0)
    xs = x / s
    obs = NL.estimate_network(xs, seg)
    n_eff = obs["n_obs"]
    K = int(np.ceil(n_eff / (168 - NL.BURN)))
    out = {"rep": rep, "n": n, "design": design, "obs": obs["W"], "obs_unpen": NL.estimate_network(xs, seg, penalised=False)["W"],
           "gens": {}}
    for g in gens:
        t0 = time.time()
        if g == "SB":
            G = GC.StationaryBootstrap().fit(xs, seg)
        elif g == "GARCH":
            G = GC.GarchTCopula().fit(xs, seg)
        elif g == "TG":
            import gens_neural as GN
            G = __import__('audit.tailgan_v21', fromlist=['TailGAN']).TailGAN(**cfg.get("TG", {})).fit(xs, seg, seed=1)
        elif g == "DDPM":
            import gens_neural as GN
            G = GN.DDPM(**cfg.get("DDPM", {})).fit(xs, seg, seed=1)
        elif g == "TG3":
            from audit import gens_tailgan_v3 as TG3
            # simulated returns have unit hourly s.d.; Tail-GAN v3 sees them at a 1% hourly scale
            G = TG3.TailGANv3(**cfg.get("TG3", {})).fit(xs, seg, seed=1, scale=s * 0.01)
        P = G.sample(R * K, seed=rep + 1)
        if g == "SB":
            if G.L<=1:
                import hashlib
                out['gens'][g]=dict(nets=[],secs=time.time()-t0,boundary_version=BOUNDARY_VERSION,
                    estimation_status='structurally_unestimable',reason='All geometric blocks have length 1; no within-segment 24-hour history exists',
                    mean_block_length=G.L,target_rows=n_eff,attempted_networks=R,panel_paths=[K]*R,
                    original_all_paths_sha256=hashlib.sha256(P.tobytes()).hexdigest(),
                    replenishment_scheme='no_eligible_segment_possible')
                continue
            if G.L<8:
                from sb_streaming import matched_designs
                groups=matched_designs(G,R,K,n_eff,seed=rep+1)
                inputs=[(group['x'],group['segments']) for group in groups]
                panel_paths=[group['paths'] for group in groups]
                row_accounting=[{k:v for k,v in group.items() if k not in ('x','segments')} for group in groups]
                scheme='conditional_nonempty_paths_v1'
            else:
                groups = G.sample_matched(R, K, n_eff, seed=rep + 1)
                inputs = [flatten_paths(group["P"], group["segments"]) for group in groups]
                panel_paths=[len(group['P']) for group in groups]
                row_accounting=None
                scheme='scalar_path_v1'
        else:
            inputs = [flatten_paths(P[r*K:(r+1)*K]) for r in range(R)]
        nets = [NL.estimate_network(xx, ss, n_max=n_eff)["W"] for xx, ss in inputs]
        out["gens"][g] = {"nets": nets, "secs": time.time() - t0}
        if g == "SB":
            out["gens"][g]["boundary_version"] = BOUNDARY_VERSION
            out["gens"][g]["target_rows"] = n_eff
            out["gens"][g]["panel_paths"] = panel_paths
            out["gens"][g]["replenishment_scheme"] = scheme
            out["gens"][g]["mean_block_length"] = G.L
            out["gens"][g]["row_accounting"] = row_accounting
            out["gens"][g]["estimation_status"] = 'estimated'
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", default="SB,GARCH")
    ap.add_argument("--n", type=int, default=17520)
    ap.add_argument("--reps", default="0-49")
    ap.add_argument("--R", type=int, default=5)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tag", default="classic")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--design", default="A")
    a = ap.parse_args()
    for rg in REGIMES:
        reference(rg)
    lo, hi = [int(v) for v in a.reps.split("-")]
    gens = a.gens.split(",")
    cfg = eval(a.cfg)
    jobs = [(r, a.n, gens, a.R, cfg, a.design) for r in range(lo, hi + 1)]
    f = SIMDIR / f"sim_{a.design}_{a.tag}_n{a.n}_reps{lo}-{hi}.pkl"
    if any(g in ("TG", "TG3", "DDPM") for g in gens):
        res = [run_rep(j) for j in jobs]  # neural: sequential on the GPU
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.workers) as pool:
            res = pool.map(run_rep, jobs)
    pickle.dump(res, open(f, "wb"))
    print("saved", f)


if __name__ == "__main__":
    main()
