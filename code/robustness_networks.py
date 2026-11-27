"""Robustness of network preservation (uses saved generator paths; no refitting).

For each refit date and generator (seed 1):
  * tau = 0.10 and tau = 0.01 networks (observed vs aggregated synthetic);
  * 4-hour aggregation: generated hourly paths are summed to 4-hour returns (42 bars
    per path, 6-bar burn-in = 24 h) and compared with the observed 4-hour network;
  * reference bands from 20 MBB-168 panels for each variant; 5 generated panels per generator.
Negative control (observed data only): each asset's series in the fitting window is
circularly shifted by a different multiple of 672 hours (asset k by 672k); hours
within 24 h after a wrap point are dropped. Marginal and serial features are kept,
cross-asset alignment is destroyed.
Usage: python robustness_networks.py [--panel conf] [--dates ...]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import diagnostics as DG  # noqa: E402
import netlib as NL  # noqa: E402
from common import OUT, TAB, SOURCE_ROOT  # noqa: E402
from evaluate_networks import TEST_DATES, VAL_DATES  # noqa: E402
from run_refit import mbb_paths, window  # noqa: E402
from segmented_paths import flatten_paths, aggregate_paths, BOUNDARY_VERSION  # noqa: E402
from rerun_segmented_sb import corrected_groups  # noqa: E402

GENS = ["SB", "GARCH", "TG", "TG3", "DDPM"]


def to4h(P, s):
    """Hourly scaled paths (K,168,N) -> 4-hour raw log-return paths (K,42,N)."""
    K, H, N = P.shape
    return (P * s).reshape(K, H // 4, 4, N).sum(axis=2)


def job(args):
    kind, x, seg, tau, n_max, burn = args[:6]
    checkpoint = Path(args[6]) if len(args)>6 else None
    if checkpoint is not None and checkpoint.exists():
        saved=pickle.loads(checkpoint.read_bytes())
        assert saved["n_obs"]==n_max and np.isfinite(saved["W"]).all()
        return saved["W"]
    result=NL.estimate_network(x, seg, tau=tau, n_max=n_max, burn=burn)
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        tmp=checkpoint.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(result))
        tmp.replace(checkpoint)
    return result["W"]


def panel_xseg(P):
    K, H, N = P.shape
    return P.reshape(-1, N).astype(np.float64), np.repeat(np.arange(K), H)


def negative_control(x, seg):
    T, N = x.shape
    xs = np.empty_like(x)
    bad = np.zeros(T, dtype=bool)
    for k in range(N):
        o = 672 * k
        xs[:, k] = np.roll(x[:, k], o)
        if o:
            bad[o:o + 24] = True  # wrap point at row o
    sg = seg.copy()
    for k in range(N):
        sg_k = np.roll(seg, 672 * k)
        bad |= sg_k < 0
    xs[bad] = np.nan
    return xs, NL.segments_from_index(~bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="conf")
    ap.add_argument("--dates", default=",".join(TEST_DATES))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--Bband", type=int, default=20)
    ap.add_argument("--Rrob", type=int, default=5)
    a = ap.parse_args()
    budget=OUT/"logs/worker_budget.json"
    if budget.exists():
        a.workers=max(1,min(8,int(json.loads(budget.read_text()).get("secondary_workers",a.workers))))
    from multiprocessing import get_context
    pool = get_context("spawn").Pool(a.workers)
    rows, nc_rows = [], []
    for d in a.dates.split(","):
        od = OUT / "refits" / a.panel / d
        f_out = od / "robustness.pkl"
        res = pickle.load(open(f_out, "rb")) if f_out.exists() else {}
        if res.get("SB_boundary_version") != BOUNDARY_VERSION:
            res = {k:v for k,v in res.items() if not (isinstance(k,tuple) and k[0]=="SB")}
        x, seg, s, cols, _ = window(a.panel, d)
        ref = pickle.load(open(od / "reference.pkl", "rb"))
        n_eff = ref["n_eff"]
        K = ref["K"]
        r_raw = x * s
        T = (len(r_raw) // 4) * 4
        r4 = r_raw[:T].reshape(-1, 4, len(s)).sum(axis=1)  # NaN if any hour missing
        comp4 = ~np.isnan(r4).any(axis=1)
        s4 = r4[comp4].std(axis=0)
        x4 = r4 / s4
        seg4 = NL.segments_from_index(comp4)
        n4 = NL.build_design(x4, seg4, burn=6)[0].shape[0]
        jobs = {}
        if ("obs", "4h") not in res:
            jobs[("obs", "tau10")] = ("r", x, seg, 0.10, None, None)
            jobs[("obs", "tau01")] = ("r", x, seg, 0.01, None, None)
            jobs[("obs", "4h")] = ("r", x4, seg4, 0.05, None, 6)
            rng = np.random.default_rng(31)
            boots = [mbb_paths(x, seg, K, rng) for _ in range(a.Bband)]
            for b, P in enumerate(boots):
                xx, ss = panel_xseg(P)
                jobs[("MBB", f"tau10_{b}")] = ("p", xx, ss, 0.10, n_eff, None)
                jobs[("MBB", f"tau01_{b}")] = ("p", xx, ss, 0.01, n_eff, None)
                x4p, s4p = panel_xseg(to4h(P, s) / s4)
                jobs[("MBB", f"4h_{b}")] = ("p", x4p, s4p, 0.05, n4, 6)
            xn, segn = negative_control(x, seg)
            jobs[("NC", "tau05")] = ("r", xn, segn, 0.05, None, None)
            O = DG.observed_paths(x, seg)
            On = DG.observed_paths(xn, segn)
            Wp = DG.benchmark_portfolios(len(s))
            res["nc_stats"] = DG.stat_discrepancy(DG.panel_stats(On, s, Wp), DG.panel_stats(O, s, Wp))
        for g in GENS:
            fp = od / f"paths_{g}_s1.npz"
            if not fp.exists():
                fp = SOURCE_ROOT / "outputs/refits" / a.panel / d / f"paths_{g}_s1.npz"
            if not fp.exists() or (g, "4h_0") in res:
                continue
            if g == "SB":
                groups = corrected_groups(a.panel, d, four_hour_target=n4, refit_dir=fp.parent)[2]
                for r,group in enumerate(groups[:a.Rrob]):
                    xx,ss = flatten_paths(group["P"],group["segments"])
                    cp=od/"sb_robust_checkpoints"
                    jobs[(g,f"tau10_{r}")] = ("p",xx,ss,0.10,n_eff,None,cp/f"tau10_{r}.pkl")
                    jobs[(g,f"tau01_{r}")] = ("p",xx,ss,0.01,n_eff,None,cp/f"tau01_{r}.pkl")
                    P4,S4 = aggregate_paths(group["P"],group["segments"],4,scale=s/s4)
                    x4p,s4p = flatten_paths(P4,S4)
                    assert len(NL.build_design(x4p,s4p,burn=6)[-1]) >= n4
                    jobs[(g,f"4h_{r}")] = ("p",x4p,s4p,0.05,n4,6,cp/f"4h_{r}.pkl")
                continue
            PP = np.load(fp)["P"]
            R = PP.shape[0] // K
            for r in range(min(R, a.Rrob)):
                P = PP[r * K:(r + 1) * K]
                xx, ss = panel_xseg(P)
                jobs[(g, f"tau10_{r}")] = ("p", xx, ss, 0.10, n_eff, None)
                jobs[(g, f"tau01_{r}")] = ("p", xx, ss, 0.01, n_eff, None)
                x4p, s4p = panel_xseg(to4h(P, s) / s4)
                jobs[(g, f"4h_{r}")] = ("p", x4p, s4p, 0.05, n4, 6)
        if jobs:
            keys = list(jobs)
            outs = pool.map(job, [jobs[k] for k in keys])
            res.update(dict(zip(keys, outs)))
            if all(("SB",f"4h_{r}") in res for r in range(a.Rrob)):
                res["SB_boundary_version"] = BOUNDARY_VERSION
            pickle.dump(res, open(f_out, "wb"))
        ref = pickle.load(open(od / "reference.pkl", "rb"))
        Wo = ref["obs"]["W"]
        nc = DG.net_discrepancy(res[("NC", "tau05")], Wo)
        nc.update(res["nc_stats"])
        nc_rows.append(dict(date=d, **nc))
        for var in ("tau10", "tau01", "4h"):
            Wv = res[("obs", var)]
            band = [res[("MBB", f"{var}_{b}")] for b in range(a.Bband) if ("MBB", f"{var}_{b}") in res]
            # aggregated band: mean of Rrob bootstrap networks vs another one
            rng = np.random.default_rng(5)
            agg_band = []
            for _ in range(50):
                idx = rng.choice(len(band), a.Rrob + 1, replace=False)
                agg_band.append(DG.net_discrepancy(np.mean([band[i] for i in idx[:a.Rrob]], 0), band[idx[a.Rrob]]))
            agg_band = pd.DataFrame(agg_band)
            rows.append(dict(date=d, variant=var, gen=f"MBB band (mean-of-{a.Rrob} vs single)",
                             **agg_band.mean().to_dict(), fro_q95=agg_band.N_fro.quantile(0.95)))
            for g in GENS:
                nets = [res[k] for k in res if isinstance(k, tuple) and k[0] == g and k[1].startswith(var + "_")]
                if not nets:
                    continue
                Wbar = np.mean(nets, axis=0)
                rows.append(dict(date=d, variant=var, gen=g, **DG.net_discrepancy(Wbar, Wv)))
        print("done", d, flush=True)
    pool.close()
    pd.DataFrame(rows).to_csv(TAB / f"robust_variants_{a.panel}.csv", index=False)
    pd.DataFrame(nc_rows).to_csv(TAB / f"negative_control_{a.panel}.csv", index=False)


if __name__ == "__main__":
    main()
