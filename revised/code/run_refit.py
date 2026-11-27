"""Run one refit date: observed reference network, moving-block bootstrap
reference band, generator fitting/sampling, synthetic networks and diagnostics.

Usage:
  python run_refit.py --date 2021-07-01 --gens SB,GARCH,TG,DDPM [--seeds 1,2,3]
Outputs: outputs/refits/<panel>/<date>/{results_*.pkl, paths_*.npz, log.txt}
Only data strictly before --date are read.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from math import ceil
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import diagnostics as DG  # noqa: E402
import netlib as NL  # noqa: E402
from common import OUT, PROC  # noqa: E402
from segmented_paths import flatten_paths, BOUNDARY_VERSION  # noqa: E402

H = 168
USABLE = H - NL.BURN


def window(panel, d, months=24, freq="1h"):
    r = pd.read_pickle(PROC / f"ret_{freq}_{panel}.pkl")
    d = pd.Timestamp(d, tz="UTC")
    start = max(r.index[0], d - pd.DateOffset(months=months))
    r = r.loc[(r.index >= start) & (r.index < d)]
    comp = r.notna().all(axis=1).values
    s = r[comp].std().values
    x = r.values / s
    x[~comp] = np.nan
    seg = NL.segments_from_index(comp)
    return x, seg, s, list(r.columns), (str(r.index[0]), str(r.index[-1]))


def paths_to_panel(P, segments=None):
    return flatten_paths(P, segments)


def net_job(args):
    kind, P, n_max, lams, penalised, tau = args
    x, seg = paths_to_panel(P) if kind == "paths" else P
    res = NL.estimate_network(x, seg, tau=tau, lams=lams, penalised=penalised, n_max=n_max)
    return {k: res[k] for k in ("W", "G", "lam", "n_obs")}


def frm_job(P):
    if isinstance(P, dict):
        return NL.frm_index(P["P"], segments=P["segments"], original_paths=P["original_paths"])
    return NL.frm_index(P)


def mbb_paths(x, seg, K, rng):
    run = np.zeros(len(seg), dtype=int)
    for t in range(len(seg) - 1, -1, -1):
        run[t] = 0 if seg[t] < 0 else (run[t + 1] + 1 if t + 1 < len(seg) and seg[t + 1] == seg[t] else 1)
    ok = np.where(run >= H)[0]
    st = rng.choice(ok, size=K, replace=True)
    return np.stack([x[s:s + H] for s in st]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--panel", default="conf")
    ap.add_argument("--gens", default="SB,GARCH")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--R", type=int, default=10)
    ap.add_argument("--B", type=int, default=100)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--skip_mbb", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--tg_cfg", default="")
    ap.add_argument("--ddpm_cfg", default="")
    a = ap.parse_args()
    od = OUT / "refits" / a.panel / a.date
    od.mkdir(parents=True, exist_ok=True)
    logf = open(od / f"log{a.tag}.txt", "a")

    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    x, seg, s, cols, span = window(a.panel, a.date)
    log(f"window {span} assets {cols}")
    from multiprocessing import get_context
    pool = get_context("spawn").Pool(a.workers)

    # ---------------- observed reference (cached)
    ref_f = od / "reference.pkl"
    if ref_f.exists():
        ref = pickle.load(open(ref_f, "rb"))
    else:
        t0 = time.time()
        obs = net_job(("rows", (x, seg), None, None, True, NL.TAU))
        obs_unpen = net_job(("rows", (x, seg), None, None, False, NL.TAU))
        n_eff = obs["n_obs"]
        O = DG.observed_paths(x, seg)
        Wp = DG.benchmark_portfolios(len(cols))
        st_o = DG.panel_stats(O, s, Wp)
        ref = dict(obs=obs, obs_unpen=obs_unpen, n_eff=n_eff, stats_obs=st_o, scale=s, cols=cols,
                   span=span, K=ceil(n_eff / USABLE), n_obs_paths=len(O))
        log(f"observed network n_eff={n_eff} FRM={obs['lam'].mean():.2e} ({time.time() - t0:.0f}s)")
        # ---------------- moving-block bootstrap reference band
        if not a.skip_mbb:
            t0 = time.time()
            rng = np.random.default_rng(20261014)
            boots = [mbb_paths(x, seg, ref["K"], rng) for _ in range(a.B)]
            nets = pool.map(net_job, [("paths", P, n_eff, None, True, NL.TAU) for P in boots])
            ref["mbb_nets"] = nets
            ref["mbb_stats"] = [DG.panel_stats(P, s, Wp) for P in boots]
            log(f"MBB B={a.B} done ({time.time() - t0:.0f}s)")
        pickle.dump(ref, open(ref_f, "wb"))
    if ref.get("frm_obs", {}).get("version") != NL.FRM_VERSION:
        t0 = time.time()
        O = DG.observed_paths(x, seg)
        ref["frm_obs"] = NL.frm_index(O)
        if "mbb_nets" in ref:
            rng = np.random.default_rng(777)
            boots = [mbb_paths(x, seg, ref["K"], rng) for _ in range(20)]
            ref["frm_mbb"] = pool.map(frm_job, boots)
        pickle.dump(ref, open(ref_f, "wb"))
        log(f"FRM observed {ref['frm_obs']['frm']:.4f} boundary {ref['frm_obs']['boundary_share']:.2f} "
            f"({time.time() - t0:.0f}s)")
    n_eff, K = ref["n_eff"], ref["K"]
    Wp = DG.benchmark_portfolios(len(cols))

    # ---------------- generators
    import gens_classic as GC
    for g in a.gens.split(","):
        for seed in [int(v) for v in a.seeds.split(",")]:
            if g in ("SB", "GARCH") and seed != 1:
                continue
            f = od / f"results_{g}_s{seed}{a.tag}.pkl"
            if f.exists():
                res = pickle.load(open(f, "rb"))
                if g == "SB" and res.get("boundary_version") != BOUNDARY_VERSION:
                    raise RuntimeError("Archived SB has no corrected restart metadata. Run rerun_segmented_sb.py in this isolated revision first.")
                if res.get("frm") and res["frm"][0].get("version") != NL.FRM_VERSION:
                    PP = np.load(od / f"paths_{g}_s{seed}{a.tag}.npz")["P"]
                    res["frm"] = pool.map(frm_job, [PP[r * K:(r + 1) * K] for r in range(a.R)])
                    pickle.dump(res, open(f, "wb"))
                    log(f"refreshed FRM for {f.name}")
                else:
                    log(f"skip {f.name}")
                continue
            t0 = time.time()
            if g == "SB":
                G = GC.StationaryBootstrap()
            elif g == "GARCH":
                G = GC.GarchTCopula()
            elif g == "TG":
                import gens_neural as GN
                G = __import__('audit.tailgan_v21', fromlist=['TailGAN']).TailGAN(**(eval(a.tg_cfg) if a.tg_cfg else {}))
            elif g == "DDPM":
                import gens_neural as GN
                G = GN.DDPM(**(eval(a.ddpm_cfg) if a.ddpm_cfg else {}))
            elif g == "TG3":
                from audit import gens_tailgan_v3 as TG3
                G = TG3.TailGANv3(**(eval(a.tg_cfg) if a.tg_cfg else {}))
            if g == "TG3":
                G.fit(x, seg, seed=seed, log=log, scale=s)
            elif g in ("TG", "DDPM"):
                G.fit(x, seg, seed=seed, log=log)
            else:
                G.fit(x, seg, seed=seed)
            t_fit = time.time() - t0
            t0 = time.time()
            P = G.sample(a.R * K, seed=1000 + seed)
            t_samp = time.time() - t0
            np.savez_compressed(od / f"paths_{g}_s{seed}{a.tag}.npz", P=P)
            panels = [P[r * K:(r + 1) * K] for r in range(a.R)]
            groups = None
            if g == "SB":
                groups = G.sample_matched(a.R, K, n_eff, seed=1000 + seed)
                for r, group in enumerate(groups):
                    assert np.array_equal(group["P"][:K], panels[r])
                    np.savez_compressed(od / f"network_paths_SB_s{seed}_p{r}{a.tag}.npz",
                                        P=group["P"], segments=group["segments"], original_paths=K)
                inputs = [("rows", flatten_paths(group["P"], group["segments"])) for group in groups]
            else:
                inputs = [("paths", Pr) for Pr in panels]
            jobs = [(kind, data, n_eff, None, True, NL.TAU) for kind, data in inputs]
            if seed == 1:
                jobs += [(kind, data, n_eff, ref["obs"]["lam"], True, NL.TAU) for kind, data in inputs]
                jobs += [(kind, data, n_eff, None, False, NL.TAU) for kind, data in inputs]
            t0 = time.time()
            frm = pool.map(frm_job, groups if groups is not None else panels)
            nets = pool.map(net_job, jobs)
            res = dict(gen=g, seed=seed, info=getattr(G, "info", {}), t_fit=t_fit, t_sample=t_samp,
                       nets=nets[:a.R], nets_common=nets[a.R:2 * a.R] if seed == 1 else None,
                       nets_unpen=nets[2 * a.R:] if seed == 1 else None,
                       stats=[DG.panel_stats(Pr, s, Wp) for Pr in panels],
                       frm=frm, t_net=time.time() - t0)
            if g == "SB":
                res["boundary_version"] = BOUNDARY_VERSION
                res["correction_note"] = "Original return diagnostics; restart-aware row-matched networks and FRM."
            pickle.dump(res, open(f, "wb"))
            log(f"{g} seed {seed}: fit {t_fit:.0f}s sample {t_samp:.0f}s nets {res['t_net']:.0f}s "
                f"info { {k: v for k, v in res['info'].items() if k != 'loss_hist'} }")
    pool.close()


if __name__ == "__main__":
    main()
