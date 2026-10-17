"""Aggregate refit outputs: RQ1 (network preservation, uncertainty) and RQ2
(general diagnostics vs network identification).

Writes outputs/tables/rq1_*.csv, rq2_*.csv and a long-format metrics file.
Usage: python evaluate_networks.py [--panel conf] [--dates all|test|val]
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import argparse
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import diagnostics as DG  # noqa: E402
import netlib as NL  # noqa: E402
from common import REFITS, OUT, TAB  # noqa: E402

GEN_ORDER = ["SB", "GARCH", "TG", "TG3", "DDPM"]
GEN_LABEL = {
    "SB": "Stationary bootstrap",
    "GARCH": "GJR-GARCH-t + t-copula",
    "TG": "Tail-GAN",
    "DDPM": "Diffusion (DDPM)",
    "MBB": "Reference band (MBB-168)",
}
VAL_DATES = ["2021-07-01", "2021-10-01"]
TEST_DATES = [
    str(d.date()) for d in pd.date_range("2022-01-01", "2025-10-01", freq="QS")
]


# Read the reference and saved generator results for a single refit date.


def load_refit(panel, d):
    od = REFITS / panel / d
    ref = pickle.load(open(od / "reference.pkl", "rb"))
    res = {}
    for f in sorted(od.glob("results_*_s*.pkl")):
        parts = f.stem.split("_")
        if len(parts) != 3:
            continue
        r = pickle.load(open(f, "rb"))
        res[(r["gen"], r["seed"])] = r
    return ref, res


# Compare distinct bootstrap draws to describe reference estimation variability.


def band_pairs(items, fn, n_pairs=300, seed=0):
    rng = np.random.default_rng(seed)
    m = len(items)
    out = []
    for _ in range(n_pairs):
        i, j = rng.choice(m, 2, replace=False)
        out.append(fn(items[i], items[j]))
    return pd.DataFrame(out)


# Compare an average of bootstrap networks with an independent bootstrap network.


def band_aggregated(nets, R, fn, n_draw=100, seed=1):
    """Distance between a mean of R bootstrap networks and one further bootstrap network."""
    rng = np.random.default_rng(seed)
    m = len(nets)
    out = []
    for _ in range(n_draw):
        idx = rng.choice(m, R + 1, replace=False)
        Wbar = np.mean([nets[i] for i in idx[:R]], axis=0)
        out.append(fn(Wbar, nets[idx[R]]))
    return pd.DataFrame(out)


# Compare each generated network and diagnostic vector with the observed reference.


def evaluate_refit(panel, d, R=10):
    ref, res = load_refit(panel, d)
    Wo, lam_o = ref["obs"]["W"], ref["obs"]["lam"]
    liq = np.arange(len(ref["cols"]))
    rows, diag_rows, frm_rows = [], [], []
    mbbW = [n["W"] for n in ref.get("mbb_nets", [])]
    # --- reference noise bands
    bands = {}
    if mbbW:
        bp = band_pairs(mbbW, lambda a, b: DG.net_discrepancy(a, b, liq=liq))
        ba = band_aggregated(mbbW, R, lambda a, b: DG.net_discrepancy(a, b, liq=liq))
        bv = pd.DataFrame([DG.net_discrepancy(w, Wo, liq=liq) for w in mbbW])
        bs = band_pairs(ref["mbb_stats"], DG.stat_discrepancy, n_pairs=200)
        bands = {"pairs": bp, "agg": ba, "vs_obs": bv, "stats_pairs": bs}
        for nm, b in (
            ("MBB pairs (single)", bp),
            ("MBB mean-of-R vs single", ba),
            ("MBB vs observed", bv),
        ):
            row = {"date": d, "gen": "MBB", "seed": 0, "level": nm}
            row.update(b.mean().to_dict())
            row.update({f"{k}_q95": b[k].quantile(0.95) for k in ("N_fro",)})
            row.update(
                {
                    f"{k}_q05": b[k].quantile(0.05)
                    for k in ("N_spearman", "N_sign_agree")
                }
            )
            row["N_top3_share3"] = float((b["N_top3"] == 3).mean())
            rows.append(row)
    # top-3 set frequency in bootstrap
    top_obs = DG.top_k(Wo, 3, liq)
    top_mbb = [DG.top_k(w, 3, liq) for w in mbbW]
    for (g, seed), r in res.items():
        nets = [n["W"] for n in r["nets"]]
        Wbar = np.mean(nets, axis=0)
        single = pd.DataFrame(
            [DG.net_discrepancy(n["W"], Wo, n["lam"], lam_o, liq) for n in r["nets"]]
        )
        agg = DG.net_discrepancy(Wbar, Wo, liq=liq)
        base = {"date": d, "gen": g, "seed": seed}
        row = dict(base, level="single-panel mean", **single.mean().to_dict())
        row["N_top3_share3"] = float((single["N_top3"] == 3).mean())
        row["N_fro_sd"] = float(single["N_fro"].std())
        if bands:
            row["pass_fro"] = float(
                (single["N_fro"] <= bands["pairs"]["N_fro"].quantile(0.95)).mean()
            )
            row["pass_spearman"] = float(
                (
                    single["N_spearman"] >= bands["pairs"]["N_spearman"].quantile(0.05)
                ).mean()
            )
        rows.append(row)
        row = dict(base, level="aggregated (mean of R)", **agg)
        if bands:
            row["pass_fro"] = float(
                agg["N_fro"] <= bands["agg"]["N_fro"].quantile(0.95)
            )
            row["pass_spearman"] = float(
                agg["N_spearman"] >= bands["agg"]["N_spearman"].quantile(0.05)
            )
        rows.append(row)
        for lvl, key in (
            ("common-penalty single mean", "nets_common"),
            ("unpenalised single mean", "nets_unpen"),
        ):
            if r.get(key):
                Wcomp = (
                    ref["obs"]["W"] if key == "nets_common" else ref["obs_unpen"]["W"]
                )
                dd = pd.DataFrame(
                    [DG.net_discrepancy(n["W"], Wcomp, liq=liq) for n in r[key]]
                )
                rows.append(dict(base, level=lvl, **dd.mean().to_dict()))
        # general diagnostics per panel
        for k, st in enumerate(r["stats"]):
            dd = DG.stat_discrepancy(st, ref["stats_obs"])
            dd.update(base, panel=k)
            nd = DG.net_discrepancy(r["nets"][k]["W"], Wo, liq=liq)
            dd.update(nd)
            diag_rows.append(dd)
        if r.get("frm"):
            fr = [f["frm"] for f in r["frm"]]
            frm_rows.append(
                dict(
                    base,
                    frm_syn_mean=np.mean(fr),
                    frm_syn_sd=np.std(fr),
                    frm_obs=ref["frm_obs"]["frm"],
                    frm_boundary_syn=np.mean([f["boundary_share"] for f in r["frm"]]),
                )
            )
    if "frm_mbb" in ref:
        fm = [f["frm"] for f in ref["frm_mbb"]]
        frm_rows.append(
            {
                "date": d,
                "gen": "MBB",
                "seed": 0,
                "frm_syn_mean": np.mean(fm),
                "frm_syn_sd": np.std(fm),
                "frm_obs": ref["frm_obs"]["frm"],
                "frm_q025": np.quantile(fm, 0.025),
                "frm_q975": np.quantile(fm, 0.975),
            }
        )
    # MBB diagnostics vs observed and pair band
    if bands:
        for k, st in enumerate(ref["mbb_stats"][:50]):
            dd = DG.stat_discrepancy(st, ref["stats_obs"])
            dd.update({"date": d, "gen": "MBB", "seed": 0, "panel": k})
            dd.update(DG.net_discrepancy(mbbW[k], Wo, liq=liq))
            diag_rows.append(dd)
    extra = {
        "top3_obs": sorted(top_obs),
        "top3_mbb_freq": (
            pd.Series([tuple(sorted(t)) for t in top_mbb])
            .value_counts(normalize=True)
            .to_dict()
            if top_mbb
            else {}
        ),
        "bands": bands,
        "cols": ref["cols"],
        "Wo": Wo,
        "edge_sel_freq": np.mean([w != 0 for w in mbbW], axis=0) if mbbW else None,
        "edge_pos_freq": np.mean([w > 0 for w in mbbW], axis=0) if mbbW else None,
    }
    return pd.DataFrame(rows), pd.DataFrame(diag_rows), pd.DataFrame(frm_rows), extra


def seed_sensitivity(panel, d):
    _, res = load_refit(panel, d)
    rows = []
    for g in ("TG", "DDPM"):
        Ws = {
            s: np.mean([n["W"] for n in r["nets"]], axis=0)
            for (gg, s), r in res.items()
            if gg == g
        }
        for s1, s2 in combinations(sorted(Ws), 2):
            dd = DG.net_discrepancy(Ws[s1], Ws[s2])
            rows.append(dict(date=d, gen=g, seed_a=s1, seed_b=s2, **dd))
    return pd.DataFrame(rows)


# Aggregate saved refits into network-fidelity and distributional-diagnostic comparison tables.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="conf")
    ap.add_argument("--dates", default="all")
    a = ap.parse_args()
    dates = {"all": VAL_DATES + TEST_DATES, "test": TEST_DATES, "val": VAL_DATES}[
        a.dates
    ]
    R1, R2, F, S, X = [], [], [], [], {}
    for d in dates:
        if not (REFITS / a.panel / d / "reference.pkl").exists():
            continue
        r1, r2, f, ex = evaluate_refit(a.panel, d)
        R1.append(r1)
        R2.append(r2)
        F.append(f)
        S.append(seed_sensitivity(a.panel, d))
        X[d] = ex
        print("done", d)
    sfx = f"{a.panel}_{a.dates}"
    pd.concat(R1).to_csv(TAB / f"rq1_network_metrics_{sfx}.csv", index=False)
    pd.concat(R2).to_csv(TAB / f"rq2_panel_diagnostics_{sfx}.csv", index=False)
    pd.concat(F).to_csv(TAB / f"rq1_frm_{sfx}.csv", index=False)
    pd.concat(S).to_csv(TAB / f"rq1_seed_sensitivity_{sfx}.csv", index=False)
    pickle.dump(X, open(OUT / f"eval_extra_{sfx}.pkl", "wb"))


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
