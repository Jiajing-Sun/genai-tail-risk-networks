"""Evaluate simulation replications against high-precision references.

For each replication and network source (historical network on the training sample,
each generator's aggregated network, and its single-panel networks):
  * network error vs the training-regime reference (stable conditions) and vs each
    post-break regime reference (transfer);
  * decision: top-3 halving weights -> population daily ES95 under each regime,
    reported in percent relative to the ES of the allocation chosen with the regime's
    true reference network (the network-informed oracle) and relative to equal weights.
Writes outputs/tables/sim_*.csv.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import backtest as BT  # noqa: E402
import diagnostics as DG  # noqa: E402
import netlib as NL  # noqa: E402
import sim_study as S  # noqa: E402
from common import TAB  # noqa: E402

POST = {"A": ["R0", "R1m", "R1s", "R2"], "B": ["T0", "T1s", "T2"]}


# Summarise simulation network recovery and expected-shortfall costs across stable and changed regimes.


def main():
    refs = {rg: S.reference(rg) for rg in S.REGIMES}
    N = S.N
    es_cache = {}

    def pes(top, rg):
        key = (tuple(sorted(top)), rg)
        if key not in es_cache:
            w = BT.target_weights(list(top), N) if top else np.full(N, 1 / N)
            es_cache[key] = S.pop_es(w, refs[rg]["daily"])
        return es_cache[key]

    rows = []
    for f in sorted(S.SIMDIR.glob("sim_*.pkl")):
        res = pickle.load(open(f, "rb"))
        for r in res:
            des, n = r["design"], r["n"]
            train = S.TRAIN_REGIME[des]
            srcs = {"HN (observed)": [r["obs"]], "HN unpenalised": [r["obs_unpen"]]}
            for g, v in r["gens"].items():
                srcs[f"{g} aggregated"] = [np.mean(v["nets"], axis=0)]
                srcs[f"{g} single"] = v["nets"]
            for src, nets in srcs.items():
                for k, W in enumerate(nets):
                    top = NL.rank_nodes(W)[:3]
                    for rg in POST[des]:
                        Wr = refs[rg]["W"]
                        d = DG.net_discrepancy(W, Wr)
                        top_true = NL.rank_nodes(Wr)[:3]
                        rows.append(
                            {
                                "file": f.name,
                                "design": des,
                                "n": n,
                                "rep": r["rep"],
                                "source": src,
                                "panel": k,
                                "eval_regime": rg,
                                "stable": rg == train,
                                "N_fro": d["N_fro"],
                                "N_spearman": d["N_spearman"],
                                "N_top3": d["N_top3"],
                                "ES_excess_vs_oracle_pct": 100
                                * (pes(top, rg) / pes(top_true, rg) - 1),
                                "ES_vs_EW_pct": 100 * (pes(top, rg) / pes([], rg) - 1),
                            }
                        )
    df = pd.DataFrame(rows)
    # replication r draws the same training sample in every file (seed depends on rep, n, design only),
    # so the historical-network rows of the neural files duplicate those of the classic files
    df = df.drop_duplicates(
        subset=["design", "n", "rep", "source", "panel", "eval_regime"]
    )
    df.to_csv(TAB / "sim_long.csv", index=False)
    agg = (
        df.groupby(["design", "n", "eval_regime", "stable", "source"])
        .agg(
            reps=("rep", "nunique"),
            N_fro=("N_fro", "mean"),
            N_fro_sd=("N_fro", "std"),
            spearman=("N_spearman", "mean"),
            top3=("N_top3", "mean"),
            top3_all3=("N_top3", lambda v: (v == 3).mean()),
            ES_excess_pct=("ES_excess_vs_oracle_pct", "mean"),
            ES_excess_pct_q90=("ES_excess_vs_oracle_pct", lambda v: v.quantile(0.9)),
            ES_vs_EW_pct=("ES_vs_EW_pct", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(TAB / "sim_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(agg.round(3).to_string())


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
