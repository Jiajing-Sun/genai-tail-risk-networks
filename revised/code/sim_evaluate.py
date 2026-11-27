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
    failures=[]
    for f in sorted(S.SIMDIR.glob("sim_*.pkl")):
        res = pickle.load(open(f, "rb"))
        for r in res:
            des, n = r["design"], r["n"]
            train = S.TRAIN_REGIME[des]
            srcs = {"HN (observed)": [r["obs"]], "HN unpenalised": [r["obs_unpen"]]}
            for g, v in r["gens"].items():
                if not v['nets']:
                    assert g=='SB' and v.get('estimation_status')=='structurally_unestimable'
                    failures.append(dict(design=des,n=n,rep=r['rep'],generator=g,
                                         mean_block_length=v['mean_block_length'],reason=v['reason']))
                    for src,panels in ((f'{g} aggregated',1),(f'{g} single',v['attempted_networks'])):
                        for k in range(panels):
                            for rg in POST[des]:
                                rows.append(dict(file=f.name,design=des,n=n,rep=r['rep'],source=src,panel=k,
                                    eval_regime=rg,stable=rg==train,estimation_status='structurally_unestimable',
                                    N_fro=np.nan,N_spearman=np.nan,N_top3=np.nan,
                                    ES_excess_vs_oracle_pct=np.nan,ES_vs_EW_pct=np.nan))
                    continue
                srcs[f"{g} aggregated"] = [np.mean(v["nets"], axis=0)]
                srcs[f"{g} single"] = v["nets"]
            for src, nets in srcs.items():
                for k, W in enumerate(nets):
                    top = NL.rank_nodes(W)[:3]
                    for rg in POST[des]:
                        Wr = refs[rg]["W"]
                        d = DG.net_discrepancy(W, Wr)
                        top_true = NL.rank_nodes(Wr)[:3]
                        rows.append({"file": f.name, "design": des, "n": n, "rep": r["rep"], "source": src,
                                     "panel": k, "eval_regime": rg, "stable": rg == train,"estimation_status":"estimated",
                                     "N_fro": d["N_fro"], "N_spearman": d["N_spearman"], "N_top3": d["N_top3"],
                                     "ES_excess_vs_oracle_pct": 100 * (pes(top, rg) / pes(top_true, rg) - 1),
                                     "ES_vs_EW_pct": 100 * (pes(top, rg) / pes([], rg) - 1)})
    df = pd.DataFrame(rows)
    # replication r draws the same training sample in every file (seed depends on rep, n, design only),
    # so the historical-network rows of the neural files duplicate those of the classic files
    df = df.drop_duplicates(subset=["design", "n", "rep", "source", "panel", "eval_regime"])
    df.to_csv(TAB / "sim_long.csv", index=False)
    pd.DataFrame(failures).to_csv(TAB/'sim_structural_failures.csv',index=False)
    agg = (df.groupby(["design", "n", "eval_regime", "stable", "source"])
           .agg(reps=("rep", "nunique"), N_fro=("N_fro", "mean"), N_fro_sd=("N_fro", "std"),
                spearman=("N_spearman", "mean"), top3=("N_top3", "mean"),
                top3_all3=("N_top3", lambda v: (v == 3).mean()),
                ES_excess_pct=("ES_excess_vs_oracle_pct", "mean"),
                ES_excess_pct_q90=("ES_excess_vs_oracle_pct", lambda v: v.quantile(0.9)),
                ES_vs_EW_pct=("ES_vs_EW_pct", "mean"))
           .reset_index())
    groupkeys=['design','n','eval_regime','stable','source']
    failure_counts=(df[df.estimation_status=='structurally_unestimable'].groupby(groupkeys)['rep']
                    .nunique().rename('structurally_unestimable_reps').reset_index())
    agg=agg.merge(failure_counts,on=groupkeys,how='left')
    agg['structurally_unestimable_reps']=agg.structurally_unestimable_reps.fillna(0).astype(int)
    agg['estimable_reps']=agg.reps-agg.structurally_unestimable_reps
    assessments=(df.groupby(groupkeys).agg(network_assessments_planned=('N_fro','size'),
                                          network_assessments_estimable=('N_fro','count')).reset_index())
    agg=agg.merge(assessments,on=groupkeys,how='left')
    agg['recovery_denominator']=agg.network_assessments_planned
    agg['network_and_ES_denominator']=agg.network_assessments_estimable
    agg['recovery_rule']='Structural failures count as non-recovery; network/ES averages condition on estimability'
    agg.to_csv(TAB / "sim_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
