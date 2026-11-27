"""Build only tables/figures whose inputs have been regenerated in this copy."""
import argparse
import make_tables_figures as M

def reprice_kraken():
    """Reprice corrected decisions without refitting unchanged historical nets."""
    import numpy as np
    import pandas as pd
    import backtest as BT
    import evaluate_allocation as EA
    from common import PROC,TAB
    from kraken_robustness import SUB
    W,_,_=EA.build_weights("conf")
    cols=list(pd.read_pickle(PROC/"close_1h_conf.pkl").columns)
    idx=[cols.index(c) for c in SUB]
    paths={}
    for src,name in (("Kraken USD","close_1h_kraken.pkl"),("Binance USDT","close_1h_conf.pkl")):
        close=pd.read_pickle(PROC/name)[SUB]
        paths[src]=np.log(close.ffill()).diff().fillna(0.0)
    rows=[]
    for name,ws in W.items():
        if "panel" in name:continue
        weights={d:w[idx]/w[idx].sum() for d,w in ws.items()}
        for src,h in paths.items():
            V,turn=BT.run(weights,h)
            rows.append(dict(strategy=name,prices=src,**BT.summary(V,turn)))
    pd.DataFrame(rows).to_csv(TAB/"kraken_allocation.csv",index=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=["primary","robust","dev","simulation"],required=True)
    a=p.parse_args()
    if a.phase=="primary":
        M.rq_tables(); M.fig_network_errors(); M.fig_diag_vs_network(); M.rq3()
    elif a.phase=="robust":M.robust_tables()
    elif a.phase=="dev":
        M.dev_tables()
        reprice_kraken()
        M.supp_tables()
    else:M.sim_outputs()

if __name__=="__main__":main()
