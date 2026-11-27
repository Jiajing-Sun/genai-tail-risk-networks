"""Summarise the paired rerun and check the recovered baseline against the archive."""

# Anonymous-package adaptation: only input locations/defaults are changed.
import os as _archive_os
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.dont_write_bytecode = True
_archive_root = next(p for p in _ArchivePath(__file__).resolve().parents
                     if (p / "code/revision_archive_paths.py").is_file())
_archive_sys.path.insert(0, str(_archive_root / "code"))
from revision_archive_paths import refits as _archive_refits, corrected_outputs as _archive_outputs, legacy_outputs as _archive_legacy, relative_source as _archive_relative
_archive_os.environ.setdefault("REFITS_DIR", str(_archive_refits()))
from rerun import HERE, ROOT, TEST_DATES
import pickle
import numpy as np
import pandas as pd
import diagnostics as dg
import netlib as nl
import backtest as bt
from evaluate_allocation import risk_matched
from run_refit import window

out=_archive_legacy()
bands=pickle.loads((out/"eval_extra_conf_all.pkl").read_bytes())
diagnostics=pd.read_csv(out/"tables/rq2_panel_diagnostics_conf_all.csv")
savedloss=pickle.loads((out/"allocation_conf.pkl").read_bytes())["losses"]
weights={name:{} for name in ("HN","submitted","corrected")}
panels, refits, counts=[],[],[]
for date in TEST_DATES:
    od=_archive_refits(original=True)/"conf"/date
    ref=pickle.loads((od/"reference.pkl").read_bytes())
    n=ref["n_eff"]
    K=ref["K"]
    wo=ref["obs"]["W"]
    ts=pd.Timestamp(date,tz="UTC")
    cols=ref["cols"]
    names=lambda w:" ".join(cols[i].replace("USDT","") for i in nl.rank_nodes(w)[:3])
    target=lambda w:bt.target_weights(nl.rank_nodes(w)[:3],len(cols))
    weights["HN"][ts]=target(wo)
    band=bands[date]["bands"]
    qf=band["pairs"].N_fro.quantile(.95)
    qs=band["pairs"].N_spearman.quantile(.05)
    qfc=band["vs_obs"].N_fro.quantile(.95)
    qsc=band["vs_obs"].N_spearman.quantile(.05)
    keys=["D_quantile","D_acf","D_acf2","D_corr","D_VaR","D_ES"]
    cut=band["stats_pairs"].quantile(.95)
    prior=pickle.loads((od/"results_SB_s1.pkl").read_bytes())["nets"]
    nets=[np.load(HERE/"networks"/f"{date}_p{i}.npz") for i in range(10)]
    assert all(int(nw["n_obs"])==n for nw in nets)
    x,seg,*_=window("conf",date)
    histseg=seg[seg>=0]
    counts.append(dict(date=date,panel=-1,gen="observed",segments=len(np.unique(histseg)),raw_complete=len(histseg),boundary_exclusions=len(histseg)-n,final_trim=0,used_rows=n,diagnostic_weeks=ref["n_obs_paths"]))
    for gen in ("GARCH","DDPM","MBB"):
        gen_nets=(ref["mbb_nets"] if gen=="MBB" else pickle.loads((od/f"results_{gen}_s1.pkl").read_bytes())["nets"])
        for j,nw in enumerate(gen_nets):
            assert nw["n_obs"]==n
            counts.append(dict(date=date,panel=j,gen=gen,segments=K,raw_complete=168*K,boundary_exclusions=24*K,final_trim=144*K-n,used_rows=n,diagnostic_weeks=K))
    for j,z in enumerate(nets):
        counts.append(dict(date=date,panel=j,gen="corrected SB",segments=int(z["segments"]),raw_complete=168*int(z["paths"]),boundary_exclusions=int(z["boundary_exclusions"]),final_trim=int(z["final_trim"]),used_rows=n,diagnostic_weeks=K,paths=int(z["paths"]),original_paths=K,short_segments=int(z["short_segments"]),valid_before_replenishment=int(z["original_rows_after_cut"])))
    for name,ws in (("submitted",prior),("corrected",nets)):
        w=np.mean([v["W"] for v in ws],axis=0)
        weights[name][ts]=target(w)
        agg=dg.net_discrepancy(w,wo)
        refits.append(dict(date=date,version=name,selected=names(w),historical=names(wo),**agg))
        for j,v in enumerate(ws):
            d=dg.net_discrepancy(v["W"],wo)
            orig=diagnostics.query("date==@date and gen=='SB' and seed==1 and panel==@j").iloc[0]
            if name=="submitted":
                assert np.isclose(d["N_fro"],orig.N_fro) and np.isclose(d["N_spearman"],orig.N_spearman)
            panels.append(dict(date=date,panel=j,version=name,network=d["N_fro"]<=qf and d["N_spearman"]>=qs,conditional_network=d["N_fro"]<=qfc and d["N_spearman"]>=qsc,conventional=all(orig[k]<=cut[k] for k in keys),energy=orig.D_energy24<=cut.D_energy24,**d))
for filename,rows in (("panel_metrics",panels),("refit_metrics",refits),("row_accounting",counts)):
    pd.DataFrame(rows).to_csv(HERE/f"{filename}.csv",index=False)
h=bt.holding_returns()
alloc=[]
for variant,ws,B in (("main",weights,2000),("riskmatched",risk_matched(weights,"conf"),1000)):
    stats,losses={},{}
    for name,schedule in ws.items():
        V,turn=bt.run(schedule,h,lag_h=1,cost_bp=0.)
        stats[name]=bt.summary(V,turn)
        losses[name]=bt.daily_losses(V)
        if name in ("HN","submitted"):
            old=savedloss[variant]["HN" if name=="HN" else "SN-SB"]
            np.testing.assert_allclose(losses[name],old,rtol=1e-10,atol=1e-12)
    paired=bt.paired_es_diff(losses,base="HN",B=B)
    for name in losses:
        delta={k+"_pp":100*paired[name][k] for k in ("diff","lo","hi")}
        alloc.append(dict(variant=variant,version=name,**stats[name],**delta))
pd.DataFrame(alloc).to_csv(HERE/"allocation.csv",index=False)
print(pd.DataFrame(refits).groupby("version")[["N_fro","N_spearman","N_top3"]].mean())
print(pd.DataFrame(panels).groupby("version")[["network","conditional_network","conventional"]].sum())
print(pd.DataFrame(alloc)[["variant","version","ES95_daily_pct","diff_pp","lo_pp","hi_pp"]])
