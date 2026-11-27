"""Frozen post-review allocation sensitivities; see allocation_map_specification.json."""
from __future__ import annotations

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
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import hashlib
import json
import pickle
import sys
import numpy as np
import pandas as pd
import analyze as A

HERE, ROOT, bt, nl = A.HERE, A.ROOT, A.bt, A.nl
NAMES = ["HN", "SN-SB", "SN-GARCH", "SN-DDPM"]

def map_rank(rank, method, n):
    if method == "half_top3":
        return bt.target_weights(rank[:3], n)
    # rank is decreasing centrality; highest centrality gets ascending rank n.
    w = np.empty(n)
    w[rank] = 1 / np.arange(n, 0, -1)
    return w/w.sum()

def main():
    specification = json.loads((HERE/"allocation_map_specification.json").read_text())
    ret = A.read_pickle("data/processed/ret_1h_conf.pkl")
    archive = A.read_pickle("outputs/allocation_conf.pkl")
    A.SOURCES.add(ROOT/"data/processed/close_1h_conf.pkl")
    hourly = bt.holding_returns("conf")
    cols = list(ret.columns); n=len(cols)
    nets, covs = {}, {}
    for d in A.DATES:
        dd=str(d.date()); directory = _archive_refits()/'conf'/dd
        ref=A.read_pickle(directory/"reference.pkl")
        original={"HN":[ref["obs"]["W"]]}
        original["SN-SB"]=[]
        for p in range(10):
            filename=ROOT/"Revision_20261102/boundary/networks"/f"{dd}_p{p}.npz"
            A.SOURCES.add(filename)
            with np.load(filename) as f:
                original["SN-SB"].append(f["W"])
        current_sb=_archive_refits()/'conf'/dd/"results_SB_s1.pkl"
        if current_sb.exists():
            current=A.read_pickle(current_sb)
            original["SN-SB"]=[v['W'] for v in current['nets']]
        for name,g in (("SN-GARCH","GARCH"),("SN-DDPM","DDPM")):
            original[name]=[v["W"] for v in A.read_pickle(directory/f"results_{g}_s1.pkl")["nets"]]
        s=ref["scale"]
        nets[d]={"standardized":original,"raw_rescaled":{name:[w*s[:,None]/s[None,:] for w in ws] for name,ws in original.items()}}
        history=ret.loc[(ret.index>=d-pd.Timedelta(hours=2160)) & (ret.index<d)].dropna()
        covs[d]=np.cov(history.to_numpy().T)
    continuous_only="--continuous-only" in sys.argv
    if continuous_only:
        summary=pd.read_csv(HERE/"allocation_map_outcomes.csv").query("map != 'continuous_inverse_score'").to_dict("records")
        targets=pd.read_csv(HERE/"allocation_map_targets.csv").query("map != 'continuous_inverse_score'").to_dict("records")
        precisions=pd.read_csv(HERE/"allocation_map_precision.csv").query("map != 'continuous_inverse_score'").to_dict("records")
        identity=pd.read_csv(HERE/"inclusion_probability_identity.csv").to_dict("records")
    else:
        summary,targets,precisions,identity=[],[],[],[]
    primary={name:{d:bt.target_weights(nl.rank_nodes(np.mean(nets[d]['standardized'][name],axis=0))[:3],n)
                   for d in A.DATES} for name in NAMES}
    for units in ("standardized","raw_rescaled"):
        methods=("continuous_inverse_score",) if continuous_only else ("half_top3","inverse_ascending_rank","continuous_inverse_score")
        for method in methods:
            aggregations=("matrix_first",) if method=="continuous_inverse_score" else ("matrix_first","mean_panel_weights","inclusion_frequency_rank")
            for aggregation in aggregations:
                schedules={name:{} for name in NAMES}
                for d in A.DATES:
                    for name in NAMES:
                        ws=nets[d][units][name]; wm=np.mean(ws,axis=0)
                        rank=nl.rank_nodes(wm)
                        ranks=[nl.rank_nodes(w) for w in ws]
                        probs=np.zeros(n)
                        for rk in ranks: probs[rk[:3]]+=1/len(ranks)
                        if method=="continuous_inverse_score":
                            scores=nl.node_scores(wm)[0]
                            weight=np.repeat(1/n,n) if scores.mean()==0 else 1/(scores+scores.mean())
                            weight=weight/weight.sum()
                        elif aggregation=="matrix_first":
                            weight=map_rank(rank,method,n)
                        elif aggregation=="mean_panel_weights":
                            weight=np.mean([map_rank(rk,method,n) for rk in ranks],axis=0)
                        else:
                            priority={int(asset):i for i,asset in enumerate(rank)}
                            inclusion_rank=np.array(sorted(range(n),key=lambda i:(-probs[i],priority[i])))
                            weight=map_rank(inclusion_rank,method,n)
                        schedules[name][d]=weight
                        if units=="standardized" and method=="half_top3" and aggregation=="matrix_first":
                            primary.setdefault(name,{})[d]=weight
                        if method=="half_top3" and aggregation=="mean_panel_weights":
                            implied=np.full(n,1/n+(.5*3/n)/(n-3))-(.5/n+(.5*3/n)/(n-3))*probs
                            error=float(np.max(np.abs(weight-implied)))
                            assert error<1e-12
                            identity.append(dict(units=units,strategy=name,refit_date=str(d.date()),max_abs_inclusion_identity_error=error))
                        target=dict(units=units,map=method,aggregation=aggregation,strategy=name,refit_date=str(d.date()))
                        target.update({"weight_"+c:float(v) for c,v in zip(cols,weight)})
                        target.update({"inclusion_"+c:float(v) for c,v in zip(cols,probs)})
                        targets.append(target)
                for variant in ("main","riskmatched"):
                    losses={}
                    metrics={}
                    for name in NAMES:
                        schedule={};scales=[]
                        for d,w in schedules[name].items():
                            base=schedules["HN"][d];cov=covs[d]
                            k=np.sqrt(base@cov@base/(w@cov@w)) if variant=="riskmatched" else 1.
                            schedule[d]=w*k;scales.append(k)
                        nav,turn=bt.run(schedule,hourly,lag_h=1,cost_bp=0.)
                        losses[name]=bt.daily_losses(nav)
                        metrics[name]=bt.summary(nav,turn)
                        changed=sum(not np.allclose(schedules[name][d],primary[name][d],atol=1e-12,rtol=0) for d in A.DATES)
                        metrics[name].update(units=units,map=method,aggregation=aggregation,variant=variant,strategy=name,
                            changed_refits_vs_primary=changed,scale_min=min(scales),scale_median=np.median(scales),scale_max=max(scales))
                        if units=="standardized" and method=="half_top3" and aggregation=="matrix_first":
                            np.testing.assert_allclose(losses[name],archive["losses"][variant][name],atol=1e-12,rtol=1e-10)
                    frame=pd.DataFrame(losses)
                    a=frame.to_numpy();e=A.es_columns(a);point=100*(e[1:]-e[0])
                    for j,name in enumerate(NAMES):
                        metrics[name]["ES_difference_vs_same_rule_HN_pp"]=100*(e[j]-e[0])
                        summary.append(metrics[name])
                    periods=(frame.index-pd.Timedelta(days=1)).tz_localize(None).to_period("Q")
                    quarters=[np.flatnonzero(periods==q) for q in periods.unique()]
                    for scheme,seed in ((("daily_stationary",20),74120),(("quarter_circular_blocks",2),74202)):
                        samples=A.draws(a,quarters,scheme,2000,seed)
                        for j,name in enumerate(NAMES[1:]):
                            low,high=np.quantile(samples[:,j],[.025,.975])
                            precisions.append(dict(units=units,map=method,aggregation=aggregation,variant=variant,strategy=name,
                                scheme=scheme[0],block_length=scheme[1],bootstrap_draws=2000,seed=seed,
                                ES_difference_pp=point[j],percentile_lo_pp=low,percentile_hi_pp=high))
                    print(units,method,aggregation,variant,"complete",flush=True)
    A.save("allocation_map_outcomes.csv",summary)
    A.save("allocation_map_targets.csv",targets)
    A.save("allocation_map_precision.csv",precisions)
    A.save("inclusion_probability_identity.csv",identity)
    sources=[dict(path=str(_archive_relative(p)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(A.SOURCES)]
    (HERE/"allocation_map_metadata.json").write_text(json.dumps(dict(specification=specification,sources=sources,
        notes=["All choices exploratory, recorded before computing these new outcomes.",
            "Use current corrected primary SB fits in Revision_20261107/reproducibility when available; verified all160 matrices bitwise identical to November2 boundary matrices in corrected_SB_current_verification.csv.",
            "Risk matching uses the HN target under the same unit convention and map; targets differ across map/unit comparisons.",
            "Raw coefficients are a unit conversion of archived fitted coefficients, not separately retuned raw-unit LASSO estimates.",
            "Lower centrality ranks receive more weight under inverse ascending rank; it is a diagnostic allocation rule, not an optimum or a causal hedge.",
            "Conditional intervals exclude new history and model training uncertainty.",
            "Mean-panel half-top3 equals the smooth inclusion-probability rule exactly; inclusion-frequency rank is a distinct hard top3 rule."]),indent=2)+"\n")

if __name__=="__main__":main()
