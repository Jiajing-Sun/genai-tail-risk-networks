"""Migrate archived SB results into the isolated revision; no neural training.

The original return scenarios still supply the conventional diagnostics.
Network/FRM fits use restart-aware, row-matched panels. Originals are read only.
Use --limit-panels 1 for a bounded timing check, then omit it for full refits.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import json
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from common import SOURCE_ROOT, OUT, REFITS
import netlib as NL
from gens_classic import StationaryBootstrap, valid_runs
from run_refit import window
from segmented_paths import flatten_paths, usable_rows, segment_lengths, BOUNDARY_VERSION

def stage_archive(panel, dates):
    for d in dates:
        src = SOURCE_ROOT / "outputs/refits" / panel / d
        dest = REFITS / panel / d
        dest.mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.pkl"):
            if not (dest/f.name).exists():
                shutil.copy2(f, dest/f.name)

def panel_job(args):
    group, n, lams, cached_main, path = args
    start = time.monotonic()
    P, S = group["P"], group["segments"]
    x, seg = flatten_paths(P, S)
    keep = NL.build_design(x, seg)[-1]
    assert len(keep) == usable_rows(P, S) >= n
    assert np.all(seg[keep] == seg[keep-NL.BURN])
    if cached_main and Path(cached_main).exists():
        with np.load(cached_main) as z:
            net = {k:z[k] for k in ("W", "G", "lam", "n_obs")}
            assert int(z["target"]) == n and int(z["paths"]) == len(P)
            assert int(z["segments"]) == len(segment_lengths(P,S))
            assert int(z["original_rows_after_cut"]) == group["initial_usable_rows"]
            assert int(z["boundary_exclusions"]) == len(x)-len(keep)
            assert int(z["final_trim"]) == len(keep)-n
    else:
        net = NL.estimate_network(x, seg, n_max=n)
    common = NL.estimate_network(x, seg, n_max=n, lams=lams)
    unpen = NL.estimate_network(x, seg, n_max=n, penalised=False)
    frm = NL.frm_index(P, segments=S, original_paths=group["original_paths"])
    assert np.all(frm["n_obs"] == 288)
    res = dict(net=net, common=common, unpen=unpen, frm=frm,
               elapsed_seconds=time.monotonic()-start,
               original_paths=group["original_paths"], paths=len(P),
               initial_usable_rows=group["initial_usable_rows"],
               usable_rows=len(keep), final_trim=len(keep)-n,
               boundary_version=BOUNDARY_VERSION)
    with open(path,"wb") as f: pickle.dump(res,f)
    return res

def corrected_groups(panel, d, four_hour_target=None, *, refit_dir=None):
    source = refit_dir if refit_dir is not None else SOURCE_ROOT / "outputs/refits" / panel / d
    ref = pickle.loads((source/"reference.pkl").read_bytes())
    old = pickle.loads((source/"results_SB_s1.pkl").read_bytes())
    x,seg,*_ = window(panel,d)
    G=StationaryBootstrap()
    G.x,G.seg,G.run=x,seg,valid_runs(seg)
    G.ok=np.flatnonzero(G.run>0)
    G.L=old["info"]["mean_block_length_h"]
    K,R=ref["K"],len(old["nets"])
    original=G.sample(R*K,seed=1001)
    archived=np.load(source/"paths_SB_s1.npz")["P"]
    assert np.array_equal(original,archived),(panel,d,"original paths mismatch")
    groups=G.sample_matched(R,K,ref["n_eff"],seed=1001,four_hour_target=four_hour_target)
    assert all(np.array_equal(g["P"][:K],archived[r*K:(r+1)*K]) for r,g in enumerate(groups))
    return ref,old,groups

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--panel",default="conf")
    ap.add_argument("--dates",default="2022-01-01")
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--limit-panels",type=int,default=0)
    a=ap.parse_args()
    budget=OUT/"logs/worker_budget.json"
    if budget.exists():
        a.workers=max(1,min(8,int(json.loads(budget.read_text()).get("empirical_workers",a.workers))))
    dates=a.dates.split(",")
    stage_archive(a.panel,dates)
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for d in dates:
            ref,old,groups=corrected_groups(a.panel,d)
            od=REFITS/a.panel/d
            jobs=[]
            full=[]
            for r,g in enumerate(groups):
                if a.limit_panels and r>=a.limit_panels: break
                target=od/f"corrected_SB_panel_{r}.pkl"
                if target.exists():
                    full.append(pickle.loads(target.read_bytes()))
                    continue
                cached=(SOURCE_ROOT/"Revision_20261102/boundary/networks"/f"{d}_p{r}.npz") if a.panel=="conf" else None
                jobs.append((g,ref["n_eff"],ref["obs"]["lam"],cached,target))
            for result in pool.map(panel_job,jobs):
                full.append(result)
            # Reload by panel number to preserve original panel order on resume.
            results=[pickle.loads((od/f"corrected_SB_panel_{r}.pkl").read_bytes()) for r in range(len(full))]
            for r,result in enumerate(results):
                rows.append(dict(panel=a.panel,date=d,index=r,**{k:v for k,v in result.items() if k not in ("net","common","unpen","frm")}))
            if len(results)==len(groups):
                new=dict(old)
                new.update(nets=[r["net"] for r in results],nets_common=[r["common"] for r in results],
                           nets_unpen=[r["unpen"] for r in results],frm=[r["frm"] for r in results],
                           boundary_version=BOUNDARY_VERSION,
                           correction_note="Original return diagnostics; restart-aware row-matched networks and FRM. FRM starts retained; append subsequent paths to 288 eligible rows.")
                (od/"results_SB_s1.pkl").write_bytes(pickle.dumps(new))
            print(json.dumps(dict(date=d,panel=a.panel,completed=len(results),total=len(groups),
                                  mean_worker_seconds=float(np.mean([r["elapsed_seconds"] for r in results])))),flush=True)
    log=OUT/"logs"/f"boundary_timings_{a.panel}_{dates[0]}_{dates[-1]}.json"
    log.write_text(json.dumps(rows,indent=2))

if __name__=="__main__":main()
