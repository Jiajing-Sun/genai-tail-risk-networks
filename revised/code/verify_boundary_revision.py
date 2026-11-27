"""Final numerical checks for the completed boundary propagation only."""
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT, SOURCE_ROOT, OUT, REFITS, TAB
from evaluate_networks import TEST_DATES, VAL_DATES
from segmented_paths import BOUNDARY_VERSION, usable_rows, segment_lengths
from netlib import rank_nodes
from rerun_segmented_sb import corrected_groups

def main():
    checks=[]
    decisions=[]
    accounting=[]
    frm_path_counts=Counter()
    for panel,dates in (("conf",VAL_DATES+TEST_DATES),("dev",TEST_DATES)):
        for d in dates:
            od=REFITS/panel/d
            ref=pickle.loads((od/"reference.pkl").read_bytes())
            r=pickle.loads((od/"results_SB_s1.pkl").read_bytes())
            old=pickle.loads((SOURCE_ROOT/"outputs/refits"/panel/d/"results_SB_s1.pkl").read_bytes())
            assert r.get("boundary_version")==BOUNDARY_VERSION,(panel,d,"uncorrected")
            groups=corrected_groups(panel,d)[2]
            for index,group in enumerate(groups):
                P,S=group["P"],group["segments"]
                lengths=segment_lengths(P,S)
                valid=usable_rows(P,S)
                checkpoint=pickle.loads((od/f"corrected_SB_panel_{index}.pkl").read_bytes())
                assert checkpoint["usable_rows"]==valid
                assert checkpoint["paths"]==len(P)
                accounting.append(dict(universe=panel,date=d,panel_index=index,
                                       observed_target=ref["n_eff"],original_paths=group["original_paths"],
                                       original_eligible_rows=group["initial_usable_rows"],paths=len(P),
                                       segments=len(lengths),short_segments=int((lengths<=24).sum()),
                                       raw_rows=len(P)*168,boundary_exclusions=len(P)*168-valid,
                                       eligible_rows=valid,final_trim=valid-ref["n_eff"],used_rows=ref["n_eff"]))
            for key in ("nets","nets_common","nets_unpen"):
                assert len(r[key])==10
                assert all(int(n["n_obs"])==ref["n_eff"] and np.isfinite(n["W"]).all() for n in r[key])
            assert all(np.all(f["n_obs"]==288) and f["boundary_version"]==1 for f in r["frm"])
            for f in r['frm']:frm_path_counts.update(map(int,f['path_counts']))
            if panel=="conf" and d in TEST_DATES:
                for k,n in enumerate(r["nets"]):
                    z=np.load(SOURCE_ROOT/"Revision_20261102/boundary/networks"/f"{d}_p{k}.npz")
                    assert np.array_equal(z["W"],n["W"]),(d,k,"primary changed from verified Nov2")
                    group=groups[k]
                    P,S=group["P"],group["segments"]
                    valid=usable_rows(P,S)
                    assert int(z["paths"])==len(P)
                    assert int(z["segments"])==len(segment_lengths(P,S))
                    assert int(z["original_rows_after_cut"])==group["initial_usable_rows"]
                    assert int(z["boundary_exclusions"])==P.shape[0]*P.shape[1]-valid
                    assert int(z["final_trim"])==valid-ref["n_eff"]
            oldtop=sorted(rank_nodes(np.mean([n["W"] for n in old["nets"]],axis=0))[:3])
            newtop=sorted(rank_nodes(np.mean([n["W"] for n in r["nets"]],axis=0))[:3])
            decisions.append(dict(panel=panel,date=d,old_top3=oldtop,new_top3=newtop,changed=oldtop!=newtop))
            checks.append(dict(panel=panel,date=d,panels=10,target_rows=ref["n_eff"],
                               frm_rows=288,frm_subwindows=sum(len(f["n_obs"]) for f in r["frm"])))
    for d in TEST_DATES:
        r=pickle.loads((REFITS/"conf"/d/"robustness.pkl").read_bytes())
        assert r.get("SB_boundary_version")==1
        for var in ("tau10","tau01","4h"):
            for k in range(5):
                W=r[("SB",f"{var}_{k}")]
                saved=pickle.loads((REFITS/"conf"/d/"sb_robust_checkpoints"/f"{var}_{k}.pkl").read_bytes())
                assert np.isfinite(W).all() and np.array_equal(W,saved['W'])
                if var != '4h':
                    ref=pickle.loads((REFITS/"conf"/d/"reference.pkl").read_bytes())
                    assert saved['n_obs']==ref['n_eff']
                else:
                    from run_refit import window
                    from netlib import build_design, segments_from_index
                    x,seg,scale,_,_=window('conf',d)
                    raw=x*scale
                    raw=raw[:len(raw)//4*4].reshape(-1,4,len(scale)).sum(axis=1)
                    complete=~np.isnan(raw).any(axis=1)
                    assert saved['n_obs']==len(build_design(raw,segments_from_index(complete),burn=6)[-1])
    sim_rows=0
    sim_failures=[];sim_estimated=0;streamed=0;simulation_accounting=[]
    for f in (OUT/"simulation").glob("sim_*classic*.pkl"):
        rows=pickle.loads(f.read_bytes())
        assert len(rows)==50
        for r in rows:
            sb=r["gens"]["SB"]
            assert sb["boundary_version"]==1 and sb["target_rows"]==r["n"]-24
            if sb.get('estimation_status')=='structurally_unestimable':
                assert (r['design'],r['n'],r['rep'])==('B',8760,30)
                assert sb['mean_block_length']==1 and sb['nets']==[] and sb['attempted_networks']==5
                sim_failures.append(dict(design=r['design'],n=r['n'],rep=r['rep'],reason=sb['reason']))
                continue
            assert len(sb["nets"])==5 and all(np.isfinite(w).all() for w in sb["nets"])
            sim_estimated+=1
            if sb.get('replenishment_scheme')=='conditional_nonempty_paths_v1':
                streamed+=1
                for panel_index,a in enumerate(sb['row_accounting']):
                    assert a['eligible_rows']>=a['target_rows']==r['n']-24
                    assert a['paths']==a['original_paths']+a['empty_paths_skipped']+a['positive_paths_drawn']
                    assert a['positive_path_probability']>0
                    simulation_accounting.append(dict(design=r['design'],n=r['n'],rep=r['rep'],
                        panel_index=panel_index,mean_block_length=sb['mean_block_length'],**a))
        sim_rows+=len(rows)
    assert sim_rows==200
    assert sim_estimated==199 and len(sim_failures)==1
    assert sum(frm_path_counts.values())==6800
    primary_unchanged=all(not r["changed"] for r in decisions if r["panel"]=="conf" and r["date"] in TEST_DATES)
    assert primary_unchanged
    report=dict(status="passed",empirical_checks=checks,aggregate_decisions=decisions,
                simulation_replications=sim_rows,simulation_sb_networks=sim_estimated*5,
                simulation_replications_processed=sim_rows,simulation_replications_estimable=sim_estimated,
                simulation_replications_failed=len(sim_failures),failure_records=sim_failures,
                simulation_estimable_replications=sim_estimated,simulation_structural_failures=sim_failures,
                simulation_conditional_sampler_replications=streamed,
                empirical_sb_panels=len(accounting),empirical_network_estimates_checked=3*len(accounting),
                frm_subwindows=sum(frm_path_counts.values()),frm_target_rows=288,frm_path_counts=dict(frm_path_counts),
                secondary_sb_networks=16*3*5,
                primary_test_selections_unchanged=primary_unchanged)
    (OUT/"boundary_verification.json").write_text(json.dumps(report,indent=2))
    changes=[]
    for f in (ROOT/"code").glob("*.py"):
        original=SOURCE_ROOT/"code"/f.name
        if not original.exists() or original.read_bytes()!=f.read_bytes():
            changes.append(dict(file=str(f.relative_to(ROOT)),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                                original_sha256=hashlib.sha256(original.read_bytes()).hexdigest() if original.exists() else None))
    (ROOT/"code_change_manifest.json").write_text(json.dumps(changes,indent=2))
    pd.DataFrame(decisions).to_csv(TAB/"boundary_aggregate_selection_changes.csv",index=False)
    pd.DataFrame(accounting).to_csv(TAB/"boundary_row_accounting_all.csv",index=False)
    pd.DataFrame(simulation_accounting).to_csv(TAB/'simulation_shortblock_row_accounting.csv',index=False)
    print(json.dumps({k:v for k,v in report.items() if k not in ("empirical_checks","aggregate_decisions")},indent=2))

if __name__=="__main__":main()
