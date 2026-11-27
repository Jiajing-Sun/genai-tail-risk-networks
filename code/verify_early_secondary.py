"""Replay early corrected robustness fits that predate per-fit metadata files."""
import os
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import OUT,REFITS
from evaluate_networks import TEST_DATES
from run_refit import window
from rerun_segmented_sb import corrected_groups
from segmented_paths import aggregate_paths,flatten_paths
import netlib as NL
from robustness_networks import job

def main():
    tasks=[];expected=[]
    for d in TEST_DATES:
        od=REFITS/'conf'/d;cp=od/'sb_robust_checkpoints'
        missing=[(v,k) for v in ('tau10','tau01','4h') for k in range(5) if not (cp/f'{v}_{k}.pkl').exists()]
        if not missing:continue
        stored=pickle.loads((od/'robustness.pkl').read_bytes())
        ref=pickle.loads((od/'reference.pkl').read_bytes())
        x,seg,scale,_,_=window('conf',d)
        raw=x*scale;raw=raw[:len(raw)//4*4].reshape(-1,4,len(scale)).sum(axis=1)
        complete=~np.isnan(raw).any(axis=1);scale4=raw[complete].std(axis=0)
        n4=len(NL.build_design(raw/scale4,NL.segments_from_index(complete),burn=6)[-1])
        groups=corrected_groups('conf',d,four_hour_target=n4)[2]
        for variant,k in missing:
            group=groups[k]
            if variant=='4h':
                P,S=aggregate_paths(group['P'],group['segments'],4,scale=scale/scale4)
                xx,ss=flatten_paths(P,S);tau=.05;target=n4;burn=6
            else:
                xx,ss=flatten_paths(group['P'],group['segments'])
                tau=.10 if variant=='tau10' else .01;target=ref['n_eff'];burn=None
            tasks.append(('p',xx,ss,tau,target,burn,cp/f'{variant}_{k}.pkl'))
            expected.append((d,variant,k,stored['SB',f'{variant}_{k}']))
    checks=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for W,(d,v,k,old) in zip(pool.map(job,tasks),expected):
            delta=float(np.max(np.abs(W-old)))
            checks.append(dict(date=d,variant=v,panel=k,exact_equal=bool(np.array_equal(W,old)),max_abs_difference=delta))
            assert np.array_equal(W,old),(d,v,k,delta)
    report=dict(status='passed',fits_replayed=len(checks),checks=checks)
    (OUT/'early_secondary_replay.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(status=report['status'],fits_replayed=len(checks))))

if __name__=='__main__':main()
