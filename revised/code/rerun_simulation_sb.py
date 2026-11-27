"""Replace only archived simulation SB networks, retaining all other methods.

Each replication is checkpointed. Recreates its original training sample and
all original generated paths, then applies the same restart-aware row matching
as the empirical correction. No DDPM or GARCH training is repeated.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import json
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import SOURCE_ROOT, OUT
import sim_study as S
import netlib as NL
from gens_classic import StationaryBootstrap
from segmented_paths import flatten_paths, BOUNDARY_VERSION

def job(args):
    old,target=args
    if target.exists():
        saved=pickle.loads(target.read_bytes())
        assert saved['gens']['SB'].get('boundary_version')==BOUNDARY_VERSION
        assert (saved['design'],saved['n'],saved['rep'])==(old['design'],old['n'],old['rep'])
        return saved
    t0=time.monotonic()
    rep,n,design=old["rep"],old["n"],old["design"]
    rng=np.random.default_rng(50_000+rep*7+n+(0 if design=="A" else 1_000_003))
    x=S.simulate(S.TRAIN_REGIME[design],n,rng)
    xs=x/x.std(axis=0)
    seg=np.zeros(n,dtype=int)
    n_eff=n-NL.BURN
    K=int(np.ceil(n_eff/(168-NL.BURN)))
    R=len(old["gens"]["SB"]["nets"])
    G=StationaryBootstrap().fit(xs,seg)
    if G.L<=1:
        import hashlib
        original=G.sample(R*K,seed=rep+1)
        new=dict(old);new['gens']=dict(old['gens'])
        new['gens']['SB']=dict(nets=[],secs=time.monotonic()-t0,boundary_version=BOUNDARY_VERSION,
            estimation_status='structurally_unestimable',reason='All geometric blocks have length 1; no within-segment 24-hour history exists',
            mean_block_length=G.L,target_rows=n_eff,attempted_networks=R,panel_paths=[K]*R,
            original_all_paths_sha256=hashlib.sha256(original.tobytes()).hexdigest(),
            replenishment_scheme='no_eligible_segment_possible')
        temporary=target.with_suffix('.tmp');temporary.write_bytes(pickle.dumps(new));temporary.replace(target)
        return new
    if rep==0:
        original=G.sample(R*K,seed=rep+1)
        xx,ss=flatten_paths(original[:K])
        W=NL.estimate_network(xx,ss,n_max=n_eff)["W"]
        assert np.allclose(W,old["gens"]["SB"]["nets"][0],rtol=1e-6,atol=1e-7),(design,n,"original simulation reproduction failed")
    if G.L<8:
        from sb_streaming import matched_designs
        groups=matched_designs(G,R,K,n_eff,seed=rep+1)
        inputs=[(g['x'],g['segments']) for g in groups]
        paths=[g['paths'] for g in groups]
        accounting=[{k:v for k,v in g.items() if k not in ('x','segments')} for g in groups]
        scheme='conditional_nonempty_paths_v1'
    else:
        groups=G.sample_matched(R,K,n_eff,seed=rep+1)
        inputs=[flatten_paths(g['P'],g['segments']) for g in groups]
        paths=[len(g['P']) for g in groups]
        accounting=None
        scheme='scalar_path_v1'
    nets=[]
    for xx,ss in inputs:
        result=NL.estimate_network(xx,ss,n_max=n_eff)
        assert result["n_obs"]==n_eff
        nets.append(result["W"])
    new=dict(old)
    new["gens"]=dict(old["gens"])
    new["gens"]["SB"]=dict(nets=nets,secs=time.monotonic()-t0,
                            boundary_version=BOUNDARY_VERSION,
                            panel_paths=paths,target_rows=n_eff,
                            mean_block_length=G.L,replenishment_scheme=scheme,
                            row_accounting=accounting,estimation_status='estimated')
    temporary=target.with_suffix('.tmp')
    temporary.write_bytes(pickle.dumps(new))
    temporary.replace(target)
    return new

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--limit-reps",type=int,default=0)
    ap.add_argument("--file",default="sim_*classic*.pkl")
    a=ap.parse_args()
    src=SOURCE_ROOT/"outputs/simulation"
    dst=OUT/"simulation"
    dst.mkdir(parents=True,exist_ok=True)
    checkpoints=dst/"boundary_checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for f in src.glob("*.pkl"):
        if not (dst/f.name).exists():shutil.copy2(f,dst/f.name)
    for f in sorted(src.glob(a.file)):
        old=pickle.loads(f.read_bytes())
        todo=old[:a.limit_reps] if a.limit_reps else old
        results=[]
        offset=0
        while offset<len(todo):
            # Explicit local budget can be adjusted between bounded batches
            # after other reviewer analyses release CPU. Default remains two.
            budget=OUT/"logs/worker_budget.json"
            workers=a.workers
            if budget.exists():
                workers=int(json.loads(budget.read_text()).get("simulation_workers",workers))
            workers=max(1,min(workers,8))
            batch=todo[offset:offset+2*workers]
            print(json.dumps(dict(file=f.name,batch_start=offset,workers=workers)),flush=True)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for item in pool.map(job,[(r,checkpoints/f"{f.stem}_rep{r['rep']}.pkl") for r in batch]):
                    results.append(item)
                    print(json.dumps(dict(file=f.name,rep=item["rep"],seconds=item["gens"]["SB"]["secs"])),flush=True)
            offset+=len(batch)
        if len(results)==len(old):
            temporary=(dst/f.name).with_suffix('.tmp')
            temporary.write_bytes(pickle.dumps(results))
            temporary.replace(dst/f.name)

if __name__=="__main__":main()
