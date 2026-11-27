"""Post-review Design-B 2x2 innovation ablation: fixed fitted GJR filter.

Four matched training histories (rep0--3), five generated networks per cell.
Student-t or empirical residual marginals crossed with fitted t or empirical
rank copula. Empirical/empirical is joint filtered historical simulation.
"""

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
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'code'))
import sim_study as S
import gens_classic as GC
import netlib as NL

N=17520;R=5
CELLS=[('student','t'),('empirical','t'),('student','empirical'),('empirical','empirical')]

def training(rep):
    seed=50_000+rep*7+N+1_000_003
    x=S.simulate('T0',N,np.random.default_rng(seed))
    return x/x.std(axis=0)

def filter_fit(rep):
    f=HERE/f'ablation_filter_rep{rep}.pkl'
    if f.exists():return pickle.loads(f.read_bytes())
    x=training(rep);start=time.time()
    fit=GC.GarchTCopula().fit(x,np.zeros(N,dtype=int))
    obj=dict(fit=fit,x=x,seconds=time.time()-start)
    f.write_bytes(pickle.dumps(obj));print('filter',rep,'seconds',obj['seconds'],flush=True)
    return obj

def generate(fit, K, rep, margin, copula):
    # Separate reproducible streams keep starting states and innovations common
    # within each margin contrast. Copula contrasts use shared starts, distinct
    # predetermined latent streams; no outcome-dependent seed selection.
    seed=800000+rep
    starts=np.random.default_rng(seed).integers(0,len(fit.sig2_path),size=K)
    trng=np.random.default_rng(seed+1000);erng=np.random.default_rng(seed+2000)
    jrng=np.random.default_rng(seed+3000)
    params={k:np.array([p[k] for p in fit.params]) for k in fit.params[0]}
    residual=fit.eps_path/np.sqrt(fit.sig2_path)
    order=np.sort(residual,axis=0)
    ranks=np.column_stack([stats.rankdata(residual[:,j],method='ordinal') for j in range(10)]).astype(np.int64)
    e0=fit.eps_path[starts];s0=fit.sig2_path[starts]
    sig2=params['omega']+(params['alpha']+params['gamma']*(e0<0))*e0**2+params['beta']*s0
    paths=np.empty((K,168,10),dtype=np.float32)
    innov=np.empty_like(paths)
    for h in range(168):
        if copula=='t':
            normal=trng.standard_normal((K,10))@fit.chol.T
            chi=trng.chisquare(fit.nu_c,size=(K,1))/fit.nu_c
            u=stats.t.cdf(normal/np.sqrt(chi),df=fit.nu_c)
        else:
            source_rows=erng.integers(len(residual),size=K)
            rank_indices=ranks[source_rows]-1
            # Checkerboard extension: continuous uniform margins exactly, while
            # empirical inverse CDF still reconstructs the sampled residual row.
            u=(rank_indices+jrng.random((K,10)))/len(residual)
        if margin=='student':
            z=stats.t.ppf(np.clip(u,1e-12,1-1e-12),df=params['nu'])*np.sqrt((params['nu']-2)/params['nu'])
        else:
            # Inverse empirical CDF. Empirical+empirical reconstructs sampled
            # joint residual rows exactly (ties are value-equivalent).
            ids=rank_indices if copula=='empirical' else np.minimum((u*len(residual)).astype(int),len(residual)-1)
            z=order[ids,np.arange(10)]
        e=np.sqrt(sig2)*z
        paths[:,h]=params['mu']+e;innov[:,h]=z
        sig2=params['omega']+(params['alpha']+params['gamma']*(e<0))*e**2+params['beta']*sig2
    return paths,innov

def diagnostic_rows(rep,margin,copula,kind,generated,reference):
    rows=[]
    for q in (.01,.05,.5,.95,.99):
        a=np.quantile(generated,q,axis=0);b=np.quantile(reference,q,axis=0)
        for j in range(10):rows.append(dict(rep=rep,margin=margin,copula=copula,level=kind,
            metric='marginal_quantile',q=q,i=j,j=-1,generated=a[j],reference=b[j]))
    cg=np.corrcoef(generated.T);cr=np.corrcoef(reference.T)
    tailg=generated<np.quantile(generated,.05,axis=0);tailr=reference<np.quantile(reference,.05,axis=0)
    for i in range(10):
        for j in range(i+1,10):
            rows.append(dict(rep=rep,margin=margin,copula=copula,level=kind,metric='pearson',q=np.nan,i=i,j=j,generated=cg[i,j],reference=cr[i,j]))
            rows.append(dict(rep=rep,margin=margin,copula=copula,level=kind,metric='lower5pct_coexceedance',q=.05,i=i,j=j,
                generated=np.mean(tailg[:,i]&tailg[:,j]),reference=np.mean(tailr[:,i]&tailr[:,j])))
    return rows

def run_rep(rep,max_panels=5):
    obj=filter_fit(rep);fit,x=obj['fit'],obj['x']
    n_eff=N-NL.BURN;K=int(np.ceil(n_eff/(168-NL.BURN)))
    for margin,copula in CELLS:
        diagnostic=HERE/f'ablation_diagnostics_rep{rep}_{margin}_{copula}.csv'
        completed=[HERE/f'ablation_rep{rep}_{margin}_{copula}_panel{p}.npz' for p in range(max_panels)]
        if all(f.exists() for f in completed) and diagnostic.exists():continue
        start=time.time();paths,innov=generate(fit,R*K,rep,margin,copula)
        gen_seconds=time.time()-start
        if not diagnostic.exists():
            rows=diagnostic_rows(rep,margin,copula,'returns',paths.reshape(-1,10),x)
            rows+=diagnostic_rows(rep,margin,copula,'innovations',innov.reshape(-1,10),fit.eps_path/np.sqrt(fit.sig2_path))
            pd.DataFrame(rows).to_csv(diagnostic,index=False)
        for p in range(max_panels):
            filename=completed[p]
            if filename.exists():continue
            start=time.time()
            net=NL.estimate_network(paths[p*K:(p+1)*K].reshape(-1,10).astype(float),np.repeat(np.arange(K),168),n_max=n_eff)
            np.savez(filename,**net,rep=rep,margin=margin,copula=copula,seconds=time.time()-start,
                total_generation_seconds=gen_seconds,training_rows=N,paths=K,seed=800000+rep)
            print('network',rep,margin,copula,p,'seconds',time.time()-start,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--reps',default='0,1,2,3');parser.add_argument('--max-panels',type=int,default=5)
    a=parser.parse_args()
    for rep in map(int,a.reps.split(',')):run_rep(rep,a.max_panels)
