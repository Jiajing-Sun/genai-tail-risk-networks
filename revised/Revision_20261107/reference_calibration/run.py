"""Exploratory known-process reference-band calibration, not a general validity proof.

Two stationary Gaussian vector AR(1) processes, N=5, phi=.35. Innovation
correlations are one-factor matrices; separated and near-tie loading vectors
are frozen below. Thirty independent histories per process. Same-history MBB
panels and independent true-process panels share each history's scaling and
network estimator. 100 independently drawn MBB networks form each reference.
Networks are estimated by the project's exact GACV quantile-LASSO rule.
Both single and mean-of-ten targets are classified under paired-bootstrap and
fixed-history references. Original draws, not pair recombinations, are counted.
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
from pathlib import Path
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[v]='1'
import sys,json,time,argparse
import numpy as np
import pandas as pd
from scipy.stats import norm
from multiprocessing import get_context
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
import netlib as NL
import diagnostics as DG
from run_refit import paths_to_panel,mbb_paths

N=5; H=168; T=2040; N_EFF=T-24; K=int(np.ceil(N_EFF/144)); B=100; R=10
LOADS={'separated':np.array([.85,.72,.58,.35,.20]),
       'near_tie':np.array([.70,.65,.500,.495,.20])}

def simulate(kind,n,rng,paths=1):
    a=LOADS[kind];phi=.35;burn=200
    e=(rng.normal(size=(paths,n+burn,N))*np.sqrt(1-a*a)
       +rng.normal(size=(paths,n+burn,1))*a)*np.sqrt(1-phi*phi)
    x=np.zeros((paths,n+burn,N))
    for t in range(1,n+burn):x[:,t]=phi*x[:,t-1]+e[:,t]
    return x[:,burn:]

def fit_paths(p):
    x,s=paths_to_panel(p)
    return NL.estimate_network(x,s,n_max=N_EFF)['W']

def job(args):
    kind,rep=args;t=time.time()
    f=HERE/'histories'/f'{kind}_{rep:03d}.npz'
    if f.exists():return kind,rep,0
    rng=np.random.default_rng(2026110700+(0 if kind=='separated' else 100000)+rep)
    x=simulate(kind,T,rng)[0];scale=x.std(axis=0,ddof=1);x=x/scale
    sg=np.zeros(T,dtype=int)
    obs=NL.estimate_network(x,sg)['W']
    boots=np.stack([fit_paths(mbb_paths(x,sg,K,rng)) for _ in range(B)])
    conditional=np.stack([fit_paths(mbb_paths(x,sg,K,rng)) for _ in range(R)])
    independent=np.stack([fit_paths(simulate(kind,H,rng,paths=K)/scale) for _ in range(R)])
    np.savez_compressed(f,observed=obs,bootstrap=boots,conditional=conditional,
                        independent=independent,scale=scale)
    return kind,rep,time.time()-t

def metric(a,b):
    d=DG.net_discrepancy(a,b)
    return [d['N_fro'],d['N_spearman'],d['N_top3']]

def bands(boots,obs,count,seed):
    w=boots[:count];rng=np.random.default_rng(seed)
    paired_single=np.array([metric(w[i],w[j]) for i in range(count) for j in range(i+1,count)])
    fixed_single=np.array([metric(v,obs) for v in w])
    paired_agg=[];fixed_agg=[]
    for _ in range(500):
        idx=rng.choice(count,R+1,replace=False);a=w[idx[:R]].mean(0)
        paired_agg.append(metric(a,w[idx[-1]]));fixed_agg.append(metric(a,obs))
    out={}
    for key,arr in [('paired_single',paired_single),('fixed_single',fixed_single),
                    ('paired_aggregate',np.array(paired_agg)),('fixed_aggregate',np.array(fixed_agg))]:
        out[key]=(float(np.quantile(arr[:,0],.95)),float(np.quantile(arr[:,1],.05)))
    return out

def wilson(k,n):
    z=norm.ppf(.975);p=k/n;d=1+z*z/n
    c=(p+z*z/(2*n))/d;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h

def summarize():
    rows=[];cutoffs=[]
    for f in sorted((HERE/'histories').glob('*.npz')):
        kind,rep=f.stem.rsplit('_',1)
        with np.load(f) as d:
            obs=d['observed'];bw=d['bootstrap']
            bs=bands(bw,obs,B,int(rep)+76543)
            for count in (20,30,50,100):
                cb=bands(bw,obs,count,int(rep)+76543)
                for name,(fq,rq) in cb.items():
                    cutoffs.append(dict(process=kind,history=int(rep),B=count,band=name,fro_q95=fq,spearman_q05=rq))
            for source in ('conditional','independent'):
                ws=d[source]
                for lev,targets in [('single',ws),('aggregate',ws.mean(0,keepdims=True))]:
                    for j,w in enumerate(targets):
                        m=metric(w,obs)
                        for band in ('paired','fixed'):
                            fq,rq=bs[band+'_'+lev]
                            rows.append(dict(process=kind,history=int(rep),source=source,level=lev,
                                target=j,band=band,fro=m[0],spearman=m[1],top3=m[2],
                                within_fro=m[0]<=fq,within_rho=m[1]>=rq,
                                within_joint=(m[0]<=fq and m[1]>=rq)))
    df=pd.DataFrame(rows);df.to_csv(HERE/'classifications.csv',index=False)
    pd.DataFrame(cutoffs).to_csv(HERE/'cutoff_stability.csv',index=False)
    # Histories are the independent Monte Carlo units, never the ten panels.
    summ=[]
    for key,g in df.groupby(['process','source','level','band']):
        h=g.groupby('history').within_joint.mean();n=len(h)
        se=h.std(ddof=1)/np.sqrt(n)
        row=dict(zip(['process','source','level','band'],key));row.update(
            histories=n,panels_per_history=int(len(g)/n),within_joint_rate=h.mean(),mcse=se,
            mean_top3=g.top3.mean(),ci_normal_lo=max(0,h.mean()-1.96*se),ci_normal_hi=min(1,h.mean()+1.96*se))
        if key[2]=='aggregate':
            lo,hi=wilson(int(h.sum()),n);row.update(wilson_lo=lo,wilson_hi=hi)
        summ.append(row)
    pd.DataFrame(summ).to_csv(HERE/'summary.csv',index=False)
    print(pd.DataFrame(summ).to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=2);ap.add_argument('--reps',type=int,default=30)
    a=ap.parse_args();(HERE/'histories').mkdir(exist_ok=True)
    p=HERE/'design.json'
    if not p.exists():p.write_text(json.dumps({'date':'2026-11-07','repetitions_per_process':a.reps,
        'N':N,'T':T,'phi':.35,'loadings':{k:v.tolist() for k,v in LOADS.items()},
        'B':B,'R':R,'K':K,'n_usable':N_EFF,
        'estimator':'same GACV quantile-LASSO as manuscript, tau .05',
        'limits':'reduced five-asset stationary Gaussian design; exploratory calibration of descriptive bands; no claim of validity for ten-asset cryptocurrency histories or arbitrary non-smooth ranks; panel counts are not independent Monte Carlo histories'},indent=2))
    jobs=[(k,r) for k in LOADS for r in range(a.reps)]
    with get_context('spawn').Pool(a.workers) as pool:
        for out in pool.imap_unordered(job,jobs):print(out,flush=True)
    summarize()
if __name__=='__main__':main()
