"""Known-process finite-sample sensitivity of energy distance, post-review.

Ten assets, 100 independent 168-hour paths, 600 selected anchors. A rare negative
common innovation affects assets 1--3. Its covariance contribution is subtracted
from the Gaussian innovation covariance, keeping the unconditional covariance
fixed. Marginals are NOT held fixed; achieved quantile, correlation and copula
lower-tail co-exceedance discrepancies are reported. This is a sensitivity study
of specified alternatives, not evidence of general power or of bootstrap validity.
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
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,time,argparse
import numpy as np
import pandas as pd
from scipy.stats import norm
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from diagnostics import energy_distance

N=10;K=100;H=168;PHI=.2;P=.02;ANCHORS=600
SIGMA=.3*np.ones((N,N))+.7*np.eye(N)
C=np.array([1.,1.,1.,0.,0.,0.,0.,0.,0.,0.])
AMPLITUDES=(0.,2.,3.5)
CHOL={a:np.linalg.cholesky(SIGMA-a*a*P*(1-P)*np.outer(C,C)) for a in AMPLITUDES}

def paths(a,seed):
    rng=np.random.default_rng(seed);burn=200
    e=rng.normal(size=(K,H+burn,N))@CHOL[a].T
    j=rng.random((K,H+burn,1))<P
    e=(e-a*(j-P)*C)*np.sqrt(1-PHI*PHI)
    x=np.zeros_like(e)
    for t in range(1,H+burn):x[:,t]=PHI*x[:,t-1]+e[:,t]
    return x[:,burn:]

def features(x,anchors):
    p=anchors//(H-24);t=24+anchors%(H-24)
    block=np.stack([x[p,t-24+k] for k in range(25)],axis=1)
    cur=block[:,-1];lag=block[:,-2]
    m=block[:,:24].mean(axis=2)
    v=np.sqrt(np.mean(m*m,axis=1))
    # One actual asset equation: y_i, other current assets, own lag, lagged
    # equal-weight market and lagged24h RMS; dimension13, target asset1.
    inp=np.column_stack([cur,lag[:,0],lag.mean(axis=1),v])
    return {'block24':block[:,1:].reshape(ANCHORS,-1),
            'block25':block.reshape(ANCHORS,-1),'regression13':inp}

def comparisons(x,y,anchors,scales):
    fx,fy=features(x,anchors),features(y,anchors)
    out={}
    for name in fx:
        out[name+'_asset_scaled']=energy_distance(fx[name],fy[name],max_n=ANCHORS)
        out[name+'_coordinate_sd']=energy_distance(fx[name]/scales[name],fy[name]/scales[name],max_n=ANCHORS)
    return out

def summaries(x):
    u=x.reshape(-1,N);q=np.quantile(u,.05,axis=0)
    hit=u<q;co=hit.T.astype(float)@hit.astype(float)/len(u)
    return {'q01_first3':np.quantile(u[:,:3],.01,axis=0).mean(),
            'q05_first3':q[:3].mean(),
            'corr_first3':np.corrcoef(u[:,:3].T)[np.triu_indices(3,1)].mean(),
            'lower_coexceed_first3':co[:3,:3][np.triu_indices(3,1)].mean()}

def wilson(p,n):
    z=norm.ppf(.975);den=1+z*z/n
    c=(p+z*z/(2*n))/den;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return c-h,c+h

def main():
    global HERE
    ap=argparse.ArgumentParser()
    ap.add_argument('--geometry',choices=['overlapping','nonoverlap'],default='overlapping')
    args=ap.parse_args()
    if args.geometry=='nonoverlap':HERE=HERE/'nonoverlap'
    HERE.mkdir(exist_ok=True)
    f=HERE/'design.json'
    design={'date':'2026-11-07','assets':N,'paths':K,'hours':H,'anchors':ANCHORS,
        'calibration_pairs':200,'independent_evaluation_pairs_per_amplitude':100,
        'AR_coefficient':PHI,'shock_probability':P,'shock_amplitudes':AMPLITUDES,
        'geometry':args.geometry,
        'dimensions':[240,250,13],'normalizations':['asset scale (unit population SD)','independent-training coordinate SD'],
        'limits':'known-process cutoff; calibration/evaluation randomness separate; fixed covariance in population; not fixed marginal laws; no proof of calibrated cryptocurrency descriptive bands; no within-study multiple-test rejection claim'}
    if not f.exists():f.write_text(json.dumps(design,indent=2))
    if args.geometry=='nonoverlap':
        # Six legal daily blocks per weekly path; first24h block omitted so
        # every25h comparison and regression input has its required history.
        # The24h blocks do not overlap,25h blocks share one boundary hour.
        anchor=np.array([p*(H-24)+(t-24) for p in range(K) for t in (47,71,95,119,143,167)])
    else:
        anchor=np.random.default_rng(207110).choice(K*(H-24),ANCHORS,replace=False)
    train=features(paths(0.,207111),anchor)
    scales={k:np.maximum(v.std(axis=0,ddof=1),1e-10) for k,v in train.items()}
    cutf=HERE/'null_calibration_draws.csv'
    if not cutf.exists():
        cal=[]
        for r in range(200):
            d=comparisons(paths(0.,300000+r*2),paths(0.,300001+r*2),anchor,scales)
            cal.append(dict(rep=r,**d))
            if r%20==19:print('null calibration',r+1,flush=True)
        pd.DataFrame(cal).to_csv(cutf,index=False)
    cdf=pd.read_csv(cutf);cut=cdf.drop(columns='rep').quantile(.95).to_dict()
    rows=[];ach=[]
    for a in AMPLITUDES:
        af=HERE/f'evaluation_a{int(a)}.csv';sf=HERE/f'achieved_a{int(a)}.csv'
        if af.exists() and sf.exists():
            rows.extend(pd.read_csv(af).to_dict('records'));ach.extend(pd.read_csv(sf).to_dict('records'));continue
        ar=[];asr=[]
        for r in range(100):
            x=paths(0.,500000+r*2);y=paths(a,500001+r*2)
            vals=comparisons(x,y,anchor,scales)
            ar.append(dict(amplitude=a,rep=r,**vals))
            sx,sy=summaries(x),summaries(y)
            asr.append(dict(amplitude=a,rep=r,**{k+'_difference':sy[k]-sx[k] for k in sx},**{k+'_alternative':sy[k] for k in sy}))
            if r%20==19:print('evaluation',a,r+1,flush=True)
        pd.DataFrame(ar).to_csv(af,index=False);pd.DataFrame(asr).to_csv(sf,index=False)
        rows.extend(ar);ach.extend(asr)
    df=pd.DataFrame(rows);out=[]
    for a,g in df.groupby('amplitude'):
        for k,threshold in cut.items():
            p=float((g[k]>threshold).mean());lo,hi=wilson(p,len(g))
            out.append(dict(amplitude=a,metric=k,cutoff=threshold,exceedance_rate=p,
                replications=len(g),wilson_lo=lo,wilson_hi=hi,mean_distance=g[k].mean()))
    pd.DataFrame(out).to_csv(HERE/'sensitivity_summary.csv',index=False)
    pd.DataFrame(ach).groupby('amplitude').mean(numeric_only=True).drop(columns='rep').to_csv(HERE/'achieved_discrepancies.csv')
    print(pd.DataFrame(out).to_string(index=False),flush=True)

if __name__=='__main__':main()
