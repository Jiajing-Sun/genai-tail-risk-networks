"""Numerically equivalent cached-rank summary; no change to simulation draws."""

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
from functools import lru_cache
import numpy as np
from scipy.stats import rankdata
import run as study

@lru_cache(None)
def correlation(a,b):
    return float(np.corrcoef(np.asarray(a),np.asarray(b))[0,1])

def metrics(a,b):
    a,b=np.broadcast_arrays(np.asarray(a),np.asarray(b))
    off=~np.eye(a.shape[-1],dtype=bool)
    fro=np.linalg.norm((a-b)[:,off],axis=1)/np.linalg.norm(b[:,off],axis=1)
    ra=rankdata(np.clip(a,0,None).sum(axis=1),axis=1)
    rb=rankdata(np.clip(b,0,None).sum(axis=1),axis=1)
    rho=np.array([correlation(tuple(x),tuple(y)) for x,y in zip(ra,rb)])
    return np.column_stack([fro,rho])

def bands(boots,obs,count,seed):
    w=boots[:count];rng=np.random.default_rng(seed)
    i,j=np.triu_indices(count,k=1)
    ps=metrics(w[i],w[j]);fs=metrics(w,obs[None])
    idx=np.stack([rng.choice(count,study.R+1,replace=False) for _ in range(500)])
    a=w[idx[:,:study.R]].mean(1)
    pa=metrics(a,w[idx[:,-1]]);fa=metrics(a,obs[None])
    return {key:(float(np.quantile(v[:,0],.95)),float(np.quantile(v[:,1],.05)))
            for key,v in [('paired_single',ps),('fixed_single',fs),
                          ('paired_aggregate',pa),('fixed_aggregate',fa)]}

if __name__=='__main__':
    f=sorted((study.HERE/'histories').glob('*.npz'))[0]
    with np.load(f) as z:
        old=study.bands(z['bootstrap'],z['observed'],20,76543)
        new=bands(z['bootstrap'],z['observed'],20,76543)
        for key in old:np.testing.assert_allclose(new[key],old[key],atol=1e-14,rtol=1e-14)
    print('Verified cached-rank cutoffs against original scalar implementation.',flush=True)
    count=len(list((study.HERE/'histories').glob('*.npz')))
    if count!=60:raise RuntimeError(f'All 60 histories required; found {count}')
    study.bands=bands
    study.summarize()
