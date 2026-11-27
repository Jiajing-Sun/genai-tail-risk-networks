"""Checkpoint-preserving parallel network phase; original run.py performs reduction."""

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
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
from multiprocessing import get_context
import time,pickle,argparse
import numpy as np
import run as fhs

def worker(d):
    ix=fhs.TEST_DATES.index(d);od=fhs.HERE/d;od.mkdir(exist_ok=True);t=time.time()
    ref,_=fhs.load_refit('conf',d);x,seg,scale,cols,_=fhs.window('conf',d)
    ff=od/'fitted_filter.pkl'
    if ff.exists():fit=pickle.load(open(ff,'rb'))
    else:
        fit=fhs.GC.GarchTCopula().fit(x,seg);ff.write_bytes(pickle.dumps(fit))
    K=ref['K'];R=10;n_eff=ref['n_eff'];pf=od/'paths.npz'
    if pf.exists():
        with np.load(pf) as z:P=z['P']
    else:
        P,_=fhs.generate(fit,R*K,ix,margin='empirical',copula='empirical')
        np.savez_compressed(pf,P=P)
    newly=0
    for p in range(R):
        nf=od/f'network_{p}.npz'
        if nf.exists():continue
        xx,ss=fhs.paths_to_panel(P[p*K:(p+1)*K])
        n=fhs.NL.estimate_network(xx,ss,n_max=n_eff)
        assert n['n_obs']==n_eff
        np.savez_compressed(nf,**n);newly+=1
    return d,newly,time.time()-t

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    with get_context('spawn').Pool(a.workers) as pool:
        for result in pool.imap_unordered(worker,fhs.TEST_DATES):print(result,flush=True)
    fhs.main()
