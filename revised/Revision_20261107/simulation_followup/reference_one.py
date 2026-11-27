"""Independent 500,000-hour reference; writes only to this analysis folder."""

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
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import argparse
import pickle
import sys
import time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'code'))
import sim_study as S
import netlib as NL

def run(regime,seed,n=500000):
    f=HERE/f'reference_{regime}_seed{seed}_n{n}.pkl'
    if f.exists():
        return pickle.loads(f.read_bytes())
    t=time.time()
    x=S.simulate(regime,n,np.random.default_rng(seed))
    net=NL.estimate_network(x,np.zeros(n,dtype=int),penalised=False)
    result=dict(regime=regime,seed=seed,n=n,W=net['W'],daily=x[:n//24*24].reshape(-1,24,S.N).sum(axis=1),
                seconds=time.time()-t,source='independent simulated reference; original raw-unit target convention')
    f.write_bytes(pickle.dumps(result))
    print(regime,seed,'seconds',result['seconds'],'top3',NL.rank_nodes(result['W'])[:3],flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--regime',default='T0');p.add_argument('--seed',type=int,default=200001)
    p.add_argument('--n',type=int,default=500000);a=p.parse_args();run(a.regime,a.seed,a.n)
