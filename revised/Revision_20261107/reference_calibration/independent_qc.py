"""Independent read-only cross-check of simulation seeds, sizes and reduction."""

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
from pathlib import Path
import json,numpy as np,pandas as pd
import run as s
import summarize_fast as fast
p=Path(__file__).resolve().parent
files=sorted((p/'histories').glob('*.npz'));assert len(files)==60
checks=[]
for f in files:
    with np.load(f) as z:
        for name,shape in [('observed',(5,5)),('bootstrap',(100,5,5)),('conditional',(10,5,5)),('independent',(10,5,5)),('scale',(5,))]:
            assert z[name].shape==shape and np.isfinite(z[name]).all(),(f,name)
        assert np.all(z['scale']>0)
        vals=fast.metrics(z['independent'],z['observed'][None]);assert np.isfinite(vals).all()
        expected=np.array([s.metric(w,z['observed'])[:2] for w in z['independent']])
        np.testing.assert_allclose(vals,expected,atol=1e-14,rtol=1e-14)
        kind,rep=f.stem.rsplit('_',1)
        rng=np.random.default_rng(2026110700+(0 if kind=='separated' else 100000)+int(rep))
        x=s.simulate(kind,s.T,rng)[0];scale=x.std(axis=0,ddof=1);x=x/scale;sg=np.zeros(s.T,dtype=int)
        np.testing.assert_array_equal(scale,z['scale'])
        if int(rep) in (0,29):
            obs=s.NL.estimate_network(x,sg)['W'];b0=None
            for b in range(s.B):
                panel=s.mbb_paths(x,sg,s.K,rng)
                if b==0:b0=s.fit_paths(panel)
            for _ in range(s.R):s.mbb_paths(x,sg,s.K,rng)
            i0=s.fit_paths(s.simulate(kind,s.H,rng,paths=s.K)/scale)
            err={k:float(np.max(np.abs(a-z[k]))) for k,a in [('observed',obs),('scale',scale)]}
            err['first_bootstrap']=float(np.max(np.abs(b0-z['bootstrap'][0])))
            err['first_independent']=float(np.max(np.abs(i0-z['independent'][0])))
            assert max(err.values())<1e-10,(f,err)
            checks.append(dict(process=kind,rep=int(rep),max_errors=err))
cl=pd.read_csv(p/'classifications.csv');assert len(cl)==2640
for key,g in cl.groupby(['process','source','level','band']):
    assert g.history.nunique()==30
    assert len(g)==(30 if key[2]=='aggregate' else 300)
summary=pd.read_csv(p/'summary.csv')
for _,row in summary.iterrows():
    g=cl[(cl.process==row.process)&(cl.source==row.source)&(cl.level==row.level)&(cl.band==row.band)]
    assert abs(g.groupby('history').within_joint.mean().mean()-row.within_joint_rate)<1e-14
q=cl.query("source=='independent' and level=='aggregate' and band=='fixed'")
report={'all_60_shapes_and_finiteness_pass':True,'all_60_seeded_scales_reproduced_exactly':True,'600_independent_scalar_vs_fast_metrics_match_atol':1e-14,
    'seed_and_RNG_reconstruction':checks,'all_summary_rates_reproduced':True,'n_usable':s.T-24,
    'generated_n_usable':s.K*(s.H-24),
    'independent_fixed_aggregate_pass_counts':q.groupby('process')[['within_fro','within_rho','within_joint']].sum().to_dict(),
    'interpretation':'Zero joint passes are caused by Frobenius band failure for all60 independent aggregates; not rank NaNs. Fixed-observed conditional bootstrap means average away within-history noise; independent-process means compared with one noisy observed estimate retain that observation error.'}
(p/'independent_qc.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
