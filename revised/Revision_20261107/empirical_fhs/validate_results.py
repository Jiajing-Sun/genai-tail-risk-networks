"""Cross-check FHS allocations against the independent network reduction.

Also regenerate first and last dated panels to confirm the final checkerboard
helper reproduces paths cached by the upstream driver.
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
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,pickle
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'code'))
sys.path.insert(0,str(ROOT/'Revision_20261107/simulation_followup'))
from ablation import generate
from evaluate_networks import TEST_DATES

def main():
    independent=pd.read_csv(HERE/'targets.csv')
    allocated=pd.read_csv(HERE/'allocation_target_weights.csv')
    allocated=allocated[allocated.strategy=='FHS'].set_index('refit_date')
    errors=[]
    for r in independent.itertuples():
        errors.append(abs(r.target_weight-allocated.loc[r.date,'weight_'+r.asset]))
    assert len(errors)==160 and max(errors)<1e-15
    checks=[]
    for ix in (0,15):
        d=TEST_DATES[ix];folder=HERE/d
        fit=pickle.loads((folder/'fitted_filter.pkl').read_bytes())
        with np.load(folder/'paths.npz') as z:original=z['P']
        reconstructed,_=generate(fit,len(original),ix,margin='empirical',copula='empirical')
        assert np.array_equal(original,reconstructed)
        checks.append(dict(date=d,paths=len(original),bitwise_equal=True,
                           maximum_absolute_difference=float(np.max(np.abs(original-reconstructed)))))
    m=pd.read_csv(HERE/'network_metrics.csv');d=pd.read_csv(HERE/'diagnostics.csv')
    a=pd.read_csv(HERE/'allocation_outcomes.csv');c=pd.read_csv(HERE/'allocation_precision.csv')
    assert len(m)==176 and len(d)==160 and len(a)==4 and len(c)==4
    result=dict(independent_target_weight_checks=len(errors),maximum_absolute_weight_difference=max(errors),
                final_helper_path_reconstruction=checks,network_rows=len(m),diagnostic_rows=len(d),
                allocation_rows=len(a),precision_rows=len(c))
    (HERE/'independent_allocation_qc.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
